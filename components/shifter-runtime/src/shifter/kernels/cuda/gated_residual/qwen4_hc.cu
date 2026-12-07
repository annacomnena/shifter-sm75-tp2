#include "shifter/native/include/shifter_native/ops/gated_residual.h"

#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/common/numeric/convert.cuh"
#include "shifter/kernels/cuda/common/numeric/math.cuh"
#include "shifter/native/include/shifter_native/ops/bf16_matrix_product.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace shifter_native::ops {
namespace {

bool valid_matrix(const Tensor& t, DType dtype, Device device, std::int64_t r0, std::int64_t r1) {
    return t.data && t.device == device && t.dtype == dtype && t.is_contiguous() &&
        t.ne[0] == r0 && t.ne[1] == r1 && t.ne[2] == 1 && t.ne[3] == 1;
}

bool valid_vector(const Tensor& t, DType dtype, Device device, std::int64_t r0) {
    return valid_matrix(t, dtype, device, r0, 1);
}

bool ranges_overlap(const Tensor& a, const Tensor& b) {
    const auto pa = reinterpret_cast<std::uintptr_t>(a.data);
    const auto pb = reinterpret_cast<std::uintptr_t>(b.data);
    return pa <= pb ? (pb - pa) < a.bytes() : (pa - pb) < b.bytes();
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U; }

struct MixBuffers {
    Tensor normalized;
    Tensor down;
    Tensor gates;
};

template <class Arena>
MixBuffers allocate_mix_buffers(Arena& arena, int wide, int rank, int tokens) {
    return {arena.alloc(DType::BF16, {wide, tokens}), arena.alloc(DType::BF16, {rank, tokens}),
            arena.alloc(DType::BF16, {wide, tokens})};
}

__global__ void hc_expand_vec8_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                      std::int64_t packs_per_token, int streams, int tokens) {
    const std::int64_t total = packs_per_token * streams * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::int64_t d = idx % packs_per_token;
    const std::int64_t t = idx / (packs_per_token * streams);
    dst[idx]             = src[t * packs_per_token + d];
}

__global__ void hc_expand_scalar_kernel(const __nv_bfloat16* __restrict__ src,
                                        __nv_bfloat16* __restrict__ dst, std::int64_t hidden,
                                        int streams, int tokens) {
    const std::int64_t total = hidden * streams * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::int64_t d = idx % hidden;
    const std::int64_t t = idx / (hidden * streams);
    dst[idx]             = src[t * hidden + d];
}

template <int Block>
__global__ void hc_grouped_offset_rmsnorm_kernel(const __nv_bfloat16* __restrict__ residual,
                                                 const __nv_bfloat16* __restrict__ weight,
                                                 __nv_bfloat16* __restrict__ normalized, int hidden,
                                                 int streams, float eps) {
    __shared__ float sums[Block / 32];
    __shared__ float inv_rms;
    const std::int64_t job    = blockIdx.x;
    const std::int64_t token  = job / streams;
    const int stream_id       = static_cast<int>(job % streams);
    const std::int64_t offset = (token * streams + stream_id) * hidden;
    const auto* x             = residual + offset;
    const auto* w             = weight + static_cast<std::int64_t>(stream_id) * hidden;
    auto* y                   = normalized + offset;

    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += Block) {
        const float v = __bfloat162float(x[d]);
        sq_sum        = fmaf(v, v, sq_sum);
    }
    sq_sum = common::block_reduce_sum<Block>(sq_sum, sums);
    if (threadIdx.x == 0) inv_rms = rsqrtf(sq_sum / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float scale = inv_rms;
    for (int d = threadIdx.x; d < hidden; d += Block) {
        y[d] = __float2bfloat16_rn(__bfloat162float(x[d]) * scale *
                                    (1.0f + __bfloat162float(w[d])));
    }
}

__global__ void hc_scaled_silu_inplace_kernel(__nv_bfloat16* __restrict__ data, float inv_streams,
                                              std::int64_t numel) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float v = __bfloat162float(data[idx]) * inv_streams;
    data[idx]     = __float2bfloat16_rn(common::silu(v));
}

__global__ void hc_inject_activation_inplace_kernel(float* __restrict__ data, float inv_streams,
                                                    std::int64_t numel) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    data[idx] = 2.0f * common::sigmoid(data[idx] * inv_streams);
}

__global__ void hc_mix_reduce_vec8_kernel(const uint4* __restrict__ gates,
                                          const uint4* __restrict__ normalized,
                                          uint4* __restrict__ mixed, std::int64_t packs_per_hidden,
                                          int streams, int tokens, float inv_streams) {
    const std::int64_t total = packs_per_hidden * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::int64_t t = idx / packs_per_hidden;
    const std::int64_t d = idx % packs_per_hidden;

    float acc[8]{};
    for (int s = 0; s < streams; ++s) {
        const std::int64_t p = (t * streams + s) * packs_per_hidden + d;
        const uint4 gpack    = gates[p];
        const uint4 npack    = normalized[p];
        const auto* g2       = reinterpret_cast<const __nv_bfloat162*>(&gpack);
        const auto* n2       = reinterpret_cast<const __nv_bfloat162*>(&npack);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(g2[i]);
            const float2 nf = __bfloat1622float2(n2[i]);
            acc[2 * i]      = fmaf(common::sigmoid(gf.x), nf.x, acc[2 * i]);
            acc[2 * i + 1]  = fmaf(common::sigmoid(gf.y), nf.y, acc[2 * i + 1]);
        }
    }
    uint4 out{};
    auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o2[i] = __float22bfloat162_rn(
            make_float2(acc[2 * i] * inv_streams, acc[2 * i + 1] * inv_streams));
    }
    mixed[idx] = out;
}

__global__ void hc_mix_reduce_scalar_kernel(const __nv_bfloat16* __restrict__ gates,
                                            const __nv_bfloat16* __restrict__ normalized,
                                            __nv_bfloat16* __restrict__ mixed, std::int64_t hidden,
                                            int streams, int tokens, float inv_streams) {
    const std::int64_t total = hidden * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::int64_t t = idx / hidden;
    const std::int64_t d = idx % hidden;
    float acc            = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const std::int64_t off = (t * streams + s) * hidden + d;
        acc = fmaf(common::sigmoid(__bfloat162float(gates[off])),
                   __bfloat162float(normalized[off]), acc);
    }
    mixed[idx] = __float2bfloat16_rn(acc * inv_streams);
}

__global__ void hc_combine_vec8_kernel(const uint4* __restrict__ block_out,
                                       const float* __restrict__ inject, uint4* __restrict__ res,
                                       std::int64_t packs_per_hidden, int streams, int tokens) {
    const std::int64_t total = packs_per_hidden * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::int64_t t = idx / packs_per_hidden;
    const std::int64_t d = idx % packs_per_hidden;
    const uint4 bpack    = block_out[idx];
    const auto* b2       = reinterpret_cast<const __nv_bfloat162*>(&bpack);
    float2 bf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) bf[i] = __bfloat1622float2(b2[i]);

    for (int s = 0; s < streams; ++s) {
        const float w        = inject[t * streams + s];
        const std::int64_t p = (t * streams + s) * packs_per_hidden + d;
        const uint4 rpack    = res[p];
        const auto* r2       = reinterpret_cast<const __nv_bfloat162*>(&rpack);
        uint4 out{};
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __bfloat1622float2(r2[i]);
            o2[i] = __float22bfloat162_rn(make_float2(fmaf(w, bf[i].x, rf.x),
                                                      fmaf(w, bf[i].y, rf.y)));
        }
        res[p] = out;
    }
}

__global__ void hc_combine_scalar_kernel(const __nv_bfloat16* __restrict__ block_out,
                                         const float* __restrict__ inject,
                                         __nv_bfloat16* __restrict__ res, std::int64_t hidden,
                                         int streams, int tokens) {
    const std::int64_t total = hidden * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::int64_t t = idx / hidden;
    const std::int64_t d = idx % hidden;
    const float b        = __bfloat162float(block_out[idx]);
    for (int s = 0; s < streams; ++s) {
        const float w          = inject[t * streams + s];
        const std::int64_t off = (t * streams + s) * hidden + d;
        res[off]               = __float2bfloat16_rn(fmaf(w, b, __bfloat162float(res[off])));
    }
}

} // namespace

void qwen4_hc_expand(const Tensor& input, int streams, Tensor& output, CudaExecutionView execution) {
    const auto device = execution.device();
    const auto hidden = input.ne[0];
    const auto tokens = input.ne[1];
    if (streams < 1 || hidden < 1 || tokens < 1 ||
        !valid_matrix(input, DType::BF16, device, hidden, tokens) ||
        !valid_matrix(output, DType::BF16, device, hidden * streams, tokens) ||
        ranges_overlap(input, output)) {
        throw std::invalid_argument("qwen4_hc_expand: invalid operands");
    }
    constexpr std::int64_t kBlock = 256;
    if ((hidden % 8) == 0 && aligned16(input.data) && aligned16(output.data)) {
        const std::int64_t packs = hidden / 8;
        const std::int64_t total = packs * streams * tokens;
        const unsigned grid      = static_cast<unsigned>((total + kBlock - 1) / kBlock);
        hc_expand_vec8_kernel<<<grid, kBlock, 0, execution.stream()>>>(
            static_cast<const uint4*>(input.data), static_cast<uint4*>(output.data), packs,
            streams, static_cast<int>(tokens));
    } else {
        const std::int64_t total = hidden * streams * tokens;
        const unsigned grid      = static_cast<unsigned>((total + kBlock - 1) / kBlock);
        hc_expand_scalar_kernel<<<grid, kBlock, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(input.data),
            static_cast<__nv_bfloat16*>(output.data), hidden, streams, static_cast<int>(tokens));
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qwen4_hc_mix_workspace_bytes(int hidden, int streams, int rank, int first, int last) {
    if (hidden < 1 || streams < 1 || rank < 1 || first < 1 || last < first) {
        throw std::invalid_argument("qwen4_hc_mix: invalid geometry or token interval");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_mix_buffers(layout, hidden * streams, rank, last);
    return layout.peak_bytes(1);
}

void qwen4_hc_mix(const Tensor& residual, const Tensor& norm, float eps, const Tensor& down,
                  const Tensor& up, const Tensor& block_inject, int streams, MemoryArena& workspace,
                  Tensor& mixed, Tensor& injection_weights, CudaExecutionView execution) {
    const auto device = execution.device();
    const auto wide   = residual.ne[0];
    const auto tokens = residual.ne[1];
    const auto rank   = down.ne[1];
    if (streams < 1 || wide < 1 || (wide % streams) != 0 || tokens < 1 || rank < 1 ||
        !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("qwen4_hc_mix: invalid shape or epsilon");
    }
    const auto hidden = wide / streams;
    if (!valid_matrix(residual, DType::BF16, device, wide, tokens) ||
        !valid_vector(norm, DType::BF16, device, wide) ||
        !valid_matrix(down, DType::BF16, device, wide, rank) ||
        !valid_matrix(up, DType::BF16, device, rank, wide) ||
        !valid_matrix(block_inject, DType::BF16, device, wide, streams) ||
        !valid_matrix(mixed, DType::BF16, device, hidden, tokens) ||
        !valid_matrix(injection_weights, DType::FP32, device, streams, tokens) ||
        ranges_overlap(mixed, injection_weights)) {
        throw std::invalid_argument("qwen4_hc_mix: invalid operand tensor");
    }
    for (const Tensor* in : {&residual, &norm, &down, &up, &block_inject}) {
        if (ranges_overlap(*in, mixed) || ranges_overlap(*in, injection_weights)) {
            throw std::invalid_argument("qwen4_hc_mix: input overlaps output");
        }
    }

    auto scope         = workspace.scope();
    MixBuffers buffers = allocate_mix_buffers(workspace, static_cast<int>(wide),
                                              static_cast<int>(rank), static_cast<int>(tokens));

    const cudaStream_t stream     = execution.stream();
    const float inv_streams       = 1.0f / static_cast<float>(streams);
    constexpr std::int64_t kBlock = 256;

    const std::int64_t norm_blocks = tokens * streams;
    hc_grouped_offset_rmsnorm_kernel<256><<<static_cast<unsigned>(norm_blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(norm.data),
        static_cast<__nv_bfloat16*>(buffers.normalized.data), static_cast<int>(hidden), streams,
        eps);
    CUDA_CHECK(cudaGetLastError());

    bf16_matrix_product(down, buffers.normalized, buffers.down, execution);
    {
        const std::int64_t n = rank * tokens;
        const unsigned grid  = static_cast<unsigned>((n + kBlock - 1) / kBlock);
        hc_scaled_silu_inplace_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<__nv_bfloat16*>(buffers.down.data), inv_streams, n);
        CUDA_CHECK(cudaGetLastError());
    }

    bf16_matrix_product(up, buffers.down, buffers.gates, execution);
    bf16_matrix_product(block_inject, buffers.normalized, injection_weights, execution);

    {
        const std::int64_t n = static_cast<std::int64_t>(streams) * tokens;
        const unsigned grid  = static_cast<unsigned>((n + kBlock - 1) / kBlock);
        hc_inject_activation_inplace_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<float*>(injection_weights.data), inv_streams, n);
        CUDA_CHECK(cudaGetLastError());
    }

    if ((hidden % 8) == 0 && aligned16(buffers.gates.data) && aligned16(buffers.normalized.data) &&
        aligned16(mixed.data)) {
        const std::int64_t packs = hidden / 8;
        const std::int64_t total = packs * tokens;
        const unsigned grid      = static_cast<unsigned>((total + kBlock - 1) / kBlock);
        hc_mix_reduce_vec8_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const uint4*>(buffers.gates.data),
            static_cast<const uint4*>(buffers.normalized.data), static_cast<uint4*>(mixed.data),
            packs, streams, static_cast<int>(tokens), inv_streams);
    } else {
        const std::int64_t total = hidden * tokens;
        const unsigned grid      = static_cast<unsigned>((total + kBlock - 1) / kBlock);
        hc_mix_reduce_scalar_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(buffers.gates.data),
            static_cast<const __nv_bfloat16*>(buffers.normalized.data),
            static_cast<__nv_bfloat16*>(mixed.data), hidden, streams, static_cast<int>(tokens),
            inv_streams);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_hc_mix(const Tensor& residual, const Tensor& norm, float eps, const Weight& down,
                  const Weight& up, const Tensor& block_inject, int streams, MemoryArena& workspace,
                  Tensor& mixed, Tensor& injection_weights, CudaExecutionView execution) {
    if (down.qtype != QType::BF16 || up.qtype != QType::BF16 ||
        (down.layout != QuantLayout::Contiguous && down.layout != QuantLayout::RowSplit) ||
        (up.layout != QuantLayout::Contiguous && up.layout != QuantLayout::RowSplit) ||
        !down.qdata || !up.qdata) {
        throw std::invalid_argument("qwen4_hc_mix: weights must be contiguous BF16");
    }
    Tensor down_t(const_cast<void*>(down.qdata), down.device, DType::BF16, {down.k, down.n});
    Tensor up_t(const_cast<void*>(up.qdata), up.device, DType::BF16, {up.k, up.n});
    qwen4_hc_mix(residual, norm, eps, down_t, up_t, block_inject, streams, workspace, mixed,
                 injection_weights, execution);
}

void qwen4_hc_combine(const Tensor& block_output, const Tensor& injection_weights, int streams,
                      Tensor& residual, CudaExecutionView execution) {
    const auto device = execution.device();
    const auto hidden = block_output.ne[0];
    const auto tokens = block_output.ne[1];
    if (streams < 1 || hidden < 1 || tokens < 1 ||
        !valid_matrix(block_output, DType::BF16, device, hidden, tokens) ||
        !valid_matrix(injection_weights, DType::FP32, device, streams, tokens) ||
        !valid_matrix(residual, DType::BF16, device, hidden * streams, tokens) ||
        ranges_overlap(block_output, residual) || ranges_overlap(injection_weights, residual)) {
        throw std::invalid_argument("qwen4_hc_combine: invalid operands");
    }
    constexpr std::int64_t kBlock = 256;
    if ((hidden % 8) == 0 && aligned16(block_output.data) && aligned16(residual.data)) {
        const std::int64_t packs = hidden / 8;
        const std::int64_t total = packs * tokens;
        const unsigned grid      = static_cast<unsigned>((total + kBlock - 1) / kBlock);
        hc_combine_vec8_kernel<<<grid, kBlock, 0, execution.stream()>>>(
            static_cast<const uint4*>(block_output.data),
            static_cast<const float*>(injection_weights.data), static_cast<uint4*>(residual.data),
            packs, streams, static_cast<int>(tokens));
    } else {
        const std::int64_t total = hidden * tokens;
        const unsigned grid      = static_cast<unsigned>((total + kBlock - 1) / kBlock);
        hc_combine_scalar_kernel<<<grid, kBlock, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(block_output.data),
            static_cast<const float*>(injection_weights.data),
            static_cast<__nv_bfloat16*>(residual.data), hidden, streams, static_cast<int>(tokens));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops
