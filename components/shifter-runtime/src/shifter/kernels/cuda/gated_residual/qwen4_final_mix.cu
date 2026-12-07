// SPDX-License-Identifier: Apache-2.0
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/native/include/shifter_native/ops/bf16_matrix_product.h"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"

#include <cuda_bf16.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops {
namespace {
constexpr int kThreads = 256;

__global__ void qwen4_final_norm(const __nv_bfloat16* residual, const __nv_bfloat16* weight,
                                __nv_bfloat16* normalized, int hidden, int wide, float eps) {
    const auto base = std::int64_t(blockIdx.x) * hidden;
    const auto gain = base % wide;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float value = __bfloat162float(residual[base + d]);
        sum += value * value;
    }
    __shared__ float warp_sums[kThreads / common::kWarpSize];
    __shared__ float inverse;
    const float total = common::block_reduce_sum<kThreads>(sum, warp_sums);
    if (threadIdx.x == 0) inverse = rsqrtf(total / hidden + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        normalized[base + d] = __float2bfloat16_rn(__bfloat162float(residual[base + d]) * inverse *
                                                  (1.0f + __bfloat162float(weight[gain + d])));
    }
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void qwen4_final_silu(__nv_bfloat16* down, std::int64_t size, int streams) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const float value = __bfloat162float(__float2bfloat16_rn(__bfloat162float(down[i]) / streams));
    down[i] = __float2bfloat16_rn(value * sigmoid(value));
}

__global__ void qwen4_final_reduce(const __nv_bfloat16* normalized, const __nv_bfloat16* gates,
                                  __nv_bfloat16* output, int hidden, int streams,
                                  std::int64_t size) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const auto base = (i / hidden * streams) * hidden + i % hidden;
    float sum = 0.0f;
    for (int stream = 0; stream < streams; ++stream) {
        const auto at = base + std::int64_t(stream) * hidden;
        const auto gate = __float2bfloat16_rn(sigmoid(__bfloat162float(gates[at])));
        const auto product = __float2bfloat16_rn(__bfloat162float(gate) *
                                                 __bfloat162float(normalized[at]));
        sum += __bfloat162float(product);
    }
    output[i] = __float2bfloat16_rn(sum / streams);
}

int mix_width(int hidden, int streams) {
    if (hidden < 1 || streams < 2 || hidden > std::numeric_limits<int>::max() / streams)
        throw std::invalid_argument("Qwen4 final mix has invalid stream geometry");
    return hidden * streams;
}

struct Buffers { Tensor normalized, down, gates; };

template <class Arena>
Buffers allocate_buffers(Arena& arena, int wide, int rank, int tokens) {
    return {arena.alloc(DType::BF16, {wide, tokens}), arena.alloc(DType::BF16, {rank, tokens}),
            arena.alloc(DType::BF16, {wide, tokens})};
}
} // namespace

std::size_t qwen4_final_mix_workspace_bytes(int hidden, int streams, int rank, int first, int last) {
    const int wide = mix_width(hidden, streams);
    if (rank < 1 || first < 1 || last < first)
        throw std::invalid_argument("Qwen4 final mix has invalid rank or token interval");
    WorkspaceLayoutBuilder layout;
    (void)allocate_buffers(layout, wide, rank, last);
    return layout.peak_bytes(1);
}

void qwen4_final_mix(const Tensor& residual, const Tensor& norm, float eps,
                     const HcFinalMixWeights& weights, int streams, MemoryArena& workspace,
                     Tensor& output, CudaExecutionView execution) {
    const int hidden = output.ne[0], tokens = output.ne[1];
    const int wide = mix_width(hidden, streams), rank = weights.down.n;
    const auto valid = [&](const Tensor& t, int rows, int columns) {
        return t.data && t.dtype == DType::BF16 && t.device == execution.device() &&
               t.is_contiguous() && t.ne[0] == rows && t.ne[1] == columns &&
               t.ne[2] == 1 && t.ne[3] == 1;
    };
    if (tokens < 1 || tokens > std::numeric_limits<int>::max() / streams ||
        !valid(residual, wide, tokens) || !valid(norm, wide, 1) || !valid(output, hidden, tokens) ||
        !std::isfinite(eps) || eps <= 0 || rank < 1 || weights.down.k != wide ||
        weights.up.k != rank || weights.up.n != wide || weights.down.qtype != QType::BF16 ||
        weights.up.qtype != QType::BF16 || workspace.device() != execution.device())
        throw std::invalid_argument("Qwen4 final mix has invalid operands");

    const auto as_matrix = [&](const Weight& weight) {
        if (!weight.qdata || weight.device != execution.device() ||
            weight.layout != QuantLayout::Contiguous || weight.ndim != 2 ||
            weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k ||
            weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
            weight.payload_bytes < std::uint64_t(weight.n) * weight.k * sizeof(__nv_bfloat16))
            throw std::invalid_argument("Qwen4 final mix requires compact BF16 weights");
        return Tensor(const_cast<void*>(weight.qdata), weight.device, DType::BF16, {weight.k, weight.n});
    };
    const auto down_weight = as_matrix(weights.down);
    const auto up_weight = as_matrix(weights.up);
    auto scope = workspace.scope();
    auto buffers = allocate_buffers(workspace, wide, rank, tokens);
    auto stream = execution.stream();
    qwen4_final_norm<<<tokens * streams, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual.data), static_cast<const __nv_bfloat16*>(norm.data),
        static_cast<__nv_bfloat16*>(buffers.normalized.data), hidden, wide, eps);
    CUDA_CHECK(cudaGetLastError());
    bf16_matrix_product(down_weight, buffers.normalized, buffers.down, execution);
    const auto down_size = std::int64_t(rank) * tokens;
    qwen4_final_silu<<<(down_size + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(buffers.down.data), down_size, streams);
    CUDA_CHECK(cudaGetLastError());
    bf16_matrix_product(up_weight, buffers.down, buffers.gates, execution);
    const auto out_size = std::int64_t(hidden) * tokens;
    qwen4_final_reduce<<<(out_size + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(buffers.normalized.data),
        static_cast<const __nv_bfloat16*>(buffers.gates.data),
        static_cast<__nv_bfloat16*>(output.data), hidden, streams, out_size);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace shifter_native::ops
