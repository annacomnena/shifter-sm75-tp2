#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops {
namespace {

__global__ void p2p_sync_kernel(unsigned long long* local_seq,
                                const volatile unsigned long long* peer_seq) {
    const unsigned long long next = *local_seq + 1ULL;
    __threadfence_system();
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(local_seq), "l"(next) : "memory");
    for (;;) {
        unsigned long long observed = 0ULL;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(observed)
                     : "l"(peer_seq)
                     : "memory");
        if (observed >= next) break;
        __nanosleep(50);
    }
    __threadfence_system();
}

struct alignas(16) Bf16x8 {
    __nv_bfloat162 pair[4];
};

__launch_bounds__(256) __global__ void p2p_allreduce_residual_bf16x8_kernel(
    const Bf16x8* __restrict__ local, const Bf16x8* __restrict__ peer,
    Bf16x8* __restrict__ residual, std::int64_t packs) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const Bf16x8 lv = local[i];
        const Bf16x8 pv = peer[i];
        Bf16x8 rv       = residual[i];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float r0 = __low2float(rv.pair[pair]);
            const float r1 = __high2float(rv.pair[pair]);
            const float a0 = __low2float(lv.pair[pair]) + __low2float(pv.pair[pair]);
            const float a1 = __high2float(lv.pair[pair]) + __high2float(pv.pair[pair]);
            rv.pair[pair]  = __floats2bfloat162_rn(r0 + a0, r1 + a1);
        }
        residual[i] = rv;
    }
}

__global__ void p2p_allreduce_residual_scalar_kernel(const __nv_bfloat16* __restrict__ local,
                                                     const __nv_bfloat16* __restrict__ peer,
                                                     __nv_bfloat16* __restrict__ residual,
                                                     std::int64_t n) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const float sum = __bfloat162float(local[i]) + __bfloat162float(peer[i]);
        residual[i]     = __float2bfloat16_rn(__bfloat162float(residual[i]) + sum);
    }
}

// EP-02 needs a plain sum of contributions, with no residual folded in.
// The existing bf16 entry cannot serve that: it always adds the residual, so
// calling it at the expert boundary would count the residual twice, once on each
// replica. This kernel is deliberately separate rather than a flag on the old
// one, and it accumulates in float so the reference is exact up to the final
// conversion the caller chooses.
struct alignas(16) F32x4 {
    float v[4];
};

__launch_bounds__(256) __global__ void p2p_sum_contribution_f32x4_kernel(
    const F32x4* __restrict__ local, const F32x4* __restrict__ peer,
    F32x4* __restrict__ out, std::int64_t packs) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const F32x4 lv = local[i];
        const F32x4 pv = peer[i];
        F32x4 ov;
#pragma unroll
        for (int e = 0; e < 4; ++e) ov.v[e] = lv.v[e] + pv.v[e];
        out[i] = ov;
    }
}

__global__ void p2p_sum_contribution_scalar_kernel(
    const float* __restrict__ local, const float* __restrict__ peer,
    float* __restrict__ out, std::int64_t n) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) out[i] = local[i] + peer[i];
}

} // namespace

void p2p_allreduce_residual_bf16(const TpP2pState& tp, int slot, std::int32_t tokens,
                                 Tensor& residual, CudaExecutionView execution) {
    if (!tp.enabled()) { throw std::invalid_argument("p2p_allreduce_residual_bf16: TP state disabled"); }
    if (slot < 0 || slot > 1) {
        throw std::invalid_argument("p2p_allreduce_residual_bf16: invalid ping-pong slot");
    }
    if (tokens < 0 || tokens > tp.max_tokens) {
        throw std::invalid_argument("p2p_allreduce_residual_bf16: tokens exceed P2P buffer capacity");
    }
    if (tokens == 0) return;
    if (residual.dtype != DType::BF16 || residual.ne[0] != tp.hidden_size ||
        residual.ne[1] != tokens || residual.ne[2] != 1 || residual.ne[3] != 1) {
        throw std::invalid_argument("p2p_allreduce_residual_bf16: invalid residual shape or dtype");
    }
    if (residual.device != execution.device() || !residual.is_contiguous() || !residual.data) {
        throw std::invalid_argument("p2p_allreduce_residual_bf16: invalid residual storage");
    }
    const void* local_ptr = tp.local_slots[slot];
    const void* peer_ptr  = tp.peer_slots[slot];
    if (!local_ptr || !peer_ptr) {
        throw std::invalid_argument("p2p_allreduce_residual_bf16: null P2P slot buffer");
    }

    const cudaStream_t stream = execution.stream();
    p2p_sync_kernel<<<1, 1, 0, stream>>>(tp.local_seq, tp.peer_seq);
    CUDA_CHECK(cudaGetLastError());

    const std::int64_t numel = static_cast<std::int64_t>(tp.hidden_size) * tokens;
    constexpr std::int64_t kBlock = 256;
    const auto is_aligned_16 = [](const void* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
    };
    if ((numel % 8) == 0 && is_aligned_16(local_ptr) && is_aligned_16(peer_ptr) &&
        is_aligned_16(residual.data)) {
        const std::int64_t packs = numel / 8;
        const std::int64_t grid  = std::min<std::int64_t>(
            (packs + kBlock - 1) / kBlock, std::numeric_limits<int>::max());
        p2p_allreduce_residual_bf16x8_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const Bf16x8*>(local_ptr),
            static_cast<const Bf16x8*>(peer_ptr),
            static_cast<Bf16x8*>(residual.data), packs);
    } else {
        const std::int64_t grid = std::min<std::int64_t>(
            (numel + kBlock - 1) / kBlock, std::numeric_limits<int>::max());
        p2p_allreduce_residual_scalar_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(local_ptr),
            static_cast<const __nv_bfloat16*>(peer_ptr),
            static_cast<__nv_bfloat16*>(residual.data), numel);
    }
    CUDA_CHECK(cudaGetLastError());
}

void p2p_sum_contribution_f32(const TpP2pState& tp, int slot, std::int32_t tokens,
                              Tensor& contribution, CudaExecutionView execution) {
    if (!tp.enabled()) {
        throw std::invalid_argument("p2p_sum_contribution_f32: TP state disabled");
    }
    if (slot < 0 || slot > 1) {
        throw std::invalid_argument("p2p_sum_contribution_f32: invalid ping-pong slot");
    }
    if (tokens < 0 || tokens > tp.max_tokens) {
        throw std::invalid_argument("p2p_sum_contribution_f32: tokens exceed P2P buffer capacity");
    }
    if (tokens == 0) return;
    if (contribution.dtype != DType::FP32 || contribution.ne[0] != tp.hidden_size ||
        contribution.ne[1] != tokens || contribution.ne[2] != 1 || contribution.ne[3] != 1) {
        throw std::invalid_argument("p2p_sum_contribution_f32: invalid contribution shape or dtype");
    }
    if (contribution.device != execution.device() || !contribution.is_contiguous() ||
        !contribution.data) {
        throw std::invalid_argument("p2p_sum_contribution_f32: invalid contribution storage");
    }
    const void* local_ptr = tp.local_slots[slot];
    const void* peer_ptr  = tp.peer_slots[slot];
    if (!local_ptr || !peer_ptr) {
        throw std::invalid_argument("p2p_sum_contribution_f32: null P2P slot buffer");
    }

    const cudaStream_t stream = execution.stream();
    p2p_sync_kernel<<<1, 1, 0, stream>>>(tp.local_seq, tp.peer_seq);
    CUDA_CHECK(cudaGetLastError());

    const std::int64_t numel = static_cast<std::int64_t>(tp.hidden_size) * tokens;
    constexpr std::int64_t kBlock = 256;
    const auto is_aligned_16 = [](const void* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
    };
    if ((numel % 4) == 0 && is_aligned_16(local_ptr) && is_aligned_16(peer_ptr) &&
        is_aligned_16(contribution.data)) {
        const std::int64_t packs = numel / 4;
        const std::int64_t grid  = std::min<std::int64_t>(
            (packs + kBlock - 1) / kBlock, std::numeric_limits<int>::max());
        p2p_sum_contribution_f32x4_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const F32x4*>(local_ptr), static_cast<const F32x4*>(peer_ptr),
            static_cast<F32x4*>(contribution.data), packs);
    } else {
        const std::int64_t grid = std::min<std::int64_t>(
            (numel + kBlock - 1) / kBlock, std::numeric_limits<int>::max());
        p2p_sum_contribution_scalar_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const float*>(local_ptr), static_cast<const float*>(peer_ptr),
            static_cast<float*>(contribution.data), numel);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__launch_bounds__(256) __global__ void p2p_sum_contribution_bf16x8_kernel(
    const uint4* __restrict__ local_ptr, const uint4* __restrict__ peer_ptr,
    uint4* __restrict__ out, std::int64_t packs) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= packs) return;
    const uint4 a = local_ptr[idx];
    const uint4 b = peer_ptr[idx];
    uint4 c{};
    const auto* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
    const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
    auto* hc       = reinterpret_cast<__nv_bfloat162*>(&c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(ha[i]);
        const float2 fb = __bfloat1622float2(hb[i]);
        hc[i]           = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    }
    out[idx] = c;
}

__global__ void p2p_sum_contribution_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ local_ptr,
    const __nv_bfloat16* __restrict__ peer_ptr,
    __nv_bfloat16* __restrict__ out, std::int64_t numel) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    out[idx] = __float2bfloat16_rn(__bfloat162float(local_ptr[idx]) +
                                   __bfloat162float(peer_ptr[idx]));
}

} // namespace

void p2p_sum_contribution_bf16(const TpP2pState& tp, int slot, std::int32_t tokens,
                               Tensor& contribution, CudaExecutionView execution) {
    if (!tp.enabled()) {
        throw std::invalid_argument("p2p_sum_contribution_bf16: TP state disabled");
    }
    if (slot < 0 || slot > 1) {
        throw std::invalid_argument("p2p_sum_contribution_bf16: invalid ping-pong slot");
    }
    if (tokens < 0 || tokens > tp.max_tokens) {
        throw std::invalid_argument("p2p_sum_contribution_bf16: tokens exceed P2P buffer capacity");
    }
    if (tokens == 0) return;
    if (contribution.dtype != DType::BF16 || contribution.ne[0] != tp.hidden_size ||
        contribution.ne[1] != tokens || contribution.ne[2] != 1 || contribution.ne[3] != 1) {
        throw std::invalid_argument("p2p_sum_contribution_bf16: invalid contribution shape or dtype");
    }
    if (contribution.device != execution.device() || !contribution.is_contiguous() ||
        !contribution.data) {
        throw std::invalid_argument("p2p_sum_contribution_bf16: invalid contribution storage");
    }
    const void* local_ptr = tp.local_slots[slot];
    const void* peer_ptr  = tp.peer_slots[slot];
    if (!local_ptr || !peer_ptr) {
        throw std::invalid_argument("p2p_sum_contribution_bf16: null P2P slot buffer");
    }

    const cudaStream_t stream = execution.stream();
    p2p_sync_kernel<<<1, 1, 0, stream>>>(tp.local_seq, tp.peer_seq);
    CUDA_CHECK(cudaGetLastError());

    const std::int64_t numel      = static_cast<std::int64_t>(tp.hidden_size) * tokens;
    constexpr std::int64_t kBlock = 256;
    const auto is_aligned_16      = [](const void* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
    };
    if ((numel % 8) == 0 && is_aligned_16(local_ptr) && is_aligned_16(peer_ptr) &&
        is_aligned_16(contribution.data)) {
        const std::int64_t packs = numel / 8;
        const std::int64_t grid  = std::min<std::int64_t>(
            (packs + kBlock - 1) / kBlock, std::numeric_limits<int>::max());
        p2p_sum_contribution_bf16x8_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const uint4*>(local_ptr), static_cast<const uint4*>(peer_ptr),
            static_cast<uint4*>(contribution.data), packs);
    } else {
        const std::int64_t grid = std::min<std::int64_t>(
            (numel + kBlock - 1) / kBlock, std::numeric_limits<int>::max());
        p2p_sum_contribution_bf16_scalar_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(local_ptr),
            static_cast<const __nv_bfloat16*>(peer_ptr),
            static_cast<__nv_bfloat16*>(contribution.data), numel);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops
