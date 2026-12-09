#include "shifter/native/include/shifter_native/ops/softmax_attention.h"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/common/numeric/convert.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/layout.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>

namespace shifter_native::ops::detail {

namespace {

constexpr int kSparseWarps   = 8;
constexpr int kSparseThreads = kSparseWarps * 32;
constexpr int kSparseDim     = 256;

__global__ __launch_bounds__(kSparseThreads) void bf16_sparse_attention_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ cache_k,
    const __half* __restrict__ cache_v, const std::int64_t* __restrict__ tables,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ selection, std::int32_t table_stride,
    std::int32_t max_kv_capacity, std::int32_t width, std::int32_t q_heads,
    std::int32_t group_size, std::int32_t k_sel, float scale, __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d0     = lane * 8;

    const std::int64_t q_off =
        ((static_cast<std::int64_t>(batch) * width + token) * q_heads + q_head) * kSparseDim;
    __nv_bfloat16* out_row = out + q_off;

    const int live = valid_columns ? valid_columns[batch] : width;
    if (token >= live) {
        if (warp == 0) common::store_vec(out_row + d0, make_uint4(0, 0, 0, 0));
        return;
    }

    const uint4 q_bits = common::load_vec<uint4>(q + q_off + d0);
    const auto* q_u32  = reinterpret_cast<const std::uint32_t*>(&q_bits);
    float q_f[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = common::bf16x2_bits_to_float2(q_u32[i]);
        q_f[2 * i]     = p.x;
        q_f[2 * i + 1] = p.y;
    }

    const int kv_head = q_head / group_size;
    const int table_row = table_rows ? table_rows[batch] : 0;
    const std::int64_t* block_table = tables + static_cast<std::int64_t>(table_row) * table_stride;
    const std::int32_t* sel =
        selection + (static_cast<std::int64_t>(batch) * width + token) * k_sel;

    float m_w = -CUDART_INF_F;
    float l_w = 0.0f;
    float acc[8]{};

    for (int s = warp; s < k_sel; s += kSparseWarps) {
        const int pos = sel[s];
        if (pos < 0 || pos >= max_kv_capacity) continue;
        const std::int64_t record = kv::lookup_page(block_table, pos);
        const std::int64_t cache_off =
            kv::record_offset<kSparseDim, 2>(record, kv_head, pos & kv::kPageMask, d0);

        const uint4 k_bits = common::load_vec<uint4>(cache_k + cache_off);
        const auto* k_u32  = reinterpret_cast<const std::uint32_t*>(&k_bits);
        float dot          = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = common::bf16x2_bits_to_float2(k_u32[i]);
            dot             = fmaf(q_f[2 * i], kf.x, dot);
            dot             = fmaf(q_f[2 * i + 1], kf.y, dot);
        }
        const float score = common::warp_sum<32>(dot) * scale;

        const uint4 v_bits = common::load_vec<uint4>(cache_v + cache_off);
        const auto* v_u32  = reinterpret_cast<const std::uint32_t*>(&v_bits);
        float v_f[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(common::half2_from_bits(v_u32[i]));
            v_f[2 * i]      = vf.x;
            v_f[2 * i + 1]  = vf.y;
        }

        const float new_m  = fmaxf(m_w, score);
        const float alpha  = m_w > -CUDART_INF_F ? expf(m_w - new_m) : 0.0f;
        const float weight = expf(score - new_m);
        m_w                = new_m;
        l_w                = l_w * alpha + weight;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(weight, v_f[i], acc[i] * alpha);
    }

    __shared__ float sm_m[kSparseWarps];
    __shared__ float sm_l[kSparseWarps];
    __shared__ float sm_acc[kSparseWarps][kSparseDim];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sm_acc[warp][d0 + i] = acc[i];
    __syncthreads();

    if (warp == 0) {
        float global_m = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < kSparseWarps; ++w) global_m = fmaxf(global_m, sm_m[w]);

        if (!(global_m > -CUDART_INF_F)) {
            common::store_vec(out_row + d0, make_uint4(0, 0, 0, 0));
            return;
        }
        float w_scale[kSparseWarps];
        float total_l = 0.0f;
#pragma unroll
        for (int w = 0; w < kSparseWarps; ++w) {
            w_scale[w] = (sm_m[w] > -CUDART_INF_F) ? expf(sm_m[w] - global_m) : 0.0f;
            total_l += sm_l[w] * w_scale[w];
        }
        const float inv_l = total_l > 0.0f ? (1.0f / total_l) : 0.0f;
        float out_f[8]{};
#pragma unroll
        for (int w = 0; w < kSparseWarps; ++w) {
            const float ws = w_scale[w];
            if (ws > 0.0f) {
#pragma unroll
                for (int i = 0; i < 8; ++i) out_f[i] = fmaf(ws, sm_acc[w][d0 + i], out_f[i]);
            }
        }
        uint4 packed;
        packed.x = common::pack_bf16x2(out_f[0] * inv_l, out_f[1] * inv_l);
        packed.y = common::pack_bf16x2(out_f[2] * inv_l, out_f[3] * inv_l);
        packed.z = common::pack_bf16x2(out_f[4] * inv_l, out_f[5] * inv_l);
        packed.w = common::pack_bf16x2(out_f[6] * inv_l, out_f[7] * inv_l);
        common::store_vec(out_row + d0, packed);
    }
}

} // namespace

void launch_bf16_sparse_attention(const Tensor& q, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows, const Tensor& selection,
                                  AttentionHeadGeometry geometry, float scale,
                                  const PagedKVBatchLayerView& cache, cudaStream_t stream,
                                  Tensor& out) {
    const auto width      = static_cast<std::int32_t>(q.ne[2]);
    const auto batch      = static_cast<std::int32_t>(q.ne[3]);
    const auto q_heads    = geometry.query_heads;
    const auto group_size = q_heads / geometry.kv_heads;
    const auto k_sel      = static_cast<std::int32_t>(selection.ne[0]);
    const auto& offsets   = cache.k_pages.records.page_offsets;
    const auto stride     = static_cast<std::int32_t>(offsets.ne[0]);
    const auto max_cap    = stride * kPagedKVPageSize;
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(width),
                    static_cast<unsigned>(batch));
    bf16_sparse_attention_kernel<<<grid, kSparseThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(cache.k_pages.data()),
        static_cast<const __half*>(cache.v_pages.data()),
        static_cast<const std::int64_t*>(offsets.data),
        valid_columns.data ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        kv_table_rows.data ? static_cast<const std::int32_t*>(kv_table_rows.data) : nullptr,
        static_cast<const std::int32_t*>(selection.data), stride, max_cap, width, q_heads,
        group_size, k_sel, scale, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops::detail
