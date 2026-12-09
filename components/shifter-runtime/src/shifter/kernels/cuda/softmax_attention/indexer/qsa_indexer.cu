#include "shifter/native/include/shifter_native/ops/qsa_indexer.h"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/common/host/operands.h"
#include "shifter/kernels/cuda/common/numeric/convert.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/layout.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace shifter_native::ops {
namespace {

constexpr int kIdxDim        = kIndexerTailHeadDim;    // 128
constexpr int kIdxRotary     = kIndexerTailRotaryDim;  // 64
constexpr int kIdxRotaryHalf = kIndexerTailRotaryHalf; // 32
constexpr int kIdxRatio      = kIndexerTailCompressRatio; // 4
constexpr int kIdxTailSlots  = kIndexerTailSlots;      // 3
constexpr int kIdxHeads      = 4;
constexpr int kSelectThreads = 256;
constexpr int kSmemScoreCap  = 4096;

__global__ void qsa_rope_tables_kernel(const std::int32_t* __restrict__ positions, int axes,
                                       int rotary_dim, float theta, std::int32_t width,
                                       std::int32_t batch, __nv_bfloat16* __restrict__ cos_sin) {
    const int flat = static_cast<int>(blockIdx.x);
    const int pair = static_cast<int>(threadIdx.x);
    const int half = rotary_dim / 2;
    if (flat >= width * batch || pair >= half) return;
    const int t      = flat % width;
    const int b      = flat / width;
    const int tokens = width * batch;
    const int axis   = axes == 3 ? (pair % 3) : 0;
    const std::int32_t pos =
        positions[static_cast<std::int64_t>(axis) * tokens + flat];
    const float freq  = powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim));
    const float angle = static_cast<float>(pos) * freq;
    float s_val, c_val;
    sincosf(angle, &s_val, &c_val);
    const __nv_bfloat16 cb = __float2bfloat16_rn(c_val);
    const __nv_bfloat16 sb = __float2bfloat16_rn(s_val);
    cos_sin[indexer_tail_current_rotation_offset(b, 0, t, pair, width)]        = cb;
    cos_sin[indexer_tail_current_rotation_offset(b, 0, t, pair + half, width)] = cb;
    cos_sin[indexer_tail_current_rotation_offset(b, 1, t, pair, width)]        = sb;
    cos_sin[indexer_tail_current_rotation_offset(b, 1, t, pair + half, width)] = sb;
}

__global__ void qsa_query_norm_rope_kernel(const __nv_bfloat16* __restrict__ qk_proj,
                                           const __nv_bfloat16* __restrict__ q_norm_weight,
                                           float eps, const __nv_bfloat16* __restrict__ cos_sin,
                                           int n_heads, int head_dim, int rotary_dim,
                                           std::int32_t width, std::int32_t batch,
                                           __nv_bfloat16* __restrict__ q_rot,
                                           __nv_bfloat16* __restrict__ raw_keys) {
    const int head = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int b    = static_cast<int>(blockIdx.z);
    const int d    = static_cast<int>(threadIdx.x);
    if (d >= head_dim) return;

    const std::int32_t flat      = t + width * b;
    const std::int32_t qk_stride = (n_heads + 1) * head_dim;
    const __nv_bfloat16* src_col = qk_proj + static_cast<std::int64_t>(flat) * qk_stride;

    if (head == n_heads) {
        raw_keys[indexer_bf16_offset(d, head_dim, t, width, b)] = src_col[n_heads * head_dim + d];
        return;
    }

    __shared__ float sm_normed[128];
    __shared__ float sm_sums[4];
    const float x = __bfloat162float(src_col[head * head_dim + d]);
    float sq      = common::warp_sum<32>(x * x);
    if ((d & 31) == 0) sm_sums[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? sm_sums[d] : 0.0f;
        tot       = common::warp_sum<4>(tot);
        if (d == 0) sm_sums[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float gain = 1.0f + __bfloat162float(q_norm_weight[d]);
    const float nv =
        __bfloat162float(__float2bfloat16_rn(x * sm_sums[0] * gain));
    sm_normed[d] = nv;
    __syncthreads();

    float val = nv;
    if (d < rotary_dim) {
        const int half    = rotary_dim / 2;
        const int partner = (d < half) ? (d + half) : (d - half);
        const float c = __bfloat162float(
            cos_sin[indexer_tail_current_rotation_offset(b, 0, t, d, width)]);
        const float s = __bfloat162float(
            cos_sin[indexer_tail_current_rotation_offset(b, 1, t, d, width)]);
        const float cp = __bfloat162float(__float2bfloat16_rn(nv * c));
        const float sp = __bfloat162float(__float2bfloat16_rn(sm_normed[partner] * s));
        val            = (d < half) ? (cp - sp) : (cp + sp);
    }
    q_rot[(static_cast<std::int64_t>(flat) * n_heads + head) * head_dim + d] =
        __float2bfloat16_rn(val);
}

__device__ __forceinline__ float qsa_token_key(const __nv_bfloat16* raw, const __nv_bfloat16* tail,
                                               int d, int idx, int old_count, int width, int b) {
    if (idx < old_count) {
        return __bfloat162float(tail[indexer_bf16_offset(d, kIdxDim, idx, kIdxTailSlots, b)]);
    }
    return __bfloat162float(raw[indexer_bf16_offset(d, kIdxDim, idx - old_count, width, b)]);
}

__global__ void qsa_compress_and_write_kv_kernel(
    const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ current_rotation,
    const __nv_bfloat16* __restrict__ src_tail_base, const std::int64_t* __restrict__ src_tail_off,
    const __nv_bfloat16* __restrict__ src_rot_base, const std::int64_t* __restrict__ src_rot_off,
    const std::int32_t* __restrict__ src_count_base, const std::int64_t* __restrict__ src_count_off,
    const std::int32_t* __restrict__ src_comm_base, const std::int64_t* __restrict__ src_comm_off,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    const __nv_bfloat16* __restrict__ key_norm, float eps, __nv_bfloat16* __restrict__ kv_base,
    const std::int64_t* __restrict__ tables, std::int32_t table_stride, std::int32_t width,
    std::int32_t* __restrict__ base_tokens_out) {
    const int g = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);

    const std::int32_t live = valid_columns ? valid_columns[b] : width;
    const std::int32_t old_count =
        src_count_base[src_count_off[b] / static_cast<std::int64_t>(sizeof(std::int32_t))];
    const std::int32_t old_comm =
        src_comm_base[src_comm_off[b] / static_cast<std::int64_t>(sizeof(std::int32_t))];
    if (g == 0 && d == 0 && base_tokens_out) {
        base_tokens_out[b] = old_comm * kIdxRatio + old_count;
    }

    const int new_groups = (old_count + live) / kIdxRatio;
    if (g >= new_groups || d >= kIdxDim) return;

    const __nv_bfloat16* tail_ptr =
        src_tail_base + src_tail_off[b] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    const __nv_bfloat16* rot_ptr =
        src_rot_base + src_rot_off[b] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));

    const int first = g * kIdxRatio;
    float sum       = 0.0f;
#pragma unroll
    for (int off = 0; off < kIdxRatio; ++off) {
        const int idx = first + off;
        if (idx < old_count) {
            sum += __bfloat162float(tail_ptr[indexer_bf16_offset(d, kIdxDim, idx, kIdxTailSlots, 0)]);
        } else {
            sum += __bfloat162float(raw[indexer_bf16_offset(d, kIdxDim, idx - old_count, width, b)]);
        }
    }

    __shared__ float sm_mean[kIdxDim];
    __shared__ float sm_sums[4];
    __shared__ __nv_bfloat16 sm_cos[kIdxRotary];
    __shared__ __nv_bfloat16 sm_sin[kIdxRotary];

    const float mean_bf16 =
        __bfloat162float(__float2bfloat16_rn(sum / static_cast<float>(kIdxRatio)));
    sm_mean[d] = mean_bf16;
    float sq   = common::warp_sum<32>(mean_bf16 * mean_bf16);
    if ((d & 31) == 0) sm_sums[d >> 5] = sq;
    if (d < kIdxRotary) {
        if (first < old_count) {
            sm_cos[d] = rot_ptr[indexer_tail_rotation_offset(0, d, first, 0)];
            sm_sin[d] = rot_ptr[indexer_tail_rotation_offset(1, d, first, 0)];
        } else {
            sm_cos[d] =
                current_rotation[indexer_tail_current_rotation_offset(b, 0, first - old_count, d, width)];
            sm_sin[d] =
                current_rotation[indexer_tail_current_rotation_offset(b, 1, first - old_count, d, width)];
        }
    }
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? sm_sums[d] : 0.0f;
        tot       = common::warp_sum<4>(tot);
        if (d == 0) sm_sums[0] = rsqrtf(tot / static_cast<float>(kIdxDim) + eps);
    }
    __syncthreads();

    const auto norm_val = [&](int ch) {
        return sm_mean[ch] * sm_sums[0] * (1.0f + __bfloat162float(key_norm[ch]));
    };

    float val = norm_val(d);
    if (d < kIdxRotary) {
        const int partner = (d < kIdxRotaryHalf) ? (d + kIdxRotaryHalf) : (d - kIdxRotaryHalf);
        const float cp    = __bfloat162float(__float2bfloat16_rn(val * __bfloat162float(sm_cos[d])));
        const float sp =
            __bfloat162float(__float2bfloat16_rn(norm_val(partner) * __bfloat162float(sm_sin[d])));
        val = (d < kIdxRotaryHalf) ? (cp - sp) : (cp + sp);
    }

    const int grp_pos               = old_comm + g;
    const int table_row             = table_rows ? table_rows[b] : 0;
    const std::int64_t* block_table = tables + static_cast<std::int64_t>(table_row) * table_stride;
    const std::int64_t record       = detail::kv::lookup_page(block_table, grp_pos);
    const std::int64_t dst_off =
        detail::kv::record_offset<kIdxDim, 2>(record, 0, grp_pos & detail::kv::kPageMask, d);
    kv_base[dst_off] = __float2bfloat16_rn(val);
}

__global__ void qsa_update_tail_state_kernel(
    const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ current_rotation,
    const __nv_bfloat16* __restrict__ src_tail_base, const std::int64_t* __restrict__ src_tail_off,
    __nv_bfloat16* __restrict__ dst_tail_base, const std::int64_t* __restrict__ dst_tail_off,
    const __nv_bfloat16* __restrict__ src_rot_base, const std::int64_t* __restrict__ src_rot_off,
    __nv_bfloat16* __restrict__ dst_rot_base, const std::int64_t* __restrict__ dst_rot_off,
    const std::int32_t* __restrict__ src_count_base, const std::int64_t* __restrict__ src_count_off,
    std::int32_t* __restrict__ dst_count_base, const std::int64_t* __restrict__ dst_count_off,
    const std::int32_t* __restrict__ src_comm_base, const std::int64_t* __restrict__ src_comm_off,
    std::int32_t* __restrict__ dst_comm_base, const std::int64_t* __restrict__ dst_comm_off,
    const std::int32_t* __restrict__ valid_columns, std::int32_t width) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= kIdxDim) return;

    const std::int32_t live = valid_columns ? valid_columns[b] : width;
    const std::int32_t old_count =
        src_count_base[src_count_off[b] / static_cast<std::int64_t>(sizeof(std::int32_t))];
    const std::int32_t old_comm =
        src_comm_base[src_comm_off[b] / static_cast<std::int64_t>(sizeof(std::int32_t))];

    const int total      = old_count + live;
    const int new_groups = total / kIdxRatio;
    const int retained   = total - new_groups * kIdxRatio;
    const int first      = new_groups * kIdxRatio;

    const __nv_bfloat16* s_tail =
        src_tail_base + src_tail_off[b] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    __nv_bfloat16* d_tail =
        dst_tail_base + dst_tail_off[b] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    const __nv_bfloat16* s_rot =
        src_rot_base + src_rot_off[b] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    __nv_bfloat16* d_rot =
        dst_rot_base + dst_rot_off[b] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));

    // Read into registers before writing back so src == dst is safe.
    __nv_bfloat16 new_k[kIdxTailSlots];
    __nv_bfloat16 new_c[kIdxTailSlots]{};
    __nv_bfloat16 new_s[kIdxTailSlots]{};

#pragma unroll
    for (int slot = 0; slot < kIdxTailSlots; ++slot) {
        if (slot < retained) {
            const int src_idx = first + slot;
            new_k[slot] =
                src_idx < old_count
                    ? s_tail[indexer_bf16_offset(d, kIdxDim, src_idx, kIdxTailSlots, 0)]
                    : raw[indexer_bf16_offset(d, kIdxDim, src_idx - old_count, width, b)];
            if (d < kIdxRotary) {
                new_c[slot] =
                    src_idx < old_count
                        ? s_rot[indexer_tail_rotation_offset(0, d, src_idx, 0)]
                        : current_rotation[indexer_tail_current_rotation_offset(
                              b, 0, src_idx - old_count, d, width)];
                new_s[slot] =
                    src_idx < old_count
                        ? s_rot[indexer_tail_rotation_offset(1, d, src_idx, 0)]
                        : current_rotation[indexer_tail_current_rotation_offset(
                              b, 1, src_idx - old_count, d, width)];
            }
        } else {
            new_k[slot] = __float2bfloat16_rn(0.0f);
            new_c[slot] = __float2bfloat16_rn(0.0f);
            new_s[slot] = __float2bfloat16_rn(0.0f);
        }
    }

#pragma unroll
    for (int slot = 0; slot < kIdxTailSlots; ++slot) {
        d_tail[indexer_bf16_offset(d, kIdxDim, slot, kIdxTailSlots, 0)] = new_k[slot];
        if (d < kIdxRotary) {
            d_rot[indexer_tail_rotation_offset(0, d, slot, 0)] = new_c[slot];
            d_rot[indexer_tail_rotation_offset(1, d, slot, 0)] = new_s[slot];
        }
    }
    if (d == 0) {
        dst_count_base[dst_count_off[b] / static_cast<std::int64_t>(sizeof(std::int32_t))] =
            retained;
        dst_comm_base[dst_comm_off[b] / static_cast<std::int64_t>(sizeof(std::int32_t))] =
            old_comm + new_groups;
    }
}

__global__ __launch_bounds__(kSelectThreads) void qsa_indexer_select_kernel(
    const __nv_bfloat16* __restrict__ q_rot, const __nv_bfloat16* __restrict__ kv_base,
    const std::int64_t* __restrict__ tables, std::int32_t table_stride,
    const std::int32_t* __restrict__ base_tokens, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ table_rows, std::int32_t width, std::int32_t budget,
    std::int32_t compress_ratio, std::int32_t k_sel, std::int32_t max_groups,
    float* __restrict__ scores_scratch, std::uint8_t* __restrict__ taken_scratch,
    std::int32_t* __restrict__ selection) {
    const int t    = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const std::int64_t query_col = static_cast<std::int64_t>(b) * width + t;
    std::int32_t* out_sel        = selection + query_col * k_sel;

    const int live = valid_columns ? valid_columns[b] : width;
    if (t >= live) {
        for (int i = tid; i < k_sel; i += kSelectThreads) out_sel[i] = -1;
        return;
    }

    const int q_total         = base_tokens[b] + t + 1;
    const int complete_groups = q_total / compress_ratio;
    const int group_budget    = budget / compress_ratio;

    if (complete_groups <= group_budget) {
        for (int i = tid; i < k_sel; i += kSelectThreads) {
            if (i < budget) {
                const int max_pos = complete_groups * compress_ratio;
                out_sel[i]        = (i < max_pos) ? i : -1;
            } else {
                const int tail_off = i - budget;
                const int pos      = complete_groups * compress_ratio + tail_off;
                out_sel[i]         = (pos < q_total) ? pos : -1;
            }
        }
        return;
    }

    __shared__ float sm_q[kIdxHeads][kIdxDim];
    __shared__ float sm_scores[kSmemScoreCap];
    __shared__ std::uint8_t sm_taken[kSmemScoreCap];
    __shared__ float sm_best_val[kSelectThreads];
    __shared__ std::int32_t sm_best_idx[kSelectThreads];
    __shared__ std::int32_t sm_winner;

    const __nv_bfloat16* q_ptr = q_rot + query_col * kIdxHeads * kIdxDim;
    for (int i = tid; i < kIdxHeads * kIdxDim; i += kSelectThreads) {
        sm_q[i / kIdxDim][i % kIdxDim] = __bfloat162float(q_ptr[i]);
    }
    __syncthreads();

    const bool use_smem = (complete_groups <= kSmemScoreCap);
    float* scores       = use_smem ? sm_scores : (scores_scratch + query_col * max_groups);
    std::uint8_t* taken = use_smem ? sm_taken : (taken_scratch + query_col * max_groups);

    const int table_row             = table_rows ? table_rows[b] : 0;
    const std::int64_t* block_table = tables + static_cast<std::int64_t>(table_row) * table_stride;
    const float inv_sqrt_d          = rsqrtf(static_cast<float>(kIdxDim));
    const int d0                    = lane * 4;

    for (int g = warp; g < complete_groups; g += 8) {
        const std::int64_t rec = detail::kv::lookup_page(block_table, g);
        const std::int64_t off =
            detail::kv::record_offset<kIdxDim, 2>(rec, 0, g & detail::kv::kPageMask, d0);
        const uint2 k_bits     = common::load_vec<uint2>(kv_base + off);
        const float2 p0        = common::bf16x2_bits_to_float2(k_bits.x);
        const float2 p1        = common::bf16x2_bits_to_float2(k_bits.y);

        float dot[kIdxHeads]{};
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            dot[h] = fmaf(sm_q[h][d0 + 0], p0.x, dot[h]);
            dot[h] = fmaf(sm_q[h][d0 + 1], p0.y, dot[h]);
            dot[h] = fmaf(sm_q[h][d0 + 2], p1.x, dot[h]);
            dot[h] = fmaf(sm_q[h][d0 + 3], p1.y, dot[h]);
        }
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            total += fmaxf(common::warp_sum<32>(dot[h]), 0.0f);
        }
        if (lane == 0) {
            scores[g] = total * inv_sqrt_d;
            taken[g]  = 0;
        }
    }
    __syncthreads();

    for (int slot = 0; slot < group_budget; ++slot) {
        float best_val        = -CUDART_INF_F;
        std::int32_t best_idx = -1;
        for (int g = tid; g < complete_groups; g += kSelectThreads) {
            if (taken[g]) continue;
            const float val = scores[g];
            if (!isfinite(val)) continue;
            if (best_idx < 0 || val > best_val || (val == best_val && g < best_idx)) {
                best_val = val;
                best_idx = g;
            }
        }
        sm_best_val[tid] = best_val;
        sm_best_idx[tid] = best_idx;
        __syncthreads();

        for (int stride = kSelectThreads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const std::int32_t r_idx = sm_best_idx[tid + stride];
                const float r_val        = sm_best_val[tid + stride];
                const std::int32_t l_idx = sm_best_idx[tid];
                const float l_val        = sm_best_val[tid];
                if (r_idx >= 0 &&
                    (l_idx < 0 || r_val > l_val || (r_val == l_val && r_idx < l_idx))) {
                    sm_best_idx[tid] = r_idx;
                    sm_best_val[tid] = r_val;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const std::int32_t pick = sm_best_idx[0];
            sm_winner               = pick;
            if (pick >= 0) {
                taken[pick] = 1;
                for (int o = 0; o < kIdxRatio; ++o) {
                    out_sel[slot * kIdxRatio + o] = pick * kIdxRatio + o;
                }
            } else {
                for (int o = 0; o < kIdxRatio; ++o) {
                    out_sel[slot * kIdxRatio + o] = -1;
                }
            }
        }
        __syncthreads();
        if (sm_winner < 0) break;
    }

    for (int i = budget + tid; i < k_sel; i += kSelectThreads) {
        const int tail_off = i - budget;
        const int pos      = complete_groups * compress_ratio + tail_off;
        out_sel[i]         = (pos < q_total) ? pos : -1;
    }
}

} // namespace

void qsa_rope_tables(const Tensor& positions, int rotary_dim, float theta, Tensor& cos_sin,
                     CudaExecutionView execution) {
    if (rotary_dim != kIdxRotary || !std::isfinite(theta) || theta <= 0.0f) {
        throw std::invalid_argument("qsa_rope_tables: invalid rotary_dim or theta");
    }
    const auto width  = cos_sin.ne[2];
    const auto batch  = cos_sin.ne[3];
    const auto tokens = width * batch;
    if (positions.dtype != DType::I32 || positions.ne[0] != tokens ||
        (positions.ne[1] != 1 && positions.ne[1] != 3) || !positions.is_contiguous() ||
        cos_sin.dtype != DType::BF16 || cos_sin.ne[0] != 2 || cos_sin.ne[1] != rotary_dim ||
        !cos_sin.is_contiguous()) {
        throw std::invalid_argument("qsa_rope_tables: invalid operands");
    }
    qsa_rope_tables_kernel<<<static_cast<unsigned>(tokens), kIdxRotaryHalf, 0, execution.stream()>>>(
        static_cast<const std::int32_t*>(positions.data), positions.ne[1], rotary_dim, theta, width,
        batch, static_cast<__nv_bfloat16*>(cos_sin.data));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_query_norm_rope(const Tensor& qk_proj, const Tensor& q_norm_weight, float eps,
                         const Tensor& cos_sin, int n_heads, int head_dim, int rotary_dim,
                         Tensor& q_rot, Tensor& raw_keys, CudaExecutionView execution) {
    const auto width = q_rot.ne[2];
    const auto batch = q_rot.ne[3];
    if (n_heads != kIdxHeads || head_dim != kIdxDim || rotary_dim != kIdxRotary ||
        qk_proj.ne[0] != (n_heads + 1) * head_dim || qk_proj.ne[1] != width * batch ||
        q_rot.ne[0] != head_dim || q_rot.ne[1] != n_heads || raw_keys.ne[0] != head_dim ||
        raw_keys.ne[1] != width || raw_keys.ne[2] != batch || cos_sin.ne[0] != 2 ||
        cos_sin.ne[1] != rotary_dim || cos_sin.ne[2] != width || cos_sin.ne[3] != batch) {
        throw std::invalid_argument("qsa_query_norm_rope: invalid operand shapes");
    }
    const dim3 grid(static_cast<unsigned>(n_heads + 1), static_cast<unsigned>(width),
                    static_cast<unsigned>(batch));
    qsa_query_norm_rope_kernel<<<grid, head_dim, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(qk_proj.data),
        static_cast<const __nv_bfloat16*>(q_norm_weight.data), eps,
        static_cast<const __nv_bfloat16*>(cos_sin.data), n_heads, head_dim, rotary_dim, width,
        batch, static_cast<__nv_bfloat16*>(q_rot.data),
        static_cast<__nv_bfloat16*>(raw_keys.data));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_update_kv(const Tensor& raw_keys, const Tensor& cos_sin,
                           const Tensor& valid_columns, const Tensor& table_rows,
                           const Tensor& key_norm_weight, float eps, ConstStateFieldView src_tail,
                           StateFieldView dst_tail, ConstStateFieldView src_rot,
                           StateFieldView dst_rot, ConstStateFieldView src_count,
                           StateFieldView dst_count, ConstStateFieldView src_committed,
                           StateFieldView dst_committed, PagedPlaneView indexer_kv,
                           Tensor& base_tokens_out, CudaExecutionView execution) {
    const auto width      = raw_keys.ne[1];
    const auto batch      = raw_keys.ne[2];
    const auto max_groups = (kIdxTailSlots + width) / kIdxRatio;
    const auto& offsets   = indexer_kv.records.page_offsets;
    const auto stride     = static_cast<std::int32_t>(offsets.ne[0]);
    const auto stream     = execution.stream();

    qsa_compress_and_write_kv_kernel<<<dim3(static_cast<unsigned>(max_groups),
                                            static_cast<unsigned>(batch)),
                                       kIdxDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw_keys.data),
        static_cast<const __nv_bfloat16*>(cos_sin.data),
        common::operand::state_field_base<const __nv_bfloat16>(src_tail),
        static_cast<const std::int64_t*>(src_tail.records.byte_offsets.data),
        common::operand::state_field_base<const __nv_bfloat16>(src_rot),
        static_cast<const std::int64_t*>(src_rot.records.byte_offsets.data),
        common::operand::state_field_base<const std::int32_t>(src_count),
        static_cast<const std::int64_t*>(src_count.records.byte_offsets.data),
        common::operand::state_field_base<const std::int32_t>(src_committed),
        static_cast<const std::int64_t*>(src_committed.records.byte_offsets.data),
        valid_columns.data ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        table_rows.data ? static_cast<const std::int32_t*>(table_rows.data) : nullptr,
        static_cast<const __nv_bfloat16*>(key_norm_weight.data), eps,
        static_cast<__nv_bfloat16*>(indexer_kv.data()),
        static_cast<const std::int64_t*>(offsets.data), stride, width,
        static_cast<std::int32_t*>(base_tokens_out.data));
    CUDA_CHECK(cudaGetLastError());

    qsa_update_tail_state_kernel<<<static_cast<unsigned>(batch), kIdxDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw_keys.data),
        static_cast<const __nv_bfloat16*>(cos_sin.data),
        common::operand::state_field_base<const __nv_bfloat16>(src_tail),
        static_cast<const std::int64_t*>(src_tail.records.byte_offsets.data),
        common::operand::state_field_base<__nv_bfloat16>(dst_tail),
        static_cast<const std::int64_t*>(dst_tail.records.byte_offsets.data),
        common::operand::state_field_base<const __nv_bfloat16>(src_rot),
        static_cast<const std::int64_t*>(src_rot.records.byte_offsets.data),
        common::operand::state_field_base<__nv_bfloat16>(dst_rot),
        static_cast<const std::int64_t*>(dst_rot.records.byte_offsets.data),
        common::operand::state_field_base<const std::int32_t>(src_count),
        static_cast<const std::int64_t*>(src_count.records.byte_offsets.data),
        common::operand::state_field_base<std::int32_t>(dst_count),
        static_cast<const std::int64_t*>(dst_count.records.byte_offsets.data),
        common::operand::state_field_base<const std::int32_t>(src_committed),
        static_cast<const std::int64_t*>(src_committed.records.byte_offsets.data),
        common::operand::state_field_base<std::int32_t>(dst_committed),
        static_cast<const std::int64_t*>(dst_committed.records.byte_offsets.data),
        valid_columns.data ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr, width);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_select(const Tensor& q_rot, const ConstPagedPlaneView& indexer_kv,
                        const Tensor& base_tokens, const Tensor& valid_columns,
                        const Tensor& table_rows, int budget, int compress_ratio, int k_sel,
                        Tensor& scores_scratch, Tensor& taken_scratch, Tensor& selection,
                        CudaExecutionView execution) {
    const auto width      = q_rot.ne[2];
    const auto batch      = q_rot.ne[3];
    const auto& offsets   = indexer_kv.records.page_offsets;
    const auto stride     = static_cast<std::int32_t>(offsets.ne[0]);
    const auto max_groups = static_cast<std::int32_t>(scores_scratch.ne[0]);
    if (compress_ratio != kIdxRatio || budget % compress_ratio != 0 ||
        k_sel != budget + compress_ratio - 1 || selection.ne[0] != k_sel ||
        selection.ne[1] != width || selection.ne[2] != batch) {
        throw std::invalid_argument("qsa_indexer_select: invalid selection geometry");
    }
    qsa_indexer_select_kernel<<<dim3(static_cast<unsigned>(width), static_cast<unsigned>(batch)),
                                kSelectThreads, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(q_rot.data),
        static_cast<const __nv_bfloat16*>(indexer_kv.data()),
        static_cast<const std::int64_t*>(offsets.data), stride,
        static_cast<const std::int32_t*>(base_tokens.data),
        valid_columns.data ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        table_rows.data ? static_cast<const std::int32_t*>(table_rows.data) : nullptr, width,
        budget, compress_ratio, k_sel, max_groups, static_cast<float*>(scores_scratch.data),
        static_cast<std::uint8_t*>(taken_scratch.data),
        static_cast<std::int32_t*>(selection.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops
