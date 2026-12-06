// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"

#include <cstdint>

namespace shifter_native::ops::detail::indexer {

// The consumer's two kernels: score the compressed groups, then take the top-k.
// They are separate because the second needs every score visible to one block,
// while the first parallelises across groups. Fusing them would make the scoring
// kernel cooperate across blocks for a reduction it does not otherwise need.
//
// Scores stay float32 although the cache is int8. Scoring is a dot product over
// 128 channels of four heads and the ReLU-sum rarely cancels, so rounding to BF16
// before the top-k can reorder two nearly equal groups and change which keys
// attention reads -- a difference invisible in the magnitude and visible in every
// downstream attention result.

inline constexpr int kIndexerHeads    = 4;
inline constexpr int kIndexerKvHeads  = 1;
inline constexpr int kIndexerHeadDim  = 128;
inline constexpr int kIndexerCompress = 4;

// One block per group, one warp per head. Each warp reduces its own head's
// products, so the four sums stay independent until the combine -- summing inside
// one warp would serialise four reductions that are otherwise parallel.
//
// The ReLU applies per product, before the reduction: `relu(sum(p))` is a
// different function from `sum(relu(p))` and the model specifies the latter.
template <int Heads, int Dim>
__global__ __launch_bounds__(Heads * 32) void indexer_score_kernel(
    const float* query, const std::int8_t* keys, const float* key_scales, float* scores,
    int groups) {
    const int group = blockIdx.x;
    if (group >= groups) return;
    const int head = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (head >= Heads) return;

    const auto* query_head = query + std::int64_t(head) * Dim;
    const auto* key_row    = keys + std::int64_t(group) * Dim;
    const float key_scale  = key_scales[group];

    // The reduction is the dot product first and the ReLU after it: the model
    // computes `relu(q @ k^T).sum(heads)`, which is one ReLU per (head, group) pair,
    // not one per channel. Applying the ReLU before the reduction -- the natural
    // way to keep the accumulation non-negative -- computes a different function
    // entirely, and on this geometry the two differ by a factor that depends on the
    // data rather than a constant.
    float partial = 0.0f;
#pragma unroll
    for (int channel = lane; channel < Dim; channel += 32) {
        partial += query_head[channel] * (float(key_row[channel]) * key_scale);
    }
    // Reduce the dot product over the warp first, then ReLU once for this head.
    const float head_sum = fmaxf(common::warp_sum<32>(partial), 0.0f);

    __shared__ float head_totals[Heads];
    if (lane == 0) head_totals[head] = head_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int index = 0; index < Heads; ++index) total += head_totals[index];
        // Divided once at the end. Dividing each head then summing differs in the
        // last bits from summing then dividing, and the model divides once.
        scores[group] = total * rsqrtf(float(Dim));
    }
}

// Top-k over one query's scores in a single block.
//
// Selection is highest score, ties resolved by lowest group index, and the output
// padded with -1 when fewer groups than the budget exist. The -1 matters: it is
// the marker `ranks_to_kv` preserves rather than treating as index negative one.
//
// Non-candidate groups arrive as -inf, so the scan skips non-finite values. A scan
// that ignored finiteness would select them once the budget exceeded the
// candidate count.
//
// Each pass reduces a per-thread candidate rather than updating shared
// best-value/best-index from every thread. That update is a data race, and its
// winner decides which keys attention reads, so the reduction compares
// (value, index) pairs: higher value wins and a tie goes to the lower index.
//
// Candidates are scanned from `floor_index + 1` onward because the order is
// strictly increasing. That makes "already emitted" a single comparison against
// the previous choice rather than a taken-set, and it is what keeps a tie from
// re-emitting the same group forever.
template <int Threads>
__global__ __launch_bounds__(Threads) void indexer_topk_kernel(
    const float* scores, int groups, int group_budget, std::int32_t* selected, int queries,
    std::int32_t* scratch, std::int32_t* taken) {
    const int query = blockIdx.x;
    if (query >= queries) return;
    const auto* row = scores + std::int64_t(query) * groups;
    auto* out       = selected + std::int64_t(query) * group_budget;
    auto* chosen    = scratch + std::int64_t(query) * Threads;
    auto* picked    = taken + std::int64_t(query) * groups;

    for (int group = threadIdx.x; group < groups; group += Threads) picked[group] = 0;
    for (int slot = threadIdx.x; slot < group_budget; slot += Threads) out[slot] = -1;
    __syncthreads();

    for (int slot = 0; slot < group_budget; ++slot) {
        std::int32_t pick = -1;
        for (int group = threadIdx.x; group < groups; group += Threads) {
            if (picked[group]) continue;
            const float value = row[group];
            if (!isfinite(value)) continue;
            if (pick < 0 || value > row[pick]) pick = group;
        }
        chosen[threadIdx.x] = pick;
        __syncthreads();

        // Compare pairs so a tie resolves by the lower index rather than by which
        // thread happened to write last. A taken-set is required here because the
        // selection is not monotone in index -- the highest scorer may be anywhere --
        // so excluding the previous pick by starting past it would drop every group
        // below it.
        for (int stride = Threads / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                const std::int32_t left  = chosen[threadIdx.x];
                const std::int32_t right = chosen[threadIdx.x + stride];
                const bool take_right =
                    right >= 0 && (left < 0 || row[right] > row[left] ||
                                   (row[right] == row[left] && right < left));
                if (take_right) chosen[threadIdx.x] = right;
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            const std::int32_t result = chosen[0];
            if (result >= 0) {
                out[slot]       = result;
                picked[result]  = 1;
            }
        }
        __syncthreads();
        if (chosen[0] < 0) return;
    }
}

// Ranks to physical KV indices: `searchsorted(mask, rank, right=True) - 1 + mask[0]`.
//
// A binary search per rank rather than a shared scan because the ranks are not
// sorted -- `expand_groups` emits group_size consecutive ranks per selected group,
// and the selected groups are ordered by score, so the rank sequence runs both ways.
//
// `-1` stays `-1` instead of being searched: it is the absent marker, and looking
// it up would return the position of the mask's first element, which is a real key.
//
// The `+ mask[0]` term is the negative prefix of a packed mask. Leaving it out is
// invisible when the prefix is zero and wrong whenever it is not, which is why it is
// written as part of the search rather than as a post-pass.
template <int Threads>
__global__ __launch_bounds__(Threads) void indexer_ranks_to_kv_kernel(
    const std::int32_t* ranks, const std::int32_t* cumulative, int mask_length,
    std::int32_t* out, int count) {
    const int prefix = cumulative[0];
    for (int index = threadIdx.x + blockIdx.x * Threads; index < count;
         index += blockDim.x * gridDim.x) {
        const std::int32_t rank = ranks[index];
        if (rank < 0) {
            out[index] = -1;
            continue;
        }
        // Lower bound for the first element strictly greater than `rank`.
        int low  = 0;
        int high = mask_length;
        while (low < high) {
            const int mid = low + (high - low) / 2;
            if (cumulative[mid] <= rank) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        // `low` is the count of elements <= rank, so `low - 1` is the boundary.
        out[index] = low - 1 + prefix;
    }
}

// Each selected group expands to `group_size` consecutive ranks, padded to the
// budget with -1.
//
// A -1 group must stay -1 rather than becoming -1 + offset: the arithmetic would
// quietly turn the absent marker into three real positions, and attention would read
// keys nobody selected.
//
// Written as its own kernel because it is a pure mapping with no reduction and no
// order, so it belongs in the same band as the rank search rather than nested in
// the selection.
template <int GroupSize>
__global__ void indexer_expand_groups_kernel(
    const std::int32_t* groups, int selected_count, std::int32_t* ranks, int budget) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < budget;
         index += blockDim.x * gridDim.x) {
        const int group_slot = index / GroupSize;
        const int offset     = index % GroupSize;
        if (group_slot >= selected_count) {
            ranks[index] = -1;
            continue;
        }
        const std::int32_t group = groups[group_slot];
        ranks[index] = group < 0 ? -1 : group * GroupSize + offset;
    }
}
}
