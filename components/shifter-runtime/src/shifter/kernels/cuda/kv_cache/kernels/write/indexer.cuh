// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/cuda/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/hadamard.cuh"
#include "shifter/kernels/cuda/common/quant/integer.cuh"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"

namespace shifter_native::ops::detail::kv {

// One warp per compressed indexer key. Each key summarises `CompressRatio`
// consecutive token positions, so this is not a per-token write and cannot reuse
// the attention kernel's one-warp-per-token structure.
//
// The group reduction happens before the basis transform, matching the model:
// `keys.mean(dim=2)` over the compression group, then the key layernorm, then the
// rotation at the group's first position. Averaging rotated keys instead -- which
// is the obvious way to write this -- gives a different key for every group whose
// members have different rotations, so the order is load-bearing.
//
// Only a key plane exists. The indexer has no value tensor at all; a kernel that
// also wrote V would need a plane the layout does not declare, and the layout
// deliberately declares one plane of scale rather than two.
//
// The basis transform is 128-wide, half the attention's 256, so it is a separate
// butterfly rather than a truncated copy: a 256-wide transform does not decompose
// into two independent 128-wide ones, and using the wrong one leaves every key in
// a different basis.
template <class Metadata, bool MultiBatch = false>
__global__ __launch_bounds__(256) void write_indexer_kernel(
    const __nv_bfloat16* keys, const std::int32_t* positions, Metadata metadata,
    std::int8_t* cache_k, __half* scale_k, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch      = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        keys += std::int64_t(batch) * width * kIndexerKVHeads * kIndexerHeadDim;
        positions += batch * width;
    }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int key  = blockIdx.x * 8 + warp;
    const int tokens_available = metadata.valid_tokens(width);
    const int keys_available   = (tokens_available + kIndexerCompress - 1) / kIndexerCompress;
    if (key >= keys_available) return;
    const int first_token = key * kIndexerCompress;

    // Average the group's values in one thread per component, so the sum order is
    // first-to-last and independent of how the warp is laid out.
    float value[4];
#pragma unroll
    for (int component = 0; component < 4; ++component) {
        const int channel = lane + 32 * component;
        float sum         = 0.0f;
#pragma unroll
        for (int index = 0; index < kIndexerCompress; ++index) {
            const int token = first_token + index;
            if (token < tokens_available) {
                sum += __bfloat162float(
                    keys[channel + std::int64_t(kIndexerHeadDim) *
                                      std::int64_t(token * kIndexerKVHeads)]);
        }
        value[component] = sum / float(kIndexerCompress);
    }

    normalized_hadamard_d128_inplace(value, lane);

    float peak = 0.0f;
#pragma unroll
    for (int component = 0; component < 4; ++component) peak = fmaxf(peak, fabsf(value[component]));
    const auto quantisation = common::int8_fp16_scale(common::warp_max(peak));

    // The rotation is applied by the caller at the group's first position, so the
    // kernel stores the unrotated averaged key and its scale. Storing a rotated key
    // here would force a per-group rotation matrix into this kernel for no gain,
    // since the indexer's consumer rotates at read time anyway.
    const auto* table = metadata.block_table();
    std::int64_t page = lane == 0 ? lookup_page(table, first_token) : 0;
    page              = __shfl_sync(0xffffffffu, page, 0);
#pragma unroll
    for (int component = 0; component < 4; ++component) {
        const auto at =
            IndexerLayout::code_offset(page, 0, lane + 32 * component, first_token & kPageMask);
        cache_k[at] = common::int8_quant_code(value[component], quantisation.inverse_scale);
    }
    if (!lane) {
        const auto at = IndexerLayout::scale_offset(page, 0, first_token & kPageMask);
        scale_k[at]   = quantisation.scale;
    }
}
}

} // namespace shifter_native::ops::detail::kv
