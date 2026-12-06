// SPDX-License-Identifier: Apache-2.0
// The indexer's packed-record write, kept separate from the attention path.
//
// `launch_paged_write` cannot serve this cache and does not pretend to: every
// instance it selects is named `*256`, `geometry_dispatch` accepts only 2 or 4 heads,
// and its `arguments()` binds both a key and a value plane. The indexer is 128-wide,
// has one head, and has no value plane at all -- a value pointer here would be
// either null or a write into storage the layout never declares.
//
// Rather than widening the attention dispatch to cover a shape with different
// dimensionality, head count and plane count, this is a second entry point with its
// own kernel. The two share the page-record convention (a table of byte offsets, a
// 64-token page, a per-row scale plane) because they share the paged allocator, and
// that is the only thing they share.
#pragma once

#include "shifter/native/include/shifter_native/ops/kv_cache_append.h"
#include "shifter/kernels/cuda/kv_cache/kernels/write/indexer.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace shifter_native::ops::detail::kv {

struct IndexerWriteArguments {
    const __nv_bfloat16* keys;
    const std::int32_t* positions;
    void* cache_key;
    void* key_scales;
    int width;
    int batch;
};

inline IndexerWriteArguments indexer_arguments(const Tensor& keys, const Tensor& positions,
                                               PagedKVLayerView cache) {
    return {static_cast<const __nv_bfloat16*>(keys.data),
            static_cast<const std::int32_t*>(positions.data), cache.k_pages.data(),
            cache.k_scale_pages.data(), keys.ne[2], keys.ne[3]};
}

// One warp per compressed key, eight keys per block. The grid is sized from the
// token width rather than the key count because the kernel derives keys from
// valid_tokens, and a launch that assumed ceil(width/4) keys would ignore the
// masked-prefix case where fewer tokens are valid than the width suggests.
template <class Metadata>
inline void launch_indexer_write(const IndexerWriteArguments& a, Metadata metadata,
                                 cudaStream_t stream) {
    const dim3 grid(1 + (a.width - 1) / 32, 1, a.batch);
    write_indexer_kernel<Metadata><<<grid, 256, 0, stream>>>(
        a.keys, a.positions, metadata, static_cast<std::int8_t*>(a.cache_key),
        static_cast<__half*>(a.key_scales), a.width);
}

inline void launch_indexer_write(const Tensor& keys, const Tensor& positions,
                                 PagedKVLayerView cache, bool masked, cudaStream_t stream) {
    const auto a = indexer_arguments(keys, positions, cache);
    if (masked) {
        // BatchMetadata needs a valid_columns tensor that this entry point does not
        // receive; refusing is better than writing keys for positions that are padding.
        throw std::invalid_argument(
            "indexer write: masked input requires an explicit valid-columns path");
    }
    launch_indexer_write(a, DirectMetadata{static_cast<const std::int64_t*>(
                            cache.k_pages.records.page_offsets.data)},
                         stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops::detail::kv
