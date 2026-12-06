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
                                 PagedKVLayerView cache, cudaStream_t stream) {
    const auto a = indexer_arguments(keys, positions, cache);
    launch_indexer_write(a, DirectMetadata{static_cast<const std::int64_t*>(
                            cache.k_pages.records.page_offsets.data)},
                         stream);
    CUDA_CHECK(cudaGetLastError());
}

// Masked: fewer tokens are valid than the width suggests, so the key count comes
// from `valid_tokens` rather than from the launch geometry. The kernel already
// reads it that way, which is why this is a metadata change and not a second
// kernel -- the direct path was the one that assumed every position is real.
//
// The table is selected per batch row, so a packed batch resolves each sequence's
// keys against its own page table. `counts` carries the per-batch valid token
// counts, which is what makes the key count come from real tokens rather than from
// the width.
inline void launch_indexer_write_masked(const Tensor& keys, const Tensor& positions,
                                        const Tensor& counts, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream) {
    if (keys.dtype != DType::BF16) {
        throw std::invalid_argument("indexer write: keys must be BF16");
    }
    if (counts.dtype != DType::I32 || table_rows.dtype != DType::I32) {
        throw std::invalid_argument("indexer write: counts and table_rows must be I32");
    }
    if (keys.ne[3] < 1) {
        throw std::invalid_argument("indexer write: batch must be positive");
    }
    const auto& offsets = cache.k_pages.records.page_offsets;
    if (offsets.ne[0] % keys.ne[3] != 0) {
        throw std::invalid_argument(
            "indexer write: table row count is not a multiple of the batch");
    }
    const auto a = IndexerWriteArguments{
        static_cast<const __nv_bfloat16*>(keys.data),
        static_cast<const std::int32_t*>(positions.data), cache.k_pages.data(),
        cache.k_scale_pages.data(), keys.ne[2], keys.ne[3]};
    const BatchMetadata<true> metadata{
        static_cast<const std::int64_t*>(offsets.data),
        static_cast<const std::int32_t*>(counts.data),
        static_cast<const std::int32_t*>(table_rows.data), offsets.ne[0] / keys.ne[3]};
    launch_indexer_write(a, metadata, stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops::detail::kv
