#pragma once

#include "shifter/native/include/shifter_native/ops/softmax_attention.h"

#include <cstdint>

namespace shifter_native::ops {

/**
 * Append K/V for B independent rows and compute causal sparse grouped-query attention
 * over caller-supplied physical KV cache positions.
 *
 * geometry must have head_dim=256 and valid query_heads % kv_heads == 0 (including 8/1 and 16/2).
 * q/out are contiguous BF16 [D, Hq, W, B], k/v are contiguous BF16 [D, Hkv, W, B],
 * positions is contiguous device I32 [W, B], kv_table_rows is contiguous device I32 [B],
 * valid_columns is empty or contiguous device I32 [B],
 * selection is contiguous device I32 [K_sel, W, B] where negative entries (< 0) act as -inf padding
 * and non-negative entries address physical KV cache positions.
 * cache must use KvCacheStorage::BFloat16.
 */
void sparse_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, const Tensor& selection,
                              AttentionHeadGeometry geometry, float scale,
                              PagedKVBatchLayerView cache, MemoryArena& workspace, Tensor& out,
                              CudaExecutionView execution);

} // namespace shifter_native::ops
