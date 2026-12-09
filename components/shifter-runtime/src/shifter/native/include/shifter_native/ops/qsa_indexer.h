#pragma once

#include "shifter/native/include/shifter_native/ops/indexer_tail.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/paged_kv_cache.h"
#include "shifter/recipes/types/cuda/native/core/record_view.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <cstdint>

namespace shifter_native::ops {

void qsa_rope_tables(const Tensor& positions, int rotary_dim, float theta, Tensor& cos_sin,
                     CudaExecutionView execution);

void qsa_query_norm_rope(const Tensor& qk_proj, const Tensor& q_norm_weight, float eps,
                         const Tensor& cos_sin, int n_heads, int head_dim, int rotary_dim,
                         Tensor& q_rot, Tensor& raw_keys, CudaExecutionView execution);

void qsa_indexer_update_kv(const Tensor& raw_keys, const Tensor& cos_sin,
                           const Tensor& valid_columns, const Tensor& table_rows,
                           const Tensor& key_norm_weight, float eps, ConstStateFieldView src_tail,
                           StateFieldView dst_tail, ConstStateFieldView src_rot,
                           StateFieldView dst_rot, ConstStateFieldView src_count,
                           StateFieldView dst_count, ConstStateFieldView src_committed,
                           StateFieldView dst_committed, PagedPlaneView indexer_kv,
                           Tensor& base_tokens_out, CudaExecutionView execution);

void qsa_indexer_select(const Tensor& q_rot, const ConstPagedPlaneView& indexer_kv,
                        const Tensor& base_tokens, const Tensor& valid_columns,
                        const Tensor& table_rows, int budget, int compress_ratio, int k_sel,
                        Tensor& scores_scratch, Tensor& taken_scratch, Tensor& selection,
                        CudaExecutionView execution);

} // namespace shifter_native::ops
