#include "shifter/native/include/shifter_native/ops/sparse_softmax_attention.h"
#include "shifter/kernels/cuda/common/host/operands.h"
#include "shifter/kernels/cuda/kv_cache/kernels/write.h"
#include "shifter/recipes/types/cuda/native/core/paged_kv_storage.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops {
namespace detail {
void launch_bf16_sparse_attention(const Tensor& q, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows, const Tensor& selection,
                                  AttentionHeadGeometry geometry, float scale,
                                  const PagedKVBatchLayerView& cache, cudaStream_t stream,
                                  Tensor& out);
} // namespace detail

void sparse_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, const Tensor& selection,
                              AttentionHeadGeometry geometry, float scale,
                              PagedKVBatchLayerView cache, MemoryArena& workspace, Tensor& out,
                              CudaExecutionView execution) {
    constexpr const char* op = "sparse_softmax_attention";
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("sparse_softmax_attention: workspace belongs to another device");
    }
    if (!valid_attention_head_geometry(geometry) || geometry.head_dim != 256 ||
        (geometry.query_heads % geometry.kv_heads) != 0) {
        throw std::invalid_argument("sparse_softmax_attention: unsupported head geometry");
    }
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        throw std::invalid_argument("sparse_softmax_attention: invalid scale");
    }
    if (cache.storage != KvCacheStorage::BFloat16 || cache.head_dim != 256 ||
        cache.num_kv_heads != geometry.kv_heads) {
        throw std::invalid_argument("sparse_softmax_attention: requires BF16 D256 KV cache");
    }
    common::operand::device(cache.device(), execution.device(), op, "cache");
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (width <= 0 || batch <= 0 || selection.ne[0] <= 0) {
        throw std::invalid_argument("sparse_softmax_attention: invalid extents");
    }
    common::operand::shape(q, {256, geometry.query_heads, width, batch}, op, "q");
    common::operand::shape(out, {256, geometry.query_heads, width, batch}, op, "out");
    common::operand::shape(k, {256, geometry.kv_heads, width, batch}, op, "k");
    common::operand::shape(v, {256, geometry.kv_heads, width, batch}, op, "v");
    common::operand::shape(positions, {width, batch, 1, 1}, op, "positions");
    common::operand::shape(selection, {selection.ne[0], width, batch, 1}, op, "selection");
    if (valid_columns.data)
        common::operand::shape(valid_columns, {batch, 1, 1, 1}, op, "valid_columns");
    if (kv_table_rows.data)
        common::operand::shape(kv_table_rows, {batch, 1, 1, 1}, op, "kv_table_rows");

    const Tensor* bf16_tensors[] = {&q, &k, &v, &out};
    for (const Tensor* t : bf16_tensors) {
        if (t->dtype != DType::BF16 || !t->is_contiguous() || t->device != execution.device() ||
            !t->data || !common::operand::aligned(t->data, 16)) {
            throw std::invalid_argument("sparse_softmax_attention: invalid BF16 aligned tensor");
        }
    }
    for (const auto* t : {&positions, &selection}) {
        if (t->dtype != DType::I32 || !t->is_contiguous() || t->device != execution.device() ||
            !t->data) {
            throw std::invalid_argument("sparse_softmax_attention: invalid I32 tensor");
        }
    }
    if (valid_columns.data && (valid_columns.dtype != DType::I32 ||
                               !valid_columns.is_contiguous() ||
                               valid_columns.device != execution.device())) {
        throw std::invalid_argument("sparse_softmax_attention: invalid valid_columns");
    }
    if (kv_table_rows.data && (kv_table_rows.dtype != DType::I32 ||
                               !kv_table_rows.is_contiguous() ||
                               kv_table_rows.device != execution.device())) {
        throw std::invalid_argument("sparse_softmax_attention: invalid kv_table_rows");
    }

    const auto& offsets = cache.k_pages.records.page_offsets;
    if (offsets.ne[0] <= 0 || offsets.ne[1] <= 0 ||
        cache.k_pages.records.page_tokens != kPagedKVPageSize) {
        throw std::invalid_argument("sparse_softmax_attention: invalid paged cache");
    }
    const auto write_inst = batch > 1 ? detail::kv::PagedWriteInstance::BatchRows256
                                      : detail::kv::PagedWriteInstance::Copy128;
    detail::kv::launch_paged_write(write_inst, k, v, positions, valid_columns, kv_table_rows, cache,
                                   execution.stream());
    detail::launch_bf16_sparse_attention(q, valid_columns, kv_table_rows, selection, geometry,
                                         scale, cache, execution.stream(), out);
}

} // namespace shifter_native::ops
