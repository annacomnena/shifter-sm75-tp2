// Host-only inspection of Qwen3.5's planned keys-only indexer cache geometry.
#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"
#include "shifter/recipes/types/cuda/native/core/paged_kv_geometry.h"

#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
using namespace shifter_native;
using namespace shifter_native::models::qwen3_5;

namespace {

DecoderStateSpec decoder_spec(std::uint32_t capacity, std::uint32_t indexer_layers,
                              std::uint32_t compress_ratio, std::uint32_t mtp_indexer_layers = 0) {
    return {
        .full_attention_layers = 10,
        .capacity = capacity,
        .kv_heads = 2,
        .attention_head_dim = 256,
        .kv_storage = KvCacheStorage::BFloat16,
        .kv_table_rows = 2,
        .indexer_layers = indexer_layers,
        .mtp_indexer_layers = mtp_indexer_layers,
        .indexer_compress_ratio = compress_ratio,
        .indexer_head_dim = 128,
    };
}

py::dict inspect(std::uint32_t capacity, std::uint32_t indexer_layers,
                 std::uint32_t compress_ratio, std::uint32_t mtp_indexer_layers = 0) {
    const auto spec = decoder_spec(capacity, indexer_layers, compress_ratio,
                                   mtp_indexer_layers);
    LayoutBuilder builder;
    const auto layout = plan_decoder_state(builder, spec);
    const auto& text = layout.text_kv;
    const bool expected_indexer = indexer_layers != 0;

    py::dict result;
    result["source_capacity"] = capacity;
    result["text_planes"] = text.pages.planes.size();
    result["text_pages"] = text.execution_tables.spec.logical_page_capacity;
    result["page_positions"] = kPagedKVPageSize;
    result["indexer_pages"] = 0U;
    result["indexer_positions"] = 0U;
    result["indexer_planes"] = 0U;
    result["indexer_position_unit"] = "";
    result["indexer_source_tokens_per_position"] = py::none();
    result["mtp_indexer_layers"] = 0U;

    if (expected_indexer) {
        if (compress_ratio == 0)
            throw std::logic_error("indexer compression ratio is zero");
        if (!layout.indexer_kv)
            throw std::logic_error("indexer layout is absent");
        const auto& indexer = *layout.indexer_kv;
        if (indexer.layers != indexer_layers ||
            indexer.pages.planes.size() != indexer_layers)
            throw std::logic_error("indexer keys-only layer inventory is inconsistent");
        if (indexer.pages.planes.front().tensor.dtype != DType::BF16 ||
            indexer.pages.planes.front().tensor.shape[0] != 128 ||
            indexer.pages.planes.front().tensor.shape[2] != 1)
            throw std::logic_error("indexer keys-only plane geometry is inconsistent");
        const auto expected_positions =
            capacity / compress_ratio + (capacity % compress_ratio != 0);
        if (indexer.max_context != expected_positions ||
            indexer.source_tokens_per_position != compress_ratio)
            throw std::logic_error("indexer compressed position scale is inconsistent");
        result["indexer_pages"] =
            indexer.execution_tables.spec.logical_page_capacity;
        result["indexer_positions"] = indexer.max_context;
        result["indexer_planes"] = indexer.pages.planes.size();
        result["indexer_position_unit"] = "compressed_group";
        result["indexer_source_tokens_per_position"] =
            indexer.source_tokens_per_position;
    }
    if (mtp_indexer_layers) {
        if (!layout.mtp_indexer_kv ||
            layout.mtp_indexer_kv->layers != mtp_indexer_layers ||
            layout.mtp_indexer_kv->source_tokens_per_position != compress_ratio ||
            layout.mtp_indexer_kv->max_context !=
                (capacity / compress_ratio + (capacity % compress_ratio != 0))) {
            throw std::logic_error("MTP indexer layout is absent or inconsistent");
        }
        result["mtp_indexer_layers"] = layout.mtp_indexer_kv->layers;
        result["mtp_indexer_source_tokens_per_position"] =
            layout.mtp_indexer_kv->source_tokens_per_position;
    }
    return result;
}
} // namespace

PYBIND11_MODULE(_indexer_cache_lifecycle_probe, module) {
    module.def("inspect", &inspect, py::arg("capacity"), py::arg("indexer_layers"),
               py::arg("compress_ratio"), py::arg("mtp_indexer_layers") = 0);
}
