// SPDX-License-Identifier: Apache-2.0
#include "shifter/recipes/shifter/qwen3_5/native/program/resources.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"

#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
using namespace shifter_native;
using namespace shifter_native::models::qwen3_5;

namespace {

ResourceSpec fixture_spec(uint32_t indexer_layers, uint32_t concurrency) {
    ResourceSpec spec;
    spec.decoder = {
        .full_attention_layers = indexer_layers,
        .capacity = 512,
        .kv_heads = 2,
        .attention_head_dim = 256,
        .kv_storage = KvCacheStorage::BFloat16,
        .kv_table_rows = static_cast<int32_t>(concurrency),
        .indexer_layers = indexer_layers,
        .mtp_indexer_layers = 1,
        .indexer_compress_ratio = 4,
        .indexer_head_dim = 128,
    };
    spec.state_images.linear = LinearAttentionStateSpec{
        .layers = 1,
        .conv_channels = 1,
        .conv_width = 1,
        .value_heads = 1,
        .value_head_dim = 1,
        .key_head_dim = 1,
    };
    spec.state_images.indexer_tail = IndexerTailStateSpec{
        .layers = indexer_layers,
        .max_concurrency = concurrency,
        .head_dim = 128,
        .compress_ratio = 4,
        .rotary_dim = 64,
    };
    spec.state_images.mtp_indexer_tail = spec.state_images.indexer_tail;
    spec.state_images.mtp_indexer_tail->layers = 1;
    spec.state_images.hidden = 128;
    spec.frame.hidden = 128;
    spec.frame.output_rows = 128;
    spec.frame.public_tokens = 1;
    spec.frame.prefill_chunk = 128;
    spec.frame.batch_capacity = concurrency;
    spec.context_bytes = 1 << 20;
    spec.host_context_bytes = 1 << 20;
    return spec;
}

py::dict inspect(uint32_t layers, uint32_t concurrency) {
    const auto spec = fixture_spec(layers, concurrency);
    const auto layout = plan_resources(spec);
    if (!layout.decoder.indexer_kv) {
        throw std::logic_error("planned indexer cache is absent");
    }
    const auto& indexer = *layout.decoder.indexer_kv;
    if (indexer.layers != layers ||
        indexer.pages.planes.size() != indexer.layers ||
        indexer.pages.planes.empty()) {
        throw std::logic_error("planned indexer layer plane inventory is inconsistent");
    }
    if (!layout.decoder.mtp_indexer_kv) {
        throw std::logic_error("planned MTP indexer cache is absent");
    }
    const auto& mtp_indexer = *layout.decoder.mtp_indexer_kv;
    if (mtp_indexer.layers != 1 || mtp_indexer.pages.planes.size() != 1) {
        throw std::logic_error("planned MTP indexer cache is independent");
    }
    for (const auto& plane : indexer.pages.planes) {
        if (plane.tensor.dtype != DType::BF16 ||
            plane.tensor.shape[0] != 128 || plane.tensor.shape[2] != 1) {
            throw std::logic_error("planned indexer plane geometry is inconsistent");
        }
    }

    const auto& state = layout.state_images;
    if (!state.indexer_tail || !state.indexer_tail_rotation || !state.indexer_tail_count ||
        !state.indexer_committed_groups) {
        throw std::logic_error("planned indexer StateImage is incomplete");
    }
    if (!state.has_mtp_indexer()) {
        throw std::logic_error("planned MTP indexer StateImage is incomplete");
    }
    const auto field_layers = [&](StateField field) {
        return state.images.fields.at(field.index).layers;
    };
    if (field_layers(*state.indexer_tail) != layers ||
        field_layers(*state.indexer_tail_rotation) != layers ||
        field_layers(*state.indexer_tail_count) != layers ||
        field_layers(*state.indexer_committed_groups) != layers) {
        throw std::logic_error("planned indexer StateImage layer inventory is inconsistent");
    }

    // A nonempty CPU range validates and binds the planned StateImage fields.
    HostBuffer image(static_cast<std::size_t>(state.images.image_bytes));
    HostBuffer offsets(sizeof(std::int64_t));
    static_cast<std::int64_t*>(offsets.data())[0] = 0;
    Tensor offset_tensor(offsets.span(), DType::I64, {1});
    StateImageStorage storage(image.span(), state.images);
    const auto tail = storage.field(*state.indexer_tail, offset_tensor);
    const auto rotation = storage.field(*state.indexer_tail_rotation, offset_tensor);
    const auto tail_count = storage.field(*state.indexer_tail_count, offset_tensor);
    const auto committed = storage.field(*state.indexer_committed_groups, offset_tensor);
    const auto tail_0 = tail.tensor(0, 0);
    const auto tail_2 = tail.tensor(0, layers - 1);
    const auto rotation_0 = rotation.tensor(0, 0);
    const auto tail_count_0 = tail_count.tensor(0, 0);
    const auto committed_0 = committed.tensor(0, 0);
    const auto committed_2 = committed.tensor(0, layers - 1);

    if (tail_0.ne[0] != 128 || tail_0.ne[1] != 3 ||
        tail_0.ne[2] != 1 || tail_0.ne[3] != 1 ||
        tail_2.ne[1] != 3 || tail_2.ne[2] != 1 || tail_2.ne[3] != 1 ||
        rotation_0.ne[0] != 2 || rotation_0.ne[1] != 64 ||
        rotation_0.ne[2] != 3 || rotation_0.ne[3] != 1 ||
        tail_count_0.ne[0] != 1 || tail_count_0.ne[1] != 1 ||
        tail_count_0.ne[2] != 1 || tail_count_0.ne[3] != 1 ||
        tail_count_0.dtype != DType::I32 ||
        committed_0.ne[0] != 1 || committed_0.ne[1] != 1 ||
        committed_0.ne[2] != 1 || committed_0.ne[3] != 1 ||
        committed_2.ne[0] != 1 || committed_0.dtype != DType::I32) {
        throw std::logic_error("bound indexer StateImage field geometry is inconsistent");
    }
    const auto& rotation_layout =
        state.images.fields.at((*state.indexer_tail_rotation).index);
    const auto& committed_layout =
        state.images.fields.at((*state.indexer_committed_groups).index);
    if (committed_layout.tensor.region.offset <
        rotation_layout.tensor.region.offset +
            rotation_layout.layer_stride * rotation_layout.layers) {
        throw std::logic_error("indexer StateImage layer fields overlap or are repeated");
    }
    const auto& mtp_frontier_layout =
        state.images.fields.at((*state.mtp_indexer_committed_groups).index);
    if (mtp_frontier_layout.tensor.region.offset <
            committed_layout.tensor.region.offset +
                committed_layout.layer_stride * committed_layout.layers ||
        mtp_frontier_layout.layers != 1) {
        throw std::logic_error("MTP indexer StateImage fields overlap target state");
    }
    const StateImageViews views(image.span(), state);
    if (!views.has_target_indexer() || !views.has_mtp_indexer_tail()) {
        throw std::logic_error("planned target and MTP indexer views are incomplete");
    }
    const auto snapshot = views.mtp_indexer_snapshot();
    if (views.mtp_indexer_snapshot_bytes() !=
        snapshot.tail.bytes + snapshot.rotation.bytes + snapshot.count.bytes +
            snapshot.frontier.bytes) {
        throw std::logic_error("MTP indexer snapshot size disagrees with its regions");
    }

    py::dict result;
    result["layer_planes"] = indexer.pages.planes.size();
    result["tail_planes"] = field_layers(*state.indexer_tail);
    result["rotation_planes"] = field_layers(*state.indexer_tail_rotation);
    result["tail_count_planes"] = field_layers(*state.indexer_tail_count);
    result["frontier_planes"] = field_layers(*state.indexer_committed_groups);
    result["frontier_theoretical_elements"] = indexer.layers;
    result["frontier_actual_elements"] = committed_0.numel();
    result["mtp_layer_planes"] = mtp_indexer.pages.planes.size();
    result["mtp_tail_planes"] = state.images.fields.at((*state.mtp_indexer_tail).index).layers;
    result["mtp_frontier_planes"] =
        state.images.fields.at((*state.mtp_indexer_committed_groups).index).layers;
    result["mtp_snapshot_bytes"] = views.mtp_indexer_snapshot_bytes();
    return result;
}

} // namespace

PYBIND11_MODULE(_indexer_state_layout_probe, module) {
    module.def("inspect", &inspect);
}
