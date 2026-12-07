#include "shifter/recipes/shifter/qwen3_5/native/state/state_image.h"

#include <stdexcept>

namespace shifter_native::models::qwen3_5 {

StateImageDeviceLayout plan_state_image_layout(const StateImageSpec& spec) {
    StateImageBuilder builder;
    StateImageDeviceLayout layout;
    layout.linear              = plan_linear_attention_state(builder, spec.linear);
    layout.continuation_hidden = builder.add(DType::BF16, {spec.hidden}, 1, "Continuation hidden");
    if (spec.dflash_local) {
        const auto& local   = *spec.dflash_local;
        layout.dflash_local = plan_cyclic_kv_cache(builder, local.layers, local.capacity,
                                                   local.kv_heads, local.head_dim);
    }
    if (spec.ple_conv) {
        const auto& ple = *spec.ple_conv;
        layout.ple_conv =
            builder.add(DType::BF16, {ple.channels, ple.history}, ple.layers, "PLE conv");
    }
    if (spec.indexer_tail) {
        const auto& indexer = *spec.indexer_tail;
        if (indexer.layers == 0 || indexer.max_concurrency == 0 ||
            indexer.head_dim != 128 || indexer.compress_ratio != 4 ||
            indexer.rotary_dim != 64) {
            throw std::invalid_argument("Indexer StateImage geometry is invalid");
        }
        // A partial group has at most three members after one group is committed.
        const std::int32_t tail_slots = indexer.compress_ratio - 1;
        layout.indexer_tail =
            builder.add(DType::BF16, {indexer.head_dim, tail_slots},
                        indexer.layers, "Indexer incomplete groups");
        layout.indexer_tail_rotation =
            builder.add(DType::BF16, {2, indexer.rotary_dim, tail_slots},
                        indexer.layers, "Indexer incomplete group rotation");
        layout.indexer_tail_count =
            builder.add(DType::I32, {1}, indexer.layers,
                        "Indexer retained tail count");
        // One scalar count per full-attention layer. The StateImage record already owns
        // an execution slot, so repeating that capacity inside the field is redundant.
        layout.indexer_committed_groups =
            builder.add(DType::I32, {1}, indexer.layers,
                        "Indexer committed groups");
    }
    layout.images = builder.finish();
    return layout;
}

StateImageViews::StateImageViews(MemorySpan backing, const StateImageDeviceLayout& layout)
    : storage_(backing, layout.images), linear_(storage_, layout.linear),
      hidden_(layout.continuation_hidden) {
    if (layout.dflash_local) {
        dflash_local_.emplace(storage_, *layout.dflash_local);
        dflash_group_ = layout.dflash_local->group;
    }
    if (layout.ple_conv) {
        ple_conv_ = *layout.ple_conv;
    }
    if (layout.indexer_tail) {
        indexer_tail_ = *layout.indexer_tail;
    }
    if (layout.indexer_tail_rotation) {
        indexer_tail_rotation_ = *layout.indexer_tail_rotation;
    }
    if (layout.indexer_tail_count) {
        indexer_tail_count_ = *layout.indexer_tail_count;
    }
    if (layout.indexer_committed_groups) {
        indexer_committed_groups_ = *layout.indexer_committed_groups;
    }
}

Tensor StateImageViews::continuation_hidden(std::int64_t offset) const {
    return storage_.tensor(hidden_, offset);
}

StateFieldView StateImageViews::continuation_hidden(const Tensor& offsets) const {
    return storage_.field(hidden_, offsets);
}

CyclicKVCacheView* StateImageViews::dflash_local() noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

const CyclicKVCacheView* StateImageViews::dflash_local() const noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

TransferWork StateImageViews::dflash_local_transfer_work() const {
    if (!dflash_group_) { throw std::logic_error("StateImage has no DFlash local state"); }
    return {.payload_bytes = dflash_group_->bytes, .copy_operations = 1};
}

StateFieldView StateImageViews::ple_conv(std::uint32_t layer, const Tensor& offsets) const {
    if (!ple_conv_) { throw std::logic_error("StateImage has no PLE conv state"); }
    return storage_.field(*ple_conv_, offsets, layer);
}

Tensor StateImageViews::ple_conv_tensor(std::uint32_t layer, std::int64_t offset) const {
    if (!ple_conv_) { throw std::logic_error("StateImage has no PLE conv state"); }
    return storage_.tensor(*ple_conv_, offset, layer);
}

StateField StateImageViews::indexer_tail_field() const {
    if (!indexer_tail_) { throw std::logic_error("StateImage has no indexer tail"); }
    return *indexer_tail_;
}

StateField StateImageViews::indexer_tail_rotation_field() const {
    if (!indexer_tail_rotation_) {
        throw std::logic_error("StateImage has no indexer tail rotation");
    }
    return *indexer_tail_rotation_;
}

StateField StateImageViews::indexer_committed_groups_field() const {
    if (!indexer_committed_groups_) {
        throw std::logic_error("StateImage has no indexer group frontier");
    }
    return *indexer_committed_groups_;
}

StateField StateImageViews::indexer_tail_count_field() const {
    if (!indexer_tail_count_) { throw std::logic_error("StateImage has no indexer tail count"); }
    return *indexer_tail_count_;
}

StateFieldView StateImageViews::indexer_tail(std::uint32_t layer,
                                              const Tensor& offsets) const {
    if (!indexer_tail_) { throw std::logic_error("StateImage has no indexer tail"); }
    return storage_.field(*indexer_tail_, offsets, layer);
}

StateFieldView StateImageViews::indexer_tail_rotation(std::uint32_t layer,
                                                       const Tensor& offsets) const {
    if (!indexer_tail_rotation_) {
        throw std::logic_error("StateImage has no indexer tail rotation");
    }
    return storage_.field(*indexer_tail_rotation_, offsets, layer);
}

StateFieldView StateImageViews::indexer_tail_count(std::uint32_t layer,
                                                    const Tensor& offsets) const {
    if (!indexer_tail_count_) { throw std::logic_error("StateImage has no indexer tail count"); }
    return storage_.field(*indexer_tail_count_, offsets, layer);
}

StateFieldView StateImageViews::indexer_committed_groups(std::uint32_t layer,
                                                          const Tensor& offsets) const {
    if (!indexer_committed_groups_) {
        throw std::logic_error("StateImage has no indexer group frontier");
    }
    return storage_.field(*indexer_committed_groups_, offsets, layer);
}

} // namespace shifter_native::models::qwen3_5
