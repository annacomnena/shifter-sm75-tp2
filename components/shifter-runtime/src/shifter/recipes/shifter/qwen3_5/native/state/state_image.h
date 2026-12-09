#pragma once

#include "shifter/recipes/types/cuda/native/core/cyclic_kv_cache.h"
#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/types/cuda/native/core/state_image.h"

#include <optional>

namespace shifter_native::models::qwen3_5 {

struct DFlashLocalStateSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
};

struct PleConvStateSpec {
    std::uint32_t layers  = 0;
    std::int32_t channels = 0;
    std::int32_t history  = 0;
};

struct IndexerTailStateSpec {
    std::uint32_t layers         = 0;
    std::uint32_t max_concurrency = 0;
    std::int32_t head_dim        = 0;
    std::int32_t compress_ratio   = 0;
    std::int32_t rotary_dim       = 0;
};

struct StateImageSpec {
    LinearAttentionStateSpec linear;
    std::int32_t hidden = 0;
    std::optional<DFlashLocalStateSpec> dflash_local;
    std::optional<PleConvStateSpec> ple_conv;
    std::optional<IndexerTailStateSpec> indexer_tail;
    std::optional<IndexerTailStateSpec> mtp_indexer_tail;
};

struct StateImageDeviceLayout {
    StateImageLayout images;
    LinearAttentionStateLayout linear;
    StateField continuation_hidden;
    std::optional<CyclicKVCacheLayout> dflash_local;
    std::optional<StateField> ple_conv;
    std::optional<StateField> indexer_tail;
    std::optional<StateField> indexer_tail_rotation;
    std::optional<StateField> indexer_tail_count;
    std::optional<StateField> indexer_committed_groups;
    std::optional<StateField> mtp_indexer_tail;
    std::optional<StateField> mtp_indexer_tail_rotation;
    std::optional<StateField> mtp_indexer_tail_count;
    std::optional<StateField> mtp_indexer_committed_groups;

    [[nodiscard]] bool has_target_indexer() const noexcept {
        return indexer_tail && indexer_tail_rotation && indexer_tail_count &&
               indexer_committed_groups;
    }

    [[nodiscard]] bool has_mtp_indexer() const noexcept {
        return mtp_indexer_tail && mtp_indexer_tail_rotation && mtp_indexer_tail_count &&
               mtp_indexer_committed_groups;
    }
};

[[nodiscard]] StateImageDeviceLayout plan_state_image_layout(const StateImageSpec& spec);

class StateImageViews {
public:
    struct IndexerSnapshot {
        LayoutRegion tail;
        LayoutRegion rotation;
        LayoutRegion count;
        LayoutRegion frontier;
    };

    StateImageViews(MemorySpan arena, const StateImageDeviceLayout& layout);

    [[nodiscard]] StateImageStorage& storage() noexcept { return storage_; }

    [[nodiscard]] const StateImageStorage& storage() const noexcept { return storage_; }

    [[nodiscard]] Tensor continuation_hidden(std::int64_t offset) const;
    [[nodiscard]] StateFieldView continuation_hidden(const Tensor& offsets) const;

    [[nodiscard]] LinearAttentionStateView& linear() noexcept { return linear_; }

    [[nodiscard]] const LinearAttentionStateView& linear() const noexcept { return linear_; }

    [[nodiscard]] CyclicKVCacheView* dflash_local() noexcept;
    [[nodiscard]] const CyclicKVCacheView* dflash_local() const noexcept;
    [[nodiscard]] TransferWork dflash_local_transfer_work() const;

    [[nodiscard]] LayoutRegion dflash_local_group() const { return dflash_group_.value(); }

    [[nodiscard]] bool has_ple_conv() const noexcept { return ple_conv_.has_value(); }

    [[nodiscard]] StateFieldView ple_conv(std::uint32_t layer, const Tensor& offsets) const;

    [[nodiscard]] Tensor ple_conv_tensor(std::uint32_t layer, std::int64_t offset) const;
    [[nodiscard]] bool has_indexer_tail() const noexcept {
        return has_target_indexer();
    }
    [[nodiscard]] bool has_target_indexer() const noexcept {
        return indexer_tail_ && indexer_tail_rotation_ && indexer_tail_count_ &&
               indexer_committed_groups_;
    }
    [[nodiscard]] StateField indexer_tail_field() const;
    [[nodiscard]] StateField indexer_tail_rotation_field() const;
    [[nodiscard]] StateField indexer_tail_count_field() const;
    [[nodiscard]] StateField indexer_committed_groups_field() const;
    [[nodiscard]] StateFieldView indexer_tail(std::uint32_t layer,
                                               const Tensor& offsets) const;
    [[nodiscard]] StateFieldView indexer_tail_rotation(std::uint32_t layer,
                                                       const Tensor& offsets) const;
    [[nodiscard]] StateFieldView indexer_tail_count(std::uint32_t layer,
                                                    const Tensor& offsets) const;
    [[nodiscard]] StateFieldView indexer_committed_groups(std::uint32_t layer,
                                                          const Tensor& offsets) const;
    [[nodiscard]] bool has_mtp_indexer_tail() const noexcept {
        return mtp_indexer_tail_ && mtp_indexer_tail_rotation_ && mtp_indexer_tail_count_ &&
               mtp_indexer_committed_groups_;
    }
    [[nodiscard]] IndexerSnapshot mtp_indexer_snapshot() const;
    [[nodiscard]] StateFieldView mtp_indexer_tail(const Tensor& offsets) const;
    [[nodiscard]] StateFieldView mtp_indexer_tail_rotation(const Tensor& offsets) const;
    [[nodiscard]] StateFieldView mtp_indexer_tail_count(const Tensor& offsets) const;
    [[nodiscard]] StateFieldView mtp_indexer_committed_groups(const Tensor& offsets) const;
    [[nodiscard]] std::size_t mtp_indexer_snapshot_bytes() const;
    void capture_mtp_indexer(std::int64_t image_offset, MemorySpan destination,
                             CudaExecutionView execution) const;
    void restore_mtp_indexer(const IndexerSnapshot& snapshot, std::int64_t image_offset,
                             MemorySpan source,
                             CudaExecutionView execution) const;

private:
    StateImageStorage storage_;
    LinearAttentionStateView linear_;
    StateField hidden_;
    std::optional<CyclicKVCacheView> dflash_local_;
    std::optional<LayoutRegion> dflash_group_;
    std::optional<StateField> ple_conv_;
    std::optional<StateField> indexer_tail_;
    std::optional<StateField> indexer_tail_rotation_;
    std::optional<StateField> indexer_tail_count_;
    std::optional<StateField> indexer_committed_groups_;
    std::optional<StateField> mtp_indexer_tail_;
    std::optional<StateField> mtp_indexer_tail_rotation_;
    std::optional<StateField> mtp_indexer_tail_count_;
    std::optional<StateField> mtp_indexer_committed_groups_;
};

} // namespace shifter_native::models::qwen3_5
