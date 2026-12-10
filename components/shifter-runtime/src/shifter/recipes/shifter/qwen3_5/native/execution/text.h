#pragma once

#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/regions/shifter/qwen3_5/cuda/bindings.h"
#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/parameters.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"
#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/native/include/shifter_native/ops/softmax_attention.h"

#include <cstdint>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace shifter_native::models::qwen3_5 {
class StateImageViews;
class PagedKeyCache;
}

namespace shifter_native::models::qwen3_5::execution {

struct TextExecutionView {
    const Parameters& parameters;
    MemoryArena& workspace;
    CudaExecutionView execution;
    const PagedKVCache& cache;
    LinearAttentionStateView& states;
    const RegionBindings* regions        = nullptr;
    const ops::TpP2pState* tp            = nullptr;
    const StateImageViews* state_images  = nullptr;
    const PagedKeyCache* indexer_cache   = nullptr;
    std::vector<std::vector<std::int32_t>>* qsa_selections = nullptr;
    // Diagnostic-only BF16 snapshots: [layer][before mixer, after mixer, after post-mixer]
    // flattened over the residual width and the active columns. Null disables capture.
    std::vector<std::vector<std::uint16_t>>* layer_trace = nullptr;
    // Verification records consumed by the accepted-prefix commit: target QSA raw keys
    // [head_dim + 2*rotary_dim, width, layers] and PLE conv history [channels, width, 1].
    Tensor qsa_records{};
    Tensor ple_records{};
    Tensor conditioning_hidden{};
    // Diagnostic-only BF16 snapshots of layer 0's GDN activation, query, gate,
    // recurrent output, and normalized output. Null disables capture.
    std::vector<std::vector<std::uint16_t>>* gdn_trace = nullptr;
};

// Contiguous ids/cache_positions I32 [W,B], RoPE positions I32 [W*B] or [W*B,3],
// valid_columns/kv_table_rows I32 [B], and State byte offsets I64 [B]. SequenceUpdate
// uses Host byte offsets; ReplayRecords only reads source records. Embeddings, when supplied,
// are immutable BF16 [H,W,B] with visual replacements already applied.
struct TextInputs {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_offsets;
    Tensor state_destination_offsets;
    std::optional<Tensor> input_embeddings;
    std::optional<Tensor> ple_embeddings;
};

// SequenceUpdate publishes a complete B=1 sequence with the chunked recurrence; its sole
// valid extent is W. StepUpdate publishes one transition per row, all with valid extent one.
// ReplayRecords records every valid transition for a later accepted-prefix fold.
// When a prior prefix is supplied, it is published before recording the new window.
struct SequenceUpdate {
    std::int64_t source_offset;
    std::int64_t destination_offset;
};

struct StepUpdate {};

struct ReplayRecords {
    const GdnReplayRecords& records;
    const GdnReplayRecords* previous = nullptr;
    Tensor previous_offsets{};
    Tensor committed_columns{};
};

using TextStateUpdate = std::variant<SequenceUpdate, StepUpdate, ReplayRecords>;

// Selected post-layer residuals concatenate along the feature axis. With residency_slots,
// features is BF16 [H*layers,W,Slots], and valid row prefixes scatter to absolute residency
// slots. Otherwise features is BF16 [H*layers,W*B] and optional positions is I32 [W*B].
// The caller owns storage, the stable layer selection and any later draft context append or
// normalization. Layer IDs are distinct and refer to the model's selected draft configuration.
struct DFlashFeatureSink {
    Tensor features;
    Tensor positions;
    Tensor residency_slots;
    std::span<const std::uint32_t> layers;
};

class TextRun {
public:
    TextRun(TextExecutionView execution, TextInputs inputs, TextStateUpdate update,
            ops::CausalAttentionExecutionEnvelope envelope, Tensor hidden,
            const DFlashFeatureSink* features = nullptr);
    TextRun(const TextRun&)            = delete;
    TextRun& operator=(const TextRun&) = delete;

    void execute();

private:
    void prefix();
    void ple(std::uint32_t layer, std::uint32_t compact_ple);
    void mixer(std::uint32_t layer);
    void post_mixer(std::uint32_t layer);
    void capture_features(std::uint32_t layer);
    void finish();
    void attention(const BlockParameters&, std::uint32_t compact_layer,
                   const Tensor* hc_input = nullptr, Tensor* hc_output = nullptr);
    void gdn(const BlockParameters&, std::uint32_t compact_layer,
             const Tensor* hc_input = nullptr, Tensor* hc_output = nullptr);
    void resolve_state_offsets(Tensor& src_offsets, Tensor& dst_offsets);
    [[nodiscard]] ops::MoeExecutionHints next_projection_hints(std::uint32_t layer) const;

    TextExecutionView view_;
    TextInputs inputs_;
    TextStateUpdate update_;
    ops::CausalAttentionExecutionEnvelope envelope_;
    Tensor hidden_;
    std::optional<DFlashFeatureSink> features_;
    MemoryArena::Scope traversal_scope_;
    Tensor residual_;
};

} // namespace shifter_native::models::qwen3_5::execution
