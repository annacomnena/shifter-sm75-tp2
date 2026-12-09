#pragma once

#include "shifter/recipes/shared/native/common/qwen/vision/parameters.h"

#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shared/cuda/moe_execution.h"
#include "shifter/recipes/shifter/qwen3_5/native/model.h"
#include "shifter/native/include/shifter_native/ops/ple.h"
#include "shifter/native/include/shifter_native/ops/weight_input.h"

#include <array>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace shifter_native::models::qwen3_5::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

using FfnParameters = std::variant<DenseParameters, moe::Parameters>;

struct AttentionParameters {
    ops::ProjectionWeights projection;
    std::array<std::int32_t, 4> projection_rows;
    Tensor query_norm, key_norm;
    LinearParameters output;
    std::optional<LinearParameters> index_qk_proj;
    Tensor index_q_norm, index_k_norm;
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    std::array<std::int32_t, 2> projection_rows;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

// The n-gram PLE block, present on one layer of Qwen4 and no layer of Qwen3.5.
//
// `key_proj` maps the table's `ple_embed_dim` row to `hidden_size * hc_count`, not to
// `hidden_size`: the PLE block writes four residual streams directly, which is what
// lets the following hyper-connection consume it without a separate expansion. Its
// three norms consequently have `group_size = hidden_size` over an `hc_count`-wide row.
//
// `conv1d` runs with `dilation = ngram_size` and `groups = hc_count * hidden_size`, so
// it is depthwise: each stream is convolved independently, which is why the op takes a
// kernel tensor rather than a weight matrix.
struct PleParameters {
    LinearParameters key_proj, value_proj;
    Tensor norm_key, norm_query, norm_conv;
    Tensor conv_kernel;      // BF16 [hc_count * hidden_size, 1, ple_conv_kernel_size]
    Tensor layer_multipliers;
    ops::Nf4EmbeddingShard embedding;  // shards are selected by ple_layer_index
    std::array<std::int32_t, 4> projection_rows;
};

// The hyper-connection mixer, one of these before attention and one before the MLP.
//
// Every mix is `input_mix_weight_down [lowrank, hc_count*hidden]` then
// `input_mix_weight_up [hc_count*hidden, lowrank]`, so the pair is a rank-`hc_lowrank`
// bottleneck over four streams rather than a dense `hc_count*hidden` mix. `hc_norm`
// normalises each stream independently at `group_size = hidden`.
//
// `block_inject` is [hc_count, hc_count*hidden]: it is added to the block's own output
// before the up-projection so the block can push into streams other than its own. The
// top-level mixer has no block to inject into and so carries no such tensor, which is
// why the member is optional rather than always present.
struct HyperConnectionParameters {
    Tensor norm;
    LinearParameters input_mix_down, input_mix_up;
    Tensor block_inject;  // [hc_count, hc_count*hidden]; absent on the top-level mixer
};

struct BlockParameters {
    Tensor input_norm, post_attention_norm;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::MoeExecutionHints projection_prefetch;
    // Qwen3.5 leaves both empty. They are on the shared struct rather than a Qwen4
    // subclass for the same reason the bindings are: one layer loop for both checkpoints.
    std::optional<PleParameters> ple;
    std::optional<HyperConnectionParameters> attn_hyper_connection;
    std::optional<HyperConnectionParameters> mlp_hyper_connection;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head;
    // Absent on Qwen4, which ends with the mix below rather than a normalization.
    Tensor final_norm;
    std::vector<BlockParameters> layers;
    // The final mix. It carries no injection, so it is the only hyper-connection pair
    // whose block_inject is always empty, and finish() reads that as "emit the sample".
    std::optional<HyperConnectionParameters> hyper_connection_mixer;
};

struct MtpProjectionParameters {
    LinearParameters packed;
    std::array<std::int32_t, 4> output_rows;
    // Dense MTP projects K/V and Q/gate independently in its incremental path.
    // MoE MTP uses a complete-parent LinearSplit.
    std::optional<std::array<LinearParameters, 4>> rows;
};

struct MtpParameters {
    std::optional<LinearParameters> input_projection, e_proj, h_proj;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    std::optional<HyperConnectionParameters> hyper_connection_mixer;
    std::optional<HyperConnectionParameters> attn_hyper_connection, mlp_hyper_connection;
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    std::optional<LinearParameters> index_qk_proj;
    Tensor index_q_norm, index_k_norm;
    LinearParameters output;
    FfnParameters ffn;
    LinearParameters output_head;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Tensor predecessor_codebook, successor_codebook;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source ModelShard.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const ModelShard& source, std::shared_ptr<const ModelProfile> profile,
                        int mtp_proposal_columns);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const ModelShard& model;
    const std::shared_ptr<const ModelProfile> profile;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<qwen::VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<ProposalParameters> proposal;
};

} // namespace shifter_native::models::qwen3_5::execution
