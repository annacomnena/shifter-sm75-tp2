#pragma once

#include "shifter/recipes/shared/native/common/qwen/vision/parameters.h"

#include "shifter/recipes/types/cuda/native/core/weight_bank.h"
#include "shifter/recipes/shared/native/common/weights.h"
#include "shifter/native/include/shifter_native/ops/linear.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace shifter_native::models::qwen3_5 {

struct AttentionWeights {
    WeightId query, key, gate, value;
    WeightId query_norm, key_norm, output;
    // Present together only on Qwen4 full-attention layers. The compressed-key
    // cache and incomplete-group tail are session state, not checkpoint objects.
    WeightId index_qk_proj, index_q_norm, index_k_norm;
};

struct GdnWeights {
    WeightId query, key, value, z;
    WeightId a_projection, b_projection, a_log, dt_bias;
    WeightId convolution, norm, output;
};

struct DenseWeights {
    WeightId gate, up, down;
};

struct MoeWeights {
    ExpertBankId bank;
    WeightId router, shared_score;
    std::vector<DenseWeights> experts;
    DenseWeights shared;
};

// The n-gram PLE block's weights, on one layer of Qwen4 and none of Qwen3.5.
//
// The table is a bank of NF4 shards rather than a single WeightId: it is 57*1024^3
// bytes across 128 files, far past a single object, and the shard index is
// `ple_layer_index`, not the layer index -- so a checkpoint with PLE on two layers
// reads two different shard ranges of the same table rather than two tables.
struct PleWeights {
    WeightId key_proj, value_proj;
    WeightId norm_key, norm_query, norm_conv;
    WeightId conv_kernel;
    WeightId layer_multipliers;
    std::vector<WeightId> embedding_shards;
};

// One hyper-connection mixer. `block_inject` is absent on the top-level mixer, which
// has no block to inject into; a null WeightId is that absence rather than a zero
// tensor, because a zero injection and a missing one are different statements.
struct HyperConnectionWeights {
    WeightId norm, input_mix_down, input_mix_up, block_inject;
};

struct BlockWeights {
    WeightId input_norm, post_attention_norm;
    std::variant<AttentionWeights, GdnWeights> mixer;
    std::variant<DenseWeights, MoeWeights> ffn;
    // Absent on every Qwen3.5 layer. Present together on the one Qwen4 layer that has
    // PLE, which is also the reason the two are separate members: the hyper-connection
    // exists on all forty layers and PLE on exactly one.
    std::optional<PleWeights> ple;
    std::optional<HyperConnectionWeights> attn_hyper_connection;
    std::optional<HyperConnectionWeights> mlp_hyper_connection;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    WeightUseId output_head_use;
    std::vector<BlockWeights> layers;
    // The top-level mixer, present on hyper-connected checkpoints and absent otherwise.
    // It has no block_inject because no block follows it, which is why it binds to
    // HcFinalMixWeights rather than the ordinary pair.
    std::optional<HyperConnectionWeights> hyper_connection_mixer;
};

struct MtpWeights {
    WeightId input_projection, embedding_norm, hidden_norm, final_norm;
    WeightId e_proj, h_proj;
    std::optional<HyperConnectionWeights> hyper_connection_mixer;
    BlockWeights layer;
    WeightId token_embedding, output_head;
    WeightUseId output_head_use;
};

struct DraftAttentionWeights {
    WeightId query, key, value, context_key, context_value;
    WeightId query_norm, key_norm, output;
};

struct DynamicConvWeights {
    WeightId base_kernel, kernel_projection;
};

struct DraftBlockWeights {
    WeightId input_norm, post_attention_norm;
    DraftAttentionWeights attention;
    DenseWeights mlp;
    std::optional<DynamicConvWeights> attention_conv, mlp_conv;
};

struct SelectorWeights {
    WeightId hidden_projection, predecessor_codebook, successor_codebook;
};

struct DraftWeights {
    WeightId feature_projection, context_norm, final_norm;
    std::vector<DraftBlockWeights> layers;
    std::optional<SelectorWeights> selector;
    WeightId token_embedding, output_head;
    WeightUseId output_head_use;
};

struct ProposalWeights {
    WeightId head;
    std::optional<WeightId> token_ids;
    std::uint32_t rows = 0;
    std::vector<std::int32_t> global_token_ids;
};

// Handles refer to the frozen model's weight array. No artifact ID lookup is needed in execution.
struct ModelWeights {
    TextWeights text;
    std::optional<qwen::VisionWeights> vision;
    std::optional<MtpWeights> mtp;
    std::optional<DraftWeights> draft;
    std::optional<ProposalWeights> proposal;
};

} // namespace shifter_native::models::qwen3_5
