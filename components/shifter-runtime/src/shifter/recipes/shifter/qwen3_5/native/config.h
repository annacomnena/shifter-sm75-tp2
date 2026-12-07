#pragma once

#include "shifter/recipes/shared/native/common/qwen/vision/parameters.h"

#include "shifter/recipes/shared/native/load_options.h"
#include "shifter/recipes/shared/native/registry.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace shifter_native::artifact {
struct Directory;
}

namespace shifter_native::models::qwen3_5 {

enum class MixerKind { FullAttention, LinearAttention };
enum class DraftAttentionKind { FullAttention, SlidingAttention };

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

// Qwen4's full-attention indexer. Its geometry is independent of the main
// attention geometry. `token_budget` counts uncompressed token ranks; the
// selection top-k itself operates on complete compression groups.
struct IndexerConfig {
    std::uint32_t num_heads      = 0;
    std::uint32_t num_kv_heads   = 0;
    std::uint32_t head_dim       = 0;
    std::uint32_t token_budget   = 0;
    std::uint32_t compress_ratio = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_kv_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t projection_width() const noexcept {
        return query_width() + key_width();
    }

    [[nodiscard]] std::uint32_t group_budget() const noexcept {
        return token_budget / compress_ratio;
    }

    [[nodiscard]] std::uint32_t tail_capacity() const noexcept {
        return compress_ratio - 1;
    }

    [[nodiscard]] std::uint32_t visible_width() const noexcept {
        return token_budget + tail_capacity();
    }
};

struct RopeConfig {
    float rope_theta            = 0;
    float partial_rotary_factor = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::uint32_t rotary_dim = 0;
    std::vector<std::uint8_t> pair_axes;
};

struct GdnConfig {
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(linear_num_key_heads) * linear_key_head_dim;
    }

    [[nodiscard]] std::uint64_t value_width() const noexcept {
        return std::uint64_t(linear_num_value_heads) * linear_value_head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

struct MoeConfig {
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
};

// The n-gram PLE block's geometry, read from the text config.
//
// `layer_ids` is one-indexed in the checkpoint's own JSON -- the configuration class
// validates ids in [1, num_hidden_layers] and refuses anything but linear_attention --
// so it is kept in that form here and converted at the single point that indexes layers.
// Converting early would put PLE on the wrong layer while every tensor name still
// matched, which is the failure this field's comment exists to prevent.
struct PleConfig {
    std::vector<std::uint32_t> layer_ids;
    std::uint32_t embed_dim                          = 0;
    std::uint32_t conv_kernel                        = 0;
    std::uint32_t ngram_size                         = 0;
    std::uint32_t heads_per_ngram                    = 0;
    std::uint32_t eos_token_id                       = 248044;
    std::uint32_t ngram_vocab_size_base              = 10000000;
    std::uint32_t make_ngram_vocab_size_divisible_by = 512;
    std::uint32_t split_ngram_parts                  = 128;

    [[nodiscard]] std::uint32_t ngram_heads() const noexcept {
        return (ngram_size - 1) * heads_per_ngram;
    }
    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return embed_dim / ngram_heads();
    }
    [[nodiscard]] std::uint32_t state_length() const noexcept {
        return (conv_kernel - 1) * ngram_size;
    }
};

// The hyper-connection's geometry. `count` is the number of residual streams and
// `lowrank` the bottleneck width of each mix, so the mixed width is count * hidden.
struct HyperConnectionConfig {
    std::uint32_t count   = 0;
    std::uint32_t lowrank = 0;
};

struct TextConfig {
    Architecture architecture             = Architecture::Qwen3_5;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 0;
    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t full_attention_layers   = 0;
    std::uint32_t linear_attention_layers = 0;
    std::optional<AttentionConfig> attention;
    std::optional<IndexerConfig> indexer;
    std::optional<RopeConfig> rope_parameters;
    std::optional<GdnConfig> gdn;
    std::variant<DenseConfig, MoeConfig> ffn;
    // Qwen4's two extra stages. Both are absent on Qwen3.5, where the JSON has no such
    // members at all, so these stay empty rather than defaulting to a guessed width.
    std::optional<PleConfig> ple;
    std::optional<HyperConnectionConfig> hyper_connection;
};

struct DFlash2Config {
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;
};

struct DraftConfig {
    AttentionConfig attention;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    std::vector<DraftAttentionKind> layer_types;
    std::optional<std::uint32_t> sliding_window;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id = 0;
    std::optional<DFlash2Config> dflash2;

    [[nodiscard]] std::uint32_t local_layer_count() const noexcept {
        return static_cast<std::uint32_t>(std::count(layer_types.begin(), layer_types.end(),
                                                     DraftAttentionKind::SlidingAttention));
    }

    [[nodiscard]] std::uint32_t full_layer_count() const noexcept {
        return num_hidden_layers - local_layer_count();
    }

    [[nodiscard]] std::uint32_t compact_layer_index(std::uint32_t layer) const {
        const auto kind = layer_types.at(layer);
        return static_cast<std::uint32_t>(
            std::count(layer_types.begin(), layer_types.begin() + layer, kind));
    }
};

struct Config {
    TextConfig text;
    std::optional<qwen::VisionConfig> vision;
    bool mtp = false;
    std::optional<DraftConfig> draft;
};

[[nodiscard]] ModelSamplingDefaults default_sampling(Architecture architecture);

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

} // namespace shifter_native::models::qwen3_5
