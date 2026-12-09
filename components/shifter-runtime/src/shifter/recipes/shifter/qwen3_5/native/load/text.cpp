#include "shifter/recipes/shifter/qwen3_5/native/load/bindings.h"

#include <limits>
#include <set>

namespace shifter_native::models::qwen3_5::loading {

AttentionWeights bind_attention(Bindings& b, const TextConfig& config, const std::string& p) {
    const auto& a = config.attention.value();
    const auto h  = config.hidden_size;
    const auto q  = a.query_width();
    const auto k  = a.key_width();
    AttentionWeights out;
    out.query      = b.parameter(p + "attention/query", {q, h}, {p + "mixer_input"});
    out.key        = b.parameter(p + "attention/key", {k, h}, {p + "mixer_input"});
    out.gate       = b.parameter(p + "attention/gate", {q, h}, {p + "mixer_input"});
    out.value      = b.parameter(p + "attention/value", {k, h}, {p + "mixer_input"});
    out.query_norm = b.direct(p + "attention/query_norm", {a.head_dim});
    out.key_norm   = b.direct(p + "attention/key_norm", {a.head_dim});
    out.output     = b.parameter(p + "attention/output", {h, q}, {p + "attention/gated_output"});
    if (config.indexer) {
        const auto& indexer = *config.indexer;
        out.index_qk_proj =
            b.parameter(p + "attention/indexer/index_qk_proj",
                        {indexer.projection_width(), h}, {p + "mixer_input"});
        out.index_q_norm =
            b.direct(p + "attention/indexer/q_layernorm", {indexer.head_dim});
        out.index_k_norm =
            b.direct(p + "attention/indexer/k_layernorm", {indexer.head_dim});
    } else {
        out.index_qk_proj = {};
        out.index_q_norm  = {};
        out.index_k_norm  = {};
    }
    return out;
}

DenseWeights bind_dense(Bindings& b, std::uint64_t h, std::uint64_t intermediate,
                        const std::string& p, bool draft) {
    const auto input = p + (draft ? "mlp_input" : "ffn_input");
    return {b.parameter(p + "mlp/gate", {intermediate, h}, {input}),
            b.parameter(p + "mlp/up", {intermediate, h}, {input}),
            b.parameter(p + "mlp/down", {h, intermediate},
                        {p + (draft ? "mlp_product" : "mlp/product")})};
}

namespace {

GdnWeights bind_gdn(Bindings& b, const TextConfig& text, const std::string& p) {
    const auto& g    = text.gdn.value();
    const auto h     = text.hidden_size;
    const auto k     = g.key_width();
    const auto v     = g.value_width();
    const auto heads = g.linear_num_value_heads;
    GdnWeights out;
    out.query        = b.parameter(p + "gdn/query", {k, h}, {p + "mixer_input"});
    out.key          = b.parameter(p + "gdn/key", {k, h}, {p + "mixer_input"});
    out.value        = b.parameter(p + "gdn/value", {v, h}, {p + "mixer_input"});
    out.z            = b.parameter(p + "gdn/z", {v, h}, {p + "mixer_input"});
    out.a_projection = b.parameter(p + "gdn/a_projection", {heads, h}, {p + "mixer_input"});
    out.b_projection = b.parameter(p + "gdn/b_projection", {heads, h}, {p + "mixer_input"});
    out.a_log        = b.direct(p + "gdn/a_log", {heads}, QType::FP32);
    out.dt_bias      = b.direct(p + "gdn/dt_bias", {heads}, QType::FP32);
    out.convolution =
        b.direct(p + "gdn/convolution", {g.linear_conv_kernel_dim, g.conv_channels()});
    out.norm   = b.direct(p + "gdn/norm", {g.linear_value_head_dim});
    out.output = b.parameter(p + "gdn/output", {h, v}, {p + "gdn/gated_output"});
    return out;
}

MoeWeights bind_moe(Bindings& b, const TextConfig& config, const std::string& prefix) {
    const auto& moe   = std::get<MoeConfig>(config.ffn);
    const auto p      = prefix + "moe/";
    const auto input  = prefix + "ffn_input";
    const auto h      = config.hidden_size;
    const auto ir     = moe.moe_intermediate_size;
    const auto shared = moe.shared_expert_intermediate_size;
    MoeWeights out;
    out.router       = b.parameter(p + "router", {moe.num_experts, h}, {input});
    out.shared_score = b.parameter(p + "shared_score", {1, h}, {input});
    out.experts.reserve(moe.num_experts);
    for (std::uint32_t e = 0; e < moe.num_experts; ++e) {
        const auto ep = p + "experts/" + std::to_string(e) + "/";
        out.experts.push_back({b.parameter(ep + "gate", {ir, h}, {input}),
                               b.parameter(ep + "up", {ir, h}, {input}),
                               b.parameter(ep + "down", {h, ir}, {ep + "product"})});
    }
    out.shared = {b.parameter(p + "shared/gate", {shared, h}, {input}),
                  b.parameter(p + "shared/up", {shared, h}, {input}),
                  b.parameter(p + "shared/down", {h, shared}, {p + "shared/product"})};
    return out;
}

} // namespace

// One hyper-connection mixer: a grouped norm over `count * hidden`, then a rank-lowrank
// bottleneck over the same width, plus an optional [count, count*hidden] injection.
//
// The injection is bound only when the checkpoint has it, and is tested by name rather
// than by shape: the top-level mixer's three tensors otherwise look identical to a
// layer's, and binding a fourth that is absent would fail at load with a name that reads
// like a corruption.
HyperConnectionWeights bind_hyper_connection(Bindings& b, const TextConfig& config,
                                            const std::string& p, bool injection) {
    const auto streams = config.hyper_connection->count * config.hidden_size;
    const auto lowrank = config.hyper_connection->lowrank;
    HyperConnectionWeights out;
    out.norm           = b.direct(p + "hyper_connection/hc_norm", {streams});
    out.input_mix_down = b.parameter(p + "hyper_connection/input_mix_weight_down",
                                     {lowrank, streams}, {p + "hyper_connection/block_output"});
    out.input_mix_up   = b.parameter(p + "hyper_connection/input_mix_weight_up",
                                     {streams, lowrank}, {p + "hyper_connection/mixed"});
    if (injection) {
        out.block_inject =
            b.direct(p + "hyper_connection/block_inject_weight", {config.hyper_connection->count, streams});
    }
    return out;
}

// The n-gram PLE block. `key_proj` writes count*hidden and `value_proj` writes hidden,
// which is the whole reason the block feeds a hyper-connection without an expansion.
//
// The table is bound as one virtual weight per shard. The shard range is chosen by
// `ple_layer_index`, not by the layer index -- the checkpoint's own names carry the
// layer but the table's rows carry the ple index -- so the caller passes the index and
// these names stay uniform across PLE layers.
PleWeights bind_ple(Bindings& b, const TextConfig& config, const std::string& p,
                    std::uint32_t shard_count) {
    const auto& ple    = *config.ple;
    const auto hidden  = config.hidden_size;
    const auto streams = config.hyper_connection->count * hidden;
    PleWeights out;
    out.key_proj   = b.parameter(p + "ple/key_proj", {streams, ple.embed_dim},
                                 {p + "ple/embeddings"});
    out.value_proj = b.parameter(p + "ple/value_proj", {hidden, ple.embed_dim},
                                 {p + "ple/embeddings"});
    out.norm_key   = b.direct(p + "ple/norm_key", {streams});
    out.norm_query = b.direct(p + "ple/norm_query", {streams});
    out.norm_conv  = b.direct(p + "ple/norm_conv", {streams});
    // Depthwise conv as a kernel tensor: groups equals channels, so there is no mixing
    // across streams and the weight is [channels, 1, kernel] rather than a matrix.
    out.conv_kernel = b.direct(p + "ple/conv1d", {ple.conv_kernel, streams});
    if (b.binder.contains(p + "ple/layer_multipliers")) {
        out.layer_multipliers = b.direct(p + "ple/layer_multipliers", {3});
    }
    if (b.binder.contains(p + "ple/ngram_embedding/shard_0")) {
        out.embedding_shards.reserve(shard_count);
        for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
            out.embedding_shards.push_back(
                b.parameter(p + "ple/ngram_embedding/shard_" + std::to_string(shard), {}));
        }
    }
    return out;
}

// The table is 128 NF4 shards in the shipped checkpoint. It is a constant here because
// the shard count is a property of the format, not of the config: a checkpoint with a
// different split would need a different reader, not a different number.
inline constexpr std::uint32_t kPleEmbeddingShards = 128;

BlockWeights bind_block(Bindings& b, const TextConfig& config, const std::string& p,
                        MixerKind mixer, std::uint32_t layer_index, bool allow_ple) {
    BlockWeights out;
    if (!config.hyper_connection) {
        out.input_norm          = b.direct(p + "input_norm", {config.hidden_size});
        out.post_attention_norm = b.direct(p + "post_attention_norm", {config.hidden_size});
    }
    if (mixer == MixerKind::FullAttention) {
        out.mixer = bind_attention(b, config, p);
    } else {
        out.mixer = bind_gdn(b, config, p);
    }
    if (const auto* dense = std::get_if<DenseConfig>(&config.ffn)) {
        out.ffn = bind_dense(b, config.hidden_size, dense->intermediate_size, p);
    } else {
        out.ffn = bind_moe(b, config, p);
    }
    // PLE is one-indexed in the config and zero-indexed in the layer array; that single
    // conversion happens here so the comparison below is the only place the two
    // conventions meet.
    if (allow_ple && config.ple) {
        for (const auto id : config.ple->layer_ids) {
            if (id - 1 == layer_index) {
                out.ple = bind_ple(b, config, p, kPleEmbeddingShards);
                break;
            }
        }
    }
    // The hyper-connection exists on every layer, once before attention and once before
    // the MLP. The injection is present on both layer-level mixers and absent on the
    // top-level one, which this function never binds.
    if (config.hyper_connection) {
        out.attn_hyper_connection = bind_hyper_connection(b, config, p + "attn_", true);
        out.mlp_hyper_connection  = bind_hyper_connection(b, config, p + "mlp_", true);
    }
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& config, const LoadOptions& options) {
    TextWeights out;
    out.token_embedding =
        b.parameter("text/token_embedding", {config.vocab_size, config.hidden_size});
    std::vector<std::string> head_inputs{"text/final_hidden"};
    if (options.speculative != SpeculativeBackend::None && !options.proposal_enabled()) {
        head_inputs.push_back(std::string(options.speculative_component()) + "/final_hidden");
    }
    out.output_head = b.parameter("text/output_head", {config.vocab_size, config.hidden_size},
                                  std::move(head_inputs));
    // Qwen4 has no final norm -- the checkpoint carries neither final_norm nor
    // model.norm, and the top-level mixer is the last text-side operation. Binding it
    // unconditionally would fail at load on a name the checkpoint does not have, so the
    // norm and the mixer are alternatives rather than a sequence.
    if (!config.hyper_connection) {
        out.final_norm = b.direct("text/final_norm", {config.hidden_size});
    }
    if (config.hyper_connection) {
        // use_combine=False: no injection, because no block follows. The bound tensors
        // are exactly the three the checkpoint has at this prefix.
        out.hyper_connection_mixer =
            bind_hyper_connection(b, config, "text/", false);
    }
    out.layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        out.layers.push_back(
            bind_block(b, config, "text/layers/" + std::to_string(i) + "/", config.layer_types[i], i));
    }
    return out;
}

ProposalWeights bind_proposal(Bindings& b, const artifact::Proposal& proposal,
                              const TextConfig& target, const LoadOptions& options,
                              std::uint32_t public_tokens) {
    const auto rows = proposal.indexed ? proposal.rows : target.vocab_size;
    if (rows > std::numeric_limits<std::uint32_t>::max() ||
        (proposal.indexed && rows > public_tokens)) {
        throw artifact::ArtifactError("proposal rows exceed the output domain");
    }
    ProposalWeights out;
    out.rows = static_cast<std::uint32_t>(rows);
    out.head = b.parameter("proposal/head", {rows, target.hidden_size},
                           {std::string(options.speculative_component()) + "/final_hidden"});
    if (proposal.indexed) {
        out.token_ids = b.direct("proposal/token_ids", {rows}, QType::INT32);
        out.global_token_ids =
            b.binder.values(b.at(*out.token_ids).reference.binding, QType::INT32).integers();
        std::set<std::int32_t> unique;
        for (const auto id : out.global_token_ids) {
            if (id < 0 || std::uint32_t(id) >= public_tokens || !unique.insert(id).second) {
                throw artifact::ArtifactError(
                    "proposal token IDs must be unique and in the public domain");
            }
        }
    }
    return out;
}

} // namespace shifter_native::models::qwen3_5::loading
