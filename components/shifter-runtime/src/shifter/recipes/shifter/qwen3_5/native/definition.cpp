#include "shifter/native/include/shifter_native/ops/activation_policy.h"
#include "shifter/recipes/shifter/qwen3_5/native/definition.h"

#include "shifter/recipes/shifter/qwen3_5/native/load/bindings.h"
#include "shifter/recipes/shifter/qwen3_5/native/expert_weights.h"

#include <algorithm>

namespace shifter_native::models::qwen3_5 {

struct ModelDefinition::Impl {
    std::shared_ptr<const ModelDefinition> base_owner;
    artifact::PreparedResources prepared_resources;
    artifact::ArtifactId artifact_id;
    artifact::MaterializationStats resource_stats;
    Config config;
    LoadOptions options;
    ModelWeights weights;
    qwen::FrontendResources resources;
    InstanceInfo info;
    std::vector<artifact::ParameterReference> references;
    std::vector<moe::BankDescription> banks;
    std::vector<WeightParent> parents;
    std::vector<BoundWeight> descriptions;
};

ModelDefinition::ModelDefinition(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ModelDefinition::~ModelDefinition() = default;

const Config& ModelDefinition::config() const { return impl_->config; }

const LoadOptions& ModelDefinition::options() const { return impl_->options; }

const ModelWeights& ModelDefinition::weights() const { return impl_->weights; }

const qwen::FrontendResources& ModelDefinition::resources() const { return impl_->resources; }

const InstanceInfo& ModelDefinition::info() const { return impl_->info; }

const artifact::ArtifactId& ModelDefinition::artifact_id() const { return impl_->artifact_id; }

const artifact::MaterializationStats& ModelDefinition::resource_stats() const {
    return impl_->resource_stats;
}

const artifact::ParameterReference& ModelDefinition::parameter(WeightId id) const {
    return impl_->references.at(id.index);
}

std::span<const WeightUse> ModelDefinition::uses(WeightId id) const {
    return impl_->descriptions.at(id.index).uses;
}

std::span<const BoundWeight> ModelDefinition::weight_data() const { return impl_->descriptions; }

std::span<const moe::BankDescription> ModelDefinition::expert_banks() const { return impl_->banks; }

ops::WeightInput ModelDefinition::input(WeightId id) const {
    return weight_input(impl_->descriptions, id);
}

ops::WeightInput ModelDefinition::input(WeightUseId id) const {
    return weight_input(impl_->descriptions, id);
}

std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader,
                                                       LoadOptions options,
                                                       const std::map<std::string, std::string>& limits) {
    auto out         = std::make_unique<ModelDefinition::Impl>();
    out->artifact_id = reader.artifact_id();
    out->options     = options;
    out->config      = parse_config(reader.directory(), options);
    artifact::Binder binder(reader);
    out->resources = loading::bind_resources(binder, out->config);
    Bindings bindings(binder);
    const auto& text  = out->config.text;
    out->weights.text = loading::bind_text(bindings, text, options);
    if (out->config.vision) {
        out->weights.vision = qwen::bind_vision(bindings, *out->config.vision, text.hidden_size);
    }
    if (out->config.mtp) {
        out->weights.mtp = loading::bind_mtp(bindings, text, out->weights.text);
    }
    if (out->config.draft) {
        out->weights.draft =
            loading::bind_draft(bindings, *out->config.draft, text, out->weights.text,
                                std::string(options.speculative_component()));
    }
    if (options.proposal_enabled()) {
        const auto& proposal = reader.directory().component("text").proposal;
        if (!proposal) {
            throw artifact::ArtifactError("selected proposal head is absent from artifact");
        }
        out->weights.proposal = loading::bind_proposal(bindings, *proposal, text, options,
                                                       out->resources.text.public_token_count);
        if (out->config.draft && out->config.draft->dflash2) {
            const auto domain =
                proposal->indexed ? proposal->rows : out->resources.text.public_token_count;
            if (out->config.draft->dflash2->selector_top_k > domain) {
                throw artifact::ArtifactError(
                    "proposal domain is smaller than DFlash2 selector_top_k");
            }
        }
        if (out->weights.mtp) { out->weights.mtp->output_head = out->weights.proposal->head; }
        if (out->weights.draft) { out->weights.draft->output_head = out->weights.proposal->head; }
    }
    out->weights.text.output_head_use =
        bindings.use(out->weights.text.output_head, "text/final_hidden");
    if (out->weights.mtp) {
        out->weights.mtp->output_head_use =
            bindings.use(out->weights.mtp->output_head, "mtp/final_hidden");
    }
    if (out->weights.draft) {
        out->weights.draft->output_head_use =
            bindings.use(out->weights.draft->output_head,
                         std::string(options.speculative_component()) + "/final_hidden");
    }
    for (const auto& [role, mode] : limits) {
        auto parameter = std::find_if(bindings.weights.begin(), bindings.weights.end(),
            [&](const PendingWeight& weight) { return weight.reference.name == role; });
        if (parameter == bindings.weights.end() || parameter->uses.empty())
            throw artifact::ArtifactError(role + ": projection is unavailable in selected phases");
        const auto policy = ops::parse_projection_limit(mode);
        if (!policy) throw artifact::ArtifactError(role + ": invalid activation limit");
        for (auto& use : parameter->uses) {
            if (*policy > use.policy)
                throw artifact::ArtifactError(role + "@" + use.input +
                                              ": requested activation limit exceeds artifact permission");
            use.policy = *policy;
        }
    }
    auto pending            = std::move(bindings.weights);
    out->banks              = describe_expert_weights(reader, out->weights, pending);
    out->prepared_resources = std::move(binder).finish();
    out->info.name          = reader.directory().metadata.value(
        "name", std::string(architecture_name(text.architecture)));
    out->parents.resize(reader.directory().objects.size());
    out->references.reserve(pending.size());
    out->descriptions.reserve(pending.size());
    for (auto& parameter : pending) {
        WeightView view{parameter.reference.shape, {}};
        for (const auto& part : parameter.reference.binding.parts) {
            auto& parent = out->parents.at(part.object.index);
            if (!parent.geometry.elements) parent.geometry = reader.geometry(part.object);
            view.parts.push_back({&parent, part.begin, part.end});
        }
        out->descriptions.push_back({parameter.reference.name, std::move(parameter.source_objects),
                                     std::move(view), std::move(parameter.uses)});
        out->references.push_back(std::move(parameter.reference));
    }
    out->prepared_resources.source = nullptr;
    auto& stats                    = out->resource_stats;
    stats.file_bytes               = reader.file_bytes();
    stats.read_bytes               = out->prepared_resources.read_bytes;
    stats.owned_value_bytes        = out->prepared_resources.owned_value_bytes;
    stats.host_object_count        = out->prepared_resources.objects.size();
    for (const auto& resource : out->prepared_resources.objects)
        stats.retained_host_bytes += resource.data.size();
    return std::shared_ptr<const ModelDefinition>(new ModelDefinition(std::move(out)));
}

std::shared_ptr<const ModelDefinition> shard_definition_tp(
    const std::shared_ptr<const ModelDefinition>& full, int tp_size, int tp_rank) {
    if (!full) throw artifact::ArtifactError("null ModelDefinition for TP sharding");
    if (tp_size == 1) return full;
    if (tp_size != 2 || tp_rank < 0 || tp_rank >= tp_size) {
        throw std::invalid_argument("TP sharding only supports tp_size == 1 or 2");
    }
    const auto& src = *full->impl_;
    const bool dense     = std::holds_alternative<DenseConfig>(src.config.text.ffn);
    const bool qwen4_moe = src.config.text.architecture == Architecture::Qwen4Moe &&
                           std::holds_alternative<MoeConfig>(src.config.text.ffn);
    if (!dense && !qwen4_moe) {
        throw std::invalid_argument("TP=2 only supports Dense FFN models");
    }
    if (qwen4_moe) {
        const auto& moe = std::get<MoeConfig>(src.config.text.ffn);
        if ((moe.num_experts % static_cast<std::uint32_t>(tp_size)) != 0) {
            throw std::invalid_argument("TP=2 MoE EP requires even num_experts");
        }
    }
    if (!src.config.text.attention ||
        (src.config.text.attention->num_attention_heads % 2) != 0 ||
        (src.config.text.attention->num_key_value_heads % 2) != 0) {
        throw std::invalid_argument("TP=2 requires even attention and KV head counts");
    }
    if (src.config.text.gdn &&
        ((src.config.text.gdn->linear_num_key_heads % 2) != 0 ||
         (src.config.text.gdn->linear_num_value_heads % 2) != 0)) {
        throw std::invalid_argument("TP=2 requires even GDN key and value head counts");
    }
    auto out              = std::make_unique<ModelDefinition::Impl>();
    out->base_owner       = full;
    out->artifact_id      = src.artifact_id;
    out->resource_stats   = src.resource_stats;
    out->config           = src.config;
    out->options          = src.options;
    out->weights          = src.weights;
    out->resources        = src.resources;
    out->info             = src.info;
    out->references       = src.references;
    out->banks            = src.banks;
    out->descriptions     = src.descriptions;

    out->config.text.attention->num_attention_heads /= 2;
    out->config.text.attention->num_key_value_heads /= 2;
    if (out->config.text.gdn) {
        out->config.text.gdn->linear_num_key_heads /= 2;
        out->config.text.gdn->linear_num_value_heads /= 2;
    }
    if (dense) {
        std::get<DenseConfig>(out->config.text.ffn).intermediate_size /= 2;
    }

    const auto slice_rows = [&](WeightId id) {
        auto& ref  = out->references.at(id.index);
        auto& desc = out->descriptions.at(id.index);
        if (!ref.shape.empty()) ref.shape[0] /= 2;
        if (!desc.view.shape.empty()) desc.view.shape[0] /= 2;
    };
    const auto slice_cols = [&](WeightId id) {
        auto& ref  = out->references.at(id.index);
        auto& desc = out->descriptions.at(id.index);
        if (ref.shape.size() >= 2) ref.shape.back() /= 2;
        if (desc.view.shape.size() >= 2) desc.view.shape.back() /= 2;
    };
    const auto shard_block = [&](const BlockWeights& b) {
        if (const auto* a = std::get_if<AttentionWeights>(&b.mixer)) {
            slice_rows(a->query);
            slice_rows(a->key);
            slice_rows(a->gate);
            slice_rows(a->value);
            slice_cols(a->output);
        } else {
            const auto& g = std::get<GdnWeights>(b.mixer);
            slice_rows(g.query);
            slice_rows(g.key);
            slice_rows(g.value);
            slice_rows(g.z);
            slice_rows(g.a_projection);
            slice_rows(g.b_projection);
            slice_rows(g.a_log);
            slice_rows(g.dt_bias);
            slice_cols(g.convolution); // [4, 10240] -> [4, 5120]
            slice_cols(g.output);
        }
        if (const auto* d = std::get_if<DenseWeights>(&b.ffn)) {
            slice_rows(d->gate);
            slice_rows(d->up);
            slice_cols(d->down);
        }
    };
    for (const auto& layer : out->weights.text.layers) shard_block(layer);
    if (out->weights.mtp) shard_block(out->weights.mtp->layer);
    return std::shared_ptr<const ModelDefinition>(new ModelDefinition(std::move(out)));
}

} // namespace shifter_native::models::qwen3_5
