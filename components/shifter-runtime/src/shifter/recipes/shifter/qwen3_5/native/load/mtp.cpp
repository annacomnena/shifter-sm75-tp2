#include "shifter/recipes/shifter/qwen3_5/native/load/bindings.h"

namespace shifter_native::models::qwen3_5::loading {

MtpWeights bind_mtp(Bindings& b, const TextConfig& config, const TextWeights& target) {
    const auto h = config.hidden_size;
    MtpWeights out;
    if (config.hyper_connection) {
        out.e_proj         = b.parameter("mtp/e_proj", {h, h}, {"mtp/normalized_embedding"});
        out.h_proj         = b.parameter("mtp/h_proj", {h, h}, {"mtp/normalized_hidden"});
        out.embedding_norm = b.direct("mtp/embedding_norm", {h});
        out.hidden_norm    = b.direct("mtp/hidden_norm", {config.hyper_connection->count * h});
        out.hyper_connection_mixer = bind_hyper_connection(b, config, "mtp/", false);
    } else {
        out.input_projection = b.parameter("mtp/input_projection", {h, 2ULL * h}, {"mtp/stem_input"});
        out.embedding_norm   = b.direct("mtp/embedding_norm", {h});
        out.hidden_norm      = b.direct("mtp/hidden_norm", {h});
        out.final_norm       = b.direct("mtp/final_norm", {h});
    }
    // MTP block uses its own single layer and never binds PLE even on PLE-enabled models.
    out.layer           = bind_block(b, config, "mtp/layers/0/", MixerKind::FullAttention, 0, false);
    out.token_embedding = target.token_embedding;
    out.output_head     = target.output_head;
    return out;
}

} // namespace shifter_native::models::qwen3_5::loading
