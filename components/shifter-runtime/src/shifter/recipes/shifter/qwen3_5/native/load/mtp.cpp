#include "shifter/recipes/shifter/qwen3_5/native/load/bindings.h"

namespace shifter_native::models::qwen3_5::loading {

MtpWeights bind_mtp(Bindings& b, const TextConfig& config, const TextWeights& target) {
    const auto h = config.hidden_size;
    MtpWeights out;
    out.input_projection = b.parameter("mtp/input_projection", {h, 2ULL * h}, {"mtp/stem_input"});
    out.embedding_norm   = b.direct("mtp/embedding_norm", {h});
    out.hidden_norm      = b.direct("mtp/hidden_norm", {h});
    out.final_norm       = b.direct("mtp/final_norm", {h});
    // Index 0 of the MTP block's own single layer, not of the text stack: PLE on a
    // speculative layer would be its own selection, and passing the text index here
    // would bind the wrong table range.
    out.layer            = bind_block(b, config, "mtp/layers/0/", MixerKind::FullAttention, 0);
    out.token_embedding  = target.token_embedding;
    out.output_head      = target.output_head;
    return out;
}

} // namespace shifter_native::models::qwen3_5::loading
