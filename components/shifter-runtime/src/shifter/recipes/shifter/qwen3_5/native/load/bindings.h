#pragma once

#include "shifter/recipes/shared/native/common/bindings.h"
#include "shifter/recipes/shifter/qwen3_5/native/config.h"
#include "shifter/recipes/shared/native/common/qwen/frontend/resources.h"
#include "shifter/recipes/shifter/qwen3_5/native/weights.h"

#include <string>

namespace shifter_native::models::qwen3_5::loading {

[[nodiscard]] qwen::FrontendResources bind_resources(artifact::Binder& binder,
                                                     const Config& config);

[[nodiscard]] AttentionWeights bind_attention(Bindings& bindings, const TextConfig& config,
                                              const std::string& prefix);
[[nodiscard]] DenseWeights bind_dense(Bindings& bindings, std::uint64_t hidden,
                                      std::uint64_t intermediate, const std::string& prefix,
                                      bool draft = false);
// `layer_index` is the zero-based position in the layer array. It is needed for the two
// Qwen4 stages: PLE is selected by a one-indexed config list, and that comparison is the
// only place the two conventions meet. The MTP block passes the index it occupies so a
// checkpoint with PLE on the speculative layer binds it the same way.
[[nodiscard]] HyperConnectionWeights bind_hyper_connection(Bindings& bindings,
                                                           const TextConfig& config,
                                                           const std::string& prefix,
                                                           bool injection);
[[nodiscard]] BlockWeights bind_block(Bindings& bindings, const TextConfig& config,
                                      const std::string& prefix, MixerKind mixer,
                                      std::uint32_t layer_index, bool allow_ple = true);
[[nodiscard]] TextWeights bind_text(Bindings& bindings, const TextConfig& config,
                                    const LoadOptions& options);

[[nodiscard]] MtpWeights bind_mtp(Bindings& bindings, const TextConfig& config,
                                  const TextWeights& target);
[[nodiscard]] DraftWeights bind_draft(Bindings& bindings, const DraftConfig& config,
                                      const TextConfig& target, const TextWeights& weights,
                                      const std::string& component);
void bind_dflash2(Bindings& bindings, DraftWeights& weights, const DraftConfig& config,
                  const TextConfig& target);
[[nodiscard]] ProposalWeights bind_proposal(Bindings& bindings, const artifact::Proposal& proposal,
                                            const TextConfig& target, const LoadOptions& options,
                                            std::uint32_t public_tokens);

} // namespace shifter_native::models::qwen3_5::loading
