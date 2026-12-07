// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/regions/shifter/qwen3_5/cuda/attention.h"
#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shifter/qwen3_5/cuda/gdn.h"
#include "shifter/regions/shared/cuda/moe_execution.h"
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/native/include/shifter_native/ops/ple.h"

namespace shifter_native::models::qwen3_5::execution {
// Prepared composition. Each entry retains its own workspace/profile validation;
// the model program controls topology and state flow, not implementation choice.
//
// The ple and hyper-connection entries are null for Qwen3.5, which has neither. They
// are declared here rather than in a Qwen4-specific struct so that TextRun remains one
// layer loop for both checkpoints -- a second loop for two extra stages would drift
// from the first the moment either one changed. A null entry is the "this
// architecture does not have that stage" signal, and TextRun checks it before calling.
//
// The kernels themselves are not new: ple has lookup/gate/conv/state_extract and the
// hyper-connection has expand_norm/grouped_rmsnorm/combine/combine_norm/mix. What was
// missing was a place to reach them from the layer loop.
struct RegionBindings {
    ops::ProjectionKernels projections;
    decltype(&attention_projection) attention = &attention_projection;
    decltype(&gdn_norm_control) gdn_control = &gdn_norm_control;
    decltype(&gdn_projection) gdn_prefill = &gdn_projection;
    decltype(&gdn_projection_update) gdn_update = &gdn_projection_update;
    decltype(&gdn_projection_record) gdn_record = &gdn_projection_record;
    decltype(&dense_mlp) dense = &dense_mlp;
    decltype(&moe::execute) routed = &moe::execute;

    // PLE: the n-gram embedding table is looked up, gated, convolved and added. Split
    // into the same three entries the qwen4_moe projection table already names, so a
    // architecture that has PLE but a different gate shape can replace one of them.
    // The lookup's real name is ngram_embedding_lookup; the projection table's id
    // `ple_lookup` is a component name, not a function, and grepping for it in the
    // ops header finds nothing.
    decltype(&ops::ngram_embedding_lookup) ple_lookup = nullptr;
    decltype(&ops::ple_gate) ple_gate = nullptr;
    decltype(&ops::ple_conv_add_norm) ple_conv = nullptr;

    // Hyper-connection: expand the residual into four streams, norm each of them, then
    // recombine with the block output. `expand_norm` is the entry at the start of a
    // block and `combine_norm` the one that consumes the block's result, so a layer
    // calls both; keeping them separate keeps the second from re-deriving the first.
    decltype(&ops::hc_expand_norm) hc_expand_norm = nullptr;
    decltype(&ops::hc_grouped_rmsnorm) hc_grouped_norm = nullptr;
    // `hc_combine_norm` is overloaded on whether an injection tensor is present, so
    // decltype needs the target type named explicitly rather than deduced from the
    // address of an overload set.
    using HcCombineNorm = void (*)(const Tensor&, const Tensor&, const Tensor&, float,
                                   Tensor&, Tensor&, CudaExecutionView);
    HcCombineNorm hc_combine = nullptr;

    // The final mix. `hc_mix` is overloaded on whether an injection is produced, so the
    // type is named rather than deduced: the final form writes one 2048 sample and the
    // ordinary form writes a block input plus its four injection weights.
    using HcFinalMix = void (*)(const Tensor&, const ops::HcFinalMixWeights&,
                                MemoryArena&, Tensor&, CudaExecutionView);
    HcFinalMix hc_final_mix = nullptr;
};
inline const RegionBindings& default_regions() {
    static const RegionBindings value;
    return value;
}
}
