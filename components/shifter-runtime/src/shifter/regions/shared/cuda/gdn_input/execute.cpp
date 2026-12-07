#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter/kernels/cuda/linear/library/region.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_dispatch.h"
#include "shifter/regions/shared/cuda/gdn_input/pquant.h"
#include "shifter/regions/shared/cuda/gdn_input/execute.h"
#include "shifter/regions/shared/cuda/gdn_input/projected_conv.h"
#include "shifter/regions/shared/cuda/gdn_input/workspace.h"
#include <stdexcept>

namespace shifter_native::ops::detail::gdn_input {

void launch_projection(const Tensor& x, const WeightOperands& weights, ProjectedOutputs out,
                       ProjectionPlan plan, const Scratch& scratch, cudaStream_t stream) {
    const auto& w = *weights.first;
    switch (weights.format) {
    case Format::Bf16: {
        Weight qkv_w          = w;
        qkv_w.n               = out.qkv.ne[0];
        qkv_w.shape[0]        = qkv_w.n;
        qkv_w.padded_shape[0] = qkv_w.n;
        qkv_w.payload_bytes   = std::uint64_t(qkv_w.n) * w.k * sizeof(std::uint16_t);
        Tensor qkv_out        = out.qkv;
        bf16_dispatch(x, qkv_w, qkv_out, weights.policy, stream);

        Weight z_w          = w;
        z_w.n               = out.z.ne[0];
        z_w.shape[0]        = z_w.n;
        z_w.padded_shape[0] = z_w.n;
        z_w.qdata           = static_cast<const std::byte*>(w.qdata) + qkv_w.payload_bytes;
        z_w.payload_bytes   = std::uint64_t(z_w.n) * w.k * sizeof(std::uint16_t);
        Tensor z_out        = out.z;
        bf16_dispatch(x, z_w, z_out, weights.policy, stream);
        break;
    }
    case Format::Library: case Format::LibraryPair: {
        const std::array<Tensor,2> outputs{out.qkv,out.z};
        library::execute(x,w,outputs,weights.policy,stream,0,0,weights.second?0:-1);
        if(weights.second)library::execute(x,*weights.second,outputs,weights.second_policy,stream,0,0,w.n);
        break;
    }
    case Format::PquantPair: {
        MemoryArena arena(scratch.pair_backing);const std::array<Tensor,2> outputs{out.qkv,out.z};
        pquant_pair_split(x,w,*weights.second,outputs,arena,stream,weights.policy,weights.second_policy);break;
    }
    case Format::PquantInt8: {
        if (weights.signed_h512) {
            MemoryArena arena(scratch.pair_backing);
            const std::array<Tensor,2> outputs{out.qkv,out.z};
            pquant_split(x,w,outputs,&arena,stream,plan.compute==Compute::A8);
            break;
        }
        validate_pquant_weight(w);
        // Retain the native materialized QKV/Z boundary for this token extent.
        pquant_gdn_projection(x,w,out.qkv,out.z,stream,scratch.integer);
        break;
    }
    }
}

void launch_snapshot(const Tensor& x, const WeightOperands& weights, const Tensor& conv,
                     ConstStateFieldView state, HistoryDestination destination, const Tensor& valid,
                     GdnConvOutputs out, Batch batch, ConvPlan plan, const Scratch& scratch,
                     cudaStream_t stream) {
    const auto& w = *weights.first;
    switch (plan.kernel) {
    case ConvKernel::PquantFused:
        launch_pquant_gdn_snapshot_fused(x,w,conv,state,valid,destination,out.query,out.key,out.value,out.z,stream,reinterpret_cast<std::uint8_t*>(scratch.integer.codes),scratch.integer.scales,scratch.integer.residual);
        return;
    case ConvKernel::Materialized:
        break;
    }
    const Tensor flat_x = x.view({weights.geometry.input_rows, batch.columns()});
    Tensor flat_z       = out.z.view({weights.geometry.value_rows, batch.columns()});
    launch_projection(flat_x, weights, {scratch.projected, flat_z}, plan.projection, scratch,
                      stream);
    const Tensor projected =
        scratch.projected.view({weights.geometry.channels(), batch.tokens, batch.rows});
    if (plan.post != ProjectedConvKernel::Sequential)
        launch_gdn_projected_conv_parallel_snapshot(projected, conv, state, valid, destination,
                                                    out.query, out.key, out.value, plan.post,
                                                    stream);
    else
        launch_gdn_projected_conv_snapshot(projected, conv, state, valid, destination, out.query,
                                           out.key, out.value, stream);
}

void launch_record(const Tensor& x, const WeightOperands& weights, const Tensor& conv,
                   ConstStateFieldView state, const Tensor& valid, GdnConvOutputs out,
                   Tensor& record, Batch batch, ConvPlan plan, const Scratch& scratch,
                   cudaStream_t stream) {
    const auto& w = *weights.first;
    switch (plan.kernel) {
    case ConvKernel::PquantFused:
        launch_pquant_gdn_record_fused(x,w,conv,state,valid,record,out.query,out.key,out.value,out.z,stream);
        return;
    case ConvKernel::Materialized:
        break;
    }
    const Tensor flat_x = x.view({weights.geometry.input_rows, batch.columns()});
    const ProjectedOutputs projected{record.view({weights.geometry.channels(), batch.columns()}),
                                     out.z.view({weights.geometry.value_rows, batch.columns()})};
    launch_projection(flat_x, weights, projected, plan.projection, scratch, stream);
    if (plan.post != ProjectedConvKernel::Sequential)
        launch_gdn_projected_conv_parallel_record(record, conv, state, valid, out.query, out.key,
                                                  out.value, plan.post, stream);
    else
        launch_gdn_projected_conv_record(record, conv, state, valid, out.query, out.key, out.value,
                                         stream);
}

} // namespace shifter_native::ops::detail::gdn_input
