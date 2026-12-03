#include "shifter/kernels/cuda/linear_attention/gated_delta_net/control/kernels/small_split.cuh"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/control/kernels/norm.cuh"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/control/kernels/mma_launch.cuh"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/control/kernels/gemv.cuh"

namespace shifter_native::ops::detail::gdn_control {
namespace {
template <int Heads, bool Paired>
void launch_k5120_impl(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                       CudaExecutionView e) {
    using Geometry = MmaGeometry<Heads, 5120, 128, Paired>;
    if (plan.kernel == Kernel::Gemv) {
        gemv_kernel<Heads, 5120><<<2 * Heads, 256, 0, e.stream()>>>(
            static_cast<const __nv_bfloat16*>(in.x.data), static_cast<const __nv_bfloat16*>(in.a),
            static_cast<const __nv_bfloat16*>(in.b), static_cast<const float*>(in.a_log.data),
            static_cast<const float*>(in.dt_bias.data), static_cast<float*>(out.g.data),
            static_cast<float*>(out.beta.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (plan.kernel == Kernel::SmallSplit) {
        small_partial_kernel<8, 512, 4, Heads><<<dim3((2 * Heads) / 4, 10, 1), 128, 0, e.stream()>>>(
            static_cast<const __nv_bfloat16*>(in.x.data), static_cast<const __nv_bfloat16*>(in.a),
            static_cast<const __nv_bfloat16*>(in.b), static_cast<float*>(scratch.partial.data),
            in.x.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        small_reduce_kernel<Heads><<<(Heads * in.x.ne[1] + 127) / 128, 128, 0, e.stream()>>>(
            static_cast<const float*>(scratch.partial.data),
            static_cast<const float*>(in.a_log.data), static_cast<const float*>(in.dt_bias.data),
            static_cast<float*>(out.g.data), static_cast<float*>(out.beta.data), in.x.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    bool launched = false;
    switch (plan.split_k) {
    case 8:
        launched = launch_mma<Geometry, 8, 8>(in, out, scratch, e);
        break;
    case 4:
        launched = launch_mma<Geometry, 4, 16>(in, out, scratch, e);
        break;
    case 2:
        launched = launch_mma<Geometry, 2, 16>(in, out, scratch, e);
        break;
    case 1:
        launched = launch_mma<Geometry, 1, 8>(in, out, {}, e);
        break;
    default:
        throw std::logic_error("gdn_control: invalid k5120 plan");
    }
    if (!launched) (void)launch_mma<Geometry, 1, 8>(in, out, {}, e);
}

template <int Heads>
void launch_norm_k5120_impl(const Inputs& in, const Norm& norm, GdnControlOutputs out,
                            NormPlan plan, cudaStream_t stream) {
    const auto launch = [&]<int Tile, int Threads>() {
        norm_simt_kernel<Tile, Threads, Heads>
            <<<dim3(Heads, (in.x.ne[1] + Tile - 1) / Tile), Threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(in.x.data),
                static_cast<const __nv_bfloat16*>(norm.weight.data),
                static_cast<const __nv_bfloat16*>(in.a), static_cast<const __nv_bfloat16*>(in.b),
                static_cast<const float*>(in.a_log.data),
                static_cast<const float*>(in.dt_bias.data),
                static_cast<__nv_bfloat16*>(norm.normalized.data), static_cast<float*>(out.g.data),
                static_cast<float*>(out.beta.data), in.x.ne[1], norm.eps);
    };
    if (plan.tile_cols == 1)
        launch.template operator()<1, 512>();
    else if (plan.tile_cols == 2 && plan.threads == 512)
        launch.template operator()<2, 512>();
    else if (plan.tile_cols == 2)
        launch.template operator()<2, 256>();
    else
        launch.template operator()<4, 256>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_n96_k5120(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    launch_k5120_impl<48, true>(in, out, plan, scratch, e);
}

void launch_n48_k5120(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    launch_k5120_impl<24, false>(in, out, plan, scratch, e);
}

void launch_norm_n96_k5120(const Inputs& in, const Norm& norm, GdnControlOutputs out, NormPlan plan,
                           cudaStream_t stream) {
    launch_norm_k5120_impl<48>(in, norm, out, plan, stream);
}

void launch_norm_n48_k5120(const Inputs& in, const Norm& norm, GdnControlOutputs out, NormPlan plan,
                           cudaStream_t stream) {
    launch_norm_k5120_impl<24>(in, norm, out, plan, stream);
}
} // namespace shifter_native::ops::detail::gdn_control
