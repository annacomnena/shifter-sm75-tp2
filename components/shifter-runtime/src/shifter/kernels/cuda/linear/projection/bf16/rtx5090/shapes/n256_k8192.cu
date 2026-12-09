// Qwen4 hyper-connection down projection: [rank=256, wide=8192].
//
// At T<=8 the only useful work is reading the 4 MiB weight once. cuBLAS emits a
// MAGMA SIMT GEMM here whose 64-row tile launches four CTAs for the whole GPU,
// so one small-M window costs ~615 us per layer. The SIMT schedule keeps one
// weight pack in registers and applies it to the four-token batch, splitting K
// across two warps per row: 64 CTAs read the row exactly once.
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_shapes.h"
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_launch.cuh"

namespace shifter_native::ops::detail {
namespace {
using S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<8, 8, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    8192>;
using S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 4>,
    8192>;
using S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 3>, 8192>;
using S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 16, 2, 64, 3>, 8192>;
using S4 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 64, 64, 16, 8, 4, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    8192>;
} // namespace

Bf16Launch select_bf16_n256_k8192(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv_typed<S0>;
    if (tokens <= 8) return launch_bf16_simt_typed<S1>;
    if (tokens <= 64) return launch_bf16_sliced_k_mma_typed<S2>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma_typed<S3>;
    return launch_bf16_mma_typed<S4>;
}
} // namespace shifter_native::ops::detail
