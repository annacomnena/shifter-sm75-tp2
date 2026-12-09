// Qwen4 hyper-connection block injection: [streams=4, wide=8192] -> FP32.
//
// N=4 is the extreme of the skinny projection family. cuBLAS keeps the MAGMA
// 64x16 tile and launches a single CTA on the whole GPU, so one decode window
// costs 510-770 us per layer. The small-M path spreads K across all eight warps
// of each row and writes the FP32 coefficient plane directly.
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_shapes.h"
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_launch.cuh"

namespace shifter_native::ops::detail {
namespace {
using S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<8, 8, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    8192>;
using S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 8, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 4>,
    8192>;
using S2 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 3>, 8192>>;
using S3 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 2, 64, 3>, 8192>>;
using S4 = Bf16RowTailSchedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 64, 64, 16, 8, 4, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    8192>>;
} // namespace

Bf16Launch select_bf16_n4_k8192(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv_typed<S0>;
    if (tokens <= 8) return launch_bf16_simt_typed<S1>;
    if (tokens <= 64) return launch_bf16_sliced_k_mma_typed<S2>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma_typed<S3>;
    return launch_bf16_mma_typed<S4>;
}
} // namespace shifter_native::ops::detail
