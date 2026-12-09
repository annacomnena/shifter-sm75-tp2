// Qwen4 hyper-connection up projection: [wide=8192, rank=256].
//
// This is the same 4 MiB weight read as the down projection, only with the
// contraction axis reversed. The small-M path keeps the weight row in a warp
// and reuses it across the four-token batch; 1024 CTAs cover 8192 rows.
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_shapes.h"
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_launch.cuh"

namespace shifter_native::ops::detail {
namespace {
using S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<8, 1, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    256>;
using S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 1, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 4>,
    256>;
using S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 3>, 256>;
using S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 16, 2, 64, 3>, 256>;
using S4 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 64, 64, 16, 8, 4, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    256>;
} // namespace

Bf16Launch select_bf16_n8192_k256(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv_typed<S0>;
    if (tokens <= 8) return launch_bf16_simt_typed<S1>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma_typed<S2>;
    if (tokens <= 64) return launch_bf16_sliced_k_mma_typed<S3>;
    return launch_bf16_mma_typed<S4>;
}
} // namespace shifter_native::ops::detail
