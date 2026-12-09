// Qwen4 BF16 projection [12288, 2048]. Registered only for the decode window
// T<=8; larger batches keep the previous cuBLAS schedule through the shape
// registry's null selection. The SIMT body reads one weight pack and applies
// it to the token batch instead of spilling M>1 onto the MAGMA SIMT tile.
//
// Four active tokens halve the wasted FMA work at T=2..4 while still reading
// the weight once; the eight-token batch avoids a second weight pass at T=5..8.
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_shapes.h"
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_launch.cuh"

namespace shifter_native::ops::detail {
namespace {
using S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<8, 8, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2048>;
using S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 4>,
    2048>;
using S2 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 8>,
    2048>;
} // namespace

Bf16Launch select_bf16_n12288_k2048(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv_typed<S0>;
    if (tokens <= 4) return launch_bf16_simt_typed<S1>;
    if (tokens <= 8) return launch_bf16_simt_typed<S2>;
    return nullptr;
}
} // namespace shifter_native::ops::detail
