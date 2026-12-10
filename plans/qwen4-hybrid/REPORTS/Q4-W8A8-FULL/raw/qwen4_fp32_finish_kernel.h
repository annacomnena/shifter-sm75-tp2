#pragma once

#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"

namespace qwen4_fp32_finish {

// Diagnostic entry point. Reproduces the production H512 -> INT8 activation
// quantizer -> SM75 INT8 GEMM -> finish sequence and returns pre-rounding FP32.
void launch(shifter_native::DeviceContext& device,
            const shifter_native::Weight& weight,
            const void* input, int ordinal, int columns, int tokens, float* fp32,
            shifter_native::MemoryArena& workspace);
void launch_unrotated(
    shifter_native::DeviceContext& device,
    const shifter_native::Weight& weight,
    const void* input, int ordinal, int columns, int tokens, float* fp32,
    shifter_native::MemoryArena& workspace);

} // namespace qwen4_fp32_finish
