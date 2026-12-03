#pragma once

#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <array>
#include <cstdint>

namespace shifter_native::ops {

/**
 * Per-rank ping-pong scratch slots and monotonic NVLink sequence counters for
 * CUDA-graph-safe TP=2 all-reduce + residual addition.
 */
struct TpP2pState {
    int rank = 0;
    std::int32_t hidden_size = 0;
    std::int32_t max_tokens = 0;
    std::array<void*, 2> local_slots{};
    std::array<const void*, 2> peer_slots{};
    unsigned long long* local_seq = nullptr;
    const volatile unsigned long long* peer_seq = nullptr;

    [[nodiscard]] bool enabled() const noexcept {
        return local_seq != nullptr && peer_seq != nullptr;
    }

    [[nodiscard]] Tensor local_slot_tensor(int slot, std::int32_t tokens, Device device) const {
        return Tensor(local_slots.at(slot), device, DType::BF16, {hidden_size, tokens});
    }
};

/**
 * Computes residual[i] = residual[i] + (local[i] + peer[i]) in FP32 and stores BF16.
 *
 * Performs a device-side NVLink release/acquire barrier via local_seq/peer_seq
 * without host synchronization, making it safe for CUDA Graph capture and replay.
 */
void p2p_allreduce_residual_bf16(const TpP2pState& tp, int slot, std::int32_t tokens,
                                 Tensor& residual, CudaExecutionView execution);

} // namespace shifter_native::ops
