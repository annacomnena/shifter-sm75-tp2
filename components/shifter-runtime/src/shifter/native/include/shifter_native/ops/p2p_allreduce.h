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

/**
 * Computes contribution[i] = local[i] + peer[i] in FP32, with no residual.
 *
 * Expert parallelism needs exactly this and cannot use the entry above:
 * `p2p_allreduce_residual_bf16` folds the residual into the sum, and since both
 * replicas hold the residual, doing that at the expert boundary counts it twice.
 * The plan fixes the order -- reduce the contributions, then apply the residual
 * once on each replica -- so this entry exists to make that order expressible.
 *
 * The slots are the same ping-pong buffers as the bf16 path, but interpreted as
 * FP32, so a caller must not mix the two on one slot without resizing it.
 */
void p2p_sum_contribution_f32(const TpP2pState& tp, int slot, std::int32_t tokens,
                              Tensor& contribution, CudaExecutionView execution);

/**
 * Computes contribution[i] = BF16(FP32(local[i]) + FP32(peer[i])) without adding residual.
 */
void p2p_sum_contribution_bf16(const TpP2pState& tp, int slot, std::int32_t tokens,
                               Tensor& contribution, CudaExecutionView execution);

} // namespace shifter_native::ops
