#pragma once

#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace shifter_native::ops {

inline constexpr std::int32_t kIndexerTailHeadDim = 128;
inline constexpr std::int32_t kIndexerTailRotaryDim = 64;
inline constexpr std::int32_t kIndexerTailRotaryHalf = kIndexerTailRotaryDim / 2;
inline constexpr std::int32_t kIndexerTailCompressRatio = 4;
inline constexpr std::int32_t kIndexerTailSlots = kIndexerTailCompressRatio - 1;

#if defined(__CUDACC__)
#define SHIFTER_INDEXER_TAIL_HD __host__ __device__
#else
#define SHIFTER_INDEXER_TAIL_HD
#endif

SHIFTER_INDEXER_TAIL_HD constexpr std::int64_t indexer_bf16_offset(
        std::int32_t component, std::int32_t channels, std::int32_t position,
        std::int32_t positions, std::int32_t batch_index) {
    return static_cast<std::int64_t>(component) +
           static_cast<std::int64_t>(channels) *
               (static_cast<std::int64_t>(position) +
                static_cast<std::int64_t>(positions) * batch_index);
}

SHIFTER_INDEXER_TAIL_HD constexpr std::int64_t indexer_tail_rotation_offset(
        std::int32_t component, std::int32_t rotary_index, std::int32_t slot,
        std::int32_t batch_index) {
    return static_cast<std::int64_t>(component) +
           static_cast<std::int64_t>(2) *
               (static_cast<std::int64_t>(rotary_index) +
                static_cast<std::int64_t>(kIndexerTailRotaryDim) *
                    (slot + static_cast<std::int64_t>(kIndexerTailSlots) *
                                batch_index));
}

SHIFTER_INDEXER_TAIL_HD constexpr std::int64_t
indexer_tail_current_rotation_offset(
        std::int32_t batch_index, std::int32_t component, std::int32_t token,
        std::int32_t rotary_index, std::int32_t width) {
    return static_cast<std::int64_t>(component) +
           static_cast<std::int64_t>(2) *
               (static_cast<std::int64_t>(rotary_index) +
                static_cast<std::int64_t>(kIndexerTailRotaryDim) *
                    (static_cast<std::int64_t>(token) +
                     static_cast<std::int64_t>(width) * batch_index));
}

SHIFTER_INDEXER_TAIL_HD constexpr bool half_open_ranges_overlap(
        std::uintptr_t first_begin, std::uintptr_t first_end,
        std::uintptr_t second_begin, std::uintptr_t second_end) {
    return first_begin < second_end && second_begin < first_end;
}

#undef SHIFTER_INDEXER_TAIL_HD

struct IndexerTailGeometry {
    std::int32_t batch = 1;
    std::int32_t head_dim = kIndexerTailHeadDim;
    std::int32_t compress_ratio = kIndexerTailCompressRatio;
    std::int32_t rotary_dim = kIndexerTailRotaryDim;
    float rms_norm_epsilon = 1.0e-6F;
};

struct IndexerTailInputs {
    Tensor raw_keys;               // BF16 [D,W,B]
    Tensor current_rotation;       // BF16 [2,R,W,B], main-RoPE cos/sin for each token
    Tensor previous_tail;          // BF16 [D,3,B], retained raw keys in slots 0..count-1
    Tensor previous_rotation;      // BF16 [2,R,3,B], BF16 cos/sin in the same slots
    Tensor previous_count;         // I32 [B], retained raw-token count, 0..3
};

struct IndexerTailOutputs {
    Tensor compressed_keys;   // BF16 [D,Gmax,B]; write each batch's valid prefix
    Tensor next_tail;         // BF16 [D,3,B]
    Tensor next_rotation;     // BF16 [2,R,3,B]
    Tensor next_count;        // I32 [B]
};

// Consume raw indexer keys and the main RoPE's BF16 cos/sin for this chunk. Each
// complete group is formed from the retained tail followed by the new keys. The
// group mean is accumulated in FP32, cast to BF16, normalized by learned
// RMSNorm(1 + w), and rotated by the group-first token's BF16 cos/sin table.
// Remaining keys are stored in destination slots 0..next_count-1 together with
// the same source cos/sin; all unused slots are zero. The source arrays are
// read-only. The caller retains previous_rotation for tokens carried across
// chunks because current_rotation only covers this chunk.
void indexer_tail(const IndexerTailInputs& inputs, const IndexerTailGeometry& geometry,
                  const Tensor& key_norm_weight, const IndexerTailOutputs& outputs,
                  CudaExecutionView execution);

} // namespace shifter_native::ops
