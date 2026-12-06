#pragma once

#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/schedule.cuh"

namespace shifter_native::ops::detail {

// Whether the wide-key variant's arena leaves room for the kernel's static shared
// storage. SM75 reports 65536 for the opt-in ceiling, which equals the arena at
// KeyTile = 64, so the wide variant is not selectable there. Compile-time rather
// than a runtime check because kArenaBytes feeds a template parameter.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
inline constexpr bool kInt8KvGroupedWidenFits = true;
#else
inline constexpr bool kInt8KvGroupedWidenFits = false;
#endif

template <class G, int Tokens>
struct Int8KvGroupedInstance {
    static_assert(Tokens > 0 && Tokens * G::GroupSize <= 64);
    static constexpr int kRowTiles  = (Tokens * G::GroupSize + 15) / 16;
    // WideKeys doubles KeyTile, and KeyTile drives kArenaBytes = 4 * KeyTile * 256,
    // so it takes the dynamic arena from 32768 B to 65536 B at KeyTile = 64. That is
    // exactly the opt-in ceiling on SM75 (cudaDevAttrMaxSharedMemoryPerBlockOptin),
    // leaving nothing for the kernel's own static shared storage, so every wide-key
    // instance fails cudaFuncSetAttribute before it runs.
    // A device that offers no headroom above 65536 cannot host the wide variant.
    static constexpr bool kWideKeys = G::GroupSize == 8 && kRowTiles >= 3 &&
                                      kInt8KvGroupedWidenFits;
    using Schedule                  = Int8KvGroupedMmaSchedule<Tokens,
                                              kWideKeys        ? 4 * kRowTiles
                                                               : kRowTiles <= 2 ? 8
                                                                                : 2 * kRowTiles,
                                              kWideKeys ? 64 : 32, kWideKeys ? 1 : 2>;
    using Merge                     = Int8KvMergeSchedule<G::QHeads == 24 ? 256 : 64>;
};

using Int8KvTiledInstance     = Int8KvTiledMmaSchedule<64, 64, 128>;
using Int8KvTiledSm75Instance = Int8KvTiledMmaSchedule<32, 32, 128>;

} // namespace shifter_native::ops::detail
