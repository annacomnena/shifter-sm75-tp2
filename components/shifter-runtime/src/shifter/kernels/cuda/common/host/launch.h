#pragma once

#include "shifter/recipes/types/cuda/native/core/device.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace shifter_native::ops::common {

inline int device_max_optin_shared_bytes() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return optin;
}

// AlwaysDynamic is for kernels that declare extern shared storage at every size.
// Their static shared storage also counts against the default limit, so explicitly
// admit the requested dynamic capacity even when it alone fits within 48 KiB.
template <int Bytes, auto Kernel, bool AlwaysDynamic = false>
int prepare_shared() {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 48 * 1024 || (AlwaysDynamic && Bytes > 0)) {
        static std::uint64_t configured_mask = 0;
        static std::mutex mu;
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        if (device >= 0 && device < 64) {
            const std::uint64_t bit = 1ULL << device;
            if ((__atomic_load_n(&configured_mask, __ATOMIC_ACQUIRE) & bit) == 0) {
                std::lock_guard<std::mutex> lock(mu);
                if ((configured_mask & bit) == 0) {
                    CUDA_CHECK(cudaFuncSetAttribute(
                        Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
                    __atomic_store_n(&configured_mask, configured_mask | bit, __ATOMIC_RELEASE);
                }
            }
        } else {
            CUDA_CHECK(
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
        }
        return Bytes;
    } else {
        return AlwaysDynamic ? Bytes : 0;
    }
}

// Slice only when the selected kernel would exceed grid.y; this is not model chunking.
inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    if (tokens <= 0 || columns_per_block <= 0) {
        throw std::invalid_argument("token slicing requires positive dimensions");
    }
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset         = 0;
    while (offset < tokens) {
        const std::int32_t count = static_cast<std::int32_t>(
            std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

} // namespace shifter_native::ops::common
