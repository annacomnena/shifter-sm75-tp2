// SPDX-License-Identifier: Apache-2.0
// Which S8 GEMM path handles the shapes the prefill actually issues?
#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include <cstdio>
using namespace shifter_native;
using namespace shifter_native::ops::detail;
int main() {
    const Device dev = Device::cuda(0);
    CudaDeviceScope scope(dev);
    struct C { const char* label; int n, k, t; };
    const C cases[] = {
        {"gdn qkv",     8192,  5120, 512},
        {"gdn out",     5120,  3072, 512},
        {"attn qkv",   14336,  5120, 512},
        {"attn out",    5120,  6144, 512},
        {"gdn z",       6144,  5120, 512},
    };
    for (const auto& c : cases) {
        DeviceBuffer a(dev, std::size_t(c.t) * c.k + 256);
        DeviceBuffer w(dev, std::size_t(c.n) * c.k);
        DeviceBuffer out(dev, std::size_t(c.t) * c.n * sizeof(std::int32_t));
        const bool ok = sm75_s8_gemm_strided(
            static_cast<const signed char*>(a.data()), c.k,
            static_cast<const signed char*>(w.data()), c.k,
            static_cast<std::int32_t*>(out.data()), c.n, c.t, c.n, c.k, nullptr);
        std::printf("%-12s N=%-6d K=%-5d T=%-4d CUTLASS S8: %s\n", c.label, c.n, c.k, c.t,
                    ok ? "OK" : "UNSUPPORTED");
    }
    return 0;
}
