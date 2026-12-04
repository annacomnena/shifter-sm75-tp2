// SPDX-License-Identifier: Apache-2.0
// Peak INT8 Tensor Core throughput probe for SM75.
//
// The A8 path (attention and GDN projections) issues one INT8 GEMM per
// projection, so its ceiling is whatever sm75_s8_gemm_strided delivers on this
// part. Measuring that directly separates "the GEMM is inefficient" from
// "the surrounding quantize/finish/transpose work is the cost".
//
//   ./shifter_sm75_s8_peak_probe
//
// Shapes are the production A8 projections after TP=2 splits the output rows.

#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

#include <cstdio>
#include <cuda_runtime.h>

using namespace shifter_native;
using namespace shifter_native::ops::detail;

int main() {
    const Device device = Device::cuda(0);
    CudaDeviceScope scope(device);

    struct Case {
        const char* label;
        int n;  // output rows after the tensor-parallel split
        int k;  // input width
    };
    const Case cases[] = {
        {"gdn qkv/z", 8192, 5120},
        {"gdn out", 5120, 10240},
        {"attn qkv", 7168, 5120},
        {"attn out", 8704, 17408},
    };
    const int tokens = 512;
    const int repeats = 30;

    std::printf("%-10s %7s %7s %9s %9s %9s\n", "shape", "n", "k", "ms", "TMAC/s", "TOPS");
    for (const auto& c : cases) {
        DeviceBuffer a(device, std::size_t(tokens) * c.k);
        DeviceBuffer w(device, std::size_t(c.n) * c.k);
        DeviceBuffer out(device, std::size_t(tokens) * c.n * sizeof(std::int32_t));
        const auto launch = [&] {
            return sm75_s8_gemm_strided(
                static_cast<const signed char*>(a.data()), c.k,
                static_cast<const signed char*>(w.data()), c.k,
                static_cast<std::int32_t*>(out.data()), c.n, tokens, c.n, c.k, nullptr);
        };
        if (!launch()) {
            std::printf("%-10s %7d %7d  unsupported\n", c.label, c.n, c.k);
            continue;
        }
        cudaDeviceSynchronize();
        cudaEvent_t begin, end;
        cudaEventCreate(&begin);
        cudaEventCreate(&end);
        cudaEventRecord(begin);
        for (int i = 0; i < repeats; ++i) launch();
        cudaEventRecord(end);
        cudaEventSynchronize(end);
        float ms = 0;
        cudaEventElapsedTime(&ms, begin, end);
        ms /= repeats;
        // A multiply-accumulate contributes two floating-point operations.
        const double tops = 2.0 * c.n * c.k * tokens / (ms / 1000.0) / 1e12;
        std::printf("%-10s %7d %7d %9.3f %9.1f %9.1f\n", c.label, c.n, c.k, ms, tops / 2, tops);
    }
    return 0;
}
