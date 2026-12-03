// SPDX-License-Identifier: Apache-2.0
// Peak INT4 Tensor Core throughput probe for SM75.
//
// The runtime's MLP path issues three INT4 GEMMs per projection, so the
// achievable prefill rate is bounded by what sm75_s4_gemm_strided delivers on
// this part. This measures that directly instead of inferring it from a full
// prefill, where KV, attention, allreduce and graph launch all dilute the
// number.
//
//   ./sm75_s4_peak_probe           # default sweep
//   ./sm75_s4_peak_probe 5120 17408 5120 512
//
// Arguments are (N, K, tokens, repeats). N and K match the 27B down projection.

#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

using namespace shifter_native;
using namespace shifter_native::ops::detail;

namespace {

struct Case {
    const char* label;
    int n;   // rows of the weight
    int k;   // columns of the weight
};

double time_case(const Case& c, int tokens, int repeats) {
    const Device device = Device::cuda(0);
    CudaDeviceScope scope(device);
    // Both operands and the output live in device memory; the probe only needs
    // the GEMM shape, so the contents stay uninitialised.
    DeviceBuffer a(device, std::size_t(tokens) * c.k / 2);
    DeviceBuffer w(device, std::size_t(c.n) * c.k / 2);
    DeviceBuffer out(device, std::size_t(tokens) * c.n * sizeof(float));

    // Warm up: first call pays for kernel module load and any lazy setup.
    for (int i = 0; i < 3; ++i) {
        if (!sm75_s4_gemm_strided(static_cast<const unsigned char*>(a.data()), c.k,
                                  static_cast<const unsigned char*>(w.data()), c.k,
                                  static_cast<float*>(out.data()), c.n, tokens, c.n, c.k,
                                  nullptr))
            std::printf("  %-22s launch unsupported\n", c.label);
    }
    cudaEvent_t begin, end;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);
    cudaEventRecord(begin);
    for (int i = 0; i < repeats; ++i) {
        if (!sm75_s4_gemm_strided(static_cast<const unsigned char*>(a.data()), c.k,
                                  static_cast<const unsigned char*>(w.data()), c.k,
                                  static_cast<float*>(out.data()), c.n, tokens, c.n, c.k,
                                  nullptr))
            return -1.0;
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, begin, end);
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    (void)scope;
    return double(ms) / repeats;
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("SM75 INT4 (s4) Tensor Core throughput probe\n");

    std::vector<Case> cases;
    if (argc >= 5) {
        cases.push_back({argv[1], std::atoi(argv[2]), std::atoi(argv[3])});
        const int repeats = std::atoi(argv[4]);
        const int t = std::atoi(argv[3]);
        const double ms = time_case(cases[0], t, repeats);
        if (ms < 0) {
            std::printf("launch unsupported\n");
            return 1;
        }
        const double macs = double(cases[0].n) * cases[0].k * t;
        std::printf("  %-20s N=%-6d K=%-6d T=%-5d %8.3f ms  %8.2f TOPS\n", cases[0].label,
                    cases[0].n, cases[0].k, t, ms, 2.0 * macs / (ms * 1e9));
        return 0;
    }

    cases = {
        {"down (27B)", 5120, 17408},
        {"gate_up (27B)", 17408, 5120},
        {"attn qkv", 8192, 5120},
        {"gdn value", 6144, 5120},
    };
    const int tokens[] = {128, 512, 1024, 2048};
    const int repeats = 20;

    std::printf("%-16s %6s %6s %6s %10s %10s %10s\n", "weight", "N", "K", "T", "ms", "TOPS", "eff %");
    // 2080 Ti INT4 Tensor peak at the stock boost clock.
    constexpr double kPeakInt4Tops = 107.6;
    for (const auto& c : cases) {
        for (int t : tokens) {
            const double ms = time_case(c, t, repeats);
            if (ms < 0) {
                std::printf("%-16s %6d %6d %6d  unsupported\n", c.label, c.n, c.k, t);
                continue;
            }
            const double macs = double(c.n) * c.k * t;
            const double tops = 2.0 * macs / (ms * 1e9);
            std::printf("%-16s %6d %6d %6d %10.3f %10.2f %9.1f%%\n", c.label, c.n, c.k, t, ms,
                        tops, 100.0 * tops / kPeakInt4Tops);
        }
    }

    int clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    std::printf("\nSM clock attribute: %.0f MHz (this is the max, not the sustained value)\n",
                double(clock_khz) / 1000.0);
    return 0;
}
