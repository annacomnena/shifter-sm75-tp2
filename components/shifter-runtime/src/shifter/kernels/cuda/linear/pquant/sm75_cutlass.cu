// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"

#include <cstdio>
#include <cstdlib>

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>

namespace shifter_native::ops::detail {
namespace {

template <int BM, int BN, int BK, int WM, int WN, int SW = 4>
using Sm75S4Gemm = cutlass::gemm::device::Gemm<
    cutlass::int4b_t, cutlass::layout::RowMajor,
    cutlass::int4b_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    std::int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, BK>,
    cutlass::gemm::GemmShape<8, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<
        float, 4, std::int32_t, float, cutlass::epilogue::thread::ScaleType::Default>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SW>,
    2,
    32,
    32,
    false,
    cutlass::arch::OpMultiplyAddSaturate>;

template <int BM, int BN, int BK, int WM, int WN, int SW = 4>
using Sm75S8Gemm = cutlass::gemm::device::Gemm<
    std::int8_t, cutlass::layout::RowMajor,
    std::int8_t, cutlass::layout::ColumnMajor,
    std::int32_t, cutlass::layout::RowMajor,
    std::int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, BK>,
    cutlass::gemm::GemmShape<8, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<
        std::int32_t, 4, std::int32_t, std::int32_t, cutlass::epilogue::thread::ScaleType::Default>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SW>,
    2,
    16,
    16,
    false,
    cutlass::arch::OpMultiplyAddSaturate>;

template <typename Gemm, typename ElemA, typename ElemB, typename ElemOut, typename ComputeScalar>
bool run_cutlass(const ElemA* a, int lda, const ElemB* w, int ldb, ElemOut* out, int ldc,
                 int m, int n, int k, ComputeScalar alpha, ComputeScalar beta,
                 cudaStream_t stream) {
    typename Gemm::Arguments args(
        {m, n, k},
        {const_cast<ElemA*>(a), lda},
        {const_cast<ElemB*>(w), ldb},
        {out, ldc},
        {out, ldc},
        {alpha, beta},
        1);
    Gemm op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return false;
    if (Gemm::get_workspace_size(args) != 0) return false;
    if (op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) return false;
    return op(stream) == cutlass::Status::kSuccess;
}

} // namespace

bool sm75_s4_gemm_strided(const unsigned char* a, int lda, const unsigned char* w, int ldb,
                          float* out, int ldc, int m, int n, int k, cudaStream_t stream) {
    if (!a || !w || !out || m <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 ||
        (lda % 32) != 0 || (ldb % 32) != 0 || (n % 8) != 0 || (ldc % 4) != 0) {
        return false;
    }
    const auto* pa = reinterpret_cast<const cutlass::int4b_t*>(a);
    const auto* pw = reinterpret_cast<const cutlass::int4b_t*>(w);
    // Experiment switch for the prefill S4 tile. Measured at the real prefill
    // shapes (m=8192, gate_up n=8704 k=5120, three passes): swizzle 8 on the
    // existing <128,256,128> tile reaches 288.3 TOPS against 226.6 for
    // <256,128,128> swizzle 4, a 21% single-kernel gain. Swizzle only changes CTA
    // rasterization, so every variant is bit-identical. Read once per process.
    static const bool s4_trace = std::getenv("SHIFTER_S4_TRACE") != nullptr;
    if (s4_trace) std::fprintf(stderr, "S4GEMM %d %d %d\n", m, n, k);
    // Measured dispatch experiment, retired. The real 32K prefill shapes
    // (m=8192; 1344x n=8704 k=640, 672x n=8704 k=5120, 672x n=5120 k=1088,
    // 336x n=5120 k=8704 per round) are traced by SHIFTER_S4_TRACE. A probe
    // bench shows <128,128,128> swizzle 8 at 141.0 TOPS against 90.4 for the
    // <128,128,64> the cascade picks on the k=640 shape, but routing it in
    // changed the family of every n>=8192 call and measured 2255.7 tok/s
    // against 2263.8 for the original cascade, so the cascade stays. Both are
    // bit-identical: swizzle and tile geometry only alter CTA rasterization.
    (void)0;
    if (m <= 32) {
        if ((k % 128) == 0 && (lda % 128) == 0 && (ldb % 128) == 0) {
            return run_cutlass<Sm75S4Gemm<64, 64, 128, 32, 32>>(
                pa, lda, pw, ldb, out, ldc, m, n, k, 1.0f, 0.0f, stream);
        }
        return run_cutlass<Sm75S4Gemm<64, 64, 64, 32, 32>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1.0f, 0.0f, stream);
    }
    if (m >= 1024 && n >= 4096 && k >= 1024) {
        return run_cutlass<Sm75S4Gemm<128, 256, 128, 64, 64>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1.0f, 0.0f, stream);
    }
    if (m >= 512 && n >= 8192 && k >= 2048) {
        return run_cutlass<Sm75S4Gemm<256, 128, 128, 64, 64>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1.0f, 0.0f, stream);
    }
    if (k >= 1024 && (k % 128) == 0) {
        return run_cutlass<Sm75S4Gemm<128, 128, 128, 64, 64>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1.0f, 0.0f, stream);
    }
    return run_cutlass<Sm75S4Gemm<128, 128, 64, 64, 64>>(
        pa, lda, pw, ldb, out, ldc, m, n, k, 1.0f, 0.0f, stream);
}

// Experiment switch: the measured best tile/swizzle differs from the original
// <256,128,64> swizzle-4 choice at the real 8704x5120 prefill shapes (see the
// wiki note). Swizzle changes only CTA rasterization and tile geometry only the
// blocking of the same integer products, so the result is bit-identical either
// way. Read once per process so a run cannot observe a mid-call flip.
enum Sm75S8Variant {
    Sm75S8Baseline = 0,  // <256,128,64> swizzle 4 (original)
    Sm75S8Tile256Swz8 = 1,  // <256,128,64> swizzle 8
    Sm75S8Tile128Swz4 = 2,  // <128,256,64> swizzle 4 (measured fastest)
};
Sm75S8Variant sm75_s8_variant() {
    static const Sm75S8Variant variant = [] {
        const char* v = std::getenv("SHIFTER_S8_GEMM_VARIANT");
        if (!v) return Sm75S8Tile128Swz4;
        if (*v == '0') return Sm75S8Baseline;
        if (*v == '1') return Sm75S8Tile256Swz8;
        return Sm75S8Tile128Swz4;
    }();
    return variant;
}

bool sm75_s8_gemm_strided(const signed char* a, int lda, const signed char* w, int ldb,
                          std::int32_t* out, int ldc, int m, int n, int k, cudaStream_t stream) {
    if (!a || !w || !out || m <= 0 || n <= 0 || k <= 0 || (k % 16) != 0 ||
        (lda % 16) != 0 || (ldb % 16) != 0 || (n % 4) != 0 || (ldc % 4) != 0) {
        return false;
    }
    const auto* pa = reinterpret_cast<const std::int8_t*>(a);
    const auto* pw = reinterpret_cast<const std::int8_t*>(w);
    const auto variant = sm75_s8_variant();
    static const bool trace = std::getenv("SHIFTER_S8_TRACE") != nullptr;
    if (trace) std::fprintf(stderr, "S8GEMM %d %d %d %d\n", m, n, k, int(variant));
    if (m <= 32) {
        return run_cutlass<Sm75S8Gemm<64, 64, 64, 32, 32>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
    }
    if (variant == Sm75S8Baseline && m >= 512 && n >= 8192 && k >= 2048) {
        return run_cutlass<Sm75S8Gemm<256, 128, 64, 64, 64>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
    }
    if (variant == Sm75S8Tile256Swz8 && m >= 512 && n >= 8192 && k >= 2048) {
        return run_cutlass<Sm75S8Gemm<256, 128, 64, 64, 64, 8>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
    }
    if (variant == Sm75S8Tile128Swz4 && m >= 256 && n >= 4096) {
        return run_cutlass<Sm75S8Gemm<128, 256, 64, 64, 64, 4>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
    }
    if (m >= 512 && n >= 4096) {
        return run_cutlass<Sm75S8Gemm<128, 256, 64, 64, 64>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
    }
    return run_cutlass<Sm75S8Gemm<128, 128, 64, 64, 64>>(
        pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
}

} // namespace shifter_native::ops::detail
