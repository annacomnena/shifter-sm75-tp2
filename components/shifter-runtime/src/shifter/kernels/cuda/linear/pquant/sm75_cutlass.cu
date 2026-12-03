// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>

namespace shifter_native::ops::detail {
namespace {

template <int BM, int BN, int BK, int WM, int WN>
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
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,
    2,
    32,
    32,
    false,
    cutlass::arch::OpMultiplyAddSaturate>;

template <int BM, int BN, int BK, int WM, int WN>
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
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,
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

bool sm75_s8_gemm_strided(const signed char* a, int lda, const signed char* w, int ldb,
                          std::int32_t* out, int ldc, int m, int n, int k, cudaStream_t stream) {
    if (!a || !w || !out || m <= 0 || n <= 0 || k <= 0 || (k % 16) != 0 ||
        (lda % 16) != 0 || (ldb % 16) != 0 || (n % 4) != 0 || (ldc % 4) != 0) {
        return false;
    }
    const auto* pa = reinterpret_cast<const std::int8_t*>(a);
    const auto* pw = reinterpret_cast<const std::int8_t*>(w);
    if (m <= 32) {
        return run_cutlass<Sm75S8Gemm<64, 64, 64, 32, 32>>(
            pa, lda, pw, ldb, out, ldc, m, n, k, 1, 0, stream);
    }
    if (m >= 512 && n >= 8192 && k >= 2048) {
        return run_cutlass<Sm75S8Gemm<256, 128, 64, 64, 64>>(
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
