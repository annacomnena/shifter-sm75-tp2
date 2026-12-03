// SPDX-License-Identifier: Apache-2.0
#include "sm75_cutlass.h"

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>

namespace shq_detail {

namespace {

template <int BM, int BN, int BK, int WM, int WN>
using Sm75S4Gemm = cutlass::gemm::device::Gemm<
    cutlass::int4b_t, cutlass::layout::RowMajor,
    cutlass::int4b_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, BK>,
    cutlass::gemm::GemmShape<8, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<
        float, 4, int32_t, float, cutlass::epilogue::thread::ScaleType::Default>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,
    2,
    32,
    32,
    false,
    cutlass::arch::OpMultiplyAddSaturate>;

template <int BM, int BN, int BK, int WM, int WN>
using Sm75S8Gemm = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,
    int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor,
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, BK>,
    cutlass::gemm::GemmShape<8, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<
        int32_t, 4, int32_t, int32_t, cutlass::epilogue::thread::ScaleType::Default>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,
    2,
    16,
    16,
    false,
    cutlass::arch::OpMultiplyAddSaturate>;

template <typename Gemm, typename ElemA, typename ElemB, typename ElemOut, typename ComputeScalar>
bool run_cutlass(const ElemA* a, const ElemB* w, ElemOut* out,
                 int m, int n, int k, ComputeScalar alpha, ComputeScalar beta,
                 cudaStream_t stream) {
    typename Gemm::Arguments args(
        {m, n, k},
        {const_cast<ElemA*>(a), k},
        {const_cast<ElemB*>(w), k},
        {out, n},
        {out, n},
        {alpha, beta},
        1);
    Gemm op;
    if (op.can_implement(args) != cutlass::Status::kSuccess)
        return false;
    if (Gemm::get_workspace_size(args) != 0)
        return false;
    if (op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess)
        return false;
    return op(stream) == cutlass::Status::kSuccess;
}

} // namespace

bool sm75_cutlass_available() noexcept {
    return true;
}

bool sm75_s4_gemm(const unsigned char* a, const unsigned char* w, float* out,
                  int m, int n, int k, cudaStream_t stream) {
    if (!a || !w || !out || m <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 || (n % 8) != 0)
        return false;
    const auto* pa = reinterpret_cast<const cutlass::int4b_t*>(a);
    const auto* pw = reinterpret_cast<const cutlass::int4b_t*>(w);
    if (m <= 32) {
        return run_cutlass<Sm75S4Gemm<64, 64, 128, 32, 32>>(pa, pw, out, m, n, k, 1.0f, 0.0f, stream);
    }
    if (m >= 1024 && n >= 4096 && k >= 1024) {
        return run_cutlass<Sm75S4Gemm<128, 256, 128, 64, 64>>(pa, pw, out, m, n, k, 1.0f, 0.0f, stream);
    }
    if (m >= 512 && n >= 8192 && k >= 2048) {
        return run_cutlass<Sm75S4Gemm<256, 128, 128, 64, 64>>(pa, pw, out, m, n, k, 1.0f, 0.0f, stream);
    }
    return run_cutlass<Sm75S4Gemm<128, 128, 128, 64, 64>>(pa, pw, out, m, n, k, 1.0f, 0.0f, stream);
}

bool sm75_s8_gemm(const signed char* a, const signed char* w, int* out,
                  int m, int n, int k, cudaStream_t stream) {
    if (!a || !w || !out || m <= 0 || n <= 0 || k <= 0 || (k % 16) != 0 || (n % 8) != 0)
        return false;
    if (m <= 32) {
        return run_cutlass<Sm75S8Gemm<64, 64, 64, 32, 32>>(a, w, out, m, n, k, 1, 0, stream);
    }
    if (m >= 1024 && n >= 4096) {
        return run_cutlass<Sm75S8Gemm<128, 256, 64, 64, 64>>(a, w, out, m, n, k, 1, 0, stream);
    }
    return run_cutlass<Sm75S8Gemm<128, 128, 64, 64, 64>>(a, w, out, m, n, k, 1, 0, stream);
}

} // namespace shq_detail
