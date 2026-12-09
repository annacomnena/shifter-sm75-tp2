#pragma once
#include "shifter/kernels/cuda/linear/kernels/bf16/bf16_launch.h"
#include "shifter/kernels/cuda/linear/kernels/bf16/bf16_template_launch.cuh"

namespace shifter_native::ops::detail {
template <class Schedule>
void launch_bf16_gemv(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_gemv<Schedule>(bf16_a16_operands(x, w),
                                   LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                   LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_simt(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_simt<Schedule>(bf16_a16_operands(x, w),
                                   LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                   LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_mma<Schedule>(bf16_a16_operands(x, w),
                                  LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                  LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_sliced_k_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_sliced_k_mma<Schedule>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_tma_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      LinearIdentityEpilogue{}, stream);
}

// Shape selectors normally publish a BF16 output policy. The Qwen4 block
// injection also consumes the same contraction as an FP32 coefficient plane,
// so these overloads bind the destination policy from the caller's dtype. They
// exist only for the small-M shapes that need this second representation; the
// schedules are otherwise identical to their BF16 counterparts.
template <class Schedule>
void launch_bf16_gemv_typed(const Tensor& x, const Weight& w, Tensor& out,
                            cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    if (out.dtype == DType::FP32)
        launch_bf16_a16_gemv<Schedule>(p, LinearF32Output{static_cast<float*>(out.data), w.n},
                                       LinearIdentityEpilogue{}, stream);
    else
        launch_bf16_a16_gemv<Schedule>(p,
                                       LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                       LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_simt_typed(const Tensor& x, const Weight& w, Tensor& out,
                            cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    if (out.dtype == DType::FP32)
        launch_bf16_a16_simt<Schedule>(p, LinearF32Output{static_cast<float*>(out.data), w.n},
                                       LinearIdentityEpilogue{}, stream);
    else
        launch_bf16_a16_simt<Schedule>(p,
                                       LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                       LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_sliced_k_mma_typed(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    if (out.dtype == DType::FP32)
        launch_bf16_a16_sliced_k_mma<Schedule>(
            p, LinearF32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{},
            stream);
    else
        launch_bf16_a16_sliced_k_mma<Schedule>(
            p, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
            LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_bf16_mma_typed(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    if (out.dtype == DType::FP32)
        launch_bf16_a16_mma<Schedule>(p, LinearF32Output{static_cast<float*>(out.data), w.n},
                                      LinearIdentityEpilogue{}, stream);
    else
        launch_bf16_a16_mma<Schedule>(p,
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      LinearIdentityEpilogue{}, stream);
}
} // namespace shifter_native::ops::detail
