// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace shifter_native::ops::detail {

bool sm75_s4_gemm_strided(const unsigned char* a, int lda, const unsigned char* w, int ldb,
                          float* out, int ldc, int m, int n, int k, cudaStream_t stream);

bool sm75_s8_gemm_strided(const signed char* a, int lda, const signed char* w, int ldb,
                          std::int32_t* out, int ldc, int m, int n, int k, cudaStream_t stream);

} // namespace shifter_native::ops::detail
