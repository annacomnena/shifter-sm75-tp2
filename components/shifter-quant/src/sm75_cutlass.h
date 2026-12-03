// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

namespace shq_detail {

bool sm75_cutlass_available() noexcept;

bool sm75_s4_gemm(const unsigned char* a, const unsigned char* w, float* out,
                  int m, int n, int k, cudaStream_t stream);

bool sm75_s8_gemm(const signed char* a, const signed char* w, int* out,
                  int m, int n, int k, cudaStream_t stream);

} // namespace shq_detail
