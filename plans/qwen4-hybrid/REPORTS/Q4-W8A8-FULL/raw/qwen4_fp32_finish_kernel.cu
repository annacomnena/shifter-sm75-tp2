#include "qwen4_fp32_finish_kernel.h"

#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/kernels/cuda/linear/pquant/a8.cuh"
#include "shifter/kernels/cuda/linear/pquant/blas.h"
#include "shifter_quant/cuda/linear_epilogue.cuh"
#include "shifter_quant/cuda/linear_output.cuh"
#include "shifter_quant/cuda/packed_a8_prepare.cuh"

#include <cstdint>
#include <stdexcept>

using namespace shifter_native;
using namespace shifter_native::ops::detail;

namespace qwen4_fp32_finish {

namespace {

void run(DeviceContext& device, const Weight& weight,
         const void* input_pointer, int ordinal, int columns, int tokens,
         float* fp32, MemoryArena& workspace, bool rotate) {
    if (weight.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
        (rotate && !weight.rotation_signs) || weight.n <= 0 || weight.k != columns) {
        throw std::invalid_argument("invalid W8 weight for FP32 finish probe");
    }
    if (input_pointer == nullptr || fp32 == nullptr || columns <= 0 || tokens <= 0 ||
        columns % 512 != 0) {
        throw std::invalid_argument("invalid FP32 finish probe operands");
    }
    const int rows = weight.n;
    auto scope = workspace.scope();
    auto tensor = workspace.alloc(DType::BF16, {columns, tokens}, 256);
    const auto* input = static_cast<const __nv_bfloat16*>(input_pointer);
    auto* tensor_data = static_cast<__nv_bfloat16*>(tensor.data);
    if (rotate) {
        const auto* signs =
            static_cast<const __nv_bfloat16*>(weight.rotation_signs);
        if (tokens >= 17) {
            const int groups = tokens * (columns / 512);
            rotate_h512_warp_bf16<<<(groups + 7) / 8, 256, 0, device.stream()>>>(
                input, signs, tensor_data, columns, tokens);
        } else {
            rotate_h512_bf16<<<dim3(columns / 512, tokens), 512, 0, device.stream()>>>(
                input, signs, tensor_data, columns);
        }
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(
            tensor_data, std::size_t(columns) * sizeof(__nv_bfloat16),
            input, std::size_t(columns) * sizeof(__nv_bfloat16),
            std::size_t(columns) * sizeof(__nv_bfloat16), tokens,
            cudaMemcpyDeviceToDevice, device.stream()));
    }
    CUDA_CHECK(cudaGetLastError());

    Weight plain = weight;
    auto a = allocate_pquant_a8(
        workspace, rows, columns, tokens, true, -1, false,
        A8Protection::Disabled);
    shifter_native::Tensor source = shifter_native::Tensor::metadata(
        DType::BF16, {columns, tokens});
    source.data = tensor.data;
    source.device = tensor.device;
    PquantOperands p{
        static_cast<const __nv_bfloat16*>(source.data),
        nullptr,
        static_cast<const unsigned char*>(plain.qdata),
        static_cast<const unsigned char*>(plain.qhigh),
        static_cast<const __nv_bfloat16*>(plain.scales),
        rows,
        columns,
        tokens,
        static_cast<const __nv_bfloat16*>(plain.a4_correction_scales),
        static_cast<const __nv_bfloat16*>(plain.a4_offsets),
        false,
        false,
        false,
    };
    if (rotate) {
        plain.rotation_signs = nullptr;
        quantize_pquant_a8(source, plain, nullptr, a, device.stream());
    } else {
        quantize_pquant_a8(source, plain, static_cast<const float*>(nullptr), a,
                           device.stream());
    }
    PquantBlasContext numerical(ordinal);
    PquantBlasScope bound(numerical);
    pquant_s8_blas(p, a, device.stream(), nullptr);
    const auto domains = pquant_domains(rows);
    pquant_s8_blas_finish<false, false, true, 0, false>
        <<<(std::int64_t(rows) * tokens + 1023) / 1024, 256, 0, device.stream()>>>(
            p, a, domains, LinearF32Output{fp32, rows}, LinearIdentityEpilogue{});
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch(DeviceContext& device, const Weight& weight,
            const void* input, int ordinal, int columns, int tokens,
            float* fp32, MemoryArena& workspace) {
    run(device, weight, input, ordinal, columns, tokens, fp32, workspace, true);
}

void launch_unrotated(DeviceContext& device, const Weight& weight,
                      const void* input, int ordinal, int columns, int tokens,
                      float* fp32, MemoryArena& workspace) {
    run(device, weight, input, ordinal, columns, tokens, fp32, workspace, false);
}

} // namespace qwen4_fp32_finish
