// Compare Qwen4's SM75 BF16 cuBLAS fallback with a transient FP16 HGEMM path.
//
// Build:
//   nvcc -O3 -std=c++20 -arch=sm_75 tools/qwen4_fp16_projection_probe.cu \
//       -lcublas -o /tmp/qwen4_fp16_projection_probe

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                    \
    do {                                                                                    \
        const cudaError_t cuda_error_ = (call);                                             \
        if (cuda_error_ != cudaSuccess) {                                                   \
            throw std::runtime_error(std::string(#call) + ": " +                            \
                                     cudaGetErrorString(cuda_error_));                      \
        }                                                                                   \
    } while (false)

#define CUBLAS_CHECK(call)                                                                  \
    do {                                                                                    \
        const cublasStatus_t cublas_status_ = (call);                                       \
        if (cublas_status_ != CUBLAS_STATUS_SUCCESS) {                                      \
            throw std::runtime_error(std::string(#call) + ": " +                            \
                                     cublasGetStatusString(cublas_status_));                \
        }                                                                                   \
    } while (false)

namespace {

struct Shape {
    int n;
    int k;
    int t;
    const char* name;
};

struct SourceStats {
    std::uint64_t elements;
    std::uint64_t zeros;
    std::uint64_t overrange;
    std::uint64_t to_inf;
    std::uint64_t nonzero_to_zero;
    std::uint64_t to_subnormal;
    unsigned min_nonzero_abs_bits;
    unsigned max_abs_bits;
};

struct NumericStats {
    double squared_error;
    double reference_squared;
    std::uint64_t max_abs_error_bits;
    std::uint64_t elements;
    std::uint64_t reference_nonfinite;
    std::uint64_t candidate_nonfinite;
    std::uint64_t error_nonfinite;
};

struct Timing {
    float conversion_ms;
    float gemm_ms;
    float output_conversion_ms;
    float total_ms;
};

struct Workspace {
    Shape shape;
    int case_id;
    std::size_t input_elements;
    std::size_t weight_elements;
    std::size_t output_elements;
    __nv_bfloat16* input_bf16 = nullptr;
    __nv_bfloat16* weight_bf16 = nullptr;
    __half* input_fp16 = nullptr;
    __half* weight_fp16 = nullptr;
    __nv_bfloat16* reference_bf16 = nullptr;
    float* reference_fp32 = nullptr;
    __nv_bfloat16* candidate_bf16 = nullptr;
    float* candidate_fp32 = nullptr;
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;

    Workspace(Shape shape_, int case_id_) : shape(shape_), case_id(case_id_),
        input_elements(static_cast<std::size_t>(shape.t) * shape.k),
        weight_elements(static_cast<std::size_t>(shape.n) * shape.k),
        output_elements(static_cast<std::size_t>(shape.t) * shape.n) {
        CUDA_CHECK(cudaMalloc(&input_bf16, input_elements * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&weight_bf16, weight_elements * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&input_fp16, input_elements * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&weight_fp16, weight_elements * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&reference_bf16, output_elements * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&reference_fp32, output_elements * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&candidate_bf16, output_elements * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&candidate_fp32, output_elements * sizeof(float)));
        CUBLAS_CHECK(cublasCreate(&blas));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasSetStream(blas, stream));
    }

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    ~Workspace() {
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        cudaFree(input_bf16);
        cudaFree(weight_bf16);
        cudaFree(input_fp16);
        cudaFree(weight_fp16);
        cudaFree(reference_bf16);
        cudaFree(reference_fp32);
        cudaFree(candidate_bf16);
        cudaFree(candidate_fp32);
    }
};

float bf16_bits_to_float(unsigned bits) {
    const unsigned value = bits << 16;
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

float float_bits_to_float(unsigned bits) {
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

__device__ unsigned half_bits(__half value) {
    return __half_as_ushort(value);
}

__global__ void convert_bf16_to_fp16(const __nv_bfloat16* source, __half* destination,
                                     std::uint64_t count) {
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        destination[i] = __float2half_rn(__bfloat162float(source[i]));
    }
}

__global__ void convert_bf16_to_fp16_with_stats(const __nv_bfloat16* source, __half* destination,
                                                std::uint64_t count, SourceStats* stats) {
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        const float source_value = __bfloat162float(source[i]);
        const float absolute_source = fabsf(source_value);
        const __half converted = __float2half_rn(source_value);
        destination[i] = converted;

        const unsigned source_bits =
            *reinterpret_cast<const unsigned short*>(&source[i]) &
            static_cast<unsigned>(0x7fff);
        const unsigned converted_bits = half_bits(converted);
        const unsigned converted_abs_bits = converted_bits & static_cast<unsigned>(0x7fff);
        const bool source_nonzero = source_bits != 0;
        const bool converted_zero = (converted_abs_bits & static_cast<unsigned>(0x7fff)) == 0;
        const bool converted_infinite = (converted_abs_bits & 0x7c00u) == 0x7c00u;
        const bool converted_subnormal =
            (converted_abs_bits & 0x7c00u) == 0 && (converted_abs_bits & 0x03ffu) != 0;

        atomicAdd(reinterpret_cast<unsigned long long*>(&stats->elements), 1ull);
        if (!source_nonzero) atomicAdd(reinterpret_cast<unsigned long long*>(&stats->zeros), 1ull);
        if (absolute_source > 65504.0f)
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats->overrange), 1ull);
        if (converted_infinite)
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats->to_inf), 1ull);
        if (source_nonzero && converted_zero)
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats->nonzero_to_zero), 1ull);
        if (converted_subnormal)
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats->to_subnormal), 1ull);
        if (source_nonzero) {
            atomicMin(&stats->min_nonzero_abs_bits, source_bits);
            atomicMax(&stats->max_abs_bits, source_bits);
        }
    }
}

__global__ void convert_fp32_to_bf16(const float* source, __nv_bfloat16* destination,
                                     std::uint64_t count) {
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        destination[i] = __float2bfloat16(source[i]);
    }
}

template <typename T>
__device__ float as_float(T value);

template <>
__device__ float as_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <>
__device__ float as_float<float>(float value) {
    return value;
}

template <typename T>
__global__ void compare_outputs(const T* reference, const T* candidate, std::uint64_t count,
                                NumericStats* stats) {
    __shared__ double squared_error_shared[256];
    __shared__ double reference_squared_shared[256];
    __shared__ unsigned max_error_bits_shared[256];
    __shared__ unsigned long long elements_shared[256];
    __shared__ unsigned long long reference_nonfinite_shared[256];
    __shared__ unsigned long long candidate_nonfinite_shared[256];
    __shared__ unsigned long long error_nonfinite_shared[256];

    const int thread = threadIdx.x;
    double squared_error = 0.0;
    double reference_squared = 0.0;
    unsigned max_error_bits = 0;
    unsigned long long elements = 0;
    unsigned long long reference_nonfinite = 0;
    unsigned long long candidate_nonfinite = 0;
    unsigned long long error_nonfinite = 0;

    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + thread;
         i < count; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        const float reference_value = as_float(reference[i]);
        const float candidate_value = as_float(candidate[i]);
        const float error = reference_value - candidate_value;
        ++elements;
        if (!isfinite(reference_value)) ++reference_nonfinite;
        if (!isfinite(candidate_value)) ++candidate_nonfinite;
        if (!isfinite(error)) {
            ++error_nonfinite;
        } else {
            squared_error += static_cast<double>(error) * static_cast<double>(error);
        }
        if (isfinite(reference_value))
            reference_squared +=
                static_cast<double>(reference_value) * static_cast<double>(reference_value);
        max_error_bits = max(max_error_bits, __float_as_uint(fabsf(error)));
    }

    squared_error_shared[thread] = squared_error;
    reference_squared_shared[thread] = reference_squared;
    max_error_bits_shared[thread] = max_error_bits;
    elements_shared[thread] = elements;
    reference_nonfinite_shared[thread] = reference_nonfinite;
    candidate_nonfinite_shared[thread] = candidate_nonfinite;
    error_nonfinite_shared[thread] = error_nonfinite;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            squared_error_shared[thread] += squared_error_shared[thread + stride];
            reference_squared_shared[thread] += reference_squared_shared[thread + stride];
            max_error_bits_shared[thread] =
                max(max_error_bits_shared[thread], max_error_bits_shared[thread + stride]);
            elements_shared[thread] += elements_shared[thread + stride];
            reference_nonfinite_shared[thread] += reference_nonfinite_shared[thread + stride];
            candidate_nonfinite_shared[thread] += candidate_nonfinite_shared[thread + stride];
            error_nonfinite_shared[thread] += error_nonfinite_shared[thread + stride];
        }
        __syncthreads();
    }

    if (thread == 0) {
        atomicAdd(&stats->squared_error, squared_error_shared[0]);
        atomicAdd(&stats->reference_squared, reference_squared_shared[0]);
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats->reference_nonfinite),
                  reference_nonfinite_shared[0]);
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats->candidate_nonfinite),
                  candidate_nonfinite_shared[0]);
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats->error_nonfinite),
                  error_nonfinite_shared[0]);
        atomicMax(reinterpret_cast<unsigned long long*>(
                      &stats->max_abs_error_bits),
                  static_cast<unsigned long long>(max_error_bits_shared[0]));
    }
}

float median(std::vector<float> values) {
    if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
    std::sort(values.begin(), values.end());
    return static_cast<float>(values[values.size() / 2]);
}

void wait(cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void run_conversion(const Workspace& workspace) {
    constexpr unsigned block = 256;
    constexpr unsigned grid = 1024;
    convert_bf16_to_fp16<<<grid, block, 0, workspace.stream>>>(
        workspace.weight_bf16, workspace.weight_fp16, workspace.weight_elements);
    convert_bf16_to_fp16<<<grid, block, 0, workspace.stream>>>(
        workspace.input_bf16, workspace.input_fp16, workspace.input_elements);
    CUDA_CHECK(cudaGetLastError());
}

void run_gemm(const Workspace& workspace, cudaDataType_t input_type, const void* weight,
              const void* input, cudaDataType_t output_type, void* output) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        workspace.blas, CUBLAS_OP_T, CUBLAS_OP_N, workspace.shape.n, workspace.shape.t,
        workspace.shape.k, &alpha, weight, input_type, workspace.shape.k, input, input_type,
        workspace.shape.k, &beta, output, output_type, workspace.shape.n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct SourceStatsPair {
    SourceStats weight;
    SourceStats input;
};

SourceStatsPair collect_source_stats(const Workspace& workspace) {
    constexpr unsigned block = 256;
    constexpr unsigned grid = 1024;
    SourceStats initial = {};
    initial.min_nonzero_abs_bits = std::numeric_limits<unsigned>::max();
    SourceStats* device_stats = nullptr;
    CUDA_CHECK(cudaMalloc(&device_stats, 2 * sizeof(SourceStats)));
    CUDA_CHECK(cudaMemcpy(device_stats, &initial, sizeof(initial),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_stats + 1, &initial, sizeof(initial),
                          cudaMemcpyHostToDevice));
    convert_bf16_to_fp16_with_stats<<<grid, block, 0, workspace.stream>>>(
        workspace.weight_bf16, workspace.weight_fp16, workspace.weight_elements,
        device_stats);
    convert_bf16_to_fp16_with_stats<<<grid, block, 0, workspace.stream>>>(
        workspace.input_bf16, workspace.input_fp16, workspace.input_elements,
        device_stats + 1);
    CUDA_CHECK(cudaGetLastError());
    wait(workspace.stream);
    SourceStatsPair result{};
    CUDA_CHECK(cudaMemcpy(&result.weight, device_stats, sizeof(SourceStats),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.input, device_stats + 1, sizeof(SourceStats),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_stats));
    return result;
}

NumericStats collect_numeric_stats(const Workspace& workspace, bool fp32_output) {
    NumericStats* device_stats = nullptr;
    NumericStats initial = {};
    CUDA_CHECK(cudaMalloc(&device_stats, sizeof(NumericStats)));
    CUDA_CHECK(cudaMemcpy(device_stats, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    constexpr int block = 256;
    constexpr int grid = 2048;
    if (fp32_output) {
        compare_outputs<float><<<grid, block, 0, workspace.stream>>>(
            workspace.reference_fp32, workspace.candidate_fp32, workspace.output_elements,
            device_stats);
    } else {
        compare_outputs<__nv_bfloat16><<<grid, block, 0, workspace.stream>>>(
            workspace.reference_bf16, workspace.candidate_bf16, workspace.output_elements,
            device_stats);
    }
    CUDA_CHECK(cudaGetLastError());
    wait(workspace.stream);
    NumericStats result{};
    CUDA_CHECK(cudaMemcpy(&result, device_stats, sizeof(NumericStats),
                          cudaMemcpyDeviceToHost));
    result.elements = workspace.output_elements;
    CUDA_CHECK(cudaFree(device_stats));
    return result;
}

void fill_source(const Workspace& workspace) {
    std::vector<__nv_bfloat16> weight(workspace.weight_elements);
    std::vector<__nv_bfloat16> input(workspace.input_elements);
    std::mt19937 generator(0x51465734u + static_cast<unsigned>(workspace.case_id) * 17u);
    if (workspace.case_id == 0) {
        std::normal_distribution<float> weight_distribution(0.0f, 0.02f);
        std::normal_distribution<float> input_distribution(0.0f, 1.0f);
        for (auto& value : weight)
            value = __float2bfloat16_rn(weight_distribution(generator));
        for (auto& value : input)
            value = __float2bfloat16_rn(input_distribution(generator));
    } else {
        std::uniform_real_distribution<float> magnitude_distribution(70000.0f, 90000.0f);
        std::uniform_real_distribution<float> input_distribution(0.0005f, 0.0015f);
        for (std::size_t i = 0; i < weight.size(); ++i) {
            float value = magnitude_distribution(generator);
            if ((i & 1u) != 0) value = -value;
            weight[i] = __float2bfloat16_rn(value);
        }
        for (std::size_t i = 0; i < input.size(); ++i) {
            float value = input_distribution(generator);
            if (((i / 17u) & 1u) != 0) value = -value;
            input[i] = __float2bfloat16_rn(value);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(workspace.weight_bf16, weight.data(),
                               weight.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, workspace.stream));
    CUDA_CHECK(cudaMemcpyAsync(workspace.input_bf16, input.data(),
                               input.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, workspace.stream));
    wait(workspace.stream);
}

void print_source_stats(const char* operand, const SourceStats& stats) {
    const double overrange_percent =
        stats.elements ? 100.0 * static_cast<double>(stats.overrange) / stats.elements : 0.0;
    std::printf(
        "source_stats operand=%s elements=%llu zeros=%llu min_nonzero_abs=%.9g "
        "max_abs=%.9g overrange=%llu (%.6f%%) to_inf=%llu nonzero_to_zero=%llu "
        "to_subnormal=%llu\n",
        operand, static_cast<unsigned long long>(stats.elements),
        static_cast<unsigned long long>(stats.zeros),
        bf16_bits_to_float(stats.min_nonzero_abs_bits),
        bf16_bits_to_float(stats.max_abs_bits),
        static_cast<unsigned long long>(stats.overrange), overrange_percent,
        static_cast<unsigned long long>(stats.to_inf),
        static_cast<unsigned long long>(stats.nonzero_to_zero),
        static_cast<unsigned long long>(stats.to_subnormal));
}

void print_numeric_stats(const char* output_type, const NumericStats& stats) {
    const double rel_l2 =
        stats.error_nonfinite == 0 && stats.reference_squared > 0.0
            ? std::sqrt(stats.squared_error / stats.reference_squared)
            : std::numeric_limits<double>::quiet_NaN();
    std::printf(
        "numeric output=%s rel_l2=%.12g max_abs=%.12g elements=%llu "
        "reference_nonfinite=%llu candidate_nonfinite=%llu error_nonfinite=%llu\n",
        output_type, rel_l2, float_bits_to_float(
            static_cast<unsigned>(stats.max_abs_error_bits)),
        static_cast<unsigned long long>(stats.elements),
        static_cast<unsigned long long>(stats.reference_nonfinite),
        static_cast<unsigned long long>(stats.candidate_nonfinite),
        static_cast<unsigned long long>(stats.error_nonfinite));
}

Timing run_timed_path(const Workspace& workspace, bool use_fp16, bool fp32_output,
                      cudaEvent_t start, cudaEvent_t conversion_done, cudaEvent_t gemm_done,
                      cudaEvent_t end) {
    if (use_fp16) {
        CUDA_CHECK(cudaEventRecord(start, workspace.stream));
        run_conversion(workspace);
        CUDA_CHECK(cudaEventRecord(conversion_done, workspace.stream));
    } else {
        CUDA_CHECK(cudaEventRecord(start, workspace.stream));
    }

    cudaDataType_t input_type = use_fp16 ? CUDA_R_16F : CUDA_R_16BF;
    const void* weight = use_fp16
        ? static_cast<const void*>(workspace.weight_fp16)
        : static_cast<const void*>(workspace.weight_bf16);
    const void* input = use_fp16
        ? static_cast<const void*>(workspace.input_fp16)
        : static_cast<const void*>(workspace.input_bf16);

    cudaDataType_t output_type = fp32_output ? CUDA_R_32F : CUDA_R_16BF;
    void* output = fp32_output
        ? static_cast<void*>(workspace.candidate_fp32)
        : static_cast<void*>(workspace.reference_fp32);
    if (use_fp16 && !fp32_output) {
        run_gemm(workspace, input_type, weight, input, CUDA_R_32F,
                 workspace.candidate_fp32);
    } else if (use_fp16) {
        run_gemm(workspace, input_type, weight, input, output_type, output);
    } else if (fp32_output) {
        run_gemm(workspace, input_type, weight, input, output_type,
                 workspace.reference_fp32);
    } else {
        run_gemm(workspace, input_type, weight, input, output_type,
                 workspace.reference_bf16);
    }
    CUDA_CHECK(cudaEventRecord(gemm_done, workspace.stream));

    if (use_fp16 && !fp32_output) {
        constexpr unsigned block = 256;
        constexpr unsigned grid = 1024;
        convert_fp32_to_bf16<<<grid, block, 0, workspace.stream>>>(
            workspace.candidate_fp32, workspace.candidate_bf16,
            workspace.output_elements);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(end, workspace.stream));
    } else {
        CUDA_CHECK(cudaEventRecord(end, workspace.stream));
    }
    CUDA_CHECK(cudaEventSynchronize(end));

    Timing result = {};
    if (use_fp16) {
        CUDA_CHECK(cudaEventElapsedTime(
            &result.conversion_ms, start, conversion_done));
        CUDA_CHECK(cudaEventElapsedTime(
            &result.gemm_ms, conversion_done, gemm_done));
    } else {
        CUDA_CHECK(cudaEventElapsedTime(
            &result.gemm_ms, start, gemm_done));
    }
    if (use_fp16 && !fp32_output) {
        CUDA_CHECK(cudaEventElapsedTime(
            &result.output_conversion_ms, gemm_done, end));
    } else {
        CUDA_CHECK(cudaEventElapsedTime(
            &result.total_ms, start, end));
    }
    result.total_ms = result.conversion_ms + result.gemm_ms + result.output_conversion_ms;
    return result;
}

void create_events(cudaEvent_t* start, cudaEvent_t* conversion_done, cudaEvent_t* gemm_done,
                   cudaEvent_t* end) {
    CUDA_CHECK(cudaEventCreate(start));
    CUDA_CHECK(cudaEventCreate(conversion_done));
    CUDA_CHECK(cudaEventCreate(gemm_done));
    CUDA_CHECK(cudaEventCreate(end));
}

void destroy_events(cudaEvent_t start, cudaEvent_t conversion_done, cudaEvent_t gemm_done,
                    cudaEvent_t end) {
    cudaEventDestroy(start);
    cudaEventDestroy(conversion_done);
    cudaEventDestroy(gemm_done);
    cudaEventDestroy(end);
}

void run_benchmark(Shape shape, int case_id, int warmup, int repetitions) {
    Workspace workspace(shape, case_id);
    fill_source(workspace);
    const char* case_name = case_id == 0 ? "reasonable-seed-1365928244" : "bf16-overflow";
    std::printf(
        "\nshape=%s N=%d K=%d T=%d case=%s input_mib=%.3f weight_mib=%.3f output_mib=%.3f\n",
        shape.name, shape.n, shape.k, shape.t, case_name,
        static_cast<double>(workspace.input_elements * sizeof(__nv_bfloat16)) / (1024.0 * 1024.0),
        static_cast<double>(workspace.weight_elements * sizeof(__nv_bfloat16)) / (1024.0 * 1024.0),
        static_cast<double>(workspace.output_elements * sizeof(float)) / (1024.0 * 1024.0));

    const SourceStatsPair source_stats = collect_source_stats(workspace);
    print_source_stats("weight", source_stats.weight);
    print_source_stats("input", source_stats.input);

    cudaEvent_t start;
    cudaEvent_t conversion_done;
    cudaEvent_t gemm_done;
    cudaEvent_t end;
    create_events(&start, &conversion_done, &gemm_done, &end);

    for (int i = 0; i < warmup; ++i) {
        run_timed_path(workspace, false, false, start, conversion_done, gemm_done, end);
        run_timed_path(workspace, false, true, start, conversion_done, gemm_done, end);
        run_timed_path(workspace, true, false, start, conversion_done, gemm_done, end);
        run_timed_path(workspace, true, true, start, conversion_done, gemm_done, end);
    }

    std::vector<Timing> baseline_bf16;
    std::vector<Timing> baseline_fp32;
    std::vector<Timing> candidate_bf16;
    std::vector<Timing> candidate_fp32;
    for (int i = 0; i < repetitions; ++i) {
        baseline_bf16.push_back(
            run_timed_path(workspace, false, false, start, conversion_done, gemm_done, end));
        baseline_fp32.push_back(
            run_timed_path(workspace, false, true, start, conversion_done, gemm_done, end));
        candidate_bf16.push_back(
            run_timed_path(workspace, true, false, start, conversion_done, gemm_done, end));
        candidate_fp32.push_back(
            run_timed_path(workspace, true, true, start, conversion_done, gemm_done, end));
    }

    std::vector<float> baseline_bf16_ms;
    std::vector<float> baseline_fp32_ms;
    std::vector<float> candidate_bf16_conversion_ms;
    std::vector<float> candidate_bf16_gemm_ms;
    std::vector<float> candidate_bf16_output_conversion_ms;
    std::vector<float> candidate_bf16_total_ms;
    std::vector<float> candidate_fp32_conversion_ms;
    std::vector<float> candidate_fp32_gemm_ms;
    std::vector<float> candidate_fp32_total_ms;
    for (std::size_t i = 0; i < candidate_bf16.size(); ++i) {
        baseline_bf16_ms.push_back(static_cast<float>(baseline_bf16[i].gemm_ms));
        baseline_fp32_ms.push_back(static_cast<float>(baseline_fp32[i].gemm_ms));
        candidate_bf16_conversion_ms.push_back(
            static_cast<float>(candidate_bf16[i].conversion_ms));
        candidate_bf16_gemm_ms.push_back(static_cast<float>(candidate_bf16[i].gemm_ms));
        candidate_bf16_output_conversion_ms.push_back(
            static_cast<float>(candidate_bf16[i].output_conversion_ms));
        candidate_bf16_total_ms.push_back(static_cast<float>(candidate_bf16[i].total_ms));
        candidate_fp32_conversion_ms.push_back(
            static_cast<float>(candidate_fp32[i].conversion_ms));
        candidate_fp32_gemm_ms.push_back(static_cast<float>(candidate_fp32[i].gemm_ms));
        candidate_fp32_total_ms.push_back(static_cast<float>(candidate_fp32[i].total_ms));
    }
    std::printf(
        "timing_ms reps=%d baseline_bf16_gemm=%.6f baseline_fp32_gemm=%.6f "
        "fp16_to_bf16_conversion=%.6f gemm=%.6f output_conversion=%.6f total=%.6f "
        "fp16_to_fp32_conversion=%.6f gemm=%.6f total=%.6f\n",
        repetitions, median(baseline_bf16_ms), median(baseline_fp32_ms),
        median(candidate_bf16_conversion_ms), median(candidate_bf16_gemm_ms),
        median(candidate_bf16_output_conversion_ms), median(candidate_bf16_total_ms),
        median(candidate_fp32_conversion_ms), median(candidate_fp32_gemm_ms),
        median(candidate_fp32_total_ms));

    const NumericStats bf16_stats = collect_numeric_stats(workspace, false);
    const NumericStats fp32_stats = collect_numeric_stats(workspace, true);
    print_numeric_stats("bf16", bf16_stats);
    print_numeric_stats("fp32", fp32_stats);
    destroy_events(start, conversion_done, gemm_done, end);
}

} // namespace

int main(int argc, char** argv) {
    int repetitions = 5;
    int warmup = 2;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            repetitions = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--warmup N] [--reps N]\n", argv[0]);
            return 2;
        }
    }
    try {
        int device = 0;
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        CUDA_CHECK(cudaSetDevice(device));
        std::printf("device=%s compute=%d.%d cuda=%d sm_count=%d\n", properties.name,
                    properties.major, properties.minor, CUDART_VERSION,
                    properties.multiProcessorCount);
        if (properties.major < 7) throw std::runtime_error("probe requires sm_70 or newer");

        const Shape shapes[] = {
            {12288, 2048, 2048, "structural-N12288-K2048-T2048"},
            {256, 8192, 2048, "hc-N256-K8192-T2048"},
        };
        for (const Shape& shape : shapes) {
            for (int case_id = 0; case_id < 2; ++case_id) {
                run_benchmark(shape, case_id, warmup, repetitions);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
    return 0;
}
