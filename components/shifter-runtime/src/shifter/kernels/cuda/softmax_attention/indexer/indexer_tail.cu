#include "shifter/native/include/shifter_native/ops/indexer_tail.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace shifter_native::ops {
namespace {

constexpr std::int32_t kThreads = 128;
constexpr std::int32_t kRotaryHalf = kIndexerTailRotaryHalf;

bool tensor_is(const Tensor& value, DType dtype, Device device,
               std::initializer_list<std::int32_t> shape) {
    const auto expected = Tensor::metadata(dtype, shape);
    if (!value.data || value.device != device || value.dtype != dtype ||
        !value.is_contiguous()) {
        return false;
    }
    for (std::int32_t axis = 0; axis < 4; ++axis) {
        if (value.ne[axis] != expected.ne[axis] ||
            value.nb[axis] != expected.nb[axis]) {
            return false;
        }
    }
    return value.bytes() == expected.bytes();
}

__device__ __forceinline__ float raw_key(
        const __nv_bfloat16* keys, std::int32_t channel, std::int32_t token,
        std::int32_t width, std::int32_t batch_index) {
    return __bfloat162float(keys[indexer_bf16_offset(
        channel, kIndexerTailHeadDim, token, width, batch_index)]);
}

__device__ __forceinline__ float tail_key(
        const __nv_bfloat16* keys, std::int32_t channel, std::int32_t slot,
        std::int32_t batch_index) {
    return __bfloat162float(keys[indexer_bf16_offset(
        channel, kIndexerTailHeadDim, slot, kIndexerTailSlots, batch_index)]);
}

__device__ __forceinline__ float token_key(
        const __nv_bfloat16* raw, const __nv_bfloat16* tail,
        std::int32_t channel, std::int32_t token, std::int32_t previous_count,
        std::int32_t width, std::int32_t batch_index) {
    return token < previous_count
               ? tail_key(tail, channel, token, batch_index)
               : raw_key(raw, channel, token - previous_count, width, batch_index);
}

__device__ __forceinline__ float block_sum(
        float value, float* scratch, std::int32_t thread) {
    scratch[thread] = value;
    __syncthreads();
    for (std::int32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (thread < stride) scratch[thread] += scratch[thread + stride];
        __syncthreads();
    }
    return scratch[0];
}

__global__ void validate_count_kernel(
        const std::int32_t* count, std::int32_t* invalid, std::int32_t batch) {
    for (std::int32_t index = blockIdx.x * blockDim.x + threadIdx.x;
         index < batch; index += blockDim.x * gridDim.x) {
        const std::int32_t value = count[index];
        if (value < 0 || value >= kIndexerTailCompressRatio) {
            atomicExch(invalid, 1);
        }
    }
}

__global__ void compress_group_kernel(
        const __nv_bfloat16* raw, const __nv_bfloat16* current_rotation,
        const __nv_bfloat16* tail, const __nv_bfloat16* previous_rotation,
        const std::int32_t* previous_count, const __nv_bfloat16* norm,
        __nv_bfloat16* output, std::int32_t width, std::int32_t capacity,
        float epsilon) {
    const std::int32_t batch_index = blockIdx.y;
    const std::int32_t group = blockIdx.x;
    const std::int32_t old = previous_count[batch_index];
    const std::int32_t batch_groups =
        (old + width) / kIndexerTailCompressRatio;
    if (group >= batch_groups) return;
    const std::int32_t first = group * kIndexerTailCompressRatio;

    __shared__ float sums[kThreads];
    __shared__ float normalized[kIndexerTailHeadDim];
    __shared__ __nv_bfloat16 sine[kIndexerTailRotaryDim];
    __shared__ __nv_bfloat16 cosine[kIndexerTailRotaryDim];

    float local_square = 0.0F;
    for (std::int32_t channel = threadIdx.x;
         channel < kIndexerTailHeadDim; channel += blockDim.x) {
        float sum = 0.0F;
        for (std::int32_t offset = 0;
             offset < kIndexerTailCompressRatio; ++offset) {
            sum += token_key(raw, tail, channel, first + offset, old,
                             width, batch_index);
        }
        normalized[channel] = __bfloat162float(__float2bfloat16_rn(
            sum / static_cast<float>(kIndexerTailCompressRatio)));
        local_square += normalized[channel] * normalized[channel];
    }
    const float square = block_sum(local_square, sums, threadIdx.x);
    const float inverse = rsqrtf(square / kIndexerTailHeadDim + epsilon);

    if (threadIdx.x < kIndexerTailRotaryDim) {
        const std::int32_t rotary_index = threadIdx.x;
        if (first < old) {
            cosine[rotary_index] =
                previous_rotation[indexer_tail_rotation_offset(
                    0, rotary_index, first, batch_index)];
            sine[rotary_index] =
                previous_rotation[indexer_tail_rotation_offset(
                    1, rotary_index, first, batch_index)];
        } else {
            cosine[rotary_index] =
                current_rotation[indexer_tail_current_rotation_offset(
                    batch_index, 0, first - old, rotary_index, width)];
            sine[rotary_index] =
                current_rotation[indexer_tail_current_rotation_offset(
                    batch_index, 1, first - old, rotary_index, width)];
        }
    }
    __syncthreads();

    const auto gain = [&](std::int32_t channel) {
        return 1.0F + __bfloat162float(norm[channel]);
    };
    const auto normalized_value = [&](std::int32_t channel) {
        return normalized[channel] * inverse * gain(channel);
    };
    for (std::int32_t channel = threadIdx.x;
         channel < kIndexerTailHeadDim; channel += blockDim.x) {
        float value = normalized_value(channel);
        if (channel < kIndexerTailRotaryDim) {
            const std::int32_t partner =
                channel < kRotaryHalf ? channel + kRotaryHalf
                                      : channel - kRotaryHalf;
            const float cosine_product = __bfloat162float(
                __float2bfloat16_rn(
                    value * __bfloat162float(cosine[channel])));
            const float sine_product = __bfloat162float(
                __float2bfloat16_rn(
                    normalized_value(partner) *
                    __bfloat162float(sine[channel])));
            value = __bfloat162float(__float2bfloat16_rn(
                channel < kRotaryHalf
                    ? cosine_product - sine_product
                    : cosine_product + sine_product));
        }
        output[static_cast<std::int64_t>(channel) +
               static_cast<std::int64_t>(kIndexerTailHeadDim) *
                   (group + static_cast<std::int64_t>(capacity) * batch_index)] =
            __float2bfloat16_rn(value);
    }
}

__global__ void update_tail_kernel(
        const __nv_bfloat16* raw, const __nv_bfloat16* current_rotation,
        const __nv_bfloat16* previous_tail,
        const __nv_bfloat16* previous_rotation,
        const std::int32_t* previous_count, __nv_bfloat16* next_tail,
        __nv_bfloat16* next_rotation, std::int32_t* next_count,
        std::int32_t width) {
    const std::int32_t batch_index = blockIdx.y;
    const std::int32_t slot = blockIdx.x;
    const std::int32_t old = previous_count[batch_index];
    const std::int32_t total = old + width;
    const std::int32_t completed =
        total / kIndexerTailCompressRatio;
    const std::int32_t retained =
        total - completed * kIndexerTailCompressRatio;
    const std::int32_t first = completed * kIndexerTailCompressRatio;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        next_count[batch_index] = retained;
    }

    for (std::int32_t channel = threadIdx.x;
         channel < kIndexerTailHeadDim; channel += blockDim.x) {
        const float value =
            slot < retained
                ? token_key(raw, previous_tail, channel, first + slot,
                            old, width, batch_index)
                : 0.0F;
        next_tail[static_cast<std::int64_t>(channel) +
                  static_cast<std::int64_t>(kIndexerTailHeadDim) *
                      (slot + static_cast<std::int64_t>(kIndexerTailSlots) *
                                   batch_index)] =
            __float2bfloat16_rn(value);
    }

    if (threadIdx.x < kIndexerTailRotaryDim) {
        const std::int32_t rotary_index = threadIdx.x;
        if (slot < retained) {
            const std::int32_t source = first + slot;
            if (source < old) {
                next_rotation[indexer_tail_rotation_offset(
                    0, rotary_index, slot, batch_index)] =
                    previous_rotation[indexer_tail_rotation_offset(
                        0, rotary_index, source, batch_index)];
                next_rotation[indexer_tail_rotation_offset(
                    1, rotary_index, slot, batch_index)] =
                    previous_rotation[indexer_tail_rotation_offset(
                        1, rotary_index, source, batch_index)];
            } else {
                next_rotation[indexer_tail_rotation_offset(
                    0, rotary_index, slot, batch_index)] =
                    current_rotation[indexer_tail_current_rotation_offset(
                        batch_index, 0, source - old, rotary_index, width)];
                next_rotation[indexer_tail_rotation_offset(
                    1, rotary_index, slot, batch_index)] =
                    current_rotation[indexer_tail_current_rotation_offset(
                        batch_index, 1, source - old, rotary_index, width)];
            }
        } else {
            next_rotation[indexer_tail_rotation_offset(
                0, rotary_index, slot, batch_index)] =
                __float2bfloat16_rn(0.0F);
            next_rotation[indexer_tail_rotation_offset(
                1, rotary_index, slot, batch_index)] =
                __float2bfloat16_rn(0.0F);
        }
    }
}

} // namespace

void indexer_tail(const IndexerTailInputs& inputs,
                  const IndexerTailGeometry& geometry,
                  const Tensor& key_norm_weight,
                  const IndexerTailOutputs& outputs,
                  CudaExecutionView execution) {
    constexpr const char* op = "indexer_tail";
    const auto device = execution.device();
    const auto batch = geometry.batch;
    const auto width = inputs.raw_keys.ne[1];
    if (batch <= 0 || geometry.head_dim != kIndexerTailHeadDim ||
        geometry.compress_ratio != kIndexerTailCompressRatio ||
        geometry.rotary_dim != kIndexerTailRotaryDim || width <= 0 ||
        !std::isfinite(geometry.rms_norm_epsilon) ||
        geometry.rms_norm_epsilon <= 0.0F) {
        throw std::invalid_argument(std::string(op) + ": invalid geometry");
    }
    if (!tensor_is(inputs.raw_keys, DType::BF16, device,
                   {kIndexerTailHeadDim, width, batch}) ||
        !tensor_is(inputs.current_rotation, DType::BF16, device,
                   {2, kIndexerTailRotaryDim, width, batch}) ||
        !tensor_is(inputs.previous_tail, DType::BF16, device,
                   {kIndexerTailHeadDim, kIndexerTailSlots, batch}) ||
        !tensor_is(inputs.previous_rotation, DType::BF16, device,
                   {2, kIndexerTailRotaryDim, kIndexerTailSlots, batch}) ||
        !tensor_is(inputs.previous_count, DType::I32, device, {batch}) ||
        !tensor_is(key_norm_weight, DType::BF16, device,
                   {kIndexerTailHeadDim}) ||
        !tensor_is(outputs.compressed_keys, DType::BF16, device,
                   {kIndexerTailHeadDim, outputs.compressed_keys.ne[1], batch}) ||
        outputs.compressed_keys.ne[1] <= 0 ||
        !tensor_is(outputs.next_tail, DType::BF16, device,
                   {kIndexerTailHeadDim, kIndexerTailSlots, batch}) ||
        !tensor_is(outputs.next_rotation, DType::BF16, device,
                   {2, kIndexerTailRotaryDim, kIndexerTailSlots, batch}) ||
        !tensor_is(outputs.next_count, DType::I32, device, {batch})) {
        throw std::invalid_argument(std::string(op) + ": invalid operand");
    }
    for (const auto* operand : {&inputs.raw_keys, &inputs.current_rotation,
                                &inputs.previous_tail,
                                &inputs.previous_rotation,
                                &inputs.previous_count, &key_norm_weight}) {
        const auto begin = reinterpret_cast<std::uintptr_t>(operand->data);
        const auto end = begin + operand->bytes();
        for (const auto* output : {&outputs.compressed_keys, &outputs.next_tail,
                                   &outputs.next_rotation, &outputs.next_count}) {
            const auto output_begin =
                reinterpret_cast<std::uintptr_t>(output->data);
            const auto output_end = output_begin + output->bytes();
            if (half_open_ranges_overlap(
                    begin, end, output_begin, output_end)) {
                throw std::invalid_argument(std::string(op) +
                                            ": output aliases input");
            }
        }
    }
    for (const auto* first : {&outputs.compressed_keys, &outputs.next_tail,
                              &outputs.next_rotation}) {
        const auto first_begin = reinterpret_cast<std::uintptr_t>(first->data);
        const auto first_end = first_begin + first->bytes();
        for (const auto* second : {&outputs.next_tail, &outputs.next_rotation,
                                   &outputs.next_count}) {
            if (first == second) continue;
            const auto second_begin = reinterpret_cast<std::uintptr_t>(second->data);
            const auto second_end = second_begin + second->bytes();
            if (half_open_ranges_overlap(
                    first_begin, first_end, second_begin, second_end)) {
                throw std::invalid_argument(std::string(op) +
                                            ": output buffers overlap");
            }
        }
    }
    const auto max_groups =
        (kIndexerTailSlots + width) / kIndexerTailCompressRatio;
    if (outputs.compressed_keys.ne[1] < max_groups) {
        throw std::invalid_argument(std::string(op) +
                                    ": insufficient compressed-key capacity");
    }
    const auto capacity = outputs.compressed_keys.ne[1];
    DeviceBuffer invalid_count(device, sizeof(std::int32_t));
    std::int32_t host_invalid_count = 0;
    invalid_count.fill(0);
    validate_count_kernel<<<1, kThreads, 0, execution.stream()>>>(
        static_cast<const std::int32_t*>(inputs.previous_count.data),
        static_cast<std::int32_t*>(invalid_count.data()), batch);
    CUDA_CHECK(cudaMemcpyAsync(&host_invalid_count, invalid_count.data(),
                               sizeof(host_invalid_count), cudaMemcpyDeviceToHost,
                               execution.stream()));
    CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    if (host_invalid_count != 0) {
        throw std::invalid_argument(std::string(op) +
                                    ": previous_count is outside [0,3]");
    }
    const auto stream = execution.stream();
    compress_group_kernel<<<dim3(max_groups, batch), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(inputs.raw_keys.data),
        static_cast<const __nv_bfloat16*>(inputs.current_rotation.data),
        static_cast<const __nv_bfloat16*>(inputs.previous_tail.data),
        static_cast<const __nv_bfloat16*>(inputs.previous_rotation.data),
        static_cast<const std::int32_t*>(inputs.previous_count.data),
        static_cast<const __nv_bfloat16*>(key_norm_weight.data),
        static_cast<__nv_bfloat16*>(outputs.compressed_keys.data), width, capacity,
        geometry.rms_norm_epsilon);
    update_tail_kernel<<<dim3(kIndexerTailSlots, batch), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(inputs.raw_keys.data),
        static_cast<const __nv_bfloat16*>(inputs.current_rotation.data),
        static_cast<const __nv_bfloat16*>(inputs.previous_tail.data),
        static_cast<const __nv_bfloat16*>(inputs.previous_rotation.data),
        static_cast<const std::int32_t*>(inputs.previous_count.data),
        static_cast<__nv_bfloat16*>(outputs.next_tail.data),
        static_cast<__nv_bfloat16*>(outputs.next_rotation.data),
        static_cast<std::int32_t*>(outputs.next_count.data), width);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops
