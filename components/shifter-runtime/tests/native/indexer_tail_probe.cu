// SPDX-License-Identifier: Apache-2.0
#include "shifter/native/include/shifter_native/ops/indexer_tail.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;
using namespace shifter_native::ops;

namespace {

void check_status(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
Tensor upload(const Device& device, DeviceBuffer& owner,
              const py::array_t<T, py::array::c_style>& input,
              DType dtype, std::initializer_list<std::int32_t> shape) {
    owner = DeviceBuffer(device, input.nbytes());
    owner.copy_from_host(input.data(), owner.size());
    return Tensor(owner.data(), device, dtype, shape);
}

template <typename T>
py::array_t<T> download(
        const Tensor& tensor, std::initializer_list<py::ssize_t> shape) {
    const std::vector<py::ssize_t> dimensions(shape);
    py::array_t<T> output(dimensions);
    check_status(
        cudaMemcpy(output.mutable_data(), tensor.data, tensor.bytes(),
                   cudaMemcpyDeviceToHost),
        "download indexer-tail output");
    return output;
}

py::dict run(
        py::array_t<std::uint16_t, py::array::c_style>
            raw_keys,
        py::array_t<std::uint16_t, py::array::c_style>
            current_rotation,
        py::array_t<std::uint16_t, py::array::c_style>
            previous_tail,
        py::array_t<std::uint16_t, py::array::c_style>
            previous_rotation,
        py::array_t<std::int32_t, py::array::c_style>
            previous_count,
        py::array_t<std::uint16_t, py::array::c_style>
            norm_weight) {
    if (raw_keys.ndim() != 3 || current_rotation.ndim() != 4 ||
        previous_tail.ndim() != 3 || previous_rotation.ndim() != 4 ||
        previous_count.ndim() != 1 || norm_weight.ndim() != 1) {
        throw std::invalid_argument("invalid indexer-tail probe rank");
    }
    const auto batch_count = static_cast<std::int32_t>(raw_keys.shape(2));
    const auto width = static_cast<std::int32_t>(raw_keys.shape(1));
    const auto expected = [](std::int64_t value, std::int64_t wanted) {
        return value == wanted;
    };
    if (batch_count < 1 || width < 1 ||
        !expected(raw_keys.shape(0), kIndexerTailHeadDim) ||
        !expected(current_rotation.shape(0), 2) ||
        !expected(current_rotation.shape(1), kIndexerTailRotaryDim) ||
        !expected(current_rotation.shape(2), width) ||
        !expected(current_rotation.shape(3), batch_count) ||
        !expected(previous_tail.shape(0), kIndexerTailHeadDim) ||
        !expected(previous_tail.shape(1), kIndexerTailSlots) ||
        !expected(previous_tail.shape(2), batch_count) ||
        !expected(previous_rotation.shape(0), 2) ||
        !expected(previous_rotation.shape(1), kIndexerTailRotaryDim) ||
        !expected(previous_rotation.shape(2), kIndexerTailSlots) ||
        !expected(previous_rotation.shape(3), batch_count) ||
        !expected(previous_count.shape(0), batch_count) ||
        !expected(norm_weight.shape(0), kIndexerTailHeadDim)) {
        throw std::invalid_argument("invalid indexer-tail probe shape");
    }
    DeviceContext context(0);
    const auto device = context.device();
    const auto stream = context.stream();

    DeviceBuffer raw_owner;
    DeviceBuffer current_rotation_owner;
    DeviceBuffer tail_owner;
    DeviceBuffer rotation_owner;
    DeviceBuffer count_owner;
    DeviceBuffer weight_owner;
    DeviceBuffer output_owner;
    DeviceBuffer next_tail_owner;
    DeviceBuffer next_rotation_owner;
    DeviceBuffer next_count_owner;

    const auto capacity = (kIndexerTailSlots + width) /
                          kIndexerTailCompressRatio;
    auto raw = upload(device, raw_owner, raw_keys, DType::BF16,
                      {kIndexerTailHeadDim, width, batch_count});
    auto current = upload(
        device, current_rotation_owner, current_rotation, DType::BF16,
        {2, kIndexerTailRotaryDim, width, batch_count});
    auto tail = upload(device, tail_owner, previous_tail, DType::BF16,
                       {kIndexerTailHeadDim, kIndexerTailSlots, batch_count});
    auto rotation = upload(device, rotation_owner, previous_rotation, DType::BF16,
                           {2, kIndexerTailRotaryDim, kIndexerTailSlots,
                            batch_count});
    auto count = upload(device, count_owner, previous_count, DType::I32,
                        {batch_count});
    auto weight = upload(device, weight_owner, norm_weight, DType::BF16,
                         {kIndexerTailHeadDim});
    output_owner = DeviceBuffer(
        device,
        static_cast<std::size_t>(batch_count * capacity *
                                 kIndexerTailHeadDim) * sizeof(std::uint16_t));
    next_tail_owner = DeviceBuffer(
        device,
        static_cast<std::size_t>(batch_count * kIndexerTailSlots *
                                 kIndexerTailHeadDim) * sizeof(std::uint16_t));
    next_rotation_owner = DeviceBuffer(
        device,
        static_cast<std::size_t>(batch_count * kIndexerTailSlots *
                                 kIndexerTailRotaryDim * 2) *
            sizeof(std::uint16_t));
    next_count_owner = DeviceBuffer(
        device, static_cast<std::size_t>(batch_count) *
                          sizeof(std::int32_t));

    Tensor compressed(output_owner.data(), device, DType::BF16,
                      {kIndexerTailHeadDim, capacity, batch_count});
    Tensor next_tail(next_tail_owner.data(), device, DType::BF16,
                     {kIndexerTailHeadDim, kIndexerTailSlots, batch_count});
    Tensor next_rotation(next_rotation_owner.data(), device, DType::BF16,
                         {2, kIndexerTailRotaryDim, kIndexerTailSlots,
                          batch_count});
    Tensor next_count(next_count_owner.data(), device, DType::I32,
                      {batch_count});
    const IndexerTailInputs inputs{
        .raw_keys = raw,
        .current_rotation = current,
        .previous_tail = tail,
        .previous_rotation = rotation,
        .previous_count = count,
    };
    const IndexerTailOutputs outputs{
        .compressed_keys = compressed,
        .next_tail = next_tail,
        .next_rotation = next_rotation,
        .next_count = next_count,
    };
    const IndexerTailGeometry geometry{
        .batch = batch_count,
        .head_dim = kIndexerTailHeadDim,
        .compress_ratio = kIndexerTailCompressRatio,
        .rotary_dim = kIndexerTailRotaryDim,
        .rms_norm_epsilon = 1.0e-6F,
    };
    indexer_tail(inputs, geometry, weight, outputs, context.execution_view());
    check_status(cudaStreamSynchronize(stream), "synchronize indexer-tail probe");

    py::dict result;
    result["keys"] = download<std::uint16_t>(
        compressed, {kIndexerTailHeadDim, capacity, batch_count});
    result["tail"] = download<std::uint16_t>(
        next_tail, {kIndexerTailHeadDim, kIndexerTailSlots, batch_count});
    result["rotation"] = download<std::uint16_t>(
        next_rotation, {2, kIndexerTailRotaryDim, kIndexerTailSlots,
                        batch_count});
    result["input_raw"] = download<std::uint16_t>(
        raw, {kIndexerTailHeadDim, width, batch_count});
    result["input_current_rotation"] = download<std::uint16_t>(
        current, {2, kIndexerTailRotaryDim, width, batch_count});
    result["input_tail"] = download<std::uint16_t>(
        tail, {kIndexerTailHeadDim, kIndexerTailSlots, batch_count});
    result["input_rotation"] = download<std::uint16_t>(
        rotation, {2, kIndexerTailRotaryDim, kIndexerTailSlots,
                   batch_count});
    result["input_count"] = download<std::int32_t>(
        count, {batch_count});
    result["input_weight"] = download<std::uint16_t>(
        weight, {kIndexerTailHeadDim});
    py::array_t<std::int32_t> count_output({batch_count});
    check_status(
        cudaMemcpy(count_output.mutable_data(), next_count.data,
                   next_count.bytes(), cudaMemcpyDeviceToHost),
        "download indexer-tail next count");
    result["count"] = std::move(count_output);
    return result;
}

} // namespace

PYBIND11_MODULE(_indexer_tail_probe, module) {
    module.def("run", &run);
}
