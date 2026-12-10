// Host half of the temporary W8A8 FP32-finish diagnostic.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "qwen4_fp32_finish_kernel.h"

#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/native/include/shifter_native/ops/linear.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;

namespace {

struct HostMatrix {
    int rows;
    int columns;
    std::vector<std::uint16_t> words;
};

HostMatrix host_matrix(py::object artifact, const std::string& id) {
    const auto object = artifact.attr("object")(id);
    const auto shape = py::cast<py::tuple>(object.attr("shape"));
    if (shape.size() != 2) throw std::runtime_error("matrix must be rank 2: " + id);
    HostMatrix result{py::cast<int>(shape[0]), py::cast<int>(shape[1]), {}};
    result.words.resize(std::size_t(result.rows) * result.columns);
    const auto raw = py::cast<py::bytes>(artifact.attr("read_object")(id));
    const auto size = std::size_t(PyBytes_GET_SIZE(raw.ptr()));
    if (size != result.words.size() * sizeof(std::uint16_t))
        throw std::runtime_error("unexpected BF16 extent: " + id);
    std::memcpy(result.words.data(), PyBytes_AS_STRING(raw.ptr()), size);
    return result;
}

struct Encoded {
    std::vector<std::uint8_t> bytes;
    int rows;
    int columns;
};

Encoded encoded_object(py::object artifact, const std::string& id) {
    const auto object = artifact.attr("object")(id);
    const auto shape = py::cast<py::tuple>(object.attr("shape"));
    const auto format = py::cast<std::string>(object.attr("format"));
    const auto layout = py::cast<std::string>(object.attr("layout"));
    if (format != "pq_int8_channel_bf16") throw std::runtime_error("diagnostic expects W8: " + id);
    const auto raw = py::cast<py::bytes>(artifact.attr("read_object")(id));
    Encoded result{{}, py::cast<int>(shape[0]), py::cast<int>(shape[1])};
    result.bytes.assign(
        reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(raw.ptr())),
        reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(raw.ptr())) +
            PyBytes_GET_SIZE(raw.ptr()));
    return result;
}

py::dict fit_stats(const std::vector<float>& values) {
    std::uint64_t finite = 0, nonfinite = 0, over_fp16 = 0, sparse_underflow = 0;
    double max_abs = 0.0, min_value = std::numeric_limits<double>::infinity(),
           max_value = -std::numeric_limits<double>::infinity();
    constexpr float kFp16Max = 65504.0F;
    constexpr float kFp16MinSubnormal = 0x1.0p-24F;
    for (const float value : values) {
        if (!std::isfinite(value)) {
            ++nonfinite;
            continue;
        }
        ++finite;
        const double magnitude = std::fabs(value);
        max_abs = std::max(max_abs, magnitude);
        min_value = std::min(min_value, double(value));
        max_value = std::max(max_value, double(value));
        if (magnitude > kFp16Max) ++over_fp16;
        if (magnitude != 0.0 && magnitude < kFp16MinSubnormal) ++sparse_underflow;
    }
    py::dict result;
    result["elements"] = values.size();
    result["finite_fp32"] = finite;
    result["nonfinite_fp32"] = nonfinite;
    result["count_abs_gt_65504"] = over_fp16;
    result["count_nonzero_below_fp16_subnormal"] = sparse_underflow;
    result["max_abs_fp32"] = max_abs;
    result["min_value"] = finite ? min_value : 0.0;
    result["max_value"] = finite ? max_value : 0.0;
    result["representable_after_fp16_rounding"] = finite - over_fp16;
    result["finite_after_fp16_rounding"] =
        nonfinite == 0 && over_fp16 == 0 ? values.size() : 0;
    result["whole_local_output_fits_fp16"] =
        nonfinite == 0 && over_fp16 == 0;
    return result;
}

py::dict run_projection(DeviceContext& device, int ordinal, py::object artifact,
                        const std::string& dense_id,
                        const std::string& weight_id,
                        py::array_t<std::uint16_t, py::array::c_style> input_array,
                        bool rotate) {
    const auto dense = host_matrix(artifact, dense_id);
    const auto encoded = encoded_object(artifact, weight_id);
    if (input_array.ndim() != 2 || input_array.shape(1) != dense.columns)
        throw std::invalid_argument("input must be [tokens,K] BF16");
    const int tokens = int(input_array.shape(0));
    const int rows = dense.rows, columns = dense.columns;
    std::vector<std::uint16_t> input_words(std::size_t(tokens) * columns);
    std::memcpy(input_words.data(), input_array.data(), input_array.nbytes());

    DeviceBuffer bytes(device.device(), encoded.bytes.size());
    bytes.copy_from_host(encoded.bytes.data(), encoded.bytes.size());
    const std::vector<std::uint64_t> shape{
        std::uint64_t(rows), std::uint64_t(columns)};
    WeightParent parent(
        weight_geometry(QType::PQ_INT8_CHANNEL_BF16,
                        QuantLayout::PquantChannelM128H512, shape),
        device.device(), static_cast<const std::byte*>(bytes.data()), {});
    WeightView view{shape, {{&parent, 0, std::uint64_t(rows) * columns}}};
    Weight weight = native_weight(view);
    if (weight.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
        weight.n != rows || weight.k != columns)
        throw std::runtime_error("W8 weight binding failed");

    DeviceBuffer x(device.device(), input_words.size() * 2);
    DeviceBuffer fp32(device.device(), std::size_t(rows) * tokens * sizeof(float));
    x.copy_from_host(input_words.data(), input_words.size() * 2);
    const auto workspace_bytes =
        shifter_native::ops::linear_workspace_capacity_bytes(
            weight, shifter_native::ops::LinearPolicy::AllowA8, tokens, tokens);
    DeviceBuffer workspace(device.device(), workspace_bytes + 1024 * 1024);
    MemoryArena arena(workspace.span());
    if (rotate) {
        qwen4_fp32_finish::launch(
            device, weight, x.data(), ordinal, columns, tokens,
            static_cast<float*>(fp32.data()), arena);
    } else {
        qwen4_fp32_finish::launch_unrotated(
            device, weight, x.data(), ordinal, columns, tokens,
            static_cast<float*>(fp32.data()), arena);
    }
    device.synchronize();

    std::vector<float> values(std::size_t(rows) * tokens);
    fp32.copy_to_host(values.data(), values.size() * sizeof(float));
    auto result = fit_stats(values);
    result["dense_object"] = dense_id;
    result["weight_object"] = weight_id;
    result["rows"] = rows;
    result["columns"] = columns;
    result["tokens"] = tokens;
    return result;
}

py::array_t<float> project_payload(
    int ordinal, int rows, int columns, py::bytes raw_weight,
    py::array_t<std::uint16_t, py::array::c_style> input_array, bool rotate) {
    if (input_array.ndim() != 2 || input_array.shape(1) != columns)
        throw std::invalid_argument("input must be [tokens,K] BF16");
    const int tokens = int(input_array.shape(0));
    const auto* raw_data = reinterpret_cast<const std::uint8_t*>(
        PyBytes_AS_STRING(raw_weight.ptr()));
    const auto raw_bytes = std::size_t(PyBytes_GET_SIZE(raw_weight.ptr()));
    std::vector<std::uint8_t> weight_bytes(raw_data, raw_data + raw_bytes);
    std::vector<std::uint16_t> input_words(std::size_t(tokens) * columns);
    std::memcpy(input_words.data(), input_array.data(), input_array.nbytes());

    DeviceContext device(ordinal);
    DeviceBuffer weight_storage(device.device(), weight_bytes.size());
    weight_storage.copy_from_host(weight_bytes.data(), weight_bytes.size());
    const std::vector<std::uint64_t> shape{
        std::uint64_t(rows), std::uint64_t(columns)};
    WeightParent parent(
        weight_geometry(QType::PQ_INT8_CHANNEL_BF16,
                        QuantLayout::PquantChannelM128H512, shape),
        device.device(), static_cast<const std::byte*>(weight_storage.data()), {});
    WeightView view{shape, {{&parent, 0, std::uint64_t(rows) * columns}}};
    Weight weight = native_weight(view);
    if (weight.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
        weight.n != rows || weight.k != columns)
        throw std::runtime_error("payload W8 weight binding failed");

    DeviceBuffer x(device.device(), input_words.size() * 2);
    DeviceBuffer fp32(device.device(), std::size_t(rows) * tokens * sizeof(float));
    x.copy_from_host(input_words.data(), input_words.size() * 2);
    const auto workspace_bytes =
        shifter_native::ops::linear_workspace_capacity_bytes(
            weight, shifter_native::ops::LinearPolicy::AllowA8, tokens, tokens);
    DeviceBuffer workspace(device.device(), workspace_bytes + 1024 * 1024);
    MemoryArena arena(workspace.span());
    if (rotate) {
        qwen4_fp32_finish::launch(
            device, weight, x.data(), ordinal, columns, tokens,
            static_cast<float*>(fp32.data()), arena);
    } else {
        qwen4_fp32_finish::launch_unrotated(
            device, weight, x.data(), ordinal, columns, tokens,
            static_cast<float*>(fp32.data()), arena);
    }
    device.synchronize();
    py::array_t<float> result({tokens, rows});
    fp32.copy_to_host(result.mutable_data(), result.size() * sizeof(float));
    return result;
}

} // namespace

PYBIND11_MODULE(_qwen4_fp32_finish_probe, m) {
    m.def("project", [](int ordinal, py::object artifact,
                        const std::string& dense_id,
                        const std::string& weight_id,
                        py::array_t<std::uint16_t, py::array::c_style> input,
                        bool rotate) {
        DeviceContext device(ordinal);
        return run_projection(
            device, ordinal, artifact, dense_id, weight_id, input, rotate);
    });
    m.def("project_payload", &project_payload, py::arg("ordinal"),
          py::arg("rows"), py::arg("columns"), py::arg("weight"),
          py::arg("input"), py::arg("rotate"));
}
