// Temporary W8A8 projection probe. Loads native artifact objects, builds real
// Qwen4 hyper-connection inputs with the production HC op, then times BF16,
// W8A16 and W8A8 over the exact GDN and Attention projection shapes.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <nvtx3/nvToolsExt.h>

#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/native/include/shifter_native/ops/linear.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/memory.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"

#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;


namespace {

constexpr int kHidden = 2048;
constexpr int kStreams = 4;
constexpr int kRank = 256;

float bf16_value(std::uint16_t word) {
    const std::uint32_t bits = std::uint32_t(word) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct OwnedBuffer {
    DeviceBuffer buffer;
    std::vector<std::uint16_t> values;
};

py::array_t<std::uint16_t> rows_first(const OwnedBuffer& owned, int width, int tokens) {
    py::array_t<std::uint16_t> out({tokens, width});
    auto* dst = out.mutable_data();
    for (int t = 0; t < tokens; ++t)
        std::copy_n(owned.values.data() + std::size_t(t) * width, width,
                    dst + std::size_t(t) * width);
    return out;
}

struct HostMatrix {
    int rows;
    int columns;
    std::vector<std::uint16_t> values;
    const std::uint16_t* data() const { return values.data(); }
    std::size_t bytes() const { return values.size() * sizeof(std::uint16_t); }
};

HostMatrix host_matrix(py::object artifact, const std::string& id) {
    const auto object = artifact.attr("object")(id);
    py::tuple shape = py::cast<py::tuple>(object.attr("shape"));
    if (shape.size() < 1 || shape.size() > 2)
        throw std::runtime_error("expected rank-1/2 matrix: " + id);
    const int rows = py::cast<int>(shape[0]);
    const int columns = shape.size() == 2 ? py::cast<int>(shape[1]) : 1;
    HostMatrix result{rows, columns,
                      std::vector<std::uint16_t>(std::size_t(rows) * columns)};
    const auto raw = py::cast<py::bytes>(artifact.attr("read_object")(id));
    if (std::size_t(PyBytes_GET_SIZE(raw.ptr())) != result.bytes())
        throw std::runtime_error("unexpected BF16 payload size: " + id);
    std::memcpy(result.values.data(), PyBytes_AS_STRING(raw.ptr()), result.bytes());
    return result;
}

struct EncodedObject {
    std::vector<std::uint8_t> bytes;
    int rows;
    int columns;
    QType format;
    QuantLayout layout;
};

EncodedObject encoded_object(py::object artifact, const std::string& id) {
    const auto object = artifact.attr("object")(id);
    py::tuple shape = py::cast<py::tuple>(object.attr("shape"));
    const auto format_name = py::cast<std::string>(object.attr("format"));
    QType format;
    if (format_name == "pq_int8_channel_bf16")
        format = QType::PQ_INT8_CHANNEL_BF16;
    else
        throw std::runtime_error("unsupported object format: " + format_name);
    const auto layout_name = py::cast<std::string>(object.attr("layout"));
    QuantLayout result_layout;
    if (layout_name == "pq_channel_m128_v1")
        result_layout = QuantLayout::PquantChannelM128;
    else if (layout_name == "pq_channel_m128_h512_v1")
        result_layout = QuantLayout::PquantChannelM128H512;
    else
        throw std::runtime_error("unsupported object layout: " + layout_name);
    const auto raw = py::cast<py::bytes>(artifact.attr("read_object")(id));
    EncodedObject result{{}, py::cast<int>(shape[0]), py::cast<int>(shape[1]), format,
                         result_layout};
    result.bytes.assign(PyBytes_AS_STRING(raw.ptr()),
                        PyBytes_AS_STRING(raw.ptr()) + PyBytes_GET_SIZE(raw.ptr()));
    return result;
}

struct Resident {
    DeviceBuffer bytes;
    WeightParent parent;
    WeightView view;

    Resident(Device device, EncodedObject object)
        : bytes(device, object.bytes.size()),
          parent(weight_geometry(object.format, object.layout,
                                 std::array<std::uint64_t, 2>{
                                     std::uint64_t(object.rows),
                                     std::uint64_t(object.columns)}),
                 device, static_cast<const std::byte*>(bytes.data()), {}),
          view{{std::uint64_t(object.rows), std::uint64_t(object.columns)},
               {{&parent, 0, std::uint64_t(object.rows) * object.columns}}} {
        if (bytes.size() != parent.geometry.bytes)
            throw std::runtime_error("native encoded size mismatch");
        bytes.copy_from_host(object.bytes.data(), object.bytes.size());
    }
};

void upload_bf16(DeviceBuffer& buffer, const HostMatrix& matrix) {
    buffer.copy_from_host(matrix.values.data(), matrix.bytes());
}

Tensor tensor(DeviceBuffer& buffer, int rows, int tokens) {
    return Tensor(buffer.data(), buffer.device(), DType::BF16, {rows, tokens});
}

template <class F>
double median_time(F&& run, int warmups, int repeats, bool check,
                   cudaStream_t stream) {
    run();
    if (check) {
        const auto err = cudaGetLastError();
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
        const auto sync = cudaDeviceSynchronize();
        if (sync != cudaSuccess) throw std::runtime_error(cudaGetErrorString(sync));
    }
    std::vector<double> times;
    for (int i = 0; i < warmups + repeats; ++i) {
        cudaEvent_t begin = nullptr, end = nullptr;
        if (cudaEventCreate(&begin) != cudaSuccess || cudaEventCreate(&end) != cudaSuccess)
            throw std::runtime_error("event creation failed");
        if (cudaEventRecord(begin, stream) != cudaSuccess ||
            cudaEventSynchronize(begin) != cudaSuccess)
            throw std::runtime_error("event begin failed");
        run();
        if (cudaEventRecord(end, stream) != cudaSuccess ||
            cudaEventSynchronize(end) != cudaSuccess)
            throw std::runtime_error("event end failed");
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, begin, end) != cudaSuccess)
            throw std::runtime_error("event elapsed failed");

        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        if (i >= warmups) times.push_back(ms);
    }
    const int middle = static_cast<int>(times.size()) / 2;
    std::sort(times.begin(), times.end());
    return times[middle];
}

struct Diff {
    double squared_error;
    double squared_reference;
    double max_abs;
    std::uint64_t finite_reference;
    std::uint64_t finite_candidate;
};

Diff compare_host(const std::vector<std::uint16_t>& actual,
                  const std::vector<std::uint16_t>& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string("result size mismatch: ") +
                                 std::to_string(actual.size()) + " vs " +
                                 std::to_string(expected.size()));
    Diff result{};
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float x = bf16_value(actual[i]), y = bf16_value(expected[i]);
        if (std::isfinite(x)) ++result.finite_reference;
        if (std::isfinite(y)) ++result.finite_candidate;
        const double delta = double(x) - double(y);
        result.squared_error += delta * delta;
        result.squared_reference += double(y) * double(y);
        result.max_abs = std::max(result.max_abs, std::abs(delta));
    }
    return result;
}

py::dict diff_dict(const Diff& value) {
    py::dict result;
    result["relL2"] = std::sqrt(value.squared_error /
                                std::max(value.squared_reference, 1.0));
    result["max_abs"] = value.max_abs;
    result["finite_reference"] = value.finite_reference;
    result["finite_candidate"] = value.finite_candidate;
    return result;
}

struct MatrixResult {
    std::vector<std::uint16_t> reference;
    std::vector<std::uint16_t> fp16;
    std::vector<std::uint16_t> w8a16;
    std::vector<std::uint16_t> w8a8;
    double bf16_ms;
    double fp16_ms;
    double w8a16_ms;
    double w8a8_ms;
    std::size_t w8a16_workspace;
    std::size_t w8a8_workspace;
};

MatrixResult run_projection(DeviceContext& device, const HostMatrix& bf16,
                            const EncodedObject& encoded, const HostMatrix& input,
                            int tokens, bool attention_domains,
                            int warmups, int repeats) {
    const int rows = bf16.rows, columns = bf16.columns;
    if (bf16.columns != input.columns || tokens != input.rows ||
        encoded.rows != rows || encoded.columns != columns)
        throw std::runtime_error("projection geometry mismatch");
    DeviceBuffer dense(device.device(), bf16.bytes());
    DeviceBuffer x(device.device(), input.bytes());
    DeviceBuffer y(device.device(), std::size_t(rows) * tokens * 2);
    upload_bf16(dense, bf16);
    upload_bf16(x, input);

    DeviceBuffer encoded_bytes(device.device(), encoded.bytes.size());
    encoded_bytes.copy_from_host(encoded.bytes.data(), encoded.bytes.size());
    WeightParent parent(
        weight_geometry(encoded.format, encoded.layout,
                        std::array<std::uint64_t, 2>{
                            std::uint64_t(encoded.rows),
                            std::uint64_t(encoded.columns)}),
        device.device(), static_cast<const std::byte*>(encoded_bytes.data()), {});
    WeightView w8_view{
        {std::uint64_t(encoded.rows), std::uint64_t(encoded.columns)},
        {{&parent, 0, std::uint64_t(encoded.rows) * encoded.columns}}};
    const auto dense_weight = [&] {
        Weight w{};
        w.device = device.device();
        w.qtype = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.n = w.shape[0] = w.padded_shape[0] = rows;
        w.k = w.shape[1] = w.padded_shape[1] = columns;
        w.ndim = 2;
        w.qdata = dense.data();
        w.payload = dense.data();
        w.payload_bytes = dense.size();
        return w;
    }();
    const auto w8 = native_weight(w8_view);
    if (w8.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
        !w8.qdata || !w8.scales || w8.n != rows || w8.k != columns)
        throw std::runtime_error("native W8 binding failed");

    Tensor source = tensor(x, columns, tokens);
    Tensor destination = tensor(y, rows, tokens);
    const auto bytes16 = shifter_native::ops::linear_workspace_capacity_bytes(w8, shifter_native::ops::LinearPolicy::A16Only,
                                                              tokens, tokens);
    const auto bytes8 = shifter_native::ops::linear_workspace_capacity_bytes(w8, shifter_native::ops::LinearPolicy::AllowA8,
                                                             tokens, tokens);
    // The temporary probe must cover the Arena allocations made by the op itself.
    const auto arena_bytes = bytes16 + bytes8 + 16 * 1024 * 1024 +
                             std::size_t(rows) * tokens * sizeof(std::int32_t) +
                             std::size_t(tokens) * columns * sizeof(std::uint16_t) +
                             std::size_t(4) * tokens * columns * sizeof(std::uint16_t) +
                             std::size_t(rows) * tokens * sizeof(std::uint16_t) +
                             4096;
    DeviceBuffer workspace16(device.device(), arena_bytes);
    DeviceBuffer workspace8(device.device(), arena_bytes);
    MemoryArena arena16(workspace16.span());
    MemoryArena arena8(workspace8.span());
    MatrixResult result{{}, {}, {}, {}, 0, 0, 0, 0, bytes16, bytes8};

    const auto copy_output = [&](std::vector<std::uint16_t>& destination_values) {
        destination_values.resize(std::size_t(rows) * tokens);
        y.copy_to_host(destination_values.data(), destination_values.size() * 2);
    };
    result.bf16_ms = median_time([&] {
        shifter_native::ops::linear(source, dense_weight, destination, shifter_native::ops::LinearPolicy::A16Only,
                    arena16, device.execution_view());
    }, warmups, repeats, true, device.stream());
    copy_output(result.reference);
    // The runtime does not expose an FP16-weight linear variant. The field was
    // historically populated by repeating the W8A16 call, so treat it as a
    // compatibility alias and label it truthfully in the result.
    result.fp16_ms = std::numeric_limits<double>::quiet_NaN();
    result.fp16.clear();
    result.w8a16_ms = median_time([&] {
        shifter_native::ops::linear(source, w8, destination,
                                  shifter_native::ops::LinearPolicy::A16Only,
                    arena16, device.execution_view());
    }, warmups, repeats, true, device.stream());
    copy_output(result.w8a16);
    // The production AllowA8 route owns its automatic K=2048 correction policy.
    result.w8a8_ms = median_time([&] {
        shifter_native::ops::linear(source, w8, destination, shifter_native::ops::LinearPolicy::AllowA8,
                    arena8, device.execution_view());
    }, warmups, repeats, true, device.stream());
    copy_output(result.w8a8);
    (void)attention_domains;
    return result;
}

py::array_t<std::uint16_t> to_words(const std::vector<std::uint16_t>& values,
                                    int rows, int tokens) {
    py::array_t<std::uint16_t> out({tokens, rows});
    auto* dst = out.mutable_data();
    for (int t = 0; t < tokens; ++t)
        std::copy_n(values.data() + std::size_t(t) * rows, rows,
                    dst + std::size_t(t) * rows);
    return out;
}

py::dict run_case(DeviceContext& device, py::object artifact,
                  py::object dense_object, py::object weight_object,
                  py::array_t<std::uint16_t, py::array::c_style> input_array,
                  int tokens, int warmups, int repeats) {
    if (input_array.ndim() != 2 || input_array.shape(0) != tokens)
        throw std::invalid_argument("input must be [tokens, K] BF16 words");
    const auto dense = host_matrix(artifact, py::cast<std::string>(dense_object));
    const auto encoded = encoded_object(artifact, py::cast<std::string>(weight_object));
    HostMatrix input{tokens, static_cast<int>(input_array.shape(1)), {}};
    input.values.resize(std::size_t(tokens) * input.columns);
    std::memcpy(input.values.data(), input_array.data(), input.bytes());
    const auto measured = run_projection(device, dense, encoded, input, tokens, false,
                                         warmups, repeats);
    py::dict out;
    out["shape"] = py::make_tuple(dense.rows, dense.columns, tokens);
    out["bf16_ms"] = measured.bf16_ms;
    out["fp16_ms"] = py::none();
    out["w8a16_ms"] = measured.w8a16_ms;
    out["w8a8_ms"] = measured.w8a8_ms;
    out["fp16_speedup"] = py::none();
    out["w8a16_speedup"] = measured.bf16_ms / measured.w8a16_ms;
    out["w8a8_speedup"] = measured.bf16_ms / measured.w8a8_ms;
    out["w8a16_workspace_bytes"] = measured.w8a16_workspace;
    out["w8a8_workspace_bytes"] = measured.w8a8_workspace;
    out["fp16_diff_vs_bf16"] = py::none();
    out["w8a16_diff_vs_bf16"] = diff_dict(compare_host(measured.w8a16, measured.reference));
    out["w8a8_diff_vs_bf16"] = diff_dict(compare_host(measured.w8a8, measured.reference));
    out["w8a8_diff_vs_w8a16"] = diff_dict(compare_host(measured.w8a8, measured.w8a16));
    out["samples"] = py::make_tuple(to_words(measured.reference, dense.rows, tokens),
                                    to_words(measured.w8a16, dense.rows, tokens),
                                    to_words(measured.w8a8, dense.rows, tokens));
    return out;
}

struct LocalSlice {
    std::vector<std::uint8_t> bytes;
    int rows;
    int columns;
    QType format;
    QuantLayout layout;
};

py::dict run_tp2_segments(
    DeviceContext& device, py::object artifact,
    py::object dense_object, py::object weight_object,
    py::array_t<std::uint16_t, py::array::c_style> input_array,
    py::bytes row0_encoded, py::bytes row1_encoded,
    py::bytes attn0_row0, py::bytes attn1_row0, py::bytes attn2_row0,
    py::bytes attn3_row0, py::bytes attn0_row1, py::bytes attn1_row1,
    py::bytes attn2_row1, py::bytes attn3_row1,
    int tokens, int warmups, int repeats) {
    if (input_array.ndim() != 2 || input_array.shape(0) != tokens)
        throw std::invalid_argument("input must be [tokens, K] BF16 words");
    const auto dense = host_matrix(artifact, py::cast<std::string>(dense_object));
    const auto encoded = encoded_object(artifact, py::cast<std::string>(weight_object));
    HostMatrix input{tokens, static_cast<int>(input_array.shape(1)), {}};
    input.values.resize(std::size_t(tokens) * input.columns);
    std::memcpy(input.values.data(), input_array.data(), input.bytes());
    if (dense.rows != encoded.rows || dense.columns != encoded.columns ||
        input.columns != dense.columns)
        throw std::runtime_error("TP2 parent geometry mismatch");

    DeviceBuffer x(device.device(), input.bytes());
    upload_bf16(x, input);
    Tensor source = tensor(x, input.columns, tokens);

    const auto as_local = [](py::bytes raw, int rows) {
        std::vector<std::uint8_t> bytes;
        bytes.assign(reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(raw.ptr())),
                     reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(raw.ptr())) +
                         PyBytes_GET_SIZE(raw.ptr()));
        const auto expected = std::size_t(weight_geometry(
            QType::PQ_INT8_CHANNEL_BF16, QuantLayout::PquantChannelM128,
            std::array<std::uint64_t, 2>{std::uint64_t(rows), 2048}).bytes);
        if (bytes.size() != expected)
            throw std::runtime_error("TP2 encoded extent mismatch");
        return LocalSlice{std::move(bytes), rows, 2048,
                          QType::PQ_INT8_CHANNEL_BF16,
                          QuantLayout::PquantChannelM128};
    };

    std::array<LocalSlice, 2> gdn{
        as_local(row0_encoded, 6144), as_local(row1_encoded, 6144)};
    std::array<std::array<LocalSlice, 4>, 2> attn;
    attn[0] = {as_local(attn0_row0, 2048), as_local(attn1_row0, 256),
               as_local(attn2_row0, 2048), as_local(attn3_row0, 256)};
    attn[1] = {as_local(attn0_row1, 2048), as_local(attn1_row1, 256),
               as_local(attn2_row1, 2048), as_local(attn3_row1, 256)};

    const auto run_local = [&](const LocalSlice& local) {
        DeviceBuffer denseb(device.device(), local.bytes.size());
        WeightParent parent(
            weight_geometry(local.format, local.layout,
                            std::array<std::uint64_t, 2>{
                                std::uint64_t(local.rows), std::uint64_t(local.columns)}),
            device.device(), static_cast<const std::byte*>(denseb.data()), {});
        WeightView view{{std::uint64_t(local.rows), std::uint64_t(local.columns)},
                        {{&parent, 0, std::uint64_t(local.rows) * local.columns}}};
        denseb.copy_from_host(local.bytes.data(), local.bytes.size());
        const auto w8 = native_weight(view);
        DeviceBuffer y(device.device(), std::size_t(local.rows) * tokens * 2);
        Tensor destination = tensor(y, local.rows, tokens);
        const auto bytes8 = shifter_native::ops::linear_workspace_capacity_bytes(
            w8, shifter_native::ops::LinearPolicy::AllowA8, tokens, tokens);
        const auto arena_bytes = bytes8 + 16 * 1024 * 1024 +
            std::size_t(4) * tokens * local.columns * sizeof(std::uint16_t) +
            4096;
        DeviceBuffer workspace(device.device(), arena_bytes);
        MemoryArena arena(workspace.span());
        const auto ms = median_time([&] {
            shifter_native::ops::linear(source, w8, destination,
                shifter_native::ops::LinearPolicy::AllowA8, arena,
                device.execution_view());
        }, warmups, repeats, true, device.stream());
        std::vector<std::uint16_t> values(std::size_t(local.rows) * tokens);
        y.copy_to_host(values.data(), values.size() * 2);
        py::dict result;
        result["rows"] = local.rows;
        result["w8a8_ms"] = ms;
        result["w8a8_workspace_bytes"] = bytes8;
        result["values"] = to_words(values, local.rows, tokens);
        return result;
    };

    py::dict output;
    std::array<py::dict, 2> g;
    for (int rank = 0; rank < 2; ++rank) g[rank] = run_local(gdn[rank]);
    output["gdn"] = py::make_tuple(g[0], g[1]);
    std::array<std::array<py::dict, 4>, 2> a;
    for (int rank = 0; rank < 2; ++rank)
        for (int segment = 0; segment < 4; ++segment)
            a[rank][segment] = run_local(attn[rank][segment]);
    output["attention_segments"] = py::make_tuple(
        py::make_tuple(a[0][0], a[0][1], a[0][2], a[0][3]),
        py::make_tuple(a[1][0], a[1][1], a[1][2], a[1][3]));
    output["disabled_formats"] = "PQ_INT8_CHANNEL_BF16 TP2 dispatch absent";
    const int elements = std::min(input.columns, 8);
    auto preview_row = [&](py::array_t<std::uint16_t> values, int width) {
        if (values.ndim() != 2 || values.shape(0) != tokens || values.shape(1) != width)
            throw std::runtime_error("invalid row-major output preview source");
        py::array_t<std::uint16_t> out({tokens, elements});
        const auto* source = values.data();
        for (int t = 0; t < tokens; ++t)
            std::copy_n(source + std::size_t(t) * width, elements,
                        out.mutable_data() + std::size_t(t) * elements);
        return out;
    };
    const auto g0_array = py::cast<py::array_t<std::uint16_t>>(g[0]["values"]);
    const auto g1_array = py::cast<py::array_t<std::uint16_t>>(g[1]["values"]);
    output["gdn_values"] = py::make_tuple(
        preview_row(g0_array, 6144), preview_row(g1_array, 6144));
    output["attention_values"] = py::make_tuple(
        py::make_tuple(preview_row(py::cast<py::array_t<std::uint16_t>>(a[0][0]["values"]), 2048),
                       preview_row(py::cast<py::array_t<std::uint16_t>>(a[0][1]["values"]), 256),
                       preview_row(py::cast<py::array_t<std::uint16_t>>(a[0][2]["values"]), 2048),
                       preview_row(py::cast<py::array_t<std::uint16_t>>(a[0][3]["values"]), 256)),
        py::make_tuple(preview_row(py::cast<py::array_t<std::uint16_t>>(a[1][0]["values"]), 2048),
                       preview_row(py::cast<py::array_t<std::uint16_t>>(a[1][1]["values"]), 256),
                       preview_row(py::cast<py::array_t<std::uint16_t>>(a[1][2]["values"]), 2048),
                       preview_row(py::cast<py::array_t<std::uint16_t>>(a[1][3]["values"]), 256)));
    (void)dense;
    (void)encoded;
    return output;
}

py::dict run_hc(DeviceContext& device, py::object artifact,
                py::array_t<std::uint16_t, py::array::c_style> embeddings) {
    if (embeddings.ndim() != 2 || embeddings.shape(1) != kHidden)
        throw std::invalid_argument("embeddings must be [tokens, 2048] BF16 words");
    const int tokens = embeddings.shape(0);
    const auto prefix = std::string("text.layers.0.attn_hc.");
    const auto norm = host_matrix(artifact, prefix + "hc_norm");
    const auto down = host_matrix(artifact, prefix + "input_mix_weight_down");
    const auto up = host_matrix(artifact, prefix + "input_mix_weight_up");
    const auto inject = host_matrix(artifact, prefix + "block_inject_weight");
    if (norm.rows != kHidden * kStreams || down.rows != kRank ||
        down.columns != kHidden * kStreams || up.rows != kHidden * kStreams ||
        up.columns != kRank || inject.rows != kStreams ||
        inject.columns != kHidden * kStreams)
        throw std::runtime_error("unexpected HC parameter geometry");
    DeviceBuffer embedding(device.device(), std::size_t(kHidden) * tokens * 2);
    DeviceBuffer expanded(device.device(), std::size_t(kHidden * kStreams) * tokens * 2);
    DeviceBuffer norm_dev(device.device(), norm.bytes());
    DeviceBuffer down_dev(device.device(), down.bytes());
    DeviceBuffer up_dev(device.device(), up.bytes());
    DeviceBuffer inject_dev(device.device(), inject.bytes());
    {
        std::vector<std::uint16_t> column_major(embedding.size() / 2);
        for (int t = 0; t < tokens; ++t)
            for (int k = 0; k < kHidden; ++k)
                column_major[std::size_t(k) * tokens + t] =
                    embeddings.data()[std::size_t(t) * kHidden + k];
        embedding.copy_from_host(column_major.data(), embedding.size());
    }
    norm_dev.copy_from_host(norm.values.data(), norm.bytes());
    down_dev.copy_from_host(down.values.data(), down.bytes());
    up_dev.copy_from_host(up.values.data(), up.bytes());
    inject_dev.copy_from_host(inject.values.data(), inject.bytes());
    const auto workspace_bytes = shifter_native::ops::qwen4_hc_mix_workspace_bytes(
        kHidden, kStreams, kRank, 1, tokens);
    const auto output_bytes = std::size_t(kHidden) * tokens * 2 +
                              std::size_t(kStreams) * tokens * 4;
    DeviceBuffer workspace(device.device(), workspace_bytes + output_bytes + 512);
    MemoryArena arena(workspace.span());
    auto embedding_tensor = tensor(embedding, kHidden, tokens);
    auto residual = tensor(expanded, kHidden * kStreams, tokens);
    auto norm_tensor = tensor(norm_dev, kHidden * kStreams, 1);
    auto down_tensor = tensor(down_dev, down.columns, down.rows);
    auto up_tensor = tensor(up_dev, up.columns, up.rows);
    auto inject_tensor = tensor(inject_dev, inject.columns, inject.rows);
    auto mixed = arena.alloc(DType::BF16, {kHidden, tokens});
    auto injection_weights = arena.alloc(DType::FP32, {kStreams, tokens});
    // The Tensor overload takes weights in their caller layout: down is [wide, rank],
    // up is [rank, wide], and block_inject is [wide, streams].
    const auto down_weight_t = tensor(down_dev, down.rows, down.columns);
    const auto up_weight_t = tensor(up_dev, up.rows, up.columns);
    shifter_native::ops::qwen4_hc_expand(embedding_tensor, kStreams, residual, device.execution_view());
    shifter_native::ops::qwen4_hc_mix(residual, norm_tensor, 1e-6F, down_tensor, up_tensor,
                      inject_tensor, kStreams, arena, mixed, injection_weights,
                      device.execution_view());
    device.synchronize();
    py::array_t<std::uint16_t> output({tokens, kHidden});
    std::vector<std::uint16_t> mixed_host(mixed.numel());
    cudaMemcpy(mixed_host.data(), mixed.data, mixed.bytes(), cudaMemcpyDeviceToHost);
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < kHidden; ++k)
            output.mutable_data()[std::size_t(t) * kHidden + k] =
                mixed_host[std::size_t(k) * tokens + t];
    py::dict result;
    result["input"] = output;
    result["workspace_bytes"] = workspace_bytes;
    return result;
}

py::dict run_w8a8_profile(
    DeviceContext& device, py::object artifact,
    py::object dense_object, py::object weight_object,
    py::array_t<std::uint16_t, py::array::c_style> input_array) {
    if (input_array.ndim() != 2)
        throw std::invalid_argument("input must be [tokens, K] BF16 words");
    const int tokens = static_cast<int>(input_array.shape(0));
    const auto dense = host_matrix(artifact, py::cast<std::string>(dense_object));
    const auto encoded = encoded_object(artifact, py::cast<std::string>(weight_object));
    HostMatrix input{tokens, static_cast<int>(input_array.shape(1)), {}};
    input.values.resize(std::size_t(tokens) * input.columns);
    std::memcpy(input.values.data(), input_array.data(), input.bytes());

    DeviceBuffer x(device.device(), input.bytes());
    DeviceBuffer y(device.device(), std::size_t(dense.rows) * tokens * 2);
    upload_bf16(x, input);
    Tensor source = tensor(x, dense.columns, tokens);
    Tensor destination = tensor(y, dense.rows, tokens);

    DeviceBuffer encoded_bytes(device.device(), encoded.bytes.size());
    encoded_bytes.copy_from_host(encoded.bytes.data(), encoded.bytes.size());
    WeightParent parent(
        weight_geometry(encoded.format, encoded.layout,
                        std::array<std::uint64_t, 2>{
                            std::uint64_t(encoded.rows),
                            std::uint64_t(encoded.columns)}),
        device.device(), static_cast<const std::byte*>(encoded_bytes.data()), {});
    WeightView view{{std::uint64_t(encoded.rows), std::uint64_t(encoded.columns)},
                    {{&parent, 0, std::uint64_t(encoded.rows) * encoded.columns}}};
    const auto w8 = native_weight(view);
    const auto workspace_bytes =
        shifter_native::ops::linear_workspace_capacity_bytes(
            w8, shifter_native::ops::LinearPolicy::AllowA8, tokens, tokens);
    const auto arena_bytes =
        workspace_bytes + 16 * 1024 * 1024 +
        std::size_t(encoded.rows) * tokens * sizeof(std::int32_t);
    DeviceBuffer workspace(device.device(), arena_bytes);
    MemoryArena arena(workspace.span());

    // Keep one complete call for allocation and kernel preparation. The
    // following isolated call is the one recorded by Nsight Systems.
    shifter_native::ops::linear(source, w8, destination,
                               shifter_native::ops::LinearPolicy::AllowA8,
                               arena, device.execution_view());
    const auto sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(sync));

    const auto scope = arena.scope();
    cudaEvent_t begin = nullptr, end = nullptr;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    nvtxRangePushA("qwen4/w8a8-complete");
    CUDA_CHECK(cudaEventRecord(begin, device.stream()));
    shifter_native::ops::linear(source, w8, destination,
                               shifter_native::ops::LinearPolicy::AllowA8,
                               arena, device.execution_view());
    CUDA_CHECK(cudaEventRecord(end, device.stream()));
    CUDA_CHECK(cudaEventSynchronize(end));
    nvtxRangePop();
    float measured_ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&measured_ms, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaGetLastError());
    const auto second_sync = cudaDeviceSynchronize();
    if (second_sync != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(second_sync));

    py::dict result;
    result["shape"] = py::make_tuple(dense.rows, dense.columns, tokens);
    result["workspace_bytes"] = workspace_bytes;
    result["w8a8_ms"] = measured_ms;
    return result;
}

int cuda_ordinal(int ordinal) {
    if (ordinal < 0) throw std::invalid_argument("CUDA ordinal must be nonnegative");
    return ordinal;
}

} // namespace

PYBIND11_MODULE(_qwen4_w8a8_complete, m) {
    m.def("hc_input", [](int ordinal, py::object artifact,
                         py::array_t<std::uint16_t, py::array::c_style> embeddings) {
        DeviceContext device(cuda_ordinal(ordinal));
        return run_hc(device, artifact, embeddings);
    }, py::arg("device"), py::arg("artifact"), py::arg("embeddings"));
    m.def("projection", [](int ordinal, py::object artifact,
          py::object dense_object, py::object weight_object,
          py::array_t<std::uint16_t, py::array::c_style> input, int tokens,
          int warmups, int repeats) {
        DeviceContext device(cuda_ordinal(ordinal));
        return run_case(device, artifact, dense_object, weight_object, input,
                        tokens, warmups, repeats);
    }, py::arg("device"), py::arg("artifact"),
          py::arg("dense_object"), py::arg("weight_object"), py::arg("input"),
          py::arg("tokens"), py::arg("warmups") = 3, py::arg("repeats") = 7);
    m.def("projection_tp2", [](int ordinal, py::object artifact,
          py::object dense_object, py::object weight_object,
          py::array_t<std::uint16_t, py::array::c_style> input,
          py::bytes gdn0, py::bytes gdn1,
          py::bytes a00, py::bytes a10, py::bytes a20, py::bytes a30,
          py::bytes a01, py::bytes a11, py::bytes a21, py::bytes a31,
          int tokens, int warmups, int repeats) {
        DeviceContext device(cuda_ordinal(ordinal));
        return run_tp2_segments(device, artifact, dense_object, weight_object, input,
                                gdn0, gdn1, a00, a10, a20, a30,
                                a01, a11, a21, a31, tokens, warmups, repeats);
    }, py::arg("device"), py::arg("artifact"),
       py::arg("dense_object"), py::arg("weight_object"), py::arg("input"),
       py::arg("gdn0"), py::arg("gdn1"),
       py::arg("a00"), py::arg("a10"), py::arg("a20"), py::arg("a30"),
       py::arg("a01"), py::arg("a11"), py::arg("a21"), py::arg("a31"),
       py::arg("tokens"), py::arg("warmups") = 3, py::arg("repeats") = 7);
    m.def("profile_w8a8", [](int ordinal, py::object artifact,
          py::object dense_object, py::object weight_object,
          py::array_t<std::uint16_t, py::array::c_style> input) {
        DeviceContext device(cuda_ordinal(ordinal));
        return run_w8a8_profile(device, artifact, dense_object, weight_object, input);
    }, py::arg("device"), py::arg("artifact"),
          py::arg("dense_object"), py::arg("weight_object"), py::arg("input"));
}
