// Two-GPU production-path probe for Qwen4 layer-0 main projections.
// The test owns input preparation, slicing, orchestration and reference checks;
// projection execution uses the production native ops. The extension binary is
// rebuilt from this source for each build and is not retained in the repository.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "shifter/native/include/shifter_native/ops/linear.h"
#include "shifter/native/include/shifter_native/ops/linear_split.h"
#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;
using shifter_native::ops::LinearPolicy;

namespace {

constexpr int kTokens = 512;
constexpr int kRanks = 2;

void enable_peer_access(int src, int dst) {
    int can_access = 0;
    CUDA_CHECK(cudaSetDevice(src));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, src, dst));
    if (!can_access)
        throw std::runtime_error(
            "no peer access from device " + std::to_string(src) + " to " +
            std::to_string(dst));
    const cudaError_t status = cudaDeviceEnablePeerAccess(dst, 0);
    if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled)
        CUDA_CHECK(status);
    // cudaErrorPeerAccessAlreadyEnabled is benign but remains in the sticky
    // runtime error slot. Clear it before unrelated kernels check lastError.
    if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
}

void enable_bidirectional_peer_access() {
    enable_peer_access(0, 1);
    enable_peer_access(1, 0);
    CUDA_CHECK(cudaSetDevice(0));
}

std::vector<std::uint8_t> byte_vector(py::bytes value) {
    const auto* data = PyBytes_AS_STRING(value.ptr());
    return std::vector<std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(data),
        reinterpret_cast<const std::uint8_t*>(data) + PyBytes_GET_SIZE(value.ptr()));
}

QType quant_type(py::str format) {
    if (py::cast<std::string>(format) != "pq_int8_channel_bf16")
        throw std::invalid_argument("expected pq_int8_channel_bf16");
    return QType::PQ_INT8_CHANNEL_BF16;
}

QuantLayout quant_layout(py::str layout) {
    const auto name = py::cast<std::string>(layout);
    if (name == "pq_channel_m128_v1")
        return QuantLayout::PquantChannelM128;
    if (name == "pq_channel_m128_h512_v1")
        return QuantLayout::PquantChannelM128H512;
    throw std::invalid_argument("unsupported W8 layout: " + name);
}

std::vector<std::uint16_t> input_words(
    py::array_t<std::uint16_t, py::array::c_style> input) {
    if (input.ndim() != 2 || input.shape(0) != kTokens)
        throw std::invalid_argument("input must be [512,K] BF16 words");
    std::vector<std::uint16_t> result(static_cast<std::size_t>(input.size()));
    std::memcpy(result.data(), input.data(), result.size() * 2);
    return result;
}

struct SplitRank {
    int rank = 0;
    DeviceContext ctx;
    DeviceBuffer input;
    DeviceBuffer dense_storage;
    DeviceBuffer w8_storage;
    WeightParent dense_parent;
    WeightParent w8_parent;
    Weight dense_weight;
    Weight w8_weight;
    std::vector<DeviceBuffer> dense_outputs;
    std::vector<DeviceBuffer> w8_outputs;
    std::vector<int> output_rows;
    std::size_t dense_workspace_bytes = 0;
    std::size_t w8_workspace_bytes = 0;
    DeviceBuffer dense_ws_storage;
    DeviceBuffer w8_ws_storage;
    MemoryArena dense_workspace;
    MemoryArena w8_workspace;
    cudaEvent_t dense_begin;
    cudaEvent_t dense_end;
    cudaEvent_t w8_begin;
    cudaEvent_t w8_end;

    SplitRank(int ordinal, const std::vector<std::uint16_t>& input_values,
              int rows, int columns, const std::vector<std::uint8_t>& quant_bytes,
              py::str format, py::str layout,
              const std::vector<std::uint8_t>& dense_bytes,
              std::vector<int> split_rows, LinearPolicy w8_policy)
        : rank(ordinal),
          ctx(ordinal),
          input(ctx.device(), input_values.size() * 2),
          dense_storage(ctx.device(), dense_bytes.size()),
          w8_storage(ctx.device(), quant_bytes.size()),
          dense_parent(
              weight_geometry(QType::BF16, QuantLayout::Contiguous,
                              std::array<std::uint64_t, 2>{
                                  std::uint64_t(rows), std::uint64_t(columns)}),
              ctx.device(),
              static_cast<const std::byte*>(dense_storage.data()), {}),
          w8_parent(
              weight_geometry(quant_type(format), quant_layout(layout),
                              std::array<std::uint64_t, 2>{
                                  std::uint64_t(rows), std::uint64_t(columns)}),
              ctx.device(),
              static_cast<const std::byte*>(w8_storage.data()), {}),
          dense_weight(Weight{}),
          w8_weight(Weight{}),
          output_rows(std::move(split_rows)),
          dense_workspace(dense_ws_storage.span()),
          w8_workspace(w8_ws_storage.span()),
          dense_begin(nullptr),
          dense_end(nullptr),
          w8_begin(nullptr),
          w8_end(nullptr) {
        if (dense_bytes.size() != std::size_t(rows) * columns * 2 ||
            quant_bytes.size() != std::size_t(w8_parent.geometry.bytes) ||
            input_values.size() != std::size_t(columns) * kTokens)
            throw std::invalid_argument("TP2 projection operand extent mismatch");
        input.copy_from_host(input_values.data(), input.size());
        dense_storage.copy_from_host(dense_bytes.data(), dense_storage.size());
        w8_storage.copy_from_host(quant_bytes.data(), w8_storage.size());

        dense_weight.device = ctx.device();
        dense_weight.qtype = QType::BF16;
        dense_weight.layout = QuantLayout::Contiguous;
        dense_weight.ndim = 2;
        dense_weight.n = dense_weight.shape[0] = dense_weight.padded_shape[0] = rows;
        dense_weight.k = dense_weight.shape[1] = dense_weight.padded_shape[1] = columns;
        dense_weight.qdata = dense_weight.payload = dense_storage.data();
        dense_weight.payload_bytes = dense_storage.size();
        w8_weight = native_weight(WeightView{
            {std::uint64_t(rows), std::uint64_t(columns)},
            {{&w8_parent, 0, std::uint64_t(rows) * columns}}});

        dense_workspace_bytes =
            ops::linear_split_workspace_capacity_bytes(
                ops::ProjectionProfile{
                    ops::linear_profile(ops::SingleProjectionWeight{
                        dense_weight, LinearPolicy::A16Only}),
                    {}},
                output_rows, kTokens, kTokens);
        w8_workspace_bytes =
            ops::linear_split_workspace_capacity_bytes(
                ops::ProjectionProfile{
                    ops::linear_profile(ops::SingleProjectionWeight{
                        w8_weight, w8_policy}),
                    {}},
                output_rows, kTokens, kTokens);
        for (int n : output_rows) {
            dense_outputs.emplace_back(ctx.device(), std::size_t(n) * kTokens * 2);
            w8_outputs.emplace_back(ctx.device(), std::size_t(n) * kTokens * 2);
        }
        dense_ws_storage = DeviceBuffer(
            ctx.device(), std::max<std::size_t>(512, dense_workspace_bytes) + 512);
        w8_ws_storage = DeviceBuffer(
            ctx.device(), std::max<std::size_t>(512, w8_workspace_bytes) + 512);
        dense_workspace = MemoryArena(dense_ws_storage.span());
        w8_workspace = MemoryArena(w8_ws_storage.span());

        CUDA_CHECK(cudaEventCreate(&dense_begin));
        CUDA_CHECK(cudaEventCreate(&dense_end));
        CUDA_CHECK(cudaEventCreate(&w8_begin));
        CUDA_CHECK(cudaEventCreate(&w8_end));
    }

    SplitRank(const SplitRank&) = delete;
    SplitRank& operator=(const SplitRank&) = delete;
    ~SplitRank() {
        if (dense_end) cudaEventDestroy(dense_end);
        if (dense_begin) cudaEventDestroy(dense_begin);
        if (w8_end) cudaEventDestroy(w8_end);
        if (w8_begin) cudaEventDestroy(w8_begin);
    }

    void bind() {
        ctx.bind_to_current_thread();
    }

    Tensor source() {
        return Tensor(input.data(), ctx.device(), DType::BF16,
                      {dense_weight.k, kTokens});
    }

    std::vector<Tensor> outputs(std::vector<DeviceBuffer>& buffers) {
        std::vector<Tensor> result;
        for (std::size_t i = 0; i < buffers.size(); ++i)
            result.emplace_back(Tensor{
                buffers[i].data(), ctx.device(), DType::BF16,
                {output_rows[i], kTokens, 1, 1}});
        return result;
    }

    void run_dense() {
        dense_workspace.reset();
        auto out = outputs(dense_outputs);
        CUDA_CHECK(cudaEventRecord(dense_begin, ctx.stream()));
        ops::linear_split(
            source(), ops::ProjectionWeights{ops::SingleProjectionWeight{
                          dense_weight, LinearPolicy::A16Only}},
            out, dense_workspace, ctx.execution_view());
        CUDA_CHECK(cudaEventRecord(dense_end, ctx.stream()));
        CUDA_CHECK(cudaEventSynchronize(dense_end));
    }

    void run_w8(LinearPolicy policy) {
        w8_workspace.reset();
        auto out = outputs(w8_outputs);
        CUDA_CHECK(cudaEventRecord(w8_begin, ctx.stream()));
        ops::linear_split(
            source(), ops::ProjectionWeights{ops::SingleProjectionWeight{
                          w8_weight, policy}},
            out, w8_workspace, ctx.execution_view());
        CUDA_CHECK(cudaEventRecord(w8_end, ctx.stream()));
        CUDA_CHECK(cudaEventSynchronize(w8_end));
    }

    float dense_ms() const {
        float result = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&result, dense_begin, dense_end));
        return result;
    }

    float w8_ms() const {
        float result = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&result, w8_begin, w8_end));
        return result;
    }
};

struct OutputRank {
    int rank = 0;
    DeviceContext ctx;
    DeviceBuffer input;
    DeviceBuffer dense_storage;
    DeviceBuffer w8_storage;
    WeightParent dense_parent;
    WeightParent w8_parent;
    Weight dense_weight;
    Weight w8_weight;
    DeviceBuffer local_slot;
    DeviceBuffer dense_local_output;
    DeviceBuffer w8_local_output;
    DeviceBuffer dense_final;
    DeviceBuffer w8_final;
    DeviceBuffer dense_ws_storage;
    DeviceBuffer w8_ws_storage;
    MemoryArena dense_workspace;
    MemoryArena w8_workspace;
    std::size_t dense_workspace_bytes = 0;
    std::size_t w8_workspace_bytes = 0;
    cudaEvent_t dense_begin;
    cudaEvent_t dense_end;
    cudaEvent_t w8_begin;
    cudaEvent_t w8_end;
    cudaEvent_t p2p_begin;
    cudaEvent_t p2p_end;

    OutputRank(int ordinal, const std::vector<std::uint16_t>& input_values,
               int output_rows, int full_k,
               const std::vector<std::uint8_t>& quant_bytes,
               py::str format, py::str layout,
               const std::vector<std::uint8_t>& dense_bytes,
               LinearPolicy w8_policy)
        : rank(ordinal),
          ctx(ordinal),
          input(ctx.device(), input_values.size() * 2),
          dense_storage(ctx.device(), dense_bytes.size()),
          w8_storage(ctx.device(), quant_bytes.size()),
          dense_parent(
              weight_geometry(QType::BF16, QuantLayout::Contiguous,
                              std::array<std::uint64_t, 2>{
                                  std::uint64_t(output_rows),
                                  std::uint64_t(full_k / 2)}),
              ctx.device(),
              static_cast<const std::byte*>(dense_storage.data()), {}),
          w8_parent(
              weight_geometry(quant_type(format), quant_layout(layout),
                              std::array<std::uint64_t, 2>{
                                  std::uint64_t(output_rows),
                                  std::uint64_t(full_k / 2)}),
              ctx.device(),
              static_cast<const std::byte*>(w8_storage.data()), {}),
          dense_weight(Weight{}),
          w8_weight(Weight{}),
          local_slot(ctx.device(), std::size_t(output_rows) * kTokens * 2),
          dense_local_output(ctx.device(), std::size_t(output_rows) * kTokens * 2),
          w8_local_output(ctx.device(), std::size_t(output_rows) * kTokens * 2),
          dense_final(ctx.device(), std::size_t(output_rows) * kTokens * 2),
          w8_final(ctx.device(), std::size_t(output_rows) * kTokens * 2),
          dense_workspace(dense_ws_storage.span()),
          w8_workspace(w8_ws_storage.span()),
          dense_begin(nullptr),
          dense_end(nullptr),
          w8_begin(nullptr),
          w8_end(nullptr),
          p2p_begin(nullptr),
          p2p_end(nullptr) {
        if (input_values.size() != std::size_t(full_k / 2) * kTokens ||
            dense_bytes.size() !=
                std::size_t(output_rows) * (full_k / 2) * 2 ||
            quant_bytes.size() != std::size_t(w8_parent.geometry.bytes))
            throw std::invalid_argument("TP2 output operand extent mismatch");
        input.copy_from_host(input_values.data(), input.size());
        dense_storage.copy_from_host(dense_bytes.data(), dense_storage.size());
        w8_storage.copy_from_host(quant_bytes.data(), w8_storage.size());

        dense_weight.device = ctx.device();
        dense_weight.qtype = QType::BF16;
        dense_weight.layout = QuantLayout::Contiguous;
        dense_weight.ndim = 2;
        dense_weight.n = dense_weight.shape[0] = dense_weight.padded_shape[0] = output_rows;
        dense_weight.k = dense_weight.shape[1] = dense_weight.padded_shape[1] = full_k / 2;
        dense_weight.qdata = dense_weight.payload = dense_storage.data();
        dense_weight.payload_bytes = dense_storage.size();
        w8_weight = native_weight(WeightView{
            {std::uint64_t(output_rows), std::uint64_t(full_k / 2)},
            {{&w8_parent, 0, std::uint64_t(output_rows) * (full_k / 2)}}});

        dense_workspace_bytes =
            ops::linear_workspace_capacity_bytes(
                dense_weight, LinearPolicy::A16Only, kTokens, kTokens);
        w8_workspace_bytes =
            ops::linear_workspace_capacity_bytes(
                w8_weight, w8_policy, kTokens, kTokens);
        dense_ws_storage = DeviceBuffer(
            ctx.device(), std::max<std::size_t>(512, dense_workspace_bytes) + 512);
        w8_ws_storage = DeviceBuffer(
            ctx.device(), std::max<std::size_t>(512, w8_workspace_bytes) + 512);
        dense_workspace = MemoryArena(dense_ws_storage.span());
        w8_workspace = MemoryArena(w8_ws_storage.span());
        CUDA_CHECK(cudaEventCreate(&dense_begin));
        CUDA_CHECK(cudaEventCreate(&dense_end));
        CUDA_CHECK(cudaEventCreate(&w8_begin));
        CUDA_CHECK(cudaEventCreate(&w8_end));
        CUDA_CHECK(cudaEventCreate(&p2p_begin));
        CUDA_CHECK(cudaEventCreate(&p2p_end));
    }

    OutputRank(const OutputRank&) = delete;
    OutputRank& operator=(const OutputRank&) = delete;
    ~OutputRank() {
        for (auto event : {p2p_end, p2p_begin, w8_end, w8_begin,
                           dense_end, dense_begin})
            if (event) cudaEventDestroy(event);
    }

    void bind() {
        ctx.bind_to_current_thread();
    }

    Tensor source() {
        return Tensor(input.data(), ctx.device(), DType::BF16,
                      {dense_weight.k, kTokens});
    }

    Tensor slot() {
        return Tensor(local_slot.data(), ctx.device(), DType::BF16,
                      {dense_weight.n, kTokens});
    }

    Tensor dense_output() {
        return Tensor(dense_final.data(), ctx.device(), DType::BF16,
                      {dense_weight.n, kTokens});
    }

    Tensor w8_output() {
        return Tensor(w8_final.data(), ctx.device(), DType::BF16,
                      {dense_weight.n, kTokens});
    }

    void dense_gemm() {
        dense_workspace.reset();
        auto partial = slot();
        CUDA_CHECK(cudaEventRecord(dense_begin, ctx.stream()));
        ops::linear(source(), dense_weight, partial, LinearPolicy::A16Only,
                    dense_workspace, ctx.execution_view());
        auto local_output = Tensor(
            dense_local_output.data(), ctx.device(), DType::BF16,
            {dense_weight.n, kTokens});
        CUDA_CHECK(cudaMemcpyAsync(
            local_output.data, partial.data, local_output.numel() * 2,
            cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    void w8_gemm(LinearPolicy policy) {
        w8_workspace.reset();
        auto partial = slot();
        CUDA_CHECK(cudaEventRecord(w8_begin, ctx.stream()));
        ops::linear(source(), w8_weight, partial, policy,
                    w8_workspace, ctx.execution_view());
        auto local_output = Tensor(
            w8_local_output.data(), ctx.device(), DType::BF16,
            {w8_weight.n, kTokens});
        CUDA_CHECK(cudaMemcpyAsync(
            local_output.data, partial.data, local_output.numel() * 2,
            cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    void dense_reduce(const ops::TpP2pState& tp) {
        auto output = dense_output();
        ops::p2p_sum_contribution_bf16(tp, 0, kTokens, output, ctx.execution_view());
        CUDA_CHECK(cudaEventRecord(dense_end, ctx.stream()));
        CUDA_CHECK(cudaEventSynchronize(dense_end));
    }

    void w8_reduce(const ops::TpP2pState& tp) {
        auto output = w8_output();
        ops::p2p_sum_contribution_bf16(tp, 0, kTokens, output, ctx.execution_view());
        CUDA_CHECK(cudaEventRecord(w8_end, ctx.stream()));
        CUDA_CHECK(cudaEventSynchronize(w8_end));
    }

    void time_p2p(const ops::TpP2pState& tp) {
        auto output = w8_output();
        CUDA_CHECK(cudaEventRecord(p2p_begin, ctx.stream()));
        ops::p2p_sum_contribution_bf16(tp, 0, kTokens, output, ctx.execution_view());
        CUDA_CHECK(cudaEventRecord(p2p_end, ctx.stream()));
        CUDA_CHECK(cudaEventSynchronize(p2p_end));
    }

    float event_ms(cudaEvent_t begin, cudaEvent_t end) {
        float result = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&result, begin, end));
        return result;
    }
};

double median(std::vector<double> values) {
    if (values.empty())
        throw std::logic_error("median requires values");
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

py::array_t<std::uint16_t> words_py(const std::vector<std::uint16_t>& data,
                                    int rows) {
    py::array_t<std::uint16_t> result({kTokens, rows});
    for (int t = 0; t < kTokens; ++t)
        std::copy_n(data.data() + std::size_t(t) * rows, rows,
                    result.mutable_data() + std::size_t(t) * rows);
    return result;
}

std::vector<std::uint16_t> read_words(const DeviceBuffer& buffer, int rows) {
    std::vector<std::uint16_t> result(std::size_t(rows) * kTokens);
    buffer.copy_to_host(result.data(), result.size() * 2);
    return result;
}

py::dict split_case(
    py::array_t<std::uint16_t, py::array::c_style> input,
    std::vector<int> row0, std::vector<int> row1,
    py::bytes dense0, py::bytes dense1,
    py::bytes quant0, py::bytes quant1,
    py::str format, py::str layout, int warmups, int repeats) {
    const auto input_values = input_words(input);
    const int columns = static_cast<int>(input.shape(1));
    if (row0 != row1)
        throw std::invalid_argument("TP2 split rows must match");
    const int rows = static_cast<int>(
        std::accumulate(row0.begin(), row0.end(), std::size_t(0)));
    auto dense0_vec = byte_vector(dense0);
    auto dense1_vec = byte_vector(dense1);
    auto quant0_vec = byte_vector(quant0);
    auto quant1_vec = byte_vector(quant1);
    const auto policy = LinearPolicy::AllowA8;
    enable_bidirectional_peer_access();
    SplitRank rank0(0, input_values, rows, columns, quant0_vec,
                    format, layout, dense0_vec, row0, policy);
    SplitRank rank1(1, input_values, rows, columns, quant1_vec,
                    format, layout, dense1_vec, row1, policy);

    std::vector<double> dense_wall, w8_wall;
    std::vector<double> dense_rank, w8_rank;
    const auto run_pair = [&](bool dense) {
        const auto wall_begin = std::chrono::steady_clock::now();
        std::exception_ptr e0, e1;
        std::thread t0([&] {
            try {
                rank0.bind();
                if (dense) rank0.run_dense();
                else rank0.run_w8(policy);
            } catch (...) { e0 = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                rank1.bind();
                if (dense) rank1.run_dense();
                else rank1.run_w8(policy);
            } catch (...) { e1 = std::current_exception(); }
        });
        t0.join();
        t1.join();
        const auto wall_end = std::chrono::steady_clock::now();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
        return std::chrono::duration<double, std::milli>(wall_end - wall_begin).count();
    };
    for (int i = 0; i < warmups + repeats; ++i) {
        const auto dense_ms = run_pair(true);
        const auto w8_ms = run_pair(false);
        if (i >= warmups) {
            dense_wall.push_back(dense_ms);
            w8_wall.push_back(w8_ms);
            dense_rank.push_back(rank0.dense_ms());
            dense_rank.push_back(rank1.dense_ms());
            w8_rank.push_back(rank0.w8_ms());
            w8_rank.push_back(rank1.w8_ms());
        }
    }

    py::dict result;
    py::dict ranks;
    for (int rank = 0; rank < 2; ++rank) {
        auto& runner = rank == 0 ? rank0 : rank1;
        py::dict entry;
        entry["dense_ms"] = runner.dense_ms();
        entry["w8_ms"] = runner.w8_ms();
        entry["dense_workspace_bytes"] = runner.dense_workspace_bytes;
        entry["w8_workspace_bytes"] = runner.w8_workspace_bytes;
        py::tuple dense_outputs(runner.dense_outputs.size());
        py::tuple w8_outputs(runner.w8_outputs.size());
        for (std::size_t i = 0; i < runner.dense_outputs.size(); ++i) {
            dense_outputs[i] = words_py(
                read_words(runner.dense_outputs[i], row0[i]), row0[i]);
            w8_outputs[i] = words_py(
                read_words(runner.w8_outputs[i], row0[i]), row0[i]);
        }
        entry["dense_outputs"] = dense_outputs;
        entry["w8_outputs"] = w8_outputs;
        ranks[py::str(std::to_string(rank))] = entry;
    }
    result["ranks"] = ranks;
    result["dense_wall_median_ms"] = median(dense_wall);
    result["w8_wall_median_ms"] = median(w8_wall);
    result["dense_rank_median_ms"] = median(dense_rank);
    result["w8_rank_median_ms"] = median(w8_rank);
    result["repeats"] = repeats;
    return result;
}

py::dict output_case(
    py::array_t<std::uint16_t, py::array::c_style> input,
    py::bytes dense0, py::bytes dense1,
    py::bytes quant0, py::bytes quant1,
    py::str format, py::str layout, int output_rows,
    int warmups, int repeats) {
    const auto full_input = input_words(input);
    const int full_k = static_cast<int>(input.shape(1));
    if (full_k % 2)
        throw std::invalid_argument("output projection K must be even");
    const int local_k = full_k / 2;
    std::vector<std::uint16_t> input0(std::size_t(local_k) * kTokens);
    std::vector<std::uint16_t> input1(std::size_t(local_k) * kTokens);
    for (int t = 0; t < kTokens; ++t) {
        std::copy_n(full_input.data() + std::size_t(t) * full_k, local_k,
                    input0.data() + std::size_t(t) * local_k);
        std::copy_n(full_input.data() + std::size_t(t) * full_k + local_k, local_k,
                    input1.data() + std::size_t(t) * local_k);
    }
    auto dense0_vec = byte_vector(dense0);
    auto dense1_vec = byte_vector(dense1);
    auto quant0_vec = byte_vector(quant0);
    auto quant1_vec = byte_vector(quant1);
    const auto policy = LinearPolicy::AllowA8;
    enable_bidirectional_peer_access();
    OutputRank rank0(0, input0, output_rows, full_k, quant0_vec,
                     format, layout, dense0_vec, policy);
    OutputRank rank1(1, input1, output_rows, full_k, quant1_vec,
                     format, layout, dense1_vec, policy);

    DeviceBuffer seq0(rank0.ctx.device(), 8);
    DeviceBuffer seq1(rank1.ctx.device(), 8);
    unsigned long long zero = 0;
    seq0.copy_from_host(&zero, 8);
    seq1.copy_from_host(&zero, 8);
    ops::TpP2pState tp0{}, tp1{};
    tp0.rank = 0;
    tp1.rank = 1;
    tp0.hidden_size = tp1.hidden_size = output_rows;
    tp0.max_tokens = tp1.max_tokens = kTokens;
    tp0.local_slots = {rank0.local_slot.data(), nullptr};
    tp1.local_slots = {rank1.local_slot.data(), nullptr};
    tp0.peer_slots = {rank1.local_slot.data(), nullptr};
    tp1.peer_slots = {rank0.local_slot.data(), nullptr};
    tp0.local_seq = static_cast<unsigned long long*>(seq0.data());
    tp1.local_seq = static_cast<unsigned long long*>(seq1.data());
    tp0.peer_seq = static_cast<const volatile unsigned long long*>(seq1.data());
    tp1.peer_seq = static_cast<const volatile unsigned long long*>(seq0.data());

    std::vector<double> dense_wall, w8_wall, dense_rank, w8_rank;
    std::vector<double> p2p_wall, p2p_rank;
    const auto run_pair = [&](bool dense) {
        const auto wall_begin = std::chrono::steady_clock::now();
        std::exception_ptr e0, e1;
        std::thread t0([&] {
            try {
                rank0.bind();
                if (dense) {
                    rank0.dense_gemm();
                    rank0.dense_reduce(tp0);
                } else {
                    rank0.w8_gemm(policy);
                    rank0.w8_reduce(tp0);
                }
            } catch (...) { e0 = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                rank1.bind();
                if (dense) {
                    rank1.dense_gemm();
                    rank1.dense_reduce(tp1);
                } else {
                    rank1.w8_gemm(policy);
                    rank1.w8_reduce(tp1);
                }
            } catch (...) { e1 = std::current_exception(); }
        });
        t0.join();
        t1.join();
        const auto wall_end = std::chrono::steady_clock::now();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
        return std::chrono::duration<double, std::milli>(wall_end - wall_begin).count();
    };
    for (int i = 0; i < warmups + repeats; ++i) {
        const auto dense_ms = run_pair(true);
        const auto w8_ms = run_pair(false);
        if (i >= warmups) {
            dense_wall.push_back(dense_ms);
            w8_wall.push_back(w8_ms);
            dense_rank.push_back(
                rank0.event_ms(rank0.dense_begin, rank0.dense_end));
            dense_rank.push_back(
                rank1.event_ms(rank1.dense_begin, rank1.dense_end));
            w8_rank.push_back(rank0.event_ms(rank0.w8_begin, rank0.w8_end));
            w8_rank.push_back(rank1.event_ms(rank1.w8_begin, rank1.w8_end));
        }
    }

    // The last W8 GEMM leaves the local contribution in slot 0, so this loop
    // isolates the production peer reduction without rerunning the GEMM.
    for (int i = 0; i < warmups + repeats; ++i) {
        const auto wall_begin = std::chrono::steady_clock::now();
        std::exception_ptr e0, e1;
        std::thread t0([&] { try { rank0.bind(); rank0.time_p2p(tp0); } catch (...) { e0 = std::current_exception(); } });
        std::thread t1([&] { try { rank1.bind(); rank1.time_p2p(tp1); } catch (...) { e1 = std::current_exception(); } });
        t0.join();
        t1.join();
        const auto wall_end = std::chrono::steady_clock::now();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
        if (i >= warmups) {
            p2p_wall.push_back(
                std::chrono::duration<double, std::milli>(wall_end - wall_begin).count());
            p2p_rank.push_back(rank0.event_ms(rank0.p2p_begin, rank0.p2p_end));
            p2p_rank.push_back(rank1.event_ms(rank1.p2p_begin, rank1.p2p_end));
        }
    }

    py::dict result;
    py::dict ranks;
    for (int rank = 0; rank < 2; ++rank) {
        auto& runner = rank == 0 ? rank0 : rank1;
        py::dict entry;
        entry["dense_ms"] = runner.event_ms(runner.dense_begin, runner.dense_end);
        entry["w8_ms"] = runner.event_ms(runner.w8_begin, runner.w8_end);
        entry["p2p_ms"] = runner.event_ms(runner.p2p_begin, runner.p2p_end);
        entry["dense_workspace_bytes"] = runner.dense_workspace_bytes;
        entry["w8_workspace_bytes"] = runner.w8_workspace_bytes;
        entry["dense_output"] = words_py(
            read_words(runner.dense_final, output_rows), output_rows);
        entry["w8_output"] = words_py(
            read_words(runner.w8_final, output_rows), output_rows);
        entry["dense_local_output"] = words_py(
            read_words(runner.dense_local_output, output_rows), output_rows);
        entry["w8_local_output"] = words_py(
            read_words(runner.w8_local_output, output_rows), output_rows);
        ranks[py::str(std::to_string(rank))] = entry;
    }
    result["ranks"] = ranks;
    result["dense_wall_median_ms"] = median(dense_wall);
    result["w8_wall_median_ms"] = median(w8_wall);
    result["dense_rank_median_ms"] = median(dense_rank);
    result["w8_rank_median_ms"] = median(w8_rank);
    result["p2p_wall_median_ms"] = median(p2p_wall);
    result["p2p_rank_median_ms"] = median(p2p_rank);
    result["repeats"] = repeats;
    return result;
}

} // namespace

PYBIND11_MODULE(_qwen4_tp2_production, m) {
    m.def("split_case",
          [](py::array_t<std::uint16_t, py::array::c_style> input,
             std::vector<int> row0, std::vector<int> row1,
             py::bytes dense0, py::bytes dense1,
             py::bytes quant0, py::bytes quant1,
             py::str format, py::str layout, int warmups, int repeats) {
              return split_case(input, std::move(row0), std::move(row1),
                                dense0, dense1, quant0, quant1,
                                format, layout, warmups, repeats);
          },
          py::arg("input"), py::arg("row0"), py::arg("row1"),
          py::arg("dense0"), py::arg("dense1"),
          py::arg("quant0"), py::arg("quant1"),
          py::arg("format"), py::arg("layout"),
          py::arg("warmups") = 3, py::arg("repeats") = 7);
    m.def("output_case",
          [](py::array_t<std::uint16_t, py::array::c_style> input,
             py::bytes dense0, py::bytes dense1,
             py::bytes quant0, py::bytes quant1,
             py::str format, py::str layout, int output_rows,
             int warmups, int repeats) {
              return output_case(input, dense0, dense1, quant0, quant1,
                                 format, layout, output_rows, warmups, repeats);
          },
          py::arg("input"), py::arg("dense0"), py::arg("dense1"),
          py::arg("quant0"), py::arg("quant1"),
          py::arg("format"), py::arg("layout"), py::arg("output_rows"),
          py::arg("warmups") = 3, py::arg("repeats") = 7);
}
