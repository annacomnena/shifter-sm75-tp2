// Probe for the SM75 small-M BF16 projection registry.
//
// The test feeds dyadic BF16 inputs whose products and partial sums are exact
// in FP32, so every admissible accumulation order must reproduce the integer
// oracle bit-for-bit. It also exposes a timed loop for the decode window.
#include "shifter/native/include/shifter_native/ops/linear.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>
#include <tuple>

namespace py = pybind11;
using namespace shifter_native;

namespace {

using U16 = py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>;

Weight describe(const Device& device, const DeviceBuffer& backing, int n, int k) {
    Weight w;
    w.device         = device;
    w.qdata          = backing.data();
    w.payload_bytes  = static_cast<std::uint64_t>(n) * k * sizeof(std::uint16_t);
    w.qtype          = QType::BF16;
    w.layout         = QuantLayout::Contiguous;
    w.ndim           = 2;
    w.n              = n;
    w.k              = k;
    w.shape[0]       = w.padded_shape[0] = n;
    w.shape[1]       = w.padded_shape[1] = k;
    return w;
}

py::array_t<std::uint16_t> run_linear(const U16& weights, const U16& input, int n, int k) {
    if (weights.size() != static_cast<py::ssize_t>(n) * k)
        throw std::invalid_argument("weight extent does not match n*k");
    if (input.size() % k != 0) throw std::invalid_argument("input extent is not K*T");
    const int tokens = static_cast<int>(input.size() / k);
    DeviceContext ctx(0);
    ctx.bind_to_current_thread();
    const auto dev = ctx.device();
    DeviceBuffer d_w(dev, static_cast<std::size_t>(n) * k * 2);
    DeviceBuffer d_x(dev, input.size() * 2);
    DeviceBuffer d_y(dev, static_cast<std::size_t>(n) * tokens * 2);
    d_w.copy_from_host(weights.data(), static_cast<std::size_t>(n) * k * 2);
    d_x.copy_from_host(input.data(), input.size() * 2);
    const auto weight = describe(dev, d_w, n, k);
    Tensor x(d_x.data(), dev, DType::BF16, {k, tokens});
    Tensor y(d_y.data(), dev, DType::BF16, {n, tokens});
    ops::linear(x, weight, y, ctx.execution_view());
    ctx.synchronize();
    py::array_t<std::uint16_t> out(static_cast<py::ssize_t>(n) * tokens);
    d_y.copy_to_host(out.mutable_data(), static_cast<std::size_t>(n) * tokens * 2);
    return out;
}

double time_linear(const U16& weights, const U16& input, int n, int k, int iterations) {
    if (iterations <= 0) throw std::invalid_argument("iterations must be positive");
    const int tokens = static_cast<int>(input.size() / k);
    DeviceContext ctx(0);
    ctx.bind_to_current_thread();
    const auto dev = ctx.device();
    DeviceBuffer d_w(dev, static_cast<std::size_t>(n) * k * 2);
    DeviceBuffer d_x(dev, input.size() * 2);
    DeviceBuffer d_y(dev, static_cast<std::size_t>(n) * tokens * 2);
    d_w.copy_from_host(weights.data(), static_cast<std::size_t>(n) * k * 2);
    d_x.copy_from_host(input.data(), input.size() * 2);
    const auto weight = describe(dev, d_w, n, k);
    Tensor x(d_x.data(), dev, DType::BF16, {k, tokens});
    Tensor y(d_y.data(), dev, DType::BF16, {n, tokens});
    cudaEvent_t begin, end;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);
    for (int warm = 0; warm < 3; ++warm)
        ops::linear(x, weight, y, ctx.execution_view());
    cudaEventRecord(begin, ctx.execution_view().stream());
    for (int i = 0; i < iterations; ++i) ops::linear(x, weight, y, ctx.execution_view());
    cudaEventRecord(end, ctx.execution_view().stream());
    cudaEventSynchronize(end);
    float ms = 0.F;
    cudaEventElapsedTime(&ms, begin, end);
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return static_cast<double>(ms) / iterations;
}

} // namespace

PYBIND11_MODULE(_qwen4_bf16_small_m_probe, m) {
    m.def("run_linear", &run_linear);
    m.def("time_linear", &time_linear);
}
