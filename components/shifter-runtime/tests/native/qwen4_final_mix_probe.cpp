// SPDX-License-Identifier: Apache-2.0
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"

namespace py = pybind11;
using namespace shifter_native;
using Words = py::array_t<std::uint16_t, py::array::c_style>;

static Words run(const Words& residual, const Words& norm, const Words& down, const Words& up) {
    constexpr int hidden = 2048, streams = 4, wide = hidden * streams, rank = 256;
    if (residual.ndim() != 2 || residual.shape(1) != wide || residual.shape(0) < 1 ||
        residual.shape(0) > 2048 || norm.size() != wide || down.size() != rank * wide ||
        up.size() != wide * rank)
        throw std::invalid_argument("invalid final mix probe shapes");
    const auto tokens = static_cast<int>(residual.shape(0));
    DeviceContext context(0);
    const auto device = context.device();
    const auto upload = [&](const Words& array) {
        DeviceBuffer buffer(device, array.nbytes());
        buffer.copy_from_host(array.data(), array.nbytes());
        return buffer;
    };
    auto x = upload(residual);
    auto gain = upload(norm);
    auto d = upload(down);
    auto u = upload(up);
    const auto weight = [&](const DeviceBuffer& buffer, int rows, int cols) {
        Weight w{};
        w.device = device;
        w.qtype = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.ndim = 2;
        w.n = w.shape[0] = w.padded_shape[0] = rows;
        w.k = w.shape[1] = w.padded_shape[1] = cols;
        w.qdata = buffer.data();
        w.payload_bytes = std::size_t(rows) * cols * sizeof(std::uint16_t);
        return w;
    };
    Words result({tokens, hidden});
    DeviceBuffer output(device, result.nbytes());
    DeviceBuffer scratch(device, ops::qwen4_final_mix_workspace_bytes(hidden, streams, rank, 1, tokens));
    Tensor y(output.data(), device, DType::BF16, {hidden, tokens});
    MemoryArena arena(scratch.span());
    ops::qwen4_final_mix(Tensor(x.data(), device, DType::BF16, {wide, tokens}),
                         Tensor(gain.data(), device, DType::BF16, {wide}), 1e-6f,
                         {weight(d, rank, wide), weight(u, wide, rank)}, streams, arena, y,
                         context.execution_view());
    context.synchronize();
    output.copy_to_host(result.mutable_data(), result.nbytes());
    return result;
}

PYBIND11_MODULE(_qwen4_final_mix_probe, module) { module.def("run", &run); }
