// SPDX-License-Identifier: Apache-2.0
// MOE-02 probe: exercise the real projection dispatch at production geometry.
//
// This lives in a separate .cpp translation unit rather than in the .cu probe
// because dispatch.h reaches convert.cuh, whose bf16-to-half conversion is
// ambiguous for the host pass of an .cu unit (__CUDA_ARCH__ is undefined there).
// a16_projection_probe.cpp compiles the same headers as C++, so this file does
// the same and keeps the existing MOE probe untouched.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/native/include/shifter_native/ops/activation_policy.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"

#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;

namespace {

// ProjectionActivation order in activation_policy.h.
int select_activation(const char* policy, int tokens, int a8_minimum, int a4_minimum) {
    const auto limit = ops::parse_projection_limit(policy);
    if (!limit) throw std::invalid_argument("unknown projection policy");
    return int(ops::select_projection_activation(*limit, tokens, a8_minimum, a4_minimum));
}

// Run the real `pquant_linear` with a caller-chosen A8 permission. Comparing the
// two permissions on identical operands is what proves the A8 branch is reached
// and that it agrees with the integer reference: a silent fallback would make
// both runs equal to A16 and still pass a naive numeric check.
py::array_t<std::uint16_t> project_w8a8(
        py::array_t<std::int8_t, py::array::c_style> codes,
        py::array_t<std::uint16_t, py::array::c_style> input,
        int rows, int columns, int tokens, bool allow_a8) {
    if (rows < 128 || rows % 128 || columns < 512 || columns % 512 || tokens < 1 ||
        codes.size() != std::int64_t(rows) * columns ||
        input.size() != std::int64_t(tokens) * columns)
        throw std::invalid_argument("invalid W8A8 probe geometry");
    DeviceContext context(0);
    const auto d = context.device();
    DeviceBuffer weights(d, codes.size());
    DeviceBuffer x(d, input.size() * 2);
    DeviceBuffer y(d, std::size_t(rows) * tokens * 2);
    // Channel format: one bf16 CI per column, one CO per 128-row panel.
    std::vector<std::uint16_t> channels(std::size_t(rows / 128) * (128 + columns), 0x3f80);
    DeviceBuffer scales(d, channels.size() * 2);
    weights.copy_from_host(codes.data(), codes.size());
    scales.copy_from_host(channels.data(), channels.size() * 2);
    x.copy_from_host(input.data(), input.size() * 2);

    Weight w{};
    w.device = d;
    w.qtype = QType::PQ_INT8_CHANNEL_BF16;
    w.layout = QuantLayout::PquantChannelM128;
    w.n = rows;
    w.k = columns;
    w.ndim = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = columns;
    w.qdata = weights.data();
    w.scales = scales.data();
    w.scale_dtype = DType::BF16;
    w.scale_nb[0] = 2;
    w.scale_nb[1] = 2LL * (128 + columns);

    Tensor source(x.data(), d, DType::BF16, {columns, tokens});
    Tensor out(y.data(), d, DType::BF16, {rows, tokens});

    // Generous capacity: A8 needs the quantised activation plane, the int32
    // accumulator, and the outlier arrays beside the A16 scratch.
    const std::size_t bytes = std::size_t(rows) * columns
                            + std::size_t(rows) * tokens * 4 * sizeof(float)
                            + std::size_t(tokens) * columns * 2
                            + (1u << 22);
    DeviceBuffer scratch(d, bytes);
    MemoryArena arena(scratch.span());

    ops::detail::pquant_linear(source, w, out, &arena, context.stream(), allow_a8, false);
    context.synchronize();

    py::array_t<std::uint16_t> result({tokens, rows});
    y.copy_to_host(result.mutable_data(), result.size() * 2);
    return result;
}

}  // namespace

PYBIND11_MODULE(_moe_w8a8_probe, m) {
    m.def("select_activation", &select_activation);
    m.def("project_w8a8", &project_w8a8);
}
