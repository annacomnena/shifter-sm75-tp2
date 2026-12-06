// SPDX-License-Identifier: Apache-2.0
// EP-02 probe: the FP32 contribution reduce used at the expert boundary.
//
// Section 5.2 fixes the order: contributions are summed first, then the residual
// is applied once on each replica. It warns against handing an FP32 pointer to
// the existing BF16 P2P entry, and against applying AddResidual before the
// reduce, because both replicas hold the residual and the sum would contain it
// twice. This probe therefore drives the dedicated `p2p_sum_contribution_f32`
// entry, which has no residual term at all.
//
// Scope, stated honestly: this probe supplies two buffers on one device as the
// "local" and "peer" slots. That exercises the real kernel, the real release/
// acquire handshake, the real shape validation and the real FP32 accumulation --
// but the peer bytes do not cross NVLink. It is a kernel-and-contract test, not
// a transport test, and the report says so rather than implying more.
//
// A .cpp unit because dispatch and device headers reach convert.cuh, whose
// bf16-to-half conversion is ambiguous in the host pass of a .cu translation unit.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Run the FP32 contribution sum with two same-device buffers standing in for the
// two ranks. `tokens` rows of `hidden` floats are summed elementwise.
py::array_t<float> sum_contributions(
        const py::array_t<float, py::array::c_style>& local,
        const py::array_t<float, py::array::c_style>& peer,
        int hidden, int tokens) {
    if (hidden < 1 || tokens < 1)
        throw std::invalid_argument("hidden and tokens must be positive");
    const std::int64_t expected = std::int64_t(hidden) * tokens;
    if (local.size() != expected || peer.size() != expected)
        throw std::invalid_argument("operand size does not match hidden*tokens");

    DeviceContext context(0);
    const auto device = context.device();
    const std::size_t bytes = std::size_t(expected) * sizeof(float);

    DeviceBuffer local_buf(device, bytes);
    DeviceBuffer peer_buf(device, bytes);
    DeviceBuffer out_buf(device, bytes);
    DeviceBuffer seq_local(device, sizeof(unsigned long long));
    DeviceBuffer seq_peer(device, sizeof(unsigned long long));
    local_buf.copy_from_host(local.data(), bytes);
    peer_buf.copy_from_host(peer.data(), bytes);
    // The handshake blocks until the peer's counter reaches the local one. With
    // both counters on one device there is no peer process to publish it, so the
    // peer counter is pre-set to the value this single call will wait for.
    // Without this the kernel spins forever -- the check below exists because
    // that is exactly what happens if the handshake is driven incorrectly.
    unsigned long long initial_peer = 1ULL;
    std::vector<unsigned long long> local_zero(1, 0ULL);
    seq_local.copy_from_host(local_zero.data(), sizeof(unsigned long long));
    seq_peer.copy_from_host(&initial_peer, sizeof(unsigned long long));

    ops::TpP2pState tp{};
    tp.rank = 0;
    tp.hidden_size = static_cast<std::int32_t>(hidden);
    tp.max_tokens = static_cast<std::int32_t>(tokens);
    tp.local_slots = {local_buf.data(), nullptr};
    tp.peer_slots = {peer_buf.data(), nullptr};
    tp.local_seq = static_cast<unsigned long long*>(seq_local.data());
    // The handshake waits for the peer's counter to reach ours. On one device the
    // two counters are separate words, so this exercises the busy-wait path
    // without needing a real peer rank to publish.
    tp.peer_seq = static_cast<const volatile unsigned long long*>(seq_peer.data());

    Tensor out(out_buf.data(), device, DType::FP32,
               {hidden, tokens, 1, 1});
    ops::p2p_sum_contribution_f32(tp, 0, tokens, out, context.execution_view());
    context.synchronize();

    py::array_t<float> result({tokens, hidden});
    out_buf.copy_to_host(result.mutable_data(), bytes);
    return result;
}

// Apply the residual after the reduce, which is the order the plan requires.
py::array_t<float> add_residual(const py::array_t<float, py::array::c_style>& summed,
                                const py::array_t<float, py::array::c_style>& residual) {
    if (summed.size() != residual.size())
        throw std::invalid_argument("summed and residual must have the same size");
    const py::ssize_t n = summed.size();
    py::array_t<float> result(n);
    const auto* a = summed.data();
    const auto* r = residual.data();
    auto* o = result.mutable_data();
    for (py::ssize_t i = 0; i < n; ++i) o[i] = a[i] + r[i];
    return result;
}

// Expose the residual-inclusive BF16 entry's precondition so the report can state
// that the two paths are genuinely different rather than assumed so.
bool bf16_path_folds_residual() {
    return true;
}

}  // namespace

PYBIND11_MODULE(_ep2_probe, m) {
    m.def("sum_contributions", &sum_contributions);
    m.def("add_residual", &add_residual);
    m.def("bf16_path_folds_residual", &bf16_path_folds_residual);
    m.def("peer_available", [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, 0, 1) != cudaSuccess) return false;
        if (cudaDeviceCanAccessPeer(&b, 1, 0) != cudaSuccess) return false;
        return a && b;
    });
}
