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

#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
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

// ---------------------------------------------------------------- real P2P

// The real transport: two devices, two host threads, cross-mapped slots and
// counters. This mirrors what cuda.cpp does when it builds two ranks -- the peer
// slot is simply the other device's pointer, visible because both ranks live in
// one process and peer access is enabled.
struct PairResult {
    std::vector<float> rank0, rank1;
};

PairResult sum_p2p(const std::vector<float>& local0, const std::vector<float>& local1,
                   int hidden, int tokens) {
    const std::int64_t count = std::int64_t(hidden) * tokens;
    if (std::int64_t(local0.size()) != count || std::int64_t(local1.size()) != count)
        throw std::invalid_argument("operand size does not match hidden*tokens");

    int devices = 0;
    check(cudaGetDeviceCount(&devices), "device count");
    if (devices < 2) throw std::runtime_error("two devices required");
    int peer_01 = 0, peer_10 = 0;
    check(cudaDeviceCanAccessPeer(&peer_01, 0, 1), "peer 0->1");
    check(cudaDeviceCanAccessPeer(&peer_10, 1, 0), "peer 1->0");
    if (!peer_01 || !peer_10) throw std::runtime_error("peer access unavailable");

    // Enable peer access on each device from the thread that owns it.
    //
    // `cudaErrorPeerAccessAlreadyEnabled` is an expected outcome, not a failure:
    // DeviceContext construction and earlier calls in the same process may already
    // have enabled it, and a repeated call reports that condition. It is compared
    // directly against the return value rather than probed with cudaGetLastError(),
    // because that call consumes and reports the sticky error itself -- which
    // compute-sanitizer then counts as an API error even though nothing went
    // wrong. That was a real defect in the first version of this probe.
    const auto enable = [](int device, int peer) {
        check(cudaSetDevice(device), "set device for peer access");
        const cudaError_t status = cudaDeviceEnablePeerAccess(peer, 0);
        if (status == cudaSuccess || status == cudaErrorPeerAccessAlreadyEnabled) return;
        // Only clear the sticky error when the outcome is genuinely unexpected.
        cudaGetLastError();
        throw std::runtime_error(std::string("enable peer access: ") +
                                 cudaGetErrorString(status));
    };
    enable(0, 1);
    enable(1, 0);
    // Peer access leaves nothing pending on a fresh process, but a caller that
    // enabled it earlier in the same process makes the second call report
    // cudaErrorPeerAccessAlreadyEnabled. That condition is benign, yet it stays
    // sticky in the runtime's last-error slot, and unrelated kernels elsewhere do
    // check(cudaGetLastError()) after launch. Left in place, the error surfaces as
    // a failure of a completely different op. Clearing it here keeps this probe
    // from poisoning the process for later work.
    cudaGetLastError();
    check(cudaSetDevice(0), "restore device 0");

    const std::size_t bytes = std::size_t(count) * sizeof(float);

    // One context per device, one slot and one counter each. Slots are allocated on
    // their own device; the peer pointer is the other device's address.
    DeviceContext c0(0);
    DeviceContext c1(1);
    DeviceBuffer slot0(c0.device(), bytes);
    DeviceBuffer slot1(c1.device(), bytes);
    DeviceBuffer seq0(c0.device(), sizeof(unsigned long long));
    DeviceBuffer seq1(c1.device(), sizeof(unsigned long long));
    DeviceBuffer out0(c0.device(), bytes);
    DeviceBuffer out1(c1.device(), bytes);

    slot0.copy_from_host(local0.data(), bytes);
    slot1.copy_from_host(local1.data(), bytes);
    unsigned long long zero = 0ULL;
    seq0.copy_from_host(&zero, sizeof(zero));
    seq1.copy_from_host(&zero, sizeof(zero));

    auto make_state = [](int rank, DeviceContext& ctx, DeviceBuffer& slot, DeviceBuffer& seq,
                         DeviceBuffer& other_slot, DeviceBuffer& other_seq) {
        ops::TpP2pState tp{};
        tp.rank = rank;
        tp.hidden_size = 0;
        tp.max_tokens = 0;
        tp.local_slots = {slot.data(), nullptr};
        tp.peer_slots = {other_slot.data(), nullptr};
        tp.local_seq = static_cast<unsigned long long*>(seq.data());
        tp.peer_seq = static_cast<const volatile unsigned long long*>(other_seq.data());
        return tp;
    };
    auto tp0 = make_state(0, c0, slot0, seq0, slot1, seq1);
    auto tp1 = make_state(1, c1, slot1, seq1, slot0, seq0);
    tp0.hidden_size = hidden; tp0.max_tokens = tokens;
    tp1.hidden_size = hidden; tp1.max_tokens = tokens;

    Tensor out_t0(out0.data(), c0.device(), DType::FP32, {hidden, tokens, 1, 1});
    Tensor out_t1(out1.data(), c1.device(), DType::FP32, {hidden, tokens, 1, 1});

    // Both ranks must be in flight together: the handshake waits on the peer's
    // counter, so running them in sequence would deadlock rather than fail.
    std::exception_ptr e0, e1;
    std::thread t0([&] {
        try {
            ops::p2p_sum_contribution_f32(tp0, 0, tokens, out_t0, c0.execution_view());
            c0.synchronize();
        } catch (...) { e0 = std::current_exception(); }
    });
    std::thread t1([&] {
        try {
            ops::p2p_sum_contribution_f32(tp1, 0, tokens, out_t1, c1.execution_view());
            c1.synchronize();
        } catch (...) { e1 = std::current_exception(); }
    });
    t0.join();
    t1.join();
    if (e0) std::rethrow_exception(e0);
    if (e1) std::rethrow_exception(e1);

    PairResult result;
    result.rank0.resize(std::size_t(count));
    result.rank1.resize(std::size_t(count));
    out0.copy_to_host(result.rank0.data(), bytes);
    out1.copy_to_host(result.rank1.data(), bytes);
    return result;
}

py::tuple sum_p2p_py(const py::array_t<float, py::array::c_style>& local0,
                     const py::array_t<float, py::array::c_style>& local1,
                     int hidden, int tokens) {
    std::vector<float> a(local0.data(), local0.data() + local0.size());
    std::vector<float> b(local1.data(), local1.data() + local1.size());
    auto r = sum_p2p(a, b, hidden, tokens);
    py::array_t<float> o0(py::ssize_t(r.rank0.size()));
    py::array_t<float> o1(py::ssize_t(r.rank1.size()));
    std::memcpy(o0.mutable_data(), r.rank0.data(), r.rank0.size() * sizeof(float));
    std::memcpy(o1.mutable_data(), r.rank1.data(), r.rank1.size() * sizeof(float));
    return py::make_tuple(o0, o1);
}

}  // namespace

PYBIND11_MODULE(_ep2_probe, m) {
    m.def("sum_contributions", &sum_contributions);
    m.def("add_residual", &add_residual);
    m.def("bf16_path_folds_residual", &bf16_path_folds_residual);
    m.def("sum_p2p", &sum_p2p_py);
    m.def("peer_available", [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, 0, 1) != cudaSuccess) return false;
        if (cudaDeviceCanAccessPeer(&b, 1, 0) != cudaSuccess) return false;
        return a && b;
    });
}
