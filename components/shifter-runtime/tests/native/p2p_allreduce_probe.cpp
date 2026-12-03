// SPDX-License-Identifier: Apache-2.0
// Probe for TP=2 P2P allreduce: numeric correctness, ping-pong slots, and
// CUDA-graph capture/replay.
//
// This kernel ends in a device-side spin barrier: each rank increments its own
// sequence counter and waits for the peer to reach the same value. A single
// rank therefore spins forever, so every case runs one thread per GPU and the
// caller must impose a wall-clock timeout:
//
//   tools/safe_run.sh --timeout 120 "p2p probe" ./p2p_allreduce_probe
//
// Expected arithmetic, for rank r with local slot L_r and starting residual R:
//   result = R + (L_0 + L_1)
// Both ranks must produce identical bytes for the same slot and token count.

#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace shifter_native;

namespace {

constexpr int kHidden = 256;

// Round to nearest even bf16 and back, so expected values are exactly what the
// kernel can produce.
float bf16_round(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fff + ((bits >> 16) & 1);
    bits >>= 16;
    return std::bit_cast<float>(std::uint32_t(bits) << 16);
}

std::uint16_t bf16_bits(float value) {
    return std::uint16_t(std::bit_cast<std::uint32_t>(bf16_round(value)) >> 16);
}

float from_bf16(std::uint16_t word) {
    return std::bit_cast<float>(std::uint32_t(word) << 16);
}

struct PeerWiring {
    void* slot0 = nullptr;
    void* slot1 = nullptr;
    unsigned long long* seq = nullptr;
};

struct RankRun {
    int ordinal = 0;
    int rank = 0;
    int tokens = 1;
    int slot = 0;
    float local_value = 0.f;
    float residual_value = 0.f;
    bool use_graph = false;
    bool replay_twice = false;
    PeerWiring peer{};

    std::vector<std::uint16_t> observed{}; // bf16 words read back
    std::exception_ptr error{};

    // Owned by this rank; both buffers must outlive the run so the peer can
    // reach them through the wiring.
    DeviceBuffer slot0, slot1, seq, residual;
};

void prepare_rank(RankRun& r, DeviceContext& device) {
    CUDA_CHECK(cudaSetDevice(r.ordinal));
    const std::size_t slot_bytes = std::size_t(kHidden) * r.tokens * 2;
    r.slot0 = DeviceBuffer(device.device(), slot_bytes);
    r.slot1 = DeviceBuffer(device.device(), slot_bytes);
    r.seq = DeviceBuffer(device.device(), sizeof(unsigned long long));
    r.residual = DeviceBuffer(device.device(), slot_bytes);

    CUDA_CHECK(cudaMemset(r.seq.data(), 0, sizeof(unsigned long long)));

    std::vector<std::uint16_t> local(std::size_t(kHidden) * r.tokens);
    std::vector<std::uint16_t> resid(std::size_t(kHidden) * r.tokens);
    const auto local_bits = bf16_bits(r.local_value);
    const auto resid_bits = bf16_bits(r.residual_value);
    for (auto& word : local) word = local_bits;
    for (auto& word : resid) word = resid_bits;

    auto& chosen = r.slot == 0 ? r.slot0 : r.slot1;
    chosen.copy_from_host(local.data(), local.size() * 2);
    r.residual.copy_from_host(resid.data(), resid.size() * 2);
    device.synchronize();

    // peer wiring is installed by run_pair once both sides are allocated
}

void execute_rank(RankRun& r, DeviceContext& device) {
    ops::TpP2pState tp;
    tp.rank = r.rank;
    tp.hidden_size = kHidden;
    tp.max_tokens = r.tokens;
    tp.local_slots[0] = r.slot0.data();
    tp.local_slots[1] = r.slot1.data();
    tp.peer_slots[0] = r.peer.slot0;
    tp.peer_slots[1] = r.peer.slot1;
    tp.local_seq = static_cast<unsigned long long*>(r.seq.data());
    tp.peer_seq = r.peer.seq;

    Tensor residual(r.residual.data(), device.device(), DType::BF16, {kHidden, r.tokens});

    const auto call = [&] {
        ops::p2p_allreduce_residual_bf16(tp, r.slot, r.tokens, residual, device.execution_view());
    };

    if (r.use_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(device.stream(), cudaStreamCaptureModeThreadLocal));
        call();
        CUDA_CHECK(cudaStreamEndCapture(device.stream(), &graph));
        if (!graph) throw std::runtime_error("graph capture produced no graph");
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, device.stream()));
        if (r.replay_twice) CUDA_CHECK(cudaGraphLaunch(exec, device.stream()));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        call();
    }
    device.synchronize();

    r.observed.resize(std::size_t(kHidden) * r.tokens);
    r.residual.copy_to_host(r.observed.data(), r.observed.size() * 2);
}

// Both members of a pair. The barrier needs both sides running at once, so the
// wiring is installed before either thread starts and threads are joined.
// The kernel dereferences the peer's pointer through UVA. That only works after
// the pair has bidirectional peer access enabled; without it the MMU faults and
// the driver raises Xid 31 on both GPUs. Production enables this in the recipe
// prepare() path, so a probe that forgets it reproduces a real hazard.
void enable_peer_access(int src, int dst) {
    int can = 0;
    CUDA_CHECK(cudaSetDevice(src));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can, src, dst));
    if (!can)
        throw std::runtime_error("no peer access from device " + std::to_string(src) + " to " +
                                 std::to_string(dst));
    const cudaError_t err = cudaDeviceEnablePeerAccess(dst, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(err);
    cudaGetLastError();
}

void run_pair(RankRun& a, RankRun& b) {
    DeviceContext da(a.ordinal);
    DeviceContext db(b.ordinal);
    enable_peer_access(a.ordinal, b.ordinal);
    enable_peer_access(b.ordinal, a.ordinal);
    CUDA_CHECK(cudaSetDevice(a.ordinal));
    // Allocation must happen before wiring: DeviceBuffer assignment reallocates,
    // so pointers captured earlier would be stale.
    prepare_rank(a, da);
    prepare_rank(b, db);

    // Cross-wire after both are allocated and no kernel has launched.
    a.peer = {b.slot0.data(), b.slot1.data(),
              static_cast<unsigned long long*>(b.seq.data())};
    b.peer = {a.slot0.data(), a.slot1.data(),
              static_cast<unsigned long long*>(a.seq.data())};

    std::exception_ptr ea, eb;
    std::thread ta([&] {
        try {
            CUDA_CHECK(cudaSetDevice(a.ordinal));
            execute_rank(a, da);
        } catch (...) {
            ea = std::current_exception();
        }
    });
    std::thread tb([&] {
        try {
            CUDA_CHECK(cudaSetDevice(b.ordinal));
            execute_rank(b, db);
        } catch (...) {
            eb = std::current_exception();
        }
    });
    ta.join();
    tb.join();
    if (ea) std::rethrow_exception(ea);
    if (eb) std::rethrow_exception(eb);
}

struct Case {
    const char* name;
    int tokens;
    int slot;
    float residual;
    float local0;
    float local1;
    bool graph;
    bool replay_twice;
};

// Replay twice means the residual accumulates twice; the expected value has to
// model that rather than pretend a second launch is free.
float expected_value(const Case& c, int launches) {
    const float sum = bf16_round(c.local0) + bf16_round(c.local1);
    float value = bf16_round(c.residual);
    for (int i = 0; i < launches; ++i) value = bf16_round(value + sum);
    return value;
}

void check_case(const Case& c) {
    RankRun a;
    a.ordinal = 0;
    a.rank = 0;
    a.tokens = c.tokens;
    a.slot = c.slot;
    a.local_value = c.local0;
    a.residual_value = c.residual;
    a.use_graph = c.graph;
    a.replay_twice = c.replay_twice;

    RankRun bb;
    bb.ordinal = 1;
    bb.rank = 1;
    bb.tokens = c.tokens;
    bb.slot = c.slot;
    bb.local_value = c.local1;
    bb.residual_value = c.residual;
    bb.use_graph = c.graph;
    bb.replay_twice = c.replay_twice;

    run_pair(a, bb);

    const int launches = c.replay_twice ? 2 : 1;
    const float want = expected_value(c, launches);
    const float want_bits = from_bf16(bf16_bits(want));
    double worst = 0.;
    for (const auto& word : a.observed) {
        const float got = from_bf16(word);
        worst = std::max(worst, std::fabs(double(got) - double(want_bits)));
    }
    for (const auto& word : bb.observed) {
        const float got = from_bf16(word);
        worst = std::max(worst, std::fabs(double(got) - double(want_bits)));
    }

    // One bf16 ulp at this magnitude. The kernel accumulates in fp32 and stores
    // bf16, so exact agreement with the modelled rounding is expected.
    const float tolerance = std::fabs(want_bits) * (1.f / 256) + 1e-6f;
    if (worst > tolerance)
        throw std::runtime_error(std::string(c.name) + ": worst deviation " +
                                 std::to_string(worst) + " > " + std::to_string(tolerance));

    // Rank 0 and rank 1 must agree bit-for-bit: same inputs, same arithmetic.
    bool ranks_differ = false;
    for (std::size_t i = 0; i < a.observed.size(); ++i)
        if (a.observed[i] != bb.observed[i]) ranks_differ = true;
    if (ranks_differ)
        throw std::runtime_error(std::string(c.name) + ": rank 0 and rank 1 disagree");

    std::printf("  ok  %-34s tokens=%-3d slot=%d expected=%.6f deviation=%.3e\n", c.name,
                c.tokens, c.slot, want_bits, worst);
}

void check_rejects() {
    ops::TpP2pState tp;
    tp.hidden_size = kHidden;
    tp.max_tokens = 2;
    DeviceContext device(0);
    DeviceBuffer buf(device.device(), std::size_t(kHidden) * 2 * 2);
    Tensor t(buf.data(), device.device(), DType::BF16, {kHidden, 2});
    const auto expect_throw = [&](const std::function<void()>& fn, const char* what) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            std::printf("  ok  rejects %s\n", what);
            return;
        }
        throw std::runtime_error(std::string("admitted invalid input: ") + what);
    };
    expect_throw([&] { ops::p2p_allreduce_residual_bf16(tp, 0, 1, t, device.execution_view()); },
                 "disabled state");
    tp.local_seq = reinterpret_cast<unsigned long long*>(0x1);
    tp.peer_seq = reinterpret_cast<const volatile unsigned long long*>(0x1);
    expect_throw([&] { ops::p2p_allreduce_residual_bf16(tp, 2, 1, t, device.execution_view()); },
                 "slot out of range");
    expect_throw([&] { ops::p2p_allreduce_residual_bf16(tp, 0, 3, t, device.execution_view()); },
                 "tokens beyond capacity");
    expect_throw(
        [&] {
            Tensor wrong(buf.data(), device.device(), DType::BF16, {kHidden, 1});
            ops::p2p_allreduce_residual_bf16(tp, 0, 1, wrong, device.execution_view());
        },
        "residual shape mismatch");
    expect_throw(
        [&] {
            Tensor wrong_dtype(buf.data(), device.device(), DType::FP32, {kHidden, 2});
            ops::p2p_allreduce_residual_bf16(tp, 0, 1, wrong_dtype, device.execution_view());
        },
        "residual dtype mismatch");
    expect_throw([&] { ops::p2p_allreduce_residual_bf16(tp, 0, 1, t, device.execution_view()); },
                 "null slot buffers");
}

} // namespace

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 2) {
        std::fprintf(stderr, "p2p probe needs two GPUs, found %d\n", count);
        return 77; // skip
    }

    std::printf("p2p allreduce probe: %d devices\n", count);
    try {
        std::printf("argument validation (no kernel launched):\n");
        check_rejects();

        const Case cases[] = {
            {"scalar path, tokens=1", 1, 0, 0.f, 1.f, 2.f},
            {"scalar path, tokens=3", 3, 0, 0.f, 1.f, 2.f},
            {"packed x8 path, tokens=8", 8, 0, 0.f, 1.f, 2.f},
            {"packed x8 path, tokens=64", 64, 0, .5f, 1.f, 2.f},
            {"negative values", 8, 0, 0.f, -1.5f, .25f},
            {"ping-pong slot 1", 8, 1, 0.f, 1.f, 2.f},
            {"graph capture + replay", 8, 0, 0.f, 1.f, 2.f, true, false},
            {"graph replay twice", 8, 0, 0.f, 1.f, 2.f, true, true},
        };
        std::printf("device cases (each runs rank 0 and rank 1 concurrently):\n");
        for (const auto& c : cases) check_case(c);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("p2p allreduce probe passed\n");
    return 0;
}
