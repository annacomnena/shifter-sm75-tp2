// SPDX-License-Identifier: Apache-2.0
#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/recipes/shared/native/common/parallel_weights.h"
#include "shifter/weights/native/reader.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace shifter_native;
using namespace shifter_native::models;

namespace {
constexpr int hidden = 2048, intermediate = 512, experts = 2;
constexpr int global_experts = 256, top_k = 8, tokens = 33;
constexpr std::size_t output_bytes = hidden * tokens * sizeof(float);

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void write_output(const DeviceBuffer& buffer, const std::string& name) {
    std::vector<float> result(hidden * tokens);
    buffer.copy_to_host(result.data(), output_bytes);
    for (const auto value : result) check(std::isfinite(value), "non-finite routed output");
    std::ofstream file(name, std::ios::binary);
    file.write(reinterpret_cast<const char*>(result.data()), output_bytes);
    file.close();
    check(bool(file), "failed to write routed output");
}

void run_rank(const artifact::Reader& reader, const moe::BankDescription& bank, int ordinal,
              const DeviceContext& context, DeviceBuffer& slot, DeviceBuffer& complete_slot) {
    context.bind_to_current_thread();
    const auto device = context.device();
    const ExpertWeightPartition part{bank, {WeightId{0}, WeightId{1}, WeightId{2}},
                                     {{static_cast<std::uint32_t>(ordinal)}, {0, intermediate}}};
    const std::array<artifact::ParameterReference, 3> refs{};
    auto selected = select_weights(reader, refs, {}, std::span(&part, 1), device);
    auto plan = artifact::plan_materialization(reader, selected.requests);
    const auto request_ids = plan.requests;
    std::vector<WeightParent> parents(plan.tensors.size());
    auto storage = artifact::materialize(reader, std::move(plan), context.execution_view());
    for (const auto id : request_ids) parents.at(id.index) = storage.parent(id, device);
    // Only IDs 0 and 1 have checkpoint weights in this fixture. Keep the production
    // index domain, with all other IDs absent on both devices.
    selected.expert_descriptions.at(0).count = global_experts;
    auto resident = bind_selected_experts(selected, request_ids, parents, device);
    auto subset = resident.at(0).subset();
    const auto uploaded = storage.stats().h2d_bytes;
    constexpr std::size_t expert_bytes = 3201024;
    check(uploaded == expert_bytes, "unexpected expert upload size");
    check(storage.stats().device_object_count == 2, "expected just the local gate/up and down");
    check(subset.kind == ops::ExpertSubsetKind::MaskOnes, "expected indexed EP ownership");
    std::array<std::int32_t, global_experts> mask{};
    CUDA_CHECK(cudaMemcpy(mask.data(), subset.mask.data, sizeof(mask), cudaMemcpyDeviceToHost));
    for (int e = 0; e < global_experts; ++e)
        check(mask[e] == (e == ordinal), "wrong local expert mask");
    std::cout << "GPU " << ordinal << ": " << uploaded << " weight bytes, only ID "
              << ordinal << " resident\n";

    std::vector<std::uint16_t> input(hidden * tokens);
    constexpr std::uint16_t values[] = {0x3e80, 0xbf00, 0x3f80, 0x0000, 0xbf40};
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = values[(i * 17 + i / 11) % 5];
    std::array<std::int32_t, tokens * top_k> route_ids{};
    std::array<float, tokens * top_k> coefficients{};
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < top_k; ++j) route_ids[t * top_k + j] = j;
        route_ids[t * top_k] = t % 2;
        route_ids[t * top_k + 1] = 1 - t % 2;
        coefficients[t * top_k] = 0.75f;
        coefficients[t * top_k + 1] = 0.25f;
    }
    DeviceBuffer x(device, input.size() * 2), ri(device, sizeof(route_ids)),
        rc(device, sizeof(coefficients));
    x.copy_from_host(input.data(), input.size() * 2);
    ri.copy_from_host(route_ids.data(), sizeof(route_ids));
    rc.copy_from_host(coefficients.data(), sizeof(coefficients));
    const ops::ExpertRoutes routes{Tensor(ri.span(), DType::I32, {top_k, tokens}),
                                  Tensor(rc.span(), DType::FP32, {top_k, tokens})};
    // The production W8 routed profile only admits A16 activations.
    const auto policy = ops::LinearPolicy::A16Only;
    const auto profile = moe::describe_experts(selected.expert_descriptions.at(0), top_k, policy, policy);
    const auto epilogue = ops::MoeEpilogue::Write;
    DeviceBuffer scratch(device, ops::routed_swiglu_workspace_capacity_bytes(
        profile, subset.kind, DType::FP32, epilogue, tokens, tokens));
    MemoryArena arena(scratch.span());
    Tensor output(slot.span(), DType::FP32, {hidden, tokens});
    ops::routed_swiglu(Tensor(x.span(), DType::BF16, {hidden, tokens}), profile,
                       {resident.at(0).view(), {}}, routes, subset, epilogue,
                       output, arena, context.execution_view());
    context.synchronize();

    // Zero router logits select IDs 0..7 with coefficients 1/8 and shared gate 1/2.
    // Only rank 0 contributes a nonzero shared term; rank 1 uses a zero down matrix.
    constexpr auto control_rows = global_experts + 1;
    DeviceBuffer control_buffer(device, control_rows * hidden * sizeof(std::uint16_t));
    control_buffer.fill(0);
    const auto control_geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                                   std::array<std::uint64_t, 2>{control_rows, hidden});
    const WeightParent control{control_geometry, device,
                               static_cast<const std::byte*>(control_buffer.data()), {}};
    const auto matrix = [](const WeightParent& parent, std::uint64_t rows, std::uint64_t columns) {
        return native_weight({{rows, columns}, {{&parent, 0, rows * columns}}});
    };
    const auto& entry = selected.experts.at(0).entries.at(0);
    const auto& down_parent = parents.at(request_ids.at(entry.down).index);
    DeviceBuffer zero_down;
    WeightParent shared_down = down_parent;
    if (ordinal != 0) {
        zero_down = DeviceBuffer(device, down_parent.geometry.bytes);
        zero_down.fill(0);
        shared_down.data = static_cast<const std::byte*>(zero_down.data());
    }
    const ops::SwiGLUWeights shared{
        {matrix(parents.at(request_ids.at(entry.gate_up).index), 2 * intermediate, hidden), policy},
        {matrix(shared_down, hidden, intermediate), policy}};
    const ops::MoeWeights complete_weights{matrix(control, control_rows, hidden),
                                          {resident.at(0).view(), {}}, shared};
    const ops::MoeProfile complete_profile{profile, ops::swiglu_profile(shared)};
    DeviceBuffer complete_scratch(device, ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
        complete_profile, subset.kind, epilogue, tokens, tokens));
    MemoryArena complete_arena(complete_scratch.span());
    Tensor complete_output(complete_slot.span(), DType::FP32, {hidden, tokens});
    ops::topk_softmax_swiglu_moe(Tensor(x.span(), DType::BF16, {hidden, tokens}), complete_profile,
                                complete_weights, subset, epilogue, complete_output,
                                complete_arena, context.execution_view());
    context.synchronize();
}

void check_complete(const DeviceBuffer& slot, const DeviceBuffer& complete_slot,
                    const DeviceBuffer& reference_slot, const DeviceBuffer& peer_reference_slot,
                    int ordinal) {
    std::vector<float> complete(hidden * tokens), routed(hidden * tokens), peer(hidden * tokens);
    complete_slot.copy_to_host(complete.data(), output_bytes);
    reference_slot.copy_to_host(routed.data(), output_bytes);
    peer_reference_slot.copy_to_host(peer.data(), output_bytes);
    double error = 0, magnitude = 0;
    for (int t = 0; t < tokens; ++t) {
        const double factor = (ordinal == 0 ? 0.625 : 0.125) / (t % 2 == ordinal ? 0.75 : 0.25);
        const double peer_factor = (ordinal == 0 ? 0.125 : 0.625) / (t % 2 != ordinal ? 0.75 : 0.25);
        for (int i = t * hidden; i < (t + 1) * hidden; ++i) {
            const double expected = routed[i] * factor + peer[i] * peer_factor;
            const double delta = complete[i] - expected;
            error += delta * delta;
            magnitude += expected * expected;
        }
    }
    std::vector<float> reduced_bytes(hidden * tokens);
    slot.copy_to_host(reduced_bytes.data(), output_bytes);
    for (std::size_t i = 0; i < complete.size(); ++i)
        check(std::isfinite(complete[i]) && complete[i] == reduced_bytes[i],
              "complete MoE sum differs between ranks");
    check(magnitude > 0 && std::sqrt(error / magnitude) < 1e-5,
          "complete W8 MoE FP32 sum differs from routed reference");
    std::cout << "GPU " << ordinal << ": complete W8 FP32 sum relative L2 "
              << std::sqrt(error / magnitude) << '\n';
}

void enqueue_sum(const DeviceContext& context, int rank, DeviceBuffer& local, DeviceBuffer& peer,
                 DeviceBuffer& seq, DeviceBuffer& peer_seq, DeviceBuffer& result) {
    context.bind_to_current_thread();
    ops::TpP2pState tp{};
    tp.rank = rank;
    tp.hidden_size = hidden;
    tp.max_tokens = tokens;
    tp.local_slots = {local.data(), nullptr};
    tp.peer_slots = {peer.data(), nullptr};
    tp.local_seq = static_cast<unsigned long long*>(seq.data());
    tp.peer_seq = static_cast<const volatile unsigned long long*>(peer_seq.data());
    Tensor out(result.span(), DType::FP32, {hidden, tokens});
    ops::p2p_sum_contribution_f32(tp, 0, tokens, out, context.execution_view());
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: qwen4_ep2_bank_probe BANK OUTPUT_PREFIX\n";
        return 2;
    }
    try {
        artifact::Reader reader(argv[1]);
        const auto gu = reader.find("gate_up"), down = reader.find("down");
        const moe::BankDescription bank{
            {gu, describe_weight_bank(reader.geometry(gu), {0, experts, 2 * intermediate, 2 * intermediate})},
            {down, describe_weight_bank(reader.geometry(down), {0, experts, hidden, hidden})}};
        for (int rank = 0; rank < 2; ++rank) {
            int supported = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&supported, rank, 1 - rank));
            check(supported, "bidirectional CUDA peer access is required");
            CUDA_CHECK(cudaSetDevice(rank));
            const auto status = cudaDeviceEnablePeerAccess(1 - rank, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else CUDA_CHECK(status);
        }
        DeviceContext c0(0), c1(1);
        DeviceBuffer slot0(c0.device(), output_bytes), slot1(c1.device(), output_bytes);
        DeviceBuffer seq0(c0.device(), sizeof(unsigned long long)), seq1(c1.device(), sizeof(unsigned long long));
        DeviceBuffer sum0(c0.device(), output_bytes), sum1(c1.device(), output_bytes);
        const unsigned long long zero = 0;
        seq0.copy_from_host(&zero, sizeof(zero));
        seq1.copy_from_host(&zero, sizeof(zero));
        DeviceBuffer complete0(c0.device(), output_bytes), complete1(c1.device(), output_bytes);
        run_rank(reader, bank, 0, c0, slot0, complete0);
        run_rank(reader, bank, 1, c1, slot1, complete1);
        // Enqueue both peer handshakes before synchronizing either stream.
        enqueue_sum(c0, 0, complete0, complete1, seq0, seq1, sum0);
        enqueue_sum(c1, 1, complete1, complete0, seq1, seq0, sum1);
        c0.synchronize();
        c1.synchronize();
        const std::string prefix(argv[2]);
        write_output(slot0, prefix + ".0");
        write_output(slot1, prefix + ".1");
        check_complete(sum1, sum0, slot0, slot1, 0);
        check_complete(sum0, sum1, slot1, slot0, 1);
        write_output(sum0, prefix + ".complete.sum.0");
        write_output(sum1, prefix + ".complete.sum.1");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
