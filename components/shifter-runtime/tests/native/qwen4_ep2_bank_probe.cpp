// SPDX-License-Identifier: Apache-2.0
#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/recipes/shared/native/common/parallel_weights.h"
#include "shifter/weights/native/reader.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>

using namespace shifter_native;
using namespace shifter_native::models;

namespace {
constexpr int hidden = 2048, intermediate = 512, experts = 2;
constexpr int global_experts = 256, top_k = 8;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void write_output(const DeviceBuffer& buffer, const std::string& name, int tokens,
                  const char* description) {
    const std::size_t output_bytes = std::size_t(hidden) * tokens * sizeof(float);
    std::vector<float> result(std::size_t(hidden) * tokens);
    buffer.copy_to_host(result.data(), output_bytes);
    for (const auto value : result) check(std::isfinite(value), description);
    std::ofstream file(name, std::ios::binary);
    file.write(reinterpret_cast<const char*>(result.data()), output_bytes);
    file.close();
    check(bool(file), description);
}

struct SharedSelection {
    artifact::MaterializedArtifact storage;
    WeightParent gate_up;
    WeightParent down;
};

SharedSelection load_shared_expert(const artifact::Reader& reader, const moe::BankDescription& bank,
                                   const DeviceContext& context) {
    const auto device = context.device();
    const ExpertWeightPartition part{bank, {WeightId{0}, WeightId{1}, WeightId{2}},
                                     {{0U}, {0, intermediate}}};
    const std::array<artifact::ParameterReference, 3> refs{};
    auto selected = select_weights(reader, refs, {}, std::span(&part, 1), device);
    auto plan = artifact::plan_materialization(reader, selected.requests);
    const auto request_ids = plan.requests;
    std::vector<WeightParent> parents(plan.tensors.size());
    auto storage = artifact::materialize(reader, std::move(plan), context.execution_view());
    for (const auto id : request_ids) parents.at(id.index) = storage.parent(id, device);
    const auto& entry = selected.experts.at(0).entries.at(0);
    return {std::move(storage), parents.at(request_ids.at(entry.gate_up).index),
            parents.at(request_ids.at(entry.down).index)};
}

void run_rank(const artifact::Reader& reader, const moe::BankDescription& bank,
              const artifact::Reader* shared_reader, const moe::BankDescription* shared_bank,
              int ordinal, int tokens, bool allow_a8, const DeviceContext& context,
              DeviceBuffer& slot, DeviceBuffer& shared_ref_slot, DeviceBuffer& complete_slot,
              std::vector<float>* route_coefficients_out,
              std::vector<float>* shared_coefficients_out) {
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
    const auto expected_bytes =
        weight_geometry(bank.gate_up.layout.format, bank.gate_up.layout.layout,
                        std::array<std::uint64_t, 2>{2 * intermediate, hidden}).bytes +
        weight_geometry(bank.down.layout.format, bank.down.layout.layout,
                        std::array<std::uint64_t, 2>{hidden, intermediate}).bytes;
    check(uploaded == expected_bytes, "unexpected expert upload size");
    check(storage.stats().device_object_count == 2, "expected just the local gate/up and down");
    check(subset.kind == ops::ExpertSubsetKind::MaskOnes, "expected indexed EP ownership");
    std::array<std::int32_t, global_experts> mask{};
    CUDA_CHECK(cudaMemcpy(mask.data(), subset.mask.data, sizeof(mask), cudaMemcpyDeviceToHost));
    for (int e = 0; e < global_experts; ++e)
        check(mask[e] == (e == ordinal), "wrong local expert mask");
    std::cout << "GPU " << ordinal << ": " << uploaded << " weight bytes, only ID "
              << ordinal << " resident (tokens=" << tokens << ", a8=" << allow_a8 << ")\n";

    std::vector<std::uint16_t> input(std::size_t(hidden) * tokens);
    constexpr std::uint16_t values[] = {0x3e80, 0xbf00, 0x3f80, 0x0000, 0xbf40};
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = values[(i * 17 + i / 11) % 5];
    std::vector<std::int32_t> route_ids(std::size_t(tokens) * top_k);
    std::vector<float> coefficients(std::size_t(tokens) * top_k);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < top_k; ++j) route_ids[t * top_k + j] = j;
        route_ids[t * top_k] = t % 2;
        route_ids[t * top_k + 1] = 1 - t % 2;
        coefficients[t * top_k] = 0.75f;
        coefficients[t * top_k + 1] = 0.25f;
    }
    DeviceBuffer x(device, input.size() * 2), ri(device, route_ids.size() * sizeof(std::int32_t)),
        rc(device, coefficients.size() * sizeof(float));
    x.copy_from_host(input.data(), input.size() * 2);
    ri.copy_from_host(route_ids.data(), route_ids.size() * sizeof(std::int32_t));
    rc.copy_from_host(coefficients.data(), coefficients.size() * sizeof(float));
    const ops::ExpertRoutes routes{Tensor(ri.span(), DType::I32, {top_k, tokens}),
                                  Tensor(rc.span(), DType::FP32, {top_k, tokens})};
    const auto policy = allow_a8 ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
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

    // Zero router logits select IDs 0..7. Their softmax coefficients and the
    // shared sigmoid gate are read back rather than assumed.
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
    std::optional<SharedSelection> shared_owner;
    const WeightParent* shared_gu_parent = nullptr;
    const WeightParent* shared_dn_parent = nullptr;
    if (shared_reader && shared_bank) {
        shared_owner.emplace(load_shared_expert(*shared_reader, *shared_bank, context));
        shared_gu_parent = &shared_owner->gate_up;
        shared_dn_parent = &shared_owner->down;
    } else {
        const auto& entry = selected.experts.at(0).entries.at(0);
        shared_gu_parent = &parents.at(request_ids.at(entry.gate_up).index);
        shared_dn_parent = &parents.at(request_ids.at(entry.down).index);
    }
    DeviceBuffer zero_down;
    WeightParent shared_down = *shared_dn_parent;
    if (ordinal != 0) {
        zero_down = DeviceBuffer(device, shared_dn_parent->geometry.bytes);
        zero_down.fill(0);
        shared_down.data = static_cast<const std::byte*>(zero_down.data());
    }
    const auto shared_policy = allow_a8 ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
    const ops::SwiGLUWeights shared{
        {matrix(*shared_gu_parent, 2 * intermediate, hidden), shared_policy},
        {matrix(shared_down, hidden, intermediate), shared_policy}};
    const ops::MoeWeights complete_weights{matrix(control, control_rows, hidden),
                                          {resident.at(0).view(), {}}, shared};
    const ops::MoeProfile complete_profile{profile, ops::swiglu_profile(shared)};

    // Compute the standalone shared contribution with beta=0.5 on rank 0.
    if (ordinal == 0) {
        std::vector<float> betas(tokens, 0.5f);
        DeviceBuffer beta_buf(device, betas.size() * sizeof(float));
        beta_buf.copy_from_host(betas.data(), betas.size() * sizeof(float));
        const ops::ScaledSwiGLUTerm shared_term{shared, Tensor(beta_buf.span(), DType::FP32, {tokens})};
        const ops::ExpertSubset none_subset{ops::ExpertSubsetKind::None, {}};
        DeviceBuffer shared_scratch(device, ops::routed_swiglu_workspace_capacity_bytes(
            profile, complete_profile.shared, none_subset.kind, DType::FP32, epilogue, tokens, tokens));
        MemoryArena shared_arena(shared_scratch.span());
        Tensor shared_out(shared_ref_slot.span(), DType::FP32, {hidden, tokens});
        ops::routed_swiglu(Tensor(x.span(), DType::BF16, {hidden, tokens}), profile,
                           {resident.at(0).view(), {}}, routes, none_subset, shared_term, epilogue,
                           shared_out, shared_arena, context.execution_view());
        context.synchronize();
    }

    DeviceBuffer complete_scratch(device, ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
        complete_profile, subset.kind, epilogue, tokens, tokens));
    MemoryArena complete_arena(complete_scratch.span());
    Tensor complete_output(complete_slot.span(), DType::FP32, {hidden, tokens});
    ops::topk_softmax_swiglu_moe(Tensor(x.span(), DType::BF16, {hidden, tokens}), complete_profile,
                                complete_weights, subset, epilogue, complete_output,
                                complete_arena, context.execution_view());

    DeviceBuffer routed_ids(device, route_ids.size() * sizeof(std::int32_t));
    DeviceBuffer routed_coefficients(device, coefficients.size() * sizeof(float));
    DeviceBuffer shared_coefficients(device, tokens * sizeof(float));
    ops::ExpertRoutes routed_result{
        Tensor(routed_ids.span(), DType::I32, {top_k, tokens}),
        Tensor(routed_coefficients.span(), DType::FP32, {top_k, tokens})};
    Tensor shared_result(shared_coefficients.span(), DType::FP32, {tokens});
    const ops::RouteProfile route_profile{hidden, global_experts, top_k};
    DeviceBuffer route_scratch(device, ops::topk_softmax_route_workspace_capacity_bytes(
        route_profile, tokens, tokens));
    MemoryArena route_arena(route_scratch.span());
    ops::topk_softmax_route(Tensor(x.span(), DType::BF16, {hidden, tokens}), route_profile,
                            complete_weights.control, routed_result, shared_result, route_arena,
                            context.execution_view());
    context.synchronize();
    std::vector<std::int32_t> observed_ids(route_ids.size());
    route_coefficients_out->resize(coefficients.size());
    shared_coefficients_out->resize(tokens);
    routed_ids.copy_to_host(observed_ids.data(), observed_ids.size() * sizeof(std::int32_t));
    routed_coefficients.copy_to_host(route_coefficients_out->data(),
                                     route_coefficients_out->size() * sizeof(float));
    shared_coefficients.copy_to_host(shared_coefficients_out->data(),
                                     shared_coefficients_out->size() * sizeof(float));
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < top_k; ++j)
            check(observed_ids[t * top_k + j] == j,
                  "zero router logits selected unexpected expert IDs");
    for (const auto coefficient : *route_coefficients_out)
        check(std::isfinite(coefficient) && coefficient >= 0.0f,
              "non-finite routed coefficient");
    for (const auto coefficient : *shared_coefficients_out)
        check(std::isfinite(coefficient) && coefficient >= 0.0f,
              "non-finite shared coefficient");
}

void check_complete(const DeviceBuffer& reduced_sum, const DeviceBuffer& local_complete,
                    const DeviceBuffer& peer_complete,
                    const DeviceBuffer& local_reference0, const DeviceBuffer& local_reference1,
                    const DeviceBuffer& shared_ref_slot,
                    const std::vector<float>& route_coefficients,
                    const std::vector<float>& shared_coefficients, int ordinal, int tokens,
                    bool allow_a8) {
    const std::size_t output_bytes = std::size_t(hidden) * tokens * sizeof(float);
    std::vector<float> complete(std::size_t(hidden) * tokens),
        peer(std::size_t(hidden) * tokens), shared(std::size_t(hidden) * tokens);
    local_complete.copy_to_host(complete.data(), output_bytes);
    peer_complete.copy_to_host(peer.data(), output_bytes);
    shared_ref_slot.copy_to_host(shared.data(), output_bytes);
    std::vector<float> reduced_bytes(std::size_t(hidden) * tokens);
    reduced_sum.copy_to_host(reduced_bytes.data(), output_bytes);
    double error = 0, magnitude = 0;
    const DeviceBuffer& local_reference = ordinal == 0 ? local_reference0 : local_reference1;
    std::vector<float> routed(std::size_t(hidden) * tokens);
    local_reference.copy_to_host(routed.data(), output_bytes);
    for (int t = 0; t < tokens; ++t) {
        // The local routed reference uses 0.75 at slot 0 and 0.25 at slot 1.
        // The complete router's actual coefficient is read back from the GPU.
        const int local_position = t % 2 == 0 ? ordinal : 1 - ordinal;
        const double local_factor =
            route_coefficients[t * top_k + local_position] /
            (local_position == 0 ? 0.75 : 0.25);
        for (int i = t * hidden; i < (t + 1) * hidden; ++i) {
            const double expected =
                routed[i] * local_factor +
                (ordinal == 0 ? shared[i] * shared_coefficients[t] / 0.5 : 0.0);
            const double delta = complete[i] - expected;
            error += delta * delta;
            magnitude += expected * expected;
        }
    }
    double reduction_delta = 0;
    std::size_t reduction_mismatches = 0;
    for (std::size_t i = 0; i < complete.size(); ++i) {
        check(std::isfinite(reduced_bytes[i]), "non-finite reduced complete MoE output");
        const float fp32_local_sum = complete[i] + peer[i];
        reduction_mismatches += fp32_local_sum != reduced_bytes[i];
        reduction_delta = std::max(
            reduction_delta,
            std::fabs(double(reduced_bytes[i]) - (double(complete[i]) + double(peer[i]))));
    }
    std::cout << "GPU " << ordinal << ": reduced sum maxabs " << reduction_delta
              << " local first " << complete[0] << " peer first " << peer[0]
              << " sum first " << reduced_bytes[0] << '\n';
    check(reduction_mismatches == 0, "reduced complete MoE differs from local FP32 sum");
    const double rel = std::sqrt(error / magnitude);
    const double tol = allow_a8 ? 2e-2 : 1e-5;
    check(magnitude > 0 && rel < tol,
          "complete MoE FP32 sum differs from routed + shared reference");
    std::cout << "GPU " << ordinal << ": complete MoE FP32 sum relative L2 " << rel << '\n';
}

void enqueue_sum(const DeviceContext& context, int rank, int tokens, DeviceBuffer& local,
                 DeviceBuffer& peer, DeviceBuffer& seq, DeviceBuffer& peer_seq,
                 DeviceBuffer& result) {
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
    if (argc < 3) {
        std::cerr << "usage: qwen4_ep2_bank_probe BANK OUTPUT_PREFIX [--tokens N] [--a8] [--shared W8_BANK]\n";
        return 2;
    }
    const std::string bank_path = argv[1];
    const std::string prefix = argv[2];
    int tokens = 33;
    bool allow_a8 = false;
    bool skip_p2p = false;
    std::string shared_path;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--a8") allow_a8 = true;
        else if (arg == "--no-p2p") skip_p2p = true;
        else if (arg == "--tokens" && i + 1 < argc) tokens = std::stoi(argv[++i]);
        else if (arg == "--shared" && i + 1 < argc) shared_path = argv[++i];
        else {
            std::cerr << "unknown argument: " << arg << '\n';
            return 2;
        }
    }
    try {
        const std::size_t output_bytes = std::size_t(hidden) * tokens * sizeof(float);
        artifact::Reader reader(bank_path);
        const auto gu = reader.find("gate_up"), down = reader.find("down");
        const moe::BankDescription bank{
            {gu, describe_weight_bank(reader.geometry(gu), {0, experts, 2 * intermediate, 2 * intermediate})},
            {down, describe_weight_bank(reader.geometry(down), {0, experts, hidden, hidden})}};
        std::unique_ptr<artifact::Reader> shared_reader;
        std::optional<moe::BankDescription> shared_bank;
        if (!shared_path.empty()) {
            shared_reader = std::make_unique<artifact::Reader>(shared_path);
            const auto sgu = shared_reader->find("gate_up"), sdn = shared_reader->find("down");
            shared_bank.emplace(moe::BankDescription{
                {sgu, describe_weight_bank(shared_reader->geometry(sgu), {0, experts, 2 * intermediate, 2 * intermediate})},
                {sdn, describe_weight_bank(shared_reader->geometry(sdn), {0, experts, hidden, hidden})}});
        }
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
        DeviceBuffer shared_ref0(c0.device(), output_bytes);
        DeviceBuffer seq0(c0.device(), sizeof(unsigned long long)), seq1(c1.device(), sizeof(unsigned long long));
        DeviceBuffer sum0(c0.device(), output_bytes), sum1(c1.device(), output_bytes);
        const unsigned long long zero = 0;
        seq0.copy_from_host(&zero, sizeof(zero));
        seq1.copy_from_host(&zero, sizeof(zero));
        DeviceBuffer complete0(c0.device(), output_bytes), complete1(c1.device(), output_bytes);
        std::vector<float> route_coefficients0, route_coefficients1;
        std::vector<float> shared_coefficients0, shared_coefficients1;
        run_rank(reader, bank, shared_reader.get(), shared_bank ? &*shared_bank : nullptr,
                 0, tokens, allow_a8, c0, slot0, shared_ref0, complete0,
                 &route_coefficients0, &shared_coefficients0);
        run_rank(reader, bank, shared_reader.get(), shared_bank ? &*shared_bank : nullptr,
                 1, tokens, allow_a8, c1, slot1, shared_ref0, complete1,
                 &route_coefficients1, &shared_coefficients1);
        write_output(slot0, prefix + ".0", tokens, "non-finite or unwritable routed output");
        write_output(slot1, prefix + ".1", tokens, "non-finite or unwritable routed output");
        write_output(complete0, prefix + ".complete.0", tokens,
                     "non-finite or unwritable complete output");
        write_output(complete1, prefix + ".complete.1", tokens,
                     "non-finite or unwritable complete output");
        if (!skip_p2p) {
            // Enqueue both peer handshakes before synchronizing either stream.
            enqueue_sum(c0, 0, tokens, complete0, complete1, seq0, seq1, sum0);
            enqueue_sum(c1, 1, tokens, complete1, complete0, seq1, seq0, sum1);
            c0.synchronize();
            c1.synchronize();
            write_output(sum0, prefix + ".complete.sum.0", tokens,
                         "non-finite or unwritable complete sum");
            write_output(sum1, prefix + ".complete.sum.1", tokens,
                         "non-finite or unwritable complete sum");
            check_complete(sum0, complete0, complete1, slot0, slot1, shared_ref0,
                           route_coefficients0, shared_coefficients0, 0, tokens, allow_a8);
            check_complete(sum1, complete1, complete0, slot0, slot1, shared_ref0,
                           route_coefficients1, shared_coefficients1, 1, tokens, allow_a8);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
