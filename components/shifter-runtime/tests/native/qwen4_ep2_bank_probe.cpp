// SPDX-License-Identifier: Apache-2.0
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

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_rank(const artifact::Reader& reader, const moe::BankDescription& bank, int ordinal,
                const std::string& output_prefix) {
    DeviceContext context(ordinal);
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
        rc(device, sizeof(coefficients)), y(device, hidden * tokens * sizeof(float));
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
    Tensor output(y.span(), DType::FP32, {hidden, tokens});
    ops::routed_swiglu(Tensor(x.span(), DType::BF16, {hidden, tokens}), profile,
                       {resident.at(0).view(), {}}, routes, subset, epilogue,
                       output, arena, context.execution_view());
    context.synchronize();
    std::vector<float> result(hidden * tokens);
    y.copy_to_host(result.data(), result.size() * sizeof(float));
    for (const auto value : result) check(std::isfinite(value), "non-finite routed output");
    std::ofstream file(output_prefix + "." + std::to_string(ordinal), std::ios::binary);
    file.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(float));
    file.close();
    check(bool(file), "failed to write routed output");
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
        check_rank(reader, bank, 0, argv[2]);
        check_rank(reader, bank, 1, argv[2]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
