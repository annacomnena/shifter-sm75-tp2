// SPDX-License-Identifier: Apache-2.0
#include "shifter/recipes/shared/native/common/parallel_weights.h"
#include "shifter/weights/native/reader.h"

#include <array>
#include <iostream>
#include <stdexcept>

using namespace shifter_native;
using namespace shifter_native::models;

namespace {
constexpr int hidden = 2048, intermediate = 512, experts = 2;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_rank(const artifact::Reader& reader, const moe::BankDescription& bank, int ordinal) {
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
    auto resident = bind_selected_experts(selected, request_ids, parents, device);
    auto subset = resident.at(0).subset();
    const auto uploaded = storage.stats().h2d_bytes;
    constexpr std::size_t expert_bytes = 3201024;
    check(uploaded == expert_bytes, "unexpected expert upload size");
    check(storage.stats().device_object_count == 2, "expected just the local gate/up and down");
    check(subset.kind == ops::ExpertSubsetKind::MaskOnes, "expected indexed EP ownership");
    std::array<std::int32_t, experts> mask{};
    CUDA_CHECK(cudaMemcpy(mask.data(), subset.mask.data, sizeof(mask), cudaMemcpyDeviceToHost));
    check(mask[ordinal] == 1 && mask[1 - ordinal] == 0, "wrong local expert mask");
    std::cout << "GPU " << ordinal << ": " << uploaded << " weight bytes, mask ["
              << mask[0] << ',' << mask[1] << "]\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        artifact::Reader reader(argv[1]);
        const auto gu = reader.find("gate_up"), down = reader.find("down");
        const moe::BankDescription bank{
            {gu, describe_weight_bank(reader.geometry(gu), {0, experts, 2 * intermediate, 2 * intermediate})},
            {down, describe_weight_bank(reader.geometry(down), {0, experts, hidden, hidden})}};
        check_rank(reader, bank, 0);
        check_rank(reader, bank, 1);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
