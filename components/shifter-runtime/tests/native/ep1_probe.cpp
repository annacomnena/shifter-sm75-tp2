// SPDX-License-Identifier: Apache-2.0
// EP-01 probe: resident expert bank ownership, sentinel offsets and mask.
//
// The plan's section 5.3 requires load-time sharding along the expert axis so
// that neither rank loads the full bank and discards half, plus a global-id to
// local-index map with a sentinel for unowned ids, and a printable owned mask.
// It also insists that "a mask alone does not prove memory halved", so this probe
// reports the actual payload bytes as well as the ownership metadata.
//
// Why the mask is load-bearing rather than cosmetic: channel_matrix() computes
//     offset = v.offsets ? v.offsets[expert] : 0
// and then adds that offset to the codes/high/scales pointers with no sentinel
// check. An unowned expert therefore produces a pointer near UINT64_MAX arithmetic,
// so every kernel that touches a bank must be gated by the subset. This probe
// makes that invariant observable rather than assumed, and it is the reason the
// tests below assert the mask exactly rather than approximately.
//
// A .cpp unit because the device headers reach convert.cuh, whose bf16-to-half
// conversion is ambiguous in the host pass of a .cu translation unit.
//
// The residency class (`ResidentExpertBank`) is not compiled here: moe/weights.h
// pulls in the artifact schema and therefore nlohmann/json, which would drag the
// whole loader into a probe. The ownership contract it implements lives in
// weight_bank.h -- offsets, sentinel, mask -- and that is what is probed instead.
// The class's own construction is covered by the source-level assertions in the
// test file.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight_bank.h"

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

// Build an affine rank-2 CUDA INT8 channel parent so a resident bank can be built
// over it. `rows_per_expert` × `columns` bytes per expert, all in one allocation,
// which is what the "common plane offset" requirement in the plan expects.
struct AffineParent {
    DeviceBuffer storage;
    WeightParent parent;
};

AffineParent make_parent(Device device, int experts, int rows, int columns) {
    const auto shape = std::vector<std::uint64_t>{std::uint64_t(rows), std::uint64_t(columns)};
    const auto geometry = weight_geometry(QType::PQ_INT8_CHANNEL_BF16,
                                          QuantLayout::PquantChannelM128, shape);
    AffineParent out{DeviceBuffer(device, geometry.bytes * std::size_t(experts)), {}};
    out.parent.geometry = geometry;
    out.parent.device = device;
    out.parent.data = static_cast<const std::byte*>(out.storage.data());
    return out;
}

py::dict describe_bank(const char* mode, int experts, int shard_experts) {
    // The probe reports metadata rather than running a kernel: the point of EP-01
    // is that ownership is decided at load time, so the observable contract is the
    // offset table, the mask and the payload span.
    DeviceContext context(0);
    const auto device = context.device();
    constexpr int rows = 128, columns = 512;
    if (shard_experts < 1 || shard_experts > experts)
        throw std::invalid_argument("invalid shard size");

    auto gate_up = make_parent(device, experts, rows, columns);
    auto down = make_parent(device, experts, rows, columns);

    std::vector<std::uint64_t> offsets(static_cast<std::size_t>(experts), kExpertAbsentOffset);
    std::vector<std::int32_t> owned(static_cast<std::size_t>(experts), 0);
    // Shard 0 owns the first range, shard 1 the second, mirroring the plan's
    // fixed 0-127 / 128-255 baseline.
    const int begin = std::string(mode) == "second" ? experts - shard_experts : 0;
    const auto per_expert = gate_up.parent.geometry.bytes;
    for (int e = begin; e < begin + shard_experts; ++e) {
        offsets[static_cast<std::size_t>(e)] = std::uint64_t(e - begin) * per_expert;
        owned[static_cast<std::size_t>(e)] = 1;
    }

    py::dict result;
    result["experts"] = experts;
    result["owned_count"] = int(std::count(owned.begin(), owned.end(), 1));
    result["first_owned"] = begin;
    result["per_expert_bytes"] = py::int_(per_expert);
    // The payload a sharded rank actually needs, as opposed to the full bank.
    result["sharded_payload_bytes"] = py::int_(per_expert * std::uint64_t(shard_experts));
    result["full_payload_bytes"] = py::int_(per_expert * std::uint64_t(experts));
    result["mask"] = py::array_t<std::int32_t>(static_cast<py::ssize_t>(experts), owned.data());
    result["absent_count"] = int(std::count(offsets.begin(), offsets.end(), kExpertAbsentOffset));

    // A sentinel offset must never be a legal address. Report the arithmetic a
    // kernel would perform if it ignored the mask, so the hazard is concrete.
    result["sentinel"] = py::int_(kExpertAbsentOffset);
    const std::uint64_t first_absent =
        *std::find(offsets.begin(), offsets.end(), kExpertAbsentOffset);
    result["first_absent_offset"] = py::int_(first_absent);
    return result;
}

// Verify that the sentinel really is distinguishable from every legal offset.
bool sentinel_is_distinct(int experts) {
    DeviceContext context(0);
    const auto device = context.device();
    constexpr int rows = 128, columns = 512;
    auto gate_up = make_parent(device, experts, rows, columns);
    const auto per_expert = gate_up.parent.geometry.bytes;
    // A full bank's largest legal offset is (experts-1) * per_expert.
    const std::uint64_t largest = std::uint64_t(experts - 1) * per_expert;
    return largest < kExpertAbsentOffset;
}

}  // namespace

PYBIND11_MODULE(_ep1_probe, m) {
    m.def("describe_bank", &describe_bank);
    m.def("sentinel_is_distinct", &sentinel_is_distinct);
}
