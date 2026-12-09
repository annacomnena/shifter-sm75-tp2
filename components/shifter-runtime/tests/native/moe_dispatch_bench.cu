#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight_bank.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"
#include "shifter/native/include/shifter_native/ops/moe.h"
#include "shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/launch.h"
#include "shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/workspace.h"
#include "shifter/regions/shared/cuda/moe/routed_swiglu/cuda/dispatch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;
namespace grouped = shifter_native::ops::detail::moe_cuda::groupwise_int;
namespace routed = shifter_native::ops::detail::moe_routed;
namespace ops = shifter_native::ops;

namespace {

constexpr int kHidden = 2048;
constexpr int kIntermediate = 512;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kRounds = 5;
constexpr int kWarmups = 2;
constexpr double kScheduleEquivalenceL2 = 2.0e-3;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

ops::RoutedSwiGLUProfile probe_profile() {
    return {
        ops::SwiGLUProfile{
            kHidden, kIntermediate,
            QType::PQ_INT4_G8_A1S1_BF16,
            QType::PQ_INT5_G8_A1S1_BF16,
            QuantLayout::PquantChannelM128,
            QuantLayout::PquantChannelM128,
            ops::LinearPolicy::AllowA8,
            ops::LinearPolicy::AllowA8},
        kExperts, kTopK};
}

void check_tokens(int tokens) {
    check(tokens == 16 || tokens == 1024,
          "benchmark tokens must be T16 or T1024");
}

int assignments_for(int tokens) {
    check_tokens(tokens);
    return tokens * kTopK;
}

int allocator_job_slots(int tokens, int columns) {
    check(columns == 32 || columns == 64, "unsupported grouped tile");
    return assignments_for(tokens) / columns + kExperts;
}

grouped::GroupedPlan make_grouped_plan(int tokens, int tile_columns) {
    check_tokens(tokens);
    check(tile_columns == 32 || tile_columns == 64 ||
              tile_columns == grouped::kAdaptiveTileColumns,
          "probe tile must be BT32, BT64, or adaptive");
    const auto profile = probe_profile();
    const auto production =
        routed::shape_dispatch(profile).select(profile.ffn, tokens, 0);
    check(production.integer.grouped,
          "production selector must choose grouping");
    auto group = production.integer.group;
    check(group.columns ==
              (tokens < 1024 ? 32 : 64),
          "production plan differs from token boundary");
    check(group.tile_columns == 0,
          "production dispatch must leave the kernel tile unset");
    group.columns =
        tile_columns == grouped::kAdaptiveTileColumns ? 32 : tile_columns;
    group.tile_columns = tile_columns;
    return group;
}

struct StatisticalRoute {
    std::vector<std::int32_t> ids;
    std::vector<float> coefficients;
    std::array<int, kExperts> histogram{};
};

StatisticalRoute make_spread128_route() {
    StatisticalRoute route;
    route.ids.resize(assignments_for(16));
    route.coefficients.resize(assignments_for(16));
    for (int token = 0; token < 16; ++token) {
        for (int route_index = 0; route_index < kTopK; ++route_index) {
            const int assignment = token * kTopK + route_index;
            const int expert = (token * 13 + route_index * 32) & (kExperts - 1);
            route.ids[assignment] = expert;
            route.coefficients[assignment] =
                1.0f / static_cast<float>(1 + route_index + (token & 3));
            ++route.histogram[expert];
        }
    }
    return route;
}

StatisticalRoute make_uniform_route(int tokens, int active_experts) {
    check_tokens(tokens);
    check(active_experts == 8 || active_experts == 64 ||
              active_experts == 256,
          "unsupported uniform expert count");
    StatisticalRoute route;
    route.ids.resize(assignments_for(tokens));
    route.coefficients.resize(assignments_for(tokens));
    for (int assignment = 0;
         assignment < assignments_for(tokens); ++assignment) {
        const int expert = assignment % active_experts;
        route.ids[assignment] = expert;
        route.coefficients[assignment] =
            1.0f / static_cast<float>(
                1 + assignment / kExperts + (assignment & 3));
        ++route.histogram[expert];
    }
    return route;
}

ops::ExpertRoutes route_tensors(
        DeviceBuffer& ids_buffer, DeviceBuffer& coefficient_buffer) {
    return {Tensor(ids_buffer.span(), DType::I32,
                   {kTopK, int(ids_buffer.size() / sizeof(std::int32_t) / kTopK)}),
            Tensor(coefficient_buffer.span(), DType::FP32,
                   {kTopK, int(coefficient_buffer.size() / sizeof(float) / kTopK)})};
}

StatisticalRoute make_route(int tokens, const std::string& route_case) {
    check_tokens(tokens);
    StatisticalRoute route;
    if (route_case == "auto")
        route = tokens == 16 ? make_spread128_route()
                             : make_uniform_route(tokens, 256);
    else {
        check(tokens == 1024,
              "explicit route cases are supported only at T1024");
        if (route_case == "uniform64")
            route = make_uniform_route(tokens, 64);
        else if (route_case == "hot8")
            route = make_uniform_route(tokens, 8);
        else
            throw std::runtime_error("unsupported benchmark route case");
    }
    for (int token = 0; token < tokens; ++token) {
        std::array<bool, kExperts> selected{};
        for (int route_index = 0; route_index < kTopK; ++route_index) {
            const int assignment = token * kTopK + route_index;
            const int expert = route.ids[assignment];
            check(expert >= 0 && expert < kExperts,
                  "route expert is outside the bank");
            check(!selected[expert],
                  "route contains duplicate experts within a token");
            selected[expert] = true;
        }
    }
    return route;
}

std::uint16_t bf16_word(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>(
        (bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

void fill_nonzero(DeviceBuffer& buffer, std::uint32_t seed) {
    std::vector<std::byte> bytes(buffer.size());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const std::uint32_t word = static_cast<std::uint32_t>(i) + seed;
        std::uint32_t value =
            (word ^ (word >> 7U) ^ (word >> 15U)) & 0xffU;
        if (value == 0) value = 0x5a;
        bytes[i] = static_cast<std::byte>(value);
    }
    buffer.copy_from_host(bytes.data(), bytes.size());
}

std::vector<std::uint16_t> channel_scale_words(
    const WeightGeometry& geometry, int expert_rows, std::uint32_t seed) {
    const int columns = static_cast<int>(geometry.shape.back());
    const int words_per_panel = 128 + columns;
    check(geometry.scale_row_bytes / sizeof(std::uint16_t) ==
              std::size_t(words_per_panel),
          "channel scale row width differs from its K domain");
    check(expert_rows % 128 == 0,
          "channel expert rows must form complete scale panels");
    const int panels_per_expert = expert_rows / 128;
    check(geometry.scale_bytes / sizeof(std::uint16_t) ==
              std::size_t(kExperts) * panels_per_expert * words_per_panel,
          "channel scale geometry does not cover all experts");

    std::vector<std::uint16_t> words(geometry.scale_bytes /
                                     sizeof(std::uint16_t));
    for (int expert = 0; expert < kExperts; ++expert) {
        for (int panel = 0; panel < panels_per_expert; ++panel) {
            const int base =
                (expert * panels_per_expert + panel) * words_per_panel;
            for (int row = 0; row < 128; ++row) {
                const float value = 0.001953125f * static_cast<float>(
                    9 + ((expert * 7 + panel * 3 + row +
                          static_cast<int>(seed)) % 23));
                words[base + row] = bf16_word(value);
            }
            for (int column = 0; column < columns; ++column) {
                const float value = 0.001953125f * static_cast<float>(
                    5 + ((expert * 11 + column * 3 +
                          static_cast<int>(seed)) % 13));
                words[base + 128 + column] = bf16_word(value);
            }
        }
        const int first_input_scale =
            expert * panels_per_expert * words_per_panel + 128;
        for (int panel = 1; panel < panels_per_expert; ++panel) {
            const int panel_input_scale =
                (expert * panels_per_expert + panel) * words_per_panel + 128;
            check(std::equal(
                      words.begin() + first_input_scale,
                      words.begin() + first_input_scale + columns,
                      words.begin() + panel_input_scale),
                  "input channel scales differ across output panels");
        }
    }
    return words;
}

void fill_channel_scales(DeviceBuffer& buffer, const WeightGeometry& geometry,
                         int expert_rows, std::uint32_t seed) {
    const auto words = channel_scale_words(geometry, expert_rows, seed);
    buffer.copy_from_host(words.data(),
                          words.size() * sizeof(std::uint16_t),
                          geometry.scale_offset);
}

struct OwnedBank {
    WeightGeometry gate_up_geometry;
    WeightGeometry down_geometry;
    DeviceBuffer gate_up_buffer;
    DeviceBuffer down_buffer;
    WeightParent gate_up_parent;
    WeightParent down_parent;
    ExpertBankDeviceView view;
    std::size_t payload_bytes = 0;
    std::size_t expert_plane_bytes = 0;
};

OwnedBank make_full_bank(const DeviceContext& context) {
    const auto device = context.device();
    const auto gate_shape = std::array<std::uint64_t, 2>{
        std::uint64_t(kExperts) * 2 * kIntermediate, kHidden};
    const auto down_shape = std::array<std::uint64_t, 2>{
        std::uint64_t(kExperts) * kHidden, kIntermediate};
    const auto gate_geometry = weight_geometry(
        QType::PQ_INT4_G8_A1S1_BF16, QuantLayout::PquantChannelM128,
        gate_shape);
    const auto down_geometry = weight_geometry(
        QType::PQ_INT5_G8_A1S1_BF16, QuantLayout::PquantChannelM128,
        down_shape);
    DeviceBuffer gate_buffer(device, gate_geometry.bytes);
    DeviceBuffer down_buffer(device, down_geometry.bytes);
    fill_nonzero(gate_buffer, 0x41u);
    fill_nonzero(down_buffer, 0x95u);
    fill_channel_scales(gate_buffer, gate_geometry, 2 * kIntermediate, 17u);
    fill_channel_scales(down_buffer, down_geometry, kHidden, 29u);
    context.synchronize();

    WeightParent gate_parent{gate_geometry, device,
                             static_cast<const std::byte*>(gate_buffer.data()), {}};
    WeightParent down_parent{down_geometry, device,
                             static_cast<const std::byte*>(down_buffer.data()), {}};
    const auto gate_layout = describe_weight_bank(
        gate_geometry, {0, kExperts, 2 * kIntermediate, 2 * kIntermediate});
    const auto down_layout = describe_weight_bank(
        down_geometry, {0, kExperts, kHidden, kHidden});
    const auto view = device_expert_bank(
        bind_weight_bank(gate_parent, gate_layout),
        bind_weight_bank(down_parent, down_layout));
    const std::size_t expert_plane_bytes =
        gate_layout.codes.expert_bytes + gate_layout.high.expert_bytes +
        gate_layout.scales.expert_bytes + down_layout.codes.expert_bytes +
        down_layout.high.expert_bytes + down_layout.scales.expert_bytes;
    return OwnedBank{gate_geometry,
                     down_geometry,
                     std::move(gate_buffer),
                     std::move(down_buffer),
                     gate_parent,
                     down_parent,
                     view,
                     gate_geometry.bytes + down_geometry.bytes,
                     expert_plane_bytes};
}

std::size_t grouping_layout_bytes(int tokens, int tile_columns) {
    WorkspaceLayoutBuilder layout;
    (void)grouped::allocate_grouping(layout, tokens, tile_columns);
    return layout.peak_bytes(1);
}

std::size_t grouped_plan_layout_bytes(int tokens,
                                      const grouped::GroupedPlan& plan) {
    WorkspaceLayoutBuilder layout;
    (void)grouped::allocate_grouped(layout, tokens, plan, false, true);
    return layout.peak_bytes(1);
}

struct Timing {
    std::vector<float> gpu_ms;
    std::vector<double> wall_ms;
};

struct PathResult {
    std::vector<float> values;
    std::size_t workspace_capacity = 0;
    std::size_t workspace_peak = 0;
    std::array<int, kExperts> scan_histogram{};
    int jobs = 0;
    int active_jobs = 0;
    std::vector<int> job_widths;
    int active_experts = 0;
    int selected_columns = 0;
    std::ptrdiff_t checksum = 0;
};

class ManualPath {
public:
    ManualPath(const DeviceContext& context,
               const ops::RoutedSwiGLUProfile& profile,
               const ops::CudaSwiGLUExperts& experts,
               DeviceBuffer& input_buffer,
               const ops::ExpertRoutes& routes,
               DeviceBuffer& output_buffer,
               int tokens,
               int tile_columns)
        : plan_(make_grouped_plan(tokens, tile_columns)),
          scratch_(context.device(), grouped_plan_layout_bytes(tokens, plan_)),
          arena_(scratch_.span()),
          input_(input_buffer.span(), DType::BF16, {kHidden, tokens}),
          output_(output_buffer.span(), DType::FP32, {kHidden, tokens}),
          routes_(routes),
          output_owner_(&output_buffer),
          execution_(context.execution_view()),
          profile_(profile),
          experts_(experts),
          tokens_(tokens),
          workspace_capacity_(scratch_.size()) {
        check_tokens(tokens);
        check(plan_.columns ==
                  (tile_columns == grouped::kAdaptiveTileColumns ? 32
                                                                : tile_columns),
              "scan/allocator columns differ from reservation");
        check(plan_.tile_columns == tile_columns,
              "kernel product tile differs from tile");
    }

    void launch() {
        arena_.reset();
        arena_.reset_peak();
        auto scope = arena_.scope();
        auto storage =
            grouped::allocate_grouped(arena_, tokens_, plan_, false, true);
        const auto all = ops::ExpertSubset{ops::ExpertSubsetKind::All, {}};
        grouped::launch_group_count(routes_, all, storage.groups, execution_);
        grouped::launch_group_scan(routes_, plan_, storage.groups, execution_);
        grouped::launch_group_index(routes_, storage.groups, execution_);
        grouped::launch_grouped_swiglu(
            input_, profile_, experts_, routes_, nullptr,
            ops::MoeEpilogue::Write, output_, plan_, storage, execution_);
        CUDA_CHECK(cudaGetLastError());
    }

    PathResult finish(const StatisticalRoute& route,
                      const DeviceContext& context) {
        PathResult result;
        result.workspace_capacity = workspace_capacity_;
        result.workspace_peak = arena_.peak_used();
        check(result.workspace_peak <= result.workspace_capacity,
              "arena peak exceeds grouped dry-run layout");
        result.values.resize(std::size_t(kHidden) * tokens_);
        output_owner_->copy_to_host(result.values.data(),
                                    result.values.size() * sizeof(float));
        check(std::all_of(result.values.begin(), result.values.end(),
                          [](float value) { return std::isfinite(value); }),
              "manual grouped path produced a non-finite output");

        DeviceBuffer grouping_scratch(
            context.device(),
            grouping_layout_bytes(tokens_, plan_.columns));
        MemoryArena grouping_arena(grouping_scratch.span());
        auto grouping =
            grouped::allocate_grouping(grouping_arena, tokens_, plan_.columns);
        const auto all = ops::ExpertSubset{ops::ExpertSubsetKind::All, {}};
        grouped::launch_group_count(routes_, all, grouping, execution_);
        grouped::launch_group_scan(routes_, plan_, grouping, execution_);
        grouped::launch_group_index(routes_, grouping, execution_);
        context.synchronize();

        const auto slots = allocator_job_slots(tokens_, plan_.columns);
        std::vector<int> offsets(kExperts + 1);
        std::vector<int> job_experts(slots);
        std::vector<int> job_columns(slots);
        grouped::GroupedInfo info{};
        CUDA_CHECK(cudaMemcpy(offsets.data(), grouping.offsets,
                             offsets.size() * sizeof(int),
                             cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(job_experts.data(), grouping.job_experts,
                             job_experts.size() * sizeof(int),
                             cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(job_columns.data(), grouping.job_columns,
                             job_columns.size() * sizeof(int),
                             cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&info, grouping.info, sizeof(info),
                             cudaMemcpyDeviceToHost));
        check(info.jobs <= slots,
              "scan metadata exceeds allocator capacity");
        check(info.selected_columns == 32 || info.selected_columns == 64,
              "scan selected an unsupported tile");
        for (int expert = 0; expert < kExperts; ++expert) {
            const int count = offsets[expert + 1] - offsets[expert];
            result.scan_histogram[expert] = count;
            if (count) ++result.active_experts;
        }
        check(result.scan_histogram == route.histogram,
              "scan histogram differs from generated route");
        int expected_jobs = 0;
        std::vector<std::pair<int, int>> expected_map;
        for (int count : result.scan_histogram) {
            expected_jobs +=
                (count + info.selected_columns - 1) /
                info.selected_columns;
        }
        for (int expert = 0; expert < kExperts; ++expert) {
            const int count = result.scan_histogram[expert];
            for (int start = 0; start < count;
                 start += info.selected_columns) {
                expected_map.emplace_back(expert, start);
            }
        }
        const int assignments = assignments_for(tokens_);
        check(std::accumulate(result.scan_histogram.begin(),
                              result.scan_histogram.end(), 0) == assignments,
              "scan histogram sum differs from assignments");
        check(info.jobs == expected_jobs,
              "scan jobs do not match histogram and tile");
        std::vector<std::pair<int, int>> actual_map;
        actual_map.reserve(info.jobs);
        for (int job = 0; job < info.jobs; ++job) {
            const int expert = job_experts[job];
            check(expert >= 0 && expert < kExperts,
                  "scan job expert is outside the bank");
            const int start = job_columns[job];
            const int count = result.scan_histogram[expert];
            check(start >= 0 && start % info.selected_columns == 0 &&
                      start < count,
                  "scan job starts outside its expert");
            const int width =
                std::min(info.selected_columns, count - start);
            if (width > 0) {
                ++result.active_jobs;
                result.job_widths.push_back(width);
                actual_map.emplace_back(expert, start);
            }
        }
        std::sort(actual_map.begin(), actual_map.end());
        std::sort(expected_map.begin(), expected_map.end());
        check(actual_map == expected_map,
              "scan job maps are missing or duplicate expert starts");
        result.jobs = info.jobs;
        result.selected_columns = info.selected_columns;
        result.checksum = std::accumulate(
            result.values.begin(), result.values.end(), std::ptrdiff_t{0},
            [](std::ptrdiff_t sum, float value) {
                return sum + static_cast<std::ptrdiff_t>(
                                 std::llround(double(value) * 1024.0));
            });
        return result;
    }

private:
    grouped::GroupedPlan plan_;
    DeviceBuffer scratch_;
    MemoryArena arena_;
    Tensor input_;
    Tensor output_;
    ops::ExpertRoutes routes_;
    DeviceBuffer* output_owner_;
    CudaExecutionView execution_;
    const ops::RoutedSwiGLUProfile& profile_;
    const ops::CudaSwiGLUExperts& experts_;
    int tokens_;
    std::size_t workspace_capacity_;
};

double relative_l2(const std::vector<float>& actual,
                   const std::vector<float>& reference) {
    check(actual.size() == reference.size(), "output shape mismatch");
    double error = 0.0;
    double norm = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(std::isfinite(actual[i]) && std::isfinite(reference[i]),
              "relative L2 input is not finite");
        const double delta = double(actual[i]) - double(reference[i]);
        error += delta * delta;
        norm += double(reference[i]) * double(reference[i]);
    }
    if (norm == 0.0) return error == 0.0 ? 0.0 : INFINITY;
    return std::sqrt(error / norm);
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

double median_of_ints(std::vector<int> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void sample(ManualPath& path, const DeviceContext& context,
            CudaEventTimer& timer, Timing& timing) {
    const auto wall_start = std::chrono::steady_clock::now();
    timer.start();
    path.launch();
    timer.record_stop();
    context.synchronize();
    timing.gpu_ms.push_back(timer.elapsed_ms());
    timing.wall_ms.push_back(
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wall_start).count());
}

py::dict timing_dict(const Timing& timing, int warmups, int rounds) {
    py::dict out;
    out["gpu_ms"] = timing.gpu_ms;
    out["wall_ms"] = timing.wall_ms;
    out["gpu_min_ms"] =
        *std::min_element(timing.gpu_ms.begin(), timing.gpu_ms.end());
    out["gpu_median_ms"] = median(
        std::vector<double>(timing.gpu_ms.begin(), timing.gpu_ms.end()));
    out["wall_median_ms"] = median(timing.wall_ms);
    out["warmups"] = warmups;
    out["measured_rounds"] = rounds;
    return out;
}

py::dict layout_contract(int tokens) {
    check_tokens(tokens);
    const auto profile = probe_profile();
    const auto production =
        routed::shape_dispatch(profile).select(profile.ffn, tokens, 0);
    check(production.integer.grouped,
          "production selector must choose grouping");
    check(production.integer.group.columns ==
              (tokens < 1024 ? 32 : 64),
          "production selector differs from token boundary");
    check(production.integer.group.tile_columns == 0,
          "production selector must leave the kernel tile unset");
    const auto production_query = ops::routed_swiglu_workspace_capacity_bytes(
        profile, ops::ExpertSubsetKind::All, DType::FP32,
        ops::MoeEpilogue::Write, tokens, tokens);

    py::dict result;
    result["tokens"] = tokens;
    result["production_columns"] = production.integer.group.columns;
    result["production_tile_columns"] =
        production.integer.group.tile_columns;
    result["production_query_bytes"] = production_query;
    result["query_scope"] =
        tokens == 16 ? "T16_All_FP32_Write_production_plan_only"
                     : "T1024_All_FP32_Write_production_plan_only";
    for (const int tile : {32, 64}) {
        const auto plan = make_grouped_plan(tokens, tile);
        const auto builder = grouped_plan_layout_bytes(tokens, plan);
        check(tokens == 1024 || builder <= production_query,
              "explicit grouped layout exceeds production query");
        const auto grouping = grouping_layout_bytes(tokens, tile);
        check(grouping <= builder,
              "grouping-only layout exceeds complete grouped layout");
        py::dict item;
        item["builder_bytes"] = builder;
        item["builder_minus_production_query_bytes"] =
            std::ptrdiff_t(builder) - std::ptrdiff_t(production_query);
        item["grouping_bytes"] = grouping;
        item["allocator_job_slots"] =
            allocator_job_slots(tokens, tile);
        result[std::to_string(tile).c_str()] = item;
    }
    result["forced_plan_scratch"] =
        "each tile owns scratch sized by its complete grouped plan";
    result["scale_contract"] = "input K scales uniform across each expert's output panels";
    return result;
}

py::dict benchmark(int device_index, int tokens, int rounds, int warmups,
                   const std::string& route_case) {
    check_tokens(tokens);
    check(rounds >= 2 && rounds <= 64,
          "measured rounds must be within [2, 64]");
    check(warmups >= 0, "warmups must be nonnegative");
    const auto route = make_route(tokens, route_case);
    const int assignments = assignments_for(tokens);
    const int active = int(std::count_if(
        route.histogram.begin(), route.histogram.end(),
        [](int count) { return count > 0; }));
    const int maximum =
        *std::max_element(route.histogram.begin(), route.histogram.end());
    check(std::accumulate(route.histogram.begin(), route.histogram.end(), 0) ==
              assignments,
          "route histogram sum differs from assignments");
    if (tokens == 16) {
        check(active == 128 && maximum == 1,
              "spread128 route must touch 128 experts exactly once");
    } else if (route_case == "auto") {
        check(active == kExperts && maximum == 32,
              "uniform256 route must assign 32 routes to each expert");
    } else if (route_case == "uniform64") {
        check(active == 64 && maximum == 128,
              "uniform64 route must assign 128 routes to each expert");
    } else {
        check(active == 8 && maximum == 1024,
              "hot8 route must assign 1024 routes to each expert");
    }

    DeviceContext context(device_index);
    context.bind_to_current_thread();
    const auto bank = make_full_bank(context);
    const auto profile = probe_profile();
    const auto experts = ops::CudaSwiGLUExperts{bank.view, {}};
    std::vector<std::uint16_t> input_words(kHidden * tokens);
    for (std::size_t i = 0; i < input_words.size(); ++i) {
        const float value =
            (static_cast<float>((i * 37U + 11U) % 101U) - 50.0f) / 79.0f;
        input_words[i] = bf16_word(value);
    }
    DeviceBuffer input(context.device(),
                       input_words.size() * sizeof(std::uint16_t));
    DeviceBuffer ids(context.device(),
                     route.ids.size() * sizeof(std::int32_t));
    DeviceBuffer coefficients(context.device(),
                              route.coefficients.size() * sizeof(float));
    DeviceBuffer output32(context.device(),
                          std::size_t(kHidden) * tokens * sizeof(float));
    DeviceBuffer output64(context.device(),
                          std::size_t(kHidden) * tokens * sizeof(float));
    input.copy_from_host(input_words.data(), input.size());
    ids.copy_from_host(route.ids.data(), ids.size());
    coefficients.copy_from_host(route.coefficients.data(), coefficients.size());
    context.synchronize();

    const auto routes = route_tensors(ids, coefficients);
    ManualPath bt32(context, profile, experts, input, routes, output32,
                    tokens, 32);
    ManualPath bt64(context, profile, experts, input, routes, output64,
                    tokens, 64);
    for (int i = 0; i < warmups; ++i) {
        bt32.launch();
        bt64.launch();
    }
    context.synchronize();

    CudaEventTimer timer(context);
    Timing timing32;
    Timing timing64;
    std::vector<std::string> pair_order;
    for (int pair = 0; pair < rounds; ++pair) {
        if (pair & 1) {
            sample(bt64, context, timer, timing64);
            sample(bt32, context, timer, timing32);
            pair_order.push_back("BT64_BT32");
        } else {
            sample(bt32, context, timer, timing32);
            sample(bt64, context, timer, timing64);
            pair_order.push_back("BT32_BT64");
        }
    }
    const auto bt32_result = bt32.finish(route, context);
    const auto bt64_result = bt64.finish(route, context);
    const double l2 = relative_l2(bt64_result.values, bt32_result.values);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < bt32_result.values.size(); ++i) {
        max_abs = std::max(
            max_abs,
            std::fabs(double(bt64_result.values[i]) -
                      double(bt32_result.values[i])));
    }
    check(l2 <= kScheduleEquivalenceL2,
          "BT32/BT64 schedule-equivalence threshold exceeded");

    py::dict result;
    result["schema"] = "shifter.moe_dispatch_bench.v1";
    result["route_case"] = route_case;
    result["case"] = route_case == "auto"
                         ? (tokens == 16 ? "T16_8topk_spread128_All"
                                         : "T1024_8topk_uniform256_All")
                         : "T1024_8topk_" + route_case + "_All";
    result["entry"] = "production_grouped_chain_manual";
    result["excluded"] = "router_selection_and_shared_expert";
    result["format"] = "W4GU_A8_W5Down_A8";
    result["bank"] = "synthetic_affine_all_experts";
    result["coverage"] = "All_subset_only_no_EP_index_or_absent_expert";
    result["experts"] = kExperts;
    result["top_k"] = kTopK;
    result["tokens"] = tokens;
    result["selected_assignments"] = assignments;
    result["active_experts"] = active;
    result["allocated_expert_capacity"] = kExperts;
    result["max_assignments_per_expert"] = maximum;
    result["route_histogram"] = route.histogram;
    result["full_payload_bytes"] = bank.payload_bytes;
    result["expert_payload_bytes"] = bank.expert_plane_bytes;
    result["unique_routed_payload_bytes"] =
        bank.expert_plane_bytes * static_cast<std::size_t>(active);
    result["unique_routed_payload_bytes_scope"] =
        "selected_distinct_plane_lower_bound_not_observed_traffic";
    result["relative_l2"] = l2;
    result["max_abs"] = max_abs;
    result["schedule_equivalence_limit"] = kScheduleEquivalenceL2;
    result["semantic_scope"] =
        "BT32_BT64_relative_schedule_equivalence_only";
    result["bt32_checksum"] = py::int_(bt32_result.checksum);
    result["bt64_checksum"] = py::int_(bt64_result.checksum);
    result["bt32"] = timing_dict(timing32, warmups, rounds);
    result["bt64"] = timing_dict(timing64, warmups, rounds);
    result["pair_order"] = pair_order;
    result["timing_note"] =
        "CUDA events bracket each complete manual grouped launch sequence; "
        "AB/BA paired, warmups/setup/upload excluded, wall time separate";
    result["layout_contract"] = layout_contract(tokens);

    for (const int tile : {32, 64}) {
        const std::string key = std::to_string(tile);
        const auto& path =
            tile == 32 ? bt32_result : bt64_result;
        const auto jobs = path.jobs;
        const auto allocator = allocator_job_slots(tokens, tile);
        py::dict stats = timing_dict(
            tile == 32 ? timing32 : timing64, warmups, rounds);
        stats["scan_jobs"] = jobs;
        stats["packed_slots"] = jobs;
        stats["allocator_job_slots"] = allocator;
        stats["allocator_job_slot_utilization"] =
            double(jobs) / double(allocator);
        const int padded = std::accumulate(
            path.job_widths.begin(), path.job_widths.end(), 0,
            [tile](int sum, int width) {
                return sum + (width + tile - 1) / tile * tile;
            });
        stats["padded_compute_slots"] = padded;
        stats["padding_utilization"] =
            double(assignments) / double(padded);
        stats["active_jobs"] = path.active_jobs;
        const auto minmax = std::minmax_element(
            path.job_widths.begin(), path.job_widths.end());
        stats["job_min"] = *minmax.first;
        stats["job_median"] = median_of_ints(path.job_widths);
        stats["job_max"] = *minmax.second;
        stats["workspace_capacity_bytes"] = path.workspace_capacity;
        stats["workspace_peak_bytes"] = path.workspace_peak;
        result[("bt" + key).c_str()] = stats;
    }
    return result;
}

py::dict benchmark_adaptive(int device_index, int tokens, int rounds,
                            int warmups, const std::string& route_case) {
    check_tokens(tokens);
    check(rounds >= 2 && rounds <= 64,
          "measured rounds must be within [2, 64]");
    check(warmups >= 0, "warmups must be nonnegative");
    const auto route = make_route(tokens, route_case);
    const int expected_columns =
        tokens == 16 || route_case == "auto" ? 32 : 64;

    DeviceContext context(device_index);
    context.bind_to_current_thread();
    const auto bank = make_full_bank(context);
    const auto profile = probe_profile();
    const auto experts = ops::CudaSwiGLUExperts{bank.view, {}};
    std::vector<std::uint16_t> input_words(kHidden * tokens);
    for (std::size_t i = 0; i < input_words.size(); ++i) {
        const float value =
            (static_cast<float>((i * 37U + 11U) % 101U) - 50.0f) / 79.0f;
        input_words[i] = bf16_word(value);
    }
    DeviceBuffer input(context.device(),
                       input_words.size() * sizeof(std::uint16_t));
    DeviceBuffer ids(context.device(),
                     route.ids.size() * sizeof(std::int32_t));
    DeviceBuffer coefficients(context.device(),
                              route.coefficients.size() * sizeof(float));
    DeviceBuffer output_fixed(context.device(),
                              std::size_t(kHidden) * tokens * sizeof(float));
    DeviceBuffer output_adaptive(
        context.device(), std::size_t(kHidden) * tokens * sizeof(float));
    input.copy_from_host(input_words.data(), input.size());
    ids.copy_from_host(route.ids.data(), ids.size());
    coefficients.copy_from_host(route.coefficients.data(), coefficients.size());
    context.synchronize();

    const auto routes = route_tensors(ids, coefficients);
    ManualPath fixed(context, profile, experts, input, routes, output_fixed,
                     tokens, expected_columns);
    ManualPath adaptive(context, profile, experts, input, routes,
                        output_adaptive, tokens,
                        grouped::kAdaptiveTileColumns);
    for (int i = 0; i < warmups; ++i) {
        fixed.launch();
        adaptive.launch();
    }
    context.synchronize();

    CudaEventTimer timer(context);
    Timing timing_fixed;
    Timing timing_adaptive;
    std::vector<std::string> pair_order;
    for (int round = 0; round < rounds; ++round) {
        const std::array<int, 2> pair =
            round % 2 == 0 ? std::array<int, 2>{0, 1}
                           : std::array<int, 2>{1, 0};
        const auto launch = [&](int path) {
            if (path == 0)
                sample(fixed, context, timer, timing_fixed);
            else
                sample(adaptive, context, timer, timing_adaptive);
        };
        launch(pair[0]);
        launch(pair[1]);
        pair_order.push_back(pair[0] == 0
                                 ? "FIXED_ADAPTIVE"
                                 : "ADAPTIVE_FIXED");
    }
    const auto fixed_result = fixed.finish(route, context);
    const auto adaptive_result = adaptive.finish(route, context);
    check(fixed_result.selected_columns == expected_columns,
          "fixed scan selected the wrong tile");
    check(adaptive_result.selected_columns == expected_columns,
          "adaptive selector chose the wrong tile");
    const auto adaptive_reservation =
        grouped_plan_layout_bytes(tokens, make_grouped_plan(
                                             tokens, grouped::kAdaptiveTileColumns));
    check(adaptive_result.workspace_capacity == adaptive_reservation,
          "adaptive workspace differs from its BT32 reservation");
    check(adaptive_result.workspace_capacity >= fixed_result.workspace_capacity,
          "adaptive reserved less scratch than the selected fixed tile");
    const double l2 =
        relative_l2(adaptive_result.values, fixed_result.values);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < fixed_result.values.size(); ++i) {
        max_abs = std::max(
            max_abs,
            std::fabs(double(adaptive_result.values[i]) -
                      double(fixed_result.values[i])));
    }
    check(l2 <= kScheduleEquivalenceL2,
          "fixed/adaptive schedule-equivalence threshold exceeded");

    py::dict result;
    result["schema"] = "shifter.moe_dispatch_bench.adaptive.v1";
    result["route_case"] = route_case;
    result["case"] = route_case == "auto"
                         ? (tokens == 16 ? "T16_8topk_spread128_All"
                                         : "T1024_8topk_uniform256_All")
                         : "T1024_8topk_" + route_case + "_All";
    result["entry"] = "production_grouped_chain_manual_adaptive_probe";
    result["excluded"] = "router_selection_and_shared_expert";
    result["format"] = "W4GU_A8_W5Down_A8";
    result["bank"] = "synthetic_affine_all_experts";
    result["coverage"] = "All_subset_only_no_EP_index_or_absent_expert";
    result["experts"] = kExperts;
    result["top_k"] = kTopK;
    result["tokens"] = tokens;
    result["selected_assignments"] = assignments_for(tokens);
    result["route_histogram"] = route.histogram;
    result["selected_columns"] = adaptive_result.selected_columns;
    result["expected_columns"] = expected_columns;
    result["relative_l2"] = l2;
    result["max_abs"] = max_abs;
    result["schedule_equivalence_limit"] = kScheduleEquivalenceL2;
    result["semantic_scope"] =
        "adaptive_tile_to_fixed_relative_schedule_equivalence_only";
    result["fixed_checksum"] = py::int_(fixed_result.checksum);
    result["adaptive_checksum"] = py::int_(adaptive_result.checksum);

    for (const auto& item :
         std::array<std::pair<const char*, const PathResult*>, 2>{
             {{"fixed", &fixed_result}, {"adaptive", &adaptive_result}}}) {
        const auto& path = *item.second;
        const auto tile = path.selected_columns;
        py::dict stats = timing_dict(
            std::string(item.first) == "fixed" ? timing_fixed : timing_adaptive,
            warmups, rounds);
        stats["scan_jobs"] = path.jobs;
        stats["packed_slots"] = path.jobs;
        stats["allocator_job_slots"] =
            allocator_job_slots(
                tokens, std::string(item.first) == "fixed"
                            ? path.selected_columns
                            : 32);
        stats["active_jobs"] = path.active_jobs;
        const auto padded = std::accumulate(
            path.job_widths.begin(), path.job_widths.end(), 0,
            [tile](int sum, int width) {
                return sum + (width + tile - 1) / tile * tile;
            });
        stats["padded_compute_slots"] = padded;
        stats["padding_utilization"] =
            double(assignments_for(tokens)) / double(padded);
        const auto minmax =
            std::minmax_element(path.job_widths.begin(), path.job_widths.end());
        stats["job_min"] = *minmax.first;
        stats["job_median"] = median_of_ints(path.job_widths);
        stats["job_max"] = *minmax.second;
        stats["workspace_capacity_bytes"] = path.workspace_capacity;
        stats["workspace_peak_bytes"] = path.workspace_peak;
        result[item.first] = stats;
    }
    result["pair_order"] = pair_order;
    result["timing_note"] =
        "CUDA events bracket each complete manual grouped launch sequence; "
        "fixed/adaptive alternated, setup/upload excluded";
    return result;
}

} // namespace

PYBIND11_MODULE(_moe_dispatch_bench, py_module) {
    py_module.def("benchmark", &benchmark,
                  py::arg("device_index") = 0,
                  py::arg("tokens") = 16,
                  py::arg("rounds") = kRounds,
                  py::arg("warmups") = kWarmups,
                  py::arg("route_case") = "auto");
    py_module.def("benchmark_adaptive", &benchmark_adaptive,
                  py::arg("device_index") = 0,
                  py::arg("tokens") = 16,
                  py::arg("rounds") = kRounds,
                  py::arg("warmups") = kWarmups,
                  py::arg("route_case") = "auto");
    py_module.def("layout_contract", &layout_contract,
                  py::arg("tokens") = 16);
}
