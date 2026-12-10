// SPDX-License-Identifier: Apache-2.0
// Thin Python integration for the independently compiled native recipe.
#include "shifter/recipes/shifter/qwen3_5/cuda.h"
#include "shifter/weights/native/sq_repack.h"
#include "shifter/native/include/shifter_native/types.h"
#include "shifter/recipes/types/cuda/device_compatibility.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using shifter::recipes::qwen35::PreparedRecipe;
using shifter::recipes::qwen35::RecipeOptions;
using shifter::recipes::qwen35::Scores;

static py::tuple python_scores(Scores result) {
    py::array_t<float> values({py::ssize_t(result.rows), py::ssize_t(result.columns)});
    if (!result.values.empty())
        std::memcpy(values.mutable_data(), result.values.data(),
                    result.values.size() * sizeof(float));
    return py::make_tuple(std::move(values), result.seconds);
}
void register_sampling(py::module_ &);
PYBIND11_MODULE(_cuda, m) {
    m.def(
        "device_capabilities",
        [](int ordinal) {
            auto p = shifter_binding::device_properties(ordinal);
            py::dict d;
            d["device"] = ordinal;
            d["name"] = p.name;
            d["architecture"] = "sm_" + std::to_string(p.major) + std::to_string(p.minor);
            d["compiled_architecture"] = SHIFTER_NATIVE_COMPILED_ARCHITECTURE;
            d["compatible"] = shifter_binding::compatible(p);
            return d;
        },
        py::arg("device") = 0);
    m.def("initialize_quant_library", &shifter_native::quant_library::initialize);
    register_sampling(m);
    py::class_<RecipeOptions>(m, "RecipeOptions")
        .def(py::init<>())
        .def_readwrite("device", &RecipeOptions::device)
        .def_readwrite("tensor_parallel", &RecipeOptions::tensor_parallel)
        .def_readwrite("devices", &RecipeOptions::devices)
        .def_readwrite("context", &RecipeOptions::context)
        .def_readwrite("chunk", &RecipeOptions::chunk)
        .def_readwrite("capacity", &RecipeOptions::capacity)
        .def_readwrite("output_capacity", &RecipeOptions::output_capacity)
        .def_readwrite("mtp_depth", &RecipeOptions::mtp_depth)
        .def_readwrite("verifier_a4_min_columns", &RecipeOptions::verifier_a4_min_columns)
        .def_readwrite("signed_product_a4_prefill", &RecipeOptions::signed_product_a4_prefill)
        .def_readwrite("signed_product_operands", &RecipeOptions::signed_product_operands)
        .def_readwrite("head_int8_activations", &RecipeOptions::head_int8_activations)
        .def_readwrite("a4_affine", &RecipeOptions::a4_affine)
        .def_readwrite("a4_outlier_count", &RecipeOptions::a4_outlier_count)
        .def_readwrite("graphs", &RecipeOptions::graphs)
        .def_readwrite("protected_a8", &RecipeOptions::protected_a8)
        .def_readwrite("optimized_proposal", &RecipeOptions::optimized_proposal)
        .def_readwrite("int8_hadamard_kv", &RecipeOptions::int8_hadamard_kv)
        .def_readwrite("protect_int8_query", &RecipeOptions::protect_int8_query)
        .def_readwrite("architecture", &RecipeOptions::architecture)
        .def_readwrite("shi_execution", &RecipeOptions::shi_execution)
        .def_readwrite("regions", &RecipeOptions::regions)
        .def_readwrite("kernels", &RecipeOptions::kernels)
        .def_readwrite("clipping", &RecipeOptions::clipping)
        .def_readwrite("three_product_clipping", &RecipeOptions::three_product_clipping)
        .def_readwrite("projection_activation_limits", &RecipeOptions::projection_activation_limits);
    using shifter_native::artifact::DirectSqInputs;
    py::register_exception<shifter_native::artifact::DirectSqUnavailable>(m, "DirectSqUnavailable");
    m.def("prepare_recipe", [](const std::string &path, const RecipeOptions &options,
                               const std::string &proposal_path, const std::string& source,
                               const decltype(DirectSqInputs::objects)& objects,
                               const py::object& write_sq, const py::object& progress) {
        DirectSqInputs direct{source, objects, {}};
        if (!write_sq.is_none()) {
            direct.write_canonical = [&](const std::string& id, std::size_t offset,
                                         std::span<const std::byte> bytes) {
                py::gil_scoped_acquire acquire;
                write_sq(id, offset, py::memoryview::from_memory(bytes.data(), bytes.size()));
            };
        }
        shifter_native::StartupObserver observer;
        if (!progress.is_none()) {
            observer.callback = [&](const shifter_native::StartupEvent& event) {
                using shifter_native::StartupPhase;
                using shifter_native::StartupStatus;
                if (event.phase == StartupPhase::WeightsMaterialize) {
                    py::gil_scoped_acquire acquire;
                    progress(event.current, event.total);
                } else if (event.phase == StartupPhase::ProgramInitialize &&
                           event.status == StartupStatus::Begin) {
                    py::gil_scoped_acquire acquire;
                    progress(0, 0);
                }
            };
        }
        py::gil_scoped_release release;
        return std::make_unique<PreparedRecipe>(path, options, proposal_path,
                                                objects.empty() ? nullptr : &direct,
                                                observer.callback ? &observer : nullptr);
    }, py::arg("path"), py::arg("options"), py::arg("proposal_path") = "",
       py::arg("source_gguf") = "", py::arg("direct_sq") = decltype(DirectSqInputs::objects){},
       py::arg("write_sq") = py::none(), py::arg("progress") = py::none());
    py::class_<PreparedRecipe>(m, "BatchProgram")
        .def(py::init([](const std::string &path, int device, int context, int chunk, int capacity,
                         int outputs, bool graphs, bool protect, int depth, bool optimized) {
                 py::gil_scoped_release release;
                 return std::make_unique<PreparedRecipe>(path, device, context, chunk, capacity,
                                                         outputs, graphs, protect, depth, optimized);
             }),
             py::arg("path"), py::arg("device") = 0, py::arg("context") = 8192,
             py::arg("chunk") = 4096, py::arg("capacity") = 1, py::arg("output_capacity") = 256,
             py::arg("graphs") = true, py::arg("protected_a8") = true, py::arg("mtp_depth") = 0,
             py::arg("optimized_proposal") = false)
        .def_property_readonly("public_vocabulary", &PreparedRecipe::public_vocabulary)
        .def_property_readonly("cuda_stream", &PreparedRecipe::cuda_stream)
        .def(
            "execute",
            [](PreparedRecipe &p, const std::vector<int> &ids, const std::vector<int> &positions,
               int slot, const std::vector<int> &outputs, bool padded, std::uintptr_t target) {
                Scores result;
                {
                    py::gil_scoped_release release;
                    result = p.execute(ids, positions, slot, outputs, padded, target);
                }
                return python_scores(std::move(result));
            },
            py::arg("ids"), py::arg("positions"), py::arg("slot"), py::arg("outputs"),
            py::arg("padded_scores") = false, py::arg("device_output") = 0)
        .def("execute_decode_batch", [](PreparedRecipe &p, const std::vector<int> &ids,
                const std::vector<int> &positions, const std::vector<int> &slots, std::uintptr_t output) {
            Scores result;
            { py::gil_scoped_release release; result = p.execute_decode_batch(ids, positions, slots, output); }
            return python_scores(std::move(result));
        }, py::arg("ids"), py::arg("positions"), py::arg("slots"), py::arg("device_output") = 0)
        .def(
            "verify",
            [](PreparedRecipe &p, int slot, const std::vector<int> &ids, std::uintptr_t target) {
                Scores result;
                {
                    py::gil_scoped_release release;
                    result = p.verify(slot, ids, target);
                }
                return python_scores(std::move(result));
            },
            py::arg("slot"), py::arg("ids"), py::arg("device_output") = 0)
        .def("draft_batch", &PreparedRecipe::draft_batch, py::call_guard<py::gil_scoped_release>())
        .def("propose_verify_batch", [](PreparedRecipe &p, const std::vector<int> &slots,
                const std::vector<int> &pending, int count, std::uintptr_t output, std::optional<std::uintptr_t> consumer) {
            std::pair<std::vector<std::vector<int>>, Scores> result;
            { py::gil_scoped_release release; result = p.propose_verify_batch(slots, pending, count, output, consumer); }
            return py::make_tuple(std::move(result.first), python_scores(std::move(result.second)));
        }, py::arg("slots"), py::arg("pending"), py::arg("count"), py::arg("device_output") = 0, py::arg("consumer_stream") = std::nullopt)
        .def("verify_batch", [](PreparedRecipe &p, const std::vector<int> &slots,
                const std::vector<std::vector<int>> &ids, std::uintptr_t output) {
            Scores result;
            { py::gil_scoped_release release; result = p.verify_batch(slots, ids, output); }
            return python_scores(std::move(result));
        }, py::arg("slots"), py::arg("ids"), py::arg("device_output") = 0)
        .def("bind_regions", &PreparedRecipe::bind_regions,
             py::call_guard<py::gil_scoped_release>())
        .def("component_bindings", &PreparedRecipe::component_bindings,
             py::call_guard<py::gil_scoped_release>())
        .def("bind_kernels", &PreparedRecipe::bind_kernels,
             py::call_guard<py::gil_scoped_release>())
        .def("kernel_bindings", &PreparedRecipe::kernel_bindings,
             py::call_guard<py::gil_scoped_release>())
        .def("reserve", &PreparedRecipe::reserve, py::call_guard<py::gil_scoped_release>())
        .def("release", &PreparedRecipe::release, py::call_guard<py::gil_scoped_release>())
        .def("frontiers", &PreparedRecipe::positions, py::call_guard<py::gil_scoped_release>())
        .def("draft", &PreparedRecipe::draft, py::call_guard<py::gil_scoped_release>())
        .def("commit", &PreparedRecipe::commit, py::call_guard<py::gil_scoped_release>())
        .def("commit_batch", &PreparedRecipe::commit_batch, py::call_guard<py::gil_scoped_release>())
        .def("abort", &PreparedRecipe::abort, py::call_guard<py::gil_scoped_release>())
        .def("timings", &PreparedRecipe::timings, py::call_guard<py::gil_scoped_release>())
        .def("memory", &PreparedRecipe::memory, py::call_guard<py::gil_scoped_release>())
        .def("memory_per_rank", &PreparedRecipe::memory_per_rank,
             py::call_guard<py::gil_scoped_release>())
        .def("execution_stages", &PreparedRecipe::execution_stages,
             py::call_guard<py::gil_scoped_release>())
        .def("close", &PreparedRecipe::close, py::call_guard<py::gil_scoped_release>())
        .def("enable_qsa_trace", &PreparedRecipe::enable_qsa_trace, py::arg("enabled"),
             py::call_guard<py::gil_scoped_release>())
        .def("take_qsa_trace", &PreparedRecipe::take_qsa_trace,
             py::call_guard<py::gil_scoped_release>())
        .def("enable_layer_trace", &PreparedRecipe::enable_layer_trace, py::arg("enabled"),
             py::call_guard<py::gil_scoped_release>())
        .def("take_layer_trace", &PreparedRecipe::take_layer_trace,
             py::call_guard<py::gil_scoped_release>())
        .def("take_gdn_trace", &PreparedRecipe::take_gdn_trace,
             py::call_guard<py::gil_scoped_release>())
        .def("configure_shi4", &PreparedRecipe::configure_shi4, py::arg("clips"),
             py::arg("three_product") = false, py::call_guard<py::gil_scoped_release>());
}
