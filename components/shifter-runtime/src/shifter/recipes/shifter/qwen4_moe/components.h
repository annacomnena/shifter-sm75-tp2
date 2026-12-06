// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <string>
namespace shifter::recipes::qwen4mo {
// Qwen4 shares Qwen3.5's attention, GDN and MLP boundaries and adds two of its
// own: the n-gram PLE block and the hyper-connection residual mixer. Keeping the
// shared four unchanged means a Qwen3.5 fix reaches Qwen4 without a copy; the two
// new entries name cells that Qwen3.5 does not have.
inline const std::map<std::string, std::string> &region_components() {
    static const std::map<std::string, std::string> value{
        {"attention", "shifter/regions/cuda/qwen/attention-v1"},
        {"gdn", "shifter/regions/cuda/qwen/gdn-v1"},
        {"dense_mlp", "shifter/regions/cuda/swiglu-v1"},
        {"routed_mlp", "shifter/regions/cuda/routed-swiglu-v1"},
        {"ple", "shifter/regions/cuda/qwen4/ple-v1"},
        {"hyper_connection", "shifter/regions/cuda/qwen4/hyper-connection-v1"}};
    return value;
}
inline const std::map<std::string, std::string> &projection_components() {
    static const std::map<std::string, std::string> value{
        {"linear", "shifter/kernels/cuda/linear-v1"},
        {"linear_add", "shifter/kernels/cuda/linear-add-v1"},
        {"swiglu", "shifter/kernels/cuda/swiglu-v1"},
        {"norm_swiglu", "shifter/kernels/cuda/norm-swiglu-v1"},
        {"ple_lookup", "shifter/kernels/cuda/ple-lookup-v1"},
        {"ple_gate", "shifter/kernels/cuda/ple-gate-v1"},
        {"ple_conv", "shifter/kernels/cuda/ple-conv-v1"}};
    return value;
}
} // namespace shifter::recipes::qwen4mo
