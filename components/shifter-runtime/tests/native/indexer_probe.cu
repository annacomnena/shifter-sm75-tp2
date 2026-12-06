// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "shifter/kernels/cuda/softmax_attention/indexer/indexer.cuh"

namespace py = pybind11;

namespace indexer = shifter_native::ops::detail::indexer;

static void check(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

static py::array_t<float> score(py::array_t<float, py::array::c_style> query,
                                py::array_t<std::int8_t, py::array::c_style> keys,
                                py::array_t<float, py::array::c_style> scales) {
    const int groups  = static_cast<int>(keys.shape(0));
    const int dim     = static_cast<int>(keys.shape(1));
    if (dim != indexer::kIndexerHeadDim) throw std::invalid_argument("keys must be 128-wide");
    if (query.size() != indexer::kIndexerHeads * dim) throw std::invalid_argument("query size");
    const int heads = indexer::kIndexerHeads;

    float* device_query = nullptr;
    std::int8_t* device_keys = nullptr;
    float* device_scales = nullptr;
    float* device_scores = nullptr;
    cudaMalloc(&device_query, query.size() * sizeof(float));
    cudaMalloc(&device_keys, keys.size() * sizeof(std::int8_t));
    cudaMalloc(&device_scales, scales.size() * sizeof(float));
    cudaMalloc(&device_scores, groups * sizeof(float));
    cudaMemcpy(device_query, query.data(), query.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(device_keys, keys.data(), keys.size() * sizeof(std::int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(device_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice);

    indexer::indexer_score_kernel<indexer::kIndexerHeads, indexer::kIndexerHeadDim>
        <<<groups, heads * 32, 0, nullptr>>>(device_query, device_keys, device_scales,
                                             device_scores, groups);
    check("score");
    cudaDeviceSynchronize();

    py::array_t<float> result(groups);
    cudaMemcpy(result.mutable_data(), device_scores, groups * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(device_query); cudaFree(device_keys); cudaFree(device_scales);
    cudaFree(device_scores);
    return result;
}

static py::array_t<std::int32_t> topk(py::array_t<float, py::array::c_style> scores,
                                      int group_budget) {
    const int groups = static_cast<int>(scores.shape(1));
    const int queries = static_cast<int>(scores.shape(0));
    constexpr int Threads = 256;

    float* device_scores = nullptr;
    std::int32_t* device_selected = nullptr;
    std::int32_t* device_scratch = nullptr;
    std::int32_t* device_taken = nullptr;
    cudaMalloc(&device_scores, scores.size() * sizeof(float));
    cudaMalloc(&device_selected, std::size_t(queries) * group_budget * sizeof(std::int32_t));
    cudaMalloc(&device_scratch, std::size_t(queries) * Threads * sizeof(std::int32_t));
    cudaMalloc(&device_taken, std::size_t(queries) * groups * sizeof(std::int32_t));
    cudaMemcpy(device_scores, scores.data(), scores.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    indexer::indexer_topk_kernel<Threads><<<queries, Threads, 0, nullptr>>>(
        device_scores, groups, group_budget, device_selected, queries, device_scratch,
        device_taken);
    check("topk");
    cudaDeviceSynchronize();

    py::array_t<std::int32_t> result({queries, group_budget});
    cudaMemcpy(result.mutable_data(), device_selected,
               std::size_t(queries) * group_budget * sizeof(std::int32_t),
               cudaMemcpyDeviceToHost);
    cudaFree(device_scores); cudaFree(device_selected); cudaFree(device_scratch);
    cudaFree(device_taken);
    return result;
}

static py::array_t<std::int32_t> ranks_to_kv(
        py::array_t<std::int32_t, py::array::c_style> ranks,
        py::array_t<std::int32_t, py::array::c_style> cumulative) {
    const int count = static_cast<int>(ranks.size());
    const int mask_length = static_cast<int>(cumulative.size());
    constexpr int Threads = 256;

    std::int32_t* device_ranks = nullptr;
    std::int32_t* device_cumulative = nullptr;
    std::int32_t* device_out = nullptr;
    cudaMalloc(&device_ranks, count * sizeof(std::int32_t));
    cudaMalloc(&device_cumulative, mask_length * sizeof(std::int32_t));
    cudaMalloc(&device_out, count * sizeof(std::int32_t));
    cudaMemcpy(device_ranks, ranks.data(), count * sizeof(std::int32_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(device_cumulative, cumulative.data(), mask_length * sizeof(std::int32_t),
               cudaMemcpyHostToDevice);

    const int blocks = (count + Threads - 1) / Threads;
    indexer::indexer_ranks_to_kv_kernel<Threads><<<blocks, Threads, 0, nullptr>>>(
        device_ranks, device_cumulative, mask_length, device_out, count);
    check("ranks_to_kv");
    cudaDeviceSynchronize();

    py::array_t<std::int32_t> result(count);
    cudaMemcpy(result.mutable_data(), device_out, count * sizeof(std::int32_t),
               cudaMemcpyDeviceToHost);
    cudaFree(device_ranks); cudaFree(device_cumulative); cudaFree(device_out);
    return result;
}

static py::array_t<std::int32_t> expand_groups(
        py::array_t<std::int32_t, py::array::c_style> groups, int budget, int group_size) {
    const int count = static_cast<int>(groups.size());
    constexpr int Threads = 256;

    std::int32_t* device_groups = nullptr;
    std::int32_t* device_ranks = nullptr;
    cudaMalloc(&device_groups, count * sizeof(std::int32_t));
    cudaMalloc(&device_ranks, budget * sizeof(std::int32_t));
    cudaMemcpy(device_groups, groups.data(), count * sizeof(std::int32_t),
               cudaMemcpyHostToDevice);

    const int blocks = (budget + Threads - 1) / Threads;
    if (group_size == 4) {
        indexer::indexer_expand_groups_kernel<4><<<blocks, Threads, 0, nullptr>>>(
            device_groups, count, device_ranks, budget);
    } else if (group_size == 2) {
        indexer::indexer_expand_groups_kernel<2><<<blocks, Threads, 0, nullptr>>>(
            device_groups, count, device_ranks, budget);
    } else {
        throw std::invalid_argument("group_size must be 2 or 4");
    }
    check("expand_groups");
    cudaDeviceSynchronize();

    py::array_t<std::int32_t> result(budget);
    cudaMemcpy(result.mutable_data(), device_ranks, budget * sizeof(std::int32_t),
               cudaMemcpyDeviceToHost);
    cudaFree(device_groups); cudaFree(device_ranks);
    return result;
}

PYBIND11_MODULE(_indexer_probe, m) {
    m.def("score", &score);
    m.def("topk", &topk);
    m.def("ranks_to_kv", &ranks_to_kv);
    m.def("expand_groups", &expand_groups);
}
