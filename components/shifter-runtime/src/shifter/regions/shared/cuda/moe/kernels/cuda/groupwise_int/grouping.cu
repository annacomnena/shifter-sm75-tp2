#include "shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/launch.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include <stdexcept>

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
namespace {

__global__ void repack_expert_plane(unsigned char* plane, int row_bytes,
                                    int chunk_bytes, std::uint64_t stride) {
    extern __shared__ unsigned char saved[];
    const int panel_bytes=16*row_bytes;
    auto* panel=plane+std::uint64_t(blockIdx.y)*stride+blockIdx.x*panel_bytes;
    for (int i=threadIdx.x; i<panel_bytes; i+=blockDim.x) saved[i]=panel[i];
    __syncthreads();
    for (int i=threadIdx.x; i<panel_bytes; i+=blockDim.x) {
        const int section=i/chunk_bytes;
        panel[i]=saved[(section%16)*row_bytes+(section/16)*chunk_bytes+i%chunk_bytes];
    }
}


template <class Shape, bool Masked>
__global__ void count_assignments(const int* ids, const int* mask, int member, int* ranks,
                                  int* counts_out, int assignments) {
    constexpr int Tile = 8 * Shape::top_k;
    __shared__ int counts[Shape::experts];
    const int tid = threadIdx.x;
    for (int e = tid; e < Shape::experts; e += blockDim.x) { counts[e] = 0; }
    __syncthreads();
    for (int item = tid; item < Tile; item += blockDim.x) {
        const int assignment = blockIdx.x * Tile + item;
        if (assignment < assignments) {
            const int expert = ids[assignment];
            bool selected    = true;
            if constexpr (Masked) { selected = mask[expert] == member; }
            ranks[assignment] = selected ? atomicAdd(counts + expert, 1) : -1;
        }
    }
    __syncthreads();
    for (int e = tid; e < Shape::experts; e += blockDim.x) {
        counts_out[std::int64_t(blockIdx.x) * Shape::experts + e] = counts[e];
    }
}

template <class Shape>
__global__ void scan_assignments(GroupedStorage out, int tiles, GroupedPlan plan) {
    __shared__ int scan[Shape::experts];
    __shared__ int selected_columns;
    const int e = threadIdx.x;
    int count   = 0;
    for (int tile = 0; tile < tiles; ++tile) {
        count += out.tile_counts[tile * Shape::experts + e];
    }
    scan[e] = count;
    __syncthreads();
#pragma unroll
    for (int d = 1; d < Shape::experts; d <<= 1) {
        const int value = e >= d ? scan[e - d] : 0;
        __syncthreads();
        scan[e] += value;
        __syncthreads();
    }
    const int begin       = e ? scan[e - 1] : 0;
    const int assignments = scan[Shape::experts - 1];
    out.offsets[e]        = begin;
    if (e == Shape::experts - 1) { out.offsets[Shape::experts] = assignments; }
    if (e == 0) {
        if (plan.tile_columns == kAdaptiveTileColumns) {
            std::int64_t jobs32 = 0;
            std::int64_t jobs64 = 0;
            for (int expert = 0; expert < Shape::experts; ++expert) {
                const std::int64_t expert_count =
                    scan[expert] - (expert ? scan[expert - 1] : 0);
                jobs32 += (expert_count + 31) / 32;
                jobs64 += (expert_count + 63) / 64;
            }
            const std::int64_t padding32 = 32 * jobs32;
            const std::int64_t padding64 = 64 * jobs64;
            selected_columns =
                2 * padding64 >= 3 * padding32 ? 32 : 64;
        } else {
            selected_columns = plan.columns;
        }
    }
    __syncthreads();
    int cursor = begin;
    for (int tile = 0; tile < tiles; ++tile) {
        const int index       = tile * Shape::experts + e;
        out.tile_bases[index] = cursor;
        cursor += out.tile_counts[index];
    }
    __syncthreads();
    const int jobs =
        (count + selected_columns - 1) / selected_columns;
    scan[e]        = jobs;
    __syncthreads();
#pragma unroll
    for (int d = 1; d < Shape::experts; d <<= 1) {
        const int value = e >= d ? scan[e - d] : 0;
        __syncthreads();
        scan[e] += value;
        __syncthreads();
    }
    const int active = __syncthreads_count(count > 0);
    const int first  = e ? scan[e - 1] : 0;
    for (int job = 0; job < jobs; ++job) {
        out.job_experts[first + job] = e;
        out.job_columns[first + job] = job * selected_columns;
    }
    if (e == Shape::experts - 1) {
        const int total = scan[e];
        const GroupedInfo info = {
            total,
            int(plan.adaptive &&
                total * plan.direct_denominator >
                    plan.direct_numerator * assignments),
            int(total * plan.spread_denominator <
                plan.spread_numerator * active),
            selected_columns};
        *out.info = info;
    }
}

template <class Shape>
__global__ void index_assignments(const int* ids, GroupedStorage out, int assignments) {
    if (out.info->direct) { return; }
    const int assignment = blockIdx.x * blockDim.x + threadIdx.x;
    if (assignment >= assignments) { return; }
    const int local = out.local_ranks[assignment];
    if (local < 0) {
        out.inverse[assignment] = -1;
        return;
    }
    const int expert        = ids[assignment];
    const int tile          = assignment / (8 * Shape::top_k);
    const int packed        = out.tile_bases[tile * Shape::experts + expert] + local;
    out.inverse[assignment] = packed;
    out.tokens[packed]      = assignment / Shape::top_k;
}
} // namespace

void launch_group_count(const ExpertRoutes& routes, ExpertSubset subset,
                        const GroupedStorage& storage, CudaExecutionView execution) {
    using S          = SwiGLUH2048I512E256K8;
    const int count  = routes.ids.ne[1] * S::top_k;
    const int tiles  = (count + 8 * S::top_k - 1) / (8 * S::top_k);
    const auto* ids  = static_cast<const int*>(routes.ids.data);
    const auto* mask = static_cast<const int*>(subset.mask.data);
    if (subset.kind == ExpertSubsetKind::All) {
        count_assignments<S, false><<<tiles, S::experts, 0, execution.stream()>>>(
            ids, nullptr, 0, storage.local_ranks, storage.tile_counts, count);
    } else {
        count_assignments<S, true><<<tiles, S::experts, 0, execution.stream()>>>(
            ids, mask, subset.kind == ExpertSubsetKind::MaskOnes ? 1 : 0, storage.local_ranks,
            storage.tile_counts, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_group_scan(const ExpertRoutes& routes, const GroupedPlan& plan,
                       const GroupedStorage& storage, CudaExecutionView execution) {
    using S = SwiGLUH2048I512E256K8;
    if (plan.tile_columns == kAdaptiveTileColumns && plan.columns != 32) {
        throw std::invalid_argument(
            "adaptive grouped tile must reserve 32 columns");
    }
    scan_assignments<S>
        <<<1, S::experts, 0, execution.stream()>>>(storage, (routes.ids.ne[1] + 7) / 8, plan);
    CUDA_CHECK(cudaGetLastError());
}

void launch_group_index(const ExpertRoutes& routes, const GroupedStorage& storage,
                        CudaExecutionView execution) {
    using S         = SwiGLUH2048I512E256K8;
    const int count = S::top_k * routes.ids.ne[1];
    index_assignments<S><<<(count + 255) / 256, 256, 0, execution.stream()>>>(
        static_cast<const int*>(routes.ids.data), storage, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
bool prepare_expert_tiles(ExpertMatrixDeviceView& w, int count, int rows, int k,
                          cudaStream_t stream) {
    constexpr int tile_columns = 128;
    int bits=0;
    switch(w.format) {
        case QType::PQ_INT4_G8_A1S1_BF16: bits=4; break;
        case QType::PQ_INT5_G8_A1S1_BF16: bits=5; break;
        case QType::PQ_INT6_G8_A1S1_BF16: bits=6; break;
        default: return false;
    }
    if (!w.codes || !w.high || w.offsets || w.tile_columns || count <= 0 || count > 65535 ||
        rows <= 0 || rows % 16 || k <= 0 || k % tile_columns || 16 * std::int64_t(k) * bits / 8 > 48 * 1024 ||
        w.code_stride<std::uint64_t(rows)*k*bits/8 ||
        w.high_stride<std::uint64_t(rows)*k/32)
        return false;
    const dim3 grid(rows/16,count);
    auto* codes=reinterpret_cast<unsigned char*>(const_cast<std::byte*>(w.codes));
    auto* states=reinterpret_cast<unsigned char*>(const_cast<std::byte*>(w.high));
    repack_expert_plane<<<grid,256,16*k*bits/8,stream>>>(codes,k*bits/8,tile_columns*bits/8,w.code_stride);
    repack_expert_plane<<<grid,256,16*k/32,stream>>>(states,k/32,tile_columns/32,w.high_stride);
    CUDA_CHECK(cudaGetLastError());
    w.tile_columns=tile_columns;
    return true;
}
}
