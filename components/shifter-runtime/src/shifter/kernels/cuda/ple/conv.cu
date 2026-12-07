#include "shifter/native/include/shifter_native/ops/ple.h"
#include "shifter/kernels/cuda/ple/conv_kernel.cuh"
#include "shifter/recipes/types/cuda/native/core/platform.h"

namespace shifter_native::ops::detail::ple {
namespace {
inline ConvArguments conv_arguments(const Tensor& residual, const Tensor& gated,
                                    const Tensor& kernel, const PleBatchView& batch,
                                    const ConstPleConvStateView& before,
                                    const PleConvRecordWindowView& current, Tensor& updated,
                                    const Tensor* norm, float epsilon, Tensor* normalized) {
    return {static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(gated.data),
            static_cast<const __nv_bfloat16*>(kernel.data),
            common::operand::state_field_base<const __nv_bfloat16>(before.history),
            static_cast<const __nv_bfloat16*>(current.values.data),
            norm ? static_cast<const __nv_bfloat16*>(norm->data) : nullptr,
            static_cast<__nv_bfloat16*>(updated.data),
            normalized ? static_cast<__nv_bfloat16*>(normalized->data) : nullptr,
            static_cast<const std::int32_t*>(batch.valid_columns.data),
            static_cast<const std::int32_t*>(current.offsets.data),
            static_cast<const std::int64_t*>(before.history.records.byte_offsets.data),
            residual.ne[0] * kStreams,
            current.values.nb[1] / 2,
            current.values.nb[2] / 2,
            residual.ne[2],
            residual.ne[3],
            epsilon};
}

inline unsigned conv_grid(std::int64_t count) {
    return static_cast<unsigned>(count < 65535 ? count : 65535);
}

template <int Features>
void launch_tiled_conv(const ConvArguments& a, cudaStream_t stream) {
    constexpr int channel_tiles = (Features * kStreams) / 256;
    const auto tiles            = (std::int64_t(a.tokens) + 7) / 8;
    conv_add_tiled_kernel<Features, 128, 2, 8>
        <<<conv_grid(tiles * a.batch * channel_tiles), 128, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int Features, int Block, int Width>
void launch_conv_add(const ConvArguments& a, cudaStream_t stream) {
    constexpr int channel_tiles = (Features * kStreams) / 256;
    const auto columns          = std::int64_t(a.tokens) * a.batch;
    conv_add_kernel<Features, Block, Width>
        <<<conv_grid(columns * channel_tiles), Block, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int Features, int Block, int Width, bool WithConv>
void launch_conv_norm(const ConvArguments& a, cudaStream_t stream) {
    if constexpr (!WithConv) launch_tiled_conv<Features>(a, stream);
    const auto groups = std::int64_t(a.tokens) * a.batch * kStreams;
    conv_norm_kernel<Features, Block, Width, WithConv><<<conv_grid(groups), Block, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

using ConvLaunch = void (*)(const ConvArguments&, cudaStream_t);

template <int Features>
ConvLaunch select_conv(const ConvArguments& a, bool paired, bool wide_history,
                       int multiprocessors) {
    const auto columns = std::int64_t(a.tokens) * a.batch;
    if (a.normalized) {
        if (!paired) return launch_conv_norm<Features, 256, 1, true>;
        if (columns * kStreams <= 2LL * multiprocessors)
            return launch_conv_norm<Features, 512, 2, true>;
#if SHIFTER_NATIVE_TARGET_SPARK
        if (columns >= 1024) {
            bool aligned = wide_history;
            for (const auto* p : {a.kernel, a.history, a.records, a.norm})
                aligned &= reinterpret_cast<std::uintptr_t>(p) % 8 == 0;
            for (auto stride : {a.history_column, a.record_column, a.record_batch})
                aligned &= stride % 4 == 0;
            if (aligned) return launch_conv_norm<Features, 512, 4, true>;
        }
#else
        // Reuse across tokens pays for a separate norm launch in this extent range.
        if (columns >= 1024 && columns <= 2304) return launch_conv_norm<Features, 256, 2, false>;
#endif
        return launch_conv_norm<Features, 256, 2, true>;
    }
    if (paired && a.tokens >= 128) return launch_tiled_conv<Features>;
    return paired ? launch_conv_add<Features, 128, 2> : launch_conv_add<Features, 256, 1>;
}

void execute_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated,
                  const Tensor* norm_weight, float epsilon, Tensor* normalized,
                  CudaExecutionView execution) {
    validate_conv(residual, gated, kernel, batch, before, current, updated, norm_weight, epsilon,
                  normalized, execution);
    const auto args   = conv_arguments(residual, gated, kernel, batch, before, current, updated,
                                       norm_weight, epsilon, normalized);
    const bool paired = pair_aligned(kernel) && field_aligned(before.history, 4) &&
                        pair_aligned(current.values) &&
                        (!norm_weight || pair_aligned(*norm_weight));
    const auto launcher =
        residual.ne[0] == 2048
            ? select_conv<2048>(args, paired, field_aligned(before.history, 8),
                                execution.multiprocessor_count())
            : select_conv<2560>(args, paired, field_aligned(before.history, 8),
                                execution.multiprocessor_count());
    launcher(args, execution.stream());
}
} // namespace
} // namespace shifter_native::ops::detail::ple

namespace shifter_native::ops {

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  CudaExecutionView execution) {
    detail::ple::execute_conv(residual, gated_value, kernel, batch, before, current,
                              updated_residual, nullptr, 0, nullptr, execution);
}

void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const PleConvRecordWindowView& current, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution) {
    detail::ple::execute_conv(residual, gated_value, kernel, batch, before, current,
                              updated_residual, &next_hc_norm_weight, next_hc_epsilon, &normalized,
                              execution);
}

} // namespace shifter_native::ops
