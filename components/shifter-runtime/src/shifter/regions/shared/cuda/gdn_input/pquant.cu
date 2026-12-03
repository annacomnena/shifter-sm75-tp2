#include "shifter/kernels/cuda/linear/pquant/a8.cuh"
#include "shifter/kernels/cuda/linear/pquant/a16_gemv.cuh"
#include "shifter/kernels/cuda/linear/pquant/a16_sliced.cuh"
#include "shifter/kernels/cuda/linear/pquant/a16_matrix.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/regions/shared/cuda/gdn_input/pquant.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/regions/shared/cuda/gdn_input/kernels/output.cuh"
#include "shifter/kernels/cuda/linear/kernels/fp8/fp8_schedule.cuh"
#include "shifter/kernels/cuda/linear/kernels/fp8/fp8_a16_gemv.cuh"
#include "shifter/kernels/cuda/linear/kernels/fp8/fp8_a16_simt.cuh"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace shifter_native::ops::detail {
void pquant_gdn_projection(const Tensor& x,const Weight& w,Tensor& qkv,Tensor& z,cudaStream_t stream,PquantA8Workspace scratch) {
    validate_pquant_weight(w);
    scratch.shared_input_scales = w.shared_pquant_input_scales;
    if(w.k==2048 && w.n==12288) {
        LinearBf16SegmentedOutput<8192,4096> out{{static_cast<__nv_bfloat16*>(qkv.data),static_cast<__nv_bfloat16*>(z.data)}};
        if(channel_bf16_gemv_supported(w,x.ne[1])) {
            launch_channel_bf16_gemv(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream);
            CUDA_CHECK(cudaGetLastError());return;
        }
        if(scratch.codes && scratch.scales) {
            quantize_pquant_a8(x,w,nullptr,scratch,stream);
            launch_pquant_a8<false>(pquant_operands(x,w),scratch,out,LinearIdentityEpilogue{},stream);
        } else if(scratch.codes)pquant_a16_gdn(x,w,qkv,z,scratch.codes,stream);
        else launch_pquant_a16<false,4>(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream);
        return;
    }
    if(w.k==5120 && w.n==8192) {
        LinearBf16SegmentedOutput<5120,3072> out{{static_cast<__nv_bfloat16*>(qkv.data),static_cast<__nv_bfloat16*>(z.data)}};
        if(scratch.codes&&scratch.scales) {
            quantize_pquant_a8(x,w,nullptr,scratch,stream);
            launch_pquant_a8<false>(pquant_operands(x,w),scratch,out,LinearIdentityEpilogue{},stream);
        } else if(scratch.codes) {
            pquant_a16_gdn(x,w,qkv,z,scratch.codes,stream);
        } else launch_pquant_a16<false,4>(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream);
        return;
    }
    LinearBf16SegmentedOutput<10240,6144> out{{static_cast<__nv_bfloat16*>(qkv.data),static_cast<__nv_bfloat16*>(z.data)}};
    if(scratch.codes&&scratch.scales) {
        quantize_pquant_a8(x,w,nullptr,scratch,stream);
        launch_pquant_a8<false>(pquant_operands(x,w),scratch,out,LinearIdentityEpilogue{},stream);
    } else if(scratch.codes) {
        pquant_a16_gdn(x,w,qkv,z,scratch.codes,stream);
    } else launch_pquant_a16<false,4>(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream);
}

using ConvGeometry = GdnConvGeometry<6144>;
using ConvGeometryTp2 = GdnConvGeometry<3072, 1024, 1024>;

namespace {

using Geometry = Fp8N16384K5120;

template<class Output>
struct GdnParentOutput {
    Output output;int begin;
    __device__ void store(int row,int token,float p)const{output.store(row+begin,token,p);}
};
template<class G, class Output>
void launch_integer_decode(const Tensor& x,const Weight& w,Output out,void* prepared,cudaStream_t stream) {
    prepare_pquant_a16_input(x,w,prepared,stream);
    using S=Fp8A16SlicedKMmaSchedule<8,8,2>;
    for(int d=0;d<2;++d) {
        const int begin=d?G::channels:0,rows=d?G::z_rows:G::channels;
        auto p=pquant_operands(x,w);p.rows=rows;
        p.x=static_cast<const __nv_bfloat16*>(prepared)+std::int64_t(d)*w.k;
        p.codes+=std::int64_t(begin)*w.k;
        p.scales+=std::int64_t(begin/128)*(128+w.k);
        using Destination=GdnParentOutput<Output>;
        pquant_a16_sliced_kernel<false,S,Destination,LinearIdentityEpilogue,PquantIdentityRows>
            <<<rows/16,S::kThreads,0,stream>>>(p,Destination{out,begin},LinearIdentityEpilogue{},PquantIdentityRows{},0);
    }
}


using SnapshotLaunch = void (*)(const Tensor&, const Weight&, const Tensor&,
                                const ConstStateFieldView&, const Tensor&,
                                const gdn_input::HistoryDestination&, Tensor&, Tensor&, Tensor&,
                                Tensor&, cudaStream_t);
using RecordLaunch   = void (*)(const Tensor&, const Weight&, const Tensor&,
                              const ConstStateFieldView&, const Tensor&, Tensor&, Tensor&, Tensor&,
                              Tensor&, Tensor&, cudaStream_t);

template <class G, int ActiveTokens, class Publish>
void launch_small_t_geom(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                         const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                         Tensor& query, Tensor& key, Tensor& value, Tensor& z, Publish publish,
                         cudaStream_t stream) {
    validate_pquant_weight(weight);
    launch_pquant_a16<false,ActiveTokens>(pquant_operands(x,weight),
        make_gdn_conv_output<G, ActiveTokens>(conv_weight, conv_states, valid_columns,
                                              query, key, value, z, publish),
        GdnConvRowEpilogue<ActiveTokens>{}, stream);
}

template <int ActiveTokens>
void launch_snapshot_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                             const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                             const gdn_input::HistoryDestination& destination, Tensor& query,
                             Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    if (weight.n == 8192) {
        launch_small_t_geom<ConvGeometryTp2, ActiveTokens>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
            make_snapshot_history_publish(destination, ConvGeometryTp2::channels), stream);
    } else {
        launch_small_t_geom<ConvGeometry, ActiveTokens>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
            make_snapshot_history_publish(destination, ConvGeometry::channels), stream);
    }
}

template <int ActiveTokens>
void launch_record_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                           const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                           Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                           Tensor& z, cudaStream_t stream) {
    if (weight.n == 8192) {
        launch_small_t_geom<ConvGeometryTp2, ActiveTokens>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
            RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data),
                                ConvGeometryTp2::channels, ActiveTokens},
            stream);
    } else {
        launch_small_t_geom<ConvGeometry, ActiveTokens>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
            RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data),
                                ConvGeometry::channels, ActiveTokens},
            stream);
    }
}

void launch_snapshot_decode(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                            const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                            const gdn_input::HistoryDestination& destination, Tensor& query,
                            Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream,void* prepared,float* activation_scales,signed char* activation_residual) {
    if(prepared) {
        const auto run = [&]<class G>() {
            auto out=make_gdn_conv_output<G,1>(conv_weight,conv_states,valid_columns,query,key,value,z,
                make_snapshot_history_publish(destination,G::channels));
            if(activation_scales) {
                const PquantA8Workspace a{static_cast<signed char*>(prepared),activation_scales,activation_residual};
                quantize_pquant_a8(x,weight,nullptr,a,stream);
                pquant_a8_gemv_kernel<false,false,false><<<weight.n/16,256,0,stream>>>(pquant_operands(x,weight),a,pquant_domains(weight.n),out,GdnConvRowEpilogue<1>{},PquantIdentityRows{});
                CUDA_CHECK(cudaGetLastError());return;
            }
            launch_integer_decode<G>(x,weight,out,prepared,stream);
        };
        if (weight.n == 8192) run.template operator()<ConvGeometryTp2>();
        else run.template operator()<ConvGeometry>();
        return;
    }

    launch_snapshot_small_t<1>(x,weight,conv_weight,conv_states,valid_columns,destination,query,key,value,z,stream);
}

template <std::size_t... Offsets>
constexpr auto make_snapshot_launchers(std::index_sequence<Offsets...>) {
    return std::array<SnapshotLaunch, sizeof...(Offsets)>{
        &launch_snapshot_small_t<2 + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_record_launchers(std::index_sequence<Offsets...>) {
    return std::array<RecordLaunch, sizeof...(Offsets)>{
        &launch_record_small_t<2 + static_cast<int>(Offsets)>...};
}

constexpr auto kSnapshotLaunchers = make_snapshot_launchers(std::make_index_sequence<3 - 2 + 1>{});
constexpr auto kRecordLaunchers   = make_record_launchers(std::make_index_sequence<3 - 2 + 1>{});

} // namespace

void launch_pquant_gdn_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                   const ConstStateFieldView& conv_states,
                                   const Tensor& valid_columns,
                                   const gdn_input::HistoryDestination& destination, Tensor& query,
                                   Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream,void* prepared,float* activation_scales,signed char* activation_residual) {
    if (x.ne[2] != 1 || x.ne[1] <= 0 || x.ne[1] > 3) {
        throw std::invalid_argument("pquant GDN snapshot fused: unsupported B/W");
    }
    if (x.ne[1] == 1) {
        launch_snapshot_decode(x, weight, conv_weight, conv_states, valid_columns, destination,
                               query, key, value, z, stream, prepared, activation_scales, activation_residual);
        return;
    }
    kSnapshotLaunchers[static_cast<std::size_t>(x.ne[1] - 2)](x, weight, conv_weight, conv_states,
                                                              valid_columns, destination, query,
                                                              key, value, z, stream);
}

void launch_pquant_gdn_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const ConstStateFieldView& conv_states,
                                 const Tensor& valid_columns, Tensor& conv_record, Tensor& query,
                                 Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    if (x.ne[2] != 1 || x.ne[1] < 2 || x.ne[1] > 3) {
        throw std::invalid_argument("pquant GDN record fused: unsupported B/W");
    }
    kRecordLaunchers[static_cast<std::size_t>(x.ne[1] - 2)](x, weight, conv_weight, conv_states,
                                                            valid_columns, conv_record, query, key,
                                                            value, z, stream);
}

} // namespace shifter_native::ops::detail
