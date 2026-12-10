#include "shifter/kernels/cuda/linear/split/dispatch.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/kernels/cuda/linear/projection/bf16/bf16_dispatch.h"

#include <algorithm>
#include <ranges>
#include <stdexcept>

namespace shifter_native::ops::detail::linear_split {
namespace {
const SplitShape& match(std::span<const SplitShape* const> shapes, ProjectionProfile weights,
                        const auto& rows) {
    for (const auto* shape : shapes)
        if (shape->first_rows == weights.first.n && shape->input_rows == weights.first.k &&
            shape->second_rows == (weights.second ? weights.second->n : 0) &&
            (!weights.second || weights.second->k == shape->input_rows) &&
            std::ranges::equal(shape->segments, rows))
            return *shape;
    throw std::invalid_argument("linear_split: unsupported parent geometry or output segmentation");
}

const SplitShape& select(ProjectionProfile weights, const auto& rows) {
    if (!valid_linear_policy(weights.first.policy))
        throw std::invalid_argument("linear_split: invalid activation permission");
    if (weights.second && ((weights.first.qtype==QType::PQ_INT4_G8_INT4_BF16 && weights.second->qtype==QType::PQ_INT5_G8_A1S1_BF16) || (weights.first.qtype==QType::PQ_INT4_G8_A1S1_BF16 && weights.second->qtype==QType::PQ_INT5_G8_A1S1_BF16) || (weights.first.qtype==QType::PQ_INT4_G8_INT2_BF16 && (weights.second->qtype==QType::PQ_INT5_G8_INT2_BF16 || weights.second->qtype==QType::PQ_INT5_G8_A1S1_BF16 || weights.second->qtype==QType::PQ_INT5_G16_A2S2_MSB_BF16)) || (weights.first.qtype==QType::PQ_INT8_CHANNEL_BF16 && weights.second->qtype==QType::PQ_INT8_CHANNEL_BF16) || (weights.first.qtype==QType::PQ_INT4_G16_A2S2_MSB_BF16 && weights.second->qtype==QType::PQ_INT5_G16_A2S2_MSB_BF16))) {
        static const SplitShape attention{7168,5120,kSplitRows<6144,1024,6144,1024>,
         [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t st){pquant_pair_split(x,w.first,*w.second,out,*ws,st,w.policy,w.second_policy);},
         [](LinearPolicy p,int first,int last){return pquant_pair_capacity(7168,7168,5120,first,last,allows_a4(p));},7168};
        static const SplitShape attention_tp2{3584,5120,kSplitRows<3072,512,3072,512>,
         [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t st){pquant_pair_split(x,w.first,*w.second,out,*ws,st,w.policy,w.second_policy);},
         [](LinearPolicy p,int first,int last){return pquant_pair_capacity(3584,3584,5120,first,last,allows_a4(p));},3584};
        static const SplitShape gdn{4096,5120,kSplitRows<10240,6144>,
         [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t st){pquant_pair_split(x,w.first,*w.second,out,*ws,st,w.policy,w.second_policy);},
         [](LinearPolicy p,int first,int last){return pquant_pair_capacity(4096,12288,5120,first,last,allows_a4(p));},12288};
        static const SplitShape gdn_tp2{2048,5120,kSplitRows<5120,3072>,
         [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t st){pquant_pair_split(x,w.first,*w.second,out,*ws,st,w.policy,w.second_policy);},
         [](LinearPolicy p,int first,int last){return pquant_pair_capacity(2048,6144,5120,first,last,allows_a4(p));},6144};
        const std::array shapes{&attention,&attention_tp2,&gdn,&gdn_tp2};return match(shapes,weights,rows);
    }
    if (weights.second)
        throw std::invalid_argument("linear_split: unsupported paired weight formats");
    switch (weights.first.qtype) {
    case QType::BF16: {
        static const auto launch_bf16_segments = [](const Tensor& x, Weights weights,
                                                    std::span<const Tensor> outputs, MemoryArena*,
                                                    cudaStream_t stream) {
            std::uint64_t row_offset = 0;
            for (const auto& out_const : outputs) {
                Weight sub             = weights.first;
                sub.n                  = out_const.ne[0];
                sub.shape[0]           = sub.n;
                sub.padded_shape[0]    = sub.n;
                sub.qdata              = static_cast<const std::byte*>(weights.first.qdata) +
                            row_offset * std::size_t(weights.first.k) * sizeof(std::uint16_t);
                sub.payload_bytes      = std::uint64_t(sub.n) * weights.first.k * sizeof(std::uint16_t);
                Tensor out             = out_const;
                detail::bf16_dispatch(x, sub, out, weights.policy, stream);
                row_offset += static_cast<std::uint64_t>(sub.n);
            }
        };
        static const SplitShape attn_k2048{9216, 2048, kSplitRows<4096, 512, 4096, 512>,
                                           launch_bf16_segments};
        static const SplitShape attn_k2048_tp2{4608, 2048, kSplitRows<2048, 256, 2048, 256>,
                                               launch_bf16_segments};
        static const SplitShape gdn_k2048{12288, 2048, kSplitRows<8192, 4096>,
                                          launch_bf16_segments};
        static const SplitShape gdn_k2048_tp2{6144, 2048, kSplitRows<4096, 2048>,
                                              launch_bf16_segments};
        const std::array shapes{
#if SHIFTER_NATIVE_TARGET_SPARK
            &kBf16SplitN20480K1536,
            &kBf16SplitN288K4096,
            &kBf16SplitN1152K2560,
            &kBf16SplitN7296K2560,
            &kBf16SplitN640K2560,
#endif
            &kBf16SplitN1152K2560ThreeOutput,
            &kBf16SplitN1664K2560,
            &kBf16SplitN13952K2560,
            &kBf16SplitN14336K5120,
            &attn_k2048,
            &attn_k2048_tp2,
            &gdn_k2048,
            &gdn_k2048_tp2};
        return match(shapes, weights, rows);
    }
    case QType::PQ_INT8_CHANNEL_BF16: {
        static const SplitShape attention{14336,5120,kSplitRows<6144,1024,6144,1024>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy policy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,14336,5120,first,last);}};
        static const SplitShape attention_tp2{7168,5120,kSplitRows<3072,512,3072,512>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,7168,5120,first,last);}};
        static const SplitShape gdn{16384,5120,kSplitRows<10240,6144>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy policy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,16384,5120,first,last);}};
        static const SplitShape gdn_tp2{8192,5120,kSplitRows<5120,3072>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,8192,5120,first,last);}};
        static const SplitShape attention35{9216,2048,kSplitRows<4096,512,4096,512>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,9216,2048,first,last);}};
        static const SplitShape gdn35{12288,2048,kSplitRows<8192,4096>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,12288,2048,first,last);}};
        static const SplitShape attention35_tp2{4608,2048,kSplitRows<2048,256,2048,256>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,4608,2048,first,last);}};
        static const SplitShape gdn35_tp2{6144,2048,kSplitRows<4096,2048>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,cudaStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,6144,2048,first,last);}};
        const std::array shapes{&attention,&attention_tp2,&gdn,&gdn_tp2,
                                &attention35,&gdn35,&attention35_tp2,&gdn35_tp2};
        return match(shapes,weights,rows);
    }
    default:
        throw std::invalid_argument("linear_split: unsupported weight format");
    }
}
} // namespace

const SplitShape& select_split_shape(ProjectionProfile weights,
                                     std::span<const std::int32_t> output_rows) {
    return select(weights, output_rows);
}

const SplitShape& select_split_shape(ProjectionProfile weights, std::span<const Tensor> outputs) {
    return select(weights,
                  outputs | std::views::transform([](const Tensor& t) { return t.ne[0]; }));
}
} // namespace shifter_native::ops::detail::linear_split
