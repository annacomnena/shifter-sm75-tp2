// SPDX-License-Identifier: Apache-2.0
// Ampere baseline: identical static SHI4 quantization, two native S4 products.
// E0M3 encodes integers -7..7 in sign/magnitude; MMA S4 uses two's complement.
#include "shifter/kernels/cuda/linear/pquant/a4.h"
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"
#endif
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include <stdexcept>
#include "shifter_quant/cuda/static_shi4_s4.cuh"
namespace shifter_native::ops::detail {
namespace {
using namespace ampere_shi4;
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
__global__ void static_shi4_combine_kernel(const float* __restrict__ base,
                                           const float* __restrict__ tail,
                                           const float* __restrict__ scale,
                                           const __nv_bfloat16* __restrict__ panels,
                                           float* __restrict__ result,
                                           int n, int k, int t, int domains, int d) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int nr = n / domains;
    const std::size_t total = std::size_t(t) * nr;
    if (idx >= total) return;
    const int token = static_cast<int>(idx / nr);
    const int local_row = static_cast<int>(idx % nr);
    const int row = d * nr + local_row;
    const float co = __bfloat162float(panels[std::size_t(row / 128) * (128 + k) + (row % 128)]);
    const float v = (base[idx] * scale[d * 2 * t + token] + tail[idx] * scale[(d * 2 + 1) * t + token]) * co;
    result[std::size_t(token) * n + row] = v;
}
#endif
template<class Arena> Scratch allocate(Arena& arena,int n,int k,int t) {
 auto bytes=[&](size_t count){return arena.alloc_bytes(count,256).data;};
 const auto sizes = scratch_sizes(n, k, t, (n == 34816 || n == 17408) ? 2 : 1);
 return {static_cast<float*>(bytes(sizes[0])), static_cast<float*>(bytes(sizes[1])),
         static_cast<float*>(bytes(sizes[2])), static_cast<unsigned char*>(bytes(sizes[3]))};
}
[[noreturn]] void unsupported(){throw std::runtime_error("Ampere: this legacy E0M3/triple projection is not implemented; select static SHI4 two-product policy");}
}
std::size_t shi4_static_workspace_bytes(int n,int k,int t){
 WorkspaceLayoutBuilder b;allocate(b,n,k,t);
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
 (void)b.alloc_bytes(std::size_t(n) * t * sizeof(float), 256);
 (void)b.alloc_bytes(std::size_t(n) * t * sizeof(float), 256);
#endif
 return b.peak_bytes()+256;
}
void shi4_static_projection(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& arena,cudaStream_t stream,int op){
 if(w.qtype!=QType::PQ_INT4_G8_INT4_BF16||!w.rotation_signs||w.shi_clipping[0]<=0||op<0||op>2||w.k%512||w.n%128)throw std::invalid_argument("Ampere SHI4: incompatible operands");
 auto scope=arena.scope();int t=x.ne[1],domains=(w.n==34816||w.n==17408)?2:1;auto s=allocate(arena,w.n,w.k,t);
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
 if (t >= 32 && (w.k % 256) == 0 && ((w.n / domains) % 8) == 0) {
     const int nr = w.n / domains;
     const int kt = w.k + w.k / 8;
     auto* base_out = static_cast<float*>(arena.alloc_bytes(std::size_t(nr) * t * sizeof(float), 256).data);
     auto* tail_out = static_cast<float*>(arena.alloc_bytes(std::size_t(nr) * t * sizeof(float), 256).data);
     const auto* input = static_cast<const __nv_bfloat16*>(x.data);
     const auto* signs = static_cast<const __nv_bfloat16*>(w.rotation_signs);
     const auto* base_w = static_cast<const unsigned char*>(w.qdata);
     const auto* corr_w = static_cast<const unsigned char*>(w.qhigh);
     const auto* panels = static_cast<const __nv_bfloat16*>(w.scales);
     rotate<<<dim3(w.k / 512, t), 512, 0, stream>>>(input, signs, s.rot, w.k);
     prepare<<<dim3(t, domains), 256, 0, stream>>>(s, panels, w.n, w.k, t, w.shi_clipping[0], w.shi_clipping[1]);
     for (int d = 0; d < domains; ++d) {
         const int row_base = d * nr;
         const unsigned char* a_dom = s.codes + std::size_t(d) * t * kt / 2;
         const bool ok0 = sm75_s4_gemm_strided(
             a_dom, kt, base_w + std::size_t(row_base) * w.k / 2, w.k, base_out, nr, t, nr, w.k, stream);
         const bool ok1 = ok0 && sm75_s4_gemm_strided(
             a_dom + w.k / 2, kt, corr_w + std::size_t(row_base) * (w.k / 8) / 2, w.k / 8,
             tail_out, nr, t, nr, w.k / 8, stream);
         if (!ok1) throw std::runtime_error("SM75 static SHI4 CUTLASS S4 launch failed");
         const std::size_t total = std::size_t(t) * nr;
         static_shi4_combine_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
             base_out, tail_out, s.scale, panels, s.result, w.n, w.k, t, domains, d);
     }
     finish<<<(std::size_t(op == 2 ? w.n / 2 : w.n) * t + 255) / 256, 256, 0, stream>>>(
         s.result, static_cast<__nv_bfloat16*>(y.data), w.n, t, op);
     CUDA_CHECK(cudaGetLastError());
     return;
 }
#endif
 CUDA_CHECK(launch(static_cast<const __nv_bfloat16*>(x.data),
     static_cast<const __nv_bfloat16*>(w.rotation_signs), static_cast<const unsigned char*>(w.qdata),
     static_cast<const unsigned char*>(w.qhigh), static_cast<const __nv_bfloat16*>(w.scales),
     static_cast<__nv_bfloat16*>(y.data), s, w.n, w.k, t, domains, w.shi_clipping[0],
     w.shi_clipping[1], op, stream));
}
std::size_t pquant_g8_double_bytes(int n,int k,int t){return shi4_static_workspace_bytes(n,k,t);}
void pquant_g8_double(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int){unsupported();}
void pquant_a4(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int){unsupported();}
std::size_t shi4_three_workspace_bytes(int n,int k,int t){return shi4_static_workspace_bytes(n,k,t);}
void shi4_three_projection(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int){unsupported();}
void shi4_three_projection_with_clipping(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int,float,float){unsupported();}
bool shi4_rtx5090_3p_operands(const Weight&, int) { return false; }
DeviceBuffer shi4_three_prepare(const Weight&,cudaStream_t){unsupported();}

}
