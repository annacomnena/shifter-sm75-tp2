// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/linear/pquant/balanced_three.h"
#include "shifter_quant/cuda/balanced_three_launch.cuh"
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
#include "shifter/kernels/cuda/linear/pquant/sm75_cutlass.h"
#endif
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
namespace shifter_native::ops::detail {
namespace balanced_three {
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
template <int Mode>
__global__ void sm75_finish_kernel(const float* __restrict__ tmp0, const float* __restrict__ tmp1,
                                   const float* __restrict__ tmp2,
                                   const float* __restrict__ sa,
                                   const float* __restrict__ weight_sum_scale,
                                   const bf* __restrict__ output_scale, float* __restrict__ gate,
                                   bf* __restrict__ output, int t, int n, int domain_rows,
                                   int row_base, int k, bool compact) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(t) * domain_rows;
    if (idx >= total) return;
    const int token = static_cast<int>(idx / domain_rows);
    const int local_row = static_cast<int>(idx % domain_rows);
    const int row = row_base + local_row;
    const std::size_t scale_index =
        compact ? std::size_t(row) : std::size_t(row / 128) * (128 + k) + (row % 128);
    const float co = __bfloat162float(output_scale[scale_index]);
    const float sw2 = co * weight_sum_scale[row];
    const float scale0 = (sa[token] / sa[t + token]) * (co / co);
    const float scale1 = (sa[t + token] / sa[2 * t + token]) * (co / sw2);
    const float scale2 = sa[2 * t + token] * sw2;
    // Same five operations in the same order as the two-pass form. The rn
    // intrinsics keep the compiler from contracting them into FMAs, so folding
    // the intermediate round trip out is bit exact rather than merely close.
    const float product = __fmul_rn(__fadd_rn(
        __fmul_rn(__fadd_rn(__fmul_rn(tmp0[idx], scale0), tmp1[idx]), scale1), tmp2[idx]), scale2);
    if constexpr (Mode == 2) {
        const int half = n / 2;
        if (row < half) {
            gate[std::size_t(token) * half + row] = product;
        } else {
            const std::size_t out_idx = std::size_t(token) * half + (row - half);
            const float g = gate[out_idx];
            output[out_idx] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * product);
        }
    } else if constexpr (Mode == 1) {
        const std::size_t out_idx = std::size_t(token) * n + row;
        output[out_idx] = __float2bfloat16_rn(__fadd_rn(product, __bfloat162float(output[out_idx])));
    } else {
        output[std::size_t(token) * n + row] = __float2bfloat16_rn(product);
    }
}

// Fused SwiGLU finish (v4).
//
// Unfused, the gate domain finishes first and stores SiLU's input in `gate`, then
// the up domain finishes, reloads it and multiplies. At t=2048, n=17408 that buffer
// is 71.3 MB, written once and read once per call, 56 layers => 7.99 GB, roughly
// 15.8 ms at the measured 505 GB/s.
//
// Here one thread owns the matching (token, channel) pair, so the gate product stays
// in a register. Nothing is reordered: the scale tuple is a pure function of the
// global output row and the five __fmul_rn/__fadd_rn steps keep their original
// order, so the float feeding SiLU is the same float the unfused path stored.
//
// Layout, taken from allocate() and the unfused kernel rather than from names:
//   * Each domain has its own three S4 planes, domain_rows * t floats each, indexed
//     by off = token * domain_rows + channel.
//   * Domain d uses s.scales + d * 3 * t for its activation scales.
//   * weight_sum_scale and output_scale are indexed by the GLOBAL output row
//     (row_base + channel), where row_base = d * domain_rows.
//   * Mode 2 writes output[token * (n / 2) + channel], NOT token * n: the output
//     holds only the gate-sized half, because the up half is consumed here.
__device__ __forceinline__ float b3_finish_product(
    const float* __restrict__ t0, const float* __restrict__ t1, const float* __restrict__ t2,
    const float* __restrict__ sa, const float* __restrict__ weight_sum_scale,
    const bf* __restrict__ output_scale, int token, int global_row, int t, int k, bool compact,
    std::size_t off) {
    const std::size_t scale_index =
        compact ? std::size_t(global_row)
                : std::size_t(global_row / 128) * (128 + k) + (global_row % 128);
    const float co     = __bfloat162float(output_scale[scale_index]);
    const float sw2    = co * weight_sum_scale[global_row];
    const float scale0 = (sa[token] / sa[t + token]) * (co / co);
    const float scale1 = (sa[t + token] / sa[2 * t + token]) * (co / sw2);
    const float scale2 = sa[2 * t + token] * sw2;
    return __fmul_rn(__fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(t0[off], scale0), t1[off]), scale1),
                              t2[off]),
                     scale2);
}

__global__ void sm75_finish_fused_v4(
    const float* __restrict__ tmp0_gate, const float* __restrict__ tmp1_gate,
    const float* __restrict__ tmp2_gate, const float* __restrict__ tmp0_up,
    const float* __restrict__ tmp1_up, const float* __restrict__ tmp2_up,
    const float* __restrict__ sa_gate, const float* __restrict__ sa_up,
    const float* __restrict__ weight_sum_scale, const bf* __restrict__ output_scale,
    bf* __restrict__ output, int t, int n, int domain_rows, int k, bool compact) {
    const std::size_t pair_idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total    = std::size_t(t) * domain_rows;
    if (pair_idx >= total) return;

    const int token   = static_cast<int>(pair_idx / domain_rows);
    const int channel = static_cast<int>(pair_idx % domain_rows);
    // Both domains share this offset: their planes have identical geometry.
    const std::size_t off = pair_idx;
    // Global weight rows: gate is domain 0, up is domain 1.
    const int gate_row = channel;
    const int up_row   = domain_rows + channel;

    const float g = b3_finish_product(tmp0_gate, tmp1_gate, tmp2_gate, sa_gate, weight_sum_scale,
                                      output_scale, token, gate_row, t, k, compact, off);
    const float u = b3_finish_product(tmp0_up, tmp1_up, tmp2_up, sa_up, weight_sum_scale,
                                      output_scale, token, up_row, t, k, compact, off);
    // Same epilogue as the unfused up branch: SiLU(gate) * up, rounded once to bf16.
    // Mode 2 stores into the gate-sized half, so the stride is domain_rows (n / 2).
    const std::size_t out_idx = std::size_t(token) * domain_rows + channel;
    output[out_idx] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
}
#endif

template<class Arena> Scratch allocate(Arena& arena,int n,int k,int t,int domains,bool needs_gate){
 const int kc=(k/8+255)/256*256,kt=k+2*kc;
 auto bytes=[&](size_t count){return arena.alloc_bytes(count,256).data;};
 return {(unsigned char*)bytes(size_t(domains)*t*kt/2),(float*)bytes(size_t(domains)*3*t*4),needs_gate ? static_cast<float*>(bytes(size_t(n/2)*t*sizeof(float))) : nullptr};
}
void validate(const Weight& w) {
    const auto aligned = [](const void* pointer) {
        return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
    };
    const bool valid_layout = w.layout == QuantLayout::PquantChannelM128 ||
                             (w.layout == kBalancedTiledLayout && w.shi_three_aux);
    if (!valid_layout || w.qtype != QType::PQ_INT4_G8_INT4_BF16 ||
        w.ndim != 2 || w.n <= 0 || w.n % 128 || w.k <= 0 || w.k % 512 || w.k > 32768 ||
        w.shape[0] != w.n || w.shape[1] != w.k ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k ||
        w.scale_dtype != DType::BF16 || (w.scale_nb[1] != 256 && w.scale_nb[1] != 2LL * (128 + w.k)) ||
        !aligned(w.qdata) || !aligned(w.qhigh) || !aligned(w.scales) ||
        !aligned(w.pre_rotation_scales) || !aligned(w.rotation_signs))
        throw std::invalid_argument("balanced 3P requires packed SHI4 G8 H512 operands");
}
}
bool supports_balanced_three_stage_wide(const Weight& w, int operation, int max_tokens,
                                        const cudaDeviceProp& device) {
    using namespace balanced_three;
    if (device.major < 8 || max_tokens < wide_min_tokens ||
        w.qtype != QType::PQ_INT4_G8_INT4_BF16 || w.layout != QuantLayout::PquantChannelM128 ||
        !w.pre_rotation_scales || w.scale_nb[1] != 256 || w.n <= 0 || w.n % BalancedTile::Rows)
        return false;
    if (operation == 2)
        return w.k == 5120 && (w.n / 2) % BalancedTile::Rows == 0 && w.scale_ne[3] == w.n / 2 &&
               device.sharedMemPerBlockOptin >= sizeof(PairedSwiGluShared<ThreeStageWideSchedule>);
    return operation == 1 && w.k == 17408 && w.scale_ne[3] == w.n &&
           device.sharedMemPerBlock >= sizeof(ProductOperands<ThreeStageWideSchedule, 1>);
}
void prepare_balanced_tiled_weight(Weight& w, void* scratch, std::size_t bytes, cudaStream_t stream) {
    balanced_three::validate(w);
    const auto elements = std::size_t(w.n)*w.k;
    const auto base_bytes = elements/2, high_bytes = elements/16;
    const auto* base = static_cast<const unsigned char*>(w.qdata);
    const auto* high = static_cast<const unsigned char*>(w.qhigh);
    if (w.layout != QuantLayout::PquantChannelM128 || !w.shi_three_aux ||
        base != w.payload || high != base+base_bytes || w.payload_bytes < base_bytes+high_bytes ||
        !scratch || bytes < base_bytes+high_bytes)
        throw std::invalid_argument("balanced tiling requires complete, prepared packed planes");
    const dim3 grid(w.n/BalancedTile::Rows,w.k/BalancedTile::Columns);
    auto* dest = static_cast<unsigned char*>(scratch);
    pack_balanced_tiles<2><<<grid,128,0,stream>>>(base,dest,w.k);
    pack_balanced_tiles<16><<<grid,128,0,stream>>>(high,dest+base_bytes,w.k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<unsigned char*>(base), dest, base_bytes+high_bytes,
                               cudaMemcpyDeviceToDevice,stream));
    w.layout = kBalancedTiledLayout;
}
DeviceBuffer balanced_three_prepare(const Weight& w,cudaStream_t stream){
 balanced_three::validate(w);
 int device;CUDA_CHECK(cudaGetDevice(&device));
 DeviceBuffer aux(Device::cuda(device),size_t(w.n)*w.k/16+size_t(w.n)*sizeof(float));
 balanced_three::full_weight_sum<<<w.n,512,size_t(w.k/8)*sizeof(float),stream>>>((const unsigned char*)w.qdata,(const unsigned char*)w.qhigh,(unsigned char*)aux.data(),w.n,w.k,4);
 CUDA_CHECK(cudaGetLastError());return aux;
}
std::size_t balanced_three_workspace_bytes(int n,int k,int t){
    WorkspaceLayoutBuilder b;
    balanced_three::allocate(b,n,k,t,2,true);
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
    // The folded path keeps three float planes of the widest domain resident.
    // Pass 3 writes its own plane so the elementwise fold between passes 2 and 3
    // no longer has to copy in place to free one.
    (void)b.alloc_bytes(std::size_t(n) * t * sizeof(float), 256);
    (void)b.alloc_bytes(std::size_t(n) * t * sizeof(float), 256);
    (void)b.alloc_bytes(std::size_t(n) * t * sizeof(float), 256);
#endif
    return b.peak_bytes()+256;
}
void balanced_three_projection(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& arena,cudaStream_t stream,int op){
 using namespace balanced_three;validate(w);
 if(!w.shi_three_aux||op<0||op>2)throw std::invalid_argument("balanced 3P requires prepared model-owned auxiliary");
 const bool compact=w.scale_nb[1]==256;
 // The compact layout carries the row extent of a scale domain. An
 // expanded gate/up view receives the domain boundary from its fused role.
 const int domain_rows=compact?w.scale_ne[3]:(op==2?w.n/2:w.n);
 if(domain_rows<=0||w.n%domain_rows||w.n/domain_rows>2||domain_rows%128)throw std::invalid_argument("balanced 3P domain geometry");
 auto scope = arena.scope();
 const ProjectionOperands operands{w.qdata, w.qhigh, w.shi_three_aux, w.scales,
     w.pre_rotation_scales, w.rotation_signs, w.shi_three_base_clip, w.shi_three_sum_clip,
     w.n, w.k, w.layout == kBalancedTiledLayout, w.shi_three_stage_wide};
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
 if (!operands.tiled && x.ne[1] >= 128 && (domain_rows % 8) == 0 && (w.k % 256) == 0) {
     const int t = x.ne[1];
     const int k = w.k;
     const int kc = (k / 8 + 255) / 256 * 256;
     const int kt = k + 2 * kc;
     const int domains = w.n / domain_rows;
     auto s = allocate(arena, w.n, k, t, domains, op == 2);
     auto* tmp0 = static_cast<float*>(arena.alloc_bytes(std::size_t(domain_rows) * t * sizeof(float), 256).data);
     auto* tmp1 = static_cast<float*>(arena.alloc_bytes(std::size_t(domain_rows) * t * sizeof(float), 256).data);
     // Pass 3 gets its own plane so the elementwise fold between passes 2 and 3
     // does not have to copy in place to free one for it.
     auto* tmp2 = static_cast<float*>(arena.alloc_bytes(std::size_t(domain_rows) * t * sizeof(float), 256).data);
     const auto* input = static_cast<const bf*>(x.data);
     const auto* pre_scales = static_cast<const bf*>(w.pre_rotation_scales);
     const auto* signs = static_cast<const bf*>(w.rotation_signs);
     const auto* scales = static_cast<const bf*>(w.scales);
     const auto* qdata = static_cast<const unsigned char*>(w.qdata);
     const auto* qhigh = static_cast<const unsigned char*>(w.qhigh);
     const auto* aux = static_cast<const unsigned char*>(w.shi_three_aux);
     const auto* weight_sum_scale = reinterpret_cast<const float*>(aux + std::size_t(w.n) * k / 16);
     auto* output = static_cast<bf*>(y.data);

     // Fused SwiGLU: run all three S4 passes for both domains, then finish them
     // together so the gate product stays in registers. Costs a second set of tmp
     // planes (2*3*domain_rows*t floats, +142.6 MB at t=2048) and removes the
     // 71.3 MB gate buffer along with both of its round trips.
     static const bool fused_swiglu = [] {
         const char* v = std::getenv("SHIFTER_B3_FUSED_SWIGLU");
         return v && *v == '1';
     }();
     const bool want_fused = fused_swiglu && op == 2 && domains == 2;
     float* tmp_b[3] = {nullptr, nullptr, nullptr};
     if (want_fused) {
         for (int plane = 0; plane < 3; ++plane)
             tmp_b[plane] = static_cast<float*>(
                 arena.alloc_bytes(std::size_t(domain_rows) * t * sizeof(float), 256).data);
     }

     for (int d = 0; d < domains; ++d) {
         const auto* pre = pre_scales + (compact ? std::size_t(2) * d * k : std::size_t(d * domain_rows / 128) * k);
         const auto* ci = compact ? pre - k : scales + std::size_t(d * domain_rows / 128) * (128 + k) + 128;
         const auto launch_prep = [&]<int K>() {
             const auto issue = [&](auto fn, int bytes) {
                 check_cuda(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
                 fn<<<t, 512, bytes, stream>>>(
                     input, ci, s.codes + std::size_t(d) * t * kt / 2, s.scales + std::size_t(d) * 3 * t,
                     t, kc, signs, pre, w.shi_three_base_clip[d], w.shi_three_sum_clip[d], k);
             };
             if constexpr (K == 0) {
                 const int bytes = 3 * k + 16 * int(sizeof(float));
                 if (w.shi_three_base_clip[d] > 0) issue(prepare<0, true, true>, bytes);
                 else issue(prepare<0, true, false>, bytes);
             } else {
                 if (w.shi_three_base_clip[d] > 0) {
                     if (t >= 512) issue(prepare<K, true, true, true>, preparation_shared_bytes<K, true, true, true>);
                     else issue(prepare<K, true, true>, preparation_shared_bytes<K, true, true>);
                 } else {
                     issue(t >= 512 ? resident_preparation<K>() : prepare<K, true, false>, preparation_shared_bytes<K>);
                 }
             }
         };
         switch (k) {
         case 5120: launch_prep.template operator()<5120>(); break;
         case 6144: launch_prep.template operator()<6144>(); break;
         case 8704: launch_prep.template operator()<8704>(); break;
         case 17408: launch_prep.template operator()<17408>(); break;
         default: launch_prep.template operator()<0>(); break;
         }
         // Diagnostic: SHIFTER_B3_TRACE_K reports which template the switch picked.
         // The generic K=0 path measured 542.7 us against 210.9 us for the specialised
         // one, so which k falls through to default decides whether this is a missed
         // case or a shape that genuinely cannot be specialised.
         if (std::getenv("SHIFTER_B3_TRACE_K")) {
             const int bucket =
                 (k == 5120 || k == 6144 || k == 8704 || k == 17408) ? k : 0;
             std::fprintf(stderr, "[b3] k=%d t=%d n=%d op=%d compact=%d -> prepare<%d>\n", k, t, w.n,
                          op, int(compact), bucket);
         }
         const int row_base = d * domain_rows;
         const unsigned char* a_dom = s.codes + std::size_t(d) * t * kt / 2;
         const float* sa_dom = s.scales + std::size_t(d) * 3 * t;
         // Under fusion domain 0 writes the extra plane set so both halves survive
         // past the loop; domain 1 uses the normal set and finishes immediately.
         float* g0 = (want_fused && d == 0) ? tmp_b[0] : tmp0;
         float* g1 = (want_fused && d == 0) ? tmp_b[1] : tmp1;
         float* g2 = (want_fused && d == 0) ? tmp_b[2] : tmp2;
         const bool ok0 = sm75_s4_gemm_strided(
             a_dom, kt, qdata + std::size_t(row_base) * k / 2, k, g0, domain_rows, t, domain_rows, k, stream);
         const bool ok1 = ok0 && sm75_s4_gemm_strided(
             a_dom + k / 2, kt, qhigh + std::size_t(row_base) * (k / 8) / 2, k / 8,
             g1, domain_rows, t, domain_rows, k / 8, stream);
         if (!ok1) {
             throw std::runtime_error("SM75 balanced_three CUTLASS S4 launch failed");
         }
         const std::size_t total_elems = std::size_t(t) * domain_rows;
         const int blocks = static_cast<int>((total_elems + 255) / 256);
         const bool ok2 = sm75_s4_gemm_strided(
             a_dom + (k + kc) / 2, kt, aux + std::size_t(row_base) * (k / 8) / 2, k / 8,
             g2, domain_rows, t, domain_rows, k / 8, stream);
         if (!ok2) {
             throw std::runtime_error("SM75 balanced_three CUTLASS S4 pass 2 launch failed");
         }
         if (want_fused) {
             // Domain 0 has already staged its planes; wait for domain 1 and finish both.
             if (d == 1) {
                 const float* sa_gate = s.scales;           // domain 0
                 const float* sa_up   = s.scales + std::size_t(1) * 3 * t;  // domain 1
                 sm75_finish_fused_v4<<<blocks, 256, 0, stream>>>(
                     tmp_b[0], tmp_b[1], tmp_b[2], g0, g1, g2, sa_gate, sa_up, weight_sum_scale,
                     scales, output, t, w.n, domain_rows, k, compact);
                 if (std::getenv("SHIFTER_B3_TRACE_LAUNCH"))
                     std::fprintf(stderr,
                                  "[b3] launch sm75_finish_fused_v4 t=%d n=%d domain_rows=%d "
                                  "blocks=%d gate_planes=%p up_planes=%p\n",
                                  t, w.n, domain_rows, blocks, (void*)tmp_b[0], (void*)g0);
             }
             continue;
         }
         if (op == 2) {
             sm75_finish_kernel<2><<<blocks, 256, 0, stream>>>(
                 tmp0, tmp1, tmp2, sa_dom, weight_sum_scale, scales, s.result, output, t, w.n, domain_rows, row_base, k, compact);
         } else if (op == 1) {
             sm75_finish_kernel<1><<<blocks, 256, 0, stream>>>(
                 tmp0, tmp1, tmp2, sa_dom, weight_sum_scale, scales, nullptr, output, t, w.n, domain_rows, row_base, k, compact);
         } else {
             sm75_finish_kernel<0><<<blocks, 256, 0, stream>>>(
                 tmp0, tmp1, tmp2, sa_dom, weight_sum_scale, scales, nullptr, output, t, w.n, domain_rows, row_base, k, compact);
         }
     }
     check_cuda(cudaGetLastError());
     return;
 }
#endif
 launch_projection(static_cast<const bf*>(x.data), operands, static_cast<bf*>(y.data),
     x.ne[1], domain_rows, compact, op, stream, [&](bool needs_gate) {
         return allocate(arena, w.n, w.k, x.ne[1], w.n / domain_rows, needs_gate);
     });
}
}
