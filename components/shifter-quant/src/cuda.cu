// SPDX-License-Identifier: Apache-2.0
#include "cuda_internal.cuh"
#include "e0m3_internal.cuh"
#if SHIFTER_QUANT_HAS_SM75_CUTLASS
#include "sm75_cutlass.h"
#endif
#include "shifter_quant/cuda.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef __linux__
#include <dlfcn.h>
#endif
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

struct DeviceCodec {
    int bits, group, group_bits, group_signed, append, shift, drop, saturate, lo, hi, block_bytes,
        block_elements, group_log, block_log;
};
using E0Function = int (*)(const unsigned char *, const unsigned char *, float *, int, int, int,
                           void *);
struct PreparedSHI {
    unsigned char *base = nullptr, *correction = nullptr, *sums = nullptr;
    uint2 *token_base = nullptr;
    float *sum_scale = nullptr;
};
struct shq_cuda_plan {
    int device = 0, major = 0, minor = 0, n = 0, k = 0, tile = 256, activation = 8;
    uint32_t cap = 0;
    int passes = 2, activation_append = 2, execution = 0, variant = 0;
    std::string implementation;
    float clip = 1;
    bool phased = false;
    DeviceCodec codec{};
    unsigned char *packed = nullptr;
    float *co = nullptr, *ci = nullptr;
    uint16_t *signs = nullptr;
    size_t resident = 0;
    std::vector<shq_scale_segment> segments;
    std::vector<float> clips;
    std::vector<PreparedSHI> prepared;
    cublasHandle_t blas = nullptr;
    E0Function e0 = nullptr;
    bool sm75_s4 = false, sm75_s8 = false;
    bool shared_g8_prep = false, shared_a8_prep = false;
    TripleGemm double_gemm = nullptr, triple_gemm = nullptr, small_triple_gemm = nullptr, token_q2_gemm = nullptr;
#ifdef __linux__
    void *module = nullptr;
#endif
    ~shq_cuda_plan() {
        shq_detail::DeviceScope scope(device);
#ifdef __linux__
        if (module)
            dlclose(module);
#endif
        if (blas)
            cublasDestroy(blas);
        for (auto &w : prepared) {
            cudaFree(w.base);
            cudaFree(w.correction);
            cudaFree(w.sums);
            cudaFree(w.sum_scale);
            cudaFree(w.token_base);
        }
        cudaFree(packed);
        cudaFree(co);
        cudaFree(ci);
        cudaFree(signs);
    }
};
namespace {
size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
float word(uint16_t u) {
    uint32_t b = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

__device__ int field(const unsigned char *p, int i, int bits) {
    if (!bits)
        return 0;
    int bit = i * bits;
    unsigned v = p[bit / 8];
    if (bit % 8 + bits > 8)
        v |= unsigned(p[bit / 8 + 1]) << 8;
    return (v >> (bit % 8)) & ((1 << bits) - 1);
}
__device__ int signed_code(int v, int bits) { return (v ^ (1 << (bits - 1))) - (1 << (bits - 1)); }
__device__ int operand(const unsigned char *p, int index, DeviceCodec c) {
    const auto *block = p + size_t(index >> c.block_log) * c.block_bytes;
    int q = signed_code(field(block, index & (c.block_elements - 1), c.bits), c.bits);
    int state = field(block + c.block_elements * c.bits / 8,
                      (index & (c.block_elements - 1)) >> c.group_log, c.group_bits),
        v;
    if (c.shift) {
        v = (q * (1 << c.append) + (state & ((1 << c.append) - 1))) * (1 << (state >> c.append));
    } else
        v = q * (1 << c.append) + (c.group_signed ? signed_code(state, c.group_bits) : state);
    int div = 1 << c.drop;
    v = v >= 0 ? v >> c.drop : -((-v + div - 1) >> c.drop);
    return c.saturate ? max(c.lo, min(c.hi, v)) : v;
}
__device__ float load(const void *p, size_t i, int dtype) {
    return dtype == 0   ? static_cast<const float *>(p)[i]
           : dtype == 1 ? __half2float(static_cast<const __half *>(p)[i])
                        : __bfloat162float(static_cast<const __nv_bfloat16 *>(p)[i]);
}
__global__ void rotate(const void *input, int dtype, float *output, const uint16_t *signs, int k,
                       int tokens) {
    __shared__ float v[512];
    int col = blockIdx.x * 512 + threadIdx.x, t = blockIdx.y;
    v[threadIdx.x] =
        load(input, size_t(t) * k + col, dtype) * (signs && signs[col] == 0xbf80 ? -1.f : 1.f);
    __syncthreads();
    if (signs) {
        for (int s = 1; s < 512; s *= 2) {
            float a = v[threadIdx.x], b = v[threadIdx.x ^ s];
            __syncthreads();
            v[threadIdx.x] = (threadIdx.x & s) ? b - a : a + b;
            __syncthreads();
        }
    }
    output[size_t(t) * k + col] = v[threadIdx.x] * (signs ? 0.04419417382415922f : 1.f);
}
// A warp owns one H512 block. The first five butterflies exchange lanes;
// the remaining four exchange registers within a lane.
__device__ __forceinline__ void signed_h512(const void *input, int dtype, const uint16_t *signs,
                                            int col, size_t first, int lane, float (&v)[16]) {

#pragma unroll
    for (int j = 0; j < 16; ++j)
        v[j] = load(input, first + j * 32, dtype) * (signs[col + j * 32] == 0xbf80 ? -1.f : 1.f);
#pragma unroll
    for (int step = 1; step < 32; step *= 2)
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, v[j], step);
            v[j] = lane & step ? other - v[j] : v[j] + other;
        }
#pragma unroll
    for (int step = 1; step < 16; step *= 2)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & step)) {
                float left = v[j], right = v[j + step];
                v[j] = left + right;
                v[j + step] = left - right;
            }
}
template <bool Peaks = false>
__global__ void rotate_scaled(const void *input, int dtype, float *z, const uint16_t *signs,
                              const float *ci, int k, float *peaks = nullptr) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (warp >= k / 512)
        return;
    int lane = threadIdx.x % 32, col = warp * 512 + lane;
    size_t first = size_t(blockIdx.y) * k + col;
    float v[16];
    signed_h512(input, dtype, signs, col, first, lane, v);
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float value = (v[j] * 0.04419417382415922f) * ci[col + j * 32];
        z[first + j * 32] = value;
        if constexpr (Peaks)
            peak = fmaxf(peak, fabsf(value));
    }
    if constexpr (Peaks) {
        for (int d = 16; d; d /= 2)
            peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, d));
        if (!lane)
            peaks[size_t(blockIdx.y) * (k / 512) + warp] = peak;
    }
}

// One CTA per H512 block for GEMV. Evaluate butterflies in the same order
// as signed_h512, then emit a peak for the token-wide quantizer.
__global__ void token_h512(const void *input, int dtype, float *z, const uint16_t *signs,
                           const float *ci, float *peaks) {
    __shared__ float tile[512];
    int tid=threadIdx.x, col=blockIdx.x*512+tid;
    float v[4];
#pragma unroll
    for(int j=0;j<4;++j) {
        v[j]=load(input,col+128*j,dtype)*(signs[col+128*j]==0xbf80 ? -1.f : 1.f);
#pragma unroll
        for(int d=1;d<32;d*=2) {
            float other=__shfl_xor_sync(0xffffffff,v[j],d);
            v[j]=tid&d ? other-v[j] : v[j]+other;
        }
    }
#pragma unroll
    for(int d=32;d<=64;d*=2) {
#pragma unroll
        for(int j=0;j<4;++j) tile[tid+j*128]=v[j];
        __syncthreads();
#pragma unroll
        for(int j=0;j<4;++j) {
            float other=tile[(tid^d)+j*128];
            v[j]=tid&d ? other-v[j] : v[j]+other;
        }
        __syncthreads();
    }
    float x0=v[0]+v[1], x1=v[0]-v[1], x2=v[2]+v[3], x3=v[2]-v[3];
    v[0]=x0+x2; v[1]=x1+x3; v[2]=x0-x2; v[3]=x1-x3;
    float peak=0;
#pragma unroll
    for(int j=0;j<4;++j) {
        float val=(v[j]*0.04419417382415922f)*ci[col+j*128];
        z[col+j*128]=val; peak=fmaxf(peak,fabsf(val));
    }
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,d));
    if(tid%32==0) tile[tid/32]=peak;
    __syncthreads();
    if(tid==0) peaks[blockIdx.x]=fmaxf(fmaxf(tile[0],tile[1]),fmaxf(tile[2],tile[3]));
}
__global__ void token_a8(const float *z,const float *peaks,signed char *a,float *scales,int *counts,int k,float clip) {
    __shared__ float scale;
    if(threadIdx.x<32) {
        float v=0;
        for(int i=threadIdx.x;i<k/512;i+=32) v=fmaxf(v,peaks[i]);
        for(int d=16;d;d/=2) v=fmaxf(v,__shfl_down_sync(0xffffffff,v,d));
        if(!threadIdx.x) {
            scale=fmaxf(v*clip/127,1e-30f);
            if(!blockIdx.x) { scales[0]=scale; counts[0]=0; }
        }
    }
    __syncthreads();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<k) a[i]=max(-127,min(127,__float2int_rn(z[i]/scale)));
}

__global__ void copy_input(const void *input, int dtype, float *output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = load(input, i, dtype);
}
__global__ void decode_weights(const unsigned char *packed, signed char *w, void *w16,
                               const float *co, DeviceCodec c, int start, int n, int padded, int k,
                               bool bf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded * k)
        return;
    int row = i / k, col = i % k;
    int p = row < n ? operand(packed, (start + row) * k + col, c) : 0;
    if (w)
        w[i] = static_cast<signed char>(p);
    if (w16) {
        if (bf)
            static_cast<__nv_bfloat16 *>(w16)[i] = __float2bfloat16(float(p));
        else
            static_cast<__half *>(w16)[i] = __float2half(float(p));
    }
}
__global__ void scale_input(const float *input, float *z, const float *ci, int count, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        z[i] = input[i] * ci[i % k];
}
__global__ void quantize_input(const float *z, signed char *a, void *a16, float *scales,
                               int *indices, int *counts, float *protected_values, int k,
                               int tokens, int levels, float clip, int cap, bool bf) {
    __shared__ float sums[256], peak, threshold;
    int t = blockIdx.x, tid = threadIdx.x;
    if (cap) {
        float energy = 0;
        for (int j = tid; j < k; j += 256) {
            float x = z[size_t(t) * k + j];
            energy += x * x;
        }
        sums[tid] = energy;
        __syncthreads();
        for (int s = 128; s; s /= 2) {
            if (tid < s)
                sums[tid] += sums[tid + s];
            __syncthreads();
        }
        if (!tid) {
            threshold = 6 * sqrtf(sums[0] / k);
            peak = 0;
            counts[t] = 0;
        }
        __syncthreads();
    } else if (!tid) {
        counts[t] = 0;
    }
    float local_peak = 0;
    for (int j = tid; j < k; j += 256) {
        float x = z[size_t(t) * k + j];
        bool selected = false;
        if (cap && fabsf(x) > threshold) {
            int rank = 0;
            for (int other = 0; other < k; ++other) {
                float y = fabsf(z[size_t(t) * k + other]);
                rank += (y > fabsf(x) || (y == fabsf(x) && other < j));
            }
            if (rank < cap) {
                selected = true;
                indices[size_t(t) * cap + rank] = j;
                protected_values[size_t(t) * cap + rank] = x;
                atomicAdd(counts + t, 1);
            }
        }
        if (!selected)
            local_peak = fmaxf(local_peak, fabsf(x));
        // Half/BF16 A16 operands are independent of the A8 protection path.
        if (a16) {
            if (bf)
                static_cast<__nv_bfloat16 *>(a16)[size_t(t) * k + j] = __float2bfloat16(x);
            else
                static_cast<__half *>(a16)[size_t(t) * k + j] = __float2half(x);
        }
    }
    sums[tid] = local_peak;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
        if (tid < s)
            sums[tid] = fmaxf(sums[tid], sums[tid + s]);
        __syncthreads();
    }
    if (!tid) {
        peak = fmaxf(sums[0] * clip / levels, 1e-30f);
        scales[t] = peak;
    }
    __syncthreads();
    for (int j = tid; j < k; j += 256) {
        float x = z[size_t(t) * k + j];
        bool selected = false;
        if (cap && fabsf(x) > threshold) {
            for (int r = 0; r < counts[t]; ++r)
                selected |= indices[size_t(t) * cap + r] == j;
        }
        a[size_t(t) * k + j] =
            selected
                ? 0
                : static_cast<signed char>(max(-levels, min(levels, __float2int_rn(x / peak))));
    }
}
__global__ void finish(const int *acc, const float *acc16, float *y, const signed char *w,
                       const float *co, const float *sa, const int *indices, const int *counts,
                       const float *values, int n, int padded, int k, int tokens, int total_n,
                       int begin, int cap, bool a16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * n)
        return;
    int t = i / n, r = i % n;
    float value = a16 ? acc16[size_t(t) * padded + r] : float(acc[size_t(t) * padded + r]) * sa[t];
    if (!a16)
        for (int j = 0; j < counts[t]; ++j)
            value = fmaf(values[size_t(t) * cap + j],
                         float(w[size_t(r) * k + indices[size_t(t) * cap + j]]), value);
    y[size_t(t) * total_n + begin + r] = value * co[begin + r];
}
__device__ int base_code(const unsigned char *p, int index, DeviceCodec c) {
    auto block = p + size_t(index >> c.block_log) * c.block_bytes;
    return signed_code(field(block, index & (c.block_elements - 1), c.bits), c.bits);
}
__device__ int group_code(const unsigned char *p, int index, DeviceCodec c) {
    auto block = p + size_t(index >> c.block_log) * c.block_bytes + c.block_elements * c.bits / 8;
    int r = field(block, (index & (c.block_elements - 1)) >> c.group_log, c.group_bits);
    return c.group_signed ? signed_code(r, c.group_bits) : r;
}
template <bool TwoComp = false>
__device__ unsigned nibble(int q) {
    if constexpr (TwoComp)
        return unsigned(max(-7, min(7, q)) & 15);
    else
        return unsigned(min(7, abs(q)) | (q < 0 ? 8 : 0));
}
template <int Bits, int Group, int Append, int Shift, bool Signed, bool Saturate>
__device__ __forceinline__ void unpack_eight(const unsigned char *packed, int index,
                                             int (&values)[8]) {
    constexpr int GroupBits = Append + Shift, Bytes = 4 * Bits + (32 / Group * GroupBits + 7) / 8;
    const auto *block = packed + size_t(index >> 5) * Bytes;
    int local = index & 31;
    const auto *base = block + local * Bits / 8;
    unsigned long long word = 0;
#pragma unroll
    for (int byte = 0; byte < Bits; ++byte)
        word |= static_cast<unsigned long long>(base[byte]) << (8 * byte);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int raw = int((word >> (j * Bits)) & ((1 << Bits) - 1));
        int q = (raw ^ (1 << (Bits - 1))) - (1 << (Bits - 1));
        int state = field(block + 4 * Bits, (local + j) / Group, GroupBits), value;
        if constexpr (Signed) {
            state = (state ^ (1 << (GroupBits - 1))) - (1 << (GroupBits - 1));
            value = q * (1 << Append) + state;
        } else
            value = (q * (1 << Append) + (state & ((1 << Append) - 1))) * (1 << (state >> Append));
        values[j] = Saturate ? max(-128, min(127, value)) : value;
    }
}
template <int Variant>
__device__ __forceinline__ void compact_eight(const unsigned char *p, int index, DeviceCodec c,
                                              int (&v)[8]) {
    if constexpr (Variant == 1)
        unpack_eight<4, 8, 4, 0, true, true>(p, index, v);
    else if constexpr (Variant == 2)
        unpack_eight<4, 8, 1, 1, false, false>(p, index, v);
    else if constexpr (Variant == 3)
        unpack_eight<5, 8, 1, 1, false, false>(p, index, v);
    else if constexpr (Variant == 4)
        unpack_eight<6, 8, 1, 1, false, false>(p, index, v);
    else if constexpr (Variant == 5) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v[j] = int(static_cast<const signed char *>(static_cast<const void *>(p))[index + j]);
    } else if constexpr (Variant == 6)
        unpack_eight<3, 2, 1, 0, true, false>(p, index, v);
    else if constexpr (Variant == 7)
        unpack_eight<2, 4, 2, 0, true, false>(p, index, v);
    else if constexpr (Variant == 8)
        unpack_eight<3, 8, 3, 0, true, false>(p, index, v);
    else if constexpr (Variant == 11)
        unpack_eight<2, 4, 1, 1, false, false>(p, index, v);
    else if constexpr (Variant == 12)
        unpack_eight<2, 8, 3, 1, false, false>(p, index, v);
    else if constexpr (Variant == 9)
        unpack_eight<2, 8, 2, 2, false, false>(p, index, v);
    else if constexpr (Variant == 10)
        unpack_eight<2, 8, 4, 0, true, false>(p, index, v);
    else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v[j] = operand(p, index + j, c);
    }
}
__device__ __forceinline__ uint2 pack_int8(const int (&v)[8]) {
    uint2 word = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        word.x |= (unsigned(v[j]) & 255) << (8 * j);
        word.y |= (unsigned(v[j + 4]) & 255) << (8 * j);
    }
    return word;
}

__device__ __forceinline__ unsigned plain4_four_int8(unsigned nibbles) {
    const unsigned bytes = __byte_perm(nibbles, 0, 0x1100);
    const unsigned digits = (bytes & 0x000f000fu) | ((bytes >> 4) & 0x0f000f00u);
    return __vsub4(digits ^ 0x08080808u, 0x08080808u);
}

__device__ __forceinline__ uint2 plain4_eight_int8(const unsigned char* packed, int index) {
    const unsigned word = reinterpret_cast<const unsigned*>(packed)[index / 8];
    return {plain4_four_int8(word), plain4_four_int8(word >> 16)};
}

__device__ __forceinline__ unsigned sq4_four_int8(unsigned nibbles, unsigned state) {
    // Duplicate each packed byte, then take its low and high nibble in order.
    const unsigned bytes = __byte_perm(nibbles, 0, 0x1100);
    const unsigned digits = (bytes & 0x000f000fu) | ((bytes >> 4) & 0x0f000f00u);
    const unsigned biased = ((digits ^ 0x08080808u) << 1) | ((state & 1u) * 0x01010101u);
    const unsigned shift = state >> 1;
    return __vsub4(biased << shift, 0x10101010u << shift);
}

__device__ __forceinline__ uint2 sq4_eight_int8(const unsigned char* packed, int index) {
    const auto* block = packed + size_t(index >> 5) * 17;
    const int local = index & 31;
    const auto* q = block + local / 2;
    const unsigned state = (block[16] >> (local / 4)) & 3u;
    return {sq4_four_int8(unsigned(q[0]) | (unsigned(q[1]) << 8), state),
            sq4_four_int8(unsigned(q[2]) | (unsigned(q[3]) << 8), state)};
}
__global__ void decode_sq4_fast(const unsigned char *packed, signed char *out,
                                int begin, int elements, int padded) {
    int index = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (index >= padded)
        return;
    uint2 v{};
    if (index < elements)
        v = sq4_eight_int8(packed, begin + index);
    *reinterpret_cast<uint2 *>(out + index) = v;
}
// Each thread expands one G8 field and writes a single aligned INT8 vector.
template <int Variant>
__global__ void decode_q2_groups(const unsigned char *packed, signed char *out, DeviceCodec codec,
                                 int begin, int elements, int padded) {
    int index = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (index >= padded)
        return;
    int v[8] = {};
    if (index < elements)
        compact_eight<Variant>(packed, begin + index, codec, v);
    *reinterpret_cast<uint2 *>(out + index) = pack_int8(v);
}
// Decode one aligned 32-weight block per lane. A four-byte lookup table
// encodes the signed base levels after the shared append/shift operation.
template <bool Additive>
__global__ void q2_token(const unsigned char *packed, const signed char *a, const float *scales,
                         const float *co, float *out, int k, int begin, int n) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x;
    if (row >= n) return;
    int sum = 0;
    const int blocks = k / 32;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const auto *w = reinterpret_cast<const unsigned short *>(
            packed + (size_t(begin + row)*blocks + b)*10);
        const int groups = w[4];
        const int *x = reinterpret_cast<const int *>(a + b*32);
#pragma unroll
        for (int g=0; g<4; ++g) {
            int state = (groups >> (4*g)) & 15;
            int gain = Additive ? 16 : (4 << (state >> 2));
            int bias = Additive ? ((state^8)-8) : ((state&3) << (state>>2));
            unsigned table = (0x01000302u * gain + 0x01010101u * (128 + bias - 2*gain)) ^ 0x80808080u;
            unsigned selectors = w[g];
            // Spread eight two-bit indices into the eight nibbles used by PRMT.
            selectors = (selectors | (selectors << 8)) & 0x00ff00ffu;
            selectors = (selectors | (selectors << 4)) & 0x0f0f0f0fu;
            selectors = (selectors | (selectors << 2)) & 0x33333333u;
            sum = __dp4a(int(__byte_perm(table,table,selectors)), x[2*g], sum);
            sum = __dp4a(int(__byte_perm(table,table,selectors>>16)), x[2*g+1], sum);
        }
    }
    __shared__ int partial[4];
    for (int d=16; d; d/=2) sum += __shfl_down_sync(0xffffffff,sum,d);
    if (!lane) partial[warp]=sum;
    __syncthreads();
    if (!threadIdx.x)
        out[begin+row] = float(partial[0]+partial[1]+partial[2]+partial[3])*scales[0]*co[begin+row];
}
// Row/warp organization and independent accumulation chains follow the
// Apache-2.0 NInfer integer contraction structure, with descriptor decoding.
template <bool A16, int T, int Variant>
__global__ void compact_linear(const unsigned char *packed, const void *a, const float *ci,
                               int input_dtype, const float *scales, const float *co,
                               const int *indices, const int *counts, const float *protected_values,
                               float *y, DeviceCodec c, int k, int n, int total_n, int begin,
                               int tokens, int cap, bool bf) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= n)
        return;
    int integer[T][4] = {};
    float floating[T][4] = {};
    for (int base = lane * 8; base < k; base += 256) {
        if constexpr (!A16 && (T == 8 || Variant == 2 || Variant == 9 || Variant == 10 || Variant == 13)) {
            uint2 w;
            if constexpr (Variant == 2) {
                w = sq4_eight_int8(packed, (begin + row) * k + base);
            } else if constexpr (Variant == 13) {
                w = plain4_eight_int8(packed, (begin + row) * k + base);
            } else {
                int weights[8];
                compact_eight<Variant>(packed, (begin + row) * k + base, c, weights);
                w = pack_int8(weights);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t < tokens) {
                    auto x = *reinterpret_cast<const int2 *>(static_cast<const signed char *>(a) +
                                                             size_t(t) * k + base);
                    integer[t][0] = __dp4a(int(w.x), x.x, integer[t][0]);
                    integer[t][1] = __dp4a(int(w.y), x.y, integer[t][1]);
                }
            }
            continue;
        }
        int weights[8];
        compact_eight<Variant>(packed, (begin + row) * k + base, c, weights);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (base + j < k) {
                int col = base + j, p = weights[j];
#pragma unroll
                for (int t = 0; t < T; ++t)
                    if (t < tokens) {
                        if constexpr (A16) {
                            float z = load(a, size_t(t) * k + col, input_dtype) * ci[col];
                            float h = bf ? __bfloat162float(__float2bfloat16_rn(z))
                                         : __half2float(__float2half_rn(z));
                            floating[t][j % 4] = fmaf(float(p), h, floating[t][j % 4]);
                        } else
                            integer[t][j % 4] +=
                                p * int(static_cast<const signed char *>(a)[size_t(t) * k + col]);
                    }
            }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
        if (t < tokens) {
            if constexpr (A16) {
                float value = (floating[t][0] + floating[t][1]) + (floating[t][2] + floating[t][3]);
                for (int step = 16; step; step /= 2)
                    value += __shfl_down_sync(0xffffffff, value, step);
                if (!lane)
                    y[size_t(t) * total_n + begin + row] = value * co[begin + row];
            } else {
                int sum = (integer[t][0] + integer[t][1]) + (integer[t][2] + integer[t][3]);
                for (int step = 16; step; step /= 2)
                    sum += __shfl_down_sync(0xffffffff, sum, step);
                if (!lane) {
                    float value = float(sum) * scales[t];
                    for (int i = 0; i < counts[t]; ++i)
                        value =
                            fmaf(protected_values[size_t(t) * cap + i],
                                 float(operand(
                                     packed, (begin + row) * k + indices[size_t(t) * cap + i], c)),
                                 value);
                    y[size_t(t) * total_n + begin + row] = value * co[begin + row];
                }
            }
        }
}
// Compact two-bit base in the 16x8x64 MMA register order for a single token.
__global__ void pack_q2_mma(const unsigned char *bank,uint2 *out,DeviceCodec c,int begin,int n,int k) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*(k/32)) return;
    int lane=i%32, tile=i/32, kb=tile%(k/64);
    int row=begin+16*(tile/(k/64))+lane/4;
    uint2 pair={};
#pragma unroll
    for(int half=0;half<2;++half) {
        unsigned word=0;
#pragma unroll
        for(int j=0;j<16;++j) {
            int col=kb*64+(lane%4)*8+(j/8)*32+j%8;
            word|=(unsigned(base_code(bank,(row+8*half)*k+col,c))&3)<<(2*j);
        }
        if(half) pair.y=word; else pair.x=word;
    }
    out[i]=pair;
}
template <bool TwoComp = false>
__global__ void shi_weights(const unsigned char *p, unsigned char *base, unsigned char *group,
                            int begin, int n, int padded, int k, int kc, DeviceCodec c) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < padded * k / 2) {
        int row = index / (k / 2), col = index % (k / 2) * 2;
        unsigned word = 0;
        for (int j = 0; j < 2; ++j) {
            int q = row < n ? base_code(p, (begin + row) * k + col + j, c) : 0;
            if (c.shift && row < n) {
                int state = group_code(p, (begin + row)*k + col + j, c);
                int shift = state >> 3, correction = (state & 7) << shift;
                q = q * (1 << shift) + (correction >> 3);
            }
            word |= nibble<TwoComp>(q) << (4 * j);
        }
        base[index] = word;
    }
    if (group && index < padded * kc / 2) {
        int row = index / (kc / 2), col = index % (kc / 2) * 2;
        unsigned word = 0;
        for (int j = 0; j < 2; ++j) {
            int r = (row < n && col + j < k / c.group)
                        ? group_code(p, (begin + row) * k + (col + j) * c.group, c)
                        : 0;
            if (c.shift)
                r = ((r & 7) << (r >> 3)) & 7;
            else if (!c.group_signed && c.group_bits == 4)
                r = __float2int_rn(r * 0.5f);
            word |= nibble<TwoComp>(r) << (4 * j);
        }
        group[index] = word;
    }
}
template <bool TwoComp = false>
__device__ int unpack_e0(const unsigned char *p, int i) {
    unsigned v = (p[i / 2] >> (4 * (i % 2))) & 15;
    if constexpr (TwoComp)
        return (v & 8) ? int(v) - 16 : int(v);
    else
        return (v & 8) ? -int(v & 7) : int(v & 7);
}
template <bool TwoComp = false>
__global__ void weight_sums(const unsigned char *base, unsigned char *out, float *scales, int k,
                            int kc, int group) {
    __shared__ float peaks[256], scale;
    int row = blockIdx.x, tid = threadIdx.x;
    const auto *q = base + size_t(row) * k / 2;
    float maximum = 0;
    for (int g = tid; g < k / group; g += 256) {
        int sum = 0;
        for (int j = 0; j < group; ++j)
            sum += unpack_e0<TwoComp>(q, g * group + j);
        maximum = fmaxf(maximum, fabsf(float(sum)));
    }
    peaks[tid] = maximum;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (tid < step)
            peaks[tid] = fmaxf(peaks[tid], peaks[tid + step]);
        __syncthreads();
    }
    if (!tid) {
        scale = fmaxf(peaks[0] / 7, 1e-30f);
        scales[row] = scale;
    }
    __syncthreads();
    for (int pair = tid; pair < kc / 2; pair += 256) {
        unsigned word = 0;
        for (int j = 0; j < 2; ++j) {
            int g = 2 * pair + j, sum = 0;
            if (g < k / group)
                for (int x = 0; x < group; ++x)
                    sum += unpack_e0<TwoComp>(q, g * group + x);
            int code = max(-7, min(7, __float2int_rn(sum / scale)));
            word |= nibble<TwoComp>(code) << (4 * j);
        }
        out[size_t(row) * kc / 2 + pair] = word;
    }
}
__global__ void triple_input(const float *z, signed char *a, signed char *u, float *sums,
                             float *scales, int k, int kc, int group, int append, float clip) {
    __shared__ float peaks[256], scale;
    int t = blockIdx.x, tid = threadIdx.x, radix = 1 << append;
    float maximum = 0;
    for (int j = tid; j < k; j += 256)
        maximum = fmaxf(maximum, fabsf(z[size_t(t) * k + j]));
    peaks[tid] = maximum;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (tid < step)
            peaks[tid] = fmaxf(peaks[tid], peaks[tid + step]);
        __syncthreads();
    }
    if (!tid) {
        scale = fmaxf(peaks[0] * clip / (7 * radix + radix / 2 - 1), 1e-30f);
        scales[t] = scale;
    }
    __syncthreads();
    for (int g = tid; g < kc; g += 256) {
        if (g >= k / group) {
            u[size_t(t) * kc + g] = 0;
            sums[size_t(t) * kc + g] = 0;
            continue;
        }
        float best = INFINITY;
        int selected = 0;
        for (int r = -radix / 2; r < radix / 2; ++r) {
            float error = 0;
            for (int j = 0; j < group; ++j) {
                float v = z[size_t(t) * k + g * group + j] / scale;
                int q = max(-7, min(7, __float2int_rn((v - r) / radix)));
                float d = v - (radix * q + r);
                error = fmaf(d, d, error);
            }
            if (error < best) {
                best = error;
                selected = r;
            }
        }
        int sum = 0;
        for (int j = 0; j < group; ++j) {
            float v = z[size_t(t) * k + g * group + j] / scale;
            int q = max(-7, min(7, __float2int_rn((v - selected) / radix)));
            a[size_t(t) * k + g * group + j] = q;
            sum += q;
        }
        u[size_t(t) * kc + g] = selected;
        sums[size_t(t) * kc + g] = scale * (radix * sum + group * selected);
    }
}
// Each G8 decision stays in one lane, including the four possible activation offsets.
// Neighboring lanes combine their group codes directly into the packed E0M3 operand.
__device__ float row_max(float x, float *shared) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d = 16; d; d /= 2)
        x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, d));
    if (!lane)
        shared[warp] = x;
    __syncthreads();
    if (!warp) {
        x = lane < blockDim.x / 32 ? shared[lane] : 0.f;
        for (int d = 16; d; d /= 2)
            x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, d));
        if (!lane)
            shared[0] = x;
    }
    __syncthreads();
    float result = shared[0];
    __syncthreads();
    return result;
}
__device__ float rotate_row(const void *input, int dtype, const uint16_t *signs, const float *ci,
                            int k, float *local_z) {
    const int t = blockIdx.x, lane = threadIdx.x;
    float peak = 0.f;
    for (int block = lane / 32; block < k / 512; block += blockDim.x / 32) {
        int col = block * 512 + lane % 32;
        float v[16];
        signed_h512(input, dtype, signs, col, size_t(t) * k + col, lane % 32, v);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float scaled = (v[j] * 0.04419417382415922f) * ci[col + 32 * j];
            local_z[col + 32 * j] = scaled;
            peak = fmaxf(peak, fabsf(scaled));
        }
    }
    return peak;
}

__global__ void prepare_rotated_a8(const void *input, int dtype, const uint16_t *signs,
                                   const float *ci, signed char *a, float *scales, int *counts,
                                   int k, float clip) {
    extern __shared__ float local_z[];
    __shared__ float maxima[32];
    float peak = rotate_row(input, dtype, signs, ci, k, local_z);
    float scale = fmaxf(row_max(peak, maxima) * clip / 127.f, 1e-30f);
    if (!threadIdx.x) {
        scales[blockIdx.x] = scale;
        counts[blockIdx.x] = 0;
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x)
        a[size_t(blockIdx.x) * k + j] = max(-127, min(127, __float2int_rn(local_z[j] / scale)));
}

// Match the original nearest-even codes, FMA error reduction and lowest-offset tie rule.
__device__ __forceinline__ unsigned fit_g8(const float *values, int &selected, int &total) {
    float best = INFINITY;
#pragma unroll
    for (int r = -2; r < 2; ++r) {
        float loss = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-7, min(7, __float2int_rn((values[j] - r) * 0.25f)));
            float diff = values[j] - (4 * q + r);
            loss = fmaf(diff, diff, loss);
        }
        if (loss < best) {
            best = loss;
            selected = r;
        }
    }
    unsigned packed = 0;
    total = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q = max(-7, min(7, __float2int_rn((values[j] - selected) * 0.25f)));
        packed |= nibble(q) << (j * 4);
        total += q;
    }
    return packed;
}
template <bool Rotate, bool Chunked = false>
__global__ void prepare_g8_triple(const float *z, unsigned char *base, unsigned char *offset,
                                  unsigned char *correction, float *sums, float *scales,
                                  float *group_scales, int k, int kc, float clip,
                                  const void *input = nullptr, int dtype = 0,
                                  const uint16_t *signs = nullptr, const float *ci = nullptr,
                                  float *chunk_peaks = nullptr) {
    extern __shared__ float local_z[];
    __shared__ float maxima[32];
    int t = Chunked ? blockIdx.y : blockIdx.x, lane = threadIdx.x;
    float peak = 0.f;
    if constexpr (Rotate) {
        peak = rotate_row(input, dtype, signs, ci, k, local_z);
        z = local_z;
    } else {
        z += size_t(t) * k;
        if constexpr (Chunked) {
            const float *peaks = chunk_peaks + size_t(t) * (k / 512);
            for (int j = lane; j < k / 512; j += blockDim.x)
                peak = fmaxf(peak, peaks[j]);
        } else
            for (int j = lane; j < k; j += blockDim.x)
                peak = fmaxf(peak, fabsf(z[j]));
    }
    float scale = fmaxf(row_max(peak, maxima) * clip / 29.f, 1e-30f);
    if (!lane && (!Chunked || !blockIdx.x))
        scales[t] = scale;
    peak = 0;
    int start = Chunked ? blockIdx.x * blockDim.x : 0;
    int end = Chunked ? start + blockDim.x : kc;
    for (int first = start; first < end; first += blockDim.x) {
        int g = first + lane;
        float gs = 0;
        int selected = 0;
        if (g < k / 8) {
            float values[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] = z[g * 8 + j] / scale;
            int total;
            unsigned packed = fit_g8(values, selected, total);
            reinterpret_cast<unsigned *>(base + size_t(t) * k / 2)[g] = packed;
            gs = scale * (4 * total + 8 * selected);
        }
        unsigned code = nibble(selected);
        unsigned neighbor = __shfl_xor_sync(0xffffffffu, code, 1);
        if (g < kc) {
            sums[size_t(t) * kc + g] = gs;
            peak = fmaxf(peak, fabsf(gs));
            if (!(g & 1))
                offset[(size_t(t) * kc + g) / 2] = code | (neighbor << 4);
        }
    }
    if constexpr (Chunked) {
        float block_peak = row_max(peak, maxima);
        if (!lane)
            chunk_peaks[size_t(gridDim.y) * (k / 512) + size_t(t) * gridDim.x + blockIdx.x] =
                block_peak;
        return;
    }
    float group_scale = fmaxf(row_max(peak, maxima) * clip / 7.f, 1e-30f);
    if (!lane)
        group_scales[t] = group_scale;
    for (int pair = lane; pair < kc / 2; pair += blockDim.x) {
        size_t i = size_t(t) * kc + pair * 2;
        int lo = max(-7, min(7, __float2int_rn(sums[i] / group_scale)));
        int hi = max(-7, min(7, __float2int_rn(sums[i + 1] / group_scale)));
        correction[i / 2] = nibble(lo) | (nibble(hi) << 4);
    }
}

__global__ void pack_g8_sums(const float *peaks, const float *sums, unsigned char *packed,
                             float *scales, int count, int kc, float clip) {
    __shared__ float maxima[32];
    int t = blockIdx.y, tid = threadIdx.x;
    float peak = 0;
    for (int j = tid; j < count; j += blockDim.x)
        peak = fmaxf(peak, peaks[size_t(t) * count + j]);
    float scale = fmaxf(row_max(peak, maxima) * clip / 7.f, 1e-30f);
    if (!tid && !blockIdx.x)
        scales[t] = scale;
    int pair = blockIdx.x * blockDim.x + tid;
    if (pair < kc / 2) {
        size_t i = size_t(t) * kc + pair * 2;
        int lo = max(-7, min(7, __float2int_rn(sums[i] / scale)));
        int hi = max(-7, min(7, __float2int_rn(sums[i + 1] / scale)));
        packed[i / 2] = nibble(lo) | (nibble(hi) << 4);
    }
}
// Each lane owns sixteen adjacent inputs (two correction groups). H512's
// low-order butterflies stay in registers; the high-order butterflies cross lanes.
template <int Chunks, bool TwoProducts = false>
__global__ void prepare_g8_registers(const void *input, int dtype, const uint16_t *signs,
                                     const float *ci, unsigned char *base, unsigned char *offset,
                                     unsigned char *correction, float *scales, float *group_scales,
                                     int k, int kc, float clip) {
    __shared__ float maxima[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    float peak = 0, values[Chunks][16], sums[Chunks][2];
#pragma unroll
    for (int h = 0; h < Chunks; ++h) {
        int col = (h * blockDim.x + tid) * 16;
        float *v = values[h];
#pragma unroll
        for (int vec = 0; vec < 4; ++vec) {
            float4 x{};
            uint2 sign{};
            if (col < k) {
                if (dtype == 0)
                    x = *reinterpret_cast<const float4 *>(static_cast<const float *>(input) +
                                                          size_t(t) * k + col + 4 * vec);
                else {
                    float *values4 = reinterpret_cast<float *>(&x);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        values4[j] = load(input, size_t(t) * k + col + 4 * vec + j, dtype);
                }
                sign = *reinterpret_cast<const uint2 *>(signs + col + 4 * vec);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned word = j < 2 ? sign.x : sign.y;
                v[4 * vec + j] = reinterpret_cast<float *>(&x)[j] *
                                 ((word >> (16 * (j % 2))) & 0x8000 ? -1.f : 1.f);
            }
        }
#pragma unroll
        for (int step = 1; step < 16; step *= 2)
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (!(j & step)) {
                    float a = v[j], b = v[j + step];
                    v[j] = a + b;
                    v[j + step] = a - b;
                }
#pragma unroll
        for (int step = 1; step < 32; step *= 2)
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float other = __shfl_xor_sync(0xffffffffu, v[j], step);
                v[j] = tid & step ? other - v[j] : v[j] + other;
            }
#pragma unroll
        for (int vec = 0; vec < 4; ++vec) {
            float4 scale4{};
            if (col < k)
                scale4 = *reinterpret_cast<const float4 *>(ci + col + 4 * vec);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float &val = v[4 * vec + j];
                val = (val * 0.04419417382415922f) * reinterpret_cast<float *>(&scale4)[j];
                peak = fmaxf(peak, fabsf(val));
            }
        }
    }
    float scale = fmaxf(row_max(peak, maxima) * clip / (TwoProducts ? 7.f : 29.f), 1e-30f);
    if (!tid)
        scales[t] = scale;
    peak = 0;
#pragma unroll
    for (int h = 0; h < Chunks; ++h) {
        int pair = h * blockDim.x + tid;
        unsigned offsets = 0;
        uint2 packed = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float *v = values[h] + 8 * half;
            unsigned bits = 0;
            if constexpr (TwoProducts) {
                float sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum += v[j];
                    bits |= nibble(max(-7, min(7, __float2int_rn(v[j] / scale)))) << (4*j);
                }
                sums[h][half] = sum;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] /= scale;
                int selected = 0, total;
                bits = fit_g8(v, selected, total);
                offsets |= nibble(selected) << (half * 4);
                sums[h][half] = scale * (4 * total + 8 * selected);
            }
            if (half) packed.y = bits;
            else packed.x = bits;
            peak = fmaxf(peak, fabsf(sums[h][half]));
        }
        if (pair < k / 16) {
            reinterpret_cast<uint2 *>(base + size_t(t) * k / 2)[pair] = packed;
            if constexpr (!TwoProducts) offset[size_t(t) * kc / 2 + pair] = offsets;
        } else if (pair < kc / 2)
            if constexpr (!TwoProducts) offset[size_t(t) * kc / 2 + pair] = 0;
    }
    float gs = fmaxf(row_max(peak, maxima) * clip / 7.f, 1e-30f);
    if (!tid)
        group_scales[t] = gs;
#pragma unroll
    for (int h = 0; h < Chunks; ++h) {
        int pair = h * blockDim.x + tid;
        if (pair < kc / 2) {
            int lo = max(-7, min(7, __float2int_rn(sums[h][0] / gs)));
            int hi = max(-7, min(7, __float2int_rn(sums[h][1] / gs)));
            correction[size_t(t) * kc / 2 + pair] = nibble(lo) | (nibble(hi) << 4);
        }
    }
}

template <bool TwoComp = false>
__global__ void a4_pack(const signed char *a, unsigned char *out, int k, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * k / 2)
        return;
    int x = a[2 * i], y = a[2 * i + 1];
    if constexpr (TwoComp)
        out[i] = unsigned(x & 15) | (unsigned(y & 15) << 4);
    else
        out[i] = unsigned(abs(x) | (x < 0 ? 8 : 0)) | unsigned(abs(y) | (y < 0 ? 8 : 0)) << 4;
}
__global__ void group_sum(const float *z, float *output, int k, int kc, int tokens, int group) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * kc)
        return;
    int col = i % kc, t = i / kc;
    float sum = 0;
    if (col < k / group)
        for (int j = 0; j < group; ++j)
            sum += z[size_t(t) * k + col * group + j];
    output[i] = sum;
}
__global__ void a4_finish(const float *base, const float *correction, const float *extra, float *y,
                          const float *co, const float *sa, const float *sc, const float *ws, int n,
                          int padded, int tokens, int total_n, int begin, int weight_radix,
                          int activation_radix, int passes, int correction_radix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tokens * n) {
        int t = i / n, r = i % n;
        size_t at = size_t(t) * padded + r;
        float v = weight_radix * activation_radix * base[at] * sa[t];
        if (passes >= 2)
            v += correction_radix * correction[at] * sc[t];
        if (passes == 3)
            v += weight_radix * extra[at] * sa[t] * ws[r];
        y[size_t(t) * total_n + begin + r] = v * co[begin + r];
    }
}
__global__ void prepare_a16(const float *input, const float *ci, void *out, int count, int k,
                            bool bf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float z = input[i] * ci[i % k];
        if (bf)
            static_cast<__nv_bfloat16 *>(out)[i] = __float2bfloat16(z);
        else
            static_cast<__half *>(out)[i] = __float2half(z);
    }
}
__global__ void int_to_float(const int *x, float *y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        y[i] = float(x[i]);
}
__global__ void expand_e0(const unsigned char *x, signed char *y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int v = (x[i / 2] >> (4 * (i % 2))) & 15;
        y[i] = (v & 8) ? -(v & 7) : (v & 7);
    }
}
} // namespace
extern "C" int shq_cuda_available(void) {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}
static bool shifted_q2_2p(const shq_codec_info &c) {
    return c.base_bits == 2 && c.group_size == 8 && c.append_bits == 3 &&
           c.shift_bits == 1 && !c.group_signed && !c.drop_lsb_bits && !c.saturate;
}
extern "C" shq_status shq_cuda_query(shq_codec codec, size_t rows, size_t columns, int device,
                                     shq_cuda_support *result) {
    if (!result || result->struct_size != sizeof(*result))
        return SHQ_INVALID_ARGUMENT;
    *result = {};
    result->struct_size = sizeof(*result);
    result->device_major = -1;
    result->device_minor = -1;
    result->workspace_alignment = 256;
    shq_codec_info info{};
    info.struct_size = sizeof(info);
    if (shq_get_codec_info(codec, &info) != SHQ_OK) {
        result->reason = "unsupported numerical descriptor";
        return SHQ_UNSUPPORTED;
    }
    if (!rows || !columns || columns % info.block_elements || rows > INT_MAX / 4096 ||
        columns > 65536 || (rows + 7) / 8 * 8 > size_t(INT_MAX) / columns) {
        result->reason = "unsupported matrix geometry";
        return SHQ_UNSUPPORTED;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        cudaGetLastError();
        result->reason = "CUDA device unavailable";
        return SHQ_UNSUPPORTED;
    }
    result->device_major = prop.major;
    result->device_minor = prop.minor;
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        result->reason = "requires SM75 or newer";
        return SHQ_UNSUPPORTED;
    }
    result->a8 = 1;
    result->a16 = 1;
    if (info.base_bits >= 2 && info.base_bits <= 4 && !info.shift_bits && !info.drop_lsb_bits &&
        info.group_bits <= 4)
        result->a4_pass_mask = 7;
    if (shifted_q2_2p(info)) result->a4_pass_mask = 2;
    result->specialization_eligible =
        result->a4_pass_mask && prop.major == 12 && prop.minor == 0 && columns % 64 == 0;
    result->reason = "supported";
    return SHQ_OK;
}
static shq_status create_impl(const shq_matrix_view *m, const shq_cuda_options *o,
                              shq_cuda_plan **output, bool phased) {
    if (!m || !o || !output || o->struct_size != sizeof(*o) || !o->token_tile ||
        o->token_tile > 4096 || o->passes > 3 || o->activation_append_bits > 3 ||
        o->protection_cap > 256 || o->implementation > 4 || !std::isfinite(o->clipping_factor) ||
        o->clipping_factor <= 0 || o->clipping_factor > 1)
        return SHQ_INVALID_ARGUMENT;
    if (m->struct_size != sizeof(*m))
        return SHQ_INVALID_ARGUMENT;
    if (o->clipping_factors ? (o->clipping_count != m->segment_count) : o->clipping_count != 0)
        return SHQ_INVALID_ARGUMENT;
    if (o->clipping_factors)
        for (size_t i = 0; i < o->clipping_count; ++i)
            if (!std::isfinite(o->clipping_factors[i]) || o->clipping_factors[i] <= 0 ||
                o->clipping_factors[i] > 1)
                return SHQ_INVALID_ARGUMENT;
    if (m->rows > INT_MAX / 4096 || m->columns > 65536 || !m->rows || !m->columns ||
        (m->rows + 7) / 8 * 8 > size_t(INT_MAX) / m->columns)
        return SHQ_UNSUPPORTED;
    if (o->activation != 0 && o->activation != 4 && o->activation != 8 && o->activation != 16)
        return SHQ_INVALID_ARGUMENT;
    if ((o->activation == 4 && o->implementation > 2) ||
        (o->activation != 4 && (o->implementation == 1 || o->implementation == 2)))
        return SHQ_INVALID_ARGUMENT;
    shq_codec_info info{};
    info.struct_size = sizeof(info);
    auto status = shq_get_codec_info(m->codec, &info);
    if (status != SHQ_OK)
        return status;
    if (o->activation == 4 && (o->protection_cap || info.base_bits < 2 || info.base_bits > 4 ||
                               (info.shift_bits && !(shifted_q2_2p(info) && (o->passes == 2 || !o->passes))) ||
                               info.drop_lsb_bits || info.group_bits > 4))
        return SHQ_UNSUPPORTED;
    try {
        status = shq_validate_matrix(m);
        if (status != SHQ_OK)
            return status;
        shq_detail::DeviceScope scope(o->device);
        if (scope.status != cudaSuccess)
            return SHQ_UNSUPPORTED;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, o->device) != cudaSuccess || prop.major < 7 ||
            (prop.major == 7 && prop.minor < 5))
            return SHQ_UNSUPPORTED;
        auto owner = std::make_unique<shq_cuda_plan>();
        auto *p = owner.get();
        p->device = o->device;
        p->major = prop.major;
        p->minor = prop.minor;
        p->n = int(m->rows);
        p->k = int(m->columns);
        p->tile = int(o->token_tile);
        p->clip = o->clipping_factor;
        p->cap = o->protection_cap;
        p->execution = int(o->implementation);
        if (m->codec == SHQ_SHI4_G8_V1)
            p->variant = 1;
        else if (m->codec == SHQ_SQ4_G8_A1S1_V1)
            p->variant = 2;
        else if (m->codec == SHQ_SQ5_G8_A1S1_V1)
            p->variant = 3;
        else if (m->codec == SHQ_SQ6_G8_A1S1_V1)
            p->variant = 4;
        else if (m->codec == SHQ_INT8_CHANNEL_V1)
            p->variant = 5;
        else if (m->codec == SHQ_SHI3_G2_INT1_V1)
            p->variant = 6;
        else if (m->codec == SHQ_SHI2_G4_INT2_V1)
            p->variant = 7;
        else if (info.base_bits == 4 && !info.group_bits && !info.drop_lsb_bits && !info.saturate &&
                 info.block_elements == 32 && info.block_bytes == 16 && m->columns % 8 == 0)
            p->variant = 13;
        else if (info.base_bits == 3 && info.group_size == 8 && info.append_bits == 3 &&
                 !info.shift_bits && info.group_signed && !info.drop_lsb_bits && !info.saturate)
            p->variant = 8;
        else if (shifted_q2_2p(info))
            p->variant = 12;
        else if (info.base_bits == 2 && info.group_size == 4 && info.append_bits == 1 &&
                 info.shift_bits == 1 && !info.group_signed && !info.saturate && !info.drop_lsb_bits)
            p->variant = 11;
        else if (info.base_bits == 2 && info.group_size == 8 && !info.drop_lsb_bits &&
                 !info.saturate) {
            if (info.append_bits == 2 && info.shift_bits == 2 && !info.group_signed)
                p->variant = 9;
            else if (info.append_bits == 4 && !info.shift_bits && info.group_signed)
                p->variant = 10;
        }

        const int default_passes = o->activation == 4 && info.base_bits >= 3 ? 3 : 2;
        p->passes = o->passes ? o->passes : default_passes;
        p->activation_append = o->activation_append_bits ? o->activation_append_bits : 2;
        p->activation = o->activation ? o->activation : 8;
        p->phased = phased;
        p->codec = {int(info.base_bits),
                    int(info.group_size),
                    int(info.group_bits),
                    int(info.group_signed),
                    int(info.append_bits),
                    int(info.shift_bits),
                    int(info.drop_lsb_bits),
                    int(info.saturate),
                    info.clamp_min,
                    info.clamp_max,
                    int(info.block_bytes),
                    int(info.block_elements),
                    int(std::log2(info.group_size)),
                    int(std::log2(info.block_elements))};
        p->segments.assign(m->segments, m->segments + m->segment_count);
        if (o->clipping_factors)
            p->clips.assign(o->clipping_factors, o->clipping_factors + o->clipping_count);
        auto copy = [&](void **dest, const void *src, size_t size) {
            if (cudaMalloc(dest, size) != cudaSuccess)
                return false;
            p->resident += size;
            return cudaMemcpy(*dest, src, size, cudaMemcpyHostToDevice) == cudaSuccess;
        };
        std::vector<float> co(m->rows), ci(m->scale_in_count);
        for (size_t i = 0; i < co.size(); ++i)
            co[i] = word(m->scale_out[i]);
        for (size_t i = 0; i < ci.size(); ++i)
            ci[i] = word(m->scale_in[i]);
        if (!copy((void **)&p->packed, m->data, m->data_bytes) ||
            !copy((void **)&p->co, co.data(), co.size() * 4) ||
            !copy((void **)&p->ci, ci.data(), ci.size() * 4) ||
            (m->signs && !copy((void **)&p->signs, m->signs, m->columns * 2)) ||
            cublasCreate(&p->blas) != CUBLAS_STATUS_SUCCESS) {
            return SHQ_OUT_OF_MEMORY;
        }
#ifdef __linux__
        if (p->activation == 4 && o->implementation != 1 && prop.major == 12 && prop.minor == 0 &&
            p->k % 64 == 0) {
            Dl_info location{};
            if (dladdr((void *)&shq_cuda_available, &location) && location.dli_fname) {
                std::string file = location.dli_fname;
                file = file.substr(0, file.find_last_of('/')) + "/libshifter_quant_e0m3.so";
                p->module = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (p->module)
                    p->e0 = (E0Function)dlsym(p->module, "shq_e0m3_gemm");
            }
        }
        if (p->e0) {
            unsigned char *ta = nullptr, *tb = nullptr;
            float *tc = nullptr;
            float observed = 0;
            bool valid = false;
            if (cudaMalloc(&ta, 512) == cudaSuccess && cudaMalloc(&tb, 256) == cudaSuccess &&
                cudaMalloc(&tc, 16 * 8 * 4) == cudaSuccess) {
                cudaMemset(ta, 0x33, 512);
                cudaMemset(tb, 0x33, 256);
                valid = p->e0(ta, tb, tc, 16, 8, 64, nullptr) == 0 &&
                        cudaMemcpy(&observed, tc, 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                        observed == 576.f;
            }
            cudaFree(ta);
            cudaFree(tb);
            cudaFree(tc);
            if (!valid)
                p->e0 = nullptr;
        }
        if (p->e0) {
            p->double_gemm = (TripleGemm)dlsym(p->module, "shq_e0m3_double");
            p->triple_gemm = (TripleGemm)dlsym(p->module, "shq_e0m3_triple");
            p->token_q2_gemm = (TripleGemm)dlsym(p->module, "shq_e0m3_q2_token");
            p->small_triple_gemm = (TripleGemm)dlsym(p->module, "shq_e0m3_triple_small");
        }
#endif
        if (p->e0 && p->passes == 3 && m->signs_count && info.group_size == 8 &&
            p->activation_append == 2 &&
            p->k * int(sizeof(float)) + 128 <= prop.sharedMemPerBlockOptin) {
            // Use a device-wide constant limit so concurrent plans with different K agree.
            int bytes = int(prop.sharedMemPerBlockOptin) - 128;
            p->shared_g8_prep = cudaFuncSetAttribute(prepare_g8_triple<true>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     bytes) == cudaSuccess;
            if (!p->shared_g8_prep)
                cudaGetLastError();
        }
        if (m->signs_count && !p->cap &&
            p->k * int(sizeof(float)) + 128 <= prop.sharedMemPerBlockOptin) {
            p->shared_a8_prep = cudaFuncSetAttribute(
                                    prepare_rotated_a8, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(prop.sharedMemPerBlockOptin) - 128) == cudaSuccess;
            if (!p->shared_a8_prep)
                cudaGetLastError();
        }
        if (o->implementation == 2 && !p->e0) {
            return SHQ_UNSUPPORTED;
        }
#if SHIFTER_QUANT_HAS_SM75_CUTLASS
        if (!p->e0 && prop.major == 7 && prop.minor == 5 && o->implementation != 1 &&
            o->implementation != 3 && shq_detail::sm75_cutlass_available()) {
            if (p->activation == 4 && p->k % 32 == 0)
                p->sm75_s4 = true;
            if (p->k % 16 == 0)
                p->sm75_s8 = true;
        }
#endif
        if (p->activation == 4) {
            const char *names[] = {"single", "double", "triple"};
            p->implementation =
                std::string(p->e0 ? "e0m3-" : p->sm75_s4 ? "sm75-s4-" : "int8-widened-") +
                names[p->passes - 1] + ((p->e0 || p->sm75_s4) ? "-v1" : "-a4-v1");
        }
        if (p->activation == 4) {
            int k = p->k, kc = (k / p->codec.group + 63) & ~63;
            p->prepared.resize(p->segments.size());
            auto allocate = [&](void **out, size_t bytes) {
                if (cudaMalloc(out, bytes) != cudaSuccess)
                    return false;
                p->resident += bytes;
                return true;
            };
            for (size_t index = 0; index < p->segments.size(); ++index) {
                const auto &seg = p->segments[index];
                auto &w = p->prepared[index];
                int n = int(seg.row_end - seg.row_begin), np = (n + 7) & ~7;
                if (!allocate((void **)&w.base, size_t(np) * k / 2) ||
                    (p->passes >= 2 && !allocate((void **)&w.correction, size_t(np) * kc / 2)) ||
                    (p->passes == 3 && (!allocate((void **)&w.sums, size_t(np) * kc / 2) ||
                                        !allocate((void **)&w.sum_scale, size_t(np) * 4))))
                    return SHQ_OUT_OF_MEMORY;
                if (p->sm75_s4) {
                    shi_weights<true><<<(std::max(np * k / 2, np * kc / 2) + 255) / 256, 256>>>(
                        p->packed, w.base, w.correction, int(seg.row_begin), n, np, k, kc, p->codec);
                } else {
                    shi_weights<false><<<(std::max(np * k / 2, np * kc / 2) + 255) / 256, 256>>>(
                        p->packed, w.base, w.correction, int(seg.row_begin), n, np, k, kc, p->codec);
                }
                if (p->token_q2_gemm && p->variant == 10 && p->passes == 3 &&
                    n%16 == 0 && k%128 == 0 && kc%128 == 0 && k >= 1024) {
                    // Optional decode layout. Existing prepared weights are sufficient
                    // when the device cannot accommodate a second compact base.
                    if (allocate((void **)&w.token_base, size_t(n)*k/4))
                        pack_q2_mma<<<(n*(k/32)+255)/256,256>>>(p->packed,w.token_base,p->codec,
                                                                 int(seg.row_begin),n,k);
                    else
                        cudaGetLastError();
                }
                if (p->passes == 3) {
                    if (p->sm75_s4)
                        weight_sums<true><<<np, 256>>>(w.base, w.sums, w.sum_scale, k, kc, p->codec.group);
                    else
                        weight_sums<false><<<np, 256>>>(w.base, w.sums, w.sum_scale, k, kc, p->codec.group);
                }
            }
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess)
                return SHQ_UNSUPPORTED;
            if (!phased) {
                if (cudaFree(p->packed) != cudaSuccess)
                    return SHQ_UNSUPPORTED;
                p->packed = nullptr;
                p->resident -= m->data_bytes;
            }
        }
        *output = owner.release();
        return SHQ_OK;
    } catch (const std::bad_alloc &) {
        return SHQ_OUT_OF_MEMORY;
    } catch (...) {
        return SHQ_INVALID_ARGUMENT;
    }
}
extern "C" shq_status shq_cuda_create(const shq_matrix_view *m, const shq_cuda_options *o,
                                      shq_cuda_plan **output) {
    return create_impl(m, o, output, false);
}
extern "C" shq_status shq_cuda_create_phased(const shq_matrix_view *m, const shq_cuda_options *o,
                                             shq_cuda_plan **output) {
    if (!o || o->struct_size != sizeof(*o) || o->implementation != 0)
        return SHQ_INVALID_ARGUMENT;
    return create_impl(m, o, output, true);
}
namespace {
shq_status activation_for(const shq_cuda_plan *p, int requested, int &active) {
    if (!p || (requested != 0 && requested != 4 && requested != 8 && requested != 16))
        return SHQ_INVALID_ARGUMENT;
    active = requested ? requested : p->activation;
    if (!p->phased && active != p->activation)
        return SHQ_UNSUPPORTED;
    if (active == 4 ? p->prepared.empty() : p->packed == nullptr)
        return SHQ_UNSUPPORTED;
    return SHQ_OK;
}
}
extern "C" void shq_cuda_destroy(shq_cuda_plan *p) {
    if (p) {
        delete p;
    }
}
extern "C" shq_status shq_cuda_get_info(const shq_cuda_plan *p, shq_cuda_info *info) {
    if (!p || !info || info->struct_size != sizeof(*info))
        return SHQ_INVALID_ARGUMENT;
    info->device_major = p->major;
    info->device_minor = p->minor;
    info->activation = shq_activation(p->activation);
    info->resident_bytes = p->resident;
    info->implementation = p->activation == 4   ? p->implementation.c_str()
                           : p->activation == 8 ? "compact-or-cublas-int8-channel-v1"
                           : p->major >= 8      ? "compact-or-cublas-bf16-channel-v1"
                                                : "compact-or-cublas-fp16-channel-v1";
    return SHQ_OK;
}
namespace {
bool use_compact_linear(const shq_cuda_plan *p, size_t tokens, int active) {
    if (active == 4 || p->execution == 3)
        return false;
    if (tokens <= 4)
        return true;
    // These packed codecs can widen directly into signed DP4A operands.
    return active == 8 && p->execution == 0 && tokens <= 8 && p->k % 8 == 0 &&
           (p->variant == 2 || (p->codec.bits == 4 && !p->codec.group_bits));
}

struct Scratch {
    float *rotated, *z, *scales, *values, *sum, *correction_scale, *base_acc, *correction_acc;
    signed char *a, *w, *aqc, *wi4, *wic4, *u, *wis;
    unsigned char *ws4, *au4;
    float *weight_sum_scale, *extra_acc;
    unsigned char *wa4, *wc4, *aa4, *ac4;
    void *a16, *w16, *acc;
    int *counts, *indices;
    size_t bytes = 0;
};
Scratch layout(const shq_cuda_plan *p, size_t tokens, void *memory, int active) {
    Scratch s{};
    size_t t = std::min(tokens, size_t(p->tile)), k = p->k, n = (size_t(p->n) + 7) & ~size_t(7),
           kc = (k / p->codec.group + 63) & ~size_t(63);
    auto take = [&](size_t count) -> void * {
        if (!count)
            return nullptr;
        size_t offset = s.bytes;
        s.bytes += align256(count);
        return memory ? static_cast<unsigned char *>(memory) + offset : nullptr;
    };
    bool a4 = active == 4, a16 = active == 16;
    bool compact = use_compact_linear(p, tokens, active);
    s.rotated = (float *)take(t * k * 4);
    s.z = (float *)take(a16 ? 0 : t * k * 4);
    s.a = (signed char *)take(a16 ? 0 : t * k);
    s.a16 = take(a16 ? t * k * 2 : 0);
    s.w = (signed char *)take(active == 8 && !compact ? n * k : 0);
    s.w16 = take(a16 && !compact ? n * k * 2 : 0);
    s.scales = (float *)take(a16 ? 0 : t * 4);
    s.counts = (int *)take(a16 ? 0 : t * 4);
    s.indices = (int *)take(a16 ? 0 : t * p->cap * 4);
    s.values = (float *)take(a16 ? 0 : t * p->cap * 4);
    bool native_a4 = p->e0 || p->sm75_s4;
    s.acc = take((!a4 && !compact) || (a4 && !native_a4) ? t * n * 4 : 0);
    s.aa4 = (unsigned char *)take(a4 ? t * k / 2 : 0);
    s.ac4 = (unsigned char *)take(a4 && p->passes >= 2 ? t * kc / 2 : 0);
    s.sum = (float *)take(a4 && p->passes >= 2 ? t * kc * 4 : 0);
    s.aqc = (signed char *)take(a4 && p->passes >= 2 ? t * kc : 0);
    s.correction_scale = (float *)take(a4 && p->passes >= 2 ? t * 4 : 0);
    s.base_acc = (float *)take(a4 ? t * n * 4 : 0);
    s.correction_acc = (float *)take(a4 && p->passes >= 2 ? t * n * 4 : 0);
    s.wi4 = (signed char *)take(a4 && !native_a4 ? n * k : 0);
    s.wic4 = (signed char *)take(a4 && p->passes >= 2 && !native_a4 ? n * kc : 0);
    bool triple = a4 && p->passes == 3;
    s.u = (signed char *)take(triple ? t * kc : 0);
    s.wis = (signed char *)take(triple && !native_a4 ? n * kc : 0);
    s.au4 = (unsigned char *)take(triple ? t * kc / 2 : 0);
    s.extra_acc = (float *)take(triple ? t * n * 4 : 0);
    return s;
}
} // namespace
static shq_status workspace_impl(const shq_cuda_plan *p, size_t tokens, size_t *bytes, int requested) {
    int active = 0;
    auto status = activation_for(p, requested, active);
    if (status != SHQ_OK) return status;
    if (!p || !tokens || !bytes || tokens > INT_MAX)
        return SHQ_INVALID_ARGUMENT;
    if (p->execution == 4 && tokens > 4)
        return SHQ_UNSUPPORTED;
    *bytes = layout(p, tokens, nullptr, active).bytes;
    return SHQ_OK;
}
static shq_status execution_impl(const shq_cuda_plan *p, size_t tokens, const char **result, int requested) {
    int active = 0;
    auto selection = activation_for(p, requested, active);
    if (selection != SHQ_OK) return selection;
    size_t bytes = 0;
    auto status = workspace_impl(p, tokens, &bytes, active);
    if (status != SHQ_OK)
        return status;
    if (!result)
        return SHQ_INVALID_ARGUMENT;
    if (active == 4) {
        *result = p->implementation.c_str();
        return SHQ_OK;
    }
    bool compact = use_compact_linear(p, tokens, active);
    *result = active == 8 ? (compact ? "compact-int8-channel-v1"
                                     : p->sm75_s8 ? "cutlass-sm75-int8-channel-v1"
                                                  : "cublas-int8-channel-v1")
              : p->major >= 8    ? (compact ? "compact-bf16-channel-v1" : "cublas-bf16-channel-v1")
                                 : (compact ? "compact-fp16-channel-v1" : "cublas-fp16-channel-v1");
    return SHQ_OK;
}
static shq_status run_impl(shq_cuda_plan *p, const void *x, shq_dtype dtype, size_t tokens,
                                   float *output, void *workspace, size_t capacity,
                                   void *raw_stream, int requested) {
    int active = 0;
    auto selection = activation_for(p, requested, active);
    if (selection != SHQ_OK) return selection;
    size_t needed = 0;
    auto status = workspace_impl(p, tokens, &needed, active);
    if (status != SHQ_OK)
        return status;
    if (!x || !output || !workspace || dtype < 0 || dtype > 2)
        return SHQ_INVALID_ARGUMENT;
    if (capacity < needed)
        return SHQ_BUFFER_TOO_SMALL;
    shq_detail::DeviceScope scope(p->device);
    if (scope.status != cudaSuccess)
        return SHQ_UNSUPPORTED;
    auto overlaps = [](const void *a, size_t na, const void *b, size_t nb) {
        auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
        return x <= y ? y - x < na : x - y < nb;
    };
    size_t xb = tokens * size_t(p->k) * (dtype == SHQ_F32 ? 4 : 2), yb = tokens * size_t(p->n) * 4;
    if (reinterpret_cast<uintptr_t>(workspace) % 256 || reinterpret_cast<uintptr_t>(output) % 4 ||
        reinterpret_cast<uintptr_t>(x) % (dtype == SHQ_F32 ? 4 : 2) ||
        overlaps(x, xb, output, yb) || overlaps(x, xb, workspace, needed) ||
        overlaps(output, yb, workspace, needed))
        return SHQ_INVALID_ARGUMENT;
    for (const void *pointer :
         {x, static_cast<const void *>(output), static_cast<const void *>(workspace)}) {
        cudaPointerAttributes a{};
        if (cudaPointerGetAttributes(&a, pointer) != cudaSuccess) {
            cudaGetLastError();
            return SHQ_INVALID_ARGUMENT;
        }
        if (a.type != cudaMemoryTypeManaged &&
            (a.type != cudaMemoryTypeDevice || a.device != p->device))
            return SHQ_INVALID_ARGUMENT;
    }
    cudaStream_t stream = (cudaStream_t)raw_stream;
    if (cublasSetStream(p->blas, stream) != CUBLAS_STATUS_SUCCESS)
        return SHQ_INVALID_ARGUMENT;
    const int tile = int(std::min(size_t(p->tile), tokens)), k = p->k,
              kc = (k / p->codec.group + 63) & ~63;
    bool bf = p->major >= 8;
    bool compact = use_compact_linear(p, tokens, active);
    const auto scratch = layout(p, tokens, workspace, active);
    auto *rotated = scratch.rotated, *z = scratch.z, *scales = scratch.scales,
         *values = scratch.values, *sum = scratch.sum, *correction_scale = scratch.correction_scale,
         *base_acc = scratch.base_acc, *correction_acc = scratch.correction_acc;
    auto *a = scratch.a, *w = scratch.w, *aqc = scratch.aqc, *wi4 = scratch.wi4,
         *wic4 = scratch.wic4;
    unsigned char *wa4 = nullptr, *wc4 = nullptr;
    auto *aa4 = scratch.aa4, *ac4 = scratch.ac4;
    void *a16 = scratch.a16, *w16 = scratch.w16, *acc = scratch.acc;
    int *counts = scratch.counts, *indices = scratch.indices;
    float one = 1, zero = 0;
    int ione = 1, izero = 0;
    size_t segment_index = 0;
    for (const auto &seg : p->segments) {
        const PreparedSHI *prepared_weights =
            active == 4 ? &p->prepared[segment_index] : nullptr;
        float clip = (p->phased && p->activation == 4 && active != 4) ? 1.f :
                     (p->clips.empty() ? p->clip : p->clips[segment_index]);
        ++segment_index;
        int begin = int(seg.row_begin), n = int(seg.row_end - seg.row_begin), np = (n + 7) & ~7;
        if (active == 4) {
            wa4 = prepared_weights->base;
            wc4 = prepared_weights->correction;
            if (!p->e0 && !p->sm75_s4) {
                expand_e0<<<(np * k + 255) / 256, 256, 0, stream>>>(wa4, wi4, np * k);
                if (p->passes >= 2)
                    expand_e0<<<(np * kc + 255) / 256, 256, 0, stream>>>(wc4, wic4, np * kc);
                if (p->passes == 3)
                    expand_e0<<<(np * kc + 255) / 256, 256, 0, stream>>>(prepared_weights->sums,
                                                                         scratch.wis, np * kc);
            }
        } else if (active == 8 && !compact && p->variant == 2) {
            int blocks = (np * k / 8 + 255) / 256;
            decode_sq4_fast<<<blocks, 256, 0, stream>>>(p->packed, w, begin * k, n * k, np * k);
        } else if (active == 8 && !compact && p->variant >= 9 && p->variant <= 12) {
            int blocks = (np * k / 8 + 255) / 256;
            if (p->variant == 11)
                decode_q2_groups<11><<<blocks, 256, 0, stream>>>(p->packed, w, p->codec, begin*k, n*k, np*k);
            else if (p->variant == 12)
                decode_q2_groups<12><<<blocks, 256, 0, stream>>>(p->packed, w, p->codec, begin*k, n*k, np*k);
            else if (p->variant == 9)
                decode_q2_groups<9>
                    <<<blocks, 256, 0, stream>>>(p->packed, w, p->codec, begin * k, n * k, np * k);
            else
                decode_q2_groups<10>
                    <<<blocks, 256, 0, stream>>>(p->packed, w, p->codec, begin * k, n * k, np * k);
        } else if (!compact)
            decode_weights<<<(np * k + 255) / 256, 256, 0, stream>>>(
                p->packed, w, active == 16 ? w16 : nullptr, p->co, p->codec, begin, n, np, k,
                bf);
        for (size_t begin_token = 0; begin_token < tokens;) {
            int t = int(std::min(size_t(tile), tokens - begin_token));
            // Keep complete tiles on the fused path for requests with a partial tail.
            if (active == 4 && p->passes == 3 && p->triple_gemm && n % 128 == 0 && k % 128 == 0 &&
                kc % 128 == 0 && t >= 64)
                t -= t % 64;
            const void *input = static_cast<const unsigned char *>(x) +
                                begin_token * k * (dtype == SHQ_F32 ? 4 : 2);
            float *out = output + begin_token * p->n;
            begin_token += t;
            bool fused_rotation = p->signs && active != 16;
            bool shared_a8 = active == 8 && p->shared_a8_prep && t >= 128;
            const bool double_prep = active == 4 && p->passes == 2 && p->e0 && p->signs &&
                p->codec.group == 8 && t >= 128 && k > 16384 && k <= 20480 &&
                !(reinterpret_cast<uintptr_t>(input) % 16);
            bool shared_prep = double_prep || shared_a8 || (active == 4 && p->shared_g8_prep && t >= 128);
            bool chunks = active == 4 && p->passes == 3 && p->activation_append == 2 &&
                          p->codec.group == 8 && p->e0 && p->signs && t <= 128;
            const bool token_prep = t == 1 && p->signs && k >= 1024 &&
                                    (chunks || (active == 8 && !p->cap));
            if (token_prep)
                token_h512<<<k/512,128,0,stream>>>(input,dtype,z,p->signs,p->ci+seg.scale_index*k,rotated);
            else if (chunks)
                rotate_scaled<true><<<dim3((k / 512 + 7) / 8, t), 256, 0, stream>>>(
                    input, dtype, z, p->signs, p->ci + seg.scale_index * k, k, rotated);
            else if (fused_rotation && !shared_prep)
                rotate_scaled<<<dim3((k / 512 + 7) / 8, t), 256, 0, stream>>>(
                    input, dtype, z, p->signs, p->ci + seg.scale_index * k, k);
            else if (!shared_prep && p->signs)
                rotate<<<dim3(k / 512, t), 512, 0, stream>>>(input, dtype, rotated, p->signs, k, t);
            else if (!shared_prep && !(compact && active == 16))
                copy_input<<<(t * k + 255) / 256, 256, 0, stream>>>(input, dtype, rotated, t * k);
            auto compact_dot = [&](bool half) {
                if (t > 4) {
                    if (p->variant == 2)
                        compact_linear<false, 8, 2><<<(n + 3) / 4, 128, 0, stream>>>(
                            p->packed, a, nullptr, 0, scales, p->co, indices, counts, values,
                            out, p->codec, k, n, p->n, begin, t, p->cap, bf);
                    else if (p->variant == 13)
                        compact_linear<false, 8, 13><<<(n + 3) / 4, 128, 0, stream>>>(
                            p->packed, a, nullptr, 0, scales, p->co, indices, counts, values,
                            out, p->codec, k, n, p->n, begin, t, p->cap, bf);
                    else
                        compact_linear<false, 8, 0><<<(n + 3) / 4, 128, 0, stream>>>(
                            p->packed, a, nullptr, 0, scales, p->co, indices, counts, values,
                            out, p->codec, k, n, p->n, begin, t, p->cap, bf);
                    return;
                }
                auto launch = [&](auto tag) {
                    constexpr int T = decltype(tag)::value;
                    auto typed = [&](auto vtag) {
                        constexpr int Variant = decltype(vtag)::value;
                        if (half)
                            compact_linear<true, T, Variant><<<(n + 3) / 4, 128, 0, stream>>>(
                                p->packed, p->signs ? static_cast<const void *>(rotated) : input,
                                p->ci + seg.scale_index * k, p->signs ? 0 : int(dtype), scales,
                                p->co, indices, counts, values, out, p->codec, k, n, p->n, begin, t,
                                p->cap, bf);
                        else
                            compact_linear<false, T, Variant><<<(n + 3) / 4, 128, 0, stream>>>(
                                p->packed, a, nullptr, 0, scales, p->co, indices, counts, values,
                                out, p->codec, k, n, p->n, begin, t, p->cap, bf);
                    };
                    switch (p->variant) {
                    case 1:
                        typed(std::integral_constant<int, 1>{});
                        break;
                    case 2:
                        typed(std::integral_constant<int, 2>{});
                        break;
                    case 3:
                        typed(std::integral_constant<int, 3>{});
                        break;
                    case 4:
                        typed(std::integral_constant<int, 4>{});
                        break;
                    case 5:
                        typed(std::integral_constant<int, 5>{});
                        break;
                    case 6:
                        typed(std::integral_constant<int, 6>{});
                        break;
                    case 7:
                        typed(std::integral_constant<int, 7>{});
                        break;
                    case 8:
                        typed(std::integral_constant<int, 8>{});
                        break;
                    case 9:
                        typed(std::integral_constant<int, 9>{});
                        break;
                    case 10:
                        typed(std::integral_constant<int, 10>{});
                        break;
                    case 13:
                        typed(std::integral_constant<int, 13>{});
                        break;
                    default:
                        typed(std::integral_constant<int, 0>{});
                        break;
                    }
                };
                if (t == 1)
                    launch(std::integral_constant<int, 1>{});
                else if (t <= 2)
                    launch(std::integral_constant<int, 2>{});
                else
                    launch(std::integral_constant<int, 4>{});
            };
            cublasStatus_t blas_status;
            if (active == 16) {
                if (compact) {
                    compact_dot(true);
                    continue;
                }
                prepare_a16<<<(t * k + 255) / 256, 256, 0, stream>>>(
                    rotated, p->ci + seg.scale_index * k, a16, t * k, k, bf);
                blas_status = cublasGemmEx(p->blas, CUBLAS_OP_T, CUBLAS_OP_N, np, t, k, &one, w16,
                                           bf ? CUDA_R_16BF : CUDA_R_16F, k, a16,
                                           bf ? CUDA_R_16BF : CUDA_R_16F, k, &zero, acc, CUDA_R_32F,
                                           np, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (blas_status != CUBLAS_STATUS_SUCCESS)
                    return SHQ_UNSUPPORTED;
                finish<<<(t * n + 255) / 256, 256, 0, stream>>>(
                    (int *)acc, (float *)acc, out, w, p->co, scales, indices, counts, values, n, np,
                    k, t, p->n, begin, 0, true);
                continue;
            }
            if (!fused_rotation)
                scale_input<<<(t * k + 255) / 256, 256, 0, stream>>>(
                    rotated, z, p->ci + seg.scale_index * k, t * k, k);
            if (token_prep && active == 8)
                token_a8<<<(k+127)/128,128,0,stream>>>(z,rotated,a,scales,counts,k,clip);
            else if (shared_a8)
                prepare_rotated_a8<<<t, 512, k * sizeof(float), stream>>>(
                    input, dtype, p->signs, p->ci + seg.scale_index * k, a, scales, counts, k,
                    clip);
            else if (!double_prep && (active != 4 || p->passes != 3))
                quantize_input<<<t, 256, 0, stream>>>(z, a, nullptr, scales, indices, counts,
                                                      values, k, t, active == 4 ? 7 : 127,
                                                      clip, int(p->cap), bf);
            if (active == 4) {
                bool packed_g8 =
                    p->e0 && p->passes == 3 && p->activation_append == 2 && p->codec.group == 8;
                if (double_prep) {
                    prepare_g8_registers<5,true><<<t,256,0,stream>>>(input,dtype,p->signs,
                        p->ci + seg.scale_index*k, aa4,nullptr,ac4,scales,correction_scale,k,kc,clip);
                } else if (chunks) {
                    int blocks = (kc + 127) / 128;
                    prepare_g8_triple<false, true><<<dim3(blocks, t), 128, 0, stream>>>(
                        z, aa4, scratch.au4, ac4, sum, scales, correction_scale, k, kc, clip,
                        nullptr, 0, nullptr, nullptr, rotated);
                    pack_g8_sums<<<dim3((kc / 2 + 127) / 128, t), 128, 0, stream>>>(
                        rotated + size_t(t) * (k / 512), sum, ac4, correction_scale, blocks, kc,
                        clip);
                } else if (shared_prep) {
                    // Five sixteen-element chunks per lane cover this range at 256 threads.
                    if (k > 16384 && k <= 20480 && !(reinterpret_cast<uintptr_t>(input) % 16))
                        prepare_g8_registers<5><<<t, 256, 0, stream>>>(
                            input, dtype, p->signs, p->ci + seg.scale_index * k, aa4, scratch.au4,
                            ac4, scales, correction_scale, k, kc, clip);
                    else
                        prepare_g8_triple<true><<<t, 512, k * sizeof(float), stream>>>(
                            z, aa4, scratch.au4, ac4, sum, scales, correction_scale, k, kc, clip,
                            input, dtype, p->signs, p->ci + seg.scale_index * k);
                } else if (packed_g8) {
                    prepare_g8_triple<false><<<t, 256, 0, stream>>>(
                        z, aa4, scratch.au4, ac4, sum, scales, correction_scale, k, kc, clip);
                } else if (p->passes == 3) {
                    triple_input<<<t, 256, 0, stream>>>(z, a, scratch.u, sum, scales, k, kc,
                                                        p->codec.group, p->activation_append, clip);
                    if (p->sm75_s4)
                        a4_pack<true><<<(t * kc / 2 + 255) / 256, 256, 0, stream>>>(scratch.u, scratch.au4, kc, t);
                    else
                        a4_pack<false><<<(t * kc / 2 + 255) / 256, 256, 0, stream>>>(scratch.u, scratch.au4, kc, t);
                }
                if (!double_prep && !packed_g8) {
                    if (p->sm75_s4)
                        a4_pack<true><<<(t * k / 2 + 255) / 256, 256, 0, stream>>>(a, aa4, k, t);
                    else
                        a4_pack<false><<<(t * k / 2 + 255) / 256, 256, 0, stream>>>(a, aa4, k, t);
                }
                if (!double_prep && !packed_g8 && p->passes >= 2) {
                    if (p->passes != 3)
                        group_sum<<<(t * kc + 255) / 256, 256, 0, stream>>>(z, sum, k, kc, t,
                                                                            p->codec.group);
                    quantize_input<<<t, 256, 0, stream>>>(sum, aqc, nullptr, correction_scale,
                                                          indices, counts, values, kc, t, 7, clip,
                                                          0, bf);
                    if (p->sm75_s4)
                        a4_pack<true><<<(t * kc / 2 + 255) / 256, 256, 0, stream>>>(aqc, ac4, kc, t);
                    else
                        a4_pack<false><<<(t * kc / 2 + 255) / 256, 256, 0, stream>>>(aqc, ac4, kc, t);
                }
                auto triple = (t <= 8 || t == 16 || t == 32) && n == np && k >= 1024
                                  ? p->small_triple_gemm
                              : t % 64 == 0 && n % 128 == 0 ? p->triple_gemm
                                                            : nullptr;
                if (p->passes == 2 && p->double_gemm && t >= 128 && t % 128 == 0 &&
                    n % 128 == 0 && k % 128 == 0 && kc % 128 == 0) {
                    TripleOperands op{{aa4, ac4, nullptr}, {wa4, wc4, nullptr}, scales,
                                      correction_scale, nullptr, p->co + begin, k, kc,
                                      1 << p->codec.append, 1,
                                      !p->codec.shift && !p->codec.group_signed && p->codec.group_bits == 4 ? 2 : 1,
                                      p->n};
                    if (p->double_gemm(op, out + begin, t, n, stream) == 0) continue;
                }
                if (triple && p->passes == 3 && k % 128 == 0 && kc % 128 == 0) {
                    TripleOperands op{{aa4, ac4, scratch.au4},
                                      {wa4, wc4, prepared_weights->sums},
                                      scales,
                                      correction_scale,
                                      prepared_weights->sum_scale,
                                      p->co + begin,
                                      k,
                                      kc,
                                      1 << p->codec.append,
                                      1 << p->activation_append,
                                      !p->codec.shift && !p->codec.group_signed && p->codec.group_bits == 4 ? 2 : 1,
                                      p->n};
                    if (t == 1 && prepared_weights->token_base) {
                        triple = p->token_q2_gemm;
                        op.weight[0] = reinterpret_cast<const unsigned char *>(prepared_weights->token_base);
                    }
                    if (triple(op, out + begin, t, n, stream))
                        return SHQ_UNSUPPORTED;
                    continue;
                }
                auto dot = [&](const unsigned char *pa, const unsigned char *pw,
                               const signed char *ia, const signed char *iw, float *result,
                               int extent) {
                    if (p->e0)
                        return p->e0(pa, pw, result, t, np, extent, stream) == 0;
#if SHIFTER_QUANT_HAS_SM75_CUTLASS
                    if (p->sm75_s4)
                        return shq_detail::sm75_s4_gemm(pa, pw, result, t, np, extent, stream);
#endif
                    auto bs =
                        cublasGemmEx(p->blas, CUBLAS_OP_T, CUBLAS_OP_N, np, t, extent, &ione, iw,
                                     CUDA_R_8I, extent, ia, CUDA_R_8I, extent, &izero, acc,
                                     CUDA_R_32I, np, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
                    if (bs != CUBLAS_STATUS_SUCCESS)
                        return false;
                    int_to_float<<<(np * t + 255) / 256, 256, 0, stream>>>((int *)acc, result,
                                                                           np * t);
                    return true;
                };
                if (!dot(aa4, wa4, a, wi4, base_acc, k) ||
                    (p->passes >= 2 && !dot(ac4, wc4, aqc, wic4, correction_acc, kc)) ||
                    (p->passes == 3 && !dot(scratch.au4, prepared_weights->sums, scratch.u,
                                            scratch.wis, scratch.extra_acc, kc)))
                    return SHQ_UNSUPPORTED;
                a4_finish<<<(t * n + 255) / 256, 256, 0, stream>>>(
                    base_acc, correction_acc, scratch.extra_acc, out, p->co, scales,
                    correction_scale, prepared_weights->sum_scale, n, np, t, p->n, begin,
                    1 << p->codec.append, p->passes == 3 ? (1 << p->activation_append) : 1,
                    p->passes, !p->codec.shift && !p->codec.group_signed && p->codec.group_bits == 4 ? 2 : 1);
            } else {
                if (compact) {
                    if (t == 1 && !p->cap && k >= 1024 && (p->variant == 9 || p->variant == 10)) {
                        if (p->variant == 9)
                            q2_token<false><<<n,128,0,stream>>>(p->packed,a,scales,p->co,out,k,begin,n);
                        else
                            q2_token<true><<<n,128,0,stream>>>(p->packed,a,scales,p->co,out,k,begin,n);
                    } else
                        compact_dot(false);
                    continue;
                }
#if SHIFTER_QUANT_HAS_SM75_CUTLASS
                if (p->sm75_s8) {
                    if (!shq_detail::sm75_s8_gemm(a, w, (int *)acc, t, np, k, stream))
                        return SHQ_UNSUPPORTED;
                } else
#endif
                {
                    blas_status = cublasGemmEx(p->blas, CUBLAS_OP_T, CUBLAS_OP_N, np, t, k, &ione, w,
                                               CUDA_R_8I, k, a, CUDA_R_8I, k, &izero, acc, CUDA_R_32I,
                                               np, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
                    if (blas_status != CUBLAS_STATUS_SUCCESS)
                        return SHQ_UNSUPPORTED;
                }
                finish<<<(t * n + 255) / 256, 256, 0, stream>>>(
                    (int *)acc, (float *)acc, out, w, p->co, scales, indices, counts, values, n, np,
                    k, t, p->n, begin, p->cap, false);
            }
        }
    }
    return cudaGetLastError() == cudaSuccess ? SHQ_OK : SHQ_UNSUPPORTED;
}
extern "C" shq_status shq_cuda_workspace_size(const shq_cuda_plan *p, size_t t, size_t *bytes) {
    return workspace_impl(p, t, bytes, 0);
}
extern "C" shq_status shq_cuda_workspace_size_for(const shq_cuda_plan *p, shq_activation a, size_t t, size_t *bytes) {
    return workspace_impl(p, t, bytes, int(a));
}
extern "C" shq_status shq_cuda_execution(const shq_cuda_plan *p, size_t t, const char **name) {
    return execution_impl(p, t, name, 0);
}
extern "C" shq_status shq_cuda_execution_for(const shq_cuda_plan *p, shq_activation a, size_t t, const char **name) {
    return execution_impl(p, t, name, int(a));
}
extern "C" shq_status shq_cuda_run(shq_cuda_plan *p, const void *x, shq_dtype dtype, size_t t,
                                   float *y, void *work, size_t capacity, void *stream) {
    return run_impl(p, x, dtype, t, y, work, capacity, stream, 0);
}
extern "C" shq_status shq_cuda_run_for(shq_cuda_plan *p, shq_activation a, const void *x, shq_dtype dtype, size_t t,
                                       float *y, void *work, size_t capacity, void *stream) {
    return run_impl(p, x, dtype, t, y, work, capacity, stream, int(a));
}
extern "C" shq_status shq_cuda_run_host(shq_cuda_plan *p, const float *x, size_t tokens,
                                        float *output) {
    if (!p || !x || !output)
        return SHQ_INVALID_ARGUMENT;
    if (!tokens || tokens > INT_MAX)
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < tokens * size_t(p->k); ++i)
        if (!std::isfinite(x[i]))
            return SHQ_NONFINITE;
    size_t scratch = 0;
    auto s = shq_cuda_workspace_size(p, tokens, &scratch);
    if (s != SHQ_OK)
        return s;
    shq_detail::DeviceScope scope(p->device);
    if (scope.status != cudaSuccess)
        return SHQ_UNSUPPORTED;
    void *dx = nullptr, *dy = nullptr, *ws = nullptr;
    if (cudaMalloc(&dx, tokens * p->k * 4) != cudaSuccess ||
        cudaMalloc(&dy, tokens * p->n * 4) != cudaSuccess ||
        cudaMalloc(&ws, scratch) != cudaSuccess) {
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(ws);
        return SHQ_OUT_OF_MEMORY;
    }
    if (cudaMemcpy(dx, x, tokens * p->k * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        s = SHQ_UNSUPPORTED;
    else {
        s = shq_cuda_run(p, dx, SHQ_F32, tokens, (float *)dy, ws, scratch, nullptr);
        if (s == SHQ_OK &&
            cudaMemcpy(output, dy, tokens * p->n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            s = SHQ_UNSUPPORTED;
    }
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(ws);
    return s;
}
extern "C" shq_status shq_cuda_allocate(size_t bytes, void **p) {
    if (!bytes || !p)
        return SHQ_INVALID_ARGUMENT;
    return cudaMalloc(p, bytes) == cudaSuccess ? SHQ_OK : SHQ_OUT_OF_MEMORY;
}
extern "C" shq_status shq_cuda_allocate_on_device(size_t bytes, int device, void **p) {
    if (!bytes || !p)
        return SHQ_INVALID_ARGUMENT;
    shq_detail::DeviceScope scope(device);
    if (scope.status != cudaSuccess)
        return SHQ_UNSUPPORTED;
    return cudaMalloc(p, bytes) == cudaSuccess ? SHQ_OK : SHQ_OUT_OF_MEMORY;
}
extern "C" void shq_cuda_free(void *p) {
    if (!p)
        return;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    shq_detail::DeviceScope scope(a.device);
    cudaFree(p);
}
extern "C" shq_status shq_cuda_copy_to_device(void *dst, const void *src, size_t bytes) {
    if (!dst || !src)
        return SHQ_INVALID_ARGUMENT;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? SHQ_OK
                                                                              : SHQ_UNSUPPORTED;
}
extern "C" shq_status shq_cuda_copy_to_host(void *dst, const void *src, size_t bytes) {
    if (!dst || !src)
        return SHQ_INVALID_ARGUMENT;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? SHQ_OK
                                                                              : SHQ_UNSUPPORTED;
}
