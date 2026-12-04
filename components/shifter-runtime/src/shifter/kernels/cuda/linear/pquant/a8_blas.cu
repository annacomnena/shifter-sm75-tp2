#include "shifter/kernels/cuda/linear/pquant/a8_tma.cuh"
#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter/kernels/cuda/linear/pquant/blas.h"
#include "shifter_quant/cuda/packed_blas.cuh"
#include <cstdlib>
#include <memory>
namespace shifter_native::ops::detail {
namespace {
struct BlasHandle {
    cublasHandle_t value{};
    BlasHandle(){packed_blas::check(cublasCreate(&value));}
    ~BlasHandle(){cublasDestroy(value);}
};
struct LtContext {
    cublasLtHandle_t handle{};
    packed_blas::LtPlans plans;
    LtContext() { packed_blas::check(cublasLtCreate(&handle)); }
    ~LtContext() {
        plans.clear();
        cublasLtDestroy(handle);
    }
};
#if SHIFTER_NATIVE_HAS_TMA
// Borrow NInfer TMA staging, but publish exact INT32 products only.
void int32_tma(PquantOperands p,PquantA8Workspace a,cudaStream_t stream) {
    using S=Fp8A8TmaMmaSchedule<128,256,128,2,4,2,1>;
    const auto domains=pquant_domains(p.rows,a.shared_input_scales);PquantS8TmaDescriptors descriptors{};
    for(int i=0;i<domains.count;++i)descriptors.activation[i]=fp8_tma_map(
        reinterpret_cast<const std::uint8_t*>(a.codes)+std::int64_t(i)*p.tokens*p.k,p.tokens,p.k,S::kBlockTokens,S::kBlockK);
    descriptors.weight=fp8_tma_map(p.codes,p.rows,p.k,S::kBlockRows,S::kBlockK);
    constexpr auto fn=pquant_s8_int32_tma_kernel<S,LinearBf16Output,LinearIdentityEpilogue>;
    constexpr int bytes=fp8_tma_scratch_bytes<S,LinearIdentityEpilogue>+S::kBarrierBytes;
    (void)common::prepare_shared<bytes,fn,true>();
    fn<<<p.rows/S::kBlockRows*((p.tokens+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(
        descriptors,p,a,domains,LinearBf16Output{nullptr,p.rows},LinearIdentityEpilogue{});
}
#endif

}
struct PquantBlasContext::Impl {
    int device;
    std::unique_ptr<BlasHandle> blas;
    std::unique_ptr<LtContext> lt;
    DeviceBuffer vocabulary_transpose;
    const unsigned char* vocabulary_codes = nullptr;
    explicit Impl(int ordinal) : device(ordinal) {
        CudaDeviceScope scope(Device::cuda(device));
        blas = std::make_unique<BlasHandle>();
        lt = std::make_unique<LtContext>();
    }
    ~Impl() {
        try {
            CudaDeviceScope scope(Device::cuda(device));
            lt.reset();
            blas.reset();
        } catch (...) {
            // The handle destructors do not throw, including on a lost device.
            // Member destruction still releases the library-owned resources.
        }
    }
};
namespace {
thread_local PquantBlasContext::Impl *active_blas = nullptr;
BlasHandle &prepared_blas() {
    if (active_blas) return *active_blas->blas;
    // Direct operator calls lazily prepare thread-local handles outside capture.
    thread_local BlasHandle fallback;
    return fallback;
}
packed_blas::LtResources prepared_lt() {
    if (active_blas) return {active_blas->lt->handle, active_blas->lt->plans};
    thread_local LtContext fallback;
    return {fallback.handle, fallback.plans};
}
}
PquantBlasContext::PquantBlasContext(int device) : impl_(std::make_unique<Impl>(device)) {}
PquantBlasContext::~PquantBlasContext() = default;

bool PquantBlasContext::prepare_vocabulary_transpose(const unsigned char* codes, int rows,
                                                   int columns, cudaStream_t stream) {
    const auto device = Device::cuda(impl_->device);
    CudaDeviceScope scope(device);
    try {
        impl_->vocabulary_transpose = DeviceBuffer(device, std::size_t(rows) * columns);
    } catch (const DeviceAllocationError&) {
        return false;
    }
    packed_blas::transpose_s8<<<dim3(columns / 128, rows / 128), 256, 0, stream>>>(
        reinterpret_cast<const signed char*>(codes),
        static_cast<signed char*>(impl_->vocabulary_transpose.data()), rows, columns);
    CUDA_CHECK(cudaGetLastError());
    impl_->vocabulary_codes = codes;
    return true;
}

void PquantBlasContext::clear_vocabulary_transpose() noexcept {
    impl_->vocabulary_codes = nullptr;
    impl_->vocabulary_transpose = DeviceBuffer();
}

std::size_t PquantBlasContext::vocabulary_transpose_bytes() const noexcept {
    return impl_->vocabulary_transpose.size();
}

signed char* pquant_vocabulary_transpose(const unsigned char* codes, int tokens) {
    if (!active_blas || tokens != 32 || codes != active_blas->vocabulary_codes) return nullptr;
    return static_cast<signed char*>(active_blas->vocabulary_transpose.data());
}
PquantBlasScope::PquantBlasScope(PquantBlasContext &context) : previous_(active_blas) {
    active_blas = context.impl_.get();
}
PquantBlasScope::~PquantBlasScope() { active_blas = previous_; }

void pquant_bf16_blas(const __nv_bfloat16* weight,const __nv_bfloat16* input,float* output,
                     int n,int k,int t,int ld,void* workspace,cudaStream_t stream) {
    packed_blas::bf16_product(prepared_blas().value,weight,input,output,n,k,t,ld,workspace,stream);
}
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
bool sm75_s8_gemm_strided(const signed char* a, int lda, const signed char* w, int ldb,
                          std::int32_t* out, int ldc, int m, int n, int k, cudaStream_t stream);
#endif

void pquant_s8_blas(PquantOperands p,PquantA8Workspace a,cudaStream_t stream,const PquantDomains* explicit_domains) {
    const auto domains = explicit_domains ? *explicit_domains : pquant_domains(p.rows,a.shared_input_scales);
#if SHIFTER_NATIVE_HAS_SM75_CUTLASS
    // The transposed plane is consumed only by the outlier-correction finish;
    // sm75_s8_gemm_strided reads p.codes, a.codes and a.accum and never touches it.
    // The historical precedence below makes the two mutually exclusive, so a
    // resident INT8 weight can never use this GEMM. The switch separates those
    // decisions and fills the plane first, because the finish kernel selects its
    // gather shape from a.transposed alone and would otherwise read uninitialised
    // storage.
    //
    // CUTLASS is the default because it is 5.2% faster end to end on the reference
    // prefill, and the two backends agree bit for bit. INT8 x INT8 into INT32 is
    // exact integer arithmetic, so this is a scheduling choice, not a precision
    // one: 2,232,693 logits over three token sets and three chunk sizes matched
    // with identical MD5s. Set SHIFTER_A8_PREFER_CUTLASS=0 to restore cuBLAS.
    static const bool prefer_cutlass = [] {
        const char* v = std::getenv("SHIFTER_A8_PREFER_CUTLASS");
        return !(v && *v == '0');
    }();
    if (prefer_cutlass && a.transposed)
        packed_blas::fill_transposed(p.codes, a.transposed, p.rows, p.k, stream);
    if (prefer_cutlass || !a.transposed) {
        bool all_ok = true;
        for (int d = 0; d < domains.count; ++d) {
            const int lo = domains.begin[d];
            const int hi = d + 1 < domains.count ? domains.begin[d + 1] : p.rows;
            if (!sm75_s8_gemm_strided(
                    a.codes + std::int64_t(d) * p.tokens * p.k, p.k,
                    reinterpret_cast<const signed char*>(p.codes) + std::int64_t(lo) * p.k, p.k,
                    a.accum + lo, p.rows, p.tokens, hi - lo, p.k, stream)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#endif
    // The native executor binds this thread to its device and warms Ops before graph capture.
    auto &handle = prepared_blas();
    packed_blas::begin_s8(handle.value, p, a, stream);
    #if SHIFTER_NATIVE_HAS_TMA
    if(!explicit_domains && p.rows==14336 && p.k==5120) {
        int32_tma(p,a,stream);CUDA_CHECK(cudaGetLastError());return;
    }
    #endif
    packed_blas::s8_product(handle.value, SHIFTER_NATIVE_TARGET_RTX5090, prepared_lt, p, a, domains, stream);
    CUDA_CHECK(cudaGetLastError());
}
}
