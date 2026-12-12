// ruby.cpp wide-prefill GEMM on tensor cores (M5.2b): y[c][r] = sum_k W[r][k] x[c][k] for many columns c.
// Weights dequantized (Fmt<T>::deq8, every format ruby reads) into fp16 tiles in shared memory, once per block for
// all its columns; activations fp16, each column pre-scaled by a power of two so its largest value stays below 2^14
// (exact scaling, undone on the output); fp32 accumulation (WMMA 16x16x16). Not bit-identical to the mat-vec path:
// prefill only, judged by the KL acceptance rule (ACCEPTANCE.md rule 3).
#include "tgemm.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
// the formats' lookup tables, shadowed in ruby::q by shared-memory copies (Fmt<T>::deq8 finds these first): scattered
// indices into global memory were the decode's cost; each block fills the ones its type uses (tab_fill)
namespace ruby::q {
__shared__ uint64_t iq2xxs_grid[256], iq2xs_grid[512], iq2s_grid[1024];
__shared__ uint32_t iq3xxs_grid[256], iq3s_grid[512], iq1s_grid_gpu[2048];
__shared__ uint8_t ksigns_iq2xs[128];
__shared__ int8_t kvalues_iq4nl[16];
}  // namespace ruby::q
#include "quant.cuh"

namespace ruby::k {
namespace {

using q::T;
using namespace nvcuda;

constexpr int BM = 64, BK = 128, LDS = BK + 8, NT = 128;

// per column: s = 2^e >= amax / 2^14 (1 when amax < 2^14); xh = half(x / s)
__global__ void k_tg_prep(const float* __restrict__ x, int K, __half* __restrict__ xh, float* __restrict__ xs) {
    const int c = blockIdx.x;
    const float* xc = x + (int64_t) c * K;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xc[i]));
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        amax = threadIdx.x < (int) blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (threadIdx.x == 0) red[0] = amax;
    }
    __syncthreads();
    amax = red[0];
    float s = 1.0f;
    if (amax >= 16384.0f) s = exp2f(ceilf(log2f(amax / 16384.0f)));
    if (threadIdx.x == 0) xs[c] = s;
    const float inv = 1.0f / s;   // a power of two: exact
    for (int i = threadIdx.x; i < K; i += blockDim.x) xh[(int64_t) c * K + i] = __float2half_rn(xc[i] * inv);
}

// Block (row tile, column tile, expert). Dense: w, columns 0..ncol. Grouped (jobs): expert e = blockIdx.z, weights
// tab[e * ts], its columns jobs[off[e] ..], activation row jobs[j] / x_div, output row jobs[j].
template <T t>
__device__ __forceinline__ void tab_fill() {
    auto cp = [](auto* d, const auto* src, int n) { for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = src[i]; };
    if constexpr (t == T::IQ2_XXS) cp(q::iq2xxs_grid, ::iq2xxs_grid, 256);
    if constexpr (t == T::IQ2_XS) cp(q::iq2xs_grid, ::iq2xs_grid, 512);
    if constexpr (t == T::IQ2_S) cp(q::iq2s_grid, ::iq2s_grid, 1024);
    if constexpr (t == T::IQ3_XXS) cp(q::iq3xxs_grid, ::iq3xxs_grid, 256);
    if constexpr (t == T::IQ3_S) cp(q::iq3s_grid, ::iq3s_grid, 512);
    if constexpr (t == T::IQ1_M) cp(q::iq1s_grid_gpu, ::iq1s_grid_gpu, 2048);
    if constexpr (t == T::IQ2_XXS || t == T::IQ2_XS || t == T::IQ2_S || t == T::IQ3_XXS || t == T::IQ3_S)
        cp(q::ksigns_iq2xs, ::ksigns_iq2xs, 128);
    if constexpr (t == T::IQ4_NL || t == T::IQ4_XS) cp(q::kvalues_iq4nl, ::kvalues_iq4nl, 16);
}

// BN columns a block: 64 (2 x 2 warps of 32 x 32) or 16 (4 x 1 warps of 16 x 16: experts with few jobs each)
template <T t, int BN>
__global__ void __launch_bounds__(NT) k_tgemm(const uint8_t* w, size_t row_bytes, int nrows, int K,
                                              const __half* __restrict__ xh, const float* __restrict__ xs, int ncol,
                                              float* __restrict__ y, const void* const* tab, int ts, const int* off,
                                              const int* jobs, int x_div) {
    constexpr int AB = (BM + BN) * LDS * 2, CB = BN * (BM + 4) * 4;
    __shared__ __align__(32) char sm[AB > CB ? AB : CB];   // the A and B tiles; C (after the k loop) over them
    __half* As = (__half*) sm;
    __half* Bs = As + BM * LDS;
    float* Cs = (float*) sm;
    __shared__ int src[BN], dst[BN];
    __shared__ float scl[BN];
    int j0 = blockIdx.y * BN, n;
    if (jobs) {
        const int e = blockIdx.z;
        const int a = off[e], b = off[e + 1];
        j0 += a;
        if (j0 >= b) return;
        n = min(BN, b - j0);
        w = (const uint8_t*) tab[(int64_t) e * ts];
        if (!w) return;
    } else
        n = min(BN, ncol - j0);
    const int r0 = blockIdx.x * BM, tid = threadIdx.x, warp = tid / 32;
    tab_fill<t>();
    if (tid < BN) {
        const int c = min(tid, n - 1);
        const int j = jobs ? jobs[j0 + c] : j0 + c;
        src[tid] = jobs ? j / x_div : j;
        dst[tid] = j;
        scl[tid] = xs[src[tid]];
    }
    __syncthreads();
    constexpr int FM = BN == 64 ? 2 : 1, FN = BN == 16 ? 1 : 2, WCN = BN / (16 * FN);
    const int wr = (warp / WCN) * 16 * FM, wc = (warp % WCN) * 16 * FN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jj = 0; jj < FN; ++jj) wmma::fill_fragment(acc[i][jj], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        // A: 64 rows x BK values in groups of 8 (16 threads along a row)
#pragma unroll
        for (int h = 0; h < BM * BK / 8 / NT; ++h) {
            const int gi = tid + h * NT, rr = gi / (BK / 8), gg = gi % (BK / 8);
            const int r = min(r0 + rr, nrows - 1);
            float o[8];
            q::Fmt<t>::deq8(w + (size_t) r * row_bytes, (k0 / 8) + gg, o);
            __half2* d2 = (__half2*) (As + rr * LDS + gg * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) d2[i] = __floats2half2_rn(o[2 * i], o[2 * i + 1]);
        }
        // B: 64 columns x 32 values (halves): 4 x 16 B per column, two per thread
#pragma unroll
        for (int h = 0; h < BN * (BK / 8) / NT; ++h) {
            const int gi = tid + h * NT, c = gi / (BK / 8), part = gi % (BK / 8);
            const uint4 v = *(const uint4*) (xh + (int64_t) src[c] * K + k0 + part * 8);
            *(uint4*) (Bs + c * LDS + part * 8) = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(fa[i], As + (wr + 16 * i) * LDS + kk, LDS);
#pragma unroll
            for (int jj = 0; jj < FN; ++jj) wmma::load_matrix_sync(fb[jj], Bs + (wc + 16 * jj) * LDS + kk, LDS);
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int jj = 0; jj < FN; ++jj) wmma::mma_sync(acc[i][jj], fa[i], fb[jj], acc[i][jj]);
        }
        __syncthreads();
    }
    // C (rows m, columns c) col-major in shared memory: Cs[c * (BM + 4) + m]
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jj = 0; jj < FN; ++jj)
            wmma::store_matrix_sync(Cs + (wc + 16 * jj) * (BM + 4) + wr + 16 * i, acc[i][jj], BM + 4, wmma::mem_col_major);
    __syncthreads();
    for (int i = tid; i < BM * BN; i += NT) {
        const int c = i / BM, m = i % BM;
        if (c < n && r0 + m < nrows) y[(int64_t) dst[c] * nrows + r0 + m] = Cs[c * (BM + 4) + m] * scl[c];
    }
}

template <typename F>
bool dispatch(int type, F&& f) {
    switch ((T) type) {
#define X(n) case T::n: f(std::integral_constant<T, T::n>{}); return true;
        RUBY_Q_FORMATS(X)
#undef X
    default: return false;
    }
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <int BN>
bool tg_experts(int type, const void* const* tab, int ts, const int* off, const int* jobs, int nexp, int maxcols,
                int64_t nrows, int64_t K, size_t row_bytes, const void* xh, const float* xs, int x_div, float* y,
                cudaStream_t s) {
    const dim3 grid((unsigned) ((nrows + BM - 1) / BM), (unsigned) ((maxcols + BN - 1) / BN), (unsigned) nexp);
    return dispatch(type, [&](auto tc) {
        k_tgemm<decltype(tc)::value, BN><<<grid, NT, 0, s>>>(nullptr, row_bytes, (int) nrows, (int) K, (const __half*) xh, xs,
                                                         0, y, tab, ts, off, jobs, x_div);
    });
}

}  // namespace

int tgemm_k_align() { return BK; }
bool tgemm_supported(int type) { return dispatch(type, [](auto) {}); }
size_t tgemm_act_bytes(int ncol, int64_t K) { return (size_t) ncol * K * 2; }

void tgemm_prep(const float* x, int ncol, int64_t K, void* xh, float* xs, cudaStream_t s) {
    if (K % BK) throw std::runtime_error("tgemm_prep: K must be a multiple of 128");
    k_tg_prep<<<ncol, 256, 0, s>>>(x, (int) K, (__half*) xh, xs);
    check("tgemm_prep");
}

void tgemm(int type, const void* w, int64_t nrows, int64_t K, size_t row_bytes, const void* xh, const float* xs,
           int ncol, float* y, cudaStream_t s) {
    constexpr int BN = 64;
    const dim3 grid((unsigned) ((nrows + BM - 1) / BM), (unsigned) ((ncol + BN - 1) / BN), 1);
    const bool ok = dispatch(type, [&](auto tc) {
        k_tgemm<decltype(tc)::value, BN><<<grid, NT, 0, s>>>((const uint8_t*) w, row_bytes, (int) nrows, (int) K,
                                                         (const __half*) xh, xs, ncol, y, nullptr, 0, nullptr, nullptr, 1);
    });
    if (!ok) throw std::runtime_error("tgemm: unsupported type " + std::to_string(type));
    check("tgemm");
}

void tgemm_experts(int type, const void* const* tab, int ts, const int* off, const int* jobs, int nexp, int maxcols,
                   int64_t nrows, int64_t K, size_t row_bytes, const void* xh, const float* xs, int x_div, float* y,
                   cudaStream_t s) {
    static const int bn = std::getenv("RUBY_TC_BN") ? std::atoi(std::getenv("RUBY_TC_BN")) : 32;
    const bool ok = bn == 16 ? tg_experts<16>(type, tab, ts, off, jobs, nexp, maxcols, nrows, K, row_bytes, xh, xs, x_div, y, s)
                  : bn == 64 ? tg_experts<64>(type, tab, ts, off, jobs, nexp, maxcols, nrows, K, row_bytes, xh, xs, x_div, y, s)
                             : tg_experts<32>(type, tab, ts, off, jobs, nexp, maxcols, nrows, K, row_bytes, xh, xs, x_div, y, s);
    if (!ok) throw std::runtime_error("tgemm_experts: unsupported type " + std::to_string(type));
    check("tgemm_experts");
}

}  // namespace ruby::k
