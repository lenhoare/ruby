#include "mmv.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>

#include "quant.cuh"

namespace ruby::k {
namespace {

using q::T;

template <T t>
__global__ void k_dequant(const uint8_t* w, int64_t nrows, int64_t ngroups, size_t row_bytes, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one 8-value group
    if (i >= nrows * ngroups) return;
    const int64_t r = i / ngroups, g = i % ngroups;
    float o[8];
    q::Fmt<t>::deq8(w + r * row_bytes, g, o);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[r * ngroups * 8 + g * 8 + j] = o[j];
}

// float-activation mat-vec, one or two matrices (same type and width) on the same x: blocks [0, b0) for W0, the rest
// for W1. WPR warps per row (8 / WPR rows a block), lanes taking 8-value groups in turn, two groups in flight per lane;
// the warps' sums added in order through shared memory. (Not llama.cpp's order: within acceptance rule 1, ~1e-7.)
template <T t, int NT, int WPR>
__global__ void __launch_bounds__(256) k_mmvw(const uint8_t* w0, float* y0, int64_t n0, const uint8_t* w1, float* y1,
                                              int64_t n1, int64_t ncols, size_t row_bytes, const float* x, int ntok) {
    constexpr int RPB = 8 / WPR;
    const int64_t b0 = (n0 + RPB - 1) / RPB;
    const bool second = (int64_t) blockIdx.x >= b0;
    const uint8_t* w = second ? w1 : w0;
    float* y = second ? y1 : y0;
    const int64_t nrows = second ? n1 : n0;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, sub = warp % WPR, rl = warp / WPR;
    const int64_t r = ((int64_t) blockIdx.x - (second ? b0 : 0)) * RPB + rl;
    const bool valid = r < nrows;
    const uint8_t* row = w + (valid ? r : 0) * row_bytes;
    const int64_t ng = ncols / 8, step = 32 * WPR;
    __shared__ float part[8][NT];
    // wide (prefill): column tiles of NT, each exactly the one-launch arithmetic (columns past ntok repeat the last)
    for (int c0 = 0; c0 < ntok; c0 += NT) {
        const float* xt[NT];
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) xt[tk] = x + (int64_t) min(c0 + tk, ntok - 1) * ncols;
        float acc[NT] = {};
        int64_t g = sub * 32 + lane;
        if (valid) {
            for (; g + step < ng; g += 2 * step) {
                float o[8], o2[8];
                q::Fmt<t>::deq8(row, g, o);
                q::Fmt<t>::deq8(row, g + step, o2);
#pragma unroll
                for (int tk = 0; tk < NT; ++tk) {
                    const float* xa = xt[tk] + g * 8;
                    const float* xb = xt[tk] + (g + step) * 8;
                    const float4 a = *(const float4*) xa, b = *(const float4*) (xa + 4);
                    const float4 c = *(const float4*) xb, d = *(const float4*) (xb + 4);
                    acc[tk] += o[0] * a.x + o[1] * a.y + o[2] * a.z + o[3] * a.w + o[4] * b.x + o[5] * b.y + o[6] * b.z + o[7] * b.w;
                    acc[tk] += o2[0] * c.x + o2[1] * c.y + o2[2] * c.z + o2[3] * c.w + o2[4] * d.x + o2[5] * d.y + o2[6] * d.z + o2[7] * d.w;
                }
            }
            if (g < ng) {
                float o[8];
                q::Fmt<t>::deq8(row, g, o);
#pragma unroll
                for (int tk = 0; tk < NT; ++tk) {
                    const float4 a = *(const float4*) (xt[tk] + g * 8);
                    const float4 b = *(const float4*) (xt[tk] + g * 8 + 4);
                    acc[tk] += o[0] * a.x + o[1] * a.y + o[2] * a.z + o[3] * a.w + o[4] * b.x + o[5] * b.y + o[6] * b.z + o[7] * b.w;
                }
            }
        }
#pragma unroll
        for (int tk = 0; tk < NT; ++tk)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[tk] += __shfl_xor_sync(0xffffffffu, acc[tk], off);
        bool lead = true;
        if constexpr (WPR > 1) {
            if (c0 > 0) __syncthreads();
            if (lane == 0)
#pragma unroll
                for (int tk = 0; tk < NT; ++tk) part[warp][tk] = acc[tk];
            __syncthreads();
            lead = sub == 0;
            if (lead)
#pragma unroll
                for (int tk = 0; tk < NT; ++tk)
#pragma unroll
                    for (int k = 1; k < WPR; ++k) acc[tk] += part[warp + k][tk];
        }
        if (lead && lane == 0 && valid)
#pragma unroll
            for (int tk = 0; tk < NT; ++tk)
                if (c0 + tk < ntok) y[(int64_t) (c0 + tk) * nrows + r] = acc[tk];
    }
}

// rows ids[i] of a table (host-mapped or device) dequantized: out [n][ncols]
template <T t>
__global__ void k_embed_rows(const uint8_t* w, size_t row_bytes, const int* ids, int64_t ngroups, float* out) {
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (g >= ngroups) return;
    float o[8];
    q::Fmt<t>::deq8(w + (size_t) ids[i] * row_bytes, g, o);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[i * ngroups * 8 + g * 8 + j] = o[j];
}

// job j: y[j] = W_j x[j / x_div], W_j = ptrs[j] (null: skipped). One warp per row.
template <T t>
__global__ void __launch_bounds__(256) k_mmv_ptrs(const void* const* ptrs, int64_t nrows, int64_t ncols,
                                                  size_t row_bytes, const float* x, int x_div, float* y) {
    const int j = blockIdx.y;
    const uint8_t* w = (const uint8_t*) ptrs[j];
    if (!w) return;
    const int64_t r = (int64_t) blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (r >= nrows) return;
    const uint8_t* row = w + r * row_bytes;
    const float* xj = x + (int64_t) (j / x_div) * ncols;
    float acc[1] = {};
    const int64_t ng = ncols / 8;
    for (int64_t g = lane; g < ng; g += 32) {
        float o[8];
        q::Fmt<t>::deq8(row, g, o);
#pragma unroll
        for (int tk = 0; tk < 1; ++tk) {
            const float4 a = *(const float4*) (xj + tk * ncols + g * 8);
            const float4 b = *(const float4*) (xj + tk * ncols + g * 8 + 4);
            acc[tk] += o[0] * a.x + o[1] * a.y + o[2] * a.z + o[3] * a.w + o[4] * b.x + o[5] * b.y + o[6] * b.z + o[7] * b.w;
        }
    }
    float v = acc[0];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) y[(int64_t) j * nrows + r] = v;
}

// one warp per 32-value block (ggml quantize_q8_1, built with -use_fast_math)
__global__ void k_act_q8_1(const float* x, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const float xi = i < n ? x[i] : 0.0f;
    float amax = fabsf(xi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = __fdividef(amax, 127.0f);
    const float q = amax == 0.0f ? 0.0f : (float) (int8_t) roundf(__fdividef(xi, d));
    if (i < n) out[i] = q * __half2float(__float2half(d));
}

// one thread per 256-value block (ggml quantize_row_q8_K_ref; correctness only)
// one warp per 256-value block (lane l holds values l, l+32, ...): the same first-largest |x| and the same per-value
// arithmetic as the serial loop, so the image is identical
// out (the float image q*d) and/or oq/od (the int8 values and the block scale: block_q8_K's qs and d)
__global__ void k_act_q8_K(const float* x, float* out, int8_t* oq, float* od, int64_t nb) {
    const int lane = threadIdx.x & 31;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= nb) return;
    const float* xb = x + b * 256;
    float* ob = out ? out + b * 256 : nullptr;
    int8_t* qb = oq ? oq + b * 256 : nullptr;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = xb[lane + 32 * i];
    float amax = 0.0f;
    int idx = 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float ax = fabsf(v[i]);
        if (ax > amax) { amax = ax; idx = lane + 32 * i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a2 = __shfl_xor_sync(0xffffffffu, amax, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (a2 > amax || (a2 == amax && i2 < idx)) { amax = a2; idx = i2; }
    }
    if (amax == 0.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (ob) ob[lane + 32 * i] = 0.0f;
            if (qb) qb[lane + 32 * i] = 0;
        }
        if (od && lane == 0) od[b] = 0.0f;
        return;
    }
    const float mx = xb[idx];
    const float iscale = __fdiv_rn(-127.0f, mx);
    const float d = __fdiv_rn(1.0f, iscale);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = fminf(127.0f, rintf(__fmul_rn(iscale, v[i])));   // nearest_int: round half to even
        if (ob) ob[lane + 32 * i] = __fmul_rn(q, d);
        if (qb) qb[lane + 32 * i] = (int8_t) (int) q;
    }
    if (od && lane == 0) od[b] = d;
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

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

bool uses_q8_1(int type) {
    const T t = (T) type;
    return supported(type) && t != T::F32 && t != T::F16 && t != T::BF16;
}

void act_q8_1(const float* x, float* out, int64_t n, cudaStream_t s) {
    if (n % 32) throw std::runtime_error("act_q8_1: n must be a multiple of 32");
    k_act_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, out, n);
    check(cudaGetLastError(), "act_q8_1");
}

void act_q8_K(const float* x, float* out, int64_t n, cudaStream_t s) {
    if (n % 256) throw std::runtime_error("act_q8_K: n must be a multiple of 256");
    const int64_t nb = n / 256;
    k_act_q8_K<<<(unsigned) ((nb + 3) / 4), 128, 0, s>>>(x, out, nullptr, nullptr, nb);
    check(cudaGetLastError(), "act_q8_K");
}

__device__ __forceinline__ float sigm_m(float x) { return 1.0f / (1.0f + expf(-x)); }   // ops.cu's sigm
// h = g * sigmoid(g) * u (k_swiglu's), then k_act_q8_K's image of h: one warp per 256-value block
__global__ void k_swiglu_q8_K(const float* g, const float* u, float* h, int8_t* oq, float* od, int64_t nb) {
    const int lane = threadIdx.x & 31;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= nb) return;
    const float* gb = g + b * 256;
    const float* ub = u + b * 256;
    int8_t* qb = oq + b * 256;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gi = gb[lane + 32 * i];
        v[i] = gi * sigm_m(gi) * ub[lane + 32 * i];
        if (h) h[b * 256 + lane + 32 * i] = v[i];
    }
    float amax = 0.0f;
    int idx = 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float ax = fabsf(v[i]);
        if (ax > amax) { amax = ax; idx = lane + 32 * i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a2 = __shfl_xor_sync(0xffffffffu, amax, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (a2 > amax || (a2 == amax && i2 < idx)) { amax = a2; idx = i2; }
    }
    if (amax == 0.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) qb[lane + 32 * i] = 0;
        if (lane == 0) od[b] = 0.0f;
        return;
    }
    // the value at idx, from the lane that holds it (the serial definition reads x[idx])
    const float mx = __shfl_sync(0xffffffffu, v[(idx >> 5) & 7], idx & 31);
    const float iscale = __fdiv_rn(-127.0f, mx);
    const float d = __fdiv_rn(1.0f, iscale);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = fminf(127.0f, rintf(__fmul_rn(iscale, v[i])));
        qb[lane + 32 * i] = (int8_t) (int) q;
    }
    if (lane == 0) od[b] = d;
}
void swiglu_q8_K_int(const float* g, const float* u, float* h, int8_t* q, float* d, int64_t n, cudaStream_t s) {
    if (n % 256) throw std::runtime_error("swiglu_q8_K_int: n must be a multiple of 256");
    const int64_t nb = n / 256;
    k_swiglu_q8_K<<<(unsigned) ((nb + 3) / 4), 128, 0, s>>>(g, u, h, q, d, nb);
    check(cudaGetLastError(), "swiglu_q8_K_int");
}

void act_q8_K_int(const float* x, int8_t* q, float* d, int64_t n, cudaStream_t s) {
    if (n % 256) throw std::runtime_error("act_q8_K_int: n must be a multiple of 256");
    const int64_t nb = n / 256;
    k_act_q8_K<<<(unsigned) ((nb + 3) / 4), 128, 0, s>>>(x, nullptr, q, d, nb);
    check(cudaGetLastError(), "act_q8_K_int");
}

bool cpu_uses_q8_K(int type) {
    switch ((T) type) {
    case T::Q4_K: case T::Q5_K: case T::Q6_K: case T::IQ2_XXS: case T::IQ2_XS: case T::IQ2_S: case T::IQ3_XXS:
    case T::IQ3_S: case T::IQ1_M: case T::IQ4_XS: return true;
    default: return false;
    }
}

bool supported(int type) { return dispatch(type, [](auto) {}); }

void dequant(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, float* out, cudaStream_t s) {
    if (ncols % 8) throw std::runtime_error("dequant: ncols must be a multiple of 8");
    const bool ok = dispatch(type, [&](auto tc) {
        const int64_t n = nrows * (ncols / 8);
        k_dequant<decltype(tc)::value><<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const uint8_t*) w, nrows, ncols / 8,
                                                                                    row_bytes, out);
    });
    if (!ok) throw std::runtime_error("dequant: unsupported type " + std::to_string(type));
    check(cudaGetLastError(), "dequant");
}

void embed_rows(int type, const void* table, size_t row_bytes, int64_t ncols, const int* ids, int n, float* out,
                cudaStream_t s) {
    if (ncols % 8) throw std::runtime_error("embed_rows: ncols must be a multiple of 8");
    const bool ok = dispatch(type, [&](auto tc) {
        const int64_t ng = ncols / 8;
        k_embed_rows<decltype(tc)::value><<<dim3((unsigned) ((ng + 255) / 256), n), 256, 0, s>>>(
            (const uint8_t*) table, row_bytes, ids, ng, out);
    });
    if (!ok) throw std::runtime_error("embed_rows: unsupported type " + std::to_string(type));
    check(cudaGetLastError(), "embed_rows");
}

void mmv_ptrs(int type, const void* const* ptrs, int njobs, int64_t nrows, int64_t ncols, size_t row_bytes,
              const float* x, int x_div, float* y, cudaStream_t s) {
    if (ncols % 8) throw std::runtime_error("mmv_ptrs: ncols must be a multiple of 8");
    const bool ok = dispatch(type, [&](auto tc) {
        k_mmv_ptrs<decltype(tc)::value><<<dim3((unsigned) ((nrows + 7) / 8), njobs), 256, 0, s>>>(
            ptrs, nrows, ncols, row_bytes, x, x_div, y);
    });
    if (!ok) throw std::runtime_error("mmv_ptrs: unsupported type " + std::to_string(type));
    check(cudaGetLastError(), "mmv_ptrs");
}

namespace {
// warps per row from the width only (so a row's sum order never depends on what it is launched with): ~4 groups of
// 8 values per lane
int wpr_for(int64_t ncols) {
    const int64_t ng = ncols / 8;
    int wpr = 1;
    while (wpr < 8 && 128 * wpr * 2 <= ng) wpr *= 2;
    return wpr;
}
template <T t, int NT>
void launch_w(int wpr, const void* w0, float* y0, int64_t n0, const void* w1, float* y1, int64_t n1, int64_t ncols,
              size_t row_bytes, const float* x, int ntok, cudaStream_t s) {
    const int rpb = 8 / wpr;
    const dim3 grid((unsigned) ((n0 + rpb - 1) / rpb + (n1 + rpb - 1) / rpb));
    const uint8_t *a = (const uint8_t*) w0, *b = (const uint8_t*) w1;
    switch (wpr) {
    case 1: k_mmvw<t, NT, 1><<<grid, 256, 0, s>>>(a, y0, n0, b, y1, n1, ncols, row_bytes, x, ntok); break;
    case 2: k_mmvw<t, NT, 2><<<grid, 256, 0, s>>>(a, y0, n0, b, y1, n1, ncols, row_bytes, x, ntok); break;
    case 4: k_mmvw<t, NT, 4><<<grid, 256, 0, s>>>(a, y0, n0, b, y1, n1, ncols, row_bytes, x, ntok); break;
    default: k_mmvw<t, NT, 8><<<grid, 256, 0, s>>>(a, y0, n0, b, y1, n1, ncols, row_bytes, x, ntok); break;
    }
}
void mmvw(int type, const void* w0, int64_t n0, float* y0, const void* w1, int64_t n1, float* y1, int64_t ncols,
          size_t row_bytes, const float* x, int nt, cudaStream_t s, const char* what) {
    if (ncols % 8) throw std::runtime_error(std::string(what) + ": ncols must be a multiple of 8");
    if (nt < 1) throw std::runtime_error(std::string(what) + ": nt out of range");
    const int wpr = wpr_for(ncols);
    const bool ok = dispatch(type, [&](auto tc) {
        constexpr T t = decltype(tc)::value;
        switch (nt) {
        case 1: launch_w<t, 1>(wpr, w0, y0, n0, w1, y1, n1, ncols, row_bytes, x, 1, s); break;
        case 2: launch_w<t, 2>(wpr, w0, y0, n0, w1, y1, n1, ncols, row_bytes, x, 2, s); break;
        case 3: launch_w<t, 3>(wpr, w0, y0, n0, w1, y1, n1, ncols, row_bytes, x, 3, s); break;
        default: launch_w<t, 4>(wpr, w0, y0, n0, w1, y1, n1, ncols, row_bytes, x, nt, s); break;
        }
    });
    if (!ok) throw std::runtime_error(std::string(what) + ": unsupported type " + std::to_string(type));
    check(cudaGetLastError(), what);
}
}  // namespace

void mmv(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, const float* x, float* y, int nt,
         cudaStream_t s) {
    mmvw(type, w, nrows, y, nullptr, 0, nullptr, ncols, row_bytes, x, nt, s, "mmv");
}

void mmv2(int type, const void* w0, int64_t n0, float* y0, const void* w1, int64_t n1, float* y1, int64_t ncols,
          size_t row_bytes, const float* x, int nt, cudaStream_t s) {
    mmvw(type, w0, n0, y0, w1, n1, y1, ncols, row_bytes, x, nt, s, "mmv2");
}

}  // namespace ruby::k
