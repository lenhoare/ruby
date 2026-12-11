// ruby.cpp weight formats: one device function per ggml format that decodes 8 consecutive values of a row.
// The block layouts and lookup tables are ggml's own (ggml-common.h, MIT); the arithmetic follows ggml's CPU
// dequantize_row_* so results match ggml's to_float (checked by ruby-qcheck).
//
// Fmt<T>::QK   values per block,  Fmt<T>::BYTES bytes per block
// Fmt<T>::deq8(row, g, o)  values 8g .. 8g+7 of a row that starts at `row`
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#endif

namespace ruby::q {

enum class T : int { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17,
                     IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30 };

template <T t> struct Fmt;

__device__ __forceinline__ float h2f(ggml_half h) { return __half2float(h); }
__device__ __forceinline__ float sgn(uint8_t signs, int j) { return signs & (1u << j) ? -1.f : 1.f; }

template <> struct Fmt<T::F32> {
    static constexpr int QK = 1, BYTES = 4;
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const float* x = (const float*) row + 8 * g;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = x[j];
    }
};
template <> struct Fmt<T::F16> {
    static constexpr int QK = 1, BYTES = 2;
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const __half* x = (const __half*) row + 8 * g;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = __half2float(x[j]);
    }
};
template <> struct Fmt<T::BF16> {
    static constexpr int QK = 1, BYTES = 2;
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const uint16_t* x = (const uint16_t*) row + 8 * g;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = __uint_as_float((uint32_t) x[j] << 16);
    }
};

template <> struct Fmt<T::Q8_0> {
    static constexpr int QK = QK8_0, BYTES = sizeof(block_q8_0);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_q8_0& b = ((const block_q8_0*) row)[g / 4];
        const float d = h2f(b.d);
        const int8_t* q = b.qs + 8 * (g % 4);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = q[j] * d;
    }
};

// K-quant 6-bit scale/min pairs (ggml's get_scale_min_k4)
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <> struct Fmt<T::Q4_K> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_q4_K);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_q4_K& b = ((const block_q4_K*) row)[g / 32];
        const int p = 8 * (int) (g % 32), il = p / 64, hi = (p % 64) / 32, l = p % 32;
        int sc, m;
        scale_min_k4(2 * il + hi, b.scales, sc, m);
        const float d = h2f(b.dm.x) * sc, mn = h2f(b.dm.y) * m;
        const uint8_t* q = b.qs + 32 * il + l;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = __fsub_rn(__fmul_rn(d, (float) (hi ? q[j] >> 4 : q[j] & 0xF)), mn);
    }
};

template <> struct Fmt<T::Q5_K> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_q5_K);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_q5_K& b = ((const block_q5_K*) row)[g / 32];
        const int p = 8 * (int) (g % 32), il = p / 64, hi = (p % 64) / 32, l = p % 32;
        int sc, m;
        scale_min_k4(2 * il + hi, b.scales, sc, m);
        const float d = h2f(b.dm.x) * sc, mn = h2f(b.dm.y) * m;
        const uint8_t* q = b.qs + 32 * il + l;
        const uint8_t hm = (uint8_t) (1u << (2 * il + hi));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int v = (hi ? q[j] >> 4 : q[j] & 0xF) + (b.qh[l + j] & hm ? 16 : 0);
            o[j] = __fsub_rn(__fmul_rn(d, (float) v), mn);
        }
    }
};

template <> struct Fmt<T::Q6_K> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_q6_K);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_q6_K& b = ((const block_q6_K*) row)[g / 32];
        const int p = 8 * (int) (g % 32), ip = p / 128, qd = (p % 128) / 32, l = p % 32;
        const float d = h2f(b.d) * b.scales[8 * ip + l / 16 + 2 * qd];
        const uint8_t* ql = b.ql + 64 * ip + 32 * (qd & 1) + l;
        const uint8_t* qh = b.qh + 32 * ip + l;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lo = qd < 2 ? ql[j] & 0xF : ql[j] >> 4;
            o[j] = d * (float) ((lo | (((qh[j] >> (2 * qd)) & 3) << 4)) - 32);
        }
    }
};

template <> struct Fmt<T::IQ2_XXS> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq2_xxs);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq2_xxs& b = ((const block_iq2_xxs*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, il = (int) (g % 4);
        const uint16_t* q2 = b.qs + 4 * ib;
        const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + ((const uint8_t*) q2)[il]);
        const uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
        const float d = h2f(b.d) * (0.5f + (aux32 >> 28)) * 0.25f;
        const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d * grid[j] * sgn(signs, j);
    }
};

template <> struct Fmt<T::IQ2_XS> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq2_xs);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq2_xs& b = ((const block_iq2_xs*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, il = (int) (g % 4);
        const uint16_t q = b.qs[4 * ib + il];
        const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q & 511));
        const float d = h2f(b.d) * (0.5f + ((b.scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = ksigns_iq2xs[q >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d * grid[j] * sgn(signs, j);
    }
};

template <> struct Fmt<T::IQ2_S> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq2_s);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq2_s& b = ((const block_iq2_s*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, il = (int) (g % 4);
        const uint8_t* grid = (const uint8_t*) (iq2s_grid + (b.qs[4 * ib + il] | ((b.qh[ib] << (8 - 2 * il)) & 0x300)));
        const float d = h2f(b.d) * (0.5f + ((b.scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = b.qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d * grid[j] * sgn(signs, j);
    }
};

template <> struct Fmt<T::IQ3_XXS> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq3_xxs);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq3_xxs& b = ((const block_iq3_xxs*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, il = (int) (g % 4);
        const uint8_t* q3 = b.qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*) (b.qs + QK_K / 4) + 2 * ib;
        const uint8_t* g1 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 0]);
        const uint8_t* g2 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 1]);
        const uint32_t aux32 = gas[0] | ((uint32_t) gas[1] << 16);
        const float d = h2f(b.d) * (0.5f + (aux32 >> 28)) * 0.5f;
        const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = d * g1[j] * sgn(signs, j);
            o[j + 4] = d * g2[j] * sgn(signs, j + 4);
        }
    }
};

template <> struct Fmt<T::IQ3_S> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq3_s);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq3_s& b = ((const block_iq3_s*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, il = (int) (g % 4);
        const uint8_t* qs = b.qs + 8 * ib;
        const uint8_t* g1 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 0] | ((b.qh[ib] << (8 - 2 * il)) & 256)));
        const uint8_t* g2 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 1] | ((b.qh[ib] << (7 - 2 * il)) & 256)));
        const float d = h2f(b.d) * (1 + 2 * ((b.scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
        const uint8_t signs = b.signs[4 * ib + il];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = d * g1[j] * sgn(signs, j);
            o[j + 4] = d * g2[j] * sgn(signs, j + 4);
        }
    }
};

template <> struct Fmt<T::IQ1_M> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq1_m);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq1_m& b = ((const block_iq1_m*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, il = (int) (g % 4);
        const uint16_t* sc = (const uint16_t*) b.scales;
        const uint16_t u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const int ib16 = 2 * ib + il / 2;
        const float d = __half2float(__ushort_as_half(u16)) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
        const uint8_t qh = b.qh[2 * ib + il / 2];
        const float delta = qh & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
        uint32_t grid32[2];
        const int8_t* q = (const int8_t*) grid32;
        grid32[0] = iq1s_grid_gpu[b.qs[4 * ib + il] | (((qh >> 4 * (il % 2)) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
        grid32[0] &= 0x0f0f0f0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d * (q[j] + delta);
    }
};

template <> struct Fmt<T::IQ4_NL> {
    static constexpr int QK = QK4_NL, BYTES = sizeof(block_iq4_nl);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq4_nl& b = ((const block_iq4_nl*) row)[g / 4];
        const int s = (int) (g % 4);
        const float d = h2f(b.d);
        const uint8_t* q = b.qs + 8 * (s & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d * kvalues_iq4nl[s < 2 ? q[j] & 0xf : q[j] >> 4];
    }
};

template <> struct Fmt<T::IQ4_XS> {
    static constexpr int QK = QK_K, BYTES = sizeof(block_iq4_xs);
    __device__ static void deq8(const uint8_t* row, int64_t g, float* o) {
        const block_iq4_xs& b = ((const block_iq4_xs*) row)[g / 32];
        const int ib = (int) (g % 32) / 4, s = (int) (g % 4);
        const int ls = ((b.scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b.scales_h >> 2 * ib) & 3) << 4);
        const float d = h2f(b.d) * (ls - 32);
        const uint8_t* q = b.qs + 16 * ib + 8 * (s & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d * kvalues_iq4nl[s < 2 ? q[j] & 0xf : q[j] >> 4];
    }
};

// the formats this model uses, for dispatch: f(std::integral_constant<T, t>{})
#define RUBY_Q_FORMATS(X) X(F32) X(F16) X(BF16) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) \
                          X(IQ3_XXS) X(IQ3_S) X(IQ1_M) X(IQ4_NL) X(IQ4_XS)

}  // namespace ruby::q
