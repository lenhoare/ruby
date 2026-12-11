// ruby.cpp expert kernels, prototype: IQ3_S gate/up (+SwiGLU, h to q8_1) and IQ3_S down, for n_embd 2048 / n_ff 512.
//
// What differs from Strata's native_gu_fused / native_down_lds:
//  * x-stationary: each lane owns fixed 32-weight sub-blocks of K and keeps the entries' activations for them in
//    registers for every row it computes, so activations are never re-read from shared memory per row.
//  * lossless repack (same bytes): each row is stored as [qs | signs | qh | scales | d] arrays instead of 110-byte
//    super-blocks, so a lane's qs is one aligned 8-byte load and a warp's loads are fully coalesced.
// The arithmetic per sub-block is ggml's vec_dot_iq3_s_q8_1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include "rexp.hpp"

namespace {

constexpr int kE = 2048, kF = 512;
constexpr int kGuRow = kE / 256 * 110;      // 880 bytes
constexpr int kDnRow = kF / 256 * 110;      // 220 bytes
constexpr size_t kUpOff = (size_t) kF * kGuRow, kDownOff = 2 * kUpOff;
constexpr int kGuSb = kE / 32, kDnSb = kF / 32;   // 64 / 16 sub-blocks a row

struct Q81 { half2 ds; int qs[8]; };   // block_q8_1, 36 bytes
static_assert(sizeof(Q81) == 36, "q8_1");

// one 32-weight IQ3_S sub-block -> 8 signed int8x4 words (ggml's vec_dot_iq3_s_q8_1 decode)
__device__ __forceinline__ void iq3s_decode(uint32_t q0, uint32_t q1, uint32_t qh, uint32_t sg, const uint32_t* grid, int w[8]) {
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qw = l0 < 4 ? q0 : q1;
        const uint32_t b0 = (qw >> (8 * (l0 & 3))) & 0xff, b1 = (qw >> (8 * ((l0 & 3) + 1))) & 0xff;
        const int gl = grid[b0 | ((qh << (8 - l0)) & 0x100)];
        const int gh = grid[b1 | ((qh << (7 - l0)) & 0x100)];
        const uint32_t s8 = (sg >> (4 * l0)) & 0xff;
        const int s0 = __vcmpne4(((s8 & 0x03) << 7) | ((s8 & 0x0C) << 21), 0);
        const int s1 = __vcmpne4(((s8 & 0x30) << 3) | ((s8 & 0xC0) << 17), 0);
        w[l0] = __vsub4(gl ^ s0, s0);
        w[l0 + 1] = __vsub4(gh ^ s1, s1);
    }
}

template <int NSB> struct RowIq3s {   // offsets inside one repacked row of NSB sub-blocks
    static constexpr int qs = 0, sg = 8 * NSB, qh = 12 * NSB, sc = 13 * NSB, d = 13 * NSB + NSB / 2;
};

// d * sum_t-independent part: returns the float factor (d * scale) and fills the 8 words
template <int NSB, bool Q64>
__device__ __forceinline__ float load_decode(const uint8_t* row, int sb, const uint32_t* grid, int w[8]) {
    using R = RowIq3s<NSB>;
    uint32_t q0, q1;
    if constexpr (Q64) { const uint2 q = __ldg((const uint2*) (row + R::qs) + sb); q0 = q.x; q1 = q.y; }
    else { q0 = __ldg((const uint32_t*) (row + R::qs) + 2 * sb); q1 = __ldg((const uint32_t*) (row + R::qs) + 2 * sb + 1); }
    const uint32_t sg = __ldg((const uint32_t*) (row + R::sg) + sb);
    const uint32_t qh = __ldg(row + R::qh + sb);
    const uint32_t sc = (__ldg(row + R::sc + sb / 2) >> (4 * (sb & 1))) & 0xf;
    const float d = __half2float(__ldg((const __half*) (row + R::d) + sb / 8));
    iq3s_decode(q0, q1, qh, sg, grid, w);
    return d * (float) (1 + 2 * sc);
}

__device__ __forceinline__ float warp_sum(float v, int width = 32) {
#pragma unroll
    for (int o = width / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- gate/up: block = 4 warps = 32 h rows of one expert; a warp takes 8 h rows (8 gate + 8 up weight rows)
template <int NTC>
__device__ __forceinline__ void gu_body(const uint8_t* blob, const int* ent_tok, int e0, const Q81* xq, Q81* hq,
                                        const uint32_t* grid, float (*hs)[32]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int xw[NTC][2][8];
    float xd[NTC][2];
#pragma unroll
    for (int t = 0; t < NTC; ++t) {
        const Q81* xr = xq + (size_t) ent_tok[e0 + t] * kGuSb;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const Q81* b = xr + lane + 32 * s;
#pragma unroll
            for (int l = 0; l < 8; ++l) xw[t][s][l] = b->qs[l];
            xd[t][s] = __low2float(b->ds);
        }
    }
    const int hr0 = blockIdx.x * 32 + warp * 8;
#pragma unroll 1
    for (int i = 0; i < 8; i += 2) {
        float acc[4][NTC];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const uint8_t* row = blob + ((rr & 1) ? kUpOff : 0) + (size_t) (hr0 + i + (rr >> 1)) * kGuRow;
#pragma unroll
            for (int t = 0; t < NTC; ++t) acc[rr][t] = 0.f;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                int w[8];
                const float f = load_decode<kGuSb, true>(row, lane + 32 * s, grid, w);
#pragma unroll
                for (int t = 0; t < NTC; ++t) {
                    int si = 0;
#pragma unroll
                    for (int l = 0; l < 8; ++l) si = __dp4a(w[l], xw[t][s][l], si);
                    acc[rr][t] += f * xd[t][s] * (float) si;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int t = 0; t < NTC; ++t) {
                const float gg = warp_sum(acc[2 * j][t]), uu = warp_sum(acc[2 * j + 1][t]);
                if (lane == 0) hs[t][warp * 8 + i + j] = gg / (1.0f + __expf(-gg)) * uu;
            }
    }
    __syncthreads();
    if (warp < NTC) {   // q8_1 of 32 h values, as ggml's quantize_q8_1
        const float v = hs[warp][lane];
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o)); sum += __shfl_xor_sync(0xffffffffu, sum, o); }
        const float d = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(v / d);
        Q81* o = hq + (size_t) (e0 + warp) * kDnSb + blockIdx.x;
        reinterpret_cast<int8_t*>(o->qs)[lane] = (int8_t) q;
        if (lane == 0) o->ds = make_half2(__float2half(d), __float2half(sum));
    }
}

__global__ void __launch_bounds__(128) rx_gu_iq3s(const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups,
                                                  const int* ent_tok, const Q81* xq, Q81* hq) {
    __shared__ uint32_t grid[512];
    __shared__ float hs[3][32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cn = grp_start[g + 1] - e0;
    if (cn <= 0) return;
    for (int i = threadIdx.x; i < 512; i += 128) grid[i] = iq3s_grid[i];
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    switch (cn) {
        case 1: gu_body<1>(blob, ent_tok, e0, xq, hq, grid, hs); break;
        case 2: gu_body<2>(blob, ent_tok, e0, xq, hq, grid, hs); break;
        default: gu_body<3>(blob, ent_tok, e0, xq, hq, grid, hs); break;
    }
}

// ---- down: block = 4 warps = 64 output rows; a half-warp takes one row (16 lanes = the row's 16 sub-blocks)
template <int NTC>
__device__ __forceinline__ void dn_body(const uint8_t* blob, const int* ent_dst, int e0, const Q81* hq, float* out,
                                        const uint32_t* grid) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, half = lane >> 4, sb = lane & 15;
    int xw[NTC][8];
    float xd[NTC];
#pragma unroll
    for (int t = 0; t < NTC; ++t) {
        const Q81* b = hq + (size_t) (e0 + t) * kDnSb + sb;
#pragma unroll
        for (int l = 0; l < 8; ++l) xw[t][l] = b->qs[l];
        xd[t] = __low2float(b->ds);
    }
    int dst[NTC];
#pragma unroll
    for (int t = 0; t < NTC; ++t) dst[t] = ent_dst[e0 + t];
    const int r0 = blockIdx.x * 64 + warp * 16 + half;
#pragma unroll 1
    for (int i = 0; i < 16; i += 8) {
        float acc[4][NTC];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const uint8_t* row = blob + kDownOff + (size_t) (r0 + i + 2 * rr) * kDnRow;
            int w[8];
            const float f = load_decode<kDnSb, false>(row, sb, grid, w);
#pragma unroll
            for (int t = 0; t < NTC; ++t) {
                int si = 0;
#pragma unroll
                for (int l = 0; l < 8; ++l) si = __dp4a(w[l], xw[t][l], si);
                acc[rr][t] = f * xd[t] * (float) si;
            }
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr)
#pragma unroll
            for (int t = 0; t < NTC; ++t) {
                const float v = warp_sum(acc[rr][t], 16);
                if (sb == 0) out[(size_t) dst[t] * kE + r0 + i + 2 * rr] = v;
            }
    }
}

__global__ void __launch_bounds__(128) rx_down_iq3s(const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups,
                                                    const int* ent_dst, const Q81* hq, float* out) {
    __shared__ uint32_t grid[512];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cn = grp_start[g + 1] - e0;
    if (cn <= 0) return;
    for (int i = threadIdx.x; i < 512; i += 128) grid[i] = iq3s_grid[i];
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    switch (cn) {
        case 1: dn_body<1>(blob, ent_dst, e0, hq, out, grid); break;
        case 2: dn_body<2>(blob, ent_dst, e0, hq, out, grid); break;
        default: dn_body<3>(blob, ent_dst, e0, hq, out, grid); break;
    }
}

}  // namespace

namespace ruby {

void rx_repack_iq3s_rows(const uint8_t* src, uint8_t* dst, int nrows, int k) {
    const int nsb = k / 256, ng = k / 32, rb = nsb * 110;
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* s = src + (size_t) r * rb;
        uint8_t* d = dst + (size_t) r * rb;
        for (int b = 0; b < nsb; ++b) {
            const uint8_t* sb = s + b * 110;   // d[2] qs[64] qh[8] signs[32] scales[4]
            std::memcpy(d + 0 + b * 64, sb + 2, 64);
            std::memcpy(d + 8 * ng + b * 32, sb + 74, 32);
            std::memcpy(d + 12 * ng + b * 8, sb + 66, 8);
            std::memcpy(d + 13 * ng + b * 4, sb + 106, 4);
            std::memcpy(d + 13 * ng + ng / 2 + b * 2, sb, 2);
        }
    }
}

void rx_expert_iq3s(const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups, const int* ent_dst,
                    const int* ent_tok, int cap_groups, const void* xq, void* hq, float* out, cudaStream_t s) {
    rx_gu_iq3s<<<dim3(kF / 32, cap_groups), 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, (const Q81*) xq, (Q81*) hq);
    rx_down_iq3s<<<dim3(kE / 64, cap_groups), 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, (const Q81*) hq, out);
}

}  // namespace ruby
