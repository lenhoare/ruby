// ruby.cpp hyper-connection read, prototype (Qwen4-35B-A3B: n_embd 2048, hc 4, hc_lr 256; Q8_0 weights; T = 3).
//
// Per token t (Strata's fused_gr contract, include/strata/kernels/fused_gr.hpp):
//   R'      = R + bo_prev * 2 sigmoid(inj_prev[c] / hc)        (apply)
//   rs[c]   = rsqrt(mean(R'[c]^2) + eps),  xn = R' * w_norm * rs
//   lo[k]   = silu((w_down[k] . xn) / hc)          k < 256
//   inj[c]  = w_inject[c] . xn                     (rows 256..259 of hc_*_down_inject)
//   mixed[d]= mean_c xn[c,d] * sigmoid(w_up[c*2048+d] . lo)
//
// The norm is a per-stream scale, so w . xn = sum_c rs[c] * (w_c . (R'_c * w_norm_c)): the down pass needs no norm
// first. It splits K into 16 chunks (one stream = 4 chunks) x 13 row groups = 208 blocks, accumulates per-stream
// partial dots P[row][t][c] and the sums of squares S[t][c] with atomics; the up pass rebuilds rs, lo and inj from
// them in its prologue, and its last block zeroes P / S for the next read.
// Weights: lossless repack of each Q8_0 row into [int8 codes | fp16 scales] (same bytes) so lanes load aligned.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "rhc.hpp"

namespace {

constexpr int T = 3, N = 2048, HC = 4, D = N * HC, LR = 256, NR = LR + HC;
constexpr int DROW = D + 2 * (D / 32);     // 8704: repacked down/inject row
constexpr int UROW = LR + 2 * (LR / 32);   // 272: repacked up row
constexpr int CK = 512, NCH = D / CK;      // down: 16 K chunks
constexpr int RPW = 5, WPB = 4, RPB = RPW * WPB, NRG = NR / RPB;   // 5 rows a warp, 20 a block, 13 row groups
static_assert(NRG * RPB == NR, "row groups");
constexpr int UPD = 16, UP_BLOCKS = N / UPD;   // up: 16 columns d a block (x 4 streams = 64 rows), 128 blocks

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ void unpack4(uint32_t w, float* f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = (float) (int8_t) (w >> (8 * i));
}

__global__ void __launch_bounds__(128) rhc_down(ruby::RhcArgs a) {
    const int ch = blockIdx.x, rg = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = ch / (N / CK), col0 = ch * CK + lane * 16;
    // 1. the weights first: they depend on nothing
    uint4 q[RPW];
    float dsc[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const uint8_t* row = a.wdi + (size_t) (rg * RPB + warp * RPW + i) * DROW;
        q[i] = __ldg((const uint4*) (row + col0));
        dsc[i] = __half2float(__ldg((const __half*) (row + D) + col0 / 32));
    }
    // 2. every token's activations at once
    float gate[T];
    float4 r4[T][4], b4[T][4], w4[4];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        gate[t] = a.apply ? __ldg(a.inj_prev + t * HC + c) : 0.f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            r4[t][v] = __ldg((const float4*) (a.R + (size_t) t * D + col0) + v);
            b4[t][v] = a.apply ? __ldg((const float4*) (a.bo_prev + (size_t) t * N + (col0 % N)) + v) : make_float4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) w4[v] = __ldg((const float4*) (a.w_norm + col0) + v);
    const bool writer = rg == 0 && warp == 0;
    float x[T][16];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float gt = a.apply ? 2.0f * sigm(gate[t] / HC) : 0.f;
        float ss = 0.f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            float4 r = r4[t][v];
            const float4 b = b4[t][v];
            r.x += b.x * gt; r.y += b.y * gt; r.z += b.z * gt; r.w += b.w * gt;
            x[t][4 * v + 0] = r.x * w4[v].x; x[t][4 * v + 1] = r.y * w4[v].y; x[t][4 * v + 2] = r.z * w4[v].z; x[t][4 * v + 3] = r.w * w4[v].w;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            if (writer) ((float4*) (a.Rp + (size_t) t * D + col0))[v] = r;
        }
        if (writer) {
            ss = warp_sum(ss);
            if (lane == 0) atomicAdd(a.S + t * HC + c, ss);
        }
    }
    float acc[RPW][T];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        float w[16];
        unpack4(q[i].x, w); unpack4(q[i].y, w + 4); unpack4(q[i].z, w + 8); unpack4(q[i].w, w + 12);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) s = fmaf(w[j], x[t][j], s);
            acc[i][t] = s * dsc[i];
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_sum(acc[i][t]);
            if (lane == 0) atomicAdd(a.P + ((rg * RPB + warp * RPW + i) * T + t) * HC + c, v);
        }
}

template <int MODE>   // experiments: 0 real, 1 no warp reductions, 2 no lo prologue, 3 no weight loads
__global__ void __launch_bounds__(128) rhc_up(ruby::RhcArgs a) {
    __shared__ float lo_s[T][LR];
    __shared__ float rs_s[T][HC];
    __shared__ float xr_s[T][HC][UPD];   // R' * w_norm (rs applied later)
    __shared__ float res[HC][T][UPD];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, c = tid >> 5, d0 = blockIdx.x * UPD;
    // 1. this warp's 16 weight rows and the block's R' * w_norm: independent of the down pass's sums
    uint2 q[UPD];
    float sc[UPD];
#pragma unroll
    for (int j = 0; j < UPD; ++j) {
        const uint8_t* row = a.wup + (size_t) (c * N + d0 + j) * UROW;
        if (MODE == 3) { q[j] = make_uint2(lane * 0x01010101u + j, j); sc[j] = 0.01f; continue; }
        q[j] = __ldg((const uint2*) row + lane);
        sc[j] = __half2float(__ldg((const __half*) (row + LR) + lane / 4));
    }
    for (int i = tid; i < T * HC * UPD; i += 128) {
        const int t = i / (HC * UPD), cc = (i / UPD) % HC, j = i % UPD, col = cc * N + d0 + j;
        xr_s[t][cc][j] = a.Rp[(size_t) t * D + col] * __ldg(a.w_norm + col);
    }
    // 2. rs, lo, inject from the partial sums
    if (tid < T * HC) rs_s[tid / HC][tid % HC] = rsqrtf(a.S[tid] / N + a.eps);
    __syncthreads();
    for (int i = tid; i < T * LR; i += 128) {
        const int t = i / LR, k = i % LR;
        if (MODE == 2) { lo_s[t][k] = 0.01f * k; continue; }
        const float4 p = *(const float4*) (a.P + (k * T + t) * HC);
        const float v = (rs_s[t][0] * p.x + rs_s[t][1] * p.y + rs_s[t][2] * p.z + rs_s[t][3] * p.w) / HC;
        lo_s[t][k] = v * sigm(v);
    }
    if (blockIdx.x == 0 && tid < T * HC) {
        const int t = tid / HC, cc = tid % HC;
        const float4 p = *(const float4*) (a.P + ((LR + cc) * T + t) * HC);
        a.inject_out[t * HC + cc] = rs_s[t][0] * p.x + rs_s[t][1] * p.y + rs_s[t][2] * p.z + rs_s[t][3] * p.w;
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); last = atomicAdd(a.counter, 1u) == gridDim.x - 1; }   // every block has read P / S
    float l[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) l[t][j] = lo_s[t][lane * 8 + j];
#pragma unroll
    for (int j = 0; j < UPD; ++j) {
        float w[8];
        unpack4(q[j].x, w); unpack4(q[j].y, w + 4);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s = fmaf(w[k], l[t][k], s);
            s = MODE == 1 ? s * sc[j] : warp_sum(s * sc[j]);
            if (lane == 0) res[c][t][j] = xr_s[t][c][j] * rs_s[t][c] * sigm(s);
        }
    }
    __syncthreads();
    if (last) {
        for (int i = tid; i < NR * T * HC; i += 128) a.P[i] = 0.f;
        if (tid < T * HC) a.S[tid] = 0.f;
        if (tid == 0) *a.counter = 0u;
    }
    if (tid < T * UPD) {
        const int t = tid / UPD, j = tid % UPD;
        a.mixed[t * N + d0 + j] = 0.25f * (res[0][t][j] + res[1][t][j] + res[2][t][j] + res[3][t][j]);
    }
}


constexpr int UG = 32, UKB = LR / 32, UKBB = 8 * UG * 4 + UG * 2;   // 32 rows a group, 8 Q8_0 blocks, 1088 B each
constexpr int UP2_BLOCKS = N / UG;                                    // 64: a block = 4 warps = the 4 streams of 32 d

__global__ void __launch_bounds__(256) rhc_up2(ruby::RhcArgs a) {
    __shared__ float4 lo4[T][LR / 4];
    __shared__ float rs_s[T][HC];
    __shared__ float part[HC][T][UG];
    __shared__ float res[HC][T][UG];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, c = (tid >> 5) & 3, kh = tid >> 7, d = blockIdx.x * UG + lane;
    constexpr int KBH = UKB / 2;
    const uint8_t* grp = a.wup + (size_t) ((c * N + blockIdx.x * UG) / UG) * (UKB * UKBB);
    // 1. this lane's row: 64 coalesced u32 code words + 8 scales; and its R' * w_norm
    uint32_t q[KBH][8];
    float sc[KBH];
#pragma unroll
    for (int i = 0; i < KBH; ++i) {
        const int kb = kh * KBH + i;
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) q[i][k4] = __ldg((const uint32_t*) (grp + kb * UKBB) + k4 * UG + lane);
        sc[i] = __half2float(__ldg((const __half*) (grp + kb * UKBB + 8 * UG * 4) + lane));
    }
    float xr[T];
    const float wn = __ldg(a.w_norm + c * N + d);
#pragma unroll
    for (int t = 0; t < T; ++t) xr[t] = a.Rp[(size_t) t * D + c * N + d] * wn;
    // 2. rs, lo, inject from the down pass's partial sums
    if (tid < T * HC) rs_s[tid / HC][tid % HC] = rsqrtf(a.S[tid] / N + a.eps);
    __syncthreads();
    float* lo_s = (float*) lo4;
    for (int i = tid; i < T * LR; i += 256) {
        const int t = i / LR, k = i % LR;
        const float4 p = *(const float4*) (a.P + (k * T + t) * HC);
        const float v = (rs_s[t][0] * p.x + rs_s[t][1] * p.y + rs_s[t][2] * p.z + rs_s[t][3] * p.w) / HC;
        lo_s[t * LR + k] = v * sigm(v);
    }
    if (blockIdx.x == 0 && tid < T * HC) {
        const int t = tid / HC, cc = tid % HC;
        const float4 p = *(const float4*) (a.P + ((LR + cc) * T + t) * HC);
        a.inject_out[t * HC + cc] = rs_s[t][0] * p.x + rs_s[t][1] * p.y + rs_s[t][2] * p.z + rs_s[t][3] * p.w;
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); last = atomicAdd(a.counter, 1u) == gridDim.x - 1; }
    // 3. the row's dot with lo, no reductions: lo is a shared-memory broadcast
    float acc[T] = {};
#pragma unroll
    for (int i = 0; i < KBH; ++i) {
        const int kb = kh * KBH + i;
        float s[T] = {};
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            float w[4];
            unpack4(q[i][k4], w);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 l = lo4[t][kb * 8 + k4];
                s[t] = fmaf(w[0], l.x, fmaf(w[1], l.y, fmaf(w[2], l.z, fmaf(w[3], l.w, s[t]))));
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = fmaf(s[t], sc[i], acc[t]);
    }
    if (kh == 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) part[c][t][lane] = acc[t];
    }
    __syncthreads();
    if (kh == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) res[c][t][lane] = xr[t] * rs_s[t][c] * sigm(acc[t] + part[c][t][lane]);
    }
    __syncthreads();
    if (last) {
        for (int i = tid; i < NR * T * HC; i += 256) a.P[i] = 0.f;
        if (tid < T * HC) a.S[tid] = 0.f;
        if (tid == 0) *a.counter = 0u;
    }
    if (tid < T * UG) {   // 96 outputs: the 4 streams' mean
        const int t = tid / UG, j = tid % UG;
        a.mixed[t * N + blockIdx.x * UG + j] = 0.25f * (res[0][t][j] + res[1][t][j] + res[2][t][j] + res[3][t][j]);
    }
}


// load-only probes: the same grids and access patterns as rhc_down / rhc_up2, no prologue, no math
__global__ void __launch_bounds__(128) probe_down(ruby::RhcArgs a) {
    const int ch = blockIdx.x, rg = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, col0 = ch * CK + lane * 16;
    uint32_t x = 0;
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const uint8_t* row = a.wdi + (size_t) (rg * RPB + warp * RPW + i) * DROW;
        const uint4 q = __ldg((const uint4*) (row + col0));
        x ^= q.x ^ q.y ^ q.z ^ q.w ^ __ldg((const uint16_t*) (row + D) + col0 / 32);
    }
    if (x == 0x12345678u) a.mixed[0] = 1.f;
}
__global__ void __launch_bounds__(256) probe_up(ruby::RhcArgs a) {
    const int tid = threadIdx.x, lane = tid & 31, c = (tid >> 5) & 3, kh = tid >> 7;
    const uint8_t* grp = a.wup + (size_t) ((c * N + blockIdx.x * UG) / UG) * (UKB * UKBB);
    uint32_t x = 0;
#pragma unroll
    for (int i = 0; i < UKB / 2; ++i) {
        const int kb = kh * (UKB / 2) + i;
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) x ^= __ldg((const uint32_t*) (grp + kb * UKBB) + k4 * UG + lane);
        x ^= __ldg((const uint16_t*) (grp + kb * UKBB + 8 * UG * 4) + lane);
    }
    if (x == 0x12345678u) a.mixed[1] = 1.f;
}

}  // namespace

namespace ruby {

void rhc_repack_q8_0_rows(const uint8_t* src, uint8_t* dst, int nrows, int k) {
    const int nb = k / 32, rb = nb * 34;
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* s = src + (size_t) r * rb;
        uint8_t* d = dst + (size_t) r * rb;
        for (int b = 0; b < nb; ++b) {
            std::memcpy(d + b * 32, s + b * 34 + 2, 32);
            std::memcpy(d + k + 2 * b, s + b * 34, 2);
        }
    }
}

void rhc_repack_up_interleaved(const uint8_t* src, uint8_t* dst) {
    // src: GGUF Q8_0, 8192 rows of 256 (8 blocks x 34 B); dst: groups of 32 rows, per block [k4][row] u32 codes, [row] fp16
    for (int g = 0; g < D / UG; ++g)
        for (int kb = 0; kb < UKB; ++kb) {
            uint8_t* o = dst + (size_t) g * UKB * UKBB + kb * UKBB;
            for (int r = 0; r < UG; ++r) {
                const uint8_t* b = src + (size_t) (g * UG + r) * UROW + kb * 34;
                for (int k4 = 0; k4 < 8; ++k4) std::memcpy(o + (k4 * UG + r) * 4, b + 2 + 4 * k4, 4);
                std::memcpy(o + 8 * UG * 4 + 2 * r, b, 2);
            }
        }
}

size_t rhc_scratch_floats() { return NR * T * HC + T * HC; }

void rhc_read3(const RhcArgs& a, cudaStream_t s) {
    static const bool probe = std::getenv("RHC_PROBE") != nullptr;
    if (probe) { probe_down<<<dim3(NCH, NRG), 128, 0, s>>>(a); probe_up<<<UP2_BLOCKS, 256, 0, s>>>(a); return; }
    rhc_down<<<dim3(NCH, NRG), 128, 0, s>>>(a);
    static const int mode = [] { const char* v = std::getenv("RHC_UP_MODE"); return v ? std::atoi(v) : 0; }();
    switch (mode) {
        case 1: rhc_up<1><<<UP_BLOCKS, 128, 0, s>>>(a); break;
        case 2: rhc_up<2><<<UP_BLOCKS, 128, 0, s>>>(a); break;
        case 3: rhc_up<3><<<UP_BLOCKS, 128, 0, s>>>(a); break;
        case 4: rhc_up<0><<<UP_BLOCKS, 128, 0, s>>>(a); break;
        default: rhc_up2<<<UP2_BLOCKS, 256, 0, s>>>(a); break;
    }
}

}  // namespace ruby
