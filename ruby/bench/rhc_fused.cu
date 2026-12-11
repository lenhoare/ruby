// ruby.cpp hyper-connection read as ONE persistent kernel (prototype). Same math as rhc.cu (see there), T = 3.
//
// Grid: 64 blocks x 8 warps, all resident (cooperative launch, checked with the occupancy API); two grid syncs.
//   phase 1 (down): block = K chunk ch (128 columns), warp = row group g (32 rows, lane = row): each warp's 4.3 KB of
//            down weights are loaded at launch (the whole 2.26 MB tensor in flight at once); x = R' * w_norm for the
//            chunk is staged in shared memory and read as a broadcast, so there are no warp reductions. Partial dots
//            go to P[ch][t][row] (no atomics: summed later in a fixed order, so the result is bitwise reproducible).
//            Row group 0's warps also write R' and the chunk's sums of squares; warp 7 does the 4 inject rows.
//            Then every warp issues its up-weight loads, which arrive during the sync and phase 2.
//   phase 2: every block rebuilds rs; block b reduces 12 of the 768 lo values (fixed order); block 0 the 12 inject.
//   phase 3 (up): block = 32 output columns d, warp = (stream c, K half), lane = row (interleaved repack), lo broadcast.
// Down rows 0..255 are repacked like the up rows: groups of 32 rows, per Q8_0 block [k4][row] u32 codes + [row] fp16
// scales (1088 B); the 4 inject rows stay [codes | scales]. Same bytes.
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "rhc.hpp"

namespace cg = cooperative_groups;

namespace {

constexpr int T = 3, N = 2048, HC = 4, D = N * HC, LR = 256, NR = LR + HC;
constexpr int G = 32, KBB = 8 * G * 4 + G * 2;      // 32-row group; 1088 B per Q8_0 block (32 columns)
constexpr int DKB = D / 32, UKB = LR / 32;           // 256 / 8 blocks a row
constexpr size_t DGRP = (size_t) DKB * KBB;          // 278528 B: one 32-row down group
constexpr size_t INJ_OFF = 8 * DGRP;                 // the 4 inject rows, [codes 8192 | scales 512] each
constexpr int IROW = D + 2 * DKB;                    // 8704
constexpr int NCH = 64, CK = D / NCH;                // 64 chunks of 128 columns (4 Q8_0 blocks)
constexpr int CKB = CK / 32;                         // 4
constexpr int NBLK = 64, NTHR = 256;
constexpr int UGRP = UKB * KBB;
// codes of one Q8_0 block in a 32-row group: [h 0..1][row] uint4 (k4 = 4h .. 4h+3), so a lane loads 16 B
#define CODE_OFF(k4, r) ((((k4) / 4 * G + (r)) * 4 + (k4) % 4) * 4)                      // 8704 B: one 32-row up group

// scratch layout (floats)
constexpr int P_OFF = 0;                             // P[ch][t][row]   64 x 3 x 256
constexpr int S_OFF = P_OFF + NCH * T * LR;          // S[t][ch]        3 x 64
constexpr int PI_OFF = S_OFF + T * NCH;              // PI[ch][t][4]    64 x 3 x 4
constexpr int LO_OFF = PI_OFF + NCH * T * HC;        // lo[t][k]        3 x 256
constexpr int SCRATCH = LO_OFF + T * LR;

__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#define STAMP(k) do { if (a.tstamp && tid == 0) a.tstamp[blockIdx.x * 8 + (k)] = gtime(); } while (0)
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ void unpack4(uint32_t w, float* f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = (float) (int8_t) (w >> (8 * i));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <bool PRE>   // PRE: x = R' * w_norm and the chunk sums of squares come from the previous kernel's epilogue
__global__ void __launch_bounds__(NTHR, 3) rhc_fused(ruby::RhcArgs a) {
    __shared__ float4 xs4[T][CK / 4];
    __shared__ float4 lo4[T][LR / 4];
    __shared__ float rs_s[T][HC];
    __shared__ float red[T][8];
    __shared__ float part[HC][T][G];
    __shared__ float res[HC][T][G];
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ch = blockIdx.x;
    float* sc = a.P;
    STAMP(0);
    if (a.tstamp && tid == 0) { unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); a.tstamp[blockIdx.x * 8 + 7] = sm; }

    // ---- phase 1: down. this warp's 4.3 KB of weights, then x
    const int c = ch / (NCH / HC);
    uint32_t q[CKB][8];
    float dsc[CKB];
    {
        const uint8_t* grp = a.wdi + (size_t) warp * DGRP + (size_t) ch * CKB * KBB;
#pragma unroll
        for (int i = 0; i < CKB; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 v = __ldg((const uint4*) (grp + i * KBB) + h * G + lane);
                q[i][4 * h] = v.x; q[i][4 * h + 1] = v.y; q[i][4 * h + 2] = v.z; q[i][4 * h + 3] = v.w;
            }
            dsc[i] = __half2float(__ldg((const __half*) (grp + i * KBB + 8 * G * 4) + lane));
        }
    }
    if (tid < CK) {
        const int col = ch * CK + tid;
        float xv[T];
        const float wn = PRE ? 0.f : __ldg(a.w_norm + col);
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = PRE ? __ldg(a.xr_in + (size_t) t * D + col) : a.R[(size_t) t * D + col];
        if (PRE) {
#pragma unroll
            for (int t = 0; t < T; ++t) ((float*) xs4[t])[tid] = xv[t];
        } else {
            float ss[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float gate = a.apply ? 2.0f * sigm(__ldg(a.inj_prev + t * HC + c) / HC) : 0.f;
                const float r = xv[t] + (a.apply ? a.bo_prev[(size_t) t * N + col % N] * gate : 0.f);
                a.Rp[(size_t) t * D + col] = r;
                ((float*) xs4[t])[tid] = r * wn;
                ss[t] = warp_sum(r * r);
            }
            if (lane == 0)
#pragma unroll
                for (int t = 0; t < T; ++t) red[t][warp] = ss[t];
        }
    }
    __syncthreads();
    STAMP(1);
    if (!PRE && tid < T) sc[S_OFF + tid * NCH + ch] = red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3];
    if (PRE && tid < T) sc[S_OFF + tid * NCH + ch] = a.ss_in[tid * NCH + ch];
    {
        float acc[T] = {};
#pragma unroll
        for (int i = 0; i < CKB; ++i) {
            float s[T] = {};
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                float w[4];
                unpack4(q[i][k4], w);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 l = xs4[t][i * 8 + k4];
                    s[t] = fmaf(w[0], l.x, fmaf(w[1], l.y, fmaf(w[2], l.z, fmaf(w[3], l.w, s[t]))));
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = fmaf(s[t], dsc[i], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) sc[P_OFF + (ch * T + t) * LR + warp * G + lane] = acc[t];
    }
    __syncthreads();
    STAMP(2);
    if (warp == 7) {   // the 4 inject rows of this chunk: lanes along K (4 columns each)
        const int col = ch * CK + lane * 4;
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const uint8_t* row = a.wdi + INJ_OFF + (size_t) r * IROW;
            float w[4];
            unpack4(__ldg((const uint32_t*) (row + col)), w);
            const float d = __half2float(__ldg((const __half*) (row + D) + col / 32));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 x = xs4[t][lane];
                const float v = warp_sum(d * (w[0] * x.x + w[1] * x.y + w[2] * x.z + w[3] * x.w));
                if (lane == 0) sc[PI_OFF + (ch * T + t) * HC + r] = v;
            }
        }
    }
    // the up weights for phase 3, in flight during the syncs: block = 32 columns d, warp = (stream uc, K half kh)
    const int uc = warp & 3, kh = warp >> 2, d = blockIdx.x * G + lane;
    uint32_t uq[UKB / 2][8];
    float usc[UKB / 2];
    {
        const uint8_t* grp = a.wup + (size_t) ((uc * N + blockIdx.x * G) / G) * UGRP;
#pragma unroll
        for (int i = 0; i < UKB / 2; ++i) {
            const int kb = kh * (UKB / 2) + i;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 v = __ldg((const uint4*) (grp + kb * KBB) + h * G + lane);
                uq[i][4 * h] = v.x; uq[i][4 * h + 1] = v.y; uq[i][4 * h + 2] = v.z; uq[i][4 * h + 3] = v.w;
            }
            usc[i] = __half2float(__ldg((const __half*) (grp + kb * KBB + 8 * G * 4) + lane));
        }
    }
    float xr[T];
    __syncthreads();
    STAMP(3);
    grid.sync();
    STAMP(4);

    // ---- phase 2: rs (every block), 12 lo values per block, inject (block 0); fixed summation order
    if (tid < T * HC) {
        const int t = tid / HC, cc = tid % HC;
        float v[NCH / HC];   // all 16 loads in flight; plain loads (see phase 3)
#pragma unroll
        for (int k = 0; k < NCH / HC; ++k) v[k] = sc[S_OFF + t * NCH + cc * (NCH / HC) + k];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < NCH / HC; ++k) s += v[k];
        rs_s[t][cc] = rsqrtf(s / N + a.eps);
    }
    __syncthreads();
    if (tid < 12 * 16) {   // 12 values, 16 threads each, 4 chunks a thread
        const int j = tid >> 4, sub = tid & 15, i = blockIdx.x * 12 + j, t = i / LR, k = i % LR;
        const int cc = sub >> 2;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < 4; ++m) v += sc[P_OFF + ((sub * 4 + m) * T + t) * LR + k];
        v *= rs_s[t][cc];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 16);
        if (sub == 0) { v /= HC; sc[LO_OFF + i] = v * sigm(v); }
    }
    if (blockIdx.x == 0 && tid >= 224 && tid < 224 + T * HC) {
        const int i = tid - 224, t = i / HC, r = i % HC;
        float pi[NCH];
#pragma unroll
        for (int k = 0; k < NCH; ++k) pi[k] = sc[PI_OFF + (k * T + t) * HC + r];
        float v = 0.f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < NCH / HC; ++k) s += pi[cc * (NCH / HC) + k];
            v += rs_s[t][cc] * s;
        }
        a.inject_out[t * HC + r] = v;
    }
    grid.sync();
    STAMP(5);

    // ---- phase 3: up
#pragma unroll
    for (int i = tid; i < T * LR; i += NTHR) ((float*) lo4)[i] = sc[LO_OFF + i];   // plain loads: a STRONG (ldcg) load queues behind the up-weight stream
    if (PRE) {
#pragma unroll
        for (int t = 0; t < T; ++t) xr[t] = __ldg(a.xr_in + (size_t) t * D + uc * N + d);
    } else {
        const float wn2 = __ldg(a.w_norm + uc * N + d);
#pragma unroll
        for (int t = 0; t < T; ++t) xr[t] = a.Rp[(size_t) t * D + uc * N + d] * wn2;
    }
    __syncthreads();
    float acc[T] = {};
#pragma unroll
    for (int i = 0; i < UKB / 2; ++i) {
        const int kb = kh * (UKB / 2) + i;
        float s[T] = {};
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            float w[4];
            unpack4(uq[i][k4], w);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 l = lo4[t][kb * 8 + k4];
                s[t] = fmaf(w[0], l.x, fmaf(w[1], l.y, fmaf(w[2], l.z, fmaf(w[3], l.w, s[t]))));
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = fmaf(s[t], usc[i], acc[t]);
    }
    if (kh == 1)
#pragma unroll
        for (int t = 0; t < T; ++t) part[uc][t][lane] = acc[t];
    __syncthreads();
    if (kh == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) res[uc][t][lane] = xr[t] * rs_s[t][uc] * sigm(acc[t] + part[uc][t][lane]);
    __syncthreads();
    STAMP(6);
    if (tid < T * G) {
        const int t = tid / G, j = tid % G;
        a.mixed[t * N + blockIdx.x * G + j] = 0.25f * (res[0][t][j] + res[1][t][j] + res[2][t][j] + res[3][t][j]);
    }
}

// the previous kernel's epilogue, stood in for (PRE): R' and x = R' * w_norm and the 64 chunk sums of squares
__global__ void __launch_bounds__(128) rhc_epilogue_standin(ruby::RhcArgs a, float* xr, float* ss) {
    const int ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = ch * CK + tid, c = ch / (NCH / HC);
    __shared__ float red[T][4];
    const float wn = __ldg(a.w_norm + col);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float gate = a.apply ? 2.0f * sigm(__ldg(a.inj_prev + t * HC + c) / HC) : 0.f;
        const float r = a.R[(size_t) t * D + col] + (a.apply ? a.bo_prev[(size_t) t * N + col % N] * gate : 0.f);
        a.Rp[(size_t) t * D + col] = r;
        xr[(size_t) t * D + col] = r * wn;
        const float s = warp_sum(r * r);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (tid < T) ss[tid * NCH + ch] = red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3];
}

}  // namespace

namespace ruby {

void rhc_fused_repack_down(const uint8_t* src, uint8_t* dst) {
    // src: GGUF Q8_0 hc_*_down_inject, 260 rows of 8192 (256 blocks x 34 B)
    const int rb = DKB * 34;
    for (int g = 0; g < 8; ++g)
        for (int kb = 0; kb < DKB; ++kb) {
            uint8_t* o = dst + (size_t) g * DGRP + (size_t) kb * KBB;
            for (int r = 0; r < G; ++r) {
                const uint8_t* b = src + (size_t) (g * G + r) * rb + kb * 34;
                for (int k4 = 0; k4 < 8; ++k4) std::memcpy(o + CODE_OFF(k4, r), b + 2 + 4 * k4, 4);
                std::memcpy(o + 8 * G * 4 + 2 * r, b, 2);
            }
        }
    for (int r = 0; r < HC; ++r) {
        const uint8_t* s = src + (size_t) (LR + r) * rb;
        uint8_t* d = dst + INJ_OFF + (size_t) r * IROW;
        for (int kb = 0; kb < DKB; ++kb) { std::memcpy(d + kb * 32, s + kb * 34 + 2, 32); std::memcpy(d + D + 2 * kb, s + kb * 34, 2); }
    }
}

void rhc_fused_repack_up(const uint8_t* src, uint8_t* dst) {
    // src: GGUF Q8_0 hc_*_up, 8192 rows of 256 (8 blocks x 34 B); dst: 32-row groups, per block [h][row] uint4 + [row] fp16
    for (int g = 0; g < D / G; ++g)
        for (int kb = 0; kb < UKB; ++kb) {
            uint8_t* o = dst + (size_t) g * UGRP + kb * KBB;
            for (int r = 0; r < G; ++r) {
                const uint8_t* b = src + (size_t) (g * G + r) * (UKB * 34) + kb * 34;
                for (int k4 = 0; k4 < 8; ++k4) std::memcpy(o + CODE_OFF(k4, r), b + 2 + 4 * k4, 4);
                std::memcpy(o + 8 * G * 4 + 2 * r, b, 2);
            }
        }
}

size_t rhc_fused_scratch_floats() { return SCRATCH; }

bool rhc_fused_check() {
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, rhc_fused<false>, NTHR, 0);
    int per_sm2 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm2, rhc_fused<true>, NTHR, 0);
    cudaFuncAttributes fa{};
    cudaFuncGetAttributes(&fa, rhc_fused<false>);
    std::printf("rhc_fused: %d regs, %zu B smem, %d / %d blocks per SM x %d SMs = %d resident (need %d)\n", fa.numRegs,
                fa.sharedSizeBytes, per_sm, per_sm2, sms, std::min(per_sm, per_sm2) * sms, NBLK);
    return std::min(per_sm, per_sm2) * sms >= NBLK;
}

void rhc_fused_read3(const RhcArgs& a, cudaStream_t s, bool pre) {
    RhcArgs b = a;
    void* args[] = {&b};
    cudaError_t e = pre ? cudaLaunchCooperativeKernel((const void*) rhc_fused<true>, NBLK, NTHR, args, 0, s)
                        : cudaLaunchCooperativeKernel((const void*) rhc_fused<false>, NBLK, NTHR, args, 0, s);
    if (e != cudaSuccess) std::fprintf(stderr, "rhc_fused launch: %s\n", cudaGetErrorString(e));
}

void rhc_epilogue_standin_launch(const RhcArgs& a, float* xr, float* ss, cudaStream_t s) {
    rhc_epilogue_standin<<<NCH, 128, 0, s>>>(a, xr, ss);
}

}  // namespace ruby

namespace {
template <int NS>
__global__ void __launch_bounds__(NTHR, 3) sync_probe(float* p) {
    cg::grid_group grid = cg::this_grid();
#pragma unroll
    for (int i = 0; i < NS; ++i) grid.sync();
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = 1.f;
}
}  // namespace
namespace ruby {
void rhc_sync_probe(int ns, float* p, cudaStream_t s) {
    void* args[] = {&p};
    const void* f = ns == 0 ? (const void*) sync_probe<0> : ns == 1 ? (const void*) sync_probe<1> : ns == 2 ? (const void*) sync_probe<2> : (const void*) sync_probe<8>;
    cudaLaunchCooperativeKernel(f, NBLK, NTHR, args, 0, s);
}
}  // namespace ruby
