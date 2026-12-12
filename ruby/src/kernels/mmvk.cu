// ruby.cpp routed-expert mat-vec on the Q8_K activation image, in integers (dp4a).
//
// llama.cpp ran its routed experts on the CPU, where ggml's vec_dot_<type>_q8_K sums each 256-value superblock exactly
// as an integer (the sub-block sums times their integer scales) and takes one float product per superblock:
// sumf += (d_w * d_8) * bsum, then a constant (1/8 for the IQ2 kinds, 1/4 for IQ3_XXS). This kernel computes the same
// exact integers (the per-32 dot products are llama.cpp's CUDA ones from vecdotq.cuh, ggml-org/llama.cpp, MIT) and
// the same per-superblock float products, summed over the superblocks in order. Only that last order can differ from
// a given CPU build's SIMD kernel; the integer part is exact by construction.
#include "mmvk.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#ifndef MMVK_MINB
#define MMVK_MINB 5
#endif
namespace ruby::k {
namespace {

// the type's grid table, copied into shared memory by each block (lookups with scattered indices: few bank conflicts
// where L1 would touch a line per distinct index)
__shared__ uint32_t s_tab[2048];
template <ggml_type type>
__device__ __forceinline__ void tab_load() {
    const uint32_t* src = nullptr;
    int n = 0;
    if constexpr (type == GGML_TYPE_IQ2_XXS) { src = (const uint32_t*) iq2xxs_grid; n = 512; }
    else if constexpr (type == GGML_TYPE_IQ2_XS) { src = (const uint32_t*) iq2xs_grid; n = 1024; }
    else if constexpr (type == GGML_TYPE_IQ2_S) { src = (const uint32_t*) iq2s_grid; n = 2048; }
    else if constexpr (type == GGML_TYPE_IQ3_XXS) { src = (const uint32_t*) iq3xxs_grid; n = 256; }
    else if constexpr (type == GGML_TYPE_IQ3_S) { src = (const uint32_t*) iq3s_grid; n = 512; }
    else if constexpr (type == GGML_TYPE_IQ1_M) { src = (const uint32_t*) iq1s_grid_gpu; n = 2048; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) s_tab[i] = src[i];
}
// sign masks without the emulated SIMD byte ops: byte = 0xFF where t's byte is nonzero (each byte of t <= 0x80);
// (g ^ m) + (m & 0x01) negates the bytes of g under m (no carry: grid bytes are never 0)
__device__ __forceinline__ int nz4(uint32_t t) {
    const uint32_t h = (t + 0x7F7F7F7Fu) & 0x80808080u;
    return (int) (h | (h - (h >> 7)));
}
#ifndef MMVK_SPL
#define MMVK_SPL 4
#endif
// lanes per row: at least MMVK_SPL sub-blocks each when the row is short (a power of two, <= 32, >= 8: a superblock)
__host__ __device__ constexpr int mmvk_lanes(int nsub) {
    return nsub >= 32 * MMVK_SPL ? 32 : nsub / MMVK_SPL >= 8 ? nsub / MMVK_SPL : 8;
}

// one 32-value sub-block ib of a superblock: A (and B) its integer contributions to the superblock's sums
template <ggml_type type> struct Sub;

template <> struct Sub<GGML_TYPE_IQ2_XXS> {
    using block = block_iq2_xxs;
    static constexpr float K = 0.125f;
    template <int M>
    static __device__ __forceinline__ void dot(const block* bq2, int ib, const int (*u)[8], int* A, int*) {
        const int iqs = 2 * ib;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
        int sumi[M] = {};
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) s_tab)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = nz4(signs & 0x08040201);
            const int grid0 = (int) ((uint32_t) (grid_pos.x ^ signs0) + ((uint32_t) signs0 & 0x01010101u));
#pragma unroll
            for (int c = 0; c < M; ++c) sumi[c] = __dp4a(grid0, u[c][k0 + 0], sumi[c]);
            const int signs1 = nz4(signs & 0x80402010);
            const int grid1 = (int) ((uint32_t) (grid_pos.y ^ signs1) + ((uint32_t) signs1 & 0x01010101u));
#pragma unroll
            for (int c = 0; c < M; ++c) sumi[c] = __dp4a(grid1, u[c][k0 + 1], sumi[c]);
        }
#pragma unroll
        for (int c = 0; c < M; ++c) A[c] = sumi[c] * (int) (2 * (aux32 >> 28) + 1);
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int, float sumf) {
        return sumf + __half2float(b->d) * d8 * (float) A;
    }
};

template <> struct Sub<GGML_TYPE_IQ2_XS> {
    using block = block_iq2_xs;
    static constexpr float K = 0.125f;
    template <int M>
    static __device__ __forceinline__ void dot(const block* bq2, int ib, const int (*u)[8], int* A, int*) {
        const int iqs = 2 * ib;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = (const uint16_t*) &q2_packed;
        const int ls0 = bq2->scales[ib] & 0x0F, ls1 = bq2->scales[ib] >> 4;
        int sumi0[M] = {}, sumi1[M] = {};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2*) s_tab)[q2[l0 / 2] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = nz4(signs & 0x08040201);
            const int grid_l = (int) ((uint32_t) (grid_pos.x ^ signs0) + ((uint32_t) signs0 & 0x01010101u));
            const int signs1 = nz4(signs & 0x80402010);
            const int grid_h = (int) ((uint32_t) (grid_pos.y ^ signs1) + ((uint32_t) signs1 & 0x01010101u));
#pragma unroll
            for (int c = 0; c < M; ++c) {
                if (l0 < 4) {
                    sumi0[c] = __dp4a(grid_l, u[c][l0 + 0], sumi0[c]);
                    sumi0[c] = __dp4a(grid_h, u[c][l0 + 1], sumi0[c]);
                } else {
                    sumi1[c] = __dp4a(grid_l, u[c][l0 + 0], sumi1[c]);
                    sumi1[c] = __dp4a(grid_h, u[c][l0 + 1], sumi1[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < M; ++c) A[c] = sumi0[c] * (2 * ls0 + 1) + sumi1[c] * (2 * ls1 + 1);
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int, float sumf) {
        return sumf + __half2float(b->d) * d8 * (float) A;
    }
};

template <> struct Sub<GGML_TYPE_IQ2_S> {
    using block = block_iq2_s;
    static constexpr float K = 0.125f;
    template <int M>
    static __device__ __forceinline__ void dot(const block* bq2, int ib, const int (*u)[8], int* A, int*) {
        const int qs_packed = get_int_b2(bq2->qs, ib);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[ib];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + ib);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        const int ls0 = bq2->scales[ib] & 0x0F, ls1 = bq2->scales[ib] >> 4;
        int sumi0[M] = {}, sumi1[M] = {};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int* grid_pos = (const int*) ((const uint64_t*) s_tab + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
            const int signs0 = nz4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21));
            const int signs1 = nz4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17));
            const int grid_l = (int) ((uint32_t) (grid_pos[0] ^ signs0) + ((uint32_t) signs0 & 0x01010101u));
            const int grid_h = (int) ((uint32_t) (grid_pos[1] ^ signs1) + ((uint32_t) signs1 & 0x01010101u));
#pragma unroll
            for (int c = 0; c < M; ++c) {
                if (l0 < 4) {
                    sumi0[c] = __dp4a(grid_l, u[c][l0 + 0], sumi0[c]);
                    sumi0[c] = __dp4a(grid_h, u[c][l0 + 1], sumi0[c]);
                } else {
                    sumi1[c] = __dp4a(grid_l, u[c][l0 + 0], sumi1[c]);
                    sumi1[c] = __dp4a(grid_h, u[c][l0 + 1], sumi1[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < M; ++c) A[c] = sumi0[c] * (2 * ls0 + 1) + sumi1[c] * (2 * ls1 + 1);
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int, float sumf) {
        return sumf + __half2float(b->d) * d8 * (float) A;
    }
};

template <> struct Sub<GGML_TYPE_IQ3_XXS> {
    using block = block_iq3_xxs;
    static constexpr float K = 0.25f;
    template <int M>
    static __device__ __forceinline__ void dot(const block* bq3, int ib, const int (*u)[8], int* A, int*) {
        const int iqs = 2 * ib;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + ib);
        int sumi[M] = {};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(s_tab[q3[l0 + 0]], s_tab[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = nz4(signs & 0x08040201);
            const int grid_l = (int) ((uint32_t) (grid_pos.x ^ signs0) + ((uint32_t) signs0 & 0x01010101u));
            const int signs1 = nz4(signs & 0x80402010);
            const int grid_h = (int) ((uint32_t) (grid_pos.y ^ signs1) + ((uint32_t) signs1 & 0x01010101u));
#pragma unroll
            for (int c = 0; c < M; ++c) sumi[c] = __dp4a(grid_l, u[c][l0 + 0], sumi[c]);
#pragma unroll
            for (int c = 0; c < M; ++c) sumi[c] = __dp4a(grid_h, u[c][l0 + 1], sumi[c]);
        }
#pragma unroll
        for (int c = 0; c < M; ++c) A[c] = sumi[c] * (int) (2 * (aux32 >> 28) + 1);
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int, float sumf) {
        return sumf + __half2float(b->d) * d8 * (float) A;
    }
};

template <> struct Sub<GGML_TYPE_IQ3_S> {
    using block = block_iq3_s;
    static constexpr float K = 1.0f;
    template <int M>
    static __device__ __forceinline__ void dot(const block* bq3, int ib, const int (*u)[8], int* A, int*) {
        const int iqs = 2 * ib;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq3->qh[ib];
        const int signs_packed_32 = get_int_b2(bq3->signs, ib);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        int sumi[M] = {};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(s_tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                            s_tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = nz4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21));
            const int signs1 = nz4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17));
            const int grid_l = (int) ((uint32_t) (grid_pos.x ^ signs0) + ((uint32_t) signs0 & 0x01010101u));
            const int grid_h = (int) ((uint32_t) (grid_pos.y ^ signs1) + ((uint32_t) signs1 & 0x01010101u));
#pragma unroll
            for (int c = 0; c < M; ++c) sumi[c] = __dp4a(grid_l, u[c][l0 + 0], sumi[c]);
#pragma unroll
            for (int c = 0; c < M; ++c) sumi[c] = __dp4a(grid_h, u[c][l0 + 1], sumi[c]);
        }
#pragma unroll
        for (int c = 0; c < M; ++c) A[c] = sumi[c] * (1 + 2 * ((bq3->scales[ib / 2] >> (4 * (ib & 1))) & 0x0F));
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int, float sumf) {
        return sumf + __half2float(b->d) * d8 * (float) A;
    }
};

template <> struct Sub<GGML_TYPE_IQ1_M> {
    using block = block_iq1_m;
    static constexpr float K = 1.0f;
    // the GPU grid holds grid + 1 per nibble: the dot minus the plain sum of u is the CPU's sum over the int8 grid
    template <int M>
    static __device__ __forceinline__ void dot(const block* bq1, int ib, const int (*u)[8], int* A, int* B) {
        const int qs_packed = get_int_b4(bq1->qs, ib);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        int sum1[M][2] = {}, sum2[M][2] = {};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * ib + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = s_tab[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F, grid1 = (grid >> 4) & 0x0F0F0F0F;
#pragma unroll
            for (int c = 0; c < M; ++c) {
                const int dotg = __dp4a(grid1, u[c][l0 + 1], __dp4a(grid0, u[c][l0 + 0], 0));
                const int sumy = __dp4a(u[c][l0 + 1], 0x01010101, __dp4a(u[c][l0 + 0], 0x01010101, 0));
                sum1[c][l0 / 4] += dotg - sumy;
                sum2[c][l0 / 4] += (qhl & 0x08) ? -sumy : sumy;
            }
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        const int tmp = sc[ib / 2] >> (6 * (ib % 2));
        const int ls1 = 2 * ((tmp >> 0) & 0x07) + 1, ls2 = 2 * ((tmp >> 3) & 0x07) + 1;
#pragma unroll
        for (int c = 0; c < M; ++c) {
            A[c] = sum1[c][0] * ls1 + sum1[c][1] * ls2;
            B[c] = sum2[c][0] * ls1 + sum2[c][1] * ls2;
        }
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int B, float sumf) {
        const uint16_t* sc = (const uint16_t*) b->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __fmul_rn(__half2float(scale.f16), d8);
        return __fadd_rn(sumf, __fmul_rn(d, __fadd_rn((float) A, __fmul_rn(IQ1M_DELTA, (float) B))));
    }
};

template <> struct Sub<GGML_TYPE_Q4_K> {
    using block = block_q4_K;
    static constexpr float K = 1.0f;
    // A: scale_j * (q4 . q8) over the sub-block; B: min_j * (sum of q8) (the CPU's bsums times mins)
    template <int M>
    static __device__ __forceinline__ void dot(const block* b, int ib, const int (*u)[8], int* A, int* B) {
        const int* q4 = (const int*) (b->qs + 32 * (ib / 2));
        const int sh = 4 * (ib & 1);
        int dotv[M] = {}, sumy[M] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = (q4[i] >> sh) & 0x0F0F0F0F;
#pragma unroll
            for (int c = 0; c < M; ++c) {
                dotv[c] = __dp4a(v, u[c][i], dotv[c]);
                sumy[c] = __dp4a(0x01010101, u[c][i], sumy[c]);
            }
        }
        const uint8_t* s = b->scales;
        int sc, m;
        if (ib < 4) {
            sc = s[ib] & 63;
            m = s[ib + 4] & 63;
        } else {
            sc = (s[ib + 4] & 0xF) | ((s[ib - 4] >> 6) << 4);
            m = (s[ib + 4] >> 4) | ((s[ib] >> 6) << 4);
        }
#pragma unroll
        for (int c = 0; c < M; ++c) {
            A[c] = sc * dotv[c];
            B[c] = m * sumy[c];
        }
    }
    static __device__ __forceinline__ float acc(const block* b, float d8, int A, int B, float sumf) {
        const float2 dm = __half22float2(b->dm);
        return sumf + d8 * (dm.x * (float) A - dm.y * (float) B);
    }
};

// job j: y[j] = W_j x[j / x_div] (W_j = ptrs[j], or w0 when ptrs is null; a null W_j is skipped). A row's 32-value
// sub-blocks go to L = min(32, ncols / 32) lanes (32 / L rows per warp); each superblock's integers are reduced
// exactly over its 8 lanes, then its float product is added by the row's first lane, superblocks in order.
// (Doing an expert routed by several tokens once for all its columns was tried: slower, this kernel is bound by
// decode latency, not bytes; that needs the decoded weights reused across columns.)
// NR rows per lane group, interleaved so their loads are in flight together (each row's arithmetic unchanged)
template <ggml_type type, int NR>
__device__ __forceinline__ void mmvk_rows(const void* w, int nrows, int ncols, size_t row_bytes, const int8_t* xq,
                                          const float* xd, int x_div, float* y, int j, int bx = -1) {
    if (bx < 0) bx = blockIdx.x;
    using S = Sub<type>;
    using block = typename S::block;
    const int nsub = ncols / 32, L = mmvk_lanes(nsub), rpw = 32 / L;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, sl = lane % L, rw = lane / L;
    const int rbase = ((bx * 8 + warp) * rpw + rw) * NR;
    const block* row[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) row[i] = (const block*) ((const char*) w + (size_t) min(rbase + i, nrows - 1) * row_bytes);
    const int col = j / x_div;
    const int8_t* xqj = xq + (size_t) col * ncols;
    const float* xdj = xd + (size_t) col * (ncols / 256);
    float sumf[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) sumf[i] = 0.0f;
    for (int s0 = 0; s0 < nsub; s0 += L) {
        const int s = s0 + sl;
        int u[8];
        const int4 u0 = *(const int4*) (xqj + 32 * s), u1 = *(const int4*) (xqj + 32 * s + 16);
        u[0] = u0.x; u[1] = u0.y; u[2] = u0.z; u[3] = u0.w; u[4] = u1.x; u[5] = u1.y; u[6] = u1.z; u[7] = u1.w;
        const float d8 = xdj[s / 8];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            int A = 0, B = 0;
            const int (*uu)[8] = (const int (*)[8]) u;
            S::template dot<1>(row[i] + s / 8, s % 8, uu, &A, &B);
            sumf[i] = S::acc(row[i] + s / 8, d8, A, B, sumf[i]);   // per lane: its sub-blocks' float products
        }
    }
#pragma unroll
    for (int i = 0; i < NR; ++i)
        for (int o = 1; o < L; o <<= 1) sumf[i] += __shfl_xor_sync(0xffffffffu, sumf[i], o);
    if (sl == 0)
#pragma unroll
        for (int i = 0; i < NR; ++i)
            if (rbase + i < nrows) y[(size_t) j * nrows + rbase + i] = S::K * sumf[i];
}
template <ggml_type type, int NR>
__global__ void __launch_bounds__(256) k_mmvk(const void* const* ptrs, const void* w0, int nrows, int ncols,
                                              size_t row_bytes, const int8_t* __restrict__ xq,
                                              const float* __restrict__ xd, int x_div, float* __restrict__ y) {
    const int j = blockIdx.y;
    const void* w = ptrs ? ptrs[j] : w0;
    if (!w) return;
    tab_load<type>();
    __syncthreads();
    mmvk_rows<type, NR>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, j);
}

// Experts routed by several tokens (code prompt, W 3: of 207k expert-layer-windows, 45k serve 2 tokens and 22k 3,
// so 30% of the decodes and weight reads are saved): the block of job j's first occurrence (by pointer) does every job of that expert
// (up to MC, columns c), decoding each weight sub-block once and taking its integer dot with each column; per column
// the integers and the ordered float sum are exactly k_mmvk's. Blocks of later occurrences return.
template <ggml_type type, int M>
__device__ __forceinline__ void mmvk_cols(const void* w, int nrows, int ncols, size_t row_bytes, const int8_t* xq,
                                          const float* xd, int x_div, float* y, const int* mj, int r) {
    using S = Sub<type>;
    using block = typename S::block;
    const int nsub = ncols / 32, L = mmvk_lanes(nsub), rpw = 32 / L;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, sl = lane % L, rw = lane / L;
    const block* row = (const block*) ((const char*) w + (size_t) min(r, nrows - 1) * row_bytes);
    const int8_t* xqc[M];
    const float* xdc[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        const int col = mj[c] / x_div;
        xqc[c] = xq + (size_t) col * ncols;
        xdc[c] = xd + (size_t) col * (ncols / 256);
    }
    float sumf[M];
#pragma unroll
    for (int c = 0; c < M; ++c) sumf[c] = 0.0f;
    for (int s0 = 0; s0 < nsub; s0 += L) {
        const int s = s0 + sl;
        int u[M][8];
#pragma unroll
        for (int c = 0; c < M; ++c) {
            const int4 u0 = *(const int4*) (xqc[c] + 32 * s), u1 = *(const int4*) (xqc[c] + 32 * s + 16);
            u[c][0] = u0.x; u[c][1] = u0.y; u[c][2] = u0.z; u[c][3] = u0.w;
            u[c][4] = u1.x; u[c][5] = u1.y; u[c][6] = u1.z; u[c][7] = u1.w;
        }
        int A[M], B[M];
#pragma unroll
        for (int c = 0; c < M; ++c) { A[c] = 0; B[c] = 0; }
        S::template dot<M>(row + s / 8, s % 8, u, A, B);
#pragma unroll
        for (int c = 0; c < M; ++c) sumf[c] = S::acc(row + s / 8, xdc[c][s / 8], A[c], B[c], sumf[c]);
    }
#pragma unroll
    for (int c = 0; c < M; ++c)
        for (int o = 1; o < L; o <<= 1) sumf[c] += __shfl_xor_sync(0xffffffffu, sumf[c], o);
    if (sl == 0 && r < nrows)
#pragma unroll
        for (int c = 0; c < M; ++c) y[(size_t) mj[c] * nrows + r] = S::K * sumf[c];
}

template <ggml_type type, int MNR>
__global__ void __launch_bounds__(256, MMVK_MINB) k_mmvk_multi(const void* const* ptrs, int nrows, int ncols, size_t row_bytes,
                                                    const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                    int x_div, float* __restrict__ y, int nj,
                                                    const void* const* ptrs2, float* __restrict__ y2,
                                                    const int* mask, int want) {
    // blockIdx.y: job j of the first matrix set (ptrs -> y), or with ptrs2 also of the second (ptrs2 -> y2: the up
    // projections launched with the gates, same input)
    constexpr int MC = 4;
    const int j = blockIdx.y % nj;
    if (blockIdx.y >= nj) { ptrs = ptrs2; y = y2; }
    // the job list in shared memory, each job's columns found from it (one parallel load, not a serial scan)
    __shared__ const void* sp[32];
    __shared__ int smj[MC], sm, slead;
    if (threadIdx.x < nj) sp[threadIdx.x] = mask && mask[threadIdx.x] != want ? nullptr : ptrs[threadIdx.x];
    tab_load<type>();
    __syncthreads();
    const void* w = sp[j];
    if (!w) return;
    if (threadIdx.x < 32) {   // warp 0: is j the first occurrence; which later jobs share it (in order)
        const int i = threadIdx.x;   // nj <= 32 (the launcher)
        const bool same = i < nj && sp[i] == w;
        const bool earlier = __any_sync(0xffffffffu, same && i < j);
        unsigned later = __ballot_sync(0xffffffffu, same && i > j);
        if (threadIdx.x == 0) {
            slead = !earlier;
            int m = 1;
            smj[0] = j;
            while (later && m < MC) { smj[m++] = __ffs(later) - 1; later &= later - 1; }
            sm = m;
        }
    }
    __syncthreads();
    if (!slead) return;
    const int m = sm;
    int mj[MC];
#pragma unroll
    for (int c = 0; c < MC; ++c) mj[c] = c < m ? smj[c] : j;
    // (more than MC jobs on one expert: the rest are not done here; the launcher only uses this kernel when
    // x_div columns cannot repeat an expert more than MC times)
    // 2 rows per lane group: one column interleaves them (k_mmvk's NR = 2), several take them in turn
    // row chunks blockIdx.x, + gridDim.x, ... (a block does several: its setup and table copy amortized)
    const int nsub = ncols / 32, L = mmvk_lanes(nsub), rpw = 32 / L;
    const int nbx = (nrows + 8 * rpw * MNR - 1) / (8 * rpw * MNR);
    for (int bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
        if (m == 1) {
            mmvk_rows<type, MNR>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, j, bx);
            continue;
        }
        const int r0 = ((bx * 8 + threadIdx.x / 32) * rpw + (threadIdx.x % 32) / L) * MNR;
        for (int i = 0; i < MNR; ++i) switch (m) {
            case 2: mmvk_cols<type, 2>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, mj, r0 + i); break;
            case 3: mmvk_cols<type, 3>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, mj, r0 + i); break;
            default: mmvk_cols<type, 4>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, mj, r0 + i); break;
        }
    }
}

// Wide (prefill): block (bx, e) does expert e's rows for every job routed to it (jobs[off[e] .. off[e + 1])), in
// tiles of 4 columns, each column exactly mmvk_cols' arithmetic (a short tile repeats its last job: same value, same
// place). blockIdx.y >= nexp: the second matrix set (w2 -> y2, the up projections with the gates). Row chunks
// blockIdx.x, + gridDim.x, ...: the table copy amortized.
template <ggml_type type, int WM>
__global__ void __launch_bounds__(256) k_mmvk_wide(const void* const* w1, float* __restrict__ y1, const void* const* w2,
                                                   float* __restrict__ y2, const int* __restrict__ off,
                                                   const int* __restrict__ jobs, int nexp, int nrows, int ncols,
                                                   size_t row_bytes, const int8_t* __restrict__ xq,
                                                   const float* __restrict__ xd, int x_div, int ws) {
    const int e = blockIdx.y % nexp;
    const void* const* wt = blockIdx.y >= nexp ? w2 : w1;
    float* y = blockIdx.y >= nexp ? y2 : y1;
    const int j0 = off[e], j1 = off[e + 1];
    const void* w = wt[(int64_t) e * ws];
    if (j0 == j1 || !w) return;
    tab_load<type>();
    __syncthreads();
    const int nsub = ncols / 32, L = mmvk_lanes(nsub), rpw = 32 / L;
    const int nbx = (nrows + 8 * rpw - 1) / (8 * rpw);
    for (int bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
        const int r = (bx * 8 + threadIdx.x / 32) * rpw + (threadIdx.x % 32) / L;
        int c0 = j0;
        if constexpr (WM == 16) {
            for (; c0 + 8 < j1; c0 += 16) {   // 16 columns a weight decode
                int mj[16];
                for (int c = 0; c < 16; ++c) mj[c] = jobs[min(c0 + c, j1 - 1)];
                mmvk_cols<type, 16>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, mj, r);
            }
        }
        if constexpr (WM >= 8) {
            for (; c0 + 4 < j1; c0 += 8) {   // 8 columns a weight decode (the tail: 4 at a time)
                int mj[8];
                for (int c = 0; c < 8; ++c) mj[c] = jobs[min(c0 + c, j1 - 1)];
                mmvk_cols<type, 8>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, mj, r);
            }
        }
        for (; c0 < j1; c0 += 4) {
            int mj[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) mj[c] = jobs[min(c0 + c, j1 - 1)];
            mmvk_cols<type, 4>(w, nrows, ncols, row_bytes, xq, xd, x_div, y, mj, r);
        }
    }
}

// the jobs of each expert: off [nexp + 1], jobs grouped by expert (one block; order within an expert is free)
__global__ void k_expert_csr(const int* ids, int nj, int nexp, int* off, int* jobs) {
    __shared__ int cnt[1024], pos[1024];
    for (int i = threadIdx.x; i < nexp; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < nj; j += blockDim.x) atomicAdd(&cnt[ids[j]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int a = 0;
        for (int i = 0; i < nexp; ++i) { off[i] = a; pos[i] = a; a += cnt[i]; }
        off[nexp] = a;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < nj; j += blockDim.x) jobs[atomicAdd(&pos[ids[j]], 1)] = j;
}

template <typename F>
bool dispatch(int type, F&& f) {
    switch ((ggml_type) type) {
#define X(n) case GGML_TYPE_##n: f(std::integral_constant<ggml_type, GGML_TYPE_##n>{}); return true;
        X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ1_M) X(Q4_K)
#undef X
    default: return false;
    }
}

void launch(int type, const void* const* ptrs, const void* w0, int njobs, int64_t nrows, int64_t ncols,
            size_t row_bytes, const int8_t* xq, const float* xd, int x_div, float* y, cudaStream_t s) {
    if (ncols % 256) throw std::runtime_error("mmvk: ncols must be a multiple of 256");
    static const int nr_env = std::getenv("RUBY_MMVK_NR") ? std::atoi(std::getenv("RUBY_MMVK_NR")) : 2;
    const int NRr = nr_env;
    const int nsub = (int) (ncols / 32), L = mmvk_lanes(nsub), rows_per_block = 8 * (32 / L) * NRr;
    const dim3 grid((unsigned) ((nrows + rows_per_block - 1) / rows_per_block), njobs);
    const bool ok = dispatch(type, [&](auto tc) {
        constexpr ggml_type t = decltype(tc)::value;
        if (NRr == 1) k_mmvk<t, 1><<<grid, 256, 0, s>>>(ptrs, w0, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, y);
        else if (NRr == 2) k_mmvk<t, 2><<<grid, 256, 0, s>>>(ptrs, w0, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, y);
        else k_mmvk<t, 4><<<grid, 256, 0, s>>>(ptrs, w0, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, y);
    });
    if (!ok) throw std::runtime_error("mmvk: unsupported type " + std::to_string(type));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmvk: ") + cudaGetErrorString(e));
}

}  // namespace

bool mmvk_supported(int type) { return dispatch(type, [](auto) {}); }

void mmvk_ptrs(int type, const void* const* ptrs, int njobs, int64_t nrows, int64_t ncols, size_t row_bytes,
               const int8_t* xq, const float* xd, int x_div, float* y, cudaStream_t s) {
    launch(type, ptrs, nullptr, njobs, nrows, ncols, row_bytes, xq, xd, x_div, y, s);
}
void mmvk_ptrs_shared(int type, const void* const* ptrs, int njobs, int64_t nrows, int64_t ncols, size_t row_bytes,
                      const int8_t* xq, const float* xd, int x_div, float* y, cudaStream_t s, const void* const* ptrs2,
                      float* y2, const int* mask, int want) {
    if (njobs > 32) {
        if (mask) throw std::runtime_error("mmvk_ptrs_shared: a job mask needs <= 32 jobs");   // the in-block job scan covers 32 jobs
        mmvk_ptrs(type, ptrs, njobs, nrows, ncols, row_bytes, xq, xd, x_div, y, s);
        if (ptrs2) mmvk_ptrs(type, ptrs2, njobs, nrows, ncols, row_bytes, xq, xd, x_div, y2, s);
        return;
    }
    if (ncols % 256 || ncols < 256) throw std::runtime_error("mmvk: ncols must be a multiple of 256");
    static const int mnr = std::getenv("RUBY_MMVK_MNR") ? std::atoi(std::getenv("RUBY_MMVK_MNR")) : 2;
    static const int G = std::getenv("RUBY_MMVK_G") ? std::atoi(std::getenv("RUBY_MMVK_G")) : 1;
    const int nsub = (int) (ncols / 32), L = mmvk_lanes(nsub), rows_per_block = 8 * (32 / L) * mnr;
    const int nbx = (int) ((nrows + rows_per_block - 1) / rows_per_block);
    const dim3 grid((unsigned) ((nbx + G - 1) / G), njobs * (ptrs2 ? 2 : 1));
    const bool ok = dispatch(type, [&](auto tc) {
        constexpr ggml_type t = decltype(tc)::value;
        if (mnr == 4)
            k_mmvk_multi<t, 4><<<grid, 256, 0, s>>>(ptrs, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, y, njobs, ptrs2, y2, mask, want);
        else if (mnr == 1)
            k_mmvk_multi<t, 1><<<grid, 256, 0, s>>>(ptrs, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, y, njobs, ptrs2, y2, mask, want);
        else
            k_mmvk_multi<t, 2><<<grid, 256, 0, s>>>(ptrs, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, y, njobs, ptrs2, y2, mask, want);
    });
    if (!ok) throw std::runtime_error("mmvk: unsupported type " + std::to_string(type));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmvk_ptrs_shared: ") + cudaGetErrorString(e));
}

void mmvk(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, const int8_t* xq, const float* xd,
          float* y, cudaStream_t s) {
    launch(type, nullptr, w, 1, nrows, ncols, row_bytes, xq, xd, 1, y, s);
}


void expert_csr(const int* ids, int nj, int nexp, int* off, int* jobs, cudaStream_t s) {
    if (nexp > 1024) throw std::runtime_error("expert_csr: at most 1024 experts");
    k_expert_csr<<<1, 1024, 0, s>>>(ids, nj, nexp, off, jobs);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("expert_csr: ") + cudaGetErrorString(e));
}

void mmvk_wide(int type, const void* const* w, float* y, const void* const* w2, float* y2, const int* off,
               const int* jobs, int nexp, int64_t nrows, int64_t ncols, size_t row_bytes, const int8_t* xq,
               const float* xd, int x_div, cudaStream_t s, int ws) {
    if (ncols % 256 || ncols < 256) throw std::runtime_error("mmvk_wide: ncols must be a multiple of 256");
    static const int gx = std::getenv("RUBY_WIDE_GX") ? std::atoi(std::getenv("RUBY_WIDE_GX")) : 8;
    const int nsub = (int) (ncols / 32), L = mmvk_lanes(nsub), rpb = 8 * (32 / L);
    const int nbx = (int) ((nrows + rpb - 1) / rpb);
    const dim3 grid((unsigned) std::min(nbx, gx), nexp * (w2 ? 2 : 1));
    const bool ok = dispatch(type, [&](auto tc) {
        constexpr ggml_type t = decltype(tc)::value;
        static const int wm = std::getenv("RUBY_WIDE_M") ? std::atoi(std::getenv("RUBY_WIDE_M")) : 8;
        if (wm == 16) k_mmvk_wide<t, 16><<<grid, 256, 0, s>>>(w, y, w2, y2, off, jobs, nexp, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, ws);
        else if (wm == 8) k_mmvk_wide<t, 8><<<grid, 256, 0, s>>>(w, y, w2, y2, off, jobs, nexp, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, ws);
        else k_mmvk_wide<t, 4><<<grid, 256, 0, s>>>(w, y, w2, y2, off, jobs, nexp, (int) nrows, (int) ncols, row_bytes, xq, xd, x_div, ws);
    });
    if (!ok) throw std::runtime_error("mmvk_wide: unsupported type " + std::to_string(type));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmvk_wide: ") + cudaGetErrorString(e));
}

}  // namespace ruby::k
