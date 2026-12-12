// ruby.cpp dense mat-vec on int8 activations: llama.cpp's CUDA mmvq (ggml-org/llama.cpp, MIT,
// ggml/src/ggml-cuda/mmvq.cu + quantize.cu), with the per-block dot products taken unchanged from the reference
// clone's vecdotq.cuh. Built with ggml-cuda's own flags (-use_fast_math), so each column is computed exactly as
// llama.cpp computes it for one token (n_ubatch = 1, the oracle's setting) on this GPU (sm_86: llama.cpp's
// generic parameter table): the same warps, rows per block, K-loop mapping and reductions. What differs: one launch
// computes up to 4 columns (the verify window) with each weight block loaded once for all of them; the columns'
// accumulators are separate, so every column is bit-identical to llama.cpp's one-column kernel.
#include "mmvq.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <string>

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

namespace ruby::k {
namespace {

typedef float (*vec_dot_t)(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                           const int& iqs);

// mmvq.cu's tables, for the types ruby routes here
constexpr __device__ vec_dot_t vec_dot_for(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:   return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:   return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:   return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ4_XS: return vec_dot_iq4_xs_q8_1;
        default:               return nullptr;
    }
}
constexpr __host__ __device__ int vdr_for(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:   return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:   return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:   return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS: return VDR_IQ4_XS_Q8_1_MMVQ;
        default:               return 1;
    }
}
constexpr size_t block_bytes(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return sizeof(block_q8_0);
        case GGML_TYPE_Q4_K:   return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:   return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:   return sizeof(block_q6_K);
        case GGML_TYPE_IQ4_XS: return sizeof(block_iq4_xs);
        default:               return 1;
    }
}
// calc_nwarps(type, 1, MMVQ_PARAMETERS_GENERIC): sm_86 is past the "Turing" table (Volta..Turing only), so llama.cpp
// runs the generic one: 4 warps for every type at one column (rows per block 1, or nwarps with small_k; the
// two-rows types Q2_K/Q3_K/IQ1_* are not routed here)
constexpr __host__ __device__ int nwarps_for(ggml_type) { return 4; }

// up to 4 matrices of one type and width in one launch (same activation): block b belongs to the first segment
// whose blk_end exceeds it; outputs are per segment [NC][nrows]
struct Segs {
    const void* w[4];
    float* y[4];
    int nrows[4], blk_end[4], n;
};

// mul_mat_vec_q<type, 1, false, small_k> with NC columns and RPB rows per block. A row's arithmetic depends only on
// nwarps (the k-loop's thread mapping and the reductions), not on RPB or the grid, so any RPB gives llama.cpp's bits;
// RPB is chosen for speed (more independent loads per thread). Rows past the end read the last row (not stored).
template <ggml_type type, int NC, int RPB, int MINB = 1>
__launch_bounds__(nwarps_for(type) * 32, MINB) __global__
void k_mmvq(const Segs sg, const block_q8_1* __restrict__ vy, int ncols_x, int stride_row_x, int stride_col_y, int ntok) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = vdr_for(type);
    constexpr int nwarps = nwarps_for(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_t vec_dot_q_cuda = vec_dot_for(type);

    // the segment, with constant indices only (a runtime index into the parameter struct would copy it to local
    // memory in every thread)
    const int bx = (int) blockIdx.x;
    const void* vx = sg.w[0];
    float* dst = sg.y[0];
    int nrows = sg.nrows[0], b = bx;
#pragma unroll
    for (int i = 1; i < 4; ++i)
        if (i < sg.n && bx >= sg.blk_end[i - 1]) { vx = sg.w[i]; dst = sg.y[i]; nrows = sg.nrows[i]; b = bx - sg.blk_end[i - 1]; }
    const int stride_col_dst = nrows;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = RPB * b;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

    int roff[RPB];
#pragma unroll
    for (int i = 0; i < RPB; ++i) roff[i] = min(row0 + i, nrows - 1) * stride_row_x;
    __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][NC][RPB][warp_size];
    dst += row0;

    // wide (prefill): the columns in tiles of NC, each tile exactly the one-launch arithmetic (columns past ntok
    // repeat the last one and are not stored); the block's weight rows stay in L1 across the tiles
    for (int c0 = 0; c0 < ntok; c0 += NC) {
        int cy[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) cy[j] = min(c0 + j, ntok - 1) * stride_col_y;
        float tmp[NC][RPB] = {{0.0f}};
        for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int i = 0; i < RPB; ++i)
                    tmp[j][i] += vec_dot_q_cuda(vx, &vy[cy[j] + kby], roff[i] + kbx, kqs);
            }
        }
        if (c0 > 0) __syncthreads();   // warp 0 has read the last tile's partial sums
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
#pragma unroll
                for (int i = 0; i < RPB; ++i) tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
        }
        __syncthreads();
        if (threadIdx.y > 0) continue;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps - 1; ++l) tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if (threadIdx.x == i && row0 + i < nrows && c0 + j < ntok) dst[(int64_t) (c0 + j) * stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// wide (prefill) k_mmvq: the same per-thread k-loop and the same reduction per (column, row) (warp 0's partial, then
// warps 1..3's in order, then the xor butterfly), but every warp's partial goes to shared memory and the four warps
// reduce different (column, row) pairs (k_mmvq leaves three warps waiting at the barrier); more blocks per SM
template <ggml_type type, int NC, int RPB, int MINB>
__launch_bounds__(nwarps_for(type) * 32, MINB) __global__
void k_mmvq_w(const Segs sg, const block_q8_1* __restrict__ vy, int ncols_x, int stride_row_x, int stride_col_y, int ntok) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = vdr_for(type);
    constexpr int nwarps = nwarps_for(type);
    static_assert(nwarps == 4, "wide: llama's 4-warp layout");
    constexpr int warp_size = 32;
    constexpr vec_dot_t vec_dot_q_cuda = vec_dot_for(type);
    const int bx = (int) blockIdx.x;
    const void* vx = sg.w[0];
    float* dst = sg.y[0];
    int nrows = sg.nrows[0], b = bx;
#pragma unroll
    for (int i = 1; i < 4; ++i)
        if (i < sg.n && bx >= sg.blk_end[i - 1]) { vx = sg.w[i]; dst = sg.y[i]; nrows = sg.nrows[i]; b = bx - sg.blk_end[i - 1]; }
    const int stride_col_dst = nrows;
    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = RPB * b;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;
    int roff[RPB];
#pragma unroll
    for (int i = 0; i < RPB; ++i) roff[i] = min(row0 + i, nrows - 1) * stride_row_x;
    __shared__ float sh[nwarps][NC][RPB][warp_size];
    dst += row0;
    for (int c0 = 0; c0 < ntok; c0 += NC) {
        int cy[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) cy[j] = min(c0 + j, ntok - 1) * stride_col_y;
        float tmp[NC][RPB] = {{0.0f}};
        for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
            for (int j = 0; j < NC; ++j)
#pragma unroll
                for (int i = 0; i < RPB; ++i) tmp[j][i] += vec_dot_q_cuda(vx, &vy[cy[j] + kby], roff[i] + kbx, kqs);
        }
        if (c0 > 0) __syncthreads();
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < RPB; ++i) sh[threadIdx.y][j][i][threadIdx.x] = tmp[j][i];
        __syncthreads();
#pragma unroll
        for (int p0 = 0; p0 < NC * RPB; p0 += nwarps) {
            const int p = p0 + threadIdx.y;
            if (p < NC * RPB) {
                const int j = p / RPB, i = p % RPB;
                float v = sh[0][j][i][threadIdx.x];
#pragma unroll
                for (int l = 1; l < nwarps; ++l) v += sh[l][j][i][threadIdx.x];
                v = warp_reduce_sum<warp_size>(v);
                if (threadIdx.x == i && row0 + i < nrows && c0 + j < ntok) dst[(int64_t) (c0 + j) * stride_col_dst + i] = v;
            }
        }
    }
}

// quantize.cu quantize_q8_1 (one 32-value block per warp; rows padded to whole blocks by the caller)
__global__ void k_q8_1_blocks(const float* __restrict__ x, block_q8_1* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int64_t ib = i / QK8_1, iqs = i % QK8_1;
    const float xi = x[i];
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);
    y[ib].qs[iqs] = q;
    if (iqs > 0) return;
    y[ib].ds = make_half2(d, d * sum);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// rows per block: llama.cpp's (1, or nwarps when small_k) unless RUBY_MMVQ_RPB overrides (tuning), or the tuned table
int g_rpb_override = std::getenv("RUBY_MMVQ_RPB") ? std::atoi(std::getenv("RUBY_MMVQ_RPB")) : -1;
// decode (one tile of NC columns): blocks per SM the launch bounds ask for (registers capped; bit-identical)
int g_mmvq_minb = std::getenv("RUBY_MMVQ_MINB") ? std::atoi(std::getenv("RUBY_MMVQ_MINB")) : 6;
int rpb_for(ggml_type type, int64_t ncols, int64_t nrows) {
    if (g_rpb_override > 0) return g_rpb_override;
    // measured (ruby-qcheck --mmvq-tune, results/mmvq-tune.txt): every choice is bit-identical, this is speed only
    switch (type) {
        case GGML_TYPE_Q8_0: {
            // wide and short (the hc down projection, 8192 x 260): fewer rows per block, more blocks
            static const int wide = std::getenv("RUBY_MMVQ_Q8W") ? std::atoi(std::getenv("RUBY_MMVQ_Q8W")) : 4;
            if (ncols >= 8192 && nrows < 1024) return wide;
            return ncols <= 512 || ncols >= 8192 ? 4 : 1;
        }
        case GGML_TYPE_Q4_K: return ncols <= 512 || (ncols == 2048 && nrows >= 4096) ? 4 : 2;
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K: return ncols <= 2048 ? 4 : 2;
        default:             return 2;
    }
}

// Short rows (their blocks need at most WPR of llama's 4 warps: Q8_0 rows of 256 or 512): each row gets only those
// warps, in llama's thread numbering, RW rows each. In k_mmvq the idle warps' partial sums are exactly +0, so warp 0's
// "tmp += tmp_shared[l]" adds the other active warp's sum and then +0s; under -use_fast_math those are add.ftz, and
// one add.ftz of +0 (flushing subnormals, -0 -> +0) is kept here. Same value per row as k_mmvq.
__device__ __forceinline__ float add_ftz(float a, float b) { float r; asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }

template <ggml_type type, int NC, int WPR, int RW, int MINB = 1>
__launch_bounds__(128, MINB) __global__
void k_mmvq_narrow(const Segs sg, const block_q8_1* __restrict__ vy, int ncols_x, int stride_row_x, int stride_col_y,
                   int ntok) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = vdr_for(type);
    constexpr int nwarps = nwarps_for(type);
    static_assert(nwarps == 4, "narrow rows: llama's 4-warp layout");
    constexpr int warp_size = 32;
    constexpr vec_dot_t vec_dot_q_cuda = vec_dot_for(type);
    constexpr int GROUPS = 4 / WPR, ROWS = GROUPS * RW;

    const int bx = (int) blockIdx.x;
    const void* vx = sg.w[0];
    float* dst = sg.y[0];
    int nrows = sg.nrows[0], b = bx;
#pragma unroll
    for (int i = 1; i < 4; ++i)
        if (i < sg.n && bx >= sg.blk_end[i - 1]) { vx = sg.w[i]; dst = sg.y[i]; nrows = sg.nrows[i]; b = bx - sg.blk_end[i - 1]; }
    const int stride_col_dst = nrows;

    const int grp = threadIdx.y / WPR;
    const int tid = warp_size * (threadIdx.y % WPR) + threadIdx.x;   // llama's thread index within the row
    const int row0 = ROWS * b + RW * grp;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

    int roff[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) roff[i] = min(row0 + i, nrows - 1) * stride_row_x;
    __shared__ float sh[GROUPS][NC][RW][warp_size];
    for (int c0 = 0; c0 < ntok; c0 += NC) {   // wide: column tiles, as k_mmvq
        int cy[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) cy[j] = min(c0 + j, ntok - 1) * stride_col_y;
        float tmp[NC][RW] = {{0.0f}};
        for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
            for (int j = 0; j < NC; ++j)
#pragma unroll
                for (int i = 0; i < RW; ++i) tmp[j][i] += vec_dot_q_cuda(vx, &vy[cy[j] + kby], roff[i] + kbx, kqs);
        }
        bool active = true;
        if constexpr (WPR == 2) {
            if (c0 > 0) __syncthreads();
            if (threadIdx.y % 2)
#pragma unroll
                for (int j = 0; j < NC; ++j)
#pragma unroll
                    for (int i = 0; i < RW; ++i) sh[grp][j][i][threadIdx.x] = tmp[j][i];
            __syncthreads();
            active = threadIdx.y % 2 == 0;
            if (active)
#pragma unroll
                for (int j = 0; j < NC; ++j)
#pragma unroll
                    for (int i = 0; i < RW; ++i) tmp[j][i] = add_ftz(tmp[j][i], sh[grp][j][i][threadIdx.x]);
        }
        if (!active) continue;
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                const float v = warp_reduce_sum<warp_size>(add_ftz(tmp[j][i], 0.0f));
                if (threadIdx.x == 0 && row0 + i < nrows && c0 + j < ntok) dst[(int64_t) (c0 + j) * stride_col_dst + row0 + i] = v;
            }
    }
}

template <ggml_type type, int NC, int RPB>
void launch_r(const Segs& sg, int64_t ncols, int stride_row, const void* yq, int ntok, cudaStream_t s) {
    static const int wk = std::getenv("RUBY_WIDE_K") ? std::atoi(std::getenv("RUBY_WIDE_K")) : 3;   // 0: k_mmvq; else MINB
    if constexpr (NC >= 4) if (ntok > NC && wk > 0) {
        const dim3 g((unsigned) sg.blk_end[sg.n - 1]), bl(32, nwarps_for(type));
        const block_q8_1* y = (const block_q8_1*) yq;
        const int scy = (int) (ncols / QK8_1);
        if (wk == 2) k_mmvq_w<type, NC, RPB, 2><<<g, bl, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok);
        else if (wk == 4) k_mmvq_w<type, NC, RPB, 4><<<g, bl, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok);
        else k_mmvq_w<type, NC, RPB, 3><<<g, bl, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok);
        return;
    }
    const unsigned nb = (unsigned) sg.blk_end[sg.n - 1];
    const dim3 bl(32, nwarps_for(type));
    const block_q8_1* y = (const block_q8_1*) yq;
    const int scy = (int) (ncols / QK8_1);
    switch (g_mmvq_minb) {
        case 6: k_mmvq<type, NC, RPB, 6><<<nb, bl, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok); break;
        case 4: k_mmvq<type, NC, RPB, 4><<<nb, bl, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok); break;
        default: k_mmvq<type, NC, RPB, 1><<<nb, bl, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok);
    }
}
int g_narrow_rw = std::getenv("RUBY_MMVQ_NRW") ? std::atoi(std::getenv("RUBY_MMVQ_NRW")) : 4;   // rows per warp (1, 2, 4)
bool g_narrow = !std::getenv("RUBY_MMVQ_NARROW") || std::atoi(std::getenv("RUBY_MMVQ_NARROW")) != 0;

template <ggml_type type, int NC>
void launch(Segs sg, int64_t ncols, size_t row_bytes, const void* yq, int rpb, int ntok, cudaStream_t s) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = vdr_for(type);
    const int64_t threads = ncols / qk * (qi / vdr);   // llama's busy threads per row
    if (g_narrow && nwarps_for(type) == 4 && threads <= 64 && g_rpb_override < 0) {
        const int wpr = threads <= 32 ? 1 : 2, rw = g_narrow_rw == 4 ? 4 : g_narrow_rw == 1 ? 1 : 2, rows = 4 / wpr * rw;
        int acc = 0;
        for (int i = 0; i < sg.n; ++i) { acc += (sg.nrows[i] + rows - 1) / rows; sg.blk_end[i] = acc; }
        const int stride_row = (int) (row_bytes / block_bytes(type));
        if (static const char* log = std::getenv("RUBY_MMVQ_LOG"); log) {
            static std::set<std::string> seen;
            char line[256];
            int n = std::snprintf(line, sizeof line, "%d %d %d %d %lld %zu", (int) type, NC, -rows, acc, (long long) ncols,
                                  row_bytes);
            for (int i = 0; i < sg.n; ++i) n += std::snprintf(line + n, sizeof line - n, " %d", sg.nrows[i]);
            if (seen.insert(line).second)
                if (FILE* f = std::fopen(log, "a")) { std::fputs(line, f); std::fputc('\n', f); std::fclose(f); }
        }
        const dim3 grid((unsigned) acc), block(32, 4);
        const block_q8_1* y = (const block_q8_1*) yq;
        const int scy = (int) (ncols / QK8_1);
        static const int nminb = std::getenv("RUBY_NARROW_MINB") ? std::atoi(std::getenv("RUBY_NARROW_MINB")) : 4;
#define NARROW(W_, R_) if (wpr == W_ && rw == R_) { if (nminb == 4) k_mmvq_narrow<type, NC, W_, R_, 4><<<grid, block, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok); \
    else if (nminb == 6) k_mmvq_narrow<type, NC, W_, R_, 6><<<grid, block, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok); \
    else k_mmvq_narrow<type, NC, W_, R_><<<grid, block, 0, s>>>(sg, y, (int) ncols, stride_row, scy, ntok); }
        NARROW(1, 1) NARROW(1, 2) NARROW(1, 4) NARROW(2, 1) NARROW(2, 2) NARROW(2, 4)
#undef NARROW
        check("mmvq_narrow");
        return;
    }
    int acc = 0;
    for (int i = 0; i < sg.n; ++i) { acc += (sg.nrows[i] + rpb - 1) / rpb; sg.blk_end[i] = acc; }
    const int stride_row = (int) (row_bytes / block_bytes(type));
    if (static const char* log = std::getenv("RUBY_MMVQ_LOG"); log) {   // shapes, to join with a profile's kernels
        static std::set<std::string> seen;
        char line[256];
        int n = std::snprintf(line, sizeof line, "%d %d %d %d %lld %zu", (int) type, NC, rpb, acc, (long long) ncols,
                              row_bytes);
        for (int i = 0; i < sg.n; ++i) n += std::snprintf(line + n, sizeof line - n, " %d", sg.nrows[i]);
        if (seen.insert(line).second)
            if (FILE* f = std::fopen(log, "a")) { std::fprintf(f, "%s\n", line); std::fclose(f); }
    }
    switch (rpb) {
        case 1: launch_r<type, NC, 1>(sg, ncols, stride_row, yq, ntok, s); break;
        case 2: launch_r<type, NC, 2>(sg, ncols, stride_row, yq, ntok, s); break;
        case 4: launch_r<type, NC, 4>(sg, ncols, stride_row, yq, ntok, s); break;
        case 8: launch_r<type, NC, 8>(sg, ncols, stride_row, yq, ntok, s); break;
        default: throw std::runtime_error("mmvq: rows per block 1, 2, 4 or 8");
    }
    check("mmvq");
}
template <ggml_type type>
void launch_nc(const Segs& sg, int64_t ncols, size_t row_bytes, const void* yq, int nt, cudaStream_t s) {
    int64_t rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.nrows[i];
    const int rpb = rpb_for(type, ncols, rows);
    switch (nt) {
        case 1: launch<type, 1>(sg, ncols, row_bytes, yq, rpb, 1, s); break;
        case 2: launch<type, 2>(sg, ncols, row_bytes, yq, rpb, 2, s); break;
        case 3: launch<type, 3>(sg, ncols, row_bytes, yq, rpb, 3, s); break;
        case 4: launch<type, 4>(sg, ncols, row_bytes, yq, rpb, 4, s); break;
        default: {   // wide: tiles of NC columns in one launch (RUBY_WIDE_NC 4 or 8, RUBY_WIDE_RPB rows per block)
            if (nt < 1) throw std::runtime_error("mmvq: no columns");
            static const int wnc = std::getenv("RUBY_WIDE_NC") ? std::atoi(std::getenv("RUBY_WIDE_NC")) : 8;
            static const int wrpb = std::getenv("RUBY_WIDE_RPB") ? std::atoi(std::getenv("RUBY_WIDE_RPB")) : 0;
            const int r = wrpb > 0 ? wrpb : rpb;
            if (wnc == 8) launch<type, 8>(sg, ncols, row_bytes, yq, r, nt, s);
            else launch<type, 4>(sg, ncols, row_bytes, yq, r, nt, s);
            break;
        }
    }
}

void run(int type, const Segs& sg, int64_t ncols, size_t row_bytes, const void* yq, int nt, cudaStream_t s) {
    switch ((ggml_type) type) {
        case GGML_TYPE_Q8_0: launch_nc<GGML_TYPE_Q8_0>(sg, ncols, row_bytes, yq, nt, s); break;
        case GGML_TYPE_Q4_K: launch_nc<GGML_TYPE_Q4_K>(sg, ncols, row_bytes, yq, nt, s); break;
        case GGML_TYPE_Q5_K: launch_nc<GGML_TYPE_Q5_K>(sg, ncols, row_bytes, yq, nt, s); break;
        case GGML_TYPE_Q6_K: launch_nc<GGML_TYPE_Q6_K>(sg, ncols, row_bytes, yq, nt, s); break;
        case GGML_TYPE_IQ4_XS: launch_nc<GGML_TYPE_IQ4_XS>(sg, ncols, row_bytes, yq, nt, s); break;
        default: throw std::runtime_error("mmvq: type not supported");
    }
}

}  // namespace

bool mmvq_supported(int type) {
    switch ((ggml_type) type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS: return true;
        default: return false;
    }
}

size_t q8_1_blocks_bytes(int64_t n) { return (size_t) (n / QK8_1) * sizeof(block_q8_1); }

void act_q8_1_blocks(const float* x, void* yq, int64_t n, cudaStream_t s) {
    if (n % QK8_1) throw std::runtime_error("act_q8_1_blocks: n must be a multiple of 32");
    k_q8_1_blocks<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, (block_q8_1*) yq, n);
    check("act_q8_1_blocks");
}

void mmvq(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, const void* yq, float* y, int nt,
          cudaStream_t s) {
    Segs sg{};
    sg.w[0] = w;
    sg.y[0] = y;
    sg.nrows[0] = (int) nrows;
    sg.n = 1;
    run(type, sg, ncols, row_bytes, yq, nt, s);
}

void mmvq_multi(int type, int nseg, const void* const* w, const int64_t* nrows, float* const* y, int64_t ncols,
                size_t row_bytes, const void* yq, int nt, cudaStream_t s) {
    if (nseg < 1 || nseg > 4) throw std::runtime_error("mmvq_multi: 1..4 matrices");
    Segs sg{};
    for (int i = 0; i < nseg; ++i) { sg.w[i] = w[i]; sg.y[i] = y[i]; sg.nrows[i] = (int) nrows[i]; }
    sg.n = nseg;
    run(type, sg, ncols, row_bytes, yq, nt, s);
}

void mmvq_set_rpb(int rpb) { g_rpb_override = rpb; }

}  // namespace ruby::k
