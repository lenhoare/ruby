#include "ops.hpp"
#include "engine_k.hpp"
#include "q81_put.cuh"

#include <cstdlib>
#include <algorithm>
#include <map>
#include <cuda_fp16.h>
#include <mma.h>
#include <type_traits>

#include <stdexcept>
#include <string>

namespace ruby::k {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
unsigned blocks(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }
int norm_threads(int n) { return n >= 2048 ? 1024 : 256; }   // rms_norm's block size (Forward and engine alike)

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

template <int NT>
__device__ float block_sum(float v) {
    __shared__ float red[NT / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) s += red[i];
    __syncthreads();
    return s;
}

// a block sum for any blockDim.x (a multiple of 32, <= 1024)
__device__ float block_sum_dyn(float v) {
    __shared__ float red[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < (int) (blockDim.x / 32); ++i) s += red[i];
    __syncthreads();
    return s;
}
// threads per row: norm_threads(n)
__global__ void k_rms_norm(const float* x, const float* w, float* y, int n, float eps, bool w_per_row, float post) {
    const int r = blockIdx.x;
    const float* xr = x + (int64_t) r * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum_dyn(ss);
    const float sc = rsqrtf(ss / n + eps);
    const float* wr = w ? w + (w_per_row ? (int64_t) r * n : 0) : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(int64_t) r * n + i] = xr[i] * sc * (wr ? wr[i] : 1.0f) * post;
}

__global__ void k_act(int a, const float* x, float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    y[i] = a == 0 ? v * sigm(v) : a == 1 ? sigm(v) : (v > 20.0f ? v : logf(1.0f + expf(v)));
}

__global__ void k_mul(const float* a, const float* b, float* y, int64_t n, int64_t nb, float sc) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = a[i] * b[i % nb] * sc;
}
__global__ void k_add(const float* a, const float* b, float* y, int64_t n, int64_t nb) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i % nb];
}
__global__ void k_scale(const float* x, float* y, float sc, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = x[i] * sc;
}
__global__ void k_swiglu(const float* g, const float* u, float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = g[i] * sigm(g[i]) * u[i];
}

__global__ void k_hc_pre(const float* xn, const float* gate, float* mixed, int n_embd, int hc) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= n_embd) return;
    float s = 0;
    for (int c = 0; c < hc; ++c) s += xn[c * n_embd + d] * sigm(gate[c * n_embd + d]);
    mixed[d] = s / hc;
}
__global__ void k_hc_post(const float* res, const float* bo, const float* inj, float* out, int n_embd, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_embd * hc) return;
    const int c = i / n_embd, d = i % n_embd;
    out[i] = res[i] + bo[d] * (2.0f * sigm(inj[c]));
}

__global__ void k_conv_step(float* state, const float* x, const float* w, float* y, int C, int K) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = state + (int64_t) c * (K - 1);
    const float* wc = w + (int64_t) c * K;
    float s = 0;
    for (int j = 0; j < K - 1; ++j) s += st[j] * wc[j];
    s += x[c] * wc[K - 1];
    y[c] = s;
    for (int j = 0; j + 1 < K - 1; ++j) st[j] = st[j + 1];
    st[K - 2] = x[c];
}

// one block per v head, thread j owns row j of M (column j of S)
__global__ void k_gdn_step(float* S, const float* q, const float* k, const float* v, const float* g, const float* beta,
                           float* out, int Hk, int D) {
    const int h = blockIdx.x, j = threadIdx.x, hk = h % Hk;
    float* M = S + (int64_t) h * D * D + (int64_t) j * D;
    const float* qh = q + hk * D;
    const float* kh = k + hk * D;
    const float dec = expf(g[h]);
    float sum = 0;
    for (int i = 0; i < D; ++i) {
        M[i] *= dec;
        sum += M[i] * kh[i];
    }
    const float delta = (v[h * D + j] - sum) * beta[h];
    float o = 0;
    for (int i = 0; i < D; ++i) {
        M[i] += kh[i] * delta;
        o += M[i] * qh[i];
    }
    out[h * D + j] = o * rsqrtf((float) D);
}

__global__ void k_dconv_step(float* hist, const float* x, const float* w, float* y, int C, int K, int dil) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int H = (K - 1) * dil;   // history rows, oldest first: row r is input t - H + r
    float s = 0;
    for (int kk = 0; kk < K - 1; ++kk) s += w[(int64_t) c * K + kk] * hist[(int64_t) (H - (K - 1 - kk) * dil) * C + c];
    s += w[(int64_t) c * K + K - 1] * x[c];
    y[c] = s;
    for (int r = 0; r + 1 < H; ++r) hist[(int64_t) r * C + c] = hist[(int64_t) (r + 1) * C + c];
    hist[(int64_t) (H - 1) * C + c] = x[c];
}

// router: softmax over n logits (one thread each, n = blockDim.x <= 1024), the k most probable (ties: lower index),
// weights renormalised over them. Double-precision sums in a fixed tree order: deterministic.
__global__ void k_router_topk(const float* logits, int k, int* ids, float* wts) {
    const int n = blockDim.x, i = threadIdx.x;
    __shared__ float sv[1024];
    __shared__ double sd[1024];
    const float v = logits[i];
    sv[i] = v;
    __syncthreads();
    for (int st = 1; st < n; st <<= 1) {   // max (exact in any order)
        float o = (i % (2 * st) == 0 && i + st < n) ? sv[i + st] : -INFINITY;
        __syncthreads();
        if (i % (2 * st) == 0) sv[i] = fmaxf(sv[i], o);
        __syncthreads();
    }
    const float mx = sv[0];
    __syncthreads();
    const float p = expf(v - mx);
    sd[i] = (double) p;
    __syncthreads();
    for (int st = 1; st < n; st <<= 1) {
        if (i % (2 * st) == 0 && i + st < n) sd[i] += sd[i + st];
        __syncthreads();
    }
    const double se = sd[0];
    const float pr = (float) ((double) p / se);
    __syncthreads();
    sv[i] = pr;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < n; ++j) rank += sv[j] > pr || (sv[j] == pr && j < i);
    __shared__ int sid[64];
    if (rank < k) sid[rank] = i;
    __syncthreads();
    if (i == 0) {
        double ws = 0;
        for (int r = 0; r < k; ++r) ws += (double) sv[sid[r]];
        ws = ws > 6.103515625e-5 ? ws : 6.103515625e-5;
        for (int r = 0; r < k; ++r) {
            ids[r] = sid[r];
            wts[r] = (float) ((double) sv[sid[r]] / ws);
        }
    }
}
// k_router_topk for n a power of two in [32, 1024], the same values: the max by shuffles (exact in any order); the
// double sum in the same pairwise tree (shuffle-down by 1..16 inside a warp, then the warps' sums paired the same way);
// rank by four-wide shared reads; the renormalising sum in rank order by thread 0, the divisions in parallel.
// F = float: the float32 experiment (float sums and divisions; same tie-break), not bit-identical by design.
template <typename F>
__global__ void k_router_topk_w(const float* logits, int k, int* ids, float* wts, BoxHead* b = nullptr,
                                const float* x = nullptr, float* dx = nullptr, int ne = 0, int* dids = nullptr,
                                unsigned* counter = nullptr, const int* pos = nullptr) {
    const int n = blockDim.x, i = threadIdx.x, lane = i & 31, wid = i >> 5, nw = n >> 5;
    logits += (int64_t) blockIdx.x * n;   // one block per row
    ids += blockIdx.x * k;
    wts += blockIdx.x * k;
    __shared__ __align__(16) float sv[1024];
    __shared__ float smx[32];
    __shared__ F sws[32], sws_k;
    __shared__ int sid[64];
    __shared__ unsigned long long scand[256];
    // the handoff's box words (mapped host memory): read at the start, their PCIe round trip under the softmax
    uint32_t ack0 = 0, door0 = 0;
    if (b && i == 0) { ack0 = b->ack.v; door0 = b->door.v; }
    const float v = logits[i];
    float m = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smx[wid] = m;
    __syncthreads();
    float mx = smx[0];
    for (int w = 1; w < nw; ++w) mx = fmaxf(mx, smx[w]);
    const float p = expf(v - mx);
    F t = (F) p;
#pragma unroll
    for (int st = 1; st < 32; st <<= 1) t += __shfl_down_sync(0xffffffffu, t, st);
    if (lane == 0) sws[wid] = t;
    __syncthreads();
    if (wid == 0) {
        F u = lane < nw ? sws[lane] : (F) 0;
        for (int st = 1; st < nw; st <<= 1) {
            const F o = __shfl_down_sync(0xffffffffu, u, st);
            if (lane % (2 * st) == 0) u += o;
        }
        if (lane == 0) sws_k = u;
    }
    __syncthreads();
    const F se = sws_k;
    const float pr = (float) ((F) p / se);
    sv[i] = pr;
    if (k <= 32 && nw * k <= 256) {
        // the k largest (ties: lower index) as the rank count orders them: each warp's k by repeated warp maxima of
        // (probability bits, ~index) (pr >= 0: its bits order as it does), then warp 0 merges the warps' candidates
        unsigned long long key = ((unsigned long long) __float_as_uint(pr) << 32) | (uint32_t) ~i;
        for (int r = 0; r < k; ++r) {
            unsigned long long mk = key;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, mk, o); mk = t > mk ? t : mk; }
            if (key == mk) key = 0;
            if (lane == 0) scand[wid * k + r] = mk;
        }
        __syncthreads();
        if (wid == 0) {
            const int nc = nw * k;
            unsigned long long c[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) c[q] = lane + 32 * q < nc ? scand[lane + 32 * q] : 0ull;
            for (int r = 0; r < k; ++r) {
                unsigned long long lm = c[0];
#pragma unroll
                for (int q = 1; q < 8; ++q) lm = c[q] > lm ? c[q] : lm;
                unsigned long long mk = lm;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, mk, o); mk = t > mk ? t : mk; }
#pragma unroll
                for (int q = 0; q < 8; ++q) if (c[q] == mk) c[q] = 0;
                if (lane == 0) sid[r] = (int) ~(uint32_t) mk;
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
        int rank = 0;
        for (int j = 0; j < n; j += 4) {
            const float4 s4 = *(const float4*) &sv[j];
            rank += (s4.x > pr || (s4.x == pr && j < i)) + (s4.y > pr || (s4.y == pr && j + 1 < i)) +
                    (s4.z > pr || (s4.z == pr && j + 2 < i)) + (s4.w > pr || (s4.w == pr && j + 3 < i));
        }
        if (rank < k) sid[rank] = i;
        __syncthreads();
    }
    if (i == 0) {
        F ws = 0;
        for (int r = 0; r < k; ++r) ws += (F) sv[sid[r]];
        ws = ws > (F) 6.103515625e-5 ? ws : (F) 6.103515625e-5;
        sws_k = ws;
    }
    __syncthreads();
    if (i < k) {
        ids[i] = sid[i];
        wts[i] = (float) ((F) sv[sid[i]] / sws_k);
    }
    if (b) {   // the MoE handoff: this row's input and expert ids into the CPU's box; the last row rings the door
        // (one system fence per block: every block's payload, and block 0's W and pos, are visible before its count,
        // so before the last block's door. The door's own fence stays: the plan wait that follows reads the door
        // from host memory, and an old door there matches the old plan)
        if (i == 0) { uint32_t a = ack0; while (a != door0) a = b->ack.v; }
        __syncthreads();
        const int row = blockIdx.x;
        const float* xr = x + (int64_t) row * ne;
        float* dr = dx + (int64_t) row * ne;
        if (ne % 4 == 0 && ((uintptr_t) xr % 16) == 0 && ((uintptr_t) dr % 16) == 0)
            for (int j = i; j < ne / 4; j += n) ((float4*) dr)[j] = ((const float4*) xr)[j];
        else
            for (int j = i; j < ne; j += n) dr[j] = xr[j];
        if (i < k) dids[row * k + i] = sid[i];
        if (row == 0 && i == 0) { b->W = (int) gridDim.x; b->pos = pos ? *pos : 0; }
        __threadfence_system();
        __syncthreads();
        if (i == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
            *counter = 0;
            __threadfence_system();   // (acquire: the other blocks' payloads before the door, by the memory model)
            b->door.v = door0 + 1;
            __threadfence_system();
        }
    }
}

__global__ void k_scale_dev(const float* x, float* y, const float* sc, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = x[i] * *sc;
}
// PLE gate per stream c (one block each): s = <kn_c, qn_c> / sqrt(ne); gate = sigmoid(sign(s) sqrt(max(|s|, 1e-6)));
// gv_c = val * gate
__global__ void k_ple_gate(const float* kn, const float* qn, const float* val, float* gv, int ne) {
    const int c = blockIdx.x;
    float s = 0;
    for (int d = threadIdx.x; d < ne; d += 256) s += kn[(int64_t) c * ne + d] * qn[(int64_t) c * ne + d];
    s = block_sum<256>(s);
    s /= sqrtf((float) ne);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = s > 0 ? 1.0f : s < 0 ? -1.0f : 0.0f;
    const float gate = 1.0f / (1.0f + expf(-sg * mag));
    for (int d = threadIdx.x; d < ne; d += 256) gv[(int64_t) c * ne + d] = val[d] * gate;
}

// ---- verify windows with deferred commit: committed state stays at the last accepted position; each window kernel
// first applies the previous window's first *n_commit logged updates (exactly the sequential updates), then runs W
// tokens on a working copy and logs them. Per-token arithmetic mirrors the *_step kernels operation for operation.
__global__ void k_conv_window(float* state, float* log, const int* n_commit, const float* x, const float* w, float* y,
                              int C, int K, int W, int64_t xs, int silu) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = state + (int64_t) c * (K - 1);
    const int n = *n_commit;
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j + 1 < K - 1; ++j) st[j] = st[j + 1];
        st[K - 2] = log[(int64_t) t * C + c];
    }
    float seq[3 + 8];   // K - 1 <= 3 history values, W <= 8 inputs
    for (int j = 0; j < K - 1; ++j) seq[j] = st[j];
    for (int t = 0; t < W; ++t) seq[K - 1 + t] = x[(int64_t) t * xs + c];
    const float* wc = w + (int64_t) c * K;
    for (int t = 0; t < W; ++t) {
        float s = 0;
        for (int j = 0; j < K - 1; ++j) s += seq[t + j] * wc[j];
        s += seq[K - 1 + t] * wc[K - 1];
        y[(int64_t) t * C + c] = silu ? s * sigm(s) : s;   // silu: k_act's SiLU of the stored value
        log[(int64_t) t * C + c] = seq[K - 1 + t];
    }
}

__global__ void k_dconv_window(float* hist, float* log, const int* n_commit, const float* x, const float* w, float* y,
                               int C, int K, int dil, int W) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int H = (K - 1) * dil;
    const int n = *n_commit;
    if (n > 0)
        for (int r = 0; r < H; ++r)   // ascending: row r + n is read before it is overwritten
            hist[(int64_t) r * C + c] = r + n < H ? hist[(int64_t) (r + n) * C + c] : log[(int64_t) (r + n - H) * C + c];
    auto seq = [&](int i) { return i < H ? hist[(int64_t) i * C + c] : x[(int64_t) (i - H) * C + c]; };
    for (int t = 0; t < W; ++t) {
        float s = 0;
        for (int kk = 0; kk < K - 1; ++kk) s += w[(int64_t) c * K + kk] * seq(H - (K - 1 - kk) * dil + t);
        s += w[(int64_t) c * K + K - 1] * x[(int64_t) t * C + c];
        y[(int64_t) t * C + c] = s;
    }
    for (int t = 0; t < W; ++t) log[(int64_t) t * C + c] = x[(int64_t) t * C + c];
}

// one block per v head, thread j owns row j of M; D <= 128. logk/logd [Wmax][H][D], logg [Wmax][H]
__global__ void k_gdn_window(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* q,
                             const float* k, const float* v, int v_stride, const float* g, const float* beta, float* out,
                             int H, int Hk, int D, int W) {
    const int h = blockIdx.x, j = threadIdx.x, hk = h % Hk;
    float* M = S + (int64_t) h * D * D + (int64_t) j * D;
    const int n = *n_commit;
    for (int t = 0; t < n; ++t) {
        const float* kh = logk + ((int64_t) t * H + h) * D;
        const float dec = logg[(int64_t) t * H + h];
        const float delta = logd[((int64_t) t * H + h) * D + j];
        for (int i = 0; i < D; ++i) M[i] *= dec;
        for (int i = 0; i < D; ++i) M[i] += kh[i] * delta;
    }
    __syncthreads();   // every thread has read the old log
    float Ml[128];
    for (int i = 0; i < D; ++i) Ml[i] = M[i];
    for (int t = 0; t < W; ++t) {
        const float* qh = q + ((int64_t) t * Hk + hk) * D;
        const float* kh = k + ((int64_t) t * Hk + hk) * D;
        const float dec = expf(g[(int64_t) t * H + h]);
        float sum = 0;
        for (int i = 0; i < D; ++i) {
            Ml[i] *= dec;
            sum += Ml[i] * kh[i];
        }
        const float delta = (v[(int64_t) t * v_stride + h * D + j] - sum) * beta[(int64_t) t * H + h];
        float o = 0;
        for (int i = 0; i < D; ++i) {
            Ml[i] += kh[i] * delta;
            o += Ml[i] * qh[i];
        }
        out[((int64_t) t * H + h) * D + j] = o * rsqrtf((float) D);
        logk[((int64_t) t * H + h) * D + j] = kh[j];
        logd[((int64_t) t * H + h) * D + j] = delta;
        if (j == 0) logg[(int64_t) t * H + h] = dec;
    }
}

// GDN for D = 128 (the engine's window, the Forward reference's window and its step): thread j owns row j of the
// head's state, in registers (the commit applied while loading it); the window's q/k and the logged k in shared
// memory; the window's per-step scalars loaded up front. n_commit null: no commit; logk null: a step (no log; the
// state is stored after the window). Plain float expressions (the compiler contracts them).
template <int D>
__global__ void __launch_bounds__(D) k_gdn_window_r(float* S, float* logk, float* logd, float* logg, const int* n_commit,
                                                    const float* q, const float* k, const float* v, int v_stride,
                                                    const float* g, const float* beta, float* out, int H, int Hk, int W) {
    const int h = blockIdx.x, j = threadIdx.x, hk = h % Hk;
    __shared__ float sk[8][D], sq[8][D], sdec[8];
    float* M = S + (int64_t) h * D * D + (int64_t) j * D;
    const int n = n_commit ? *n_commit : 0;
    for (int t = 0; t < n; ++t) {
        sk[t][j] = logk[((int64_t) t * H + h) * D + j];
        if (j == 0) sdec[t] = logg[(int64_t) t * H + h];
    }
    float dl[8], gv[8], vv[8], bv[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        dl[t] = t < n ? logd[((int64_t) t * H + h) * D + j] : 0.0f;
        gv[t] = t < W ? g[(int64_t) t * H + h] : 0.0f;
        vv[t] = t < W ? v[(int64_t) t * v_stride + h * D + j] : 0.0f;
        bv[t] = t < W ? beta[(int64_t) t * H + h] : 0.0f;
    }
    __syncthreads();   // every thread has read the old log
    float Ml[D];
#pragma unroll
    for (int i4 = 0; i4 < D / 4; ++i4) {
        const float4 m4 = ((const float4*) M)[i4];
        Ml[4 * i4] = m4.x; Ml[4 * i4 + 1] = m4.y; Ml[4 * i4 + 2] = m4.z; Ml[4 * i4 + 3] = m4.w;
    }
    if (n > 0) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n) {
                const float dec = sdec[t], delta = dl[t];
#pragma unroll
                for (int i = 0; i < D; ++i) Ml[i] = __fmaf_rn(sk[t][i], delta, __fmul_rn(Ml[i], dec));   // (as the window's own update)
            }
        }
#pragma unroll
        for (int i4 = 0; i4 < D / 4; ++i4) ((float4*) M)[i4] = make_float4(Ml[4 * i4], Ml[4 * i4 + 1], Ml[4 * i4 + 2], Ml[4 * i4 + 3]);
    }
    __syncthreads();   // the shared log is reused for the window's q/k
    for (int t = 0; t < W; ++t) {
        sk[t][j] = k[((int64_t) t * Hk + hk) * D + j];
        sq[t][j] = q[((int64_t) t * Hk + hk) * D + j];
    }
    __syncthreads();
    const float osc = rsqrtf((float) D);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= W) break;
        const float dec = expf(gv[t]);
        float sum = 0;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            Ml[i] *= dec;
            sum += Ml[i] * sk[t][i];
        }
        const float delta = (vv[t] - sum) * bv[t];
        float o = 0;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            Ml[i] += sk[t][i] * delta;
            o += Ml[i] * sq[t][i];
        }
        out[((int64_t) t * H + h) * D + j] = o * osc;
        if (logk) {
            logk[((int64_t) t * H + h) * D + j] = sk[t][j];
            logd[((int64_t) t * H + h) * D + j] = delta;
            if (j == 0) logg[(int64_t) t * H + h] = dec;
        }
    }
    if (!logk)
#pragma unroll
        for (int i4 = 0; i4 < D / 4; ++i4) ((float4*) M)[i4] = make_float4(Ml[4 * i4], Ml[4 * i4 + 1], Ml[4 * i4 + 2], Ml[4 * i4 + 3]);
}

template <int D>
__global__ void __launch_bounds__(D) k_gdn_window_f(float* S, float* logk, float* logd, float* logg, const int* n_commit,
                                                    const float* cs, int64_t cd, int kd, const float* ba,
                                                    const float* dt_bias, const float* a, float* out, int H, int Hk, int W,
                                                    float eps, float qsc) {
    const int h = blockIdx.x, j = threadIdx.x, hk = h % Hk;
    __shared__ float sk[8][D], sq[8][D], sdec[8];
    float* M = S + (int64_t) h * D * D + (int64_t) j * D;
    const int n = n_commit ? *n_commit : 0;
    for (int t = 0; t < n; ++t) {
        sk[t][j] = logk[((int64_t) t * H + h) * D + j];
        if (j == 0) sdec[t] = logg[(int64_t) t * H + h];
    }
    float dl[8], gv[8], vv[8], bv[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        dl[t] = t < n ? logd[((int64_t) t * H + h) * D + j] : 0.0f;
        float gt = 0.0f, bt = 0.0f;
        if (t < W) {   // gdn_gate's beta and log decay
            const float* bar = ba + (int64_t) t * 2 * H;
            bt = sigm(bar[h]);
            const float u = bar[H + h] + dt_bias[h];
            const float sp = u > 20.0f ? u : logf(1.0f + expf(u));
            gt = sp * a[h] * 1.0f;
        }
        gv[t] = gt;
        vv[t] = t < W ? cs[t * cd + 2 * kd + h * D + j] : 0.0f;
        bv[t] = bt;
    }
    __syncthreads();   // every thread has read the old log
    float Ml[D];
#pragma unroll
    for (int i4 = 0; i4 < D / 4; ++i4) {
        const float4 m4 = ((const float4*) M)[i4];
        Ml[4 * i4] = m4.x; Ml[4 * i4 + 1] = m4.y; Ml[4 * i4 + 2] = m4.z; Ml[4 * i4 + 3] = m4.w;
    }
    if (n > 0) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n) {
                const float dec = sdec[t], delta = dl[t];
#pragma unroll
                for (int i = 0; i < D; ++i) Ml[i] = __fmaf_rn(sk[t][i], delta, __fmul_rn(Ml[i], dec));   // (as the window's own update)
            }
        }
#pragma unroll
        for (int i4 = 0; i4 < D / 4; ++i4) ((float4*) M)[i4] = make_float4(Ml[4 * i4], Ml[4 * i4 + 1], Ml[4 * i4 + 2], Ml[4 * i4 + 3]);
    }
    __syncthreads();   // the shared log is reused for the window's q/k
    for (int t = 0; t < W; ++t) {   // q and k of head hk: rms_norm (no weight) times qsc, as rms_norm_rows
        const float qx = cs[t * cd + hk * D + j], kx = cs[t * cd + kd + hk * D + j];
        const float ssq = block_sum_dyn(qx * qx), ssk = block_sum_dyn(kx * kx);
        sq[t][j] = qx * rsqrtf(ssq / D + eps) * 1.0f * qsc;
        sk[t][j] = kx * rsqrtf(ssk / D + eps) * 1.0f * qsc;
    }
    __syncthreads();
    const float osc = rsqrtf((float) D);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= W) break;
        const float dec = expf(gv[t]);
        float sum = 0;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            Ml[i] *= dec;
            sum += Ml[i] * sk[t][i];
        }
        const float delta = (vv[t] - sum) * bv[t];
        float o = 0;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            Ml[i] += sk[t][i] * delta;
            o += Ml[i] * sq[t][i];
        }
        out[((int64_t) t * H + h) * D + j] = o * osc;
        if (logk) {
            logk[((int64_t) t * H + h) * D + j] = sk[t][j];
            logd[((int64_t) t * H + h) * D + j] = delta;
            if (j == 0) logg[(int64_t) t * H + h] = dec;
        }
    }
    if (!logk)
#pragma unroll
        for (int i4 = 0; i4 < D / 4; ++i4) ((float4*) M)[i4] = make_float4(Ml[4 * i4], Ml[4 * i4 + 1], Ml[4 * i4 + 2], Ml[4 * i4 + 3]);
}

// fast decode (RUBY_DEC_FAST): k_gdn_window_f with each state row split over P threads (thread s of a row holds the
// float4s s, s + P, ... of it: coalesced), one block of D * P threads a head (the head's commit log is read and
// rewritten in one block). The commit, the gates and the q/k norms are k_gdn_window_f's arithmetic; the two row
// dots are summed in another order (not bit-identical).
template <int P>
__global__ void __launch_bounds__(128 * P, 2) k_gdn_window_fs(float* S, float* logk, float* logd, float* logg, const int* n_commit,
                                                     const float* cs, int64_t cd, int kd, const float* ba,
                                                     const float* dt_bias, const float* a, float* out, int H, int Hk,
                                                     int W, float eps, float qsc) {
    constexpr int D = 128, NQ = D / 4 / P;   // float4s per thread
    const int h = blockIdx.x, hk = h % Hk;
    const int tid = threadIdx.x, sub = tid % P, j = tid / P;
    __shared__ __align__(16) float sk[8][D];
    __shared__ __align__(16) float sq[8][D];
    __shared__ float sdec[8], sg[8], sb[8];
    float* M = S + (int64_t) h * D * D + (int64_t) j * D;
    const int n = n_commit ? *n_commit : 0;
    if (tid < D)
        for (int t = 0; t < n; ++t) sk[t][tid] = logk[((int64_t) t * H + h) * D + tid];
    if (tid < 8) {
        const int t = tid;
        if (t < n) sdec[t] = logg[(int64_t) t * H + h];
        float gt = 0.0f, bt = 0.0f;
        if (t < W) {   // gdn_gate's beta and log decay
            const float* bar = ba + (int64_t) t * 2 * H;
            bt = sigm(bar[h]);
            const float u = bar[H + h] + dt_bias[h];
            const float sp = u > 20.0f ? u : logf(1.0f + expf(u));
            gt = sp * a[h] * 1.0f;
        }
        sg[t] = gt;
        sb[t] = bt;
    }
    float dl[8], vv[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        dl[t] = t < n ? logd[((int64_t) t * H + h) * D + j] : 0.0f;
        vv[t] = t < W ? cs[t * cd + 2 * kd + h * D + j] : 0.0f;
    }
    float4 Ml[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) Ml[q] = ((const float4*) M)[sub + P * q];
    __syncthreads();   // the old log is read
    if (n > 0) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n) {
                const float dec = sdec[t], delta = dl[t];
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 k4 = ((const float4*) sk[t])[sub + P * q];
                    Ml[q].x = __fmaf_rn(k4.x, delta, __fmul_rn(Ml[q].x, dec)); Ml[q].y = __fmaf_rn(k4.y, delta, __fmul_rn(Ml[q].y, dec));
                    Ml[q].z = __fmaf_rn(k4.z, delta, __fmul_rn(Ml[q].z, dec)); Ml[q].w = __fmaf_rn(k4.w, delta, __fmul_rn(Ml[q].w, dec));
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) ((float4*) M)[sub + P * q] = Ml[q];
    }
    __syncthreads();   // the shared log is reused for the window's q/k
    for (int t = 0; t < W; ++t) {   // q and k of head hk: rms_norm (no weight) times qsc (threads past D add +0)
        const float qx = tid < D ? cs[t * cd + hk * D + tid] : 0.0f, kx = tid < D ? cs[t * cd + kd + hk * D + tid] : 0.0f;
        const float ssq = block_sum_dyn(qx * qx), ssk = block_sum_dyn(kx * kx);
        if (tid < D) {
            sq[t][tid] = qx * rsqrtf(ssq / D + eps) * 1.0f * qsc;
            sk[t][tid] = kx * rsqrtf(ssk / D + eps) * 1.0f * qsc;
        }
    }
    __syncthreads();
    const float osc = rsqrtf((float) D);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= W) break;
        const float dec = expf(sg[t]);
        float sum = 0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float4 k4 = ((const float4*) sk[t])[sub + P * q];
            Ml[q].x *= dec; Ml[q].y *= dec; Ml[q].z *= dec; Ml[q].w *= dec;
            sum += Ml[q].x * k4.x + Ml[q].y * k4.y + Ml[q].z * k4.z + Ml[q].w * k4.w;
        }
#pragma unroll
        for (int o = 1; o < P; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float delta = (vv[t] - sum) * sb[t];
        float o = 0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float4 k4 = ((const float4*) sk[t])[sub + P * q], q4 = ((const float4*) sq[t])[sub + P * q];
            Ml[q].x += k4.x * delta; Ml[q].y += k4.y * delta; Ml[q].z += k4.z * delta; Ml[q].w += k4.w * delta;
            o += Ml[q].x * q4.x + Ml[q].y * q4.y + Ml[q].z * q4.z + Ml[q].w * q4.w;
        }
#pragma unroll
        for (int f = 1; f < P; f <<= 1) o += __shfl_xor_sync(0xffffffffu, o, f);
        if (sub == 0) {
            out[((int64_t) t * H + h) * D + j] = o * osc;
            if (logk) {
                logk[((int64_t) t * H + h) * D + j] = sk[t][j];
                logd[((int64_t) t * H + h) * D + j] = delta;
                if (j == 0) logg[(int64_t) t * H + h] = dec;
            }
        }
    }
    if (!logk)
#pragma unroll
        for (int q = 0; q < NQ; ++q) ((float4*) M)[sub + P * q] = Ml[q];
}


// ---- wide prefill: R tokens in groups of G (the verify passes they replace), each group exactly a window kernel's
// arithmetic, its commit applied before the next group as the next window kernel would; the state is left as after
// those passes: committed up to the last group's start, the last group logged (the caller sets n_commit to its size)
__global__ void k_conv_chunk(float* state, float* log, const int* n_commit, const float* x, const float* w, float* y,
                             int C, int K, int R, int G, int64_t xs, int silu) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = state + (int64_t) c * (K - 1);
    const int n = *n_commit;
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j + 1 < K - 1; ++j) st[j] = st[j + 1];
        st[K - 2] = log[(int64_t) t * C + c];
    }
    float hs[3];   // the K - 1 values before token t
    for (int j = 0; j < K - 1; ++j) hs[j] = st[j];
    const float* wc = w + (int64_t) c * K;
    const int ls = (R - 1) / G * G;
    for (int t = 0; t < R; ++t) {
        if (t == ls) for (int j = 0; j < K - 1; ++j) st[j] = hs[j];
        const float xt = x[(int64_t) t * xs + c];
        float s = 0;
        for (int j = 0; j < K - 1; ++j) s += hs[j] * wc[j];
        s += xt * wc[K - 1];
        y[(int64_t) t * C + c] = silu ? s * sigm(s) : s;
        if (t >= ls) log[(int64_t) (t - ls) * C + c] = xt;
        for (int j = 0; j + 1 < K - 1; ++j) hs[j] = hs[j + 1];
        hs[K - 2] = xt;
    }
}

__global__ void k_dconv_chunk(float* hist, float* log, const int* n_commit, const float* x, const float* w, float* y,
                              int C, int K, int dil, int R, int G) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int H = (K - 1) * dil;
    const int n = *n_commit;
    if (n > 0)
        for (int r = 0; r < H; ++r)
            hist[(int64_t) r * C + c] = r + n < H ? hist[(int64_t) (r + n) * C + c] : log[(int64_t) (r + n - H) * C + c];
    auto seq = [&](int i) { return i < H ? hist[(int64_t) i * C + c] : x[(int64_t) (i - H) * C + c]; };
    for (int t = 0; t < R; ++t) {
        float s = 0;
        for (int kk = 0; kk < K - 1; ++kk) s += w[(int64_t) c * K + kk] * seq(H - (K - 1 - kk) * dil + t);
        s += w[(int64_t) c * K + K - 1] * x[(int64_t) t * C + c];
        y[(int64_t) t * C + c] = s;
    }
    const int ls = (R - 1) / G * G;
    if (ls > 0)
        for (int r = 0; r < H; ++r) hist[(int64_t) r * C + c] = seq(ls + r);   // ascending: reads index >= r
    for (int t = ls; t < R; ++t) log[(int64_t) (t - ls) * C + c] = x[(int64_t) t * C + c];
}

// k_gdn_window_f over R tokens in groups of G <= 8: the committed state in shared memory (Mc[i][j], thread j's row j),
// each group run on a working copy in registers exactly as one window kernel, then committed with the log arithmetic
template <int D>
__global__ void __launch_bounds__(D) k_gdn_chunk(float* S, float* logk, float* logd, float* logg, const int* n_commit,
                                                 const float* cs, int64_t cd, int kd, const float* ba,
                                                 const float* dt_bias, const float* a, float* out, int H, int Hk, int R,
                                                 int G, float eps, float qsc) {
    const int h = blockIdx.x, j = threadIdx.x, hk = h % Hk;
    extern __shared__ float Mc[];   // [D][D]: Mc[i * D + j]
    __shared__ float sk[8][D], sq[8][D], sdec[8];
    float* M = S + (int64_t) h * D * D + (int64_t) j * D;
    const int n = n_commit ? *n_commit : 0;
    float dl[8];
    for (int t = 0; t < n; ++t) {
        sk[t][j] = logk[((int64_t) t * H + h) * D + j];
        if (j == 0) sdec[t] = logg[(int64_t) t * H + h];
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) dl[t] = t < n ? logd[((int64_t) t * H + h) * D + j] : 0.0f;
    __syncthreads();
    float Ml[D];
#pragma unroll
    for (int i4 = 0; i4 < D / 4; ++i4) {
        const float4 m4 = ((const float4*) M)[i4];
        Ml[4 * i4] = m4.x; Ml[4 * i4 + 1] = m4.y; Ml[4 * i4 + 2] = m4.z; Ml[4 * i4 + 3] = m4.w;
    }
    if (n > 0) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n) {
                const float dec = sdec[t], delta = dl[t];
#pragma unroll
                for (int i = 0; i < D; ++i) Ml[i] = __fmaf_rn(sk[t][i], delta, __fmul_rn(Ml[i], dec));   // (as the window's own update)
            }
        }
    }
#pragma unroll
    for (int i = 0; i < D; ++i) Mc[i * D + j] = Ml[i];
    const float osc = rsqrtf((float) D);
    int gn = 0;   // the previous group's size (its log: sk, sdec, dl)
    for (int g0 = 0; g0 < R; g0 += G) {
        const int W = min(G, R - g0);
        if (g0 > 0) {   // commit the previous group (as the next window kernel's log apply), restart from it
#pragma unroll
            for (int i = 0; i < D; ++i) Ml[i] = Mc[i * D + j];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < gn) {
                    const float dec = sdec[t], delta = dl[t];
#pragma unroll
                    for (int i = 0; i < D; ++i) Ml[i] = __fmaf_rn(sk[t][i], delta, __fmul_rn(Ml[i], dec));   // (as the window's own update)
                }
            }
#pragma unroll
            for (int i = 0; i < D; ++i) Mc[i * D + j] = Ml[i];
        }
        float gv[8], vv[8], bv[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float gt = 0.0f, bt = 0.0f;
            if (t < W) {
                const float* bar = ba + (int64_t) (g0 + t) * 2 * H;
                bt = sigm(bar[h]);
                const float u = bar[H + h] + dt_bias[h];
                const float sp = u > 20.0f ? u : logf(1.0f + expf(u));
                gt = sp * a[h] * 1.0f;
            }
            gv[t] = gt;
            vv[t] = t < W ? cs[(int64_t) (g0 + t) * cd + 2 * kd + h * D + j] : 0.0f;
            bv[t] = bt;
        }
        __syncthreads();   // every thread has used the old log
        for (int t = 0; t < W; ++t) {
            const float qx = cs[(int64_t) (g0 + t) * cd + hk * D + j], kx = cs[(int64_t) (g0 + t) * cd + kd + hk * D + j];
            const float ssq = block_sum_dyn(qx * qx), ssk = block_sum_dyn(kx * kx);
            sq[t][j] = qx * rsqrtf(ssq / D + eps) * 1.0f * qsc;
            sk[t][j] = kx * rsqrtf(ssk / D + eps) * 1.0f * qsc;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= W) break;
            const float dec = expf(gv[t]);
            float sum = 0;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                Ml[i] *= dec;
                sum += Ml[i] * sk[t][i];
            }
            const float delta = (vv[t] - sum) * bv[t];
            float o = 0;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                Ml[i] += sk[t][i] * delta;
                o += Ml[i] * sq[t][i];
            }
            out[((int64_t) (g0 + t) * H + h) * D + j] = o * osc;
            dl[t] = delta;
            if (j == 0) sdec[t] = dec;
        }
        gn = W;
        __syncthreads();   // sdec visible
    }
    // committed: up to the last group's start; the last group logged
#pragma unroll
    for (int i4 = 0; i4 < D / 4; ++i4)
        ((float4*) M)[i4] = make_float4(Mc[(4 * i4) * D + j], Mc[(4 * i4 + 1) * D + j], Mc[(4 * i4 + 2) * D + j], Mc[(4 * i4 + 3) * D + j]);
    for (int t = 0; t < gn; ++t) {
        logk[((int64_t) t * H + h) * D + j] = sk[t][j];
        logd[((int64_t) t * H + h) * D + j] = dl[t];
        if (j == 0) logg[(int64_t) t * H + h] = sdec[t];
    }
}

__global__ void k_rope_neox(float* x, int D, int n_rot, int pos, float base, const int* pdev) {
    if (pdev) pos = *pdev;
    const int r = blockIdx.x, i = threadIdx.x;   // i < n_rot/2
    if (i >= n_rot / 2) return;
    const float theta = (float) pos * powf(powf(base, -2.0f / n_rot), (float) i);
    const float c = cosf(theta), sn = sinf(theta);
    float* h = x + (int64_t) r * D;
    const float x0 = h[i], x1 = h[i + n_rot / 2];
    h[i] = x0 * c - x1 * sn;
    h[i + n_rot / 2] = x0 * sn + x1 * c;
}
__global__ void k_round_f16(const float* x, float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __half2float(__float2half(x[i]));
}
__global__ void k_kv_store(const float* x, float* cache, const int* pdev, int64_t row, int f16) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= row) return;
    cache[(int64_t) *pdev * row + i] = f16 ? __half2float(__float2half(x[i])) : x[i];
}
__global__ void k_copy_rows(const float* src, int64_t src_stride, float* dst, int64_t dst_stride, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i < n) dst[r * dst_stride + i] = src[r * src_stride + i];
}

}  // namespace

// ---- BEGIN generated by gen_batched.py: engine row-batched copies (do not edit by hand)
namespace {
__global__ void e_rms_norm(const float* x, const float* w, float* y, int n, float eps, bool w_per_row, float post, int64_t xs_, int64_t ys_, int w_period_, void* yq_) {
    x += blockIdx.y * xs_;
    y += blockIdx.y * ys_;
    const int r = blockIdx.x;
    const float* xr = x + (int64_t) r * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum_dyn(ss);
    const float sc = rsqrtf(ss / n + eps);
    const float* wr = w ? w + (w_per_row ? (int64_t) (r % w_period_) * n : 0) : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v_ = xr[i] * sc * (wr ? wr[i] : 1.0f) * post;
        y[(int64_t) r * n + i] = v_;
        if (yq_) q81_put(v_, blockIdx.y * ys_ + (int64_t) r * n + i, yq_);   // its Q8_1 image (y contiguous)
    }
}

__global__ void e_act(int a, const float* x, float* y, int64_t n, int64_t xs_, int64_t ys_) {
    x += blockIdx.y * xs_;
    y += blockIdx.y * ys_;
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    y[i] = a == 0 ? v * sigm(v) : a == 1 ? sigm(v) : (v > 20.0f ? v : logf(1.0f + expf(v)));
}

__global__ void e_hc_pre(const float* xn, const float* gate, float* mixed, int n_embd, int hc, int64_t xs_, int64_t ms_, void* yq_) {
    xn += blockIdx.y * xs_;
    gate += blockIdx.y * xs_;
    mixed += blockIdx.y * ms_;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= n_embd) return;
    float s = 0;
    for (int c = 0; c < hc; ++c) s += xn[c * n_embd + d] * sigm(gate[c * n_embd + d]);
    const float m_ = s / hc;
    mixed[d] = m_;
    if (yq_) q81_put(m_, blockIdx.y * ms_ + d, yq_);
}

__global__ void e_hc_post(const float* res, const float* bo, const float* inj, float* out, int n_embd, int hc, int64_t rs_, int64_t bs_, int64_t is_) {
    res += blockIdx.y * rs_;
    out += blockIdx.y * rs_;
    bo += blockIdx.y * bs_;
    inj += blockIdx.y * is_;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_embd * hc) return;
    const int c = i / n_embd, d = i % n_embd;
    out[i] = res[i] + bo[d] * (2.0f * sigm(inj[c]));
}

__global__ void e_rope_neox(float* x, int D, int n_rot, int pos, float base, const int* pdev, int64_t xs_) {
    x += blockIdx.y * xs_;
    pdev += blockIdx.y;
    if (pdev) pos = *pdev;
    const int r = blockIdx.x, i = threadIdx.x;   // i < n_rot/2
    if (i >= n_rot / 2) return;
    const float theta = (float) pos * powf(powf(base, -2.0f / n_rot), (float) i);
    const float c = cosf(theta), sn = sinf(theta);
    float* h = x + (int64_t) r * D;
    const float x0 = h[i], x1 = h[i + n_rot / 2];
    h[i] = x0 * c - x1 * sn;
    h[i + n_rot / 2] = x0 * sn + x1 * c;
}

__global__ void e_kv_store(const float* x, float* cache, const int* pdev, int64_t row, int f16, int64_t xs_) {
    x += blockIdx.y * xs_;
    pdev += blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= row) return;
    cache[(int64_t) *pdev * row + i] = f16 ? __half2float(__float2half(x[i])) : x[i];
}

__global__ void e_ple_gate(const float* kn, const float* qn, const float* val, float* gv, int ne, int64_t hs_, int64_t vs_) {
    kn += blockIdx.y * hs_;
    qn += blockIdx.y * hs_;
    gv += blockIdx.y * hs_;
    val += blockIdx.y * vs_;
    const int c = blockIdx.x;
    float s = 0;
    for (int d = threadIdx.x; d < ne; d += 256) s += kn[(int64_t) c * ne + d] * qn[(int64_t) c * ne + d];
    s = block_sum<256>(s);
    s /= sqrtf((float) ne);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = s > 0 ? 1.0f : s < 0 ? -1.0f : 0.0f;
    const float gate = 1.0f / (1.0f + expf(-sg * mag));
    for (int d = threadIdx.x; d < ne; d += 256) gv[(int64_t) c * ne + d] = val[d] * gate;
}

// hc mixer: li = li * sc over [R][nr] (k_scale), then lo = silu(li[:lr]) per row (k_act Silu)
__global__ void e_scale_silu(float* li, int64_t nr, float* lo, int64_t lr, float sc, void* yq_) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= nr) return;
    const float v = li[r * nr + i] * sc;
    li[r * nr + i] = v;
    if (i < lr) {
        const float o = v * sigm(v);
        lo[r * lr + i] = o;
        if (yq_) q81_put(o, r * lr + i, yq_);   // lo's Q8_1 image (lr a multiple of 32)
    }
}
// GDN gates per row r: bw = sigmoid(ba[:Hv]); gw = softplus(ba[Hv:] + dt_bias) * a  (k_act, k_add, k_act, k_mul)
__global__ void e_gdn_gate(const float* ba, const float* dt_bias, const float* a, float* bw, float* gw, int Hv) {
    const int h = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (h >= Hv) return;
    const float* bar = ba + (int64_t) r * 2 * Hv;
    bw[(int64_t) r * Hv + h] = sigm(bar[h]);
    const float v = __fadd_rn(bar[Hv + h], dt_bias[h]);
    const float sp = v > 20.0f ? v : logf(1.0f + expf(v));
    gw[(int64_t) r * Hv + h] = sp * a[h] * 1.0f;
}
}  // namespace
// ---- END generated

// ---- attention (one implementation for the engine, the Forward reference and ruby-check)
// Two kernels. Scores: a block per (256 positions, head, row), each warp staging its 32 rows of K in 16-wide tiles
// through shared memory. V.p: kAttnG blocks per (head, row); each recomputes the row's max and sum of exps with the
// same block reduction (so all agree), and takes a share of the work: with flag 8 (llama.cpp's non-flash V.p,
// mul_mat_vec_f<half, half>: n_kv = T padded to 256 cells, block size B with the fewest iterations, chain i adding
// the half2 products of cell pairs i, i + B, ... in fp16) a share of the chains, else a share of the positions in
// float. The last block to finish adds the kAttnG partial sums in order. The fp16 parts are llama.cpp's; the float
// sums (softmax, chains, partials) are in another order (acceptance rule 1).
namespace {
constexpr int kAttnG = 4;
struct AttnScratch {
    float *sc = nullptr, *part = nullptr;
    int* cnt = nullptr;
    size_t nsc = 0, npart = 0, ncnt = 0;
};
std::map<cudaStream_t, AttnScratch> g_attn;
AttnScratch& attn_scratch(size_t nsc, size_t npart, size_t ncnt, cudaStream_t s) {
    AttnScratch& a = g_attn[s];
    if (nsc <= a.nsc && npart <= a.npart && ncnt <= a.ncnt) return a;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cs);
    if (cs != cudaStreamCaptureStatusNone) throw std::runtime_error("attention: scratch must grow outside graph capture");
    cudaStreamSynchronize(s);
    cudaFree(a.sc);
    cudaFree(a.part);
    cudaFree(a.cnt);
    a.nsc = std::max(nsc, 2 * a.nsc);
    a.npart = std::max(npart, a.npart);
    a.ncnt = std::max(ncnt, a.ncnt);
    if (cudaMalloc(&a.sc, a.nsc * 4) || cudaMalloc(&a.part, a.npart * 4) || cudaMalloc(&a.cnt, a.ncnt * 4))
        throw std::runtime_error("attention: scratch allocation");
    cudaMemset(a.cnt, 0, a.ncnt * 4);
    return a;
}

__global__ void __launch_bounds__(256) k_attn_scores(const float* q, int64_t qs, const float* K, const int* pos, int T0,
                                                     int H, int Hkv, int D, float scale, int flags, float* sc, int Tcap) {
    const int h = blockIdx.y, r = blockIdx.z;
    const int T = pos ? pos[r] + 1 : T0;
    const int tb = blockIdx.x * 256;
    if (tb >= T) return;
    const int kh = h / (H / Hkv);
    const float* qh = q + r * qs + (int64_t) h * D;
    __shared__ float qsm[256];
    __shared__ float kts[8][32][17];
    for (int d = threadIdx.x; d < D; d += blockDim.x) qsm[d] = (flags & 1) ? __half2float(__float2half(qh[d])) : qh[d];
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, t0 = tb + w * 32;
    if (t0 >= T) return;
    const int t = t0 + l;
    float acc = 0;
    for (int d0 = 0; d0 < D; d0 += 16) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int rr = 2 * i + (l >> 4), tt = t0 + rr;
            kts[w][rr][l & 15] = tt < T ? K[((int64_t) tt * Hkv + kh) * D + d0 + (l & 15)] : 0.0f;
        }
        __syncwarp();
#pragma unroll
        for (int dd = 0; dd < 16; ++dd) acc += qsm[d0 + dd] * kts[w][l][dd];
        __syncwarp();
    }
    if (t < T) sc[((int64_t) r * H + h) * Tcap + t] = acc * scale;
}

// llama.cpp's mul_mat_vec_f block size for n_kv cells (a multiple of 256): the fewest iterations, smallest first
__device__ __forceinline__ int attn_llama_b(int nkv) {
    const unsigned n = (unsigned) nkv;
    int B = 32;
    unsigned best = (n + 63) / 64;
#pragma unroll
    for (unsigned b = 64; b <= 256; b += 32) {
        const unsigned it = (n + 2 * b - 1) / (2 * b);
        if (it < best) { best = it; B = (int) b; }
    }
    return B;
}
__device__ __forceinline__ float attn_block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = red[0];
    for (int i = 1; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    return m;
}
__device__ __forceinline__ float attn_block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = red[0];
    for (int i = 1; i < (int) (blockDim.x >> 5); ++i) m += red[i];
    return m;
}

__global__ void __launch_bounds__(256) k_attn_pv(const float* sc, int Tcap, const float* V, const int* pos, int T0, int H,
                                                 int Hkv, int D, int flags, float* part, int* cnt, float* out, int64_t qs,
                                                 float* probs) {
    extern __shared__ float p[];
    __shared__ float red[8];
    __shared__ int last;
    const int g = blockIdx.x, h = blockIdx.y, r = blockIdx.z, R = gridDim.z;
    const int T = pos ? pos[r] + 1 : T0;
    const int kh = h / (H / Hkv);
    const float* s = sc + ((int64_t) r * H + h) * Tcap;
    float m = -INFINITY;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, s[t]);
    const float mx = attn_block_max(m, red);
    float e = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float v = expf(s[t] - mx);
        p[t] = v;
        e += v;
    }
    const float sum = attn_block_sum(e, red);
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float v = p[t] / sum;
        p[t] = v;
        if (probs && g == 0) probs[(int64_t) h * T + t] = v;
    }
    __syncthreads();
    float* pg = part + (((int64_t) g * R + r) * H + h) * D;
    if (flags & 8) {
        const int nkv = (T + 255) / 256 * 256;
        int B = 32;
        {
            int64_t best = (nkv + 63) / 64;
            for (int b = 64; b <= 256; b += 32) {
                const int64_t it = (nkv + 2 * b - 1) / (2 * b);
                if (it < best) { best = it; B = b; }
            }
        }
        const int i0 = B * g / kAttnG, i1 = B * (g + 1) / kAttnG;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o = 0;
            for (int i = i0; i < i1; ++i) {
                __half2 acc = __floats2half2_rn(0.0f, 0.0f);
                for (int c2 = i; c2 < nkv / 2; c2 += B) {
                    const int t0 = 2 * c2, t1 = 2 * c2 + 1;
                    const float v0 = t0 < T ? V[((int64_t) t0 * Hkv + kh) * D + d] : 0.0f;
                    const float v1 = t1 < T ? V[((int64_t) t1 * Hkv + kh) * D + d] : 0.0f;
                    const float p0 = t0 < T ? p[t0] : 0.0f, p1 = t1 < T ? p[t1] : 0.0f;
                    acc = __hadd2(acc, __hmul2(__floats2half2_rn(v0, v1), __floats2half2_rn(p0, p1)));
                }
                o += __low2float(acc) + __high2float(acc);
            }
            pg[d] = o;
        }
    } else {
        const int ta = (int) ((int64_t) T * g / kAttnG), tz = (int) ((int64_t) T * (g + 1) / kAttnG);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o = 0;
            for (int t = ta; t < tz; ++t) o += p[t] * V[((int64_t) t * Hkv + kh) * D + d];
            pg[d] = o;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&cnt[r * H + h], 1) == kAttnG - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0;
        for (int k = 0; k < kAttnG; ++k) o += __ldcg(part + (((int64_t) k * R + r) * H + h) * D + d);
        out[r * qs + (int64_t) h * D + d] = (flags & 4) ? __half2float(__float2half(o)) : o;
    }
    if (threadIdx.x == 0) cnt[r * H + h] = 0;
}

// ---- attention by kv head: the G = H / Hkv query heads of a kv head, of all R rows (NQ = G R <= kAQ queries), share
// each K / V load. Scores: block per (32 positions, kv head), the K tile through shared memory; per query the same
// sequential sum over d as before. Softmax in place: block per (head, row). V.p: block per (32 dims, kv head, share g
// of the chains or positions), the probabilities from the softmaxed scores; the last of the kAttnG blocks of a
// (dims, kv head) adds the partials in order.
constexpr int kAQ = 32;
#ifndef ATTN_GG
#define ATTN_GG 4
#endif
constexpr int kAttnGg = ATTN_GG;   // V.p blocks per (dims, kv head)
__device__ __forceinline__ float kv_ld(const float* p) { return *p; }
__device__ __forceinline__ float kv_ld(const __half* p) { return __half2float(*p); }
// QSA gather mode: entry j of the pool list -> its cell; a row's entry count (rows still dense keep their T cells:
// the list then holds every pool in order, entry = cell)
__device__ __forceinline__ bool qsa_gathered(const QsaSel& qs, int T) { return qs.list && T / qs.kpool > qs.top; }
__device__ __forceinline__ int qsa_cell(const QsaSel& qs, int r, int j) {
    return qs.list ? qs.list[(int64_t) r * qs.lcap + j / qs.kpool] * qs.kpool + j % qs.kpool : j;
}
__device__ __forceinline__ int qsa_rows_n(const QsaSel& qs, int r, int T) {
    return qsa_gathered(qs, T) ? qs.ucnt[r] * qs.kpool : T;
}
template <int A, typename KT>
__global__ void __launch_bounds__(256) k_attn_scores_g(const float* q, int64_t qs, const KT* K, const int* pos, int T0,
                                                       int H, int Hkv, int D, float scale, int flags, float* sc, int Tcap,
                                                       int R, QsaSel qsl) {
    const int kh = blockIdx.y, t0 = blockIdx.x * 32, G = H / Hkv, NQ = G * R;
    const int rb = qsl.list ? blockIdx.z * 8 * A / G : 0;   // gather mode: this block's row
    int Tmx = T0, Nmx = qsa_rows_n(qsl, rb, T0);   // cells written, entries
    if (pos) {
        Tmx = 0;
        Nmx = 0;
        for (int r = 0; r < R; ++r) {
            Tmx = max(Tmx, pos[r] + 1);
            if (!qsl.list || r == rb) Nmx = max(Nmx, qsa_rows_n(qsl, r, pos[r] + 1));
        }
    }
    if (t0 >= Nmx) return;
    __shared__ float qsm[8 * A][256];
    __shared__ float kt[32][33];
    const int qb = blockIdx.z * 8 * A;   // this block's queries qb + w + 8 a
    for (int x = threadIdx.x; x < min(8 * A, NQ - qb) * D; x += 256) {
        const int ql = x / D, qi = qb + ql, d = x % D, r = qi / G, hh = kh * G + qi % G;
        const float v = q[r * qs + (int64_t) hh * D + d];
        qsm[ql][d] = (flags & 1) ? __half2float(__float2half(v)) : v;
    }
    const int tl = threadIdx.x & 31, w = threadIdx.x >> 5;
    float acc[A];
#pragma unroll
    for (int a = 0; a < A; ++a) acc[a] = 0.0f;
    // the K tile [32 positions][32 dims]: 4 values per thread, the next tile's loaded while this one is used
    float kn[4];
    const int dd_ = threadIdx.x & 31;
    int cell[4];   // the K rows of this thread's 4 entries (-1: none)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int j = t0 + (threadIdx.x >> 5) + 8 * e;
        const int c = j < Nmx ? qsa_cell(qsl, rb, j) : -1;
        cell[e] = c < Tmx ? c : -1;
        kn[e] = cell[e] >= 0 ? kv_ld(&K[((int64_t) cell[e] * Hkv + kh) * D + dd_]) : 0.0f;
    }
    for (int d0 = 0; d0 < D; d0 += 32) {
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 4; ++e) kt[(threadIdx.x >> 5) + 8 * e][dd_] = kn[e];
        __syncthreads();
        if (d0 + 32 < D)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                kn[e] = cell[e] >= 0 ? kv_ld(&K[((int64_t) cell[e] * Hkv + kh) * D + d0 + 32 + dd_]) : 0.0f;
#pragma unroll
        for (int a = 0; a < A; ++a)
            if (qb + w + 8 * a < NQ) {
                const float* qa = &qsm[w + 8 * a][d0];
                float s_ = acc[a];
#pragma unroll
                for (int dd = 0; dd < 32; ++dd) s_ += qa[dd] * kt[tl][dd];
                acc[a] = s_;
            }
    }
    const int t = t0 + tl;
#pragma unroll
    for (int a = 0; a < A; ++a) {
        const int qi = qb + w + 8 * a;
        if (qi >= NQ) continue;
        const int r = qi / G, hh = kh * G + qi % G;
        const int T = qsa_rows_n(qsl, r, pos ? pos[r] + 1 : T0);
        if (t < T) sc[((int64_t) r * H + hh) * Tcap + t] = acc[a] * scale;
    }
}

__global__ void __launch_bounds__(256) k_attn_softmax(float* sc, int Tcap, const int* pos, int T0, int H, float* probs,
                                                      __half* ph, QsaSel qs) {
    __shared__ float red[8];
    const int h = blockIdx.x, r = blockIdx.y;
    const int T = pos ? pos[r] + 1 : T0;
    float* s = sc + ((int64_t) r * H + h) * Tcap;
    if (qs.sel && T / qs.kpool > qs.top) {   // QSA: the cells of the selected pools and the tail; the rest weigh 0
        // (gather mode: the n entries of the pool list, the cells of other rows' pools weighing 0 here)
        const int kp = qs.kpool, tail0 = T / kp * kp, n = qsa_rows_n(qs, r, T);
        const uint8_t* sl = qs.sel + (int64_t) r * qs.stride;
        float m = -INFINITY;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const int t = qsa_cell(qs, r, j);
            if (t < T && (t >= tail0 || sl[t / kp])) m = fmaxf(m, s[j]);
        }
        const float mx = attn_block_max(m, red);
        float e = 0.0f;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const int t = qsa_cell(qs, r, j);
            const bool keep = t < T && (t >= tail0 || sl[t / kp]);
            const float v = keep ? expf(s[j] - mx) : 0.0f;
            s[j] = v;
            e += v;
        }
        const float sum = attn_block_sum(e, red);
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const float v = s[j] / sum;
            s[j] = v;
            if (probs) probs[(int64_t) h * T + j] = v;   // (not in gather mode: entry = cell)
        }
        if (ph) {
            __half* hr = ph + ((int64_t) r * H + h) * Tcap;
            const int nkv = (n + 255) / 256 * 256;
            for (int j = threadIdx.x; j < nkv; j += blockDim.x) hr[j] = __float2half_rn(j < n ? s[j] : 0.0f);
        }
        return;
    }
    float m = -INFINITY;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, s[t]);
    const float mx = attn_block_max(m, red);
    float e = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float v = expf(s[t] - mx);
        s[t] = v;
        e += v;
    }
    const float sum = attn_block_sum(e, red);
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float v = s[t] / sum;
        s[t] = v;
        if (probs) probs[(int64_t) h * T + t] = v;
    }
    if (ph) {   // fp16 (V.p's operand), zero from T to the 256-cell padding
        __half* hr = ph + ((int64_t) r * H + h) * Tcap;
        const int nkv = (T + 255) / 256 * 256;
        for (int t = threadIdx.x; t < nkv; t += blockDim.x) hr[t] = __float2half_rn(t < T ? s[t] : 0.0f);
    }
}

template <typename VT>
__global__ void __launch_bounds__(256) k_attn_pv_g(const float* sc, const __half* ph, int Tcap, const VT* V,
                                                   const int* pos, int T0, int H, int Hkv, int D, int flags, float* part,
                                                   int* cnt, float* out, int64_t qs, int R, QsaSel qsl) {
    __shared__ int last;
    const int g = blockIdx.z, kh = blockIdx.y, G = H / Hkv, NQ = G * R;
    const int d = blockIdx.x * 32 + (threadIdx.x & 31), slot = threadIdx.x >> 5;
    // flag 8 with the fp16 probabilities, this thread's queries (<= 4) all of one cell count: each V pair loaded and
    // converted once for all of them (per query the same fp16 products and sums as below)
    const bool gm = qsl.list && (flags & 8) && ph && G == 8 && R <= 4;   // gather mode: per-row queries
    const int grow = slot / 2;
    auto qof = [&](int a) { return gm ? grow * G + (slot % 2) * 4 + a : slot + 8 * a; };
    bool fused = gm || ((flags & 8) && ph && NQ <= 32);
    int nkv = 0, Tm = 0, Tw = 0, nq = 0;   // Tm: entries, Tw: cells written
    if (gm) {
        if (grow < R) {
            const int Tr = pos ? pos[grow] + 1 : T0, T = qsa_rows_n(qsl, grow, Tr);
            nq = 4;
            nkv = (T + 255) / 256 * 256;
            Tm = T;
            Tw = Tr;
        }
    } else if (fused)
        for (int qi = slot; qi < NQ; qi += 8, ++nq) {
            const int Tr = pos ? pos[qi / G] + 1 : T0, T = qsa_rows_n(qsl, qi / G, Tr), nk = (T + 255) / 256 * 256;
            if ((nq && nk != nkv) || qsa_gathered(qsl, Tr)) fused = false;
            nkv = nk;
            Tm = max(Tm, T);
            Tw = max(Tw, Tr);
        }
    if (fused && nq) {
        constexpr int CH = 8;
        const int B = attn_llama_b(nkv), i0 = g * CH;
        const __half2* pa[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int qi = min(qof(a), NQ - 1), r = qi / G, hh = kh * G + qi % G;
            pa[a] = (const __half2*) (ph + ((int64_t) r * H + hh) * Tcap);
        }
        __half2 acc[4][CH];
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int c = 0; c < CH; ++c) acc[a][c] = __floats2half2_rn(0.0f, 0.0f);
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const VT* Vd = V + (int64_t) kh * D + d;
        const int64_t vs = (int64_t) Hkv * D;
        for (int ib = i0; ib < B; ib += kAttnGg * CH) {   // this block's chain groups
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int c = 0; c < CH; ++c) acc[a][c] = __floats2half2_rn(0.0f, 0.0f);
            for (int base = 0; base < nkv / 2; base += B) {
#pragma unroll
                for (int c = 0; c < CH; ++c) {
                    const int c2 = base + ib + c;
                    if (ib + c < B && c2 < nkv / 2) {
                        const int t0 = 2 * c2, t1 = t0 + 1;
                        const int x0 = t0 < Tm ? (gm ? qsa_cell(qsl, grow, t0) : t0) : Tw;
                        const int x1 = t1 < Tm ? (gm ? qsa_cell(qsl, grow, t1) : t1) : Tw;
                        const float v0 = x0 < Tw ? kv_ld(Vd + x0 * vs) : 0.0f;
                        const float v1 = x1 < Tw ? kv_ld(Vd + x1 * vs) : 0.0f;
                        const __half2 vh = __floats2half2_rn(v0, v1);
#pragma unroll
                        for (int a = 0; a < 4; ++a)
                            if (a < nq) acc[a][c] = __hadd2(acc[a][c], __hmul2(vh, pa[a][c2]));
                    }
                }
            }
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int c = 0; c < CH; ++c) o[a] += __low2float(acc[a][c]) + __high2float(acc[a][c]);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a >= nq) break;
            const int qi = qof(a), r = qi / G, hh = kh * G + qi % G;
            part[(((int64_t) g * R + r) * H + hh) * D + d] = o[a];
        }
    }
    for (int qi = slot; !fused && qi < NQ; qi += 8) {
        const int r = qi / G, hh = kh * G + qi % G;
        const int Tr = pos ? pos[r] + 1 : T0, T = qsa_rows_n(qsl, r, Tr);
        const float* p = sc + ((int64_t) r * H + hh) * Tcap;
        float o = 0;
        if (flags & 8) {
            const int nkv = (T + 255) / 256 * 256;
            const int B = attn_llama_b(nkv);
            // chains g * 8 .. + 8 (B <= 256 = 8 kAttnGg), stepped together: their loads independent
            constexpr int CH = 8;
            for (int i0 = g * CH; i0 < B; i0 += kAttnGg * CH) {
                __half2 acc[CH];
#pragma unroll
                for (int c = 0; c < CH; ++c) acc[c] = __floats2half2_rn(0.0f, 0.0f);
                for (int base = 0; base < nkv / 2; base += B) {
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const int c2 = base + i0 + c;
                        if (i0 + c < B && c2 < nkv / 2) {
                            const int t0 = 2 * c2, t1 = 2 * c2 + 1;
                            const int x0 = t0 < T ? qsa_cell(qsl, r, t0) : Tr, x1 = t1 < T ? qsa_cell(qsl, r, t1) : Tr;
                            const float v0 = x0 < Tr ? kv_ld(&V[((int64_t) x0 * Hkv + kh) * D + d]) : 0.0f;
                            const float v1 = x1 < Tr ? kv_ld(&V[((int64_t) x1 * Hkv + kh) * D + d]) : 0.0f;
                            const float p0 = t0 < T ? p[t0] : 0.0f, p1 = t1 < T ? p[t1] : 0.0f;
                            acc[c] = __hadd2(acc[c], __hmul2(__floats2half2_rn(v0, v1), __floats2half2_rn(p0, p1)));
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < CH; ++c) o += __low2float(acc[c]) + __high2float(acc[c]);
            }
        } else {
            const int ta = (int) ((int64_t) T * g / kAttnGg), tz = (int) ((int64_t) T * (g + 1) / kAttnGg);
#pragma unroll 4
            for (int t = ta; t < tz; ++t) {
                const int x = qsa_cell(qsl, r, t);
                if (x < Tr) o += p[t] * kv_ld(&V[((int64_t) x * Hkv + kh) * D + d]);
            }
        }
        part[(((int64_t) g * R + r) * H + hh) * D + d] = o;
    }
    __threadfence();
    __syncthreads();
    const int ci = kh * gridDim.x + blockIdx.x;
    if (threadIdx.x == 0) last = atomicAdd(&cnt[ci], 1) == kAttnGg - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int qi = slot; qi < NQ; qi += 8) {
        const int r = qi / G, hh = kh * G + qi % G;
        float o = 0;
        for (int k = 0; k < kAttnGg; ++k) o += __ldcg(part + (((int64_t) k * R + r) * H + hh) * D + d);
        out[r * qs + (int64_t) hh * D + d] = (flags & 4) ? __half2float(__float2half(o)) : o;
    }
    if (threadIdx.x == 0) cnt[ci] = 0;
}

// fast decode V.p (flag 16; not bit-identical: fp32 sums of fp16 V times the fp32 probabilities). Block per (kv head,
// row, cell range): thread t owns dims 2t, 2t + 1 (half2 loads) for the G <= 8 query heads; partials then summed
constexpr int kPvS = 32, kPvC = 64;
__global__ void __launch_bounds__(128) k_attn_pv_fast(const float* sc, int Tcap, const __half* V, const int* pos, int T0,
                                                      int H, int Hkv, int D, float* part, int R, QsaSel qsl) {
    __shared__ float ps[8][kPvC];
    __shared__ int cs[kPvC];
    const int kh = blockIdx.x, r = blockIdx.y, sp = blockIdx.z, G = H / Hkv, t = threadIdx.x;
    const int Tr = pos ? pos[r] + 1 : T0, n = qsa_rows_n(qsl, r, Tr);
    const int j0 = (int) ((int64_t) n * sp / kPvS), j1 = (int) ((int64_t) n * (sp + 1) / kPvS);
    const bool gat = qsa_gathered(qsl, Tr);
    float acc[8][2];
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h][0] = acc[h][1] = 0.0f;
    const __half2* Vb = (const __half2*) (V + (int64_t) kh * D) + t;
    const int64_t vs2 = (int64_t) Hkv * D / 2;
    for (int c0 = j0; c0 < j1; c0 += kPvC) {
        const int m = min(kPvC, j1 - c0);
        __syncthreads();
        for (int i = t; i < m; i += 128) {
            const int x = gat ? qsa_cell(qsl, r, c0 + i) : c0 + i;
            cs[i] = x < Tr ? x : -1;
        }
        for (int i = t; i < G * m; i += 128) {
            const int h = i / m, e = i % m;
            ps[h][e] = sc[((int64_t) r * H + kh * G + h) * Tcap + c0 + e];
        }
        __syncthreads();
        if (2 * t < D)
#pragma unroll 8
            for (int e = 0; e < m; ++e) {
                const int x = cs[e];
                const float2 v = x >= 0 ? __half22float2(Vb[(int64_t) x * vs2]) : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int h = 0; h < 8; ++h)
                    if (h < G) {
                        acc[h][0] = fmaf(ps[h][e], v.x, acc[h][0]);
                        acc[h][1] = fmaf(ps[h][e], v.y, acc[h][1]);
                    }
            }
    }
    if (2 * t < D)
#pragma unroll
        for (int h = 0; h < 8; ++h)
            if (h < G)
                *(float2*) &part[(((int64_t) sp * R + r) * H + kh * G + h) * D + 2 * t] = make_float2(acc[h][0], acc[h][1]);
}
// fast decode scores (flag 16, head size 256, G = 8 query heads a kv head): block per (64 entries, kv head, row); warp
// w the entries 8w..8w + 7 of the tile, lane the dims 8 lane.. (one 16-byte K load a lane: a row in one 512-byte read)
__global__ void __launch_bounds__(256) k_attn_scores_fast(const float* q, int64_t qs, const __half* K, const int* pos,
                                                          int T0, int H, int Hkv, float scale, float* sc, int Tcap,
                                                          QsaSel qsl) {
    const int kh = blockIdx.y, r = blockIdx.z, lane = threadIdx.x & 31, w = threadIdx.x >> 5, G = 8, D = 256;
    const int Tr = pos ? pos[r] + 1 : T0, n = qsa_rows_n(qsl, r, Tr), e0 = blockIdx.x * 64;
    if (e0 >= n) return;
    const bool gat = qsa_gathered(qsl, Tr);
    float qv[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float4* qp = (const float4*) (q + r * qs + (int64_t) (kh * G + h) * D + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qv[h][0] = a.x; qv[h][1] = a.y; qv[h][2] = a.z; qv[h][3] = a.w;
        qv[h][4] = b.x; qv[h][5] = b.y; qv[h][6] = b.z; qv[h][7] = b.w;
    }
    // the head this lane ends with after the transpose-reduce: bits 16, 8, 4 of the lane
    const int hfin = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
#pragma unroll 2
    for (int i = 0; i < 8; ++i) {
        const int j = e0 + w * 8 + i;
        if (j >= n) break;   // (warp-uniform)
        const int x = gat ? qsa_cell(qsl, r, j) : j;
        float v[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) v[h] = 0.0f;
        if (x < Tr) {
            const uint4 raw = *(const uint4*) (K + ((int64_t) x * Hkv + kh) * D + lane * 8);
            const __half2* hp = (const __half2*) &raw;
            float kf[8];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 f = __half22float2(hp[u]);
                kf[2 * u] = f.x;
                kf[2 * u + 1] = f.y;
            }
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int u = 0; u < 8; ++u) v[h] = fmaf(qv[h][u], kf[u], v[h]);
        }
        // transpose-reduce: 8 values over 32 lanes -> lane holds head hfin's partial over its group of 4, then 4 -> 1
        {
            const bool up = lane & 16;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float send = up ? v[u] : v[u + 4], keep = up ? v[u + 4] : v[u];
                v[u] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
            }
            const bool u8 = lane & 8;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float send = u8 ? v[u] : v[u + 2], keep = u8 ? v[u + 2] : v[u];
                v[u] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
            }
            const bool u4 = lane & 4;
            {
                const float send = u4 ? v[0] : v[1], keep = u4 ? v[1] : v[0];
                v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
            }
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
        }
        if ((lane & 3) == 0) sc[((int64_t) r * H + kh * G + hfin) * Tcap + j] = v[0] * scale;
    }
}
__global__ void __launch_bounds__(256) k_attn_pv_sum(const float* part, int R, int H, int D, float* out, int64_t qs,
                                                     int flags) {
    const int rh = blockIdx.x, r = rh / H, hh = rh % H;
    for (int d = threadIdx.x; d < D; d += 256) {
        float o = 0.0f;
        for (int k = 0; k < kPvS; ++k) o += part[(((int64_t) k * R + r) * H + hh) * D + d];
        out[r * qs + (int64_t) hh * D + d] = (flags & 4) ? __half2float(__float2half(o)) : o;
    }
}

__global__ void k_maxdiff(const float* a, const float* b, int n, float* res) {
    float d = 0.0f, m = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { d = fmaxf(d, fabsf(a[i] - b[i])); m = fmaxf(m, fabsf(b[i])); }
    for (int o = 16; o > 0; o >>= 1) { d = fmaxf(d, __shfl_xor_sync(0xffffffffu, d, o)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)); }
    __shared__ float sd[32], sm_[32];
    if ((threadIdx.x & 31) == 0) { sd[threadIdx.x / 32] = d; sm_[threadIdx.x / 32] = m; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) blockDim.x / 32; ++w) { d = fmaxf(d, sd[w]); m = fmaxf(m, sm_[w]); }
        d = fmaxf(d, sd[0]); m = fmaxf(m, sm_[0]);
        res[0] = d; res[1] = m;
    }
}
template <typename KT>
void attn_launch(const float* q, const KT* K, const KT* V, float* out, int T0, const int* pos, int T_max, int H,
                 int Hkv, int D, float scale, int flags, float* probs, int R, cudaStream_t s, const char* what,
                 const QsaSel& qsel = {}) {
    if (D > 256 || D % 16) throw std::runtime_error(std::string(what) + ": head size must be <= 256 and a multiple of 16");
    if (probs && R != 1) throw std::runtime_error(std::string(what) + ": probs for one row only");
    if (qsel.list && probs) throw std::runtime_error(std::string(what) + ": QSA gather: no probs");
    // entries per row: the cells, or in gather mode at most the list's cells
    if (qsel.list && (H / Hkv) % 8) throw std::runtime_error(std::string(what) + ": QSA gather needs H / Hkv % 8 == 0");
    const int Tcap = std::max(qsel.list ? std::min(T_max, qsel.lcap * qsel.kpool) : T_max, 1);
    const int Tc = (Tcap + 255) / 256 * 256;   // Tc: rows padded to 256 cells
    // the partial sums: kPvS splits only for the fast decode V.p (a few rows); wide prefill calls this with a chunk's
    // rows, and the scratch only grows (a 32-split buffer for 500 rows would hold ~0.5 GiB of VRAM for good)
    const bool pv_fast_rows = (flags & 16) && (H / Hkv) * R <= kAQ;
    const int nparts = pv_fast_rows ? std::max({kAttnG, kAttnGg, kPvS}) : std::max(kAttnG, kAttnGg);
    AttnScratch& a = attn_scratch((size_t) R * H * Tc * 3 / 2 + 64, (size_t) nparts * R * H * D, (size_t) std::max(R * H, 64), s);
    const int64_t qs = (int64_t) H * D;
    static const bool old = std::getenv("RUBY_ATTN_OLD") && std::atoi(std::getenv("RUBY_ATTN_OLD")) != 0;
    if (!old && (H / Hkv) * R <= kAQ && D % 32 == 0 && Hkv * D / 32 <= 64) {
        const int NQ = (H / Hkv) * R;
        __half* ph = (flags & 8) ? (__half*) (a.sc + (size_t) R * H * Tc) : nullptr;
        static const int fdbg = std::getenv("RUBY_FAST_DBG") ? std::atoi(std::getenv("RUBY_FAST_DBG")) : 0;   // 1: no fast scores, 2: no fast V.p
        const bool fast_sc = std::is_same_v<KT, __half> && (flags & 16) && H / Hkv == 8 && D == 256 && !(flags & 1) && !probs && !(fdbg & 1);
        if (!fast_sc)
            k_attn_scores_g<1, KT><<<dim3((unsigned) ((Tcap + 31) / 32), Hkv, (NQ + 7) / 8), 256, 0, s>>>(
                q, qs, K, pos, T0, H, Hkv, D, scale, flags, a.sc, Tc, R, qsel);
        if constexpr (std::is_same_v<KT, __half>)
            if ((flags & 16) && H / Hkv <= 8 && D % 2 == 0 && D <= 256 && !probs && !(fdbg & 2)) {
                if (fast_sc)   // (the scores again, fast)
                    k_attn_scores_fast<<<dim3((unsigned) ((Tcap + 63) / 64), Hkv, R), 256, 0, s>>>(
                        q, qs, K, pos, T0, H, Hkv, scale, a.sc, Tc, qsel);
                k_attn_softmax<<<dim3(H, R), 256, 0, s>>>(a.sc, Tc, pos, T0, H, nullptr, nullptr, qsel);
                k_attn_pv_fast<<<dim3(Hkv, R, kPvS), 128, 0, s>>>(a.sc, Tc, V, pos, T0, H, Hkv, D, a.part, R, qsel);
                k_attn_pv_sum<<<R * H, 256, 0, s>>>(a.part, R, H, D, out, qs, flags);
                check(what);
                if (fdbg & 4) {   // (debug, eager only) the exact path's output beside it
                    static float *ref = nullptr, *res = nullptr;
                    static size_t cap = 0;
                    const size_t no = (size_t) R * H * D;
                    if (no > cap) { cudaFree(ref); cudaMalloc(&ref, no * 4); cap = no; if (!res) cudaMalloc(&res, 8); }
                    attn_launch(q, K, V, ref, T0, pos, T_max, H, Hkv, D, scale, flags & ~16, probs, R, s, what, qsel);
                    k_maxdiff<<<1, 256, 0, s>>>(out, ref, (int) no, res);
                    float hr[2];
                    cudaMemcpyAsync(hr, res, 8, cudaMemcpyDeviceToHost, s);
                    cudaStreamSynchronize(s);
                    static int nprint = 0;
                    static float worst = 0;
                    if (hr[0] / hr[1] > worst || nprint < 3) {
                        worst = std::max(worst, hr[0] / hr[1]);
                        std::fprintf(stderr, "attn fast vs exact: R %d T %d max |d| %.3g of max %.3g (rel %.3g)\n", R, T_max,
                                     hr[0], hr[1], hr[0] / hr[1]);
                        ++nprint;
                    }
                }
                return;
            }
        if (fast_sc)
            k_attn_scores_fast<<<dim3((unsigned) ((Tcap + 63) / 64), Hkv, R), 256, 0, s>>>(
                q, qs, (const __half*) K, pos, T0, H, Hkv, scale, a.sc, Tc, qsel);
        k_attn_softmax<<<dim3(H, R), 256, 0, s>>>(a.sc, Tc, pos, T0, H, probs, ph, qsel);
        k_attn_pv_g<KT><<<dim3(D / 32, Hkv, kAttnGg), 256, 0, s>>>(a.sc, ph, Tc, V, pos, T0, H, Hkv, D, flags, a.part,
                                                                   a.cnt, out, qs, R, qsel);
        check(what);
        return;
    }
    if constexpr (!std::is_same_v<KT, float>) {
        throw std::runtime_error(std::string(what) + ": the fp16 cache needs the batched attention path");
    } else {
    if (qsel.sel) throw std::runtime_error(std::string(what) + ": QSA needs the batched attention path");
    k_attn_scores<<<dim3((unsigned) ((Tcap + 255) / 256), H, R), 256, 0, s>>>(q, qs, K, pos, T0, H, Hkv, D, scale, flags,
                                                                              a.sc, Tcap);
    static int smem_set = 0;
    const int smem = Tcap * 4;
    if (smem > 48 * 1024 && smem > smem_set) {
        cudaFuncSetAttribute(k_attn_pv, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        smem_set = smem;
    }
    k_attn_pv<<<dim3(kAttnG, H, R), 256, (size_t) smem, s>>>(a.sc, Tcap, V, pos, T0, H, Hkv, D, flags, a.part, a.cnt, out,
                                                             qs, probs);
    check(what);
    }
}
}  // namespace

void rope_neox_dev(float* x, int rows, int D, int n_rot, const int* pos, float base, cudaStream_t s) {
    k_rope_neox<<<rows, n_rot / 2, 0, s>>>(x, D, n_rot, 0, base, pos);
    check("rope_neox_dev");
}
void attention_dev(const float* q, const float* K, const float* V, float* out, const int* pos, int T_max, int H, int Hkv,
                   int D, float scale, cudaStream_t s, int flags) {
    attn_launch(q, K, V, out, 0, pos, T_max, H, Hkv, D, scale, flags, nullptr, 1, s, "attention_dev");
}
void kv_store(const float* x, float* cache, const int* pos, int64_t row, bool f16, cudaStream_t s) {
    k_kv_store<<<blocks(row), 256, 0, s>>>(x, cache, pos, row, f16 ? 1 : 0);
    check("kv_store");
}
void copy_rows(const float* src, int64_t src_stride, float* dst, int64_t dst_stride, int64_t n, int rows, cudaStream_t s) {
    k_copy_rows<<<dim3(blocks(n), rows), 256, 0, s>>>(src, src_stride, dst, dst_stride, n);
    check("copy_rows");
}
void rope_neox(float* x, int rows, int D, int n_rot, int pos, float base, cudaStream_t s) {
    k_rope_neox<<<rows, n_rot / 2, 0, s>>>(x, D, n_rot, pos, base, nullptr);
    check("rope_neox");
}
void round_f16(const float* x, float* y, int64_t n, cudaStream_t s) {
    k_round_f16<<<blocks(n), 256, 0, s>>>(x, y, n);
    check("round_f16");
}
void attention(const float* q, const float* K, const float* V, float* out, int T, int H, int Hkv, int D, float scale,
               cudaStream_t s, int flags, float* probs, const QsaSel& qsel) {
    attn_launch(q, K, V, out, T, nullptr, std::max(T, 4096), H, Hkv, D, scale, flags, probs, 1, s, "attention", qsel);
}

void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, bool w_per_row, float post_scale,
              cudaStream_t s) {
    k_rms_norm<<<rows, norm_threads(n), 0, s>>>(x, w, y, n, eps, w_per_row, post_scale);
    check("rms_norm");
}
void act(Act a, const float* x, float* y, int64_t n, cudaStream_t s) {
    k_act<<<blocks(n), 256, 0, s>>>((int) a, x, y, n);
    check("act");
}
void mul(const float* a, const float* b, float* y, int64_t n, int64_t nb, float sc, cudaStream_t s) {
    k_mul<<<blocks(n), 256, 0, s>>>(a, b, y, n, nb, sc);
    check("mul");
}
void add(const float* a, const float* b, float* y, int64_t n, int64_t nb, cudaStream_t s) {
    k_add<<<blocks(n), 256, 0, s>>>(a, b, y, n, nb);
    check("add");
}
void scale(const float* x, float* y, float sc, int64_t n, cudaStream_t s) {
    k_scale<<<blocks(n), 256, 0, s>>>(x, y, sc, n);
    check("scale");
}
void swiglu(const float* g, const float* u, float* y, int64_t n, cudaStream_t s) {
    k_swiglu<<<blocks(n), 256, 0, s>>>(g, u, y, n);
    check("swiglu");
}
void hc_pre(const float* xn, const float* gate, float* mixed, int n_embd, int hc, cudaStream_t s) {
    k_hc_pre<<<blocks(n_embd), 256, 0, s>>>(xn, gate, mixed, n_embd, hc);
    check("hc_pre");
}
void hc_post(const float* res, const float* bo, const float* inject, float* out, int n_embd, int hc, cudaStream_t s) {
    k_hc_post<<<blocks((int64_t) n_embd * hc), 256, 0, s>>>(res, bo, inject, out, n_embd, hc);
    check("hc_post");
}
void conv_step(float* state, const float* x, const float* w, float* y, int C, int K, cudaStream_t s) {
    k_conv_step<<<blocks(C), 256, 0, s>>>(state, x, w, y, C, K);
    check("conv_step");
}
void gdn_step(float* S, const float* q, const float* k, const float* v, const float* g, const float* beta, float* out,
              int H, int Hk, int D, cudaStream_t s) {
    if (D == 128)   // the engine's window kernel, one token, no commit or log
        k_gdn_window_r<128><<<H, 128, 0, s>>>(S, nullptr, nullptr, nullptr, nullptr, q, k, v, 0, g, beta, out, H, Hk, 1);
    else
        k_gdn_step<<<H, D, 0, s>>>(S, q, k, v, g, beta, out, Hk, D);
    check("gdn_step");
}
void router_topk(const float* logits, int n, int k, int* ids, float* wts, cudaStream_t s) {
    if (n > 1024 || (n & (n - 1)) || k > 64) throw std::runtime_error("router_topk: n must be a power of two <= 1024, k <= 64");
    router_topk_v(logits, n, k, ids, wts, s, 1);
}
void router_topk_rows(const float* logits, int n, int k, int* ids, float* wts, int rows, cudaStream_t s) {
    if (n > 1024 || n < 32 || (n & (n - 1)) || k > 64) throw std::runtime_error("router_topk_rows: n must be a power of two in 32..1024, k <= 64");
    k_router_topk_w<double><<<rows, n, 0, s>>>(logits, k, ids, wts);
    check("router_topk_rows");
}
void router_topk_publish(const float* logits, int n, int k, int* ids, float* wts, int rows, BoxHead* b, const float* x,
                         float* dx, int ne, int* dids, unsigned* counter, const int* pos, cudaStream_t s) {
    if (n > 1024 || n < 32 || (n & (n - 1)) || k > 64) throw std::runtime_error("router_topk_publish: n must be a power of two in 32..1024, k <= 64");
    k_router_topk_w<double><<<rows, n, 0, s>>>(logits, k, ids, wts, b, x, dx, ne, dids, counter, pos);
    check("router_topk_publish");
}
void router_topk_v(const float* logits, int n, int k, int* ids, float* wts, cudaStream_t s, int variant) {
    if (n > 1024 || (n & (n - 1)) || k > 64) throw std::runtime_error("router_topk: n must be a power of two <= 1024, k <= 64");
    if (variant == 0 || n < 32) k_router_topk<<<1, n, 0, s>>>(logits, k, ids, wts);
    else if (variant == 1) k_router_topk_w<double><<<1, n, 0, s>>>(logits, k, ids, wts);
    else k_router_topk_w<float><<<1, n, 0, s>>>(logits, k, ids, wts);
    check("router_topk");
}
void scale_dev(const float* x, float* y, const float* sc, int64_t n, cudaStream_t s) {
    k_scale_dev<<<blocks(n), 256, 0, s>>>(x, y, sc, n);
    check("scale_dev");
}
void ple_gate(const float* kn, const float* qn, const float* val, float* gv, int ne, int hc, cudaStream_t s) {
    k_ple_gate<<<hc, 256, 0, s>>>(kn, qn, val, gv, ne);
    check("ple_gate");
}
void conv_window(float* state, float* log, const int* n_commit, const float* x, const float* w, float* y, int C, int K,
                 int W, cudaStream_t s) {
    k_conv_window<<<blocks(C), 256, 0, s>>>(state, log, n_commit, x, w, y, C, K, W, (int64_t) C, 0);
    check("conv_window");
}
void conv_window_silu(float* state, float* log, const int* n_commit, const float* x, int64_t xs, const float* w,
                      float* y, int C, int K, int W, cudaStream_t s) {
    k_conv_window<<<blocks(C), 256, 0, s>>>(state, log, n_commit, x, w, y, C, K, W, xs, 1);
    check("conv_window_silu");
}
// the GDN output gate in one kernel: rms_norm(o) * w (k_rms_norm's arithmetic, rows of Dh) times sigmoid(z)
// (k_act's), as k_mul(.., 1.0f): rows r = t * Hv + h, z of row r at z[t * zs + h * Dh + j]
__global__ void k_gated_norm(const float* x, const float* w, const float* z, int64_t zs, int Hv, float* y, int n,
                             float eps, void* yq) {
    const int r = blockIdx.x;
    const float* xr = x + (int64_t) r * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 256) ss += xr[i] * xr[i];
    ss = block_sum<256>(ss);
    const float sc = rsqrtf(ss / n + eps);
    const float* zr = z + (int64_t) (r / Hv) * zs + (int64_t) (r % Hv) * n;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float on = xr[i] * sc * w[i] * 1.0f;
        const float zg = sigm(zr[i]);
        const float o = on * zg * 1.0f;
        y[(int64_t) r * n + i] = o;
        if (yq) q81_put(o, (int64_t) r * n + i, yq);
    }
}
// y = a * sigmoid(g) * 1.0f (k_act's sigmoid, then k_mul) and y's Q8_1 image (yq may be null)
__global__ void k_sigmoid_mul(const float* a, const float* g, float* y, int64_t n, void* yq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float gs = sigm(g[i]);
    const float o = a[i] * gs * 1.0f;
    y[i] = o;
    if (yq) q81_put(o, i, yq);
}
void sigmoid_mul(const float* a, const float* g, float* y, int64_t n, cudaStream_t s, void* yq) {
    if (yq && n % 32) throw std::runtime_error("sigmoid_mul: Q8_1 image needs n % 32 == 0");
    k_sigmoid_mul<<<blocks(n), 256, 0, s>>>(a, g, y, n, yq);
    check("sigmoid_mul");
}
// k_swiglu and y's Q8_1 image
__global__ void k_swiglu_q81(const float* g, const float* u, float* y, int64_t n, void* yq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float o = g[i] * sigm(g[i]) * u[i];
    y[i] = o;
    q81_put(o, i, yq);
}
void swiglu_q81(const float* g, const float* u, float* y, int64_t n, void* yq, cudaStream_t s) {
    if (n % 32) throw std::runtime_error("swiglu_q81: n % 32 != 0");
    k_swiglu_q81<<<blocks(n), 256, 0, s>>>(g, u, y, n, yq);
    check("swiglu_q81");
}
// test: the image of x through q81_put (ruby-qcheck --q81fold compares it with act_q8_1_blocks)
__global__ void k_q81_put_test(const float* x, void* yq, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    q81_put(x[i], i, yq);
}
void q81_put_test(const float* x, void* yq, int64_t n, cudaStream_t s) {
    k_q81_put_test<<<blocks(n), 256, 0, s>>>(x, yq, n);
    check("q81_put_test");
}
void gated_norm(const float* x, const float* w, const float* z, int64_t zs, int Hv, float* y, int n, int rows, float eps,
                cudaStream_t s, void* yq) {
    if (yq && n % 32) throw std::runtime_error("gated_norm: Q8_1 image needs n % 32 == 0");
    k_gated_norm<<<rows, 256, 0, s>>>(x, w, z, zs, Hv, y, n, eps, yq);
    check("gated_norm");
}
void dconv_window(float* hist, float* log, const int* n_commit, const float* x, const float* w, float* y, int C, int K,
                  int dil, int W, cudaStream_t s) {
    k_dconv_window<<<blocks(C), 256, 0, s>>>(hist, log, n_commit, x, w, y, C, K, dil, W);
    check("dconv_window");
}
void gdn_window_fused(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* cs, int64_t cd,
                      int kd, const float* ba, const float* dt_bias, const float* a, float* out, int H, int Hk, int D,
                      int W, float eps, float qsc, cudaStream_t s, bool fast) {
    if (D != 128 || W > 8) throw std::runtime_error("gdn_window_fused: D = 128, W <= 8");
    static const bool fs_on = !std::getenv("RUBY_GDN_FS") || std::atoi(std::getenv("RUBY_GDN_FS")) != 0;
    static const int fs_p = std::getenv("RUBY_GDN_FS_P") ? std::atoi(std::getenv("RUBY_GDN_FS_P")) : 2;
    if (fast && fs_on && fs_p == 4)
        k_gdn_window_fs<4><<<H, 512, 0, s>>>(S, logk, logd, logg, n_commit, cs, cd, kd, ba, dt_bias, a, out, H, Hk, W, eps, qsc);
    else if (fast && fs_on)
        k_gdn_window_fs<2><<<H, 256, 0, s>>>(S, logk, logd, logg, n_commit, cs, cd, kd, ba, dt_bias, a, out, H, Hk, W, eps, qsc);
    else
        k_gdn_window_f<128><<<H, 128, 0, s>>>(S, logk, logd, logg, n_commit, cs, cd, kd, ba, dt_bias, a, out, H, Hk, W, eps, qsc);
    check("gdn_window_fused");
}
void gdn_window(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* q, const float* k,
                const float* v, int v_stride, const float* g, const float* beta, float* out, int H, int Hk, int D, int W,
                cudaStream_t s) {
    if (D == 128 && W <= 8)
        k_gdn_window_r<128><<<H, 128, 0, s>>>(S, logk, logd, logg, n_commit, q, k, v, v_stride, g, beta, out, H, Hk, W);
    else
        k_gdn_window<<<H, D, 0, s>>>(S, logk, logd, logg, n_commit, q, k, v, v_stride, g, beta, out, H, Hk, D, W);
    check("gdn_window");
}
void dconv_step(float* hist, const float* x, const float* w, float* y, int C, int K, int dil, cudaStream_t s) {
    k_dconv_step<<<blocks(C), 256, 0, s>>>(hist, x, w, y, C, K, dil);
    check("dconv_step");
}


// ---- engine row-batched launchers (R window rows; see the generated copies above)
void rms_norm_rows(const float* x, int64_t xs, const float* w, int w_period, float* y, int64_t ys, int n, int rows, int R,
                   float eps, float post_scale, cudaStream_t s, void* yq) {
    if (yq && (n % 32 || (R > 1 && ys != (int64_t) rows * n))) throw std::runtime_error("rms_norm_rows: Q8_1 image needs contiguous rows of 32k");
    e_rms_norm<<<dim3(rows, R), norm_threads(n), 0, s>>>(x, w, y, n, eps, w_period > 0, post_scale, xs, ys,
                                                         w_period > 0 ? w_period : 1, yq);
    check("rms_norm_rows");
}
void act_rows(Act a, const float* x, int64_t xs, float* y, int64_t ys, int64_t n, int R, cudaStream_t s) {
    e_act<<<dim3(blocks(n), R), 256, 0, s>>>((int) a, x, y, n, xs, ys);
    check("act_rows");
}
namespace {
// e_hc_pre (one 256-value block of `mixed` per block), and k_act_q8_K's integer image of that block: the first
// largest |x| (ties: lower index), iscale = -127 / x[idx], d = 1 / iscale, q = min(127, rint(iscale * x))
__global__ void __launch_bounds__(256) e_hc_pre_q8k(const float* xn, const float* gate, float* mixed, int n_embd, int hc,
                                                    int64_t xs_, void* yq_, int8_t* kq, float* kd) {
    xn += blockIdx.y * xs_;
    gate += blockIdx.y * xs_;
    const int64_t row0 = (int64_t) blockIdx.y * n_embd;
    const int d = blockIdx.x * 256 + threadIdx.x;
    float s = 0;
    for (int c = 0; c < hc; ++c) s += xn[c * n_embd + d] * sigm(gate[c * n_embd + d]);
    const float m_ = s / hc;
    mixed[row0 + d] = m_;
    if (yq_) q81_put(m_, row0 + d, yq_);
    __shared__ float sv[256], sa[8];
    __shared__ int si[8];
    sv[threadIdx.x] = m_;
    float amax = fabsf(m_);
    int idx = (int) threadIdx.x;
    if (amax == 0.0f) idx = 256;   // (k_act_q8_K: a zero never sets the index)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a2 = __shfl_xor_sync(0xffffffffu, amax, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (a2 > amax || (a2 == amax && i2 < idx)) { amax = a2; idx = i2; }
    }
    if ((threadIdx.x & 31) == 0) { sa[threadIdx.x >> 5] = amax; si[threadIdx.x >> 5] = idx; }
    __syncthreads();
    amax = sa[0]; idx = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w)
        if (sa[w] > amax || (sa[w] == amax && si[w] < idx)) { amax = sa[w]; idx = si[w]; }
    const int64_t b = (row0 + blockIdx.x * 256) / 256;
    if (amax == 0.0f) {
        kq[row0 + d] = 0;
        if (threadIdx.x == 0) kd[b] = 0.0f;
        return;
    }
    const float iscale = __fdiv_rn(-127.0f, sv[idx]);
    const float dd = __fdiv_rn(1.0f, iscale);
    kq[row0 + d] = (int8_t) (int) fminf(127.0f, rintf(__fmul_rn(iscale, m_)));
    if (threadIdx.x == 0) kd[b] = dd;
}
}  // namespace
void hc_pre_rows(const float* xn, const float* gate, float* mixed, int n_embd, int hc, int R, cudaStream_t s, void* yq,
                 int8_t* kq) {
    if (yq && n_embd % 32) throw std::runtime_error("hc_pre_rows: Q8_1 image needs n_embd % 32 == 0");
    if (kq) {
        if (n_embd % 256) throw std::runtime_error("hc_pre_rows: Q8_K image needs n_embd % 256 == 0");
        e_hc_pre_q8k<<<dim3(n_embd / 256, R), 256, 0, s>>>(xn, gate, mixed, n_embd, hc, (int64_t) n_embd * hc, yq, kq,
                                                           (float*) (kq + (int64_t) R * n_embd));
    } else
        e_hc_pre<<<dim3(blocks(n_embd), R), 256, 0, s>>>(xn, gate, mixed, n_embd, hc, (int64_t) n_embd * hc, n_embd, yq);
    check("hc_pre_rows");
}
namespace {
// e_hc_post then e_rms_norm on its rows (row r * hc + c, weight row c) in one kernel: the same per-element arithmetic
__global__ void __launch_bounds__(256) k_hc_post_norm(const float* res, const float* bo, const float* inj, int64_t is,
                                                      float* out, const float* w, float* xn, void* yq, int ne, int hc,
                                                      float eps) {
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t row = (int64_t) r * hc + c;
    const float g = 2.0f * sigm(inj[r * is + c]);
    const float* rr = res + row * ne;
    const float* br = bo + (int64_t) r * ne;
    float* orow = out + row * ne;
    float ss = 0;
    for (int i = threadIdx.x; i < ne; i += 256) {
        const float v = rr[i] + br[i] * g;
        orow[i] = v;
        ss += v * v;
    }
    ss = block_sum<256>(ss);
    const float sc = rsqrtf(ss / ne + eps);
    const float* wr = w + (int64_t) c * ne;
    for (int i = threadIdx.x; i < ne; i += 256) {
        const float v_ = orow[i] * sc * wr[i] * 1.0f;
        xn[row * ne + i] = v_;
        if (yq) q81_put(v_, row * ne + i, yq);
    }
}
}  // namespace
void hc_post_norm_rows(const float* res, const float* bo, const float* inject, int64_t inj_stride, float* out,
                       const float* w, float* xn, void* yq, int n_embd, int hc, int R, float eps, cudaStream_t s) {
    if (yq && n_embd % 32) throw std::runtime_error("hc_post_norm_rows: Q8_1 image needs n_embd % 32 == 0");
    k_hc_post_norm<<<dim3(hc, R), 256, 0, s>>>(res, bo, inject, inj_stride, out, w, xn, yq, n_embd, hc, eps);
    check("hc_post_norm_rows");
}
void hc_post_rows(const float* res, const float* bo, const float* inject, int64_t inj_stride, float* out, int n_embd, int hc,
                  int R, cudaStream_t s) {
    e_hc_post<<<dim3(blocks((int64_t) n_embd * hc), R), 256, 0, s>>>(res, bo, inject, out, n_embd, hc, (int64_t) n_embd * hc,
                                                                      n_embd, inj_stride);
    check("hc_post_rows");
}
void rope_neox_rows(float* x, int64_t xs, int rows, int D, int n_rot, const int* pos, float base, int R, cudaStream_t s) {
    e_rope_neox<<<dim3(rows, R), n_rot / 2, 0, s>>>(x, D, n_rot, 0, base, pos, xs);
    check("rope_neox_rows");
}
void kv_store_rows(const float* x, float* cache, const int* pos, int64_t row, bool f16, int R, cudaStream_t s) {
    e_kv_store<<<dim3(blocks(row), R), 256, 0, s>>>(x, cache, pos, row, f16 ? 1 : 0, row);
    check("kv_store_rows");
}
void attention_rows(const float* q, const float* K, const float* V, float* out, const int* pos, int T_max, int H, int Hkv,
                    int D, float scale, int R, cudaStream_t s, int flags, const QsaSel& qsel) {
    attn_launch(q, K, V, out, 0, pos, T_max, H, Hkv, D, scale, flags, nullptr, R, s, "attention_rows", qsel);
}
namespace {
__global__ void k_kv_store_h(const float* x, __half* cache, const int* pdev, int64_t row) {
    x += blockIdx.y * row;
    pdev += blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < row) cache[(int64_t) *pdev * row + i] = __float2half(x[i]);
}
}  // namespace
void kv_store_rows_h(const float* x, uint16_t* cache, const int* pos, int64_t row, int R, cudaStream_t s) {
    k_kv_store_h<<<dim3(blocks(row), R), 256, 0, s>>>(x, (__half*) cache, pos, row);
    check("kv_store_rows_h");
}
// ---- wide prefill attention on tensor cores (not bit-identical to the rows above: prefill only, KL-checked).
// Block per (row, kv head): its G = 8 query heads against the row's cells (causal; QSA: the listed pools' cells the
// row's selection keeps, and the recent tail) in tiles of 32; Q K^T and P V with fp16 operands (m8n32k16), fp32
// accumulation, online softmax in fp32.
namespace {
constexpr int kPD = 256, kPL = kPD + 8, kPT = 32;
struct PrefillSmem {
    __half q[8][kPL];
    __half k[kPT][kPL];
    __half v[kPT][kPL];
    float sp[4][8][kPT];
    __half p[8][kPT + 8];
    float o[8][kPD];
    float pv[8][kPD];
    float m[8], l[8], alpha[8];
    int cell[kPT];
};
__global__ void __launch_bounds__(128) k_attn_prefill(const float* __restrict__ q, const __half* __restrict__ K,
                                                      const __half* __restrict__ V, float* __restrict__ out,
                                                      const int* __restrict__ pos, int H, int Hkv, float scale, QsaSel qs) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char smraw[];
    PrefillSmem& S = *(PrefillSmem*) smraw;
    const int r = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int D = kPD, G = 8;
    const int64_t qstr = (int64_t) H * D;
    const int T = pos[r] + 1;
    const bool gath = qs.list && T / qs.kpool > qs.top;
    const int n = gath ? qs.ucnt[r] * qs.kpool : T;
    const int kp = qs.kpool > 0 ? qs.kpool : 1, tail0 = T / kp * kp;
    const uint8_t* sl = qs.sel ? qs.sel + (int64_t) r * qs.stride : nullptr;
    for (int i = tid; i < G * D; i += 128) {
        const int h = i / D, d = i % D;
        S.q[h][d] = __float2half_rn(q[(int64_t) r * qstr + (int64_t) (kh * G + h) * D + d]);
        S.o[h][d] = 0.0f;
    }
    if (tid < 8) { S.m[tid] = -1e30f; S.l[tid] = 0.0f; }
    for (int t0 = 0; t0 < n; t0 += kPT) {
        __syncthreads();
        if (tid < kPT) {
            const int j = t0 + tid;
            int c = -1;
            if (j < n) {
                c = gath ? qs.list[(int64_t) r * qs.lcap + j / kp] * kp + j % kp : j;
                const bool keep = c < T && (!gath || c >= tail0 || sl[c / kp]);
                if (!keep) c = -1;
            }
            S.cell[tid] = c;
        }
        __syncthreads();
        for (int i = tid; i < kPT * (D / 8); i += 128) {   // K and V rows: 16 B a thread
            const int t = i / (D / 8), d8 = (i % (D / 8)) * 8, c = S.cell[t];
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (c >= 0) {
                kv = *(const uint4*) (K + ((int64_t) c * Hkv + kh) * D + d8);
                vv = *(const uint4*) (V + ((int64_t) c * Hkv + kh) * D + d8);
            }
            *(uint4*) &S.k[t][d8] = kv;
            *(uint4*) &S.v[t][d8] = vv;
        }
        __syncthreads();
        {   // scores: warp w over dims [64 w, 64 w + 64)
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &S.q[0][warp * 64 + kk], kPL);
                wmma::load_matrix_sync(fb, &S.k[0][warp * 64 + kk], kPL);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&S.sp[warp][0][0], acc, kPT, wmma::mem_row_major);
        }
        __syncthreads();
        // online softmax: warp w the heads 2 w, 2 w + 1; lane = key
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = warp * 2 + hh;
            const bool ok = S.cell[lane] >= 0;
            const float sc = ok ? (S.sp[0][h][lane] + S.sp[1][h][lane] + S.sp[2][h][lane] + S.sp[3][h][lane]) * scale : -INFINITY;
            float mx = sc;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = S.m[h], mn = fmaxf(mo, mx);
            const float pe = ok ? __expf(sc - mn) : 0.0f;
            float sum = pe;
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            S.p[h][lane] = __float2half_rn(pe);
            __syncwarp();
            if (lane == 0) {
                const float a = __expf(mo - mn);
                S.alpha[h] = a;
                S.l[h] = S.l[h] * a + sum;
                S.m[h] = mn;
            }
        }
        __syncthreads();
        {   // P V: warp w over dims [64 w, 64 w + 64), two n tiles of 32
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
#pragma unroll
                for (int kk = 0; kk < kPT; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fa, &S.p[0][kk], kPT + 8);
                    wmma::load_matrix_sync(fb, &S.v[kk][warp * 64 + nt * 32], kPL);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
                wmma::store_matrix_sync(&S.pv[0][warp * 64 + nt * 32], acc, kPD, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int i = tid; i < G * D; i += 128) {
            const int h = i / D, d = i % D;
            S.o[h][d] = S.o[h][d] * S.alpha[h] + S.pv[h][d];
        }
    }
    __syncthreads();
    for (int i = tid; i < G * D; i += 128) {
        const int h = i / D, d = i % D;
        out[(int64_t) r * qstr + (int64_t) (kh * G + h) * D + d] = S.l[h] > 0 ? S.o[h][d] / S.l[h] : 0.0f;
    }
}
}  // namespace

void attention_prefill_h(const float* q, const uint16_t* K, const uint16_t* V, float* out, const int* pos, int H, int Hkv,
                         int D, float scale, int R, cudaStream_t s, const QsaSel& qsel) {
    if (D != kPD || H != 8 * Hkv) throw std::runtime_error("attention_prefill_h: needs head size 256 and 8 query heads per kv head");
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_attn_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PrefillSmem));
        attr = true;
    }
    k_attn_prefill<<<dim3((unsigned) R, (unsigned) Hkv), 128, sizeof(PrefillSmem), s>>>(
        q, (const __half*) K, (const __half*) V, out, pos, H, Hkv, scale, qsel);
    check("attention_prefill_h");
}

void attention_rows_h(const float* q, const uint16_t* K, const uint16_t* V, float* out, const int* pos, int T_max, int H,
                      int Hkv, int D, float scale, int R, cudaStream_t s, int flags, const QsaSel& qsel) {
    attn_launch(q, (const __half*) K, (const __half*) V, out, 0, pos, T_max, H, Hkv, D, scale, flags, nullptr, R, s,
                "attention_rows_h", qsel);
}

// ---- QSA
// the indexer's key and query preparation in one launch (the separate store / mean / rms_norm / rope / scatter
// kernels' arithmetic, bit for bit). Block 0: every row's raw key stored, then the pooled key of each row that
// completes a pool (in row order: a pool may end in a later row of the window). Block 1 + r * Hi + h: query head h
// of row r normed and rotated in place. blockDim.x = D.
__device__ __forceinline__ void qsa_norm_rope(float v, const float* w, float eps, int n_rot, float base, int p,
                                              float* sh, float* out) {
    const int d = threadIdx.x, D = blockDim.x;
    const float ss = block_sum_dyn(v * v);
    const float sc = rsqrtf(ss / D + eps);
    sh[d] = v * sc * w[d] * 1.0f;
    __syncthreads();
    float y = sh[d];
    if (d < n_rot) {
        const int i = d < n_rot / 2 ? d : d - n_rot / 2;
        const float theta = (float) p * powf(powf(base, -2.0f / n_rot), (float) i);
        const float c = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + n_rot / 2];
        y = d < n_rot / 2 ? x0 * c - x1 * sn : x0 * sn + x1 * c;
    }
    out[d] = y;
    __syncthreads();
}
__global__ void k_qsa_prep(const float* kr, float* q, float* kcache, float* pool, const float* kw, const float* qw,
                           const int* pos, int R, int Hi, int kp, int n_rot, float base, float eps) {
    __shared__ float sh[1024];
    const int D = blockDim.x, d = threadIdx.x;
    if (blockIdx.x == 0) {
        for (int r = 0; r < R; ++r) kcache[(int64_t) pos[r] * D + d] = kr[(int64_t) r * D + d];
        __syncthreads();
        for (int r = 0; r < R; ++r) {
            const int p = pos[r];
            if ((p + 1) % kp) continue;
            const int j = p / kp;
            float v = kcache[(int64_t) j * kp * D + d];
            for (int m = 1; m < kp; ++m) v = v + kcache[((int64_t) j * kp + m) * D + d];
            v = v * (1.0f / (float) kp);
            qsa_norm_rope(v, kw, eps, n_rot, base, j * kp, sh, pool + (int64_t) j * D);
        }
        return;
    }
    const int r = (blockIdx.x - 1) / Hi;
    float* qr = q + (int64_t) (blockIdx.x - 1) * D;
    qsa_norm_rope(qr[d], qw, eps, n_rot, base, pos[r], sh, qr);
}
// one thread per pool: sum over the heads of relu(q_h . k) * w, heads in order (the lightning indexer's sum)
__global__ void __launch_bounds__(128) k_qsa_score(const float* q, const float* pool, const int* pos, int Hi, int D,
                                                    int kp, int top, float w, float* score, int stride) {
    extern __shared__ float sq[];
    const int r = blockIdx.y, p = pos[r], nv = (p + 1) / kp;
    if (nv <= top) return;
    for (int i = threadIdx.x; i < Hi * D; i += blockDim.x) sq[i] = q[(int64_t) r * Hi * D + i];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const float* k = pool + (int64_t) j * D;
    float s = 0.0f;
    for (int h = 0; h < Hi; ++h) {
        float qk = 0.0f;
        for (int d = 0; d < D; ++d) qk += sq[h * D + d] * k[d];
        s += fmaxf(qk, 0.0f) * w;
    }
    score[(int64_t) r * stride + j] = s + 0.0f;   // (-0 -> +0: the keys below order by their bits)
}
// wide prefill: the scores on tensor cores (fp16 operands, fp32 sums; not bit-identical to k_qsa_score). Block per
// (64 pools, 16 rows): the rows' Hi = 4 heads (64 queries) against the pool keys, D = 128
namespace {
constexpr int kQP = 64, kQR = 16, kQD = 128, kQL = kQD + 8;
struct QsaTcSmem {
    __half q[kQR * 4][kQL];
    __half k[kQP][kQL];
    float s[kQR * 4][kQP + 4];
};
__global__ void __launch_bounds__(128) k_qsa_score_tc(const float* q, const float* pool, const int* pos, int R, int kp,
                                                      int top, float w, float* score, int stride) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char qsm_raw[];
    QsaTcSmem& S = *(QsaTcSmem*) qsm_raw;
    const int j0 = blockIdx.x * kQP, r0 = blockIdx.y * kQR, tid = threadIdx.x, warp = tid / 32;
    int nvmax = 0;
    for (int r = r0; r < min(R, r0 + kQR); ++r) {
        const int nv = (pos[r] + 1) / kp;
        if (nv > top) nvmax = max(nvmax, nv);
    }
    if (j0 >= nvmax) return;
    for (int i = tid; i < kQR * 4 * kQD; i += 128) {
        const int qi = i / kQD, d = i % kQD, r = r0 + qi / 4;
        S.q[qi][d] = __float2half_rn(r < R ? q[((int64_t) r * 4 + qi % 4) * kQD + d] : 0.0f);
    }
    for (int i = tid; i < kQP * kQD; i += 128) {
        const int j = i / kQD, d = i % kQD;
        S.k[j][d] = __float2half_rn(j0 + j < nvmax ? pool[(int64_t) (j0 + j) * kQD + d] : 0.0f);
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) wmma::fill_fragment(acc[n], 0.0f);
#pragma unroll
    for (int kk = 0; kk < kQD; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, &S.q[warp * 16][kk], kQL);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &S.k[n * 16][kk], kQL);
            wmma::mma_sync(acc[n], fa, fb, acc[n]);
        }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) wmma::store_matrix_sync(&S.s[warp * 16][n * 16], acc[n], kQP + 4, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < kQR * kQP; i += 128) {
        const int rr = i / kQP, j = i % kQP, r = r0 + rr;
        if (r >= R) continue;
        const int nv = (pos[r] + 1) / kp;
        if (nv <= top || j0 + j >= nv) continue;
        float v = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) v += fmaxf(S.s[rr * 4 + h][j], 0.0f) * w;
        score[(int64_t) r * stride + j0 + j] = v + 0.0f;
    }
}
}  // namespace
// the same sums, keys read coalesced: a tile of 128 pools' keys staged in shared memory 32 dims at a time, up to 4
// rows a block (each row's per-head dot products accumulate over d in order, then the heads in order: bit-identical)
constexpr int kQC = 32, kQRB = 4;
__global__ void __launch_bounds__(128) k_qsa_score_co(const float* q, const float* pool, const int* pos, int R, int Hi,
                                                      int D, int kp, int top, float w, float* score, int stride) {
    extern __shared__ float sq[];                  // [kQRB][Hi * D]
    __shared__ float kt[128][kQC + 1];
    const int r0 = blockIdx.y * kQRB, nr = min(kQRB, R - r0), tid = threadIdx.x, j0 = blockIdx.x * 128;
    int nvr[kQRB], nvmax = 0;
#pragma unroll
    for (int rr = 0; rr < kQRB; ++rr) {
        nvr[rr] = 0;
        if (rr < nr) {
            const int nv = (pos[r0 + rr] + 1) / kp;
            nvr[rr] = nv > top ? nv : 0;   // (a dense row: not scored)
            nvmax = max(nvmax, nvr[rr]);
        }
    }
    if (j0 >= nvmax) return;
    for (int i = tid; i < nr * Hi * D; i += 128) sq[i] = q[(int64_t) r0 * Hi * D + i];
    float acc[kQRB][8];
#pragma unroll
    for (int rr = 0; rr < kQRB; ++rr)
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[rr][h] = 0.0f;
    const int j = j0 + tid, nload = min(128, nvmax - j0);
    for (int d0 = 0; d0 < D; d0 += kQC) {
        __syncthreads();
        for (int i = tid; i < nload * kQC; i += 128) {   // pool row t, dims d0.. (128 B a row: coalesced)
            const int t = i / kQC, dd = i % kQC;
            kt[t][dd] = pool[(int64_t) (j0 + t) * D + d0 + dd];
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < kQRB; ++rr) {
            if (rr >= nr || j >= nvr[rr]) continue;
            const float* qr = sq + rr * Hi * D;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h >= Hi) break;
                float a = acc[rr][h];
#pragma unroll
                for (int dd = 0; dd < kQC; ++dd) a += qr[h * D + d0 + dd] * kt[tid][dd];
                acc[rr][h] = a;
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < kQRB; ++rr) {
        if (rr >= nr || j >= nvr[rr]) continue;
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h >= Hi) break;
            sc += fmaxf(acc[rr][h], 0.0f) * w;
        }
        score[(int64_t) (r0 + rr) * stride + j] = sc + 0.0f;
    }
}
// every warp: the counts of the warps before it (wex) and of all nw (tot), from wsum[0..nw) by a shuffle scan
__device__ __forceinline__ void warp_counts_scan(const unsigned* wsum, int nw, int wid, int lane, unsigned& wex, unsigned& tot) {
    const unsigned c = lane < nw ? wsum[lane] : 0u;
    unsigned inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    wex = __shfl_sync(0xffffffffu, inc - c, wid);
    tot = __shfl_sync(0xffffffffu, inc, 31);
}
// the top `top` of a row's nv scores (>= 0): radix select of the threshold on the float bits, then every pool above
// it and, among those equal to it, the lowest indices
__global__ void __launch_bounds__(1024) k_qsa_select(const float* score, const int* pos, int kp, int top, int stride,
                                                      uint8_t* sel, int old, int* list, int* ucnt, int lcap) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need;
    __shared__ unsigned wsum[32], wsum2[32];
    const int r = blockIdx.x, p = pos[r], nv = (p + 1) / kp, np = (p + 1 + kp - 1) / kp;
    // list (gather mode, k_qsa_list's output): the row's pools in order, a QSA row's selected ones and its tail pool
    if (list) list += (int64_t) r * lcap;
    if (nv <= top) {
        if (list) {
            for (int q = threadIdx.x; q < np; q += blockDim.x) list[q] = q;
            if (threadIdx.x == 0) ucnt[r] = np;
        }
        return;
    }
    const unsigned* key = (const unsigned*) (score + (int64_t) r * stride);
    unsigned prefix = 0, mask = 0, need = (unsigned) top;
    constexpr int KR = 16;   // keys a thread keeps in registers (nv <= 16 x 1024; else the loops read them again)
    const bool inreg = !old && nv <= KR * 1024;
    unsigned kreg[KR];
#pragma unroll
    for (int c = 0; c < KR; ++c) {
        const int j = c * 1024 + (int) threadIdx.x;
        kreg[c] = inreg && j < nv ? key[j] : 0u;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        if (old) {
        for (int j = threadIdx.x; j < nv; j += blockDim.x) {
            const unsigned k = key[j];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            s_need = need - acc;
            s_prefix = prefix | ((unsigned) d << shift);
        }
        } else {
        // (the high bytes put most keys in one bin: one atomic per group of equal bins in a warp)
        if (inreg) {
#pragma unroll
            for (int c = 0; c < KR; ++c) {
                if (c * 1024 >= nv) break;
                const int j = c * 1024 + (int) threadIdx.x;
                const unsigned k = kreg[c];
                const bool act = j < nv && (k & mask) == prefix;
                const unsigned bin = act ? (k >> shift) & 255u : 256u;
                const unsigned grp = __match_any_sync(0xffffffffu, bin);
                if (act && (threadIdx.x & 31) == (unsigned) (__ffs(grp) - 1)) atomicAdd(&hist[bin], (unsigned) __popc(grp));
            }
        } else
        for (int j0 = 0; j0 < nv; j0 += blockDim.x) {
            const int j = j0 + (int) threadIdx.x;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool act = j < nv && (k & mask) == prefix;
            const unsigned bin = act ? (k >> shift) & 255u : 256u;
            const unsigned grp = __match_any_sync(0xffffffffu, bin);
            if (act && (threadIdx.x & 31) == (unsigned) (__ffs(grp) - 1)) atomicAdd(&hist[bin], (unsigned) __popc(grp));
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            // thread 0's scan from bin 255 down (stop at the first d >= 1 whose suffix sum reaches need, else d = 0),
            // by warp 0: lane l holds bins 8l..8l+7, the suffix sums from the lanes above by shuffles
            const int l = (int) threadIdx.x;
            unsigned hv[8], tot = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) { hv[e] = hist[8 * l + e]; tot += hv[e]; }
            unsigned incl = tot;   // the bins from this lane's up
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned t = __shfl_down_sync(0xffffffffu, incl, o);
                if (l + o < 32) incl += t;
            }
            const unsigned above = incl - tot;
            int best = -1;
            unsigned sfx = above;
#pragma unroll
            for (int e = 7; e >= 0; --e) {
                sfx += hv[e];   // S(8l + e)
                if (best < 0 && 8 * l + e >= 1 && sfx >= need) best = 8 * l + e;
            }
            int d = best;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d = max(d, __shfl_xor_sync(0xffffffffu, d, o));
            if (d < 0) d = 0;
            // acc = S(d + 1): the lane holding bin d computes it
            if (l == d / 8) {
                unsigned acc = above;
                for (int e = 7; e > d % 8; --e) acc += hv[e];
                s_need = need - acc;
                s_prefix = prefix | ((unsigned) d << shift);
            }
        }
        }
        __syncthreads();
        need = s_need;
        prefix = s_prefix;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix = the threshold key; take every key above it and the first `need` equal to it, in index order
    uint8_t* out = sel + (int64_t) r * stride;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    unsigned taken = 0;   // equal keys taken in earlier chunks
    unsigned lbase = 0;   // list entries written in earlier chunks
#pragma unroll 1
    for (int j0 = 0; j0 < nv; j0 += blockDim.x) {
        const int j = j0 + threadIdx.x;
        unsigned kr = 0;
        if (inreg) {
#pragma unroll
            for (int c = 0; c < KR; ++c) if (c * 1024 == j0) kr = kreg[c];
        }
        const unsigned k = j < nv ? (inreg ? kr : key[j]) : 0u;
        const bool eq = j < nv && k == prefix;
        const unsigned b = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wsum[wid] = __popc(b);
        __syncthreads();
        unsigned wex, tot;
        warp_counts_scan(wsum, nw, wid, lane, wex, tot);
        const unsigned before = taken + wex + __popc(b & ((1u << lane) - 1u));
        const bool sl = j < nv && (k > prefix || (eq && before < need));
        if (j < nv) out[j] = (uint8_t) sl;
        if (list) {
            const unsigned b2 = __ballot_sync(0xffffffffu, sl);
            if (lane == 0) wsum2[wid] = __popc(b2);
            __syncthreads();
            unsigned wex2, tot2;
            warp_counts_scan(wsum2, nw, wid, lane, wex2, tot2);
            if (sl) list[lbase + wex2 + __popc(b2 & ((1u << lane) - 1u))] = j;
            lbase += tot2;
        }
        __syncthreads();
        taken += tot;
    }
    if (list && threadIdx.x == 0) {
        for (int q = nv; q < np; ++q) list[lbase + (q - nv)] = q;
        ucnt[r] = (int) (lbase + (np - nv));
    }
}
namespace {
// gather mode: row r's pools in order (a dense row: all of them; a QSA row: its selected pools and its tail pool)
// into list + r * lcap, their number into ucnt[r]
__global__ void __launch_bounds__(1024) k_qsa_list(const uint8_t* sel, const int* pos, int kp, int top, int stride,
                                                   int* list, int* ucnt, int lcap) {
    __shared__ unsigned wsum[32];
    const int r = blockIdx.x, T = pos[r] + 1, nv = T / kp;
    const int np = (T + kp - 1) / kp;
    list += (int64_t) r * lcap;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    unsigned base = 0;
    for (int p0 = 0; p0 < np; p0 += blockDim.x) {
        const int p = p0 + threadIdx.x;
        const bool in = p < np && (nv <= top || p >= nv || sel[(int64_t) r * stride + p]);
        const unsigned b = __ballot_sync(0xffffffffu, in);
        if (lane == 0) wsum[wid] = __popc(b);
        __syncthreads();
        unsigned wex, tot;
        warp_counts_scan(wsum, nw, wid, lane, wex, tot);
        const unsigned before = base + wex + __popc(b & ((1u << lane) - 1u));
        if (in) list[before] = p;
        __syncthreads();
        base += tot;
    }
    if (threadIdx.x == 0) ucnt[r] = (int) base;
}
}  // namespace
void qsa_select_rows(const float* kraw, float* q, float* kraw_cache, float* pool_cache, const float* k_norm_w,
                     const float* q_norm_w, const int* pos, int R, int Hi, int D, int n_rot, float base, float eps,
                     float* tmp, int* ipos, float* score, const QsaSel& qs, cudaStream_t s, bool tc) {
    const int kp = qs.kpool;
    if (D > 1024 || D % 32) throw std::runtime_error("qsa_select_rows: indexer dim must be a multiple of 32, <= 1024");
    k_qsa_prep<<<1 + R * Hi, D, 0, s>>>(kraw, q, kraw_cache, pool_cache, k_norm_w, q_norm_w, pos, R, Hi, kp, n_rot, base,
                                        eps);
    (void) tmp;
    (void) ipos;
    if (tc && Hi == 4 && D == kQD) {
        static bool attr = false;
        if (!attr) { cudaFuncSetAttribute(k_qsa_score_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(QsaTcSmem)); attr = true; }
        k_qsa_score_tc<<<dim3((unsigned) ((qs.stride + kQP - 1) / kQP), (unsigned) ((R + kQR - 1) / kQR)), 128,
                         sizeof(QsaTcSmem), s>>>(q, pool_cache, pos, R, kp, qs.top, 1.0f / sqrtf((float) D), score, qs.stride);
    } else if (Hi <= 8 && D % kQC == 0 && !(std::getenv("RUBY_QSA_CO") && std::atoi(std::getenv("RUBY_QSA_CO")) == 0))
        k_qsa_score_co<<<dim3((unsigned) ((qs.stride + 127) / 128), (unsigned) ((R + kQRB - 1) / kQRB)), 128,
                          (size_t) kQRB * Hi * D * 4, s>>>(q, pool_cache, pos, R, Hi, D, kp, qs.top, 1.0f / sqrtf((float) D),
                                                           score, qs.stride);
    else
    k_qsa_score<<<dim3((unsigned) ((qs.stride + 127) / 128), R), 128, (size_t) Hi * D * 4, s>>>(
        q, pool_cache, pos, Hi, D, kp, qs.top, 1.0f / sqrtf((float) D), score, qs.stride);
    static const int sel_old = std::getenv("RUBY_QSA_SEL_OLD") ? std::atoi(std::getenv("RUBY_QSA_SEL_OLD")) : 0;
    static const bool sel_list = !std::getenv("RUBY_QSA_SELLIST") || std::atoi(std::getenv("RUBY_QSA_SELLIST")) != 0;
    const bool fl = qs.list && sel_list && !sel_old;   // the list made by the select's marking pass
    k_qsa_select<<<R, 1024, 0, s>>>(score, pos, kp, qs.top, qs.stride, (uint8_t*) qs.sel, sel_old, fl ? qs.list : nullptr,
                                    qs.ucnt, qs.lcap);
    if (qs.list && !fl) k_qsa_list<<<R, 1024, 0, s>>>(qs.sel, pos, kp, qs.top, qs.stride, qs.list, qs.ucnt, qs.lcap);
    check("qsa_select_rows");
}

void ple_gate_rows(const float* kn, const float* qn, const float* val, float* gv, int ne, int hc, int R, cudaStream_t s) {
    e_ple_gate<<<dim3(hc, R), 256, 0, s>>>(kn, qn, val, gv, ne, (int64_t) ne * hc, ne);
    check("ple_gate_rows");
}
void scale_silu_rows(float* li, int64_t nr, float* lo, int64_t lr, float sc, int R, cudaStream_t s, void* yq) {
    if (yq && lr % 32) throw std::runtime_error("scale_silu_rows: Q8_1 image needs lr % 32 == 0");
    e_scale_silu<<<dim3(blocks(nr), R), 256, 0, s>>>(li, nr, lo, lr, sc, yq);
    check("scale_silu_rows");
}
void gdn_gate_rows(const float* ba, const float* dt_bias, const float* a, float* bw, float* gw, int Hv, int R, cudaStream_t s) {
    e_gdn_gate<<<dim3(blocks(Hv), R), 256, 0, s>>>(ba, dt_bias, a, bw, gw, Hv);
    check("gdn_gate_rows");
}
// ---- end engine row-batched launchers


void conv_chunk_silu(float* state, float* log, const int* n_commit, const float* x, int64_t xs, const float* w,
                     float* y, int C, int K, int R, int G, cudaStream_t s) {
    if (K - 1 > 3) throw std::runtime_error("conv_chunk: K <= 4");
    k_conv_chunk<<<blocks(C), 256, 0, s>>>(state, log, n_commit, x, w, y, C, K, R, G, xs, 1);
    check("conv_chunk_silu");
}
void dconv_chunk(float* hist, float* log, const int* n_commit, const float* x, const float* w, float* y, int C, int K,
                 int dil, int R, int G, cudaStream_t s) {
    k_dconv_chunk<<<blocks(C), 256, 0, s>>>(hist, log, n_commit, x, w, y, C, K, dil, R, G);
    check("dconv_chunk");
}
// ---- wide prefill GDN, chunkwise (not bit-identical to k_gdn_chunk: prefill only, KL-checked). The gated delta rule
// M_t = dec_t M_{t-1} + delta_t k_t^T, delta_t = beta_t (v_t - dec_t M_{t-1} k_t), in chunks of up to 64 tokens:
// with Gc the in-chunk cumulative log decay, delta = U - W S0^T where T = (I + A)^-1, A[t][s] = beta_t (k_t.k_s)
// e^(Gc_t - Gc_s) (s < t), W = T (beta e^Gc k), U = T (beta v); o_t = e^Gc_t S0 q_t + sum_{s<=t} (q_t.k_s) e^(Gc_t - Gc_s)
// delta_s; S_end = e^Gc_n S0 + sum_t delta_t (e^(Gc_n - Gc_t) k_t)^T. Chunks end at the last W group's start; that
// group (the last chunk) is logged, not folded in: the state left as k_gdn_chunk leaves it.
namespace {
constexpr int kGC = 32, kGD = 128;
__device__ __forceinline__ void gdn_chunk_of(int c, int R, int ls, int& t0, int& n) {
    const int nf = (ls + kGC - 1) / kGC;
    if (c < nf) { t0 = c * kGC; n = min(kGC, ls - t0); }
    else { t0 = ls; n = R - ls; }
}
// per (token, head): normalized q and k (key heads), beta and the log decay g (value heads)
__global__ void __launch_bounds__(kGD) k_gdnc_prep(const float* cs, int64_t cd, int kd, const float* ba, const float* dt_bias,
                                                   const float* a, int H, int Hk, float eps, float qsc, float* qn, float* kn,
                                                   float* bg) {
    const int t = blockIdx.x, hk = blockIdx.y, j = threadIdx.x, D = kGD;
    const float qx = cs[(int64_t) t * cd + hk * D + j], kx = cs[(int64_t) t * cd + kd + hk * D + j];
    const float ssq = block_sum_dyn(qx * qx), ssk = block_sum_dyn(kx * kx);
    qn[((int64_t) t * Hk + hk) * D + j] = qx * rsqrtf(ssq / D + eps) * qsc;
    kn[((int64_t) t * Hk + hk) * D + j] = kx * rsqrtf(ssk / D + eps) * qsc;
    if (j < H / Hk) {   // value head h = hk + j Hk (h % Hk == hk)
        const int h = hk + j * Hk;
        const float* bar = ba + (int64_t) t * 2 * H;
        const float u = bar[H + h] + dt_bias[h];
        const float sp = u > 20.0f ? u : logf(1.0f + expf(u));
        bg[((int64_t) t * H + h) * 2] = sigm(bar[h]);
        bg[((int64_t) t * H + h) * 2 + 1] = sp * a[h];
    }
}
// the previous pass's logged tokens folded into the state (k_gdn_chunk's start)
__global__ void __launch_bounds__(kGD) k_gdnc_commit(float* S, const float* logk, const float* logd, const float* logg,
                                                     const int* n_commit, int H) {
    const int h = blockIdx.x, j = blockIdx.y, i = threadIdx.x, D = kGD;
    const int n = n_commit ? *n_commit : 0;
    if (n == 0) return;
    float* M = S + ((int64_t) h * D + j) * D + i;
    float m = *M;
    for (int t = 0; t < n; ++t)
        m = __fmaf_rn(logk[((int64_t) t * H + h) * D + i], logd[((int64_t) t * H + h) * D + j],
                      __fmul_rn(m, logg[(int64_t) t * H + h]));   // (as the window's own update)
    *M = m;
}
// per (chunk, value head): T, W, U and the masked decayed Q K^T
__global__ void __launch_bounds__(256) k_gdnc_intra(const float* cs, int64_t cd, int kd, const float* qn, const float* kn,
                                                    const float* bg, int H, int Hk, int R, int ls, float* Wd, float* Ud,
                                                    float* QK, float* Gc) {
    extern __shared__ float sm[];
    float* Ks = sm;                    // [64][129]
    float* Am = Ks + kGC * (kGD + 1);  // [64][65]: A, then T
    float* Tm = Am + kGC * (kGC + 1);  // [64][65]
    __shared__ float gc[kGC], bt[kGC], bte[kGC], eg[kGC];
    const int c = blockIdx.x, h = blockIdx.y, hk = h % Hk, tid = threadIdx.x, D = kGD;
    int t0, n;
    gdn_chunk_of(c, R, ls, t0, n);
    if (n <= 0) return;
    for (int i = tid; i < kGC * D; i += 256) {
        const int t = i / D, d = i % D;
        Ks[t * (D + 1) + d] = t < n ? kn[((int64_t) (t0 + t) * Hk + hk) * D + d] : 0.0f;
    }
    if (tid == 0) {
        float g = 0;
        for (int t = 0; t < kGC; ++t) {
            if (t < n) g += bg[((int64_t) (t0 + t) * H + h) * 2 + 1];
            gc[t] = g;
            bt[t] = t < n ? bg[((int64_t) (t0 + t) * H + h) * 2] : 0.0f;
            eg[t] = __expf(g);
            bte[t] = bt[t] * eg[t];
        }
    }
    __syncthreads();
    for (int i = tid; i < kGC * kGC; i += 256) {   // A (strictly lower)
        const int t = i / kGC, u = i % kGC;
        float v = 0;
        if (u < t && t < n) {
            for (int d = 0; d < D; ++d) v += Ks[t * (D + 1) + d] * Ks[u * (D + 1) + d];
            v *= bt[t] * __expf(gc[t] - gc[u]);   // (a difference: e^gc may underflow)
        }
        Am[t * (kGC + 1) + u] = v;
        Tm[t * (kGC + 1) + u] = t == u ? 1.0f : 0.0f;
    }
    __syncthreads();
    // T = (I + A)^-1 by rows: T[t][u] = -sum_{u <= m < t} A[t][m] T[m][u]
    for (int t = 1; t < n; ++t) {
        if (tid < t) {
            float v = 0;
            for (int m = tid; m < t; ++m) v += Am[t * (kGC + 1) + m] * Tm[m * (kGC + 1) + tid];
            Tm[t * (kGC + 1) + tid] = -v;
        }
        __syncthreads();
    }
    // W = T (beta e^gc k), stored per token
    for (int i = tid; i < n * D; i += 256) {
        const int t = i / D, d = i % D;
        float v = 0;
        for (int u = 0; u <= t; ++u) v += Tm[t * (kGC + 1) + u] * bte[u] * Ks[u * (D + 1) + d];
        Wd[((int64_t) (t0 + t) * H + h) * D + d] = v;
    }
    __syncthreads();
    // V into Ks's place, U = T (beta v)
    for (int i = tid; i < kGC * D; i += 256) {
        const int t = i / D, d = i % D;
        Ks[t * (D + 1) + d] = t < n ? cs[(int64_t) (t0 + t) * cd + 2 * kd + h * D + d] : 0.0f;
    }
    __syncthreads();
    for (int i = tid; i < n * D; i += 256) {
        const int t = i / D, d = i % D;
        float v = 0;
        for (int u = 0; u <= t; ++u) v += Tm[t * (kGC + 1) + u] * bt[u] * Ks[u * (D + 1) + d];
        Ud[((int64_t) (t0 + t) * H + h) * D + d] = v;
    }
    // Q K^T masked and decayed (k from global: L1/L2)
    for (int i = tid; i < n * kGC; i += 256) {
        const int t = i / kGC, u = i % kGC;
        float v = 0;
        if (u <= t) {
            const float* q = qn + ((int64_t) (t0 + t) * Hk + hk) * D;
            const float* k = kn + ((int64_t) (t0 + u) * Hk + hk) * D;
            for (int d = 0; d < D; ++d) v += q[d] * k[d];
            v *= __expf(gc[t] - gc[u]);
        }
        QK[((int64_t) (t0 + t) * H + h) * kGC + u] = v;
    }
    for (int t = tid; t < n; t += 256) Gc[(int64_t) (t0 + t) * H + h] = gc[t];
}
// per (value head, 32 state rows): the chunks in order
constexpr int kGJ = 16;
__global__ void __launch_bounds__(256) k_gdnc_inter(float* S, const float* qn, const float* kn, const float* bg,
                                                    const float* Wd, const float* Ud, const float* QK, const float* Gc,
                                                    float* logk, float* logd, float* logg, float* out, int H, int Hk,
                                                    int R, int ls, float osc) {
    __shared__ float Ss[kGJ][kGD + 1];
    __shared__ float Up[kGC][kGJ + 1], Oi[kGC][kGJ + 1], ef[kGC];
    const int h = blockIdx.x, j0 = blockIdx.y * kGJ, hk = h % Hk, tid = threadIdx.x, D = kGD;
    for (int i = tid; i < kGJ * D; i += 256) Ss[i / D][i % D] = S[((int64_t) h * D + j0 + i / D) * D + i % D];
    const int nf = (ls + kGC - 1) / kGC, nch = nf + (R > ls ? 1 : 0);
    for (int c = 0; c < nch; ++c) {
        int t0, n;
        gdn_chunk_of(c, R, ls, t0, n);
        const bool last = c == nf;   // the logged group
        __syncthreads();
        for (int i = tid; i < n * kGJ; i += 256) {   // U' = U - W S^T, the inter-chunk output part
            const int t = i / kGJ, jj = i % kGJ;
            const float* w = Wd + ((int64_t) (t0 + t) * H + h) * D;
            const float* q = qn + ((int64_t) (t0 + t) * Hk + hk) * D;
            float a = 0, b = 0;
            for (int d = 0; d < D; ++d) { a += w[d] * Ss[jj][d]; b += q[d] * Ss[jj][d]; }
            Up[t][jj] = Ud[((int64_t) (t0 + t) * H + h) * D + j0 + jj] - a;
            Oi[t][jj] = b * __expf(Gc[(int64_t) (t0 + t) * H + h]);
        }
        __syncthreads();
        for (int i = tid; i < n * kGJ; i += 256) {
            const int t = i / kGJ, jj = i % kGJ;
            const float* qk = QK + ((int64_t) (t0 + t) * H + h) * kGC;
            float o = Oi[t][jj];
            for (int u = 0; u <= t; ++u) o += qk[u] * Up[u][jj];
            out[((int64_t) (t0 + t) * H + h) * D + j0 + jj] = o * osc;
        }
        if (last) {   // logged: k, delta, dec (k_gdn_chunk's log of its last group)
            for (int i = tid; i < n * kGJ; i += 256) {
                const int t = i / kGJ, jj = i % kGJ;
                logd[((int64_t) t * H + h) * D + j0 + jj] = Up[t][jj];
            }
            if (blockIdx.y == 0)
                for (int i = tid; i < n * D; i += 256) {
                    const int t = i / D, d = i % D;
                    logk[((int64_t) t * H + h) * D + d] = kn[((int64_t) (t0 + t) * Hk + hk) * D + d];
                    if (d == 0) logg[(int64_t) t * H + h] = __expf(bg[((int64_t) (t0 + t) * H + h) * 2 + 1]);
                }
            break;
        }
        const float gn = Gc[(int64_t) (t0 + n - 1) * H + h];
        if (tid < n) ef[tid] = __expf(gn - Gc[(int64_t) (t0 + tid) * H + h]);
        __syncthreads();
        for (int i = tid; i < kGJ * D; i += 256) {   // S = e^gn S + sum_t delta_t (e^(gn - gc_t) k_t)
            const int jj = i / D, d = i % D;
            float v = Ss[jj][d] * __expf(gn);
            for (int t = 0; t < n; ++t)
                v += Up[t][jj] * ef[t] * kn[((int64_t) (t0 + t) * Hk + hk) * D + d];
            Ss[jj][d] = v;   // (each thread its own elements)
        }
    }
    __syncthreads();
    for (int i = tid; i < kGJ * D; i += 256) S[((int64_t) h * D + j0 + i / D) * D + i % D] = Ss[i / D][i % D];
}
// the same on tensor cores (TF32 operands, fp32 accumulation): the chunk's W, Q, K rows staged in shared memory;
// W S^T and Q S^T, then S = e^gn S + U'^T (e^(gn - gc) K) as WMMA m16n16k8 tiles. Block per (value head, 16 state rows)
constexpr int kTL = kGD + 4, kTU = kGJ + 4;
// split TF32 (a = hi + lo per operand; hi hi + hi lo + lo hi): close to fp32 products on the tensor cores
// (RUBY_GDN_TC=2: plain TF32)
__device__ int g_gdn_tf32_plain = 0;
template <typename FA, typename FB, typename FC>
__device__ __forceinline__ void mma_3xtf32(FC& acc, FA& fa, FB& fb) {
    using namespace nvcuda;
    if (g_gdn_tf32_plain) {
#pragma unroll
        for (int e = 0; e < fa.num_elements; ++e) fa.x[e] = wmma::__float_to_tf32(fa.x[e]);
#pragma unroll
        for (int e = 0; e < fb.num_elements; ++e) fb.x[e] = wmma::__float_to_tf32(fb.x[e]);
        wmma::mma_sync(acc, fa, fb, acc);
        return;
    }
    FA la;
    FB lb;
#pragma unroll
    for (int e = 0; e < fa.num_elements; ++e) {
        const float v = fa.x[e], hi = wmma::__float_to_tf32(v);
        fa.x[e] = hi;
        la.x[e] = wmma::__float_to_tf32(v - hi);
    }
#pragma unroll
    for (int e = 0; e < fb.num_elements; ++e) {
        const float v = fb.x[e], hi = wmma::__float_to_tf32(v);
        fb.x[e] = hi;
        lb.x[e] = wmma::__float_to_tf32(v - hi);
    }
    wmma::mma_sync(acc, la, fb, acc);
    wmma::mma_sync(acc, fa, lb, acc);
    wmma::mma_sync(acc, fa, fb, acc);
}
struct GdncTcSmem {
    float S[kGJ][kTL];      // the state slice (rows j0.., all 128 columns)
    float Wt[kGC][kTL];     // W rows, then e^(gn - gc_t) k_t (the update's B)
    float Qt[kGC][kTL];
    float Am[kGC][kTU], Bm[kGC][kTU];   // W S^T, Q S^T
    float Up[kGC][kTU];     // U' = U - W S^T
    float gc[kGC], ef[kGC];
};
__global__ void __launch_bounds__(256) k_gdnc_inter_tc(float* S, const float* qn, const float* kn, const float* bg,
                                                       const float* Wd, const float* Ud, const float* QK, const float* Gc,
                                                       float* logk, float* logd, float* logg, float* out, int H, int Hk,
                                                       int R, int ls, float osc) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char gsm_raw[];
    GdncTcSmem& M = *(GdncTcSmem*) gsm_raw;
    const int h = blockIdx.x, j0 = blockIdx.y * kGJ, hk = h % Hk, tid = threadIdx.x, warp = tid / 32, D = kGD;
    for (int i = tid; i < kGJ * D; i += 256) M.S[i / D][i % D] = S[((int64_t) h * D + j0 + i / D) * D + i % D];
    const int nf = (ls + kGC - 1) / kGC, nch = nf + (R > ls ? 1 : 0);
    for (int c = 0; c < nch; ++c) {
        int t0, n;
        gdn_chunk_of(c, R, ls, t0, n);
        const bool last = c == nf;
        __syncthreads();
        for (int i = tid; i < kGC * D / 4; i += 256) {   // W and Q rows (zero past n), float4
            const int t = i / (D / 4), d4 = (i % (D / 4)) * 4;
            float4 w = make_float4(0, 0, 0, 0), q = w;
            if (t < n) {
                w = *(const float4*) (Wd + ((int64_t) (t0 + t) * H + h) * D + d4);
                q = *(const float4*) (qn + ((int64_t) (t0 + t) * Hk + hk) * D + d4);
            }
            *(float4*) &M.Wt[t][d4] = w;
            *(float4*) &M.Qt[t][d4] = q;
        }
        if (tid < kGC) M.gc[tid] = tid < n ? Gc[(int64_t) (t0 + tid) * H + h] : 0.0f;
        __syncthreads();
        if (warp < 4) {   // warps 0-1: W S^T row tiles, 2-3: Q S^T
            const float* a = warp < 2 ? &M.Wt[(warp & 1) * 16][0] : &M.Qt[(warp & 1) * 16][0];
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll 4
            for (int kk = 0; kk < kGD; kk += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, a + kk, kTL);
                wmma::load_matrix_sync(fb, &M.S[0][kk], kTL);   // S^T[k][n] = S[n][k]
                mma_3xtf32(acc, fa, fb);
            }
            float* dstm = warp < 2 ? &M.Am[(warp & 1) * 16][0] : &M.Bm[(warp & 1) * 16][0];
            wmma::store_matrix_sync(dstm, acc, kTU, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < kGC * kGJ; i += 256) {
            const int t = i / kGJ, jj = i % kGJ;
            M.Up[t][jj] = t < n ? Ud[((int64_t) (t0 + t) * H + h) * D + j0 + jj] - M.Am[t][jj] : 0.0f;
            M.Bm[t][jj] *= __expf(M.gc[t]);
        }
        __syncthreads();
        for (int i = tid; i < n * kGJ; i += 256) {
            const int t = i / kGJ, jj = i % kGJ;
            const float* qk = QK + ((int64_t) (t0 + t) * H + h) * kGC;
            float o = M.Bm[t][jj];
            for (int u = 0; u <= t; ++u) o += qk[u] * M.Up[u][jj];
            out[((int64_t) (t0 + t) * H + h) * D + j0 + jj] = o * osc;
        }
        if (last) {
            for (int i = tid; i < n * kGJ; i += 256) {
                const int t = i / kGJ, jj = i % kGJ;
                logd[((int64_t) t * H + h) * D + j0 + jj] = M.Up[t][jj];
            }
            if (blockIdx.y == 0)
                for (int i = tid; i < n * D; i += 256) {
                    const int t = i / D, d = i % D;
                    logk[((int64_t) t * H + h) * D + d] = kn[((int64_t) (t0 + t) * Hk + hk) * D + d];
                    if (d == 0) logg[(int64_t) t * H + h] = __expf(bg[((int64_t) (t0 + t) * H + h) * 2 + 1]);
                }
            break;
        }
        const float gn = M.gc[n - 1];
        if (tid < kGC) M.ef[tid] = tid < n ? __expf(gn - M.gc[tid]) : 0.0f;
        __syncthreads();
        for (int i = tid; i < kGC * D / 4; i += 256) {   // e^(gn - gc_t) k_t into Wt; S scaled by e^gn
            const int t = i / (D / 4), d4 = (i % (D / 4)) * 4;
            float4 k4 = make_float4(0, 0, 0, 0);
            if (t < n) {
                k4 = *(const float4*) (kn + ((int64_t) (t0 + t) * Hk + hk) * D + d4);
                const float f = M.ef[t];
                k4.x *= f; k4.y *= f; k4.z *= f; k4.w *= f;
            }
            *(float4*) &M.Wt[t][d4] = k4;
        }
        const float eg = __expf(gn);
        for (int i = tid; i < kGJ * D; i += 256) M.S[i / D][i % D] *= eg;
        __syncthreads();
        {   // S[16][128] += Up^T[16][32] Kd[32][128]: warp w the columns 16w..
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
            wmma::load_matrix_sync(acc, &M.S[0][warp * 16], kTL, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < kGC; kk += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &M.Up[kk][0], kTU);   // A[m][k] = Up[k][m]
                wmma::load_matrix_sync(fb, &M.Wt[kk][warp * 16], kTL);
                mma_3xtf32(acc, fa, fb);
            }
            wmma::store_matrix_sync(&M.S[0][warp * 16], acc, kTL, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int i = tid; i < kGJ * D; i += 256) S[((int64_t) h * D + j0 + i / D) * D + i % D] = M.S[i / D][i % D];
}
}  // namespace

size_t gdn_chunked_scratch(int R, int H, int Hk, int D) {
    return ((size_t) R * Hk * D * 2 + (size_t) R * H * 2 + (size_t) R * H * D * 2 + (size_t) R * H * kGC + (size_t) R * H) * 4 + 1024;
}
void gdn_chunked(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* cs, int64_t cd, int kd,
                 const float* ba, const float* dt_bias, const float* a, float* out, int H, int Hk, int D, int R, int G,
                 float eps, float qsc, void* scratch, cudaStream_t s) {
    if (D != kGD || H % Hk) throw std::runtime_error("gdn_chunked: D = 128");
    float* p = (float*) scratch;
    float* qn = p; p += (size_t) R * Hk * D;
    float* kn = p; p += (size_t) R * Hk * D;
    float* bg = p; p += (size_t) R * H * 2;
    float* Wd = p; p += (size_t) R * H * D;
    float* Ud = p; p += (size_t) R * H * D;
    float* QK = p; p += (size_t) R * H * kGC;
    float* Gc = p;
    const int ls = (R - 1) / G * G;
    const int nch = (ls + kGC - 1) / kGC + (R > ls ? 1 : 0);
    k_gdnc_prep<<<dim3((unsigned) R, (unsigned) Hk), kGD, 0, s>>>(cs, cd, kd, ba, dt_bias, a, H, Hk, eps, qsc, qn, kn, bg);
    k_gdnc_commit<<<dim3((unsigned) H, (unsigned) kGD), kGD, 0, s>>>(S, logk, logd, logg, n_commit, H);
    const int smem = (kGC * (kGD + 1) + 2 * kGC * (kGC + 1)) * 4;
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(k_gdnc_intra, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
    k_gdnc_intra<<<dim3((unsigned) nch, (unsigned) H), 256, smem, s>>>(cs, cd, kd, qn, kn, bg, H, Hk, R, ls, Wd, Ud, QK, Gc);
    static const bool tci = !std::getenv("RUBY_GDN_TC") || std::atoi(std::getenv("RUBY_GDN_TC")) != 0;
    if (tci) {
        static bool attr2 = false;
        if (!attr2) {
            const int plain = std::getenv("RUBY_GDN_TC") && std::atoi(std::getenv("RUBY_GDN_TC")) == 2;
            cudaMemcpyToSymbol(g_gdn_tf32_plain, &plain, sizeof plain);
            cudaFuncSetAttribute(k_gdnc_inter_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GdncTcSmem));
            attr2 = true;
        }
        k_gdnc_inter_tc<<<dim3((unsigned) H, (unsigned) (kGD / kGJ)), 256, sizeof(GdncTcSmem), s>>>(
            S, qn, kn, bg, Wd, Ud, QK, Gc, logk, logd, logg, out, H, Hk, R, ls, 1.0f / sqrtf((float) kGD));
    } else
    k_gdnc_inter<<<dim3((unsigned) H, (unsigned) (kGD / kGJ)), 256, 0, s>>>(S, qn, kn, bg, Wd, Ud, QK, Gc, logk, logd, logg,
                                                                            out, H, Hk, R, ls, 1.0f / sqrtf((float) kGD));
    check("gdn_chunked");
}

void gdn_chunk_fused(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* cs, int64_t cd,
                     int kd, const float* ba, const float* dt_bias, const float* a, float* out, int H, int Hk, int D,
                     int R, int G, float eps, float qsc, cudaStream_t s) {
    if (D != 128 || G > 8) throw std::runtime_error("gdn_chunk_fused: D = 128, G <= 8");
    const int smem = 128 * 128 * 4;
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(k_gdn_chunk<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            throw std::runtime_error("gdn_chunk_fused: shared memory");
        attr = true;
    }
    k_gdn_chunk<128><<<H, 128, smem, s>>>(S, logk, logd, logg, n_commit, cs, cd, kd, ba, dt_bias, a, out, H, Hk, R, G, eps, qsc);
    check("gdn_chunk_fused");
}

}  // namespace ruby::k
