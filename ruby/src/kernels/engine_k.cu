#include "engine_k.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ruby::k {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
unsigned blocks(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__global__ void k_expert_ptrs(const int* ids, int n, const void* const* table, const void** pg, const void** pu,
                              const void** pd, int* cpu) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const void* const* e = table + (int64_t) ids[i] * 3;
    pg[i] = e[0];
    pu[i] = e[1];
    pd[i] = e[2];
    cpu[i] = e[0] == nullptr;
}

__device__ __forceinline__ float sigm_c(float x) { return 1.0f / (1.0f + expf(-x)); }   // ops.cu's sigm
// sg_logit: the shared expert's gate is sigmoid(sg[t]) (k_act's), else sg[t] as given
__global__ void k_moe_combine(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd,
                              const float* sg, float* out, int k, int ne, int sg_logit) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= ne) return;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        const int64_t j = (int64_t) t * k + s;
        const float src = cpu[j] ? cres[j * ne + d] : dn[j * ne + d];
        acc = __fadd_rn(acc, __fmul_rn(src, w[j]));
    }
    acc = __fadd_rn(acc, __fmul_rn(sd[(int64_t) t * ne + d], sg_logit ? sigm_c(sg[t]) : sg[t]));
    out[(int64_t) t * ne + d] = acc;
}

// argmax per row in two passes: kArgParts blocks per row each find their first max, then one warp per row picks the
// first max of those (ties to the lower index, as before)
constexpr int kArgParts = 96, kArgRows = 16;
__device__ float g_arg_v[kArgRows * kArgParts];
__device__ int g_arg_i[kArgRows * kArgParts];
__global__ void k_argmax_part(const float* x, int n) {
    const int r = blockIdx.y, p = blockIdx.x;
    const float* row = x + (int64_t) r * n;
    const int per = (n + kArgParts - 1) / kArgParts, i0 = p * per, i1 = min(n, i0 + per);
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x) {
        const float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x / 32] = bv; si[threadIdx.x / 32] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) blockDim.x / 32; ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        g_arg_v[r * kArgParts + p] = bv;
        g_arg_i[r * kArgParts + p] = bi;
    }
}
__global__ void k_argmax_fin(int* out) {
    const int r = blockIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int p = threadIdx.x; p < kArgParts; p += 32) {
        const float v = g_arg_v[r * kArgParts + p];
        const int i = g_arg_i[r * kArgParts + p];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (threadIdx.x == 0) out[r] = bi;
}

__device__ void box_wait_free(BoxHead* b) {
    while (b->ack.v != b->door.v) {}
}
__device__ void box_ring(BoxHead* b, int W, const int* pos) {
    b->W = W;
    b->pos = pos ? *pos : 0;
    __threadfence_system();
    b->door.v = b->door.v + 1;
    __threadfence_system();
}

__global__ void k_box_publish(BoxHead* b, const float* src_f, float* dst_f, int64_t nf, const int* src_i, int* dst_i,
                              int ni, const int* src_i2, int* dst_i2, int ni2, int W, const int* pos) {
    __shared__ int ok;
    if (threadIdx.x == 0) { box_wait_free(b); ok = 1; }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < nf; i += blockDim.x) dst_f[i] = src_f[i];
    for (int i = threadIdx.x; i < ni; i += blockDim.x) dst_i[i] = src_i[i];
    for (int i = threadIdx.x; i < ni2; i += blockDim.x) dst_i2[i] = src_i2[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && ok) box_ring(b, W, pos);
}

__global__ void k_box_publish_toks(BoxHead* b, const int* toks, const int* pos, int back, int W, int* dst) {
    __shared__ int ok;
    if (threadIdx.x == 0) { box_wait_free(b); ok = 1; }
    __syncthreads();
    const int p = *pos;
    for (int i = threadIdx.x; i < back + W; i += blockDim.x) {
        const int q = p - back + i;
        dst[i] = q < 0 ? -1 : toks[q];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && ok) box_ring(b, W, pos);
}

__device__ unsigned long long g_box_spin[4];   // ns spun, plan / ack; waits that spun, plan / ack
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void k_box_wait_copy(const BoxHead* b, const int* mask, const int4* src, int4* dst, int64_t row16, int plan) {
    const int r = blockIdx.y;
    if (mask && !mask[r]) return;
    if (threadIdx.x == 0) {
        const unsigned long long t0 = gtimer();
        bool spun = false;
        if (plan) while (b->plan.v != b->door.v) spun = true;
        else while (b->ack.v != b->door.v) spun = true;
        if (spun && blockIdx.x == 0 && r == 0) {
            atomicAdd(&g_box_spin[plan ? 0 : 1], gtimer() - t0);
            atomicAdd(&g_box_spin[plan ? 2 : 3], 1ull);
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < row16; i += (int64_t) gridDim.x * blockDim.x)
        dst[r * row16 + i] = __ldcv(src + r * row16 + i);
}

// part 0: every job; 1: the jobs before the tier copies (plan->pad[0], -1 = none); 2: the tier copies
__global__ void k_run_jobs(const Plan* plan, int part) {
    const int split = plan->pad[0] < 0 ? plan->njobs : plan->pad[0];
    const int j0 = part == 2 ? split : 0, n = part == 1 ? split : plan->njobs;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, nt = (int64_t) gridDim.x * blockDim.x;
    for (int j = j0; j < n; ++j) {
        const Job jb = plan->jobs[j];
        const int64_t n16 = (int64_t) (jb.bytes / 16);
        const int4* src = (const int4*) jb.src;
        int4* dst = (int4*) jb.dst;
        for (int64_t i = tid; i < n16; i += nt) dst[i] = src[i];
        if (tid == 0)
            for (uint64_t b = (uint64_t) n16 * 16; b < jb.bytes; ++b) ((char*) jb.dst)[b] = ((const char*) jb.src)[b];
    }
}

__global__ void k_round_begin(const int* win, int W, const int* pos, int* vpos, int* toks) {
    const int t = threadIdx.x;
    if (t >= W) return;
    vpos[t] = *pos + t;
    toks[*pos + t] = win[t];
}

__global__ void k_accept(const int* am, int* win, int W, int* toks, int* pos, int* p0, int* a_out, int* commit, int* dpos,
                         int* mtok, int* mpos, int* ring, volatile int* ring_n, int ring_cap, int* gen, const int* eog,
                         int n_eog, int* stop) {
    int a = 1;
    while (a < W && am[a - 1] == win[a]) ++a;
    int nc = am[a - 1];
    const int p = *pos;
    for (int t = 1; t < a; ++t) {   // an accepted end-of-generation draft ends the window there: it becomes the
        bool end = false;            // pending token (committed state never runs past it)
        for (int e = 0; e < n_eog; ++e) end |= win[t] == eog[e];
        if (end) { nc = win[t]; a = t; break; }
    }
    *commit = a;
    *a_out = a;
    *p0 = p;
    *pos = p + a;
    *dpos = p + a;
    toks[p + a] = nc;
    int n = *ring_n, cnt = 0;
    for (int t = 1; t <= a; ++t) {   // the committed tokens, up to and including the first end-of-generation one
        const int tok = t < a ? win[t] : nc;
        if (n < ring_cap) ring[n] = tok;
        ++n;
        ++cnt;
        bool end = false;
        for (int e = 0; e < n_eog; ++e) end |= tok == eog[e];
        if (end) { *stop = 1; break; }
    }
    __threadfence_system();
    *ring_n = n;
    __threadfence_system();
    *gen += cnt;
    for (int r = 1; r <= W; ++r) {
        mtok[r - 1] = toks[p + r];
        mpos[r - 1] = p + r;
    }
    win[0] = nc;
}

__global__ void k_chain_setup(const int* win, int t, const int* dpos, int* mtok, int* mpos) {
    mtok[0] = win[t - 1];
    mpos[0] = *dpos + t - 1;
}

__global__ void k_select_row(const float* src, const int* idx, int off, int64_t n, float* dst) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[(int64_t) (*idx + off) * n + i];
}

__global__ void k_loop_ctl(const int* gen, const int* limit, const int* stop, const volatile int* abort, const int* pos,
                           int pos_max, cudaGraphConditionalHandle h) {
    cudaGraphSetConditional(h, *gen < *limit && !*stop && !*abort && *pos < pos_max ? 1u : 0u);
}

// the plan wait folded into the job runner: every block waits for the plan word, block 0 copies the plan into VRAM
// (the expert kernels read its pointers), and all blocks run its jobs straight from the mapped copy
__global__ void k_plan_jobs(const BoxHead* b, const Plan* mp, Plan* dp) {
    __shared__ Job sj[kPlanJobs];
    __shared__ int n;
    if (threadIdx.x == 0) {
        while (b->plan.v != b->door.v) {}
        __threadfence_system();
        n = __ldcv(&mp->njobs);
    }
    __syncthreads();
    if (blockIdx.x == 0)
        for (int i = threadIdx.x; i < (int) (sizeof(Plan) / 16); i += blockDim.x)
            ((int4*) dp)[i] = __ldcv((const int4*) mp + i);
    for (int i = threadIdx.x; i < n * 3; i += blockDim.x)
        ((unsigned long long*) sj)[i] = __ldcv((const unsigned long long*) mp->jobs + i);
    __syncthreads();
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, nt = (int64_t) gridDim.x * blockDim.x;
    for (int j = 0; j < n; ++j) {
        const Job jb = sj[j];
        const int64_t n16 = (int64_t) (jb.bytes / 16);
        const int4* src = (const int4*) jb.src;
        int4* dst = (int4*) jb.dst;
        for (int64_t i = tid; i < n16; i += nt) dst[i] = src[i];
        if (tid == 0)
            for (uint64_t c = (uint64_t) n16 * 16; c < jb.bytes; ++c) ((char*) jb.dst)[c] = ((const char*) jb.src)[c];
    }
}

// the result wait folded into the combine: a token with CPU slots waits for the ack, then reads those rows from the
// mapped box directly (each value once); the arithmetic is k_moe_combine's
__global__ void k_moe_combine_wait(const BoxHead* b, const float* dn, const float* cres, const int* cpu, const float* w,
                                   const float* sd, const float* sg, float* out, int k, int ne) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (threadIdx.x == 0) {
        bool any = false;
        for (int s = 0; s < k; ++s) any |= cpu[t * k + s] != 0;
        if (any) {
            while (b->ack.v != b->door.v) {}
            __threadfence_system();
        }
    }
    __syncthreads();
    if (d >= ne) return;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        const int64_t j = (int64_t) t * k + s;
        const float src = cpu[j] ? __ldcv(cres + j * ne + d) : dn[j * ne + d];
        acc = __fadd_rn(acc, __fmul_rn(src, w[j]));
    }
    acc = __fadd_rn(acc, __fmul_rn(sd[(int64_t) t * ne + d], sg[t]));
    out[(int64_t) t * ne + d] = acc;
}

}  // namespace

void plan_jobs(const BoxHead* b, const void* mapped_plan, Plan* dev_plan, cudaStream_t s) {
    k_plan_jobs<<<16, 256, 0, s>>>(b, (const Plan*) mapped_plan, dev_plan);
    check("plan_jobs");
}
void moe_combine_wait(const BoxHead* b, const float* dn, const void* mapped_res, const int* cpu, const float* w,
                      const float* sd, const float* sg, float* out, int W, int k, int ne, cudaStream_t s) {
    k_moe_combine_wait<<<dim3(blocks(ne), W), 256, 0, s>>>(b, dn, (const float*) mapped_res, cpu, w, sd, sg, out, k, ne);
    check("moe_combine_wait");
}


void expert_ptrs(const int* ids, int n, const void* const* table, const void** pg, const void** pu, const void** pd,
                 int* cpu, cudaStream_t s) {
    k_expert_ptrs<<<1, 64, 0, s>>>(ids, n, table, pg, pu, pd, cpu);
    check("expert_ptrs");
}
void moe_combine(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd, const float* sg,
                 float* out, int W, int k, int ne, cudaStream_t s) {
    k_moe_combine<<<dim3(blocks(ne), W), 256, 0, s>>>(dn, cres, cpu, w, sd, sg, out, k, ne, 0);
    check("moe_combine");
}
// k_moe_combine (sg_logit) then e_hc_post on its rows: X[t][c][d] = res[t][c][d] + acc * (2 sigmoid(inj[t][c]))
__global__ void k_moe_combine_post(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd,
                                   const float* sg, int k, int ne, int hc, const float* res, const float* inj,
                                   int64_t is, float* X) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= ne) return;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        const int64_t j = (int64_t) t * k + s;
        const float src = cpu[j] ? cres[j * ne + d] : dn[j * ne + d];
        acc = __fadd_rn(acc, __fmul_rn(src, w[j]));
    }
    acc = __fadd_rn(acc, __fmul_rn(sd[(int64_t) t * ne + d], sigm_c(sg[t])));
    for (int c = 0; c < hc; ++c) {
        const int64_t i = ((int64_t) t * hc + c) * ne + d;
        X[i] = res[i] + acc * (2.0f * sigm_c(inj[t * is + c]));
    }
}
void moe_combine_post(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd,
                      const float* sg_logit, int W, int k, int ne, int hc, const float* res, const float* inj,
                      int64_t inj_stride, float* X, cudaStream_t s) {
    k_moe_combine_post<<<dim3(blocks(ne), W), 256, 0, s>>>(dn, cres, cpu, w, sd, sg_logit, k, ne, hc, res, inj,
                                                            inj_stride, X);
    check("moe_combine_post");
}
void moe_combine_logit(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd,
                       const float* sg_logit, float* out, int W, int k, int ne, cudaStream_t s) {
    k_moe_combine<<<dim3(blocks(ne), W), 256, 0, s>>>(dn, cres, cpu, w, sd, sg_logit, out, k, ne, 1);
    check("moe_combine");
}
// ---- sampling (temperature, top-k, top-p), one block per row. The random number of row r is a function of the seed
// and the row's position only, so the sampled stream is that of plain one-token-at-a-time sampling with the same
// numbers, whatever the window: with a greedy draft, "sample the target, accept while it equals the draft" is exact
// speculative sampling (accept d with probability p(d); on rejection the sample is p without d, renormalised).
constexpr int kSampleMaxK = 64;
__device__ __forceinline__ uint64_t mix64(uint64_t z) {   // splitmix64 finaliser
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// the K largest of v(0..m-1) (value desc, index asc) into tv/ti, by the block: each thread keeps its K largest, then K
// rounds of a block argmax over the threads' heads
template <typename G>
__device__ void block_topk(G get, int m, int K, float* tv, int* ti) {
    const int t = threadIdx.x;
    float lv[kSampleMaxK];
    int li[kSampleMaxK];
    int cnt = 0;
    for (int q = t; q < m; q += blockDim.x) {
        float v;
        int i;
        get(q, v, i);
        if (cnt == K && !(v > lv[K - 1] || (v == lv[K - 1] && i < li[K - 1]))) continue;
        int j = cnt < K ? cnt++ : K - 1;
        while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) { lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j; }
        lv[j] = v;
        li[j] = i;
    }
    __shared__ float wv[8];
    __shared__ int wi[8], wt[8], win_t;
    int head = 0;
    for (int k = 0; k < K; ++k) {
        float v = head < cnt ? lv[head] : -INFINITY;
        int i = head < cnt ? li[head] : 0x7fffffff, who = t;
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o), w2 = __shfl_xor_sync(0xffffffffu, who, o);
            if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; who = w2; }
        }
        if ((t & 31) == 0) { wv[t >> 5] = v; wi[t >> 5] = i; wt[t >> 5] = who; }
        __syncthreads();
        if (t == 0) {
            float bv = wv[0];
            int bi = wi[0], bt = wt[0];
            for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
                if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) { bv = wv[w]; bi = wi[w]; bt = wt[w]; }
            tv[k] = bv;
            ti[k] = bi;
            win_t = bt;
        }
        __syncthreads();
        if (t == win_t) ++head;
        __syncthreads();
    }
}
constexpr int kSampleParts = 32;
// stage 1: the K largest of each of kSampleParts slices of a row
__device__ __forceinline__ int sample_k(const SampleParams* sp) {
    const int k = sp->top_k;
    return k < 1 ? 1 : k > kSampleMaxK ? kSampleMaxK : k;
}
__global__ void __launch_bounds__(256) k_sample_part(const float* logits, int n, const SampleParams* sp, float* cv,
                                                     int* ci) {
    const int K = sample_k(sp);
    const int part = blockIdx.x, r = blockIdx.y;
    const float* x = logits + (int64_t) r * n;
    const int lo = (int) ((int64_t) n * part / kSampleParts), hi = (int) ((int64_t) n * (part + 1) / kSampleParts);
    __shared__ float tv[kSampleMaxK];
    __shared__ int ti[kSampleMaxK];
    block_topk([&](int q, float& v, int& i) { i = lo + q; v = x[i]; }, hi - lo, K, tv, ti);
    if (threadIdx.x < K) {
        const int64_t o = ((int64_t) r * kSampleParts + part) * K + threadIdx.x;
        cv[o] = tv[threadIdx.x];
        ci[o] = ti[threadIdx.x];
    }
}
// stage 2: the row's K largest from the candidates, then the draw
__global__ void __launch_bounds__(256) k_sample_fin(const float* cv, const int* ci, const int* pos,
                                                    const SampleParams* sp, int* out) {
    const int K = sample_k(sp);
    const float temp = sp->temp, top_p = sp->top_p, min_p = sp->min_p;
    const uint64_t seed = sp->seed;
    const int r = blockIdx.x;
    const float* v0 = cv + (int64_t) r * kSampleParts * K;
    const int* i0 = ci + (int64_t) r * kSampleParts * K;
    __shared__ float tv[kSampleMaxK];
    __shared__ int ti[kSampleMaxK];
    block_topk([&](int q, float& v, int& i) { v = v0[q]; i = i0[q]; }, kSampleParts * K, K, tv, ti);
    if (threadIdx.x != 0) return;
    // softmax of the K over temperature, top-p cut (smallest prefix with mass >= top_p), then the draw
    float p[kSampleMaxK], sum = 0.0f;
    for (int k = 0; k < K; ++k) { p[k] = expf((tv[k] - tv[0]) / temp); sum += p[k]; }
    int keep = K;
    if (top_p < 1.0f) {
        float c = 0.0f;
        for (int k = 0; k < K; ++k) {
            c += p[k] / sum;
            if (c >= top_p) { keep = k + 1; break; }
        }
    }
    if (min_p > 0.0f)   // p[0] is the largest
        for (int k = 1; k < keep; ++k)
            if (p[k] < min_p * p[0]) { keep = k; break; }
    float kept = 0.0f;
    for (int k = 0; k < keep; ++k) kept += p[k];
    const uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ull + (uint64_t) (pos ? pos[r] : r) + 1);
    const float u = (float) (h >> 40) * (1.0f / 16777216.0f) * kept;   // [0, kept)
    float c = 0.0f;
    int pick = keep - 1;
    for (int k = 0; k < keep; ++k) {
        c += p[k];
        if (u < c) { pick = k; break; }
    }
    out[r] = ti[pick];
}
constexpr int kSampleRows = 8;
__device__ float g_sample_cv[kSampleRows * kSampleParts * kSampleMaxK];
__device__ int g_sample_ci[kSampleRows * kSampleParts * kSampleMaxK];
void sample_rows(const float* logits, int R, int n, const int* pos, const SampleParams* sp, int* out, cudaStream_t s) {
    if (R > kSampleRows) throw std::runtime_error("sample_rows: too many rows");
    float* cv;
    int* ci;
    cudaGetSymbolAddress((void**) &cv, g_sample_cv);
    cudaGetSymbolAddress((void**) &ci, g_sample_ci);
    k_sample_part<<<dim3(kSampleParts, R), 256, 0, s>>>(logits, n, sp, cv, ci);
    k_sample_fin<<<R, 256, 0, s>>>(cv, ci, pos, sp, out);
    check("sample_rows");
}
void argmax_rows(const float* x, int R, int n, int* out, cudaStream_t s) {
    if (R > kArgRows) throw std::runtime_error("argmax_rows: too many rows");
    k_argmax_part<<<dim3(kArgParts, R), 256, 0, s>>>(x, n);
    k_argmax_fin<<<R, 32, 0, s>>>(out);
    check("argmax_rows");
}
void box_publish(BoxHead* b, const float* src_f, float* dst_f, int64_t nf, const int* src_i, int* dst_i, int ni,
                 const int* src_i2, int* dst_i2, int ni2, int W, const int* pos, cudaStream_t s) {
    k_box_publish<<<1, 256, 0, s>>>(b, src_f, dst_f, nf, src_i, dst_i, ni, src_i2, dst_i2, ni2, W, pos);
    check("box_publish");
}
void box_publish_toks(BoxHead* b, const int* toks, const int* pos, int back, int W, int* dst, cudaStream_t s) {
    k_box_publish_toks<<<1, 32, 0, s>>>(b, toks, pos, back, W, dst);
    check("box_publish_toks");
}
void box_spin_read(double* out4, bool reset) {
    unsigned long long h[4];
    cudaMemcpyFromSymbol(h, g_box_spin, sizeof h);
    for (int i = 0; i < 4; ++i) out4[i] = (double) h[i];
    if (reset) { const unsigned long long z[4] = {}; cudaMemcpyToSymbol(g_box_spin, z, sizeof z); }
}
void box_wait_copy(const BoxHead* b, const int* mask, const void* src, void* dst, size_t row_bytes, int rows,
                   cudaStream_t s, bool plan) {
    if (row_bytes % 16) throw std::runtime_error("box_wait_copy: rows must be a multiple of 16 bytes");
    const int64_t row16 = (int64_t) (row_bytes / 16);
    const unsigned bx = (unsigned) std::max<int64_t>(1, std::min<int64_t>(4, (row16 + 255) / 256));
    k_box_wait_copy<<<dim3(bx, rows), 256, 0, s>>>(b, mask, (const int4*) src, (int4*) dst, row16, plan ? 1 : 0);
    check("box_wait_copy");
}
__global__ void k_map_token(const int* idx, const int* vmap, int* tok) { tok[0] = vmap[idx[0]]; }
void map_token(const int* idx, const int* vmap, int* tok, cudaStream_t s) {
    k_map_token<<<1, 1, 0, s>>>(idx, vmap, tok);
    check("map_token");
}
void run_jobs(const Plan* plan, cudaStream_t s, int part) {
    // the streamed experts' copies (part 1) run alongside compute: few blocks pull PCIe at full rate
    static const int nb1 = std::getenv("RUBY_COPY_BLOCKS") ? std::atoi(std::getenv("RUBY_COPY_BLOCKS")) : 8;
    k_run_jobs<<<part == 1 ? nb1 : 16, 256, 0, s>>>(plan, part);
    check("run_jobs");
}
void round_begin(const int* win, int W, const int* pos, int* vpos, int* toks, cudaStream_t s) {
    k_round_begin<<<1, 32, 0, s>>>(win, W, pos, vpos, toks);
    check("round_begin");
}
void accept(const int* am, int* win, int W, int* toks, int* pos, int* p0, int* a_out, int* commit, int* dpos, int* mtok,
            int* mpos, int* ring, volatile int* ring_n, int ring_cap, int* gen, const int* eog, int n_eog,
            int* stop, cudaStream_t s) {
    k_accept<<<1, 1, 0, s>>>(am, win, W, toks, pos, p0, a_out, commit, dpos, mtok, mpos, ring, ring_n, ring_cap, gen, eog,
                             n_eog, stop);
    check("accept");
}
void chain_setup(const int* win, int t, const int* dpos, int* mtok, int* mpos, cudaStream_t s) {
    k_chain_setup<<<1, 1, 0, s>>>(win, t, dpos, mtok, mpos);
    check("chain_setup");
}
void select_row(const float* src, const int* idx, int off, int64_t n, float* dst, cudaStream_t s) {
    k_select_row<<<blocks(n), 256, 0, s>>>(src, idx, off, n, dst);
    check("select_row");
}

__global__ void k_pf_begin(const int* toks, const int* pos, int W, int* win) {
    if ((int) threadIdx.x < W) win[threadIdx.x] = toks[*pos + threadIdx.x];
}
__global__ void k_pf_end(int* pos, int W, int* commit) {
    *pos += W;
    *commit = W;
}
void pf_begin(const int* toks, const int* pos, int W, int* win, cudaStream_t s) {
    k_pf_begin<<<1, 32, 0, s>>>(toks, pos, W, win);
    check("pf_begin");
}
void pf_end(int* pos, int W, int* commit, cudaStream_t s) {
    k_pf_end<<<1, 1, 0, s>>>(pos, W, commit);
    check("pf_end");
}
void loop_ctl(const int* gen, const int* limit, const int* stop, const volatile int* abort, const int* pos, int pos_max,
              cudaGraphConditionalHandle h, cudaStream_t s) {
    k_loop_ctl<<<1, 1, 0, s>>>(gen, limit, stop, abort, pos, pos_max, h);
    check("loop_ctl");
}

// ---- white-box signals: each row's log-sum-exp, entropy and top kSigK. Stage 1: kSigParts slices of a row, one
// pass each (online max / exp-sum / exp-weighted sum, and every thread's top kSigK in registers), merged per warp
// then per block by warp argmax rounds (no block-wide syncs in the rounds); stage 2: one warp a row merges the slices
constexpr int kSigParts = 64;
__device__ float g_sig_m[kSampleRows * kSigParts], g_sig_s[kSampleRows * kSigParts], g_sig_sx[kSampleRows * kSigParts];
__device__ float g_sig_cv[kSampleRows * kSigParts * kSigK];
__device__ int g_sig_ci[kSampleRows * kSigParts * kSigK];
__device__ __forceinline__ bool sig_better(float v, int i, float w, int j) { return v > w || (v == w && i < j); }
// a thread's sorted top kSigK (registers: constant indices only)
struct SigTop {
    float v[kSigK];
    int i[kSigK];
    __device__ void init() {
#pragma unroll
        for (int k = 0; k < kSigK; ++k) { v[k] = -INFINITY; i[k] = 0x7fffffff; }
    }
    __device__ void push(float x, int ix) {
        if (!sig_better(x, ix, v[kSigK - 1], i[kSigK - 1])) return;
        v[kSigK - 1] = x;
        i[kSigK - 1] = ix;
#pragma unroll
        for (int k = kSigK - 1; k > 0; --k)
            if (sig_better(v[k], i[k], v[k - 1], i[k - 1])) {
                const float tv = v[k]; v[k] = v[k - 1]; v[k - 1] = tv;
                const int ti = i[k]; i[k] = i[k - 1]; i[k - 1] = ti;
            }
    }
    __device__ void pop() {   // drop the head
#pragma unroll
        for (int k = 0; k < kSigK - 1; ++k) { v[k] = v[k + 1]; i[k] = i[k + 1]; }
        v[kSigK - 1] = -INFINITY;
        i[kSigK - 1] = 0x7fffffff;
    }
};
// the warp's top kSigK from its lanes' lists, in order, into ov/oi (lane 0 writes)
__device__ void sig_warp_merge(SigTop& t, float* ov, int* oi) {
    const int lane = threadIdx.x & 31;
    for (int k = 0; k < kSigK; ++k) {
        float v = t.v[0];
        int i = t.i[0], who = lane;
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o), w2 = __shfl_xor_sync(0xffffffffu, who, o);
            if (sig_better(v2, i2, v, i)) { v = v2; i = i2; who = w2; }
        }
        if (lane == 0) { ov[k] = v; oi[k] = i; }
        if (lane == who) t.pop();
    }
}
__global__ void __launch_bounds__(256) k_sig_part(const float* logits, int n) {
    const int part = blockIdx.x, r = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* x = logits + (int64_t) r * n;
    const int lo = (int) ((int64_t) n * part / kSigParts), hi = (int) ((int64_t) n * (part + 1) / kSigParts);
    float m = -INFINITY, sm = 0.0f, sx = 0.0f;   // online: sm = sum exp(v - m), sx = sum exp(v - m) v
    SigTop t;
    t.init();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) {
        const float v = x[q];
        t.push(v, q);
        if (!(v > -INFINITY)) continue;
        if (v > m) {
            const float c = __expf(m - v);
            sm = sm * c + 1.0f;
            sx = sx * c + v;
            m = v;
        } else {
            const float e = __expf(v - m);
            sm += e;
            sx += e * v;
        }
    }
    // the block's (m, sm, sx): per warp, then across warps
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, sm, o),
                    x2 = __shfl_xor_sync(0xffffffffu, sx, o);
        const float M = fmaxf(m, m2);
        const float c1 = m > -INFINITY ? __expf(m - M) : 0.0f, c2 = m2 > -INFINITY ? __expf(m2 - M) : 0.0f;
        sm = sm * c1 + s2 * c2;
        sx = sx * c1 + x2 * c2;
        m = M;
    }
    __shared__ float wm[8], ws[8], wx[8];
    __shared__ float cv[8 * kSigK];
    __shared__ int ci[8 * kSigK];
    if (lane == 0) { wm[warp] = m; ws[warp] = sm; wx[warp] = sx; }
    sig_warp_merge(t, cv + warp * kSigK, ci + warp * kSigK);
    __syncthreads();
    if (warp != 0) return;
    const int nw = (int) (blockDim.x >> 5);
    SigTop u;
    u.init();
    for (int q = lane; q < nw * kSigK; q += 32) u.push(cv[q], ci[q]);
    const int o = r * kSigParts + part;
    sig_warp_merge(u, g_sig_cv + (int64_t) o * kSigK, g_sig_ci + (int64_t) o * kSigK);
    if (lane == 0) {
        float M = -INFINITY;
        for (int w = 0; w < nw; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f, SX = 0.0f;
        for (int w = 0; w < nw; ++w)
            if (wm[w] > -INFINITY) { const float c = __expf(wm[w] - M); S += ws[w] * c; SX += wx[w] * c; }
        g_sig_m[o] = M;
        g_sig_s[o] = S;
        g_sig_sx[o] = SX;
    }
}
__global__ void __launch_bounds__(256) k_sig_fin(SigRow* out) {
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* v0 = g_sig_cv + (int64_t) r * kSigParts * kSigK;
    const int* i0 = g_sig_ci + (int64_t) r * kSigParts * kSigK;
    __shared__ float cv[8 * kSigK];
    __shared__ int ci[8 * kSigK];
    SigTop u;
    u.init();
    for (int q = threadIdx.x; q < kSigParts * kSigK; q += blockDim.x) u.push(v0[q], i0[q]);
    sig_warp_merge(u, cv + warp * kSigK, ci + warp * kSigK);
    __syncthreads();
    if (warp != 0) return;
    u.init();
    for (int q = lane; q < (int) (blockDim.x >> 5) * kSigK; q += 32) u.push(cv[q], ci[q]);
    __shared__ float tv[kSigK];
    __shared__ int ti[kSigK];
    sig_warp_merge(u, tv, ti);
    if (lane != 0) return;
    float M = -INFINITY;
    for (int p = 0; p < kSigParts; ++p) M = fmaxf(M, g_sig_m[r * kSigParts + p]);
    double S = 0.0, SX = 0.0;
    for (int p = 0; p < kSigParts; ++p) {
        const float pm = g_sig_m[r * kSigParts + p];
        if (pm == -INFINITY) continue;
        const double f = exp((double) pm - (double) M);
        S += f * g_sig_s[r * kSigParts + p];
        SX += f * g_sig_sx[r * kSigParts + p];
    }
    SigRow& o = out[r];
    const double lse = (double) M + log(S);
    o.lse = (float) lse;
    o.ent = (float) (lse - SX / S);
    for (int k = 0; k < kSigK; ++k) { o.ti[k] = ti[k]; o.tv[k] = tv[k]; }
}
void sig_stats(const float* logits, int R, int n, SigRow* out, cudaStream_t s) {
    if (R > kSampleRows) throw std::runtime_error("sig_stats: too many rows");
    k_sig_part<<<dim3(kSigParts, R), 256, 0, s>>>(logits, n);
    k_sig_fin<<<R, 256, 0, s>>>(out);
    check("sig_stats");
}
__global__ void k_sig_commit(const float* logits, int n, const SigRow* rows, const int* toks, const int* p0p, const int* ap,
                             int W, const volatile int* ring_n, int ring_cap, SigTok* ring, const int* ids, int L,
                             int stride, int kx, int nexp, unsigned* hist, SigState* st) {
    const int a = *ap, p0 = *p0p;
    __shared__ int rspan[8];
    if (threadIdx.x == 0) {
        int span = st->span;
        rspan[0] = st->last_span;   // row 0's input: the token committed before this window
        const int n0 = *ring_n - a;
        for (int t = 1; t <= a; ++t) {
            const int tok = toks[p0 + t], row = t - 1;
            const SigRow& R = rows[row];
            if (t < 8) rspan[t] = span;
            const int idx = n0 + t - 1;
            if (idx >= 0 && idx < ring_cap) {
                SigTok& g = ring[idx];
                g.tok = tok;
                g.lp = logits[(int64_t) row * n + tok] - R.lse;
                g.ent = R.ent;
                g.margin = R.tv[0] - R.tv[1];
                g.acc = t == 1 ? a - 1 : 0;
                g.rej = t == 1 ? W - a : 0;
                g.span = span;
                g.pad = 0;
                for (int k = 0; k < kSigK; ++k) { g.ti[k] = R.ti[k]; g.tlp[k] = R.tv[k] - R.lse; }
            }
            st->last_span = span;
            if (tok == st->think_end) span = 1;
        }
        st->span = span;
    }
    __syncthreads();
    const int total = a * L * kx;
    for (int q = threadIdx.x; q < total; q += blockDim.x) {
        const int r = q / (L * kx), l = (q / kx) % L, s = q % kx;
        const int e = ids[(int64_t) l * stride + r * kx + s];
        if (e >= 0 && e < nexp) atomicAdd(&hist[((int64_t) rspan[r] * L + l) * nexp + e], 1u);
    }
}
void sig_commit(const float* logits, int n, const SigRow* rows, const int* toks, const int* p0, const int* a, int W,
                const volatile int* ring_n, int ring_cap, SigTok* ring, const int* ids, int L, int stride, int kx,
                int nexp, unsigned* hist, SigState* st, cudaStream_t s) {
    k_sig_commit<<<1, 256, 0, s>>>(logits, n, rows, toks, p0, a, W, ring_n, ring_cap, ring, ids, L, stride, kx, nexp, hist, st);
    check("sig_commit");
}

__global__ void k_probe_commit(const float* src, int Lp, int row_stride, int ne, const int* ap, const volatile int* ring_n,
                               int cap, uint16_t* dst) {
    const int a = *ap, r = blockIdx.y, l = blockIdx.z;
    if (r >= a) return;
    const int idx = *ring_n - a - 1 + r;
    if (idx < 0 || idx >= cap) return;
    const float* x = src + ((int64_t) l * row_stride + r) * ne;
    uint4* y = (uint4*) (dst + ((int64_t) idx * Lp + l) * ne);   // (ne % 8 == 0: 16-byte stores)
    for (int i = threadIdx.x; i < ne / 8; i += blockDim.x) {
        const float4 p = ((const float4*) x)[2 * i], q = ((const float4*) x)[2 * i + 1];
        uint4 o;
        o.x = (uint32_t) __half_as_ushort(__float2half(p.x)) | (uint32_t) __half_as_ushort(__float2half(p.y)) << 16;
        o.y = (uint32_t) __half_as_ushort(__float2half(p.z)) | (uint32_t) __half_as_ushort(__float2half(p.w)) << 16;
        o.z = (uint32_t) __half_as_ushort(__float2half(q.x)) | (uint32_t) __half_as_ushort(__float2half(q.y)) << 16;
        o.w = (uint32_t) __half_as_ushort(__float2half(q.z)) | (uint32_t) __half_as_ushort(__float2half(q.w)) << 16;
        y[i] = o;
    }
}
void probe_commit(const float* src, int Lp, int row_stride, int ne, const int* a, const volatile int* ring_n, int cap,
                  uint16_t* dst, cudaStream_t s) {
    if (ne % 8) throw std::runtime_error("probe_commit: rows must be a multiple of 8 floats");
    k_probe_commit<<<dim3(1, row_stride, Lp), 256, 0, s>>>(src, Lp, row_stride, ne, a, ring_n, cap, dst);
    check("probe_commit");
}

}  // namespace ruby::k
