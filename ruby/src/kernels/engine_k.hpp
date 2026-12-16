// ruby.cpp engine kernels: the device-side glue of a decode round (expert pointers, MoE combine, argmax, accept and
// window bookkeeping) and the GPU <-> CPU handoff boxes in mapped pinned memory. Everything is graph-capturable:
// no host values that change between rounds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ruby::k {

// a handoff box's header in mapped pinned memory. The GPU publishes (payload, then door += 1), the CPU answers
// (payload, then ack = door). A publish first waits until the previous one was answered (the box is free).
struct alignas(128) HWord { volatile uint32_t v; uint32_t pad[31]; };
struct BoxHead {
    HWord door, ack;
    HWord plan;       // MoE boxes: the CPU's dispatch plan for the published handoff is written (plan = door)
    int32_t W, pos;   // the window size and its first position (set at publish)
    int32_t pad[30];
};

// a copy the GPU runs for the CPU's plan: expert bytes from pinned host memory (device-mapped) into VRAM
struct Job { const void* src; void* dst; uint64_t bytes; };
constexpr int kPlanSlots = 32;   // window tokens x experts used (4 x 8)
constexpr int kPlanJobs = 160;
// the CPU's dispatch plan for one layer-window: weights of every routed slot computed on the GPU (resident, or
// streamed this window by a job), the CPU slots, and the copies to run first (streamed experts, tier-swap landings)
struct Plan {
    int32_t njobs, pad[3];
    const void* pg[kPlanSlots];
    const void* pu[kPlanSlots];
    const void* pd[kPlanSlots];
    int32_t cpu[kPlanSlots];
    int32_t str[kPlanSlots];   // 1: the slot's expert is streamed this window (by the plan's first jobs)
    Job jobs[kPlanJobs];
};
static_assert(sizeof(Plan) % 16 == 0, "Plan is copied in 16-byte units");

// ptrs for n routed slots: table [n_expert][3] (gate, up, down device pointers, null = not resident);
// cpu[i] = 1 where the expert is not resident
void expert_ptrs(const int* ids, int n, const void* const* table, const void** pg, const void** pu, const void** pd,
                 int* cpu, cudaStream_t s);

// out[t] = sum_s (src * w[t][s]) + sd[t] * sg[t], in router order, each product and sum rounded (the reference's
// scale-then-add); src = cres[t][s] where cpu[t][s], else dn[t][s]. dn, cres [W][k][ne]
// moe_combine with the shared expert's gate given as its logit (the sigmoid applied inside)
// moe_combine_logit then hc_post_rows(res, out, inj, inj_stride, X): the residual X [W][hc][ne] directly
void moe_combine_post(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd,
                      const float* sg_logit, int W, int k, int ne, int hc, const float* res, const float* inj,
                      int64_t inj_stride, float* X, cudaStream_t s);
void moe_combine_logit(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd,
                       const float* sg_logit, float* out, int W, int k, int ne, cudaStream_t s);
void moe_combine(const float* dn, const float* cres, const int* cpu, const float* w, const float* sd, const float* sg,
                 float* out, int W, int k, int ne, cudaStream_t s);

// out[r] = argmax of row r (first index on ties), rows [R][n]
void argmax_rows(const float* x, int R, int n, int* out, cudaStream_t s);
// out[r] = a token sampled from row r: softmax(logits / temp) over the top_k (<= 64) largest, cut to the smallest
// prefix with mass >= top_p; the random number from (seed, pos[r]) only (pos null: r)
// the sampler's settings, read by the kernels from device memory (a captured graph keeps working when they change)
struct SampleParams {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int32_t top_k = 20;
    uint64_t seed = 1;
};
// top-k (<= 64) of the row, softmax over temperature, top-p cut, then min-p (keep p >= min_p * p_max), then the draw
void sample_rows(const float* logits, int R, int n, const int* pos, const SampleParams* sp, int* out, cudaStream_t s);

// publish: copy nf floats and ni ints (and ni2 ints) into the box payload, then ring. W and *pos go to the header.
void box_publish(BoxHead* b, const float* src_f, float* dst_f, int64_t nf, const int* src_i, int* dst_i, int ni,
                 const int* src_i2, int* dst_i2, int ni2, int W, const int* pos, cudaStream_t s);
// the PLE box: publishes toks[pos - back .. pos + W) (-1 before 0) and rings
void box_publish_toks(BoxHead* b, const int* toks, const int* pos, int back, int W, int* dst, cudaStream_t s);
// wait for the answer, then copy rows of row_bytes (a multiple of 16) from the mapped payload to device memory.
// mask (nullable): only rows with mask[r] wait and copy; with no such row the GPU does not wait at all.
// the box waits' device-side spin: ns plan, ns ack, spun waits plan, ack (reset: zeroed after)
void box_spin_read(double* out4, bool reset);
void box_wait_copy(const BoxHead* b, const int* mask, const void* src, void* dst, size_t row_bytes, int rows,
                   cudaStream_t s, bool plan = false);   // plan: wait for the plan word instead of the ack
// tok[0] = vmap[idx[0]] (the reduced draft head's winner back to a token id)
void map_token(const int* idx, const int* vmap, int* tok, cudaStream_t s);
// run plan->jobs (a device copy of the plan), 16 blocks reading mapped host memory
// part 0: all jobs; 1: the streamed experts (before the tier copies); 2: the tier copies
void run_jobs(const Plan* plan, cudaStream_t s, int part = 0);
// run_jobs with the plan wait folded in: waits for b's plan word, copies the mapped plan to dev_plan, runs its jobs
void plan_jobs(const BoxHead* b, const void* mapped_plan, Plan* dev_plan, cudaStream_t s);
// moe_combine with the result wait folded in: CPU slots read from the mapped box (after b's ack)
void moe_combine_wait(const BoxHead* b, const float* dn, const void* mapped_res, const int* cpu, const float* w,
                      const float* sd, const float* sg, float* out, int W, int k, int ne, cudaStream_t s);

// round start: vpos[t] = *pos + t, toks[*pos + t] = win[t]
void round_begin(const int* win, int W, const int* pos, int* vpos, int* toks, cudaStream_t s);
// accept the verify argmaxes am[W] against the window win[W] (win[0] is the known token): a = 1 + the matching
// drafts; nc = am[a-1]. Writes commit = a, a_out = a, p0 = *pos, *pos += a, dpos = *pos (the new window's start),
// toks[p0 + a] = nc, win[0] = nc; the MTP catch-up rows mtok[r-1] = toks[p0 + r], mpos[r-1] = p0 + r (r = 1..W);
// appends the a new tokens (win[1..a-1], nc) to ring (mapped host ints; *ring_n counts them) and adds a to *gen.
void accept(const int* am, int* win, int W, int* toks, int* pos, int* p0, int* a_out, int* commit, int* dpos, int* mtok,
            int* mpos, int* ring, volatile int* ring_n, int ring_cap, int* gen, const int* eog, int n_eog,
            int* stop, cudaStream_t s);
// chained draft t (>= 1): mtok[0] = win[t - 1]... the token drafted last; mpos[0] = *dpos + t - 1
void chain_setup(const int* win, int t, const int* dpos, int* mtok, int* mpos, cudaStream_t s);
// dst[0..n) = src[(*idx + off) * n ..)
void select_row(const float* src, const int* idx, int off, int64_t n, float* dst, cudaStream_t s);
// the WHILE loop's condition: go on while *gen < *limit
// the WHILE loop runs on while gen < limit, no end-of-generation token, no host abort and pos < pos_max
// prefill passes in a graph: win[0..W) = toks[*pos ..]; after the pass *pos += W, *commit = W
void pf_begin(const int* toks, const int* pos, int W, int* win, cudaStream_t s);
void pf_end(int* pos, int W, int* commit, cudaStream_t s);
void loop_ctl(const int* gen, const int* limit, const int* stop, const volatile int* abort, const int* pos, int pos_max,
              cudaGraphConditionalHandle h, cudaStream_t s);

// ---- white-box signals (only with EngineOptions::signals)
constexpr int kSigK = 20;   // top logprobs kept per position
// a verify row's distribution (raw logits, temperature 1): log-sum-exp, entropy, the top kSigK logits
struct SigRow {
    float lse, ent;
    int32_t ti[kSigK];
    float tv[kSigK];
};
// one generated token's signals (the mapped ring beside the token ring, same index)
struct SigTok {
    int32_t tok;
    float lp, ent, margin;      // logprob of the token, entropy, top-1 minus top-2 logprob
    int32_t acc, rej;           // on a window's first token: its drafts accepted / rejected (else 0)
    int32_t span, pad;          // 0 thinking, 1 answer
    int32_t ti[kSigK];
    float tlp[kSigK];
};
// the span state: span of the next committed token, of the last one, the </think> token
struct SigState {
    int32_t span, last_span, think_end, pad;
};
// stats of R rows of logits [R][n] into out[R]
void sig_stats(const float* logits, int R, int n, SigRow* out, cudaStream_t s);
// after accept: the window's committed tokens toks[p0+1 .. p0+a] into ring[ring_n - a ..], and the routing of rows
// 0..a-1 (ids [L][stride] with [R][kx] each) into hist [2][L][nexp] by span
void sig_commit(const float* logits, int n, const SigRow* rows, const int* toks, const int* p0, const int* a, int W,
                const volatile int* ring_n, int ring_cap, SigTok* ring, const int* ids, int L, int stride, int kx,
                int nexp, unsigned* hist, SigState* st, cudaStream_t s);
// white-box probe readout: after accept, rows 0..a-1 of src [Lp][row_stride][ne] (the chosen layers' inputs) as
// fp16 into dst [cap][Lp][ne] at ring_n - a - 1 + r (row r ran generated token ring_n - a - 1 + r)
void probe_commit(const float* src, int Lp, int row_stride, int ne, const int* a, const volatile int* ring_n, int cap,
                  uint16_t* dst, cudaStream_t s);

}  // namespace ruby::k
