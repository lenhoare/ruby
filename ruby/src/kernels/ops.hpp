// ruby.cpp reference building blocks (milestone 2: correct first). All fp32, device pointers, one token at a time.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>

namespace ruby::k {

// y[r][i] = x[r][i] / sqrt(mean_i x[r]^2 + eps) * w[i or r*n+i] * post_scale; w may be null
void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, bool w_per_row, float post_scale,
              cudaStream_t s);

enum class Act { Silu, Sigmoid, Softplus };
void act(Act a, const float* x, float* y, int64_t n, cudaStream_t s);
// y[i] = a[i] * b[i % nb] * scale
void mul(const float* a, const float* b, float* y, int64_t n, int64_t nb, float scale, cudaStream_t s);
// y[i] = a[i] + b[i % nb]
void add(const float* a, const float* b, float* y, int64_t n, int64_t nb, cudaStream_t s);
// y[i] = x[i] * scale
void scale(const float* x, float* y, float sc, int64_t n, cudaStream_t s);
// y[i] = silu(g[i]) * u[i]
void swiglu(const float* g, const float* u, float* y, int64_t n, cudaStream_t s);

// hyper-connections: mixed[d] = (1/hc) sum_c xn[c][d] * sigmoid(gate[c][d])
void hc_pre(const float* xn, const float* gate, float* mixed, int n_embd, int hc, cudaStream_t s);
// out[c][d] = res[c][d] + bo[d] * 2 sigmoid(inject[c])
void hc_post(const float* res, const float* bo, const float* inject, float* out, int n_embd, int hc, cudaStream_t s);

// causal depthwise conv, one step: y[c] = sum_j<K-1 state[c][j] w[c][j] + x[c] w[c][K-1]; then the state shifts in x.
// state [C][K-1] oldest first, w [C][K]
void conv_step(float* state, const float* x, const float* w, float* y, int C, int K, cudaStream_t s);

// gated delta net, one token. S: H heads of D x D, stored M[j][i] = S[i][j] (ggml's layout). v head h reads q/k head
// h % Hk. Per head: S *= exp(g); delta = (v - S^T k) beta; S += k delta^T; out = S^T q / sqrt(D)
void gdn_step(float* S, const float* q, const float* k, const float* v, const float* g, const float* beta, float* out,
              int H, int Hk, int D, cudaStream_t s);

// PLE dilated causal conv over a history of the last (K-1)*dil inputs, one step:
// y[c] = sum_k w[c][k] * x_{t-(K-1-k)*dil}[c]; hist [(K-1)*dil][C] oldest first, then shifted to take x
void dconv_step(float* hist, const float* x, const float* w, float* y, int C, int K, int dil, cudaStream_t s);

// router softmax + top-k on the device (n = n_expert, a power of two <= 1024): ids[k] most probable first (ties: lower
// index), wts[k] = p / sum of the k p (double sums, fixed order). The reference and the engine both use it.
void router_topk(const float* logits, int n, int k, int* ids, float* wts, cudaStream_t s);
// rows routers at once (logits [rows][n], ids/wts [rows][k]): the same values as router_topk per row
void router_topk_rows(const float* logits, int n, int k, int* ids, float* wts, int rows, cudaStream_t s);
// router_topk_rows that also hands the MoE input to the CPU: waits for box b to be free, writes each row's x [ne] to
// dx and its ids to dids, and the last row to finish (counter: a zeroed device word, left zeroed) rings the door
// with W = rows and pos = *pos
struct BoxHead;
void router_topk_publish(const float* logits, int n, int k, int* ids, float* wts, int rows, BoxHead* b, const float* x,
                         float* dx, int ne, int* dids, unsigned* counter, const int* pos, cudaStream_t s);
// variants for tests: 0 the serial reference kernel, 1 the warp kernel (same values, the default), 2 float32 sums
void router_topk_v(const float* logits, int n, int k, int* ids, float* wts, cudaStream_t s, int variant);
// y = x * *sc (a device scalar)
void scale_dev(const float* x, float* y, const float* sc, int64_t n, cudaStream_t s);
// PLE gate: per stream c < hc, s = <kn_c, qn_c> / sqrt(ne), gv_c = val * sigmoid(sign(s) sqrt(max(|s|, 1e-6)))
void ple_gate(const float* kn, const float* qn, const float* val, float* gv, int ne, int hc, cudaStream_t s);

// verify windows (W <= 8 tokens) with deferred commit: each first applies the previous window's first *n_commit
// logged updates to the committed state, then runs the W tokens without changing it and logs them (log: [8][...]).
// Same per-token arithmetic as conv_step / dconv_step / gdn_step: bit-identical outputs.
// conv_window reading rows of x with stride xs, its outputs through SiLU (k_act's)
void conv_window_silu(float* state, float* log, const int* n_commit, const float* x, int64_t xs, const float* w,
                      float* y, int C, int K, int W, cudaStream_t s);
// y = rms_norm(x) * w * sigmoid(z) per row of n (rows r = t * Hv + h; z row t at z + t * zs, head h at + h * n)
void gated_norm(const float* x, const float* w, const float* z, int64_t zs, int Hv, float* y, int n, int rows, float eps,
                cudaStream_t s, void* yq = nullptr);
// The producers below can also write their output's Q8_1 block image (yq, q8_1_blocks_bytes(n) bytes; null = none),
// byte-identical to act_q8_1_blocks of the output, so the matvec that reads it needs no quantize launch.
// y = a * sigmoid(g) (act Sigmoid then mul .., 1.0f)
void sigmoid_mul(const float* a, const float* g, float* y, int64_t n, cudaStream_t s, void* yq = nullptr);
// swiglu with the image
void swiglu_q81(const float* g, const float* u, float* y, int64_t n, void* yq, cudaStream_t s);
void q81_put_test(const float* x, void* yq, int64_t n, cudaStream_t s);
void conv_window(float* state, float* log, const int* n_commit, const float* x, const float* w, float* y, int C, int K,
                 int W, cudaStream_t s);   // x, y [W][C]; K <= 4
void dconv_window(float* hist, float* log, const int* n_commit, const float* x, const float* w, float* y, int C, int K,
                  int dil, int W, cudaStream_t s);
// q, k [W][Hk][D]; v token t at v + t * v_stride; g, beta [W][H]; out [W][H][D]; logk, logd [8][H][D], logg [8][H]
// gdn_window with its inputs made inside: q, k of window step t = rms_norm(cs[t * cd + (0 | kd) ..], eps) * qsc per
// head, v = cs[t * cd + 2 kd ..]; beta, log decay from ba [W][2 H] (gdn_gate_rows). D = 128.
void gdn_window_fused(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* cs, int64_t cd,
                      int kd, const float* ba, const float* dt_bias, const float* a, float* out, int H, int Hk, int D,
                      int W, float eps, float qsc, cudaStream_t s, bool fast = false);
void gdn_window(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* q, const float* k,
                const float* v, int v_stride, const float* g, const float* beta, float* out, int H, int Hk, int D, int W,
                cudaStream_t s);

// device-position variants (graph-capturable): the position is *pos (one int in device memory)
void rope_neox_dev(float* x, int rows, int D, int n_rot, const int* pos, float base, cudaStream_t s);
// attention over T = *pos + 1 cached positions; T_max sizes the shared memory
void attention_dev(const float* q, const float* K, const float* V, float* out, const int* pos, int T_max, int H, int Hkv,
                   int D, float scale, cudaStream_t s, int flags = 0);
// cache[*pos][0..row) = x (rounded to fp16 when f16: the KV cache's precision)
void kv_store(const float* x, float* cache, const int* pos, int64_t row, bool f16, cudaStream_t s);
// dst[r * dst_stride + i] = src[r * src_stride + i], i < n, r < rows (a copy kernel: no memcpy node in graphs)
void copy_rows(const float* src, int64_t src_stride, float* dst, int64_t dst_stride, int64_t n, int rows, cudaStream_t s);

// NEOX rotary embedding on the first n_rot dims of each of `rows` heads of size D (in place):
// theta_i = pos * base^(-2i/n_rot), pairs (x[i], x[i + n_rot/2]). IMRoPE with every section at the same text position.
void rope_neox(float* x, int rows, int D, int n_rot, int pos, float base, cudaStream_t s);
// y = x rounded to fp16 and back (the KV cache's precision)
void round_f16(const float* x, float* y, int64_t n, cudaStream_t s);
// causal attention for one query token over T cached positions: out[h] = softmax(q_h . K_t * scale) V_t, kv head
// h / (H / Hkv). q [H][D], K/V [T][Hkv][D]
// flags: 1 = q rounded to fp16 for K.q, 2 = the normalised weights rounded to fp16 for V.p (llama.cpp's non-flash
// path does both: its f16-K/V mat-vecs take f16 activations). probs (optional) gets the weights [H][T].

// ---- QSA (the model's sparse attention past the indexer budget), llama.cpp's k-pool indexer:
// pools are blocks of kpool cells in sequence order; a token at p sees the complete pools (end <= p), scored by
// sum_h relu(q_h . k_pool) / sqrt(D) with q the indexer query (rms-normed, rotated to p) and k_pool the mean of the
// pool's raw indexer keys (rms-normed, rotated to its first member); it attends to the cells of the top `top` pools
// plus its own incomplete tail. With nv = (p + 1) / kpool <= top every pool is kept (dense attention).
struct QsaSel {
    const uint8_t* sel = nullptr;   // [R][stride] 1 = pool kept (rows with nv > top)
    int stride = 0, kpool = 0, top = 0;
    // gather mode: qsa_select_rows also lists, per row and in order, the pools the row attends to (list + r * lcap,
    // ucnt[r] of them); attention then reads only those cells
    int* list = nullptr;
    int* ucnt = nullptr;
    int lcap = 0;
};
inline int qsa_list_cap(int top, int stride) { return std::min(stride, top + 1) + 8; }   // pools per row
// R window rows at positions pos[r]: store the raw keys kraw [R][D] into kraw_cache [pos][D]; for each row that
// completes a pool, its pooled key into pool_cache [pool][D]; the queries q [R][Hi][D] normed and rotated in place;
// the scores of the visible pools and the selection (rows with nv <= top: nothing, every pool is kept).
// tmp [R][D], ipos [R], score [R][stride] scratch.
void qsa_select_rows(const float* kraw, float* q, float* kraw_cache, float* pool_cache, const float* k_norm_w,
                     const float* q_norm_w, const int* pos, int R, int Hi, int D, int n_rot, float base, float eps,
                     float* tmp, int* ipos, float* score, const QsaSel& qs, cudaStream_t s, bool tc = false);
void attention(const float* q, const float* K, const float* V, float* out, int T, int H, int Hkv, int D, float scale,
               cudaStream_t s, int flags = 0, float* probs = nullptr, const QsaSel& qsel = {});


// ---- the engine's row-batched forms (R window rows in one launch; same per-element arithmetic as the single-row
// kernels, which the Forward reference keeps): row r of x at x + r * xs, etc.
void rms_norm_rows(const float* x, int64_t xs, const float* w, int w_period, float* y, int64_t ys, int n, int rows, int R,
                   float eps, float post_scale, cudaStream_t s, void* yq = nullptr);   // w_period > 0: weight row (row % w_period); 0: one row
void act_rows(Act a, const float* x, int64_t xs, float* y, int64_t ys, int64_t n, int R, cudaStream_t s);
// hc_post_rows, then rms_norm_rows of its R * hc rows with weight row (row % hc) into xn (+ its Q8_1 image yq)
void hc_post_norm_rows(const float* res, const float* bo, const float* inject, int64_t inj_stride, float* out,
                       const float* w, float* xn, void* yq, int n_embd, int hc, int R, float eps, cudaStream_t s);
// kq: also the Q8_K integer image of mixed (int8 values [R * n_embd], then the block scales), as act_q8_K_int's
void hc_pre_rows(const float* xn, const float* gate, float* mixed, int n_embd, int hc, int R, cudaStream_t s, void* yq = nullptr,
                 int8_t* kq = nullptr);
void hc_post_rows(const float* res, const float* bo, const float* inject, int64_t inj_stride, float* out, int n_embd, int hc,
                  int R, cudaStream_t s);
void rope_neox_rows(float* x, int64_t xs, int rows, int D, int n_rot, const int* pos, float base, int R, cudaStream_t s);
void kv_store_rows(const float* x, float* cache, const int* pos, int64_t row, bool f16, int R, cudaStream_t s);
void attention_rows(const float* q, const float* K, const float* V, float* out, const int* pos, int T_max, int H, int Hkv,
                    int D, float scale, int R, cudaStream_t s, int flags, const QsaSel& qsel = {});
// the fp16 cache (uint16_t = __half bits): the same values as the fp32 cache of fp16-rounded rows, half the bytes
void kv_store_rows_h(const float* x, uint16_t* cache, const int* pos, int64_t row, int R, cudaStream_t s);
// wide prefill: rows' attention on tensor cores (head size 256, H = 8 Hkv; not bit-identical to attention_rows_h)
void attention_prefill_h(const float* q, const uint16_t* K, const uint16_t* V, float* out, const int* pos, int H, int Hkv,
                         int D, float scale, int R, cudaStream_t s, const QsaSel& qsel = {});
void attention_rows_h(const float* q, const uint16_t* K, const uint16_t* V, float* out, const int* pos, int T_max, int H,
                      int Hkv, int D, float scale, int R, cudaStream_t s, int flags, const QsaSel& qsel = {});
void ple_gate_rows(const float* kn, const float* qn, const float* val, float* gv, int ne, int hc, int R, cudaStream_t s);
void scale_silu_rows(float* li, int64_t nr, float* lo, int64_t lr, float sc, int R, cudaStream_t s, void* yq = nullptr);
void gdn_gate_rows(const float* ba, const float* dt_bias, const float* a, float* bw, float* gw, int Hv, int R, cudaStream_t s);

// wide prefill: R tokens in groups of G, each exactly its window kernel (conv_window_silu, dconv_window,
// gdn_window_fused) with the commits between them; left committed to the last group's start with it logged
void conv_chunk_silu(float* state, float* log, const int* n_commit, const float* x, int64_t xs, const float* w,
                     float* y, int C, int K, int R, int G, cudaStream_t s);
void dconv_chunk(float* hist, float* log, const int* n_commit, const float* x, const float* w, float* y, int C, int K,
                 int dil, int R, int G, cudaStream_t s);
// wide prefill on the chunkwise (WY) form: gdn_chunk_fused's state and log contract, not bit-identical to it
size_t gdn_chunked_scratch(int R, int H, int Hk, int D);
void gdn_chunked(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* cs, int64_t cd, int kd,
                 const float* ba, const float* dt_bias, const float* a, float* out, int H, int Hk, int D, int R, int G,
                 float eps, float qsc, void* scratch, cudaStream_t s);
void gdn_chunk_fused(float* S, float* logk, float* logd, float* logg, const int* n_commit, const float* cs, int64_t cd,
                     int kd, const float* ba, const float* dt_bias, const float* a, float* out, int H, int Hk, int D,
                     int R, int G, float eps, float qsc, cudaStream_t s);
}  // namespace ruby::k
