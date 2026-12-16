// ruby.cpp reference forward pass (see forward.hpp). The blocks are the ones ruby-check verified against llama.cpp,
// chained: each block's input is ruby's own previous output.
#include "forward.hpp"

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "kernels/mmv.hpp"
#include "kernels/mmvq.hpp"
#include "kernels/mmvk.hpp"
#include "cpu/cpu_experts.hpp"
#include "kernels/ops.hpp"

namespace ruby {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("forward: ") + what + ": " + cudaGetErrorString(e));
}

size_t row_bytes(const GTensor& t) {
    const auto sz = gtype_size(t.type);
    return (size_t) (t.ne[0] / sz.block_elems) * sz.block_bytes;
}

// device bump allocator, reset at every step
struct Arena {
    char* base = nullptr;
    size_t cap = 0, at = 0;
    void init(size_t bytes) { ck(cudaMalloc(&base, bytes), "arena"); cap = bytes; }
    ~Arena() { if (base) cudaFree(base); }
    float* f(int64_t n) {
        const size_t b = ((size_t) n * 4 + 255) & ~(size_t) 255;
        if (at + b > cap) throw std::runtime_error("forward: step arena exhausted");
        float* p = (float*) (base + at);
        at += b;
        return p;
    }
    void* raw(size_t bytes) { return f((int64_t) (bytes + 3) / 4); }
};

float* dev_zeros(int64_t n) {
    float* p;
    ck(cudaMalloc(&p, n * 4), "state");
    ck(cudaMemset(p, 0, n * 4), "state");
    return p;
}

}  // namespace

struct Forward::Impl {
    const Model& m;
    const HParams& hp;
    Numerics num;
    int max_ctx;
    Arena A;
    float* last_gate = nullptr;   // the last hc_mix's raw gate [hc * n_embd] (probes)
    std::vector<void*> owned;
    std::map<const void*, const float*> fcache;   // small weights as floats
    std::map<int, float*> gdn_S, gdn_conv, kv_K, kv_V;
    std::map<int, float*> qsa_KR, qsa_KP;   // QSA layers (see the engine)
    int qsa_kp = 0, *d_qpos = nullptr;
    uint8_t* qsa_sel = nullptr;
    int *qsa_list = nullptr, *qsa_ucnt = nullptr;   // gather mode (the engine's attention, Llama numerics)
    float* qsa_score = nullptr;
    float* ple_hist = nullptr;
    float* X = nullptr;        // the wide residual [hc][n_embd]
    float* logits = nullptr;
    float* h_last = nullptr;   // the trunk residual after the last layer [hc][n_embd]
    float* h_win = nullptr;       // verify: the trunk residual of each window token [kWmax][hc][n_embd]
    float* logits_win = nullptr;  // verify: [kWmax][n_vocab]
    bool windowed = false;        // a verify ran: step() would see stale state
    float* mtp_h = nullptr;    // the MTP head's output residual
    float* mtp_logits = nullptr;
    float* xq = nullptr;       // activation image
    std::vector<int32_t> toks;
    std::unique_ptr<cpu::ExpertPool> pool;   // the CPU expert path (null: stage misses to the GPU)
    bool cpu_all = false;
    const std::vector<std::vector<std::vector<int>>>* force = nullptr;
    int cur_t = -1;
    const bool topk_cmp = std::getenv("RUBY_TOPK_CMP") != nullptr;
    struct TkCmp { long calls = 0, warp_vs_serial = 0, f32_set = 0, f32_order = 0; double f32_wrel = 0; } tk;
    void* stage_buf = nullptr;
    size_t stage_cap = 0;

    Impl(const Model& m_, Numerics n, int mc) : m(m_), hp(m_.hp()), num(n), max_ctx(mc) {}
    ~Impl() {
        for (void* p : owned) cudaFree(p);
        if (stage_buf) cudaFree(stage_buf);
        if (topk_cmp)
            std::fprintf(stderr, "router top-k on real logits: %ld calls; warp vs serial differ %ld; float32: %ld other expert sets, "
                         "%ld same set in another order, max weight rel diff %.2e\n", tk.calls, tk.warp_vs_serial, tk.f32_set,
                         tk.f32_order, tk.f32_wrel);
    }
    float* keep(int64_t n) { float* p = dev_zeros(n); owned.push_back(p); return p; }

    const float* f(const W& w) {
        auto it = fcache.find(w.dev);
        if (it != fcache.end()) return it->second;
        const float* r;
        if (w.type() == GType::F32) r = (const float*) w.dev;
        else {
            float* p = keep(w.t->nelem());
            k::dequant((int) w.type(), w.dev, 1, w.t->nelem(), w.t->nbytes, p, 0);
            r = p;
        }
        fcache[w.dev] = r;
        return r;
    }

    // y = W x; cpu_side: llama.cpp ran it on its CPU (its experts), so the Q8_K image under Numerics::Llama
    void mv(const GTensor& t, const void* wd, int64_t nrows, const float* x, float* y, bool cpu_side = false) {
        const int type = (int) t.type;
        const int64_t nc = t.ne[0];
        const float* xin = x;
        if (num == Numerics::Float) {
        } else if (cpu_side && num == Numerics::Llama) {
            if (k::mmvk_supported(type)) {   // ggml's Q8_K superblock integers, as llama.cpp's CPU experts
                int8_t* q = (int8_t*) xq;   // nc int8 values, then nc / 256 scales: fits in the float buffer
                k::act_q8_K_int(x, q, (float*) (q + nc), nc, 0);
                k::mmvk(type, wd, nrows, nc, row_bytes(t), q, (const float*) (q + nc), y, 0);
                return;
            }
            if (k::cpu_uses_q8_K(type)) { k::act_q8_K(x, xq, nc, 0); xin = xq; }
        } else if (k::mmvq_supported(type)) {   // llama.cpp's mmvq itself: int8 blocks, bit-identical per column
            void* qb = A.raw(k::q8_1_blocks_bytes(nc));
            k::act_q8_1_blocks(x, qb, nc, 0);
            k::mmvq(type, wd, nrows, nc, row_bytes(t), qb, y, 1, 0);
            return;
        } else if (k::uses_q8_1(type)) {
            k::act_q8_1(x, xq, nc, 0);
            xin = xq;
        }
        k::mmv(type, wd, nrows, nc, row_bytes(t), xin, y, 1, 0);
    }
    void mv(const W& w, const float* x, float* y) { mv(*w.t, w.dev, w.t->nrows(), x, y); }

    // hyper-connection mixer: mixed [n_embd]; inject [hc] when wanted
    float* hc_mix(const float* Xin, const W& wn, const W& wdown, const W& wup, float** inject) {
        const int ne = hp.n_embd, hc = hp.hc;
        float* xn = A.f((int64_t) ne * hc);
        k::rms_norm(Xin, f(wn), xn, ne, hc, hp.eps, true, 1.0f, 0);
        float* lo_inj = A.f(wdown.t->nrows());
        mv(wdown, xn, lo_inj);
        k::scale(lo_inj, lo_inj, 1.0f / hc, wdown.t->nrows(), 0);
        if (inject) *inject = lo_inj + hp.hc_lr;
        float* lo = A.f(hp.hc_lr);
        k::act(k::Act::Silu, lo_inj, lo, hp.hc_lr, 0);
        float* gate = A.f((int64_t) ne * hc);
        mv(wup, lo, gate);
        float* mixed = A.f(ne);
        k::hc_pre(xn, gate, mixed, ne, hc, 0);
        last_gate = gate;
        return mixed;
    }

    float* gdn(int il, const float* x) {
        const Layer& L = m.layers()[il];
        const int kd = hp.key_dim(), vd = hp.value_dim(), cd = hp.conv_dim(), Hv = hp.ssm_v_heads, Hk = hp.ssm_k_heads,
                  Dh = hp.ssm_state;
        float* qkvz = A.f(L.qkv_gate.t->nrows());
        mv(L.qkv_gate, x, qkvz);
        float* ba = A.f(2 * Hv);
        mv(L.beta_alpha, x, ba);
        float *beta = A.f(Hv), *alpha = A.f(Hv), *sp = A.f(Hv), *gate = A.f(Hv);
        k::act(k::Act::Sigmoid, ba, beta, Hv, 0);
        k::add(ba + Hv, f(L.dt_bias), alpha, Hv, Hv, 0);
        k::act(k::Act::Softplus, alpha, sp, Hv, 0);
        k::mul(sp, f(L.a), gate, Hv, Hv, 1.0f, 0);
        float *conv = A.f(cd), *cs = A.f(cd);
        k::conv_step(gdn_conv[il], qkvz, f(L.conv1d), conv, cd, hp.ssm_conv, 0);
        k::act(k::Act::Silu, conv, cs, cd, 0);
        float *q = A.f(kd), *kk = A.f(kd);
        const float qs = 1.0f / std::sqrt((float) Dh);
        k::rms_norm(cs, nullptr, q, Dh, Hk, hp.eps / Dh, false, qs, 0);
        k::rms_norm(cs + kd, nullptr, kk, Dh, Hk, hp.eps / Dh, false, qs, 0);
        float* o = A.f(vd);
        k::gdn_step(gdn_S[il], q, kk, cs + 2 * kd, gate, beta, o, Hv, Hk, Dh, 0);
        float *zs = A.f(vd), *on = A.f(vd), *fin = A.f(vd);
        k::rms_norm(o, f(L.ssm_norm), on, Dh, Hv, hp.eps, false, 1.0f, 0);
        k::act(k::Act::Sigmoid, qkvz + cd, zs, vd, 0);
        k::mul(on, zs, fin, vd, vd, 1.0f, 0);
        float* out = A.f(hp.n_embd);
        mv(L.ssm_out, fin, out);
        return out;
    }

    float* attn(int il, const float* x, int pos) {
        const Layer& L = m.layers()[il];
        const int H = hp.n_head, Hkv = hp.n_head_kv, Dh = hp.head_dim;
        float* qf = A.f((int64_t) H * Dh * 2);
        mv(L.wq, x, qf);
        // [q | gate] per head -> q, gate
        float *q = A.f((int64_t) H * Dh), *g = A.f((int64_t) H * Dh);
        ck(cudaMemcpy2DAsync(q, Dh * 4, qf, 2 * Dh * 4, Dh * 4, H, cudaMemcpyDeviceToDevice, 0), "split q");
        ck(cudaMemcpy2DAsync(g, Dh * 4, qf + Dh, 2 * Dh * 4, Dh * 4, H, cudaMemcpyDeviceToDevice, 0), "split gate");
        float* qn = A.f((int64_t) H * Dh);
        k::rms_norm(q, f(L.q_norm), qn, Dh, H, hp.eps, false, 1.0f, 0);
        float *kr = A.f((int64_t) Hkv * Dh), *vr = A.f((int64_t) Hkv * Dh), *kn = A.f((int64_t) Hkv * Dh);
        mv(L.wk, x, kr);
        mv(L.wv, x, vr);
        k::rms_norm(kr, f(L.k_norm), kn, Dh, Hkv, hp.eps, false, 1.0f, 0);
        k::rope_neox(qn, H, Dh, hp.rope_dims, pos, hp.rope_base, 0);
        k::rope_neox(kn, Hkv, Dh, hp.rope_dims, pos, hp.rope_base, 0);
        const int64_t row = (int64_t) Hkv * Dh;
        if (num == Numerics::Float) {   // the reference keeps the cache in fp32
            ck(cudaMemcpyAsync(kv_K[il] + pos * row, kn, row * 4, cudaMemcpyDeviceToDevice, 0), "kv");
            ck(cudaMemcpyAsync(kv_V[il] + pos * row, vr, row * 4, cudaMemcpyDeviceToDevice, 0), "kv");
        } else {
            k::round_f16(kn, kv_K[il] + pos * row, row, 0);   // the fp16 cache llama.cpp keeps
            k::round_f16(vr, kv_V[il] + pos * row, row, 0);
        }
        float *o = A.f((int64_t) H * Dh), *gs = A.f((int64_t) H * Dh), *go = A.f((int64_t) H * Dh);
        k::QsaSel qs;
        if (qsa_KR.count(il)) {   // QSA: the indexer's selection (every pool while pos + 1 <= the budget)
            const int Di = hp.idx_dim, Hi = hp.idx_heads;
            float *kri = A.f(Di), *qi = A.f((int64_t) Hi * Di);
            mv(L.idx_k, x, kri);
            mv(L.idx_q, x, qi);
            ck(cudaMemcpyAsync(d_qpos, &pos, 4, cudaMemcpyHostToDevice, 0), "qsa pos");
            qs.kpool = qsa_kp;
            qs.top = hp.idx_top_k / qsa_kp;
            qs.stride = max_ctx / qsa_kp + 1;
            qs.sel = qsa_sel;
            static const bool gather = !std::getenv("RUBY_QSA_GATHER") || std::atoi(std::getenv("RUBY_QSA_GATHER")) != 0;
            if (gather && num == Numerics::Llama) {
                qs.list = qsa_list;
                qs.ucnt = qsa_ucnt;
                qs.lcap = k::qsa_list_cap(qs.top, qs.stride);
            }
            k::qsa_select_rows(kri, qi, qsa_KR[il], qsa_KP[il], f(L.idx_k_norm), f(L.idx_q_norm), d_qpos, 1, Hi, Di,
                               hp.rope_dims, hp.rope_base, hp.eps, A.f(Di), (int*) A.raw(4), qsa_score, qs, 0);
            ck(cudaStreamSynchronize(0), "qsa");   // (pos is a host variable copied asynchronously)
        }
        k::attention(qn, kv_K[il], kv_V[il], o, pos + 1, H, Hkv, Dh, 1.0f / std::sqrt((float) Dh), 0,
                     num == Numerics::Llama ? 8 : 0, nullptr, qs);
        k::act(k::Act::Sigmoid, g, gs, (int64_t) H * Dh, 0);
        k::mul(o, gs, go, (int64_t) H * Dh, (int64_t) H * Dh, 1.0f, 0);
        float* out = A.f(hp.n_embd);
        mv(L.wo, go, out);
        return out;
    }

    // MoE + shared expert on the FFN mixer's output
    float* moe(int il, const float* x, std::vector<int>& chosen, StepStats& st) {
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, nexp = hp.n_expert, kx = hp.n_expert_used, ff = hp.n_ff_exp;
        float* lg = A.f(nexp);
        mv(L.gate_inp, x, lg);
        // the router on the device (the engine runs the same kernel): ids most probable first, renormalised weights
        int* rid = (int*) A.raw((size_t) kx * 4);
        float* rw = A.f(kx);
        k::router_topk(lg, nexp, kx, rid, rw, 0);
        if (topk_cmp) {   // experiment: the serial kernel and the float32 kernel on the same logits
            int* ci = (int*) A.raw((size_t) 2 * kx * 4);
            float* cw = A.f(2 * kx);
            k::router_topk_v(lg, nexp, kx, ci, cw, 0, 0);
            k::router_topk_v(lg, nexp, kx, ci + kx, cw + kx, 0, 2);
            std::vector<int> h(3 * kx);
            std::vector<float> hw(3 * kx);
            ck(cudaMemcpy(h.data(), rid, kx * 4, cudaMemcpyDeviceToHost), "cmp");
            ck(cudaMemcpy(h.data() + kx, ci, 2 * kx * 4, cudaMemcpyDeviceToHost), "cmp");
            ck(cudaMemcpy(hw.data(), rw, kx * 4, cudaMemcpyDeviceToHost), "cmp");
            ck(cudaMemcpy(hw.data() + kx, cw, 2 * kx * 4, cudaMemcpyDeviceToHost), "cmp");
            ++tk.calls;
            tk.warp_vs_serial += std::memcmp(h.data(), h.data() + kx, kx * 4) || std::memcmp(hw.data(), hw.data() + kx, kx * 4);
            bool same_set = true;
            for (int a2 = 0; a2 < kx; ++a2) same_set &= std::find(h.begin() + 2 * kx, h.end(), h[kx + a2]) != h.end();
            tk.f32_set += !same_set;
            tk.f32_order += same_set && std::memcmp(h.data() + kx, h.data() + 2 * kx, kx * 4) != 0;
            double rel = 0;
            for (int a2 = 0; a2 < kx; ++a2) rel = std::max(rel, std::fabs((double) hw[2 * kx + a2] - hw[kx + a2]) / hw[kx + a2]);
            tk.f32_wrel = std::max(tk.f32_wrel, rel);
        }
        chosen.resize(kx);
        ck(cudaMemcpy(chosen.data(), rid, (size_t) kx * 4, cudaMemcpyDeviceToHost), "router ids");
        auto wdev = [&](int e) { return rw + (std::find(chosen.begin(), chosen.end(), e) - chosen.begin()); };
        const GTensor &tg = *L.gate_exps.t, &tu = *L.up_exps.t, &td = *L.down_exps.t;
        const size_t bg = tg.nbytes / nexp, bu = tu.nbytes / nexp, bd = td.nbytes / nexp;
        float *g = A.f(ff), *u = A.f(ff), *h = A.f(ff), *dn = A.f(ne), *acc = A.f(ne);
        ck(cudaMemsetAsync(acc, 0, ne * 4, 0), "moe acc");
        // the CPU path: the experts not resident in VRAM (all of them with cpu_all), llama.cpp's CPU arithmetic;
        // the float reference stages them to the GPU instead (the CPU kernels quantize activations by design)
        std::vector<int> cpu_ids;
        if (pool && num != Numerics::Float)
            for (int e : chosen)
                if (force && cur_t >= 0) {
                    const auto& f = (*force)[il][cur_t];
                    if (std::find(f.begin(), f.end(), e) != f.end()) cpu_ids.push_back(e);
                } else if (cpu_all || !m.expert_dev(il, e).gate) cpu_ids.push_back(e);
        float* cpu_out = nullptr;
        if (!cpu_ids.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> xh(ne), oh((size_t) cpu_ids.size() * ne);
            ck(cudaMemcpy(xh.data(), x, ne * 4, cudaMemcpyDeviceToHost), "cpu experts x");
            pool->ffn(cpu::ExpertMat::of(tg, L.gate_exps.host), cpu::ExpertMat::of(tu, L.up_exps.host),
                      cpu::ExpertMat::of(td, L.down_exps.host), xh.data(), cpu_ids.data(), (int) cpu_ids.size(), oh.data());
            cpu_out = A.f((int64_t) oh.size());
            ck(cudaMemcpy(cpu_out, oh.data(), oh.size() * 4, cudaMemcpyHostToDevice), "cpu experts out");
            st.cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        void* stage = nullptr;
        for (int e : chosen) {
            ++st.experts;
            const auto ci = std::find(cpu_ids.begin(), cpu_ids.end(), e);
            if (ci != cpu_ids.end()) {   // computed on the CPU: weight and add in router order, like the others
                ++st.cpu;
                float* dc = cpu_out + (ci - cpu_ids.begin()) * (int64_t) ne;
                k::scale_dev(dc, dc, wdev(e), ne, 0);
                k::add(acc, dc, acc, ne, ne, 0);
                continue;
            }
            Model::ExpertDev d = m.expert_dev(il, e);
            if (force) d = {};   // lockstep: another engine may have reused the arena's slots; stage the same bytes
            if (d.gate) ++st.resident;
            else {   // not resident: stage its bytes from the mapped file (the float reference's path)
                ++st.staged;
                if (!stage) {   // one persistent buffer (synced after each use), not the step arena
                    if (stage_cap < bg + bu + bd) {
                        if (stage_buf) cudaFree(stage_buf);
                        ck(cudaMalloc(&stage_buf, bg + bu + bd), "stage buffer");
                        stage_cap = bg + bu + bd;
                    }
                    stage = stage_buf;
                }
                char* s = (char*) stage;
                ck(cudaMemcpy(s, L.gate_exps.host + bg * e, bg, cudaMemcpyHostToDevice), "stage gate");
                ck(cudaMemcpy(s + bg, L.up_exps.host + bu * e, bu, cudaMemcpyHostToDevice), "stage up");
                ck(cudaMemcpy(s + bg + bu, L.down_exps.host + bd * e, bd, cudaMemcpyHostToDevice), "stage down");
                d = {s, s + bg, s + bg + bu};
            }
            mv(tg, d.gate, ff, x, g, true);
            mv(tu, d.up, ff, x, u, true);
            k::swiglu(g, u, h, ff, 0);
            mv(td, d.down, ne, h, dn, true);
            k::scale_dev(dn, dn, wdev(e), ne, 0);
            k::add(acc, dn, acc, ne, ne, 0);
            if (stage) ck(cudaStreamSynchronize(0), "stage reuse");   // the next staged expert overwrites it
        }
        // shared expert, gated
        const int fs = hp.n_ff_shexp;
        float *sg = A.f(fs), *su = A.f(fs), *sh = A.f(fs), *sd = A.f(ne), *sgl = A.f(1);
        mv(L.gate_shexp, x, sg);
        mv(L.up_shexp, x, su);
        k::swiglu(sg, su, sh, fs, 0);
        mv(L.down_shexp, sh, sd);
        mv(L.gate_inp_shexp, x, sgl);
        float* sgs = A.f(1);
        k::act(k::Act::Sigmoid, sgl, sgs, 1, 0);
        k::scale_dev(sd, sd, sgs, ne, 0);
        k::add(acc, sd, acc, ne, ne, 0);
        return acc;
    }

    // ---- verify window (deferred commit): the GDN block on W tokens x[t] -> out[t]
    static constexpr int kWmax = 8;
    int* d_commit = nullptr;   // device: how many of the last window's tokens were accepted
    std::map<int, float*> gdn_logk, gdn_logd, gdn_logg, conv_log;
    float* ple_log = nullptr;
    void gdn_window(int il, float* const* x, float** out, int W) {
        const Layer& L = m.layers()[il];
        const int kd = hp.key_dim(), vd = hp.value_dim(), cd = hp.conv_dim(), Hv = hp.ssm_v_heads, Hk = hp.ssm_k_heads,
                  Dh = hp.ssm_state;
        float *xin = A.f((int64_t) W * cd), *ba = A.f((int64_t) W * 2 * Hv);
        std::vector<float*> qkvz(W);
        for (int t = 0; t < W; ++t) {
            qkvz[t] = A.f(L.qkv_gate.t->nrows());
            mv(L.qkv_gate, x[t], qkvz[t]);
            mv(L.beta_alpha, x[t], ba + (int64_t) t * 2 * Hv);
            ck(cudaMemcpyAsync(xin + (int64_t) t * cd, qkvz[t], (size_t) cd * 4, cudaMemcpyDeviceToDevice, 0), "conv in");
        }
        float *conv = A.f((int64_t) W * cd), *cs = A.f((int64_t) W * cd);
        k::conv_window(gdn_conv[il], conv_log[il], d_commit, xin, f(L.conv1d), conv, cd, hp.ssm_conv, W, 0);
        k::act(k::Act::Silu, conv, cs, (int64_t) W * cd, 0);
        float* o = A.f((int64_t) W * vd);   // the engine's kernel: q/k norms and gates inside (gdn_step: the per-op form)
        k::gdn_window_fused(gdn_S[il], gdn_logk[il], gdn_logd[il], gdn_logg[il], d_commit, cs, cd, kd, ba, f(L.dt_bias),
                            f(L.a), o, Hv, Hk, Dh, W, hp.eps / Dh, 1.0f / std::sqrt((float) Dh), 0);
        for (int t = 0; t < W; ++t) {
            float *zs = A.f(vd), *on = A.f(vd), *fin = A.f(vd);
            k::rms_norm(o + (int64_t) t * vd, f(L.ssm_norm), on, Dh, Hv, hp.eps, false, 1.0f, 0);
            k::act(k::Act::Sigmoid, qkvz[t] + cd, zs, vd, 0);
            k::mul(on, zs, fin, vd, vd, 1.0f, 0);
            out[t] = A.f(hp.n_embd);
            mv(L.ssm_out, fin, out[t]);
        }
    }

    // PLE on W residuals at positions pos0 + t (toks already holds the window's tokens); X[t] replaced
    void ple_window(int il, float** X, int pos0, int W) {
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, hc = hp.hc, hd = ne * hc;
        const GTensor& pt = *m.ple_table().t;
        const size_t prb = row_bytes(pt);
        float *nrm = A.f((int64_t) W * hd), *conv = A.f((int64_t) W * hd);
        std::vector<float*> gvb(W);
        for (int t = 0; t < W; ++t) {
            const auto rows = ple_rows(pos0 + t);
            char* st = (char*) A.raw(prb * rows.size());
            for (size_t h = 0; h < rows.size(); ++h)
                ck(cudaMemcpy(st + h * prb, m.ple_table().host + prb * (size_t) rows[h], prb, cudaMemcpyHostToDevice), "ple rows");
            float* emb = A.f((int64_t) rows.size() * pt.ne[0]);
            k::dequant((int) pt.type, st, (int64_t) rows.size(), pt.ne[0], prb, emb, 0);
            float *key = A.f(hd), *val = A.f(ne), *kn = A.f(hd), *qn = A.f(hd);
            mv(L.ple_key, emb, key);
            mv(L.ple_value, emb, val);
            k::rms_norm(key, f(L.ple_norm_key), kn, ne, hc, hp.eps, true, 1.0f, 0);
            k::rms_norm(X[t], f(L.ple_norm_query), qn, ne, hc, hp.eps, true, 1.0f, 0);
            gvb[t] = A.f(hd);
            k::ple_gate(kn, qn, val, gvb[t], ne, hc, 0);
            k::rms_norm(gvb[t], f(L.ple_norm_conv), nrm + (int64_t) t * hd, ne, hc, hp.eps, true, 1.0f, 0);
        }
        k::dconv_window(ple_hist, ple_log, d_commit, nrm, f(L.ple_conv1d), conv, hd, hp.ple_conv, hp.ple_ngram, W, 0);
        for (int t = 0; t < W; ++t) {
            float *cs = A.f(hd), *out = A.f(hd);
            k::act(k::Act::Silu, conv + (int64_t) t * hd, cs, hd, 0);
            k::add(X[t], gvb[t], out, hd, hd, 0);
            k::add(out, cs, out, hd, hd, 0);
            X[t] = out;
        }
    }

    std::vector<int64_t> ple_rows(int pos) const {
        std::vector<int64_t> ctx(hp.ple_ngram), idx(hp.ple_heads);
        ctx[0] = toks[pos];
        bool cut = false;
        for (int s = 1; s < hp.ple_ngram; ++s) {
            const int64_t t = cut || pos - s < 0 ? -1 : toks[pos - s];
            cut = cut || t < 0 || t == hp.ple_eos;
            ctx[s] = cut ? hp.ple_eos : t;
        }
        for (int n = 2; n <= hp.ple_ngram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * hp.ple_mult[j];
            for (int g = 0; g < hp.ple_heads_per_ngram; ++g) {
                const int h = (n - 2) * hp.ple_heads_per_ngram + g;
                idx[h] = (int64_t) (mixed % hp.ple_vocab[h] + hp.ple_offset[h]);
            }
        }
        return idx;
    }

    // PLE on the residual entering layer il: returns the new residual
    float* ple(int il, const float* hidden, int pos) {
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, hc = hp.hc, hd = ne * hc;
        const GTensor& pt = *m.ple_table().t;
        const size_t prb = row_bytes(pt);
        const auto rows = ple_rows(pos);
        char* st = (char*) A.raw(prb * rows.size());
        for (size_t h = 0; h < rows.size(); ++h)
            ck(cudaMemcpy(st + h * prb, m.ple_table().host + prb * (size_t) rows[h], prb, cudaMemcpyHostToDevice), "ple rows");
        float* emb = A.f((int64_t) rows.size() * pt.ne[0]);
        k::dequant((int) pt.type, st, (int64_t) rows.size(), pt.ne[0], prb, emb, 0);
        float *key = A.f(hd), *val = A.f(ne), *kn = A.f(hd), *qn = A.f(hd);
        mv(L.ple_key, emb, key);
        mv(L.ple_value, emb, val);
        k::rms_norm(key, f(L.ple_norm_key), kn, ne, hc, hp.eps, true, 1.0f, 0);
        k::rms_norm(hidden, f(L.ple_norm_query), qn, ne, hc, hp.eps, true, 1.0f, 0);
        float *gvb = A.f(hd), *nrm = A.f(hd), *conv = A.f(hd), *cs = A.f(hd), *out = A.f(hd);
        k::ple_gate(kn, qn, val, gvb, ne, hc, 0);
        k::rms_norm(gvb, f(L.ple_norm_conv), nrm, ne, hc, hp.eps, true, 1.0f, 0);
        k::dconv_step(ple_hist, nrm, f(L.ple_conv1d), conv, hd, hp.ple_conv, hp.ple_ngram, 0);
        k::act(k::Act::Silu, conv, cs, hd, 0);
        k::add(hidden, gvb, out, hd, hd, 0);
        k::add(out, cs, out, hd, hd, 0);
        return out;
    }
};

Forward::Forward(const Model& m, Numerics num, int max_ctx, int cpu_threads)
    : I(std::make_unique<Impl>(m, num, max_ctx)), m_(m), num_(num) {
    const HParams& hp = m.hp();
    if (cpu_threads > 0 && num != Numerics::Float) I->pool = std::make_unique<cpu::ExpertPool>(cpu_threads);
    I->A.init(96u << 20);   // a step uses a few MiB; several passes run side by side in ruby-study
    for (int il = 0; il < hp.n_layer_all; ++il) {   // the MTP layer (attention) has its own KV cache
        if (hp.recurrent[il]) {
            I->gdn_S[il] = I->keep((int64_t) hp.ssm_v_heads * hp.ssm_state * hp.ssm_state);
            I->gdn_conv[il] = I->keep((int64_t) hp.conv_dim() * (hp.ssm_conv - 1));
            const int64_t hv = hp.ssm_v_heads, W8 = Impl::kWmax;
            I->gdn_logk[il] = I->keep(W8 * hv * hp.ssm_state);
            I->gdn_logd[il] = I->keep(W8 * hv * hp.ssm_state);
            I->gdn_logg[il] = I->keep(W8 * hv);
            I->conv_log[il] = I->keep(W8 * hp.conv_dim());
        } else {
            I->kv_K[il] = I->keep((int64_t) max_ctx * hp.n_head_kv * hp.head_dim);
            {
                const Layer& L = m.layers()[il];
                if (L.idx_q.t && L.idx_k.t && hp.compress_ratio[il] > 0 && hp.idx_top_k > 0 &&
                    !(std::getenv("RUBY_QSA") && std::atoi(std::getenv("RUBY_QSA")) == 0)) {
                    I->qsa_kp = hp.compress_ratio[il];
                    I->qsa_KR[il] = I->keep((int64_t) max_ctx * hp.idx_dim);
                    I->qsa_KP[il] = I->keep((int64_t) (max_ctx / I->qsa_kp + 1) * hp.idx_dim);
                    if (!I->d_qpos) {
                        I->d_qpos = (int*) I->keep(1);
                        I->qsa_sel = (uint8_t*) I->keep((int64_t) (max_ctx / I->qsa_kp + 1) / 4 + 1);
                        I->qsa_score = I->keep((int64_t) max_ctx / I->qsa_kp + 1);
                        I->qsa_list = (int*) I->keep(max_ctx / I->qsa_kp + 16);
                        I->qsa_ucnt = (int*) I->keep(1);
                    }
                }
            }
            I->kv_V[il] = I->keep((int64_t) max_ctx * hp.n_head_kv * hp.head_dim);
        }
    }
    I->ple_hist = I->keep((int64_t) (hp.ple_conv - 1) * hp.ple_ngram * hp.hc_dim());
    I->X = I->keep(hp.hc_dim());
    I->logits = I->keep(hp.n_vocab);
    I->ple_log = I->keep((int64_t) Impl::kWmax * hp.hc_dim());
    I->d_commit = (int*) I->keep(1);   // zeroed
    I->h_win = I->keep((int64_t) Impl::kWmax * hp.hc_dim());
    I->logits_win = I->keep((int64_t) Impl::kWmax * hp.n_vocab);
    I->h_last = I->keep(hp.hc_dim());
    I->mtp_h = I->keep(hp.hc_dim());
    I->mtp_logits = I->keep(hp.n_vocab);
    I->xq = I->keep(std::max<int64_t>(hp.n_vocab, 65536));
    choice_.assign(hp.n_layer, {});
}

Forward::~Forward() = default;

const float* Forward::step(int32_t token) {
    const HParams& hp = m_.hp();
    if (pos_ >= I->max_ctx) throw std::runtime_error("forward: context full");
    if (pos_ >= hp.idx_top_k && hp.idx_top_k > 0 && I->qsa_KR.empty()) {
        static bool warned = false;
        if (!warned) std::fprintf(stderr, "forward: position %d >= QSA top-%d: dense attention no longer matches\n", pos_, hp.idx_top_k);
        warned = true;
    }
    Impl& S = *I;
    if (S.windowed) throw std::runtime_error("forward: step after verify (the recurrent state commits lazily)");
    S.A.at = 0;
    S.cpu_all = cpu_all;
    S.toks.push_back(token);
    st_ = {};
    const int pos = pos_, ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim();
    // embedding, repeated into every stream
    const GTensor& te = *m_.tok_embd().t;
    const size_t rb = row_bytes(te);
    void* er = S.A.raw(rb);
    ck(cudaMemcpy(er, m_.tok_embd().host + rb * (size_t) token, rb, cudaMemcpyHostToDevice), "embedding row");
    float* e = S.A.f(ne);
    k::dequant((int) te.type, er, 1, ne, rb, e, 0);
    if (noise_eps != 0.0f) {
        std::mt19937 rng(noise_seed * 1000003u + (uint32_t) pos);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<float> fac(ne);
        for (float& v : fac) v = 1.0f + noise_eps * u(rng);
        float* fd = S.A.f(ne);
        ck(cudaMemcpy(fd, fac.data(), ne * 4, cudaMemcpyHostToDevice), "noise");
        k::mul(e, fd, e, ne, ne, 1.0f, 0);
    }
    for (int c = 0; c < hc; ++c) ck(cudaMemcpyAsync(S.X + (int64_t) c * ne, e, ne * 4, cudaMemcpyDeviceToDevice, 0), "hc init");
    float* X = S.X;
    if (probe) { probe("model.input_embed", 0, e, ne); probe("hc_init", 0, X, hd); }
    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer& L = m_.layers()[il];
        if (il == hp.ple_layer) X = S.ple(il, X, pos);
        float* inj0;
        float* xm = S.hc_mix(X, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, &inj0);
        const std::string sfx = "-" + std::to_string(il);
        if (probe) {
            if (il == hp.ple_layer) probe("ple_out" + sfx, 0, X, hd);
            probe("hc_mixed" + sfx, 0, xm, ne);
            probe("hc_inject" + sfx, 0, inj0, hc);
            probe("hc_gate_raw" + sfx, 0, S.last_gate, hd);
        }
        float* bo = hp.recurrent[il] ? S.gdn(il, xm) : S.attn(il, xm, pos);
        if (probe) probe(hp.recurrent[il] ? "linear_attn_out" + sfx : "attn_output" + sfx, -1, bo, ne);
        float* Xa = S.A.f(hd);
        k::hc_post(X, bo, inj0, Xa, ne, hc, 0);
        if (probe) probe("hc_combine" + sfx, 0, Xa, hd);
        float* inj1;
        float* xf = S.hc_mix(Xa, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, &inj1);
        if (probe) {
            probe("hc_mixed" + sfx, 1, xf, ne);
            probe("hc_inject" + sfx, 1, inj1, hc);
            probe("hc_gate_raw" + sfx, 1, S.last_gate, hd);
        }
        float* fo = S.moe(il, xf, choice_[il], st_);
        if (probe) probe("ffn_out" + sfx, 0, fo, ne);
        float* Xn = S.A.f(hd);
        k::hc_post(Xa, fo, inj1, Xn, ne, hc, 0);
        if (probe) probe("l_last" + sfx, 0, Xn, hd);
        X = Xn;
    }
    ck(cudaMemcpyAsync(S.h_last, X, (size_t) hd * 4, cudaMemcpyDeviceToDevice, 0), "h_last");
    float* rn = S.hc_mix(X, m_.head_norm(), m_.head_down(), m_.head_up(), nullptr);
    if (probe) probe("result_norm", 0, rn, ne);
    S.mv(m_.output(), rn, S.logits);
    ck(cudaStreamSynchronize(0), "step");
    ++pos_;
    return S.logits;
}

const float* Forward::verify(const int32_t* tokens, int W) {
    const HParams& hp = m_.hp();
    Impl& S = *I;
    if (W < 1 || W > Impl::kWmax) throw std::runtime_error("forward: verify window must be 1..8 tokens");
    if (pending_ >= 0) throw std::runtime_error("forward: verify without commit of the last window");
    if (pos_ + W > S.max_ctx) throw std::runtime_error("forward: context full");
    if (noise_eps != 0.0f) throw std::runtime_error("forward: verify has no noise mode");
    S.A.at = 0;
    S.cpu_all = cpu_all;
    S.force = force_cpu;
    S.windowed = true;
    const int p0 = pos_, ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim();
    for (int t = 0; t < W; ++t) S.toks.push_back(tokens[t]);   // tentative until commit
    st_ = {};
    const GTensor& te = *m_.tok_embd().t;
    const size_t rb = row_bytes(te);
    std::vector<float*> X(W);
    for (int t = 0; t < W; ++t) {
        void* er = S.A.raw(rb);
        ck(cudaMemcpy(er, m_.tok_embd().host + rb * (size_t) tokens[t], rb, cudaMemcpyHostToDevice), "embedding row");
        float* e = S.A.f(ne);
        k::dequant((int) te.type, er, 1, ne, rb, e, 0);
        X[t] = S.A.f(hd);
        for (int c = 0; c < hc; ++c)
            ck(cudaMemcpyAsync(X[t] + (int64_t) c * ne, e, ne * 4, cudaMemcpyDeviceToDevice, 0), "hc init");
    }
    std::vector<float*> xm(W), inj0(W), bo(W), xf(W), inj1(W);
    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer& L = m_.layers()[il];
        if (il == hp.ple_layer) S.ple_window(il, X.data(), p0, W);
        for (int t = 0; t < W; ++t) xm[t] = S.hc_mix(X[t], L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, &inj0[t]);
        if (probe)   // (the window's rows: occurrence t)
            for (int t = 0; t < W; ++t) probe("hc_mixed_w-" + std::to_string(il), t, xm[t], ne);
        if (hp.recurrent[il]) S.gdn_window(il, xm.data(), bo.data(), W);
        else for (int t = 0; t < W; ++t) bo[t] = S.attn(il, xm[t], p0 + t);   // writes K/V at p0 + t, then attends
        for (int t = 0; t < W; ++t) {
            float* Xa = S.A.f(hd);
            k::hc_post(X[t], bo[t], inj0[t], Xa, ne, hc, 0);
            X[t] = Xa;
            xf[t] = S.hc_mix(Xa, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, &inj1[t]);
        }
        for (int t = 0; t < W; ++t) {
            S.cur_t = t;
            float* fo = S.moe(il, xf[t], choice_[il], st_);
            S.cur_t = -1;
            float* Xn = S.A.f(hd);
            k::hc_post(X[t], fo, inj1[t], Xn, ne, hc, 0);
            X[t] = Xn;
        }
    }
    for (int t = 0; t < W; ++t) {
        ck(cudaMemcpyAsync(S.h_win + (int64_t) t * hd, X[t], (size_t) hd * 4, cudaMemcpyDeviceToDevice, 0), "h_win");
        float* rn = S.hc_mix(X[t], m_.head_norm(), m_.head_down(), m_.head_up(), nullptr);
        S.mv(m_.output(), rn, S.logits_win + (int64_t) t * hp.n_vocab);
    }
    ck(cudaStreamSynchronize(0), "verify");
    win_ = W;
    pending_ = 0;
    return S.logits_win;
}

void Forward::commit(int n) {
    if (pending_ < 0 || n < 1 || n > win_) throw std::runtime_error("forward: commit needs 1..W of the last window");
    Impl& S = *I;
    ck(cudaMemcpy(S.d_commit, &n, 4, cudaMemcpyHostToDevice), "commit");   // applied by the next window's kernels
    S.toks.resize(S.toks.size() - (win_ - n));
    pos_ += n;
    pending_ = -1;
}
const float* Forward::h_window(int t) const { return I->h_win + (int64_t) t * m_.hp().hc_dim(); }
std::vector<float> Forward::window_logits_host(int t) const {
    std::vector<float> v(m_.hp().n_vocab);
    ck(cudaMemcpy(v.data(), I->logits_win + (int64_t) t * v.size(), v.size() * 4, cudaMemcpyDeviceToHost), "window logits");
    return v;
}

const float* Forward::mtp(int32_t token, int pos, const float* h) {
    const HParams& hp = m_.hp();
    if (hp.n_layer_all <= hp.n_layer) throw std::runtime_error("forward: the model has no MTP layer");
    if (pos >= I->max_ctx) throw std::runtime_error("forward: context full");
    Impl& S = *I;
    S.A.at = 0;
    S.cpu_all = cpu_all;
    const int il = hp.n_layer, ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim();
    const Layer& L = m_.layers()[il];
    const GTensor& te = *m_.tok_embd().t;
    const size_t rb = row_bytes(te);
    void* er = S.A.raw(rb);
    ck(cudaMemcpy(er, m_.tok_embd().host + rb * (size_t) token, rb, cudaMemcpyHostToDevice), "mtp embedding row");
    float* e = S.A.f(ne);
    k::dequant((int) te.type, er, 1, ne, rb, e, 0);
    float* hin = S.A.f(hd);
    if (h) ck(cudaMemcpyAsync(hin, h, (size_t) hd * 4, cudaMemcpyDeviceToDevice, 0), "mtp h");
    else ck(cudaMemsetAsync(hin, 0, (size_t) hd * 4, 0), "mtp h");
    // eh_proj on [enorm(e) | hnorm(h)_c] for every stream c
    float *hn = S.A.f(hd), *en = S.A.f(ne), *cat = S.A.f((int64_t) 2 * hd), *X = S.A.f(hd);
    k::rms_norm(hin, S.f(L.hnorm), hn, ne, hc, hp.eps, true, 1.0f, 0);
    k::rms_norm(e, S.f(L.enorm), en, ne, 1, hp.eps, false, 1.0f, 0);
    for (int c = 0; c < hc; ++c) {
        ck(cudaMemcpyAsync(cat + (int64_t) c * 2 * ne, en, ne * 4, cudaMemcpyDeviceToDevice, 0), "mtp cat");
        ck(cudaMemcpyAsync(cat + (int64_t) c * 2 * ne + ne, hn + (int64_t) c * ne, ne * 4, cudaMemcpyDeviceToDevice, 0), "mtp cat");
        S.mv(L.eh_proj, cat + (int64_t) c * 2 * ne, X + (int64_t) c * ne);
    }
    if (probe) { probe("mtp_hnorm", 0, hn, hd); probe("mtp_enorm", 0, en, ne); probe("mtp_eh_proj", 0, X, hd); }
    const std::string sfx = "-" + std::to_string(il);
    float* inj0;
    float* xm = S.hc_mix(X, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, &inj0);
    float* bo = S.attn(il, xm, pos);
    if (probe) probe("attn_output" + sfx, -1, bo, ne);
    float* Xa = S.A.f(hd);
    k::hc_post(X, bo, inj0, Xa, ne, hc, 0);
    float* inj1;
    float* xf = S.hc_mix(Xa, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, &inj1);
    std::vector<int> chosen;
    StepStats st;
    float* fo = S.moe(il, xf, chosen, st);
    if (probe) probe("ffn_out" + sfx, 0, fo, ne);
    k::hc_post(Xa, fo, inj1, S.mtp_h, ne, hc, 0);
    if (probe) probe("h_nextn", 0, S.mtp_h, hd);
    float* rn = S.hc_mix(S.mtp_h, L.nx_head_norm, L.nx_head_down, L.nx_head_up, nullptr);
    if (probe) probe("result_norm", 0, rn, ne);
    S.mv(m_.output(), rn, S.mtp_logits);
    ck(cudaStreamSynchronize(0), "mtp");
    return S.mtp_logits;
}
const float* Forward::h_last() const { return I->h_last; }
const float* Forward::mtp_h() const { return I->mtp_h; }
std::vector<float> Forward::mtp_logits_host() const {
    std::vector<float> v(m_.hp().n_vocab);
    ck(cudaMemcpy(v.data(), I->mtp_logits, v.size() * 4, cudaMemcpyDeviceToHost), "mtp logits");
    return v;
}

std::vector<float> Forward::logits_host() const {
    std::vector<float> v(m_.hp().n_vocab);
    ck(cudaMemcpy(v.data(), I->logits, v.size() * 4, cudaMemcpyDeviceToHost), "logits");
    return v;
}

std::vector<float> Forward::router_logits(int il, const float* x_host) {
    const HParams& hp = m_.hp();
    Impl& S = *I;
    const size_t at = S.A.at;
    float* x = S.A.f(hp.n_embd);
    float* lg = S.A.f(hp.n_expert);
    ck(cudaMemcpy(x, x_host, (size_t) hp.n_embd * 4, cudaMemcpyHostToDevice), "guess x");
    S.mv(m_.layers()[il].gate_inp, x, lg);
    std::vector<float> v(hp.n_expert);
    ck(cudaMemcpy(v.data(), lg, v.size() * 4, cudaMemcpyDeviceToHost), "guess logits");
    S.A.at = at;
    return v;
}
std::vector<float> Forward::ffn_mix(int il, const float* X_host) {
    const HParams& hp = m_.hp();
    Impl& S = *I;
    const Layer& L = m_.layers()[il];
    const size_t at = S.A.at;
    float* X = S.A.f(hp.hc_dim());
    ck(cudaMemcpy(X, X_host, (size_t) hp.hc_dim() * 4, cudaMemcpyHostToDevice), "guess X");
    float* xm = S.hc_mix(X, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, nullptr);
    std::vector<float> v(hp.n_embd);
    ck(cudaMemcpy(v.data(), xm, v.size() * 4, cudaMemcpyDeviceToHost), "guess mix");
    S.A.at = at;
    return v;
}

Forward::Top2 Forward::top2() const {
    const std::vector<float> v = logits_host();
    Top2 t{0, 1, -INFINITY, -INFINITY};
    for (int i = 0; i < (int) v.size(); ++i) {
        if (v[i] > t.l1) { t.id2 = t.id1; t.l2 = t.l1; t.id1 = i; t.l1 = v[i]; }
        else if (v[i] > t.l2) { t.id2 = i; t.l2 = v[i]; }
    }
    return t;
}

}  // namespace ruby
