// ruby-check: ruby's reference building blocks against a ruby-oracle dump (llama.cpp, one token a batch).
// Every block gets llama.cpp's own inputs from the dump (teacher forcing) and is compared on every intermediate the
// dump holds. Recurrent state (GDN state and conv, PLE conv history) is ruby's own, run from position 0 on those inputs.
// Mat-vecs use the activation image llama.cpp used: Q8_1 on the GPU, Q8_K for the experts (CPU in the oracle),
// floats for F32/BF16 weights. The MoE runs llama.cpp's expert choice and weights; the router is checked on its own.
//
// Usage: ruby-check model.gguf dump_dir [--layers a-b] [--pos a-b] [--csv file] [--verbose]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../src/gguf.hpp"
#include "../src/kernels/mmv.hpp"
#include "../src/kernels/mmvq.hpp"
#include "../src/kernels/mmvk.hpp"
#include "../src/kernels/ops.hpp"
#include "../src/model.hpp"
#include "../src/cpu/cpu_experts.hpp"
#include "../src/oracle_dump.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

using ruby::DumpRec;

// ---- device buffers
struct Buf {
    float* p = nullptr;
    int64_t n = 0;
    Buf() = default;
    explicit Buf(int64_t n_) : n(n_) { CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); }
    Buf(const float* host, int64_t n_) : Buf(n_) { CK(cudaMemcpy(p, host, n * 4, cudaMemcpyHostToDevice)); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
    Buf& operator=(Buf&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
    ~Buf() { if (p) cudaFree(p); }
    std::vector<float> host() const {
        std::vector<float> v(n);
        CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
        return v;
    }
};
Buf from(const DumpRec& r) {
    if (r.type != 0) throw std::runtime_error("expected an F32 record");
    return Buf(r.f(), r.n());
}

// ---- weights, uploaded on first use
class Weights {
public:
    explicit Weights(const ruby::Gguf& g) : g_(g) {}
    ~Weights() {
        for (auto& [k, v] : dev_) cudaFree(v);
        if (scratch_) cudaFree(scratch_);
    }
    const ruby::GTensor& t(const std::string& name) const { return g_.get(name); }
    bool has(const std::string& name) const { return g_.find(name) != nullptr; }
    void* raw(const std::string& name) {
        auto it = dev_.find(name);
        if (it != dev_.end()) return it->second;
        const auto& tt = g_.get(name);
        void* d;
        CK(cudaMalloc(&d, tt.nbytes));
        CK(cudaMemcpy(d, g_.data(tt), tt.nbytes, cudaMemcpyHostToDevice));
        dev_[name] = d;
        return d;
    }
    // as floats (F32 as is, BF16 / F16 converted)
    const float* f(const std::string& name) {
        auto it = devf_.find(name);
        if (it != devf_.end()) return it->second.p;
        const auto& tt = g_.get(name);
        Buf b(tt.nelem());
        if (tt.type == ruby::GType::F32) CK(cudaMemcpy(b.p, g_.data(tt), tt.nbytes, cudaMemcpyHostToDevice));
        else ruby::k::dequant((int) tt.type, raw(name), 1, tt.nelem(), tt.nbytes, b.p, 0);
        const float* p = b.p;
        devf_[name] = std::move(b);
        return p;
    }
    // one expert's slice of a [ne0, ne1, n_expert] tensor, in a reusable buffer (slot 0..2)
    void* expert(const std::string& name, int e, int slot) {
        const auto& tt = g_.get(name);
        const size_t per = tt.nbytes / (size_t) tt.ne[2];
        if (!scratch_) CK(cudaMalloc(&scratch_, 3 * kScratch));
        if (per > kScratch) throw std::runtime_error("expert slice too big");
        char* d = (char*) scratch_ + slot * kScratch;
        CK(cudaMemcpy(d, g_.data(tt) + per * (size_t) e, per, cudaMemcpyHostToDevice));
        return d;
    }
    const ruby::Gguf& gguf() const { return g_; }

private:
    static constexpr size_t kScratch = 8u << 20;
    const ruby::Gguf& g_;
    std::map<std::string, void*> dev_;
    std::map<std::string, Buf> devf_;
    void* scratch_ = nullptr;
};

size_t row_bytes(const ruby::GTensor& t) {
    const auto sz = ruby::gtype_size(t.type);
    return (size_t) (t.ne[0] / sz.block_elems) * sz.block_bytes;
}

enum class Side { Gpu, Cpu };   // where llama.cpp ran this mat-vec: which activation image it used

// y = W x for a weight (or an expert slice w_dev with the tensor's row layout), nrows given
void matvec(const ruby::GTensor& t, const void* w_dev, int64_t nrows, const float* x, float* y, Side side) {
    const int type = (int) t.type;
    const int64_t ncols = t.ne[0];
    static Buf xq;
    if (xq.n < ncols) xq = Buf(std::max<int64_t>(ncols, 16384));
    const float* xin = x;
    if (side == Side::Gpu && ruby::k::mmvq_supported(type)) {   // the engine's kernel: llama.cpp's mmvq arithmetic
        ruby::k::act_q8_1_blocks(x, xq.p, ncols, 0);   // the block image (36 B per 32 values) fits in the float buffer
        ruby::k::mmvq(type, w_dev, nrows, ncols, row_bytes(t), xq.p, y, 1, 0);
        return;
    }
    if (side == Side::Gpu && ruby::k::uses_q8_1(type)) { ruby::k::act_q8_1(x, xq.p, ncols, 0); xin = xq.p; }
    if (side == Side::Cpu && ruby::k::mmvk_supported(type)) {   // the engine's expert kernel (Q8_K integers)
        int8_t* q = (int8_t*) xq.p;
        ruby::k::act_q8_K_int(x, q, (float*) (q + ncols), ncols, 0);
        ruby::k::mmvk(type, w_dev, nrows, ncols, row_bytes(t), q, (const float*) (q + ncols), y, 0);
        return;
    }
    if (side == Side::Cpu && ruby::k::cpu_uses_q8_K(type)) { ruby::k::act_q8_K(x, xq.p, ncols, 0); xin = xq.p; }
    ruby::k::mmv(type, w_dev, nrows, ncols, row_bytes(t), xin, y, 1, 0);
}
void matvec(Weights& W, const std::string& name, const float* x, float* y, Side side = Side::Gpu) {
    const auto& t = W.t(name);
    matvec(t, W.raw(name), t.nrows(), x, y, side);
}

// ---- comparison bookkeeping
struct Stat {
    double worst = 0, sum = 0;
    int n = 0;
    std::string where;
};
std::map<std::string, Stat> g_stats;
std::vector<std::string> g_order;
std::FILE* g_csv = nullptr;
bool g_verbose = false;
ruby::cpu::ExpertPool* g_pool = nullptr;   // --cpu-experts: the routed experts on ruby's CPU path

// count the elements that are not bit-identical to the reference (a "mismatch" check: printed as a count)
void exact(const std::string& key, int layer, int pos, const std::vector<float>& ours, const float* ref, int64_t n) {
    int64_t bad = 0;
    for (int64_t i = 0; i < n; ++i) bad += std::memcmp(&ours[i], &ref[i], 4) != 0;
    if (!g_stats.count(key)) g_order.push_back(key);
    Stat& s = g_stats[key];
    ++s.n;
    s.sum += (double) bad;
    if (bad) { s.worst = 1; s.where = "L" + std::to_string(layer) + " p" + std::to_string(pos); }
}

double cmp(const std::string& key, int layer, int pos, const std::vector<float>& ours, const float* ref, int64_t n) {
    double d2 = 0, r2 = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double) ours[i] - ref[i];
        d2 += d * d;
        r2 += (double) ref[i] * ref[i];
    }
    const double rel = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    if (!g_stats.count(key)) g_order.push_back(key);
    Stat& s = g_stats[key];
    s.sum += rel;
    ++s.n;
    if (rel >= s.worst) {
        s.worst = rel;
        s.where = "L" + std::to_string(layer) + " p" + std::to_string(pos);
    }
    if (g_csv) std::fprintf(g_csv, "%s,%d,%d,%.3e\n", key.c_str(), layer, pos, rel);
    if (g_verbose) std::printf("  %-28s L%-2d p%-3d rel %.2e\n", key.c_str(), layer, pos, rel);
    return rel;
}
double cmp(const std::string& key, int layer, int pos, const Buf& ours, const DumpRec& ref, int64_t off = 0, int64_t n = -1) {
    if (n < 0) n = ref.n();
    std::vector<float> h = ours.host();
    std::vector<float> o(h.begin() + off, h.begin() + off + n);
    return cmp(key, layer, pos, o, ref.f(), n);
}

std::string L(const char* name, int il) { return std::string(name) + "-" + std::to_string(il); }
std::string blk(int il, const char* suffix) { return "blk." + std::to_string(il) + "." + suffix; }

// ---- hyper-connection mixer: returns mixed [n_embd], inject [hc] (if any); compares occurrence `occ`
struct HcOut { Buf mixed, inject; };
HcOut hc_mix(Weights& W, const ruby::HParams& hp, const float* X, const std::string& w_norm, const std::string& w_down,
             const std::string& w_up, bool has_inject, Side side, const ruby::OracleDump& D, int il, int pos, int occ,
             const char* tag) {
    const int ne = hp.n_embd, hc = hp.hc;
    Buf xn((int64_t) ne * hc);
    ruby::k::rms_norm(X, W.f(w_norm), xn.p, ne, hc, hp.eps, true, 1.0f, 0);
    const std::string sfx = il >= 0 ? "-" + std::to_string(il) : "";
    if (auto* r = D.find(pos, "hc_norm" + sfx, occ)) cmp(std::string(tag) + ".hc_norm", il, pos, xn, *r);
    const auto& tdown = W.t(w_down);
    Buf lo_inj(tdown.nrows());
    matvec(W, w_down, xn.p, lo_inj.p, side);
    ruby::k::scale(lo_inj.p, lo_inj.p, 1.0f / hc, lo_inj.n, 0);
    HcOut out;
    const int n_lo = hp.hc_lr;
    if (has_inject) {
        out.inject = Buf(hc);
        CK(cudaMemcpy(out.inject.p, lo_inj.p + n_lo, hc * 4, cudaMemcpyDeviceToDevice));
        if (auto* r = D.find(pos, "hc_inject" + sfx, occ)) cmp(std::string(tag) + ".hc_inject", il, pos, out.inject, *r);
    }
    Buf lo(n_lo);
    ruby::k::act(ruby::k::Act::Silu, lo_inj.p, lo.p, n_lo, 0);
    Buf gate((int64_t) ne * hc);
    matvec(W, w_up, lo.p, gate.p, side);
    if (auto* r = D.find(pos, "hc_gate" + sfx, occ)) cmp(std::string(tag) + ".hc_gate", il, pos, gate, *r);
    out.mixed = Buf(ne);
    ruby::k::hc_pre(xn.p, gate.p, out.mixed.p, ne, hc, 0);
    if (auto* r = D.find(pos, "hc_mixed" + sfx, occ)) cmp(std::string(tag) + ".hc_mixed", il, pos, out.mixed, *r);
    return out;
}

// ---- GDN layer state (ruby's own, run from position 0)
struct GdnState { Buf S, conv; };

void gdn_layer(Weights& W, const ruby::HParams& hp, GdnState& st, const ruby::OracleDump& D, int il, int pos) {
    const DumpRec& in = D.get(pos, L("hc_mixed", il), 0);
    Buf x = from(in);
    const int kd = hp.key_dim(), vd = hp.value_dim(), cd = hp.conv_dim(), Hv = hp.ssm_v_heads, Hk = hp.ssm_k_heads,
              Dh = hp.ssm_state;
    const auto& tq = W.t(blk(il, "attn_qkv_gate.weight"));
    Buf qkvz(tq.nrows());
    matvec(W, blk(il, "attn_qkv_gate.weight"), x.p, qkvz.p);
    if (auto* r = D.find(pos, L("linear_attn_qkv_mixed", il))) cmp("gdn.qkv", il, pos, qkvz, *r, 0, cd);
    if (auto* r = D.find(pos, L("z", il))) cmp("gdn.z", il, pos, qkvz, *r, cd, vd);
    Buf ba(2 * Hv);
    matvec(W, blk(il, "ssm_beta_alpha.weight"), x.p, ba.p);
    if (auto* r = D.find(pos, L("beta_alpha", il))) cmp("gdn.beta_alpha", il, pos, ba, *r);
    Buf beta(Hv), alpha(Hv), sp(Hv), gate(Hv);
    ruby::k::act(ruby::k::Act::Sigmoid, ba.p, beta.p, Hv, 0);
    if (auto* r = D.find(pos, L("beta_sigmoid", il))) cmp("gdn.beta", il, pos, beta, *r);
    ruby::k::add(ba.p + Hv, W.f(blk(il, "ssm_dt.bias")), alpha.p, Hv, Hv, 0);
    ruby::k::act(ruby::k::Act::Softplus, alpha.p, sp.p, Hv, 0);
    ruby::k::mul(sp.p, W.f(blk(il, "ssm_a")), gate.p, Hv, Hv, 1.0f, 0);
    if (auto* r = D.find(pos, L("gate", il))) cmp("gdn.gate", il, pos, gate, *r);
    Buf conv(cd), conv_silu(cd);
    ruby::k::conv_step(st.conv.p, qkvz.p, W.f(blk(il, "ssm_conv1d.weight")), conv.p, cd, hp.ssm_conv, 0);
    if (auto* r = D.find(pos, L("conv_output_raw", il))) cmp("gdn.conv", il, pos, conv, *r);
    ruby::k::act(ruby::k::Act::Silu, conv.p, conv_silu.p, cd, 0);
    Buf q(kd), k(kd);
    ruby::k::rms_norm(conv_silu.p, nullptr, q.p, Dh, Hk, hp.eps / Dh, false, 1.0f / std::sqrt((float) Dh), 0);
    ruby::k::rms_norm(conv_silu.p + kd, nullptr, k.p, Dh, Hk, hp.eps / Dh, false, 1.0f / std::sqrt((float) Dh), 0);
    if (auto* r = D.find(pos, L("q_conv_predelta", il))) cmp("gdn.q", il, pos, q, *r);
    if (auto* r = D.find(pos, L("k_conv_predelta", il))) cmp("gdn.k", il, pos, k, *r);
    Buf o(vd);
    ruby::k::gdn_step(st.S.p, q.p, k.p, conv_silu.p + 2 * kd, gate.p, beta.p, o.p, Hv, Hk, Dh, 0);
    if (auto* r = D.find(pos, L("attn_output", il), 0)) cmp("gdn.core", il, pos, o, *r);
    Buf zs(vd), on(vd), fin(vd);
    ruby::k::rms_norm(o.p, W.f(blk(il, "ssm_norm.weight")), on.p, Dh, Hv, hp.eps, false, 1.0f, 0);
    ruby::k::act(ruby::k::Act::Sigmoid, qkvz.p + cd, zs.p, vd, 0);
    ruby::k::mul(on.p, zs.p, fin.p, vd, vd, 1.0f, 0);
    if (auto* r = D.find(pos, L("final_output", il))) cmp("gdn.gated_norm", il, pos, fin, *r);
    Buf out(hp.n_embd);
    matvec(W, blk(il, "ssm_out.weight"), fin.p, out.p);
    if (auto* r = D.find(pos, L("linear_attn_out", il))) {
        cmp("gdn.out", il, pos, out, *r);
        // the same mat-vec on llama.cpp's own input: separates this mat-vec from Q8_1 rounding flips upstream
        Buf fin_ref = from(D.get(pos, L("final_output", il)));
        matvec(W, blk(il, "ssm_out.weight"), fin_ref.p, out.p);
        cmp("gdn.out(their input)", il, pos, out, *r);
    }
}

// ---- full attention; KV cache in fp16 precision. QSA (the indexer's pool selection past its budget) with the
// engine's kernels: raw / pooled indexer keys, scores and the selected pools against llama.cpp's
struct KvCache {
    Buf K, V;
    bool qsa = false;
    Buf KR, KP, score, tmp;
    uint8_t* sel = nullptr;
    int* dpos = nullptr;   // [0] the position, [1..] scratch
    int stride = 0;
};
void count_stat(const std::string& key, bool bad, int il, int pos, double v = 1) {
    if (!g_stats.count(key)) g_order.push_back(key);
    Stat& s = g_stats[key];
    ++s.n;
    if (bad) {
        s.sum += v;
        if (v >= s.worst) { s.worst = v; s.where = "L" + std::to_string(il) + " p" + std::to_string(pos); }
    }
}

void attn_layer(Weights& W, const ruby::HParams& hp, KvCache& kv, const ruby::OracleDump& D, int il, int pos) {
    Buf x = from(D.get(pos, L("hc_mixed", il), 0));
    const int H = hp.n_head, Hkv = hp.n_head_kv, Dh = hp.head_dim;
    Buf qf((int64_t) H * Dh * 2);
    matvec(W, blk(il, "attn_q.weight"), x.p, qf.p);
    if (auto* r = D.find(pos, L("Qcur_full", il))) cmp("attn.q_full", il, pos, qf, *r);
    std::vector<float> qfh = qf.host(), qh((size_t) H * Dh), gh((size_t) H * Dh);
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < Dh; ++d) {
            qh[(size_t) h * Dh + d] = qfh[(size_t) h * 2 * Dh + d];
            gh[(size_t) h * Dh + d] = qfh[(size_t) h * 2 * Dh + Dh + d];
        }
    Buf q(qh.data(), (int64_t) qh.size()), gate(gh.data(), (int64_t) gh.size()), qn(q.n);
    ruby::k::rms_norm(q.p, W.f(blk(il, "attn_q_norm.weight")), qn.p, Dh, H, hp.eps, false, 1.0f, 0);
    if (auto* r = D.find(pos, L("Qcur_normed", il))) cmp("attn.q_norm", il, pos, qn, *r);
    Buf kr((int64_t) Hkv * Dh), vr((int64_t) Hkv * Dh), kn(kr.n);
    matvec(W, blk(il, "attn_k.weight"), x.p, kr.p);
    matvec(W, blk(il, "attn_v.weight"), x.p, vr.p);
    if (auto* r = D.find(pos, L("Kcur", il), 0)) cmp("attn.k", il, pos, kr, *r);
    if (auto* r = D.find(pos, L("Vcur", il), 0)) cmp("attn.v", il, pos, vr, *r);
    ruby::k::rms_norm(kr.p, W.f(blk(il, "attn_k_norm.weight")), kn.p, Dh, Hkv, hp.eps, false, 1.0f, 0);
    if (auto* r = D.find(pos, L("Kcur_normed", il))) cmp("attn.k_norm", il, pos, kn, *r);
    ruby::k::rope_neox(qn.p, H, Dh, hp.rope_dims, pos, hp.rope_base, 0);
    ruby::k::rope_neox(kn.p, Hkv, Dh, hp.rope_dims, pos, hp.rope_base, 0);
    if (auto* r = D.find(pos, L("Qcur", il))) cmp("attn.q_rope", il, pos, qn, *r);
    if (auto* r = D.find(pos, L("Kcur", il), 1)) cmp("attn.k_rope", il, pos, kn, *r);
    const int64_t row = (int64_t) Hkv * Dh;
    ruby::k::round_f16(kn.p, kv.K.p + pos * row, row, 0);
    ruby::k::round_f16(vr.p, kv.V.p + pos * row, row, 0);
    ruby::k::QsaSel qs;
    if (kv.qsa) {
        const int Di = hp.idx_dim, Hi = hp.idx_heads, kp = hp.compress_ratio[il];
        Buf kri(Di), qi((int64_t) Hi * Di);
        matvec(W, blk(il, "indexer.k_proj.weight"), x.p, kri.p);
        matvec(W, blk(il, "indexer.q_proj.weight"), x.p, qi.p);
        if (auto* r = D.find(pos, L("indexer_k_raw", il))) cmp("qsa.k_raw", il, pos, kri, *r);
        CK(cudaMemcpy(kv.dpos, &pos, 4, cudaMemcpyHostToDevice));
        qs.kpool = kp;
        qs.top = hp.idx_top_k / kp;
        qs.stride = kv.stride;
        qs.sel = kv.sel;
        ruby::k::qsa_select_rows(kri.p, qi.p, kv.KR.p, kv.KP.p, W.f(blk(il, "indexer.k_norm.weight")),
                                 W.f(blk(il, "indexer.q_norm.weight")), kv.dpos, 1, Hi, Di, hp.rope_dims, hp.rope_base,
                                 hp.eps, kv.tmp.p, kv.dpos + 1, kv.score.p, qs, 0);
        CK(cudaDeviceSynchronize());
        if (auto* r = D.find(pos, L("indexer_q", il))) cmp("qsa.q", il, pos, qi, *r);
        const int nv = (pos + 1) / kp;
        if ((pos + 1) % kp == 0)
            if (auto* r = D.find(pos, L("indexer_pool_k_new", il))) {   // the pool this token completes: row 0
                std::vector<float> mine((size_t) Di);
                CK(cudaMemcpy(mine.data(), kv.KP.p + (int64_t) (pos / kp) * Di, (size_t) Di * 4, cudaMemcpyDeviceToHost));
                cmp("qsa.pool_k", il, pos, mine, r->f(), Di);
            }
        if (auto* r = D.find(pos, L("indexer_k", il))) {   // every pooled key, ours from our own raw keys
            std::vector<float> mine((size_t) nv * Di);
            if (nv) CK(cudaMemcpy(mine.data(), kv.KP.p, mine.size() * 4, cudaMemcpyDeviceToHost));
            if (nv) cmp("qsa.pool_k_all", il, pos, mine, r->f(), (int64_t) nv * Di);
        }
        if (nv > qs.top) {
            std::vector<float> sc((size_t) nv);
            CK(cudaMemcpy(sc.data(), kv.score.p, sc.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> mine((size_t) nv);
            CK(cudaMemcpy(mine.data(), kv.sel, mine.size(), cudaMemcpyDeviceToHost));
            if (auto* r = D.find(pos, L("indexer_score", il))) cmp("qsa.score", il, pos, sc, r->f(), nv);
            if (auto* r = D.find(pos, L("indexer_top_k", il))) {   // the selected set (llama's order is arbitrary)
                std::vector<uint8_t> theirs((size_t) nv, 0);
                for (int64_t i = 0; i < r->n(); ++i)
                    if (r->i()[i] >= 0 && r->i()[i] < nv) theirs[(size_t) r->i()[i]] = 1;
                int diff = 0;
                double gap = 0;   // the score distance from our threshold of a pool only one side picked
                float thr = 1e30f;
                for (int j = 0; j < nv; ++j)
                    if (mine[(size_t) j]) thr = std::min(thr, sc[(size_t) j]);
                for (int j = 0; j < nv; ++j)
                    if (mine[(size_t) j] != theirs[(size_t) j]) {
                        ++diff;
                        gap = std::max(gap, (double) std::fabs(sc[(size_t) j] - thr) / std::max(1e-30f, std::fabs(thr)));
                    }
                count_stat("qsa.sel_pools_differ", diff > 0, il, pos, diff);
                if (diff) count_stat("qsa.sel_rel_score_gap", true, il, pos, gap);
                if (g_verbose || diff)
                    std::printf("  qsa L%d p%d: %d visible pools, %d picked differently (rel score gap %.1e)\n", il, pos,
                                nv, diff, gap);
            }
        }
    }
    Buf o((int64_t) H * Dh), gs(o.n), go(o.n), out(hp.n_embd);
    // default 8: emulate llama.cpp's non-flash V.p (fp16 products and per-thread fp16 sums); RUBY_ATTN_FLAGS overrides
    static const int flags = std::getenv("RUBY_ATTN_FLAGS") ? std::atoi(std::getenv("RUBY_ATTN_FLAGS")) : 8;
    Buf pr((int64_t) H * (pos + 1));
    ruby::k::attention(qn.p, kv.K.p, kv.V.p, o.p, pos + 1, H, Hkv, Dh, 1.0f / std::sqrt((float) Dh), 0, flags, pr.p, qs);
    if (auto* r = D.find(pos, L("kq_soft_max", il))) {   // [n_kv padded, 1, H]: the first pos+1 of each head
        std::vector<float> ph = pr.host(), mine, theirs;
        for (int h = 0; h < H; ++h)
            for (int t = 0; t <= pos; ++t) {
                mine.push_back(ph[(size_t) h * (pos + 1) + t]);
                theirs.push_back(r->f()[(size_t) h * r->ne[0] + t]);
            }
        cmp("attn.probs", il, pos, mine, theirs.data(), (int64_t) theirs.size());
    }
    if (auto* r = D.find(pos, L("attn_pregate", il))) cmp("attn.core", il, pos, o, *r);
    ruby::k::act(ruby::k::Act::Sigmoid, gate.p, gs.p, gs.n, 0);
    if (auto* r = D.find(pos, L("gate_sigmoid", il))) cmp("attn.gate", il, pos, gs, *r);
    ruby::k::mul(o.p, gs.p, go.p, go.n, go.n, 1.0f, 0);
    if (auto* r = D.find(pos, L("attn_gated", il))) cmp("attn.gated", il, pos, go, *r);
    matvec(W, blk(il, "attn_output.weight"), go.p, out.p);
    const int last = D.count(pos, L("attn_output", il)) - 1;
    if (last >= 0) {
        cmp("attn.out", il, pos, out, D.get(pos, L("attn_output", il), last));
        Buf gref = from(D.get(pos, L("attn_gated", il)));
        matvec(W, blk(il, "attn_output.weight"), gref.p, out.p);
        cmp("attn.out(their input)", il, pos, out, D.get(pos, L("attn_output", il), last));
    }
}

// ---- MoE (llama.cpp's expert choice forced) + router check + shared expert
void moe_layer(Weights& W, const ruby::HParams& hp, const ruby::OracleDump& D, int il, int pos) {
    const DumpRec& in = D.get(pos, L("hc_mixed", il), 1);
    Buf x = from(in);
    const int ne = hp.n_embd, nexp = hp.n_expert, k = hp.n_expert_used, ff = hp.n_ff_exp;
    // router
    Buf logits(nexp);
    matvec(W, blk(il, "ffn_gate_inp.weight"), x.p, logits.p);
    if (auto* r = D.find(pos, L("ffn_moe_logits", il))) cmp("router.logits", il, pos, logits, *r);
    std::vector<float> lg = logits.host(), pr(nexp);
    const float mx = *std::max_element(lg.begin(), lg.end());
    double se = 0;
    for (int e = 0; e < nexp; ++e) se += pr[e] = std::exp(lg[e] - mx);
    for (float& v : pr) v = (float) (v / se);
    if (auto* r = D.find(pos, L("ffn_moe_probs", il))) cmp("router.probs", il, pos, pr, r->f(), nexp);
    std::vector<int> ord(nexp);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return pr[a] > pr[b]; });
    const DumpRec& topk = D.get(pos, L("ffn_moe_topk", il));
    std::vector<int> theirs(topk.i(), topk.i() + k), mine(ord.begin(), ord.begin() + k);
    std::vector<int> a = theirs, b = mine;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const bool same_set = a == b, same_order = theirs == mine;
    {
        const std::string key = "router.topk_set_mismatch";
        if (!g_stats.count(key)) g_order.push_back(key);
        Stat& s = g_stats[key];
        ++s.n;
        if (!same_set) { s.sum += 1; s.worst = 1; s.where = "L" + std::to_string(il) + " p" + std::to_string(pos); }
        const std::string key2 = "router.topk_order_diff";
        if (!g_stats.count(key2)) g_order.push_back(key2);
        Stat& s2 = g_stats[key2];
        ++s2.n;
        if (!same_order) { s2.sum += 1; s2.worst = 1; s2.where = "L" + std::to_string(il) + " p" + std::to_string(pos); }
    }
    // weights for llama.cpp's choice, from ruby's probabilities
    std::vector<float> wsel(k);
    double ws = 0;
    for (int j = 0; j < k; ++j) ws += wsel[j] = pr[theirs[j]];
    for (float& v : wsel) v = (float) (v / std::max(ws, 6.103515625e-5));
    if (auto* r = D.find(pos, L("ffn_moe_weights_norm", il))) cmp("router.weights", il, pos, wsel, r->f(), k);
    // experts: llama.cpp's ids and weights
    const DumpRec& wref = D.get(pos, L("ffn_moe_weights_norm", il));
    const auto& tg = W.t(blk(il, "ffn_gate_exps.weight"));
    const auto& tu = W.t(blk(il, "ffn_up_exps.weight"));
    const auto& td = W.t(blk(il, "ffn_down_exps.weight"));
    Buf g(ff), u(ff), h(ff), dn(ne), acc(ne);
    std::vector<float> G(ff * k), U(ff * k), H(ff * k), DN((size_t) ne * k), WT((size_t) ne * k);
    if (g_pool) {   // ruby's CPU path: llama.cpp's CPU backend, bit for bit
        const auto mat = [&](const char* nm) {
            const auto& t = W.t(blk(il, nm));
            return ruby::cpu::ExpertMat::of(t, W.gguf().data(t));
        };
        g_pool->ffn(mat("ffn_gate_exps.weight"), mat("ffn_up_exps.weight"), mat("ffn_down_exps.weight"), in.f(),
                    theirs.data(), k, DN.data());
        G = g_pool->last_gate();
        U = g_pool->last_up();
        H = g_pool->last_swiglu();
        for (int j = 0; j < k; ++j)
            for (int d = 0; d < ne; ++d) WT[(size_t) j * ne + d] = DN[(size_t) j * ne + d] * wref.f()[j];
        if (auto* r = D.find(pos, L("ffn_moe_gate", il))) exact("cpu.gate_bits_mismatch", il, pos, G, r->f(), (int64_t) ff * k);
        if (auto* r = D.find(pos, L("ffn_moe_up", il))) exact("cpu.up_bits_mismatch", il, pos, U, r->f(), (int64_t) ff * k);
        if (auto* r = D.find(pos, L("ffn_moe_swiglu", il))) exact("cpu.swiglu_bits_mismatch", il, pos, H, r->f(), (int64_t) ff * k);
        if (auto* r = D.find(pos, L("ffn_moe_down", il))) exact("cpu.down_bits_mismatch", il, pos, DN, r->f(), (int64_t) ne * k);
    } else
    for (int j = 0; j < k; ++j) {
        const int e = theirs[j];
        matvec(tg, W.expert(blk(il, "ffn_gate_exps.weight"), e, 0), ff, x.p, g.p, Side::Cpu);
        matvec(tu, W.expert(blk(il, "ffn_up_exps.weight"), e, 1), ff, x.p, u.p, Side::Cpu);
        ruby::k::swiglu(g.p, u.p, h.p, ff, 0);
        matvec(td, W.expert(blk(il, "ffn_down_exps.weight"), e, 2), ne, h.p, dn.p, Side::Cpu);
        auto gh = g.host(), uh = u.host(), hh = h.host(), dh = dn.host();
        std::copy(gh.begin(), gh.end(), G.begin() + (size_t) j * ff);
        std::copy(uh.begin(), uh.end(), U.begin() + (size_t) j * ff);
        std::copy(hh.begin(), hh.end(), H.begin() + (size_t) j * ff);
        std::copy(dh.begin(), dh.end(), DN.begin() + (size_t) j * ne);
        for (int d = 0; d < ne; ++d) WT[(size_t) j * ne + d] = dh[d] * wref.f()[j];
    }
    if (auto* r = D.find(pos, L("ffn_moe_gate", il))) cmp("moe.gate", il, pos, G, r->f(), (int64_t) ff * k);
    if (auto* r = D.find(pos, L("ffn_moe_up", il))) cmp("moe.up", il, pos, U, r->f(), (int64_t) ff * k);
    if (auto* r = D.find(pos, L("ffn_moe_swiglu", il))) cmp("moe.swiglu", il, pos, H, r->f(), (int64_t) ff * k);
    if (auto* r = D.find(pos, L("ffn_moe_down", il))) cmp("moe.down", il, pos, DN, r->f(), (int64_t) ne * k);
    std::vector<float> mo(ne, 0.0f);
    for (int j = 0; j < k; ++j)
        for (int d = 0; d < ne; ++d) mo[d] += WT[(size_t) j * ne + d];
    if (auto* r = D.find(pos, L("ffn_moe_out", il))) cmp("moe.out", il, pos, mo, r->f(), ne);
    // shared expert
    const int fs = hp.n_ff_shexp;
    Buf sg(fs), su(fs), sh(fs), sd(ne), sgate(1);
    matvec(W, blk(il, "ffn_gate_shexp.weight"), x.p, sg.p);
    matvec(W, blk(il, "ffn_up_shexp.weight"), x.p, su.p);
    if (auto* r = D.find(pos, L("ffn_gate", il))) cmp("shexp.gate", il, pos, sg, *r);
    if (auto* r = D.find(pos, L("ffn_up", il))) cmp("shexp.up", il, pos, su, *r);
    ruby::k::swiglu(sg.p, su.p, sh.p, fs, 0);
    matvec(W, blk(il, "ffn_down_shexp.weight"), sh.p, sd.p);
    if (auto* r = D.find(pos, L("ffn_shexp", il))) {
        cmp("shexp.down", il, pos, sd, *r);
        Buf sw = from(D.get(pos, L("ffn_swiglu", il)));
        Buf sd2(ne);
        matvec(W, blk(il, "ffn_down_shexp.weight"), sw.p, sd2.p);
        cmp("shexp.down(their input)", il, pos, sd2, *r);
    }
    matvec(W, blk(il, "ffn_gate_inp_shexp.weight"), x.p, sgate.p);
    if (auto* r = D.find(pos, L("shared_expert_gate", il))) cmp("shexp.gate_logit", il, pos, sgate, *r);
    const float sgv = 1.0f / (1.0f + std::exp(-sgate.host()[0]));
    std::vector<float> sdh = sd.host(), fo(ne);
    for (int d = 0; d < ne; ++d) fo[d] = mo[d] + sdh[d] * sgv;
    if (auto* r = D.find(pos, L("ffn_out", il))) cmp("ffn.out", il, pos, fo, r->f(), ne);
}

// ---- PLE (one layer): returns the layer's new residual [n_embd x hc]
Buf ple_layer(Weights& W, const ruby::HParams& hp, Buf& hist, const ruby::OracleDump& D, int il, int pos) {
    const int ne = hp.n_embd, hc = hp.hc, hd = ne * hc;
    Buf hidden = from(D.get(pos, L("l_last", il - 1)));
    Buf emb = from(D.get(pos, "ple_embd"));
    Buf key(hd), val(ne), kn(hd), qn(hd);
    matvec(W, blk(il, "ple_key.weight"), emb.p, key.p);
    matvec(W, blk(il, "ple_value.weight"), emb.p, val.p);
    ruby::k::rms_norm(key.p, W.f(blk(il, "ple_norm_key.weight")), kn.p, ne, hc, hp.eps, true, 1.0f, 0);
    ruby::k::rms_norm(hidden.p, W.f(blk(il, "ple_norm_query.weight")), qn.p, ne, hc, hp.eps, true, 1.0f, 0);
    std::vector<float> kh = kn.host(), qh = qn.host(), gate(hc);
    for (int c = 0; c < hc; ++c) {
        float s = 0;
        for (int d = 0; d < ne; ++d) s += kh[c * ne + d] * qh[c * ne + d];
        s /= std::sqrt((float) ne);
        const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
        const float sg = s > 0 ? 1.0f : s < 0 ? -1.0f : 0.0f;
        gate[c] = 1.0f / (1.0f + std::exp(-sg * mag));
    }
    if (auto* r = D.find(pos, L("ple_gate", il))) cmp("ple.gate", il, pos, gate, r->f(), hc);
    Buf gb(gate.data(), hc), gated(hd);
    std::vector<float> vh = val.host(), gv(hd);
    for (int c = 0; c < hc; ++c)
        for (int d = 0; d < ne; ++d) gv[c * ne + d] = vh[d] * gate[c];
    if (auto* r = D.find(pos, L("ple_gated_value", il))) cmp("ple.gated", il, pos, gv, r->f(), hd);
    Buf gvb(gv.data(), hd), nrm(hd), conv(hd), conv_s(hd);
    ruby::k::rms_norm(gvb.p, W.f(blk(il, "ple_norm_conv.weight")), nrm.p, ne, hc, hp.eps, true, 1.0f, 0);
    ruby::k::dconv_step(hist.p, nrm.p, W.f(blk(il, "ple_conv1d.weight")), conv.p, hd, hp.ple_conv, hp.ple_ngram, 0);
    ruby::k::act(ruby::k::Act::Silu, conv.p, conv_s.p, hd, 0);
    if (auto* r = D.find(pos, L("ple_conv_out", il))) cmp("ple.conv_out", il, pos, conv_s, *r);
    Buf out(hd);
    ruby::k::add(hidden.p, gvb.p, out.p, hd, hd, 0);
    ruby::k::add(out.p, conv_s.p, out.p, hd, hd, 0);
    return out;
}

// the PLE rows of a position: llama.cpp's host-side n-gram hash
std::vector<int64_t> ple_rows(const ruby::HParams& hp, const std::vector<int32_t>& toks, int pos) {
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

std::pair<int, int> range(const std::string& s) {
    const size_t d = s.find('-');
    if (d == std::string::npos) return {std::atoi(s.c_str()), std::atoi(s.c_str())};
    return {std::atoi(s.substr(0, d).c_str()), std::atoi(s.substr(d + 1).c_str())};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: ruby-check model.gguf dump_dir [--layers a-b] [--pos a-b] [--csv file] [--verbose]\n");
        return 2;
    }
    std::pair<int, int> layers{0, 1 << 20}, poss{0, 1 << 20};
    bool attn_only = false;
    std::string csv;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) layers = range(argv[++i]);
        else if (!std::strcmp(argv[i], "--pos") && i + 1 < argc) poss = range(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else if (!std::strcmp(argv[i], "--verbose")) g_verbose = true;
        // only the attention layers (their caches from every position's dumped input hc_mixed): long QSA dumps
        else if (!std::strcmp(argv[i], "--attn-only")) attn_only = true;
        else if (!std::strcmp(argv[i], "--cpu-experts") && i + 1 < argc) {
            static ruby::cpu::ExpertPool pool(std::atoi(argv[++i]));
            g_pool = &pool;
        }
    }
    try {
        ruby::Gguf g(argv[1]);
        g.map();
        const ruby::HParams hp = ruby::read_hparams(g);
        const std::string dir = argv[2];
        std::printf("reading %s/dump.bin ...\n", dir.c_str());
        ruby::OracleDump D(dir + "/dump.bin");
        std::vector<int32_t> toks;
        {
            std::ifstream tf(dir + "/tokens.tsv");
            std::string line;
            std::getline(tf, line);
            while (std::getline(tf, line)) {
                std::istringstream is(line);
                int p, t;
                is >> p >> t;
                toks.push_back(t);
            }
        }
        if (!csv.empty()) g_csv = std::fopen(csv.c_str(), "w");
        if (g_csv) std::fprintf(g_csv, "check,layer,pos,rel_l2\n");
        Weights W(g);
        const int nl = hp.n_layer, ne = hp.n_embd, hc = hp.hc;
        std::vector<ruby::k::Act> unused;
        std::map<int, GdnState> gdn;
        for (int il = 0; il < nl; ++il)
            if (hp.recurrent[il]) {
                gdn[il].S = Buf((int64_t) hp.ssm_v_heads * hp.ssm_state * hp.ssm_state);
                gdn[il].conv = Buf((int64_t) hp.conv_dim() * (hp.ssm_conv - 1));
            }
        std::map<int, KvCache> kvc;
        const int max_t = D.max_pos() + 1;
        for (int il = 0; il < nl; ++il)
            if (!hp.recurrent[il]) {
                kvc[il].K = Buf((int64_t) max_t * hp.n_head_kv * hp.head_dim);
                kvc[il].V = Buf((int64_t) max_t * hp.n_head_kv * hp.head_dim);
                if (hp.compress_ratio[il] > 0 && hp.idx_top_k > 0 && g.find(blk(il, "indexer.q_proj.weight")) &&
                    !(std::getenv("RUBY_QSA") && std::atoi(std::getenv("RUBY_QSA")) == 0)) {
                    KvCache& c = kvc[il];
                    const int kp = hp.compress_ratio[il];
                    c.qsa = true;
                    c.stride = max_t / kp + 1;
                    c.KR = Buf((int64_t) max_t * hp.idx_dim);
                    c.KP = Buf((int64_t) c.stride * hp.idx_dim);
                    c.score = Buf(c.stride);
                    c.tmp = Buf(hp.idx_dim);
                    CK(cudaMalloc(&c.sel, (size_t) c.stride));
                    CK(cudaMalloc(&c.dpos, 64));
                }
            }
        Buf ple_hist((int64_t) (hp.ple_conv - 1) * hp.ple_ngram * ne * hc);
        const int last = std::min(D.max_pos(), poss.second);
        std::printf("positions 0..%d (checks from %d), layers %d..%d\n", last, poss.first, layers.first,
                    std::min(layers.second, nl - 1));
        for (int pos = 0; pos <= last && attn_only; ++pos) {
            const bool chk = pos >= poss.first;
            const bool v = g_verbose;
            g_verbose = g_verbose && chk;
            for (int il = 0; il < nl; ++il) {
                if (hp.recurrent[il]) continue;
                if (!D.find(pos, L("hc_mixed", il))) {
                    std::fprintf(stderr, "position %d: no hc_mixed-%d (the caches need every position)\n", pos, il);
                    return 1;
                }
                const bool do_layer = chk && il >= layers.first && il <= layers.second;
                FILE* c = g_csv;
                auto saved = g_stats;
                auto saved_order = g_order;
                if (!do_layer) { g_verbose = false; g_csv = nullptr; }
                attn_layer(W, hp, kvc[il], D, il, pos);
                if (!do_layer) { g_stats = saved; g_order = saved_order; g_csv = c; }
                g_verbose = v && chk;
            }
            g_verbose = v;
            if (pos % 256 == 0) { std::fprintf(stderr, "\rpos %d", pos); std::fflush(stderr); }
        }
        for (int pos = 0; pos <= last && !attn_only; ++pos) {
            if (!D.find(pos, "logits")) { std::fprintf(stderr, "position %d is not in the dump: the recurrence needs every position from 0\n", pos); return 1; }
            const bool chk = pos >= poss.first;
            const int64_t keep_verbose = g_verbose;
            g_verbose = g_verbose && chk;
            // token embedding and PLE rows
            if (chk) {
                const auto& te = g.get("token_embd.weight");
                const size_t rb = row_bytes(te);
                void* d;
                CK(cudaMalloc(&d, rb));
                CK(cudaMemcpy(d, g.data(te) + rb * (size_t) toks[pos], rb, cudaMemcpyHostToDevice));
                Buf e(ne);
                ruby::k::dequant((int) te.type, d, 1, ne, rb, e.p, 0);
                CK(cudaFree(d));
                cmp("embed", -1, pos, e, D.get(pos, "model.input_embed"));
                const auto& pt = g.get("per_layer_token_embd.weight");
                const size_t prb = row_bytes(pt);
                const auto rows = ple_rows(hp, toks, pos);
                std::vector<uint8_t> stage(prb * rows.size());
                for (size_t h = 0; h < rows.size(); ++h) std::memcpy(&stage[h * prb], g.data(pt) + prb * (size_t) rows[h], prb);
                CK(cudaMalloc(&d, stage.size()));
                CK(cudaMemcpy(d, stage.data(), stage.size(), cudaMemcpyHostToDevice));
                Buf pe((int64_t) rows.size() * pt.ne[0]);
                ruby::k::dequant((int) pt.type, d, (int64_t) rows.size(), pt.ne[0], prb, pe.p, 0);
                CK(cudaFree(d));
                cmp("ple.embd", -1, pos, pe, D.get(pos, "ple_embd"));
            }
            for (int il = 0; il < nl; ++il) {
                const bool do_layer = chk && il >= layers.first && il <= layers.second;
                // the recurrences always run (their state must see every position)
                Buf X;
                if (il == hp.ple_layer) {
                    X = ple_layer(W, hp, ple_hist, D, il, pos);
                } else if (il == 0) X = from(D.get(pos, "hc_init"));
                else X = from(D.get(pos, L("l_last", il - 1)));
                {   // the recurrences always run: their state must see every position; checks only where asked
                    const bool v = g_verbose;
                    FILE* c = g_csv;
                    auto saved = g_stats;
                    auto saved_order = g_order;
                    if (!do_layer) { g_verbose = false; g_csv = nullptr; }
                    if (hp.recurrent[il]) gdn_layer(W, hp, gdn[il], D, il, pos);
                    else attn_layer(W, hp, kvc[il], D, il, pos);
                    if (!do_layer) { g_stats = saved; g_order = saved_order; g_csv = c; g_verbose = v; }
                }
                if (!do_layer) continue;
                // attention mixer, block output, combine
                HcOut am = hc_mix(W, hp, X.p, blk(il, "hc_attn_norm.weight"), blk(il, "hc_attn_down_inject.weight"),
                                  blk(il, "hc_attn_up.weight"), true, Side::Gpu, D, il, pos, 0, "hc_attn");
                const bool rec = hp.recurrent[il];
                const DumpRec& bo = rec ? D.get(pos, L("linear_attn_out", il))
                                        : D.get(pos, L("attn_output", il), D.count(pos, L("attn_output", il)) - 1);
                const DumpRec& inj0 = D.get(pos, L("hc_inject", il), 0);
                Buf bob = from(bo), injb = from(inj0), comb((int64_t) ne * hc);
                ruby::k::hc_post(X.p, bob.p, injb.p, comb.p, ne, hc, 0);
                cmp("hc_attn.combine", il, pos, comb, D.get(pos, L("hc_combine", il)));
                // FFN mixer, MoE, combine
                Buf Xf = from(D.get(pos, L("hc_combine", il)));
                hc_mix(W, hp, Xf.p, blk(il, "hc_ffn_norm.weight"), blk(il, "hc_ffn_down_inject.weight"),
                       blk(il, "hc_ffn_up.weight"), true, Side::Gpu, D, il, pos, 1, "hc_ffn");
                moe_layer(W, hp, D, il, pos);
                Buf fo = from(D.get(pos, L("ffn_out", il))), inj1 = from(D.get(pos, L("hc_inject", il), 1)),
                    ll((int64_t) ne * hc);
                ruby::k::hc_post(Xf.p, fo.p, inj1.p, ll.p, ne, hc, 0);
                cmp("hc_ffn.combine", il, pos, ll, D.get(pos, L("l_last", il)));
            }
            // head: final mixer (no inject) and logits
            if (chk && layers.second >= nl - 1) {
                Buf X = from(D.get(pos, L("l_last", nl - 1)));
                HcOut hm = hc_mix(W, hp, X.p, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
                                  false, Side::Gpu, D, -1, pos, 0, "head");
                cmp("head.result_norm", -1, pos, hm.mixed, D.get(pos, "result_norm"));
                Buf rn = from(D.get(pos, "result_norm"));
                Buf lg(hp.n_vocab);
                matvec(W, "output.weight", rn.p, lg.p);
                const DumpRec& ref = D.get(pos, "logits");
                cmp("head.logits", -1, pos, lg, ref);
                std::vector<float> lh = lg.host();
                const int a = (int) (std::max_element(lh.begin(), lh.end()) - lh.begin());
                const int b = (int) (std::max_element(ref.f(), ref.f() + ref.n()) - ref.f());
                const std::string key = "head.argmax_diff";
                if (!g_stats.count(key)) g_order.push_back(key);
                Stat& s = g_stats[key];
                ++s.n;
                if (a != b) { s.sum += 1; s.worst = 1; s.where = "p" + std::to_string(pos); }
            }
            g_verbose = keep_verbose;
            std::printf("\rpos %d done", pos);
            std::fflush(stdout);
        }
        std::printf("\n\n%-28s %6s %10s %10s  %s\n", "check", "n", "mean", "worst", "worst at");
        for (const std::string& k : g_order) {
            const Stat& s = g_stats[k];
            const bool count = k.find("mismatch") != std::string::npos || k.find("diff") != std::string::npos;
            if (count) std::printf("%-28s %6d %10.0f %10s  %s\n", k.c_str(), s.n, s.sum, "(count)", s.where.c_str());
            else std::printf("%-28s %6d %10.2e %10.2e  %s\n", k.c_str(), s.n, s.sum / std::max(1, s.n), s.worst, s.where.c_str());
        }
        if (g_csv) std::fclose(g_csv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-check: %s\n", e.what());
        return 1;
    }
    return 0;
}
