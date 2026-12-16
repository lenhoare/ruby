// ruby.cpp decode engine, phase 1: the reference kernels batched over the window, every decision on the device.
// See engine.hpp. Per-token arithmetic is Forward's (Numerics::Llama), so the engine is bit-exact with it.
#include "engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <chrono>
#include <cstdio>
#include <thread>

#include <immintrin.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cuda_runtime.h>

#include "cpu/cpu_experts.hpp"
#include "expert_policy.hpp"
#include "kernels/engine_k.hpp"
#include "kernels/mmv.hpp"
#include "kernels/mmvq.hpp"
#include "kernels/mmvk.hpp"
#include "kernels/tgemm.hpp"
#include "kernels/mmq_port.hpp"
#include "kernels/ops.hpp"

namespace ruby {
namespace {
const int32_t kDraftVocab[] = {
#include "data/draft_vocab_mixed32k.inc"
};
}  // namespace

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("engine: ") + what + ": " + cudaGetErrorString(e));
}
size_t row_bytes(const GTensor& t) {
    const auto sz = gtype_size(t.type);
    return (size_t) (t.ne[0] / sz.block_elems) * sz.block_bytes;
}
size_t al(size_t b) { return (b + 255) & ~(size_t) 255; }

struct Arena {
    char* base = nullptr;
    size_t cap = 0, at = 0;
    void init(size_t bytes) { ck(cudaMalloc(&base, bytes), "arena"); cap = bytes; }
    ~Arena() { if (base) cudaFree(base); }
    void* raw(size_t bytes) {
        const size_t b = al(bytes);
        if (at + b > cap) { std::fprintf(stderr, "arena: %zu + %zu > %zu\n", at, b, cap); throw std::runtime_error("engine: arena exhausted"); }
        void* p = base + at;
        at += b;
        return p;
    }
    float* f(int64_t n) { return (float*) raw((size_t) n * 4); }
    int* i(int64_t n) { return (int*) raw((size_t) n * 4); }
    const void** p(int64_t n) { return (const void**) raw((size_t) n * sizeof(void*)); }
};

constexpr int kMaxW = 4;

}  // namespace

struct Engine::Impl {
    const Model& m;
    const HParams& hp;
    EngineOptions o;
    int Wn;   // the window
    cudaStream_t st = nullptr;
    cudaStream_t st_side = nullptr;   // the shared expert's branch (forked from st, joined before the combine)
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    // tier-swap copies (experts landing a window later, into slots nobody reads meanwhile) on their own branch, off
    // the layer's critical path; joined at the end of verify()
    cudaStream_t st_tier = nullptr;
    cudaEvent_t ev_tfork = nullptr, ev_tjoin = nullptr;
    bool tier_open = false;
    // the streamed experts' copies on their own branch: the resident experts' gate/up run meanwhile
    cudaStream_t st_copy = nullptr;
    cudaEvent_t ev_cfork = nullptr, ev_cjoin = nullptr;
    bool copy_side = !std::getenv("RUBY_COPY_SIDE") || std::atoi(std::getenv("RUBY_COPY_SIDE")) != 0;
    bool tier_side = !std::getenv("RUBY_TIER_SIDE") || std::atoi(std::getenv("RUBY_TIER_SIDE")) != 0;
    bool shexp_side = !std::getenv("RUBY_SHEXP_SIDE") || std::atoi(std::getenv("RUBY_SHEXP_SIDE")) != 0;
    Arena A;
    std::vector<void*> owned, owned_host;
    std::map<const void*, const float*> fcache;
    // activation images (Q8_1 for the GPU's quantized mat-vecs, Q8_K for the experts' CPU arithmetic) of an input
    // already quantized this round: several mat-vecs read the same x (arena buffers are written once a round)
    std::map<std::pair<const float*, int64_t>, const float*> q81c, q8kc;
    std::map<std::pair<const float*, int64_t>, const void*> q81b;   // Q8_1 block images (mmvq)
    std::map<std::pair<const float*, int64_t>, std::pair<const void*, const float*>> tgc;   // fp16 images (tgemm)
    // wide prefill on tensor cores (RUBY_TC=0: the exact mat-vecs): quantized weights, >= tc_min columns
    bool tc = false, tc_exp = false, tc_mmq = false;   // (RUBY_TC bits: 1 dense, 2 experts, 4 llama.cpp's MMQ where it has the type)
    std::map<const void*, const void* const*> mmq_tab;   // a dense weight's one-entry device pointer table
    const void* const* mmq_tab_of(const void* w) {
        auto it = mmq_tab.find(w);
        if (it != mmq_tab.end()) return it->second;
        const void** d = keep<const void*>(1);
        ck(cudaMemcpy((void*) d, &w, sizeof(void*), cudaMemcpyHostToDevice), "mmq table");
        return mmq_tab[w] = d;
    }
    // y[c][nrows] via MMQ: dense (off null) or experts (jobs' CSR, activation row job / x_div)
    void mmq_mm(int type, const void* const* tab, int ts, int64_t nrows, int64_t K, size_t rb, const float* x, const int* off,
                const int* jobs, int nexp, int ncols, int x_div, float* y, float* y2 = nullptr) {
        const int J = k::mmq_pick_J(type, nrows, off ? (ncols + nexp - 1) / nexp * 3 / 2 : ncols);
        void* yq = A.raw(k::mmq_y_bytes(ncols, K));
        void* sc = A.raw(k::mmq_scratch_bytes(ncols, off ? nexp : 1));
        k::MmqCall c;
        c.tab = tab; c.ts = ts; c.nrows = nrows; c.row_bytes = rb; c.dst = y; c.dst2 = y2;
        if (!off && nrows <= 1024) {   // few row tiles: split K (partials summed)
            c.split_max = 8;
            c.split_tmp = A.f((int64_t) c.split_max * ncols * nrows);
        }
        k::mmq_prepare(type, x, K, off, jobs, off ? nexp : 1, ncols, x_div, J, yq, sc, c, st);
        k::mmq_run(type, J, c, st);
    }
    static constexpr int tc_min = 16;
    // fast decode: the non-exact decode kernels (RUBY_TC=0 or RUBY_DEC_FAST=0: the exact ones, for lockstep)
    const bool dec_fast = (!std::getenv("RUBY_TC") || std::atoi(std::getenv("RUBY_TC")) != 0) &&
                          (!std::getenv("RUBY_DEC_FAST") || std::atoi(std::getenv("RUBY_DEC_FAST")) != 0);
    std::pair<const void*, const float*> tg_img(const float* x, int64_t K, int nt) {
        const auto key = std::make_pair(x, K * nt);
        auto it = tgc.find(key);
        if (it == tgc.end()) {
            void* h = A.raw(k::tgemm_act_bytes(nt, K));
            float* sc = A.f(nt);
            k::tgemm_prep(x, nt, K, h, sc, st);
            it = tgc.emplace(key, std::make_pair((const void*) h, (const float*) sc)).first;
        }
        return it->second;
    }
    bool tc_ok(const GTensor& t, int nt) const {
        const int type = (int) t.type;
        return tc && nt >= tc_min && t.ne[0] % k::tgemm_k_align() == 0 &&
               (k::mmvq_supported(type) || k::uses_q8_1(type) || t.type == GType::BF16 || t.type == GType::F16) &&
               k::tgemm_supported(type);
    }
    std::map<std::pair<const float*, int64_t>, const int8_t*> q8kic;   // Q8_K integer images (mmvk)
    bool mmvk_shared = !std::getenv("RUBY_MMVK_SHARED") || std::atoi(std::getenv("RUBY_MMVK_SHARED")) != 0;
    // decode small-kernel fusions (bit-identical): the MoE input's Q8_K image by hc_pre, the combine into hc_post
    bool fuse_small = !std::getenv("RUBY_FUSE_SMALL") || std::atoi(std::getenv("RUBY_FUSE_SMALL")) != 0;
    struct PostFuse { const float* res = nullptr; const float* inj = nullptr; int64_t is = 0; float* X = nullptr; } post_fuse;
    bool post_norm = std::getenv("RUBY_POSTNORM") && std::atoi(std::getenv("RUBY_POSTNORM")) != 0;   // neutral: hc x R blocks only
    bool publish_fused = !std::getenv("RUBY_PUBFUSE") || std::atoi(std::getenv("RUBY_PUBFUSE")) != 0;
    unsigned* d_pubcnt = nullptr;   // per layer: the router-publish kernel's finished-rows counter
    bool gate_up_merge = !std::getenv("RUBY_GATEUP") || std::atoi(std::getenv("RUBY_GATEUP")) != 0;
    bool q81_fold = !std::getenv("RUBY_Q81FOLD") || std::atoi(std::getenv("RUBY_Q81FOLD")) != 0;
    // the Q8_1 image of y [n] for the matvecs that read y, written by y's producer kernel (null: none; the matvec then
    // quantizes y itself). Registered in q81b, so mvt / mv2 find it.
    void* q81_for(const float* y, int64_t n) {
        if (!q81_fold || n % 32) return nullptr;
        void* q = A.raw(k::q8_1_blocks_bytes(n));
        q81b[std::make_pair(y, n)] = q;
        return q;
    }
    void reset() { A.at = 0; q81c.clear(); q8kc.clear(); q81b.clear(); tgc.clear(); q8kic.clear(); }
    // state
    std::map<int, float*> S, conv, logk, logd, logg, convlog;
    std::map<int, uint16_t*> K, V;   // the fp16 KV cache
    std::map<int, float*> KR, KP;   // QSA layers: raw indexer keys [ctx][D], pooled keys [ctx / kpool][D]
    bool qsa_on = !std::getenv("RUBY_QSA") || std::atoi(std::getenv("RUBY_QSA")) != 0;   // 0: dense (the old engine)
    int qsa_kp = 0;
    bool qsa(int il) const {
        const Layer& L = m.layers()[il];
        return qsa_on && L.idx_q.t && L.idx_k.t && hp.compress_ratio[il] > 0 && hp.idx_top_k > 0;
    }
    float *ple_hist = nullptr, *ple_log = nullptr;
    int* d_wcommit = nullptr;   // a full window (Wn): the commit of a wide chunk after a layer's first (wide_cm)
    int* wide_cm = nullptr;     // set in wide prefill: the commit pointer for this segment (d_commit or d_wcommit)
    int* cm() const { return wide_cm ? wide_cm : d_commit; }
    int *d_commit, *d_pos, *d_p0, *d_a, *d_dpos, *d_gen, *d_toks, *d_win, *d_vpos, *d_mtok, *d_mpos, *d_am;
    float *h_win, *logits_win, *mtp_h, *h_sel, *h_prev, *h_cat;
    std::vector<const void**> d_etab;   // per layer [n_expert][3] device pointers (null = not resident)
    // mapped host memory
    void* tok_dev = nullptr;   // the embedding table, pinned
    int *ring_h = nullptr, *ring_d = nullptr;
    volatile int *ringn_h = nullptr, *ringn_d = nullptr;
    int ring_cap = 0;
    // white-box signals (o.signals): per-row stats, the signal ring beside the token ring, the span state, the
    // routing histogram, the trunk layers' routing of the last window
    bool sig_on = false;
    k::SigRow* d_sigrow = nullptr;
    k::SigTok *sig_h = nullptr, *sig_d = nullptr;
    k::SigState* d_sigst = nullptr;
    unsigned* d_hist = nullptr;
    int* d_winids = nullptr;
    // white-box probes (o.probe_layers): slot per trunk layer (-1: none), the last verify's rows, the live ring
    std::vector<int> probe_slot;
    int probe_n = 0, probe_cap = 0;
    float* d_probe = nullptr;
    uint16_t *probe_h = nullptr, *probe_d = nullptr;
    struct Box { k::BoxHead* h = nullptr; k::BoxHead* d = nullptr; char* ph = nullptr; char* pd = nullptr; };
    Box ple_box;
    std::vector<Box> moe_box;
    size_t mx_off = 0, mids_off = 0, mcpu_off = 0, mres_off = 0, pt_off = 0, prow_off = 0, ple_prb = 0;
    // the CPU side
    int* d_limit = nullptr;
    int *d_stop = nullptr, *d_eog = nullptr, n_eog = 0;
    k::SampleParams* d_samp = nullptr;
    bool sampled = false;            // verify samples (else argmax); a change re-captures the graphs
    volatile int *abort_h = nullptr, *abort_d = nullptr;   // the host's stop request (mapped)
    bool hprev_ready = false;        // h_prev already holds h_{pos-1} (a loaded snapshot)
    std::vector<std::pair<void*, size_t>> fixed_state;   // per-sequence state of fixed size (snapshots, reset)
    cudaGraphExec_t g_round = nullptr, g_while = nullptr;
    cudaGraphExec_t g_prefill = nullptr;   // WHILE graph of full prefill passes (no head)
    // the host-driven prefill passes (an extend's first and last, the 1-token extends): graphs by (rows, head),
    // captured on a shape's second use (the first one converts small weights)
    std::map<int, cudaGraphExec_t> g_pass;
    std::set<int> pass_seen;
    void drop_pass_graphs() { for (auto& [k_, g] : g_pass) cudaGraphExecDestroy(g); g_pass.clear(); }
    uint8_t* snap_pin = nullptr;   // pinned bounce buffer for snapshots (pageable copies are slower)
    size_t snap_pin_cap = 0;
    // a deferred snapshot: the state copied to snap_dev (freed once landed: prefill sizes its chunk from free VRAM),
    // then to snap_pin on st_snap, then into snap_pend->data
    Snapshot* snap_pend = nullptr;
    uint8_t* snap_dev = nullptr;
    size_t snap_pend_n = 0;
    cudaStream_t st_snap = nullptr;
    cudaEvent_t ev_snap = nullptr, ev_snap0 = nullptr;
    void snap_land() {
        if (!snap_pend) return;
        ck(cudaEventSynchronize(ev_snap), "snapshot");
        std::memcpy(snap_pend->data.data(), snap_pin, snap_pend_n);
        snap_pend = nullptr;
        cudaFree(snap_dev);
        snap_dev = nullptr;
    }
    uint8_t* snap_bounce(size_t n) {
        if (n > snap_pin_cap) {
            if (snap_pin) cudaFreeHost(snap_pin);
            snap_pin = nullptr;
            snap_pin_cap = 0;
            if (cudaHostAlloc((void**) &snap_pin, n, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); snap_pin = nullptr; return nullptr; }
            snap_pin_cap = n;
        }
        return snap_pin;
    }
    int *d_pf_end = nullptr, *d_zero = nullptr;
    bool pf_graph = !std::getenv("RUBY_PF_GRAPH") || std::atoi(std::getenv("RUBY_PF_GRAPH")) != 0;
    bool pf_head_all = std::getenv("RUBY_PF_HEAD") && std::atoi(std::getenv("RUBY_PF_HEAD")) != 0;   // old: head every pass
    // one prefill pass of R tokens already in d_win at d_pos (no host values): trunk, MTP catch-up, h_prev
    void pf_pass(int R, bool head) {
        const int hd = hp.hc_dim();
        k::round_begin(d_win, R, d_pos, d_vpos, d_toks, st);
        verify(R, head);
        // the MTP catch-up on (token q, h_{q-1}) for the pass's positions (h_{-1} = 0)
        k::copy_rows(h_prev, hd, h_cat, hd, hd, 1, st);
        if (R > 1) k::copy_rows(h_win, hd, h_cat + hd, hd, hd, R - 1, st);
        mtp_pass(R, d_win, d_vpos, h_cat);
        k::copy_rows(h_win + (int64_t) (R - 1) * hd, hd, h_prev, hd, hd, 1, st);
    }
    std::unique_ptr<cpu::ExpertPool> pool;
    std::thread coord, ple_thr;
    std::atomic<bool> quit{false};
    // coordinator statistics (written by the coordinator only; read between rounds)
    struct CTrace { std::vector<double> ple_wait, ple, l0_door, plan, tick; } ct;
    std::vector<const uint8_t*> ple_src;
    bool ple_prefetch = !std::getenv("RUBY_PLE_NOPREFETCH");   // coordinator phase times (us)
    struct CStat { double ple_us = 0, moe_us = 0; int64_t ple_n = 0, moe_n = 0, cpu_layers = 0, cpu_experts = 0;
                   std::vector<double> layer_us; };
    CStat cs;
    // every trunk expert in pinned host memory: the GGUF mapping registered in place (device-mapped, read-only)
    struct Reg { const uint8_t* h; uint64_t n; const uint8_t* d; };
    std::vector<Reg> regs;
    const void* devmap(const void* hp_) const {
        const uint8_t* p = (const uint8_t*) hp_;
        auto it = std::upper_bound(regs.begin(), regs.end(), p, [](const uint8_t* v, const Reg& r) { return v < r.h; });
        if (it == regs.begin() || p >= (it - 1)->h + (it - 1)->n) throw std::runtime_error("engine: host expert not registered");
        --it;
        return it->d + (p - it->h);
    }
    // the expert policy (Strata's rules, ExpertPolicy), run by the coordinator; slot s of the policy = arena slot
    std::unique_ptr<ExpertPolicy> policy;
    struct SlotPtr { const void* g = nullptr; const void* u = nullptr; const void* d = nullptr; };
    std::vector<SlotPtr> slot_ptr;
    char* fetch_area = nullptr;   // streamed (not admitted) experts of the current layer
    size_t fetch_stride = 0, mplan_off = 0;
    static constexpr int kFetchMax = 24;
    std::atomic<bool> prefilling{false};
    // prefill passes run the dynamic policy (misses streamed / on the CPU, fetch admissions, tier swaps: the cache
    // follows the prompt's routing); static = the profile placement, misses all on the CPU (the M3 behaviour)
    bool pf_static = std::getenv("RUBY_PF_STATIC") && std::atoi(std::getenv("RUBY_PF_STATIC")) != 0;
    std::vector<ExpertPolicy::Copy> copy_queue;   // tier-swap copies still to attach to plans (coordinator only)
    size_t copy_quota = 0;
    // lockstep tests: the experts each window token ran on the CPU in the last verify, per layer
    std::vector<std::vector<std::vector<int>>> last_cpu;
    struct PStat { int64_t windows = 0, vram = 0, pcie = 0, cpu = 0, tier_copies = 0; double pcie_bytes = 0;
                   double rows = 0, res_rows = 0, w_rows = 0, w_res = 0; std::vector<double> series; } ps;
    std::FILE* rdump = nullptr;
    // the reduced draft head: the output head's rows of the chosen tokens, gathered
    void* dv_w = nullptr;
    int *d_vmap = nullptr, *d_vidx = nullptr;
    int dv_n = 0;

    Impl(const Model& m_, const EngineOptions& o_) : m(m_), hp(m_.hp()), o(o_), Wn(o_.W) {}
    ~Impl() {
        quit = true;
        if (coord.joinable()) coord.join();
        if (ple_thr.joinable()) ple_thr.join();
        if (st) cudaStreamSynchronize(st);
        if (st_side) cudaStreamSynchronize(st_side);
        if (st_tier) cudaStreamSynchronize(st_tier);
        if (st_copy) cudaStreamSynchronize(st_copy);
        if (g_prefill) cudaGraphExecDestroy(g_prefill);
        drop_pass_graphs();
        if (st_snap) cudaStreamSynchronize(st_snap);
        if (snap_dev) cudaFree(snap_dev);
        if (snap_pin) cudaFreeHost(snap_pin);
        if (g_round) cudaGraphExecDestroy(g_round);
        if (g_while) cudaGraphExecDestroy(g_while);
        for (void* p : owned) cudaFree(p);
        for (void* p : owned_host) cudaFreeHost(p);
        for (const Reg& r : regs) cudaHostUnregister((void*) r.h);
        if (rdump) std::fclose(rdump);
        if (st) cudaStreamDestroy(st);
    }
    template <typename Tp>
    Tp* keep(int64_t n) {
        void* p;
        ck(cudaMalloc(&p, (size_t) n * sizeof(Tp)), "state");
        ck(cudaMemset(p, 0, (size_t) n * sizeof(Tp)), "state");
        owned.push_back(p);
        return (Tp*) p;
    }
    void* mapped(size_t bytes, void** dev) {
        void* h;
        ck(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "mapped alloc");
        std::memset(h, 0, bytes);
        ck(cudaHostGetDevicePointer(dev, h, 0), "mapped pointer");
        owned_host.push_back(h);
        return h;
    }
    Box box(size_t payload) {
        Box b;
        void* d;
        b.h = (k::BoxHead*) mapped(al(sizeof(k::BoxHead)) + payload, &d);
        b.d = (k::BoxHead*) d;
        b.ph = (char*) b.h + al(sizeof(k::BoxHead));
        b.pd = (char*) b.d + al(sizeof(k::BoxHead));
        return b;
    }

    const float* f(const W& w) {
        auto it = fcache.find(w.dev);
        if (it != fcache.end()) return it->second;
        const float* r;
        if (w.type() == GType::F32) r = (const float*) w.dev;
        else {
            float* p = keep<float>(w.t->nelem());
            k::dequant((int) w.type(), w.dev, 1, w.t->nelem(), w.t->nbytes, p, st);
            r = p;
        }
        fcache[w.dev] = r;
        return r;
    }
    // y = W x for nt vectors (Llama numerics: Q8_1 image for quantized weights, as Forward::mv)
    void mvt(const GTensor& t, const void* wd, int64_t nrows, const float* x, float* y, int nt) {
        const int type = (int) t.type;
        const int64_t nc = t.ne[0];
        if (std::getenv("RUBY_MV_LOG") && !k::mmvq_supported(type)) {   // which mat-vecs take the float path
            static std::set<std::string> seen;
            if (seen.insert(t.name).second)
                std::fprintf(stderr, "mv-float %s type %d %lld x %lld nt %d\n", t.name.c_str(), type, (long long) nc,
                             (long long) nrows, nt);
        }
        const float* xin = x;
        if (tc_ok(t, nt) && tc_mmq && k::mmq_supported(type)) {
            mmq_mm(type, mmq_tab_of(wd), 1, nrows, nc, row_bytes(t), x, nullptr, nullptr, 1, nt, 1, y);
            return;
        }
        if (tc_ok(t, nt)) {
            const auto im = tg_img(x, nc, nt);
            k::tgemm(type, wd, nrows, nc, row_bytes(t), im.first, im.second, nt, y, st);
            return;
        }
        if (k::mmvq_supported(type)) {   // llama.cpp's mmvq: int8 Q8_1 blocks, per column bit-identical to it
            const auto key = std::make_pair(x, nc * nt);
            auto it = q81b.find(key);
            if (it == q81b.end()) {
                void* q = A.raw(k::q8_1_blocks_bytes(nc * nt));
                k::act_q8_1_blocks(x, q, nc * nt, st);
                it = q81b.emplace(key, q).first;
            }
            k::mmvq(type, wd, nrows, nc, row_bytes(t), it->second, y, nt, st);   // (wide: column tiles in one launch)
            return;
        }
        if (k::uses_q8_1(type)) {
            const auto key = std::make_pair(x, nc * nt);
            auto it = q81c.find(key);
            if (it == q81c.end()) {
                float* q = A.f(nc * nt);
                k::act_q8_1(x, q, nc * nt, st);
                it = q81c.emplace(key, q).first;
            }
            xin = it->second;
        }
        k::mmv(type, wd, nrows, nc, row_bytes(t), xin, y, nt, st);
    }
    void mv(const W& w, const float* x, float* y, int nt) { mvt(*w.t, w.dev, w.t->nrows(), x, y, nt); }
    // two mat-vecs on the same x: one launch when the weights share type, width and row layout (each row's
    // arithmetic is unchanged), else two
    void mv2(const W& a, float* ya, const W& b, float* yb, const float* x, int nt) {
        const int type = (int) a.type();
        if (std::getenv("RUBY_MV_LOG") && !k::mmvq_supported(type)) {
            static std::set<std::string> seen;
            if (seen.insert(a.t->name).second)
                std::fprintf(stderr, "mv2-float %s + %s type %d/%d %lld x %lld+%lld nt %d\n", a.t->name.c_str(),
                             b.t->name.c_str(), type, (int) b.type(), (long long) a.t->ne[0], (long long) a.t->nrows(),
                             (long long) b.t->nrows(), nt);
        }
        const int64_t nc = a.t->ne[0], na = a.t->nrows(), nb = b.t->nrows();
        const bool same = b.type() == a.type() && b.t->ne[0] == nc && row_bytes(*b.t) == row_bytes(*a.t);
        if (tc_ok(*a.t, nt) || tc_ok(*b.t, nt)) { mv(a, x, ya, nt); mv(b, x, yb, nt); return; }
        if (same && k::mmvq_supported(type)) {
            const auto key = std::make_pair(x, nc * nt);
            auto it = q81b.find(key);
            if (it == q81b.end()) {
                void* q = A.raw(k::q8_1_blocks_bytes(nc * nt));
                k::act_q8_1_blocks(x, q, nc * nt, st);
                it = q81b.emplace(key, q).first;
            }
            const void* w[2] = {a.dev, b.dev};
            const int64_t n[2] = {na, nb};
            float* y[2] = {ya, yb};
            k::mmvq_multi(type, 2, w, n, y, nc, row_bytes(*a.t), it->second, nt, st);
            return;
        }
        if (same && !k::uses_q8_1(type)) {
            k::mmv2(type, a.dev, na, ya, b.dev, nb, yb, nc, row_bytes(*a.t), x, nt, st);
            return;
        }
        mv(a, x, ya, nt);
        mv(b, x, yb, nt);
    }

    int64_t inj_stride = 0;   // the last hc_mix's inject rows: inject[0] + r * inj_stride
    // hyper-connection mixer on R residuals [R][hc][n_embd] -> mixed [R][n_embd]; inject[0] (row 0's) when wanted
    // xn_pre: X's norm already made (hc_post_norm)
    float* hc_mix(const float* X, const W& wn, const W& wdown, const W& wup, int R, float** inject,
                  float* xn_pre = nullptr, bool q8k = false) {   // q8k: also mixed's Q8_K integer image (the MoE's)
        const int ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim(), lr = hp.hc_lr;
        float* xn = xn_pre;
        if (!xn) {
            xn = A.f((int64_t) R * hd);
            k::rms_norm_rows(X, 0, f(wn), hc, xn, 0, ne, R * hc, 1, hp.eps, 1.0f, st, q81_for(xn, (int64_t) R * hd));
        }
        const int64_t nr = wdown.t->nrows();
        float* li = A.f(R * nr);
        mv(wdown, xn, li, R);
        float* lo = A.f((int64_t) R * lr);
        k::scale_silu_rows(li, nr, lo, lr, 1.0f / hc, R, st, q81_for(lo, (int64_t) R * lr));
        if (inject) { inject[0] = li + lr; inj_stride = nr; }
        float* gate = A.f((int64_t) R * hd);
        mv(wup, lo, gate, R);
        float* mixed = A.f((int64_t) R * ne);
        int8_t* kq = nullptr;
        if (q8k && fuse_small && ne % 256 == 0) {
            kq = (int8_t*) A.raw((size_t) R * ne + (size_t) R * ne / 256 * 4);
            q8kic.emplace(std::make_pair((const float*) mixed, (int64_t) R * ne), kq);
        }
        k::hc_pre_rows(xn, gate, mixed, ne, hc, R, st, q81_for(mixed, (int64_t) R * ne), kq);
        return mixed;
    }

    float* gdn(int il, const float* x, int R, int G = 0) {   // G > 0: wide prefill, groups of G
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, kd = hp.key_dim(), vd = hp.value_dim(), cd = hp.conv_dim(), Hv = hp.ssm_v_heads,
                  Hk = hp.ssm_k_heads, Dh = hp.ssm_state;
        const int64_t nq = L.qkv_gate.t->nrows();
        float* qkvz = A.f(R * nq);
        mv(L.qkv_gate, x, qkvz, R);
        float* ba = A.f((int64_t) R * 2 * Hv);
        mv(L.beta_alpha, x, ba, R);
        float* cs = A.f((int64_t) R * cd);
        float* ov = A.f((int64_t) R * vd);   // the q/k norms and the gates are made inside
        if (G > 0) {
            k::conv_chunk_silu(S_conv(il), convlog[il], cm(), qkvz, nq, f(L.conv1d), cs, cd, hp.ssm_conv, R, G, st);
            static const bool tcg = !std::getenv("RUBY_TC_GDN") || std::atoi(std::getenv("RUBY_TC_GDN")) != 0;
            if (tc && tcg && Dh == 128)   // wide prefill: the chunkwise form
                k::gdn_chunked(S[il], logk[il], logd[il], logg[il], cm(), cs, cd, kd, ba, f(L.dt_bias), f(L.a), ov, Hv, Hk,
                               Dh, R, G, hp.eps / Dh, 1.0f / std::sqrt((float) Dh),
                               A.raw(k::gdn_chunked_scratch(R, Hv, Hk, Dh)), st);
            else
            k::gdn_chunk_fused(S[il], logk[il], logd[il], logg[il], cm(), cs, cd, kd, ba, f(L.dt_bias), f(L.a), ov, Hv,
                               Hk, Dh, R, G, hp.eps / Dh, 1.0f / std::sqrt((float) Dh), st);
        } else {
            k::conv_window_silu(S_conv(il), convlog[il], d_commit, qkvz, nq, f(L.conv1d), cs, cd, hp.ssm_conv, R, st);
            k::gdn_window_fused(S[il], logk[il], logd[il], logg[il], d_commit, cs, cd, kd, ba, f(L.dt_bias), f(L.a), ov, Hv,
                                Hk, Dh, R, hp.eps / Dh, 1.0f / std::sqrt((float) Dh), st, dec_fast);
        }
        float* fin = A.f((int64_t) R * vd);
        k::gated_norm(ov, f(L.ssm_norm), qkvz + cd, nq, Hv, fin, Dh, Hv * R, hp.eps, st, q81_for(fin, (int64_t) R * vd));
        float* out = A.f((int64_t) R * ne);
        mv(L.ssm_out, fin, out, R);
        return out;
    }
    float* S_conv(int il) { return conv[il]; }

    float* attn(int il, const float* x, int R, const int* posarr, int sub = 0) {   // sub: the indexer and attention in row groups
        const Layer& L = m.layers()[il];
        const int H = hp.n_head, Hkv = hp.n_head_kv, Dh = hp.head_dim, ne = hp.n_embd;
        const int64_t qn_ = (int64_t) H * Dh, kv = (int64_t) Hkv * Dh;
        float* qf = A.f(R * qn_ * 2);
        mv(L.wq, x, qf, R);
        float *q = A.f(R * qn_), *g = A.f(R * qn_), *qn = A.f(R * qn_);
        k::copy_rows(qf, 2 * Dh, q, Dh, Dh, R * H, st);
        k::copy_rows(qf + Dh, 2 * Dh, g, Dh, Dh, R * H, st);
        k::rms_norm(q, f(L.q_norm), qn, Dh, R * H, hp.eps, false, 1.0f, st);
        float *kr = A.f(R * kv), *vr = A.f(R * kv), *kn = A.f(R * kv);
        mv2(L.wk, kr, L.wv, vr, x, R);
        k::rms_norm(kr, f(L.k_norm), kn, Dh, R * Hkv, hp.eps, false, 1.0f, st);
        k::rope_neox_rows(qn, qn_, H, Dh, hp.rope_dims, posarr, hp.rope_base, R, st);
        k::rope_neox_rows(kn, kv, Hkv, Dh, hp.rope_dims, posarr, hp.rope_base, R, st);
        k::kv_store_rows_h(kn, K[il], posarr, kv, R, st);
        k::kv_store_rows_h(vr, V[il], posarr, kv, R, st);
        const int sb = sub > 0 ? sub : R;
        // wide prefill on tensor cores: the selection per pass's rows as before, attention over all R rows at once
        static const bool tca_env = !std::getenv("RUBY_TC_ATTN") || std::atoi(std::getenv("RUBY_TC_ATTN")) != 0;
        const bool tca = tc && tca_env && sub > 0 && Dh == 256 && H == 8 * Hkv;
        const int sbr = tca ? R : sb;   // rows the selection arrays hold
        k::QsaSel qs;
        float *kri = nullptr, *qi = nullptr, *qtmp = nullptr, *qsc = nullptr;
        int* qip = nullptr;
        const int Di = hp.idx_dim, Hi = hp.idx_heads;
        if (qsa(il)) {   // the indexer: keys stored and pooled, the selection of rows past the budget
            kri = A.f((int64_t) R * Di);
            qi = A.f((int64_t) R * Hi * Di);
            mv2(L.idx_k, kri, L.idx_q, qi, x, R);
            qs.kpool = qsa_kp;
            qs.top = hp.idx_top_k / qsa_kp;
            if (const char* e = std::getenv("RUBY_QSA_TOP")) qs.top = std::atoi(e);   // (experiments: pools kept)
            qs.stride = o.max_ctx / qsa_kp + 1;
            uint8_t* sel = (uint8_t*) A.raw((size_t) sbr * qs.stride);
            qs.sel = sel;
            static const bool gather = !std::getenv("RUBY_QSA_GATHER") || std::atoi(std::getenv("RUBY_QSA_GATHER")) != 0;
            if (gather) {   // attention over the listed pools' cells only
                qs.lcap = k::qsa_list_cap(qs.top, qs.stride);
                qs.list = A.i((int64_t) sbr * qs.lcap);
                qs.ucnt = A.i(sbr);
            }
            qtmp = A.f((int64_t) sbr * Di);
            qip = A.i(sbr);
            qsc = A.f((int64_t) sbr * qs.stride);
        }
        float* ov = A.f(R * qn_);
        if (tca) {
            // (a row scores only the pools complete at its position: one selection over the chunk = the per-pass ones)
            static const bool tcq = !std::getenv("RUBY_TC_QSA") || std::atoi(std::getenv("RUBY_TC_QSA")) != 0;
            if (qs.sel)
                k::qsa_select_rows(kri, qi, KR[il], KP[il], f(L.idx_k_norm), f(L.idx_q_norm), posarr, R, Hi, Di,
                                   hp.rope_dims, hp.rope_base, hp.eps, qtmp, qip, qsc, qs, st, tcq);
            k::attention_prefill_h(qn, K[il], V[il], ov, posarr, H, Hkv, Dh, 1.0f / std::sqrt((float) Dh), R, st, qs);
        } else
        for (int b = 0; b < R; b += sb) {   // (one group unless wide: then each the rows of a replaced pass)
            const int n = std::min(sb, R - b);
            if (qs.sel)
                k::qsa_select_rows(kri + (int64_t) b * Di, qi + (int64_t) b * Hi * Di, KR[il], KP[il], f(L.idx_k_norm),
                                   f(L.idx_q_norm), posarr + b, n, Hi, Di, hp.rope_dims, hp.rope_base, hp.eps, qtmp, qip,
                                   qsc, qs, st);
            k::attention_rows_h(qn + (int64_t) b * qn_, K[il], V[il], ov + (int64_t) b * qn_, posarr + b, o.max_ctx, H,
                                Hkv, Dh, 1.0f / std::sqrt((float) Dh), n, st, 8 | (dec_fast ? 16 : 0), qs);
        }
        float* go = A.f(R * qn_);
        k::sigmoid_mul(ov, g, go, R * qn_, st, q81_for(go, R * qn_));
        float* out = A.f((int64_t) R * ne);
        mv(L.wo, go, out, R);
        return out;
    }

    // routed experts (resident on the GPU, the rest from the CPU through the layer's box) + the shared expert
    float* moe(int il, const float* x, int R, bool handoff) {
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, nexp = hp.n_expert, kx = hp.n_expert_used, ff = hp.n_ff_exp, fs = hp.n_ff_shexp;
        const int nj = R * kx;
        float* lg = A.f((int64_t) R * nexp);
        float* sgl = A.f(R);
        mv2(L.gate_inp, lg, L.gate_inp_shexp, sgl, x, R);   // the router and the shared expert's gate logit
        // (white-box signals: the trunk's routing kept for the histogram)
        int* ids = sig_on && il < hp.n_layer && R <= kMaxW ? d_winids + (int64_t) il * kMaxW * kx : A.i(nj);
        float* wts = A.f(nj);
        if (handoff && publish_fused)   // the router's kernel also publishes the CPU's handoff
            k::router_topk_publish(lg, nexp, kx, ids, wts, R, moe_box[il].d, x, (float*) (moe_box[il].pd + mx_off), ne,
                                   (int*) (moe_box[il].pd + mids_off), d_pubcnt + il, d_vpos, st);
        else
            k::router_topk_rows(lg, nexp, kx, ids, wts, R, st);
        const void *const *pg, *const *pu, *const *pd;
        const int* cpu;
        const int* str = nullptr;   // the plan's streamed slots, when their copies run on the copy branch
        if (handoff && !publish_fused)   // the coordinator decides where each routed expert runs (its plan, below)
            k::box_publish(moe_box[il].d, x, (float*) (moe_box[il].pd + mx_off), (int64_t) R * ne, ids,
                           (int*) (moe_box[il].pd + mids_off), nj, nullptr, nullptr, 0, R, d_vpos, st);
        float *sg = A.f((int64_t) R * fs), *su = A.f((int64_t) R * fs), *sh = A.f((int64_t) R * fs), *sd = A.f((int64_t) R * ne);
        auto shared_expert = [&] {
            mv2(L.gate_shexp, sg, L.up_shexp, su, x, R);
            if (void* q = q81_for(sh, (int64_t) R * fs)) k::swiglu_q81(sg, su, sh, (int64_t) R * fs, q, st);
            else k::swiglu(sg, su, sh, (int64_t) R * fs, st);
            mv(L.down_shexp, sh, sd, R);
        };
        // the shared expert on its own branch, alongside the routed experts (its inputs, x and x's Q8_1 image made
        // by the router's matvec, are ready at the fork); else first on the stream, GPU work while the CPU plans
        if (shexp_side) ck(cudaEventRecord(ev_fork, st), "fork");
        else shared_expert();
        if (handoff) {
            k::Plan* pl = (k::Plan*) A.raw(sizeof(k::Plan));
            // wait for the plan, copy it in, run its streamed-expert and tier-swap copies: one kernel
            // (folding these waits into the job runner and the combine was measured slower: every block polls the
            // mapped word over PCIe)
            k::box_wait_copy(moe_box[il].d, nullptr, moe_box[il].pd + mplan_off, pl, sizeof(k::Plan), 1, st, true);
            const bool split = copy_side && tier_side && gate_up_merge && mmvk_shared && R <= 4 &&
                               L.gate_exps.t->type == L.up_exps.t->type && k::mmvk_supported((int) L.gate_exps.t->type);
            if (split) {   // the streamed experts' copies on their branch, joined before their gate/up
                ck(cudaEventRecord(ev_cfork, st), "copy fork");
                ck(cudaStreamWaitEvent(st_copy, ev_cfork, 0), "copy fork wait");
                k::run_jobs(pl, st_copy, 1);
                ck(cudaEventRecord(ev_cjoin, st_copy), "copy join");
                str = (const int*) ((char*) pl + offsetof(k::Plan, str));
            } else
                k::run_jobs(pl, st, tier_side ? 1 : 0);   // the streamed experts (and the tier copies unless side)
            if (tier_side) {
                ck(cudaEventRecord(ev_tfork, st), "tier fork");
                ck(cudaStreamWaitEvent(st_tier, ev_tfork, 0), "tier fork wait");
                k::run_jobs(pl, st_tier, 2);
                tier_open = true;
            }
            pg = (const void* const*) ((char*) pl + offsetof(k::Plan, pg));
            pu = (const void* const*) ((char*) pl + offsetof(k::Plan, pu));
            pd = (const void* const*) ((char*) pl + offsetof(k::Plan, pd));
            cpu = (const int*) ((char*) pl + offsetof(k::Plan, cpu));
        } else {
            const void **tg_ = A.p(nj), **tu_ = A.p(nj), **td_ = A.p(nj);
            int* c = A.i(nj);
            k::expert_ptrs(ids, nj, d_etab[il], tg_, tu_, td_, c, st);
            pg = tg_; pu = tu_; pd = td_; cpu = c;
        }
        const GTensor &tg = *L.gate_exps.t, &tu = *L.up_exps.t, &td = *L.down_exps.t;
        auto q8k = [&](int type, const float* v, int64_t n) -> const float* {
            if (!k::cpu_uses_q8_K(type)) return v;
            const auto key = std::make_pair(v, n);
            auto it = q8kc.find(key);
            if (it == q8kc.end()) {
                float* q = A.f(n);
                k::act_q8_K(v, q, n, st);
                it = q8kc.emplace(key, q).first;
            }
            return it->second;
        };
        // the integer image (int8 values, then the block scales), cached per input
        auto q8ki = [&](const float* v, int64_t n) -> const int8_t* {
            const auto key = std::make_pair(v, n);
            auto it = q8kic.find(key);
            if (it == q8kic.end()) {
                int8_t* q = (int8_t*) A.raw((size_t) n + (size_t) n / 256 * 4);
                k::act_q8_K_int(v, q, (float*) (q + n), n, st);
                it = q8kic.emplace(key, q).first;
            }
            return it->second;
        };
        auto emv = [&](const GTensor& t, const void* const* p, int64_t nr, int64_t nc, const float* v, int xdiv, int64_t nv,
                       float* out) {
            if (k::mmvk_supported((int) t.type)) {
                const int8_t* q = q8ki(v, nv);
                if (mmvk_shared && R <= 4)   // an expert repeats at most once per token
                    k::mmvk_ptrs_shared((int) t.type, p, nj, nr, nc, row_bytes(t), q, (const float*) (q + nv), xdiv, out, st);
                else
                    k::mmvk_ptrs((int) t.type, p, nj, nr, nc, row_bytes(t), q, (const float*) (q + nv), xdiv, out, st);
            } else
                k::mmv_ptrs((int) t.type, p, nj, nr, nc, row_bytes(t), q8k((int) t.type, v, nv), xdiv, out, st);
        };
        float *g = A.f((int64_t) nj * ff), *u = A.f((int64_t) nj * ff), *h = A.f((int64_t) nj * ff);
        if (gate_up_merge && mmvk_shared && R <= 4 && tg.type == tu.type && row_bytes(tg) == row_bytes(tu) &&
            k::mmvk_supported((int) tg.type)) {   // gate and up in one launch (same input, same shape)
            const int8_t* q = q8ki(x, (int64_t) R * ne);
            const float* qd = (const float*) (q + (int64_t) R * ne);
            if (str) {   // resident slots while the copies run, then the streamed ones
                k::mmvk_ptrs_shared((int) tg.type, pg, nj, ff, ne, row_bytes(tg), q, qd, kx, g, st, pu, u, str, 0);
                ck(cudaStreamWaitEvent(st, ev_cjoin, 0), "copy join wait");
                k::mmvk_ptrs_shared((int) tg.type, pg, nj, ff, ne, row_bytes(tg), q, qd, kx, g, st, pu, u, str, 1);
            } else
                k::mmvk_ptrs_shared((int) tg.type, pg, nj, ff, ne, row_bytes(tg), q, qd, kx, g, st, pu, u);
        } else {
            emv(tg, pg, ff, ne, x, kx, (int64_t) R * ne, g);
            emv(tu, pu, ff, ne, x, kx, (int64_t) R * ne, u);
        }
        if (k::mmvk_supported((int) td.type)) {   // h only as its integer image, made with the swiglu
            const int64_t nv = (int64_t) nj * ff;
            int8_t* q = (int8_t*) A.raw((size_t) nv + (size_t) nv / 256 * 4);
            k::swiglu_q8_K_int(g, u, nullptr, q, (float*) (q + nv), nv, st);
            q8kic.emplace(std::make_pair((const float*) h, nv), q);
        } else
            k::swiglu(g, u, h, (int64_t) nj * ff, st);
        float* dn = A.f((int64_t) nj * ne);
        emv(td, pd, ne, ff, h, 1, (int64_t) nj * ff, dn);
        if (shexp_side) {   // captured after the main branch's work (its nodes then come first)
            ck(cudaStreamWaitEvent(st_side, ev_fork, 0), "fork wait");
            std::swap(st, st_side);
            shared_expert();
            std::swap(st, st_side);
            ck(cudaEventRecord(ev_join, st_side), "join");
            ck(cudaStreamWaitEvent(st, ev_join, 0), "join wait");
        }
        float* out = A.f((int64_t) R * ne);
        float* cres = nullptr;
        if (handoff) {
            cres = A.f((int64_t) nj * ne);
            k::box_wait_copy(moe_box[il].d, cpu, moe_box[il].pd + mres_off, cres, (size_t) ne * 4, nj, st);
        }
        if (post_fuse.X) {   // the combine writes the hc_post residual (the caller's post)
            k::moe_combine_post(dn, cres, cpu, wts, sd, sgl, R, kx, ne, hp.hc, post_fuse.res, post_fuse.inj, post_fuse.is,
                                post_fuse.X, st);
            float* X = post_fuse.X;
            post_fuse = {};
            return X;
        }
        k::moe_combine_logit(dn, cres, cpu, wts, sd, sgl, out, R, kx, ne, st);
        return out;
    }

    // ---- wide prefill (M5.2): a chunk of many prompt tokens per pass, each result bit-identical to the W-token passes
    // it replaces (the same per-column mat-vec arithmetic in column tiles, the recurrent kernels in groups of W with
    // their commits, the indexer and attention in W-row groups); every routed expert on the GPU (resident slots, the
    // rest read from pinned host memory)
    struct WideBuf { char* base = nullptr; size_t cap = 0; int rmax = 0; } wb;
    float *wide_x0 = nullptr, *wide_x1 = nullptr, *wide_h = nullptr, *wide_mtp_out = nullptr;
    int* wide_pos = nullptr;
    char* wide_ple_h = nullptr;   // pinned: the chunk's PLE rows
    std::vector<const void**> wide_tab;   // per layer (and MTP) [3][n_expert] device pointers, set per chunk
    std::vector<const void*> wide_tab_h;
    std::vector<int*> wide_ids;   // per layer: the last chunk's routing [rmax * kx] (the cache's seed)
    int wide_last_R = 0;
    int* wide_last_ids = nullptr;   // the last moe_wide's routing (arena)
    int wide_ffn_rows = 0;
    float* moe_wide(int il, const float* x, int R) {
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, nexp = hp.n_expert, kx = hp.n_expert_used, ff = hp.n_ff_exp, fs = hp.n_ff_shexp;
        const int nj = R * kx;
        float* lg = A.f((int64_t) R * nexp);
        float* sgl = A.f(R);
        mv2(L.gate_inp, lg, L.gate_inp_shexp, sgl, x, R);
        int* ids = A.i(nj);
        wide_last_ids = ids;
        float* wts = A.f(nj);
        k::router_topk_rows(lg, nexp, kx, ids, wts, R, st);
        float *sg = A.f((int64_t) R * fs), *su = A.f((int64_t) R * fs), *sh = A.f((int64_t) R * fs), *sd = A.f((int64_t) R * ne);
        mv2(L.gate_shexp, sg, L.up_shexp, su, x, R);
        if (void* q = q81_for(sh, (int64_t) R * fs)) k::swiglu_q81(sg, su, sh, (int64_t) R * fs, q, st);
        else k::swiglu(sg, su, sh, (int64_t) R * fs, st);
        mv(L.down_shexp, sh, sd, R);
        int *off = A.i(nexp + 1), *jobs = A.i(nj);
        k::expert_csr(ids, nj, nexp, off, jobs, st);
        const void* const* tg_ = wide_tab[il];   // [n_expert][3]
        const void* const* tu_ = tg_ + 1;
        const void* const* td_ = tg_ + 2;
        static const int dbg = std::getenv("RUBY_WDBG") ? std::atoi(std::getenv("RUBY_WDBG")) : 0;
        const GTensor &tg = *L.gate_exps.t, &tu = *L.up_exps.t, &td = *L.down_exps.t;
        if (!k::mmvk_supported((int) tg.type) || !k::mmvk_supported((int) tu.type) || !k::mmvk_supported((int) td.type))
            throw std::runtime_error("engine: wide prefill needs mmvk expert types");
        if (tc && tc_exp && tc_mmq && R >= tc_min && k::mmq_supported((int) tg.type) && k::mmq_supported((int) tu.type) &&
            k::mmq_supported((int) td.type)) {   // llama.cpp's MMQ: int8 tensor cores, float SwiGLU
            // one buffer: g and u, then the down output over them (SwiGLU has read them by then)
            float* gud = A.f((int64_t) nj * std::max(2 * ff, ne));
            float *g = gud, *u = gud + (int64_t) nj * ff;
            static const bool gu_fuse = !std::getenv("RUBY_MMQ_GU") || std::atoi(std::getenv("RUBY_MMQ_GU")) != 0;
            if (gu_fuse && tg.type == tu.type && row_bytes(tg) == row_bytes(tu))   // one grid, one activation image
                mmq_mm((int) tg.type, tg_, 3, ff, ne, row_bytes(tg), x, off, jobs, nexp, nj, kx, g, u);
            else {
                mmq_mm((int) tg.type, tg_, 3, ff, ne, row_bytes(tg), x, off, jobs, nexp, nj, kx, g);
                mmq_mm((int) tu.type, tu_, 3, ff, ne, row_bytes(tu), x, off, jobs, nexp, nj, kx, u);
            }
            float* h = A.f((int64_t) nj * ff);
            k::swiglu(g, u, h, (int64_t) nj * ff, st);
            float* dn = gud;   // (the down GEMM reads h's Q8_1 image: g and u are dead)
            mmq_mm((int) td.type, td_, 3, ne, ff, row_bytes(td), h, off, jobs, nexp, nj, 1, dn);
            int* cpu0 = A.i(nj);
            ck(cudaMemsetAsync(cpu0, 0, (size_t) nj * 4, st), "wide cpu flags");
            float* out = A.f((int64_t) R * ne);
            k::moe_combine_logit(dn, nullptr, cpu0, wts, sd, sgl, out, R, kx, ne, st);
            return out;
        }
        if (tc && tc_exp && R >= tc_min && k::tgemm_supported((int) tg.type) && k::tgemm_supported((int) tu.type) &&
            k::tgemm_supported((int) td.type)) {   // tensor cores: fp16 tiles, float SwiGLU
            const auto xi = tg_img(x, ne, R);
            float *g = A.f((int64_t) nj * ff), *u = A.f((int64_t) nj * ff), *h = A.f((int64_t) nj * ff);
            k::tgemm_experts((int) tg.type, tg_, 3, off, jobs, nexp, R, ff, ne, row_bytes(tg), xi.first, xi.second, kx, g, st);
            k::tgemm_experts((int) tu.type, tu_, 3, off, jobs, nexp, R, ff, ne, row_bytes(tu), xi.first, xi.second, kx, u, st);
            k::swiglu(g, u, h, (int64_t) nj * ff, st);
            const auto hi = tg_img(h, ff, nj);
            float* dn = A.f((int64_t) nj * ne);
            k::tgemm_experts((int) td.type, td_, 3, off, jobs, nexp, R, ne, ff, row_bytes(td), hi.first, hi.second, 1, dn, st);
            int* cpu0 = A.i(nj);
            ck(cudaMemsetAsync(cpu0, 0, (size_t) nj * 4, st), "wide cpu flags");
            float* out = A.f((int64_t) R * ne);
            k::moe_combine_logit(dn, nullptr, cpu0, wts, sd, sgl, out, R, kx, ne, st);
            return out;
        }
        int8_t* q = (int8_t*) A.raw((size_t) R * ne + (size_t) R * ne / 256 * 4);
        k::act_q8_K_int(x, q, (float*) (q + (int64_t) R * ne), (int64_t) R * ne, st);
        const float* qd = (const float*) (q + (int64_t) R * ne);
        float *g = A.f((int64_t) nj * ff), *u = A.f((int64_t) nj * ff);
        const void **pg = nullptr, **pu = nullptr, **pd = nullptr;
        if (dbg & 2) {   // (debug) the per-job kernel
            pg = A.p(nj); pu = A.p(nj); pd = A.p(nj);
            k::expert_ptrs(ids, nj, wide_tab[il], pg, pu, pd, A.i(nj), st);
            k::mmvk_ptrs((int) tg.type, pg, nj, ff, ne, row_bytes(tg), q, qd, kx, g, st);
            k::mmvk_ptrs((int) tu.type, pu, nj, ff, ne, row_bytes(tu), q, qd, kx, u, st);
        } else if (tg.type == tu.type && row_bytes(tg) == row_bytes(tu))
            k::mmvk_wide((int) tg.type, tg_, g, tu_, u, off, jobs, nexp, ff, ne, row_bytes(tg), q, qd, kx, st, 3);
        else {
            k::mmvk_wide((int) tg.type, tg_, g, nullptr, nullptr, off, jobs, nexp, ff, ne, row_bytes(tg), q, qd, kx, st, 3);
            k::mmvk_wide((int) tu.type, tu_, u, nullptr, nullptr, off, jobs, nexp, ff, ne, row_bytes(tu), q, qd, kx, st, 3);
        }
        const int64_t nv = (int64_t) nj * ff;
        int8_t* hq = (int8_t*) A.raw((size_t) nv + (size_t) nv / 256 * 4);
        k::swiglu_q8_K_int(g, u, nullptr, hq, (float*) (hq + nv), nv, st);
        float* dn = A.f((int64_t) nj * ne);
        if (dbg & 2) k::mmvk_ptrs((int) td.type, pd, nj, ne, ff, row_bytes(td), hq, (const float*) (hq + nv), 1, dn, st);
        else k::mmvk_wide((int) td.type, td_, dn, nullptr, nullptr, off, jobs, nexp, ne, ff, row_bytes(td), hq,
                          (const float*) (hq + nv), 1, st, 3);
        int* cpu0 = A.i(nj);
        ck(cudaMemsetAsync(cpu0, 0, (size_t) nj * 4, st), "wide cpu flags");
        float* out = A.f((int64_t) R * ne);
        k::moe_combine_logit(dn, nullptr, cpu0, wts, sd, sgl, out, R, kx, ne, st);
        return out;
    }
    // the buffers for chunks of up to rmax rows (persistent across chunks; arena below them, reset per layer)
    // the residual's I/O buffers: two in, two out (st_io fills and drains them under the compute), rows for a chunk or
    // an FFN group (up to wide_io_rows(rmax))
    static int wide_io_rows(int rmax) { return rmax + rmax / 4; }
    float* wide_io[4] = {};
    int wide_mrows = 0;
    cudaStream_t st_io = nullptr, st_io2 = nullptr;   // the residual in, out
    std::vector<cudaEvent_t> ev_wr[2];                 // per pipe parity, per segment: its rows written to the host
    cudaEvent_t ev_io[9] = {};   // in ready[2] (io), in free[2] (st), out ready[2] (st), out free[2] (io), join
    void wide_alloc(int rmax, size_t arena_bytes) {
        const int hd = hp.hc_dim(), nh = hp.ple_heads, kx = hp.n_expert_used;
        if (wb.rmax >= rmax && wb.cap >= arena_bytes) return;
        if (wb.base) { ck(cudaStreamSynchronize(st), "wide sync"); cudaFree(wb.base); wb = {}; }
        if (!st_io) {
            ck(cudaStreamCreateWithFlags(&st_io, cudaStreamNonBlocking), "io stream");
            ck(cudaStreamCreateWithFlags(&st_io2, cudaStreamNonBlocking), "io stream");
            for (cudaEvent_t& e : ev_io) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "io event");
        }
        const int mrows = wide_io_rows(rmax);
        const size_t fixed = al((size_t) mrows * hd * 4) * 4 + al((size_t) rmax * hd * 4) + al((size_t) rmax * 4) +
                             al((size_t) rmax * kx * 4) * hp.n_layer;
        ck(cudaMalloc(&wb.base, fixed + arena_bytes), "wide prefill buffers");
        if (!d_wcommit) {
            ck(cudaMalloc(&d_wcommit, 4), "wide commit");
            ck(cudaMemcpy(d_wcommit, &Wn, 4, cudaMemcpyHostToDevice), "wide commit");
        }
        wb.cap = arena_bytes;
        wb.rmax = rmax;
        char* p = wb.base;
        auto take = [&](size_t b) { char* r = p; p += al(b); return r; };
        for (float*& b : wide_io) b = (float*) take((size_t) mrows * hd * 4);
        wide_mrows = mrows;
        wide_x0 = wide_io[0];
        wide_x1 = wide_io[2];
        wide_mtp_out = (float*) take((size_t) rmax * hd * 4);
        wide_pos = (int*) take((size_t) rmax * 4);
        wide_ids.assign(hp.n_layer, nullptr);
        for (int il = 0; il < hp.n_layer; ++il) wide_ids[il] = (int*) take((size_t) rmax * kx * 4);
        wide_arena = p;
        if (wide_ple_h) cudaFreeHost(wide_ple_h);
        ck(cudaHostAlloc((void**) &wide_ple_h, (size_t) rmax * nh * ple_prb, 0), "wide PLE rows");
        if (wide_tab.empty())
            for (int il = 0; il < hp.n_layer_all; ++il) wide_tab.push_back(keep<const void*>((int64_t) 3 * hp.n_expert));
    }
    char* wide_arena = nullptr;
    // the experts not resident, staged per layer into VRAM once a chunk (copy branch, two buffers: layer l + 2 copied
    // while layer l + 1 runs); per buffer three regions (gate, up, down), the k-th missing expert at k times its size
    char* wst[2] = {nullptr, nullptr};
    size_t wst_cap = 0, wst_u = 0, wst_d = 0;
    int wst_nb = 2;   // staging buffers: 1 when VRAM is short (layer-major: a layer's copy is ~1% of its compute)
    bool wide_staged = false;
    std::vector<std::vector<int>> wide_nr;   // per layer: the experts not resident (ascending)
    cudaEvent_t ev_st[2] = {}, ev_used[2] = {};
    double wide_copy_mb = 0;
    void wide_stage_issue(int il, int b) {   // on st_copy, after ev_used[b]
        const Layer& L = m.layers()[il];
        const size_t bg = L.gate_exps.t->nbytes / hp.n_expert, bu = L.up_exps.t->nbytes / hp.n_expert,
                     bd = L.down_exps.t->nbytes / hp.n_expert;
        const std::vector<int>& nr = wide_nr[il];
        for (size_t i = 0; i < nr.size();) {
            size_t j = i + 1;
            while (j < nr.size() && nr[j] == nr[j - 1] + 1) ++j;   // a run of consecutive experts: one copy each
            const size_t n = j - i, e0 = (size_t) nr[i];
            ck(cudaMemcpyAsync(wst[b] + i * bg, L.gate_exps.host + bg * e0, bg * n, cudaMemcpyHostToDevice, st_copy), "stage g");
            ck(cudaMemcpyAsync(wst[b] + wst_u + i * bu, L.up_exps.host + bu * e0, bu * n, cudaMemcpyHostToDevice, st_copy), "stage u");
            ck(cudaMemcpyAsync(wst[b] + wst_d + i * bd, L.down_exps.host + bd * e0, bd * n, cudaMemcpyHostToDevice, st_copy), "stage d");
            wide_copy_mb += (double) (bg + bu + bd) * n / 1048576.0;
            i = j;
        }
        ck(cudaEventRecord(ev_st[b], st_copy), "stage done");
    }
    void wide_free() {
        if (wb.base) { ck(cudaStreamSynchronize(st), "wide sync"); cudaFree(wb.base); wb = {}; }
        if (wide_ple_h) { cudaFreeHost(wide_ple_h); wide_ple_h = nullptr; }
        if (wst[0]) { ck(cudaStreamSynchronize(st_copy), "wide sync"); cudaFree(wst[0]); wst[0] = wst[1] = nullptr; wst_cap = 0; }
    }
    // the expert tables for the chunks: resident slots (the policy's), else the pinned host copy; MTP: its own
    // stage: copy the layers' missing experts into VRAM (a long span: nearly all of them are used); else the chunks
    // read the routed ones from pinned host memory (a short span: few of them, once)
    void wide_tables(bool stage) {
        const int nexp = hp.n_expert;
        wide_tab_h.assign((size_t) hp.n_layer_all * 3 * nexp, nullptr);
        static const bool stage_env = !std::getenv("RUBY_WIDE_STAGE") || std::atoi(std::getenv("RUBY_WIDE_STAGE")) != 0;
        const bool stage_on = stage_env && stage;
        wide_nr.assign(hp.n_layer, {});
        size_t nmax = 0, bgx = 0, bux = 0, bdx = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            for (int e = 0; e < nexp; ++e)
                if (policy->slot(il, e) < 0) wide_nr[il].push_back(e);
            const Layer& L = m.layers()[il];
            nmax = std::max(nmax, wide_nr[il].size());
            bgx = std::max(bgx, (size_t) (L.gate_exps.t->nbytes / nexp));
            bux = std::max(bux, (size_t) (L.up_exps.t->nbytes / nexp));
            bdx = std::max(bdx, (size_t) (L.down_exps.t->nbytes / nexp));
        }
        wide_staged = false;
        if (stage_on && nmax > 0) {
            const size_t need = al(nmax * bgx) + al(nmax * bux) + al(nmax * bdx);
            if (need > wst_cap || (wst[0] && (wst[1] != wst[0]) != (wst_nb == 2))) {
                if (wst[0]) { ck(cudaStreamSynchronize(st_copy), "wide sync"); cudaFree(wst[0]); wst[0] = wst[1] = nullptr; wst_cap = 0; }
                if (cudaMalloc(&wst[0], wst_nb * need) == cudaSuccess) {
                    wst[1] = wst_nb == 2 ? wst[0] + need : wst[0];
                    wst_cap = need;
                } else {
                    cudaGetLastError();
                    std::fprintf(stderr, "engine: wide prefill reads missing experts from host memory (no VRAM for %.0f MiB staging)\n",
                                 2.0 * need / 1048576.0);
                }
            }
            if (wst[0]) { wide_staged = true; wst_u = al(nmax * bgx); wst_d = wst_u + al(nmax * bux); }
            if (!ev_st[0])
                for (int b = 0; b < 2; ++b) {
                    ck(cudaEventCreateWithFlags(&ev_st[b], cudaEventDisableTiming), "event");
                    ck(cudaEventCreateWithFlags(&ev_used[b], cudaEventDisableTiming), "event");
                }
        }
        for (int il = 0; il < hp.n_layer_all; ++il) {
            for (int e = 0; e < nexp; ++e) {
                SlotPtr p;
                if (il >= hp.n_layer) {
                    const Model::ExpertDev d = m.expert_dev(il, e);
                    p = {d.gate, d.up, d.down};
                } else {
                    const int32_t sl = policy->slot(il, e);
                    if (sl >= 0) p = slot_ptr[sl];
                    else if (!wide_staged) p = host_expert(il, e);
                    else {   // its place in layer il's staging buffer
                        const Layer& L = m.layers()[il];
                        const size_t k = std::lower_bound(wide_nr[il].begin(), wide_nr[il].end(), e) - wide_nr[il].begin();
                        char* b = wst[il % 2];
                        p = {b + k * (L.gate_exps.t->nbytes / nexp), b + wst_u + k * (L.up_exps.t->nbytes / nexp),
                             b + wst_d + k * (L.down_exps.t->nbytes / nexp)};
                    }
                }
                const size_t o = (size_t) il * 3 * nexp;
                wide_tab_h[o + 3 * e] = p.g;
                wide_tab_h[o + 3 * e + 1] = p.u;
                wide_tab_h[o + 3 * e + 2] = p.d;
            }
            ck(cudaMemcpyAsync(wide_tab[il], wide_tab_h.data() + (size_t) il * 3 * nexp, (size_t) 3 * nexp * sizeof(void*),
                               cudaMemcpyHostToDevice, st), "wide tables");
        }
        ck(cudaStreamSynchronize(st), "wide tables");   // (one host table per layer: a single wait)
    }
    // ---- layer-major wide prefill: span tokens from position pb in chunks of R, layer by layer (every chunk through
    // layer l, then layer l + 1): a layer's missing experts are staged once per prompt. The residual stream of the
    // span lives in pinned host memory between layers. Chunks run in order within a layer, so the causal KV, the
    // recurrent states and their commit chain are exactly those of the chunk-major order (and of the W-token passes).
    float* wide_hres = nullptr;   // pinned [span][hd]
    int* wide_ids_h = nullptr;    // pinned [n_layer][span][kx]: the prompt's routing (the cache's seed)
    int* wide_pos_h = nullptr;    // pinned [span]
    size_t wide_hres_rows = 0;
    int* wide_posd = nullptr;
    int wide_posd_n = 0;
    int wide_span = 0, wide_pb = 0;
    size_t wide_peak = 0;
    double wide_ple_ms = 0;
    void wide_host(int span) {
        const int hd = hp.hc_dim(), kx = hp.n_expert_used;
        if ((size_t) span <= wide_hres_rows) return;
        wide_host_free();
        ck(cudaHostAlloc((void**) &wide_hres, (size_t) span * hd * 4, 0), "wide residual (pinned host)");
        ck(cudaHostAlloc((void**) &wide_ids_h, (size_t) hp.n_layer * span * kx * 4, 0), "wide routing (pinned host)");
        ck(cudaHostAlloc((void**) &wide_pos_h, (size_t) span * 4, 0), "wide positions (pinned host)");
        wide_hres_rows = (size_t) span;
    }
    void wide_host_free() {
        if (wide_hres) { cudaFreeHost(wide_hres); wide_hres = nullptr; }
        if (wide_ids_h) { cudaFreeHost(wide_ids_h); wide_ids_h = nullptr; }
        if (wide_pos_h) { cudaFreeHost(wide_pos_h); wide_pos_h = nullptr; }
        wide_hres_rows = 0;
    }
    // ctx[back + i] = the token at pb + i (-1 before position 0)
    void wide_prefill(int pb, int span, int R, const std::vector<int>& ctx) {
        const int ne = hc_ne(), hc = hp.hc, hd = hp.hc_dim(), G = Wn, back = hp.ple_ngram - 1, nh = hp.ple_heads,
                  kx = hp.n_expert_used;
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        wide_host(span);
        static const int tc_env = std::getenv("RUBY_TC") ? std::atoi(std::getenv("RUBY_TC")) : 7;
        tc = tc_env & 1;
        tc_exp = (tc_env & 2) != 0;
        tc_mmq = (tc_env & 4) != 0;
        struct TcOff { bool& f; ~TcOff() { f = false; } } tcoff{tc};
        wide_span = span;
        wide_pb = pb;
        for (int i = 0; i < span; ++i) wide_pos_h[i] = pb + i;
        if (span > wide_posd_n) {   // the span's positions on the device, once
            if (wide_posd) { ck(cudaStreamSynchronize(st), "wide sync"); cudaFree(wide_posd); }
            ck(cudaMalloc(&wide_posd, (size_t) span * 4), "wide positions");
            wide_posd_n = span;
        }
        ck(cudaMemcpyAsync(wide_posd, wide_pos_h, (size_t) span * 4, cudaMemcpyHostToDevice, st), "positions");
        const int nch = (span + R - 1) / R;
        auto rows_of = [&](int c) { return std::min(R, span - c * R); };
        Arena keepA;
        std::swap(keepA.base, A.base); std::swap(keepA.cap, A.cap); std::swap(keepA.at, A.at);
        A.base = wide_arena; A.cap = wb.cap; A.at = 0;
        struct Restore { Impl& I; Arena& k; ~Restore() { I.A.base = k.base; I.A.cap = k.cap; I.A.at = 0; k.base = nullptr; I.reset(); } } restore{*this, keepA};
        reset();
        const size_t mark = A.at;
        auto fresh = [&] { A.at = mark; q81c.clear(); q8kc.clear(); q81b.clear(); tgc.clear(); q8kic.clear(); };
        float *X = wide_x0, *Xn = wide_x1;
        // the embeddings, hc copies, into the host residual
        const GTensor& te = *m.tok_embd().t;
        for (int c = 0; c < nch; ++c) {
            const int n = rows_of(c), off = c * R;
            fresh();
            float* e = A.f((int64_t) n * ne);
            k::embed_rows((int) te.type, tok_dev, row_bytes(te), ne, d_toks + pb + off, n, e, st);
            for (int cc = 0; cc < hc; ++cc) k::copy_rows(e, ne, X + (int64_t) cc * ne, hd, ne, n, st);
            ck(cudaMemcpyAsync(wide_hres + (size_t) off * hd, X, (size_t) n * hd * 4, cudaMemcpyDeviceToHost, st), "residual out");
        }
        if (wide_staged) {
            ck(cudaEventRecord(ev_used[0], st), "fork");
            ck(cudaStreamWaitEvent(st_copy, ev_used[0], 0), "fork");
            for (int il = 0; il < std::min(wst_nb, hp.n_layer); ++il) wide_stage_issue(il, il);
        }
        // FFN group rows: the arena's room at ~360 KiB a row (RUBY_WIDE_FFN_KB; measured 349 on the MMQ path)
        static const double ffn_kb = std::getenv("RUBY_WIDE_FFN_KB") ? std::atof(std::getenv("RUBY_WIDE_FFN_KB")) : 300.0;
        const int Mg = std::min({span, wide_mrows,
                                 std::max(16, (int) ((double) (wb.cap - mark - 16 * 1048576.0) / (ffn_kb * 1024.0)))});
        // the residual I/O pipeline: segment i's rows into in[i % 2] on st_io ahead of its compute, its result out of
        // out[i % 2] behind it. One I/O stream in issue order: a host row is read back only after its write.
        static const bool io_pipe = !std::getenv("RUBY_WIDE_IO") || std::atoi(std::getenv("RUBY_WIDE_IO")) != 0;
        cudaStream_t sio = io_pipe ? st_io : st, sout = io_pipe ? st_io2 : st;
        cudaEvent_t *e_inr = ev_io, *e_inf = ev_io + 2, *e_outr = ev_io + 4, *e_outf = ev_io + 6, e_join = ev_io[8];
        // one flat sequence of segments: per layer the attention/GDN chunks, then the FFN groups. Segment i's rows come
        // in on sio (from its rows' last writer, the previous pipe's segment covering its last row) one segment ahead,
        // go out on sout. The copy engine runs copies in submission order: the lookahead crosses pipe boundaries, and
        // a layer's expert staging trickles in pieces between the residual copies (flushed before the FFN that reads it).
        struct Seg { int il, kind, off, n, writer, ffn_first, ffn_last; };
        std::vector<Seg> segs;
        {
            int prev0 = -1, prev1 = -1;   // the previous pipe's [first, end) in segs
            auto writer_of = [&](int off, int n) {
                if (prev0 < 0) return -1;
                for (int j = prev0; j < prev1; ++j)
                    if (segs[j].off + segs[j].n > off + n - 1) return j;
                return prev1 - 1;
            };
            for (int il = 0; il < hp.n_layer; ++il) {
                for (int kind = 0; kind < 2; ++kind) {
                    const int b0 = (int) segs.size();
                    const int nseg = kind == 0 ? nch : (span + Mg - 1) / Mg;
                    for (int i = 0; i < nseg; ++i) {
                        const int off = kind == 0 ? i * R : i * Mg, n = kind == 0 ? rows_of(i) : std::min(Mg, span - off);
                        segs.push_back({il, kind, off, n, writer_of(off, n), kind == 1 && i == 0, kind == 1 && i == nseg - 1});
                    }
                    prev0 = b0;
                    prev1 = (int) segs.size();
                }
            }
        }
        const int NS = (int) segs.size();
        const int pool = 2 * (nch + (span + Mg - 1) / Mg) + 4;   // a writer is at most one pipe back
        while ((int) ev_wr[0].size() < pool) {
            cudaEvent_t e;
            ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "io event");
            ev_wr[0].push_back(e);
        }
        if (sio != st) {
            ck(cudaEventRecord(e_join, st), "io fork");
            ck(cudaStreamWaitEvent(sio, e_join, 0), "io fork");
            ck(cudaStreamWaitEvent(sout, e_join, 0), "io fork");
            for (int b = 0; b < 2; ++b) {
                ck(cudaEventRecord(e_inf[b], st), "io");
                ck(cudaEventRecord(e_outf[b], sout), "io");
            }
        }
        // staging in pieces (on st_copy, after ev_used[b])
        struct Piece { char* dst; const void* src; size_t bytes; };
        std::vector<Piece> pieces;
        size_t piece_at = 0;
        int piece_layer = -1, piece_buf = 0;
        auto stage_begin = [&](int il, int b) {
            ck(cudaEventRecord(ev_used[b], st), "used");
            ck(cudaStreamWaitEvent(st_copy, ev_used[b], 0), "used");
            pieces.clear();
            piece_at = 0;
            piece_layer = il;
            piece_buf = b;
            const Layer& L = m.layers()[il];
            const size_t bg = L.gate_exps.t->nbytes / hp.n_expert, bu = L.up_exps.t->nbytes / hp.n_expert,
                         bd = L.down_exps.t->nbytes / hp.n_expert;
            const std::vector<int>& nr = wide_nr[il];
            constexpr size_t kPiece = 4u << 20;
            auto add = [&](char* d, const uint8_t* sr, size_t by) {
                for (size_t o = 0; o < by; o += kPiece) pieces.push_back({d + o, sr + o, std::min(kPiece, by - o)});
            };
            for (size_t i = 0; i < nr.size();) {
                size_t j = i + 1;
                while (j < nr.size() && nr[j] == nr[j - 1] + 1) ++j;
                const size_t n = j - i, e0 = (size_t) nr[i];
                add(wst[b] + i * bg, L.gate_exps.host + bg * e0, bg * n);
                add(wst[b] + wst_u + i * bu, L.up_exps.host + bu * e0, bu * n);
                add(wst[b] + wst_d + i * bd, L.down_exps.host + bd * e0, bd * n);
                wide_copy_mb += (double) (bg + bu + bd) * n / 1048576.0;
                i = j;
            }
        };
        auto stage_some = [&](size_t k) {
            for (; k > 0 && piece_at < pieces.size(); --k, ++piece_at)
                ck(cudaMemcpyAsync(pieces[piece_at].dst, pieces[piece_at].src, pieces[piece_at].bytes, cudaMemcpyHostToDevice,
                                   st_copy), "stage");
        };
        auto stage_end = [&] {
            if (piece_layer < 0) return;
            stage_some(pieces.size());
            ck(cudaEventRecord(ev_st[piece_buf], st_copy), "stage done");
            piece_layer = -1;
        };
        const int per_layer = nch + (span + Mg - 1) / Mg;
        size_t piece_rate = 1;
        auto fetch = [&](int i) {
            const Seg& sg = segs[i];
            const int b = i & 1;
            if (sio != st) {
                ck(cudaStreamWaitEvent(sio, e_inf[b], 0), "in free");
                if (sg.writer >= 0) ck(cudaStreamWaitEvent(sio, ev_wr[0][sg.writer % pool], 0), "rows written");
            }
            ck(cudaMemcpyAsync(wide_io[b], wide_hres + (size_t) sg.off * hd, (size_t) sg.n * hd * 4, cudaMemcpyHostToDevice, sio), "residual in");
            if (sio != st) ck(cudaEventRecord(e_inr[b], sio), "in ready");
        };
        auto join_io = [&] {
            if (sio == st) return;
            ck(cudaEventRecord(e_join, sio), "io join");
            ck(cudaStreamWaitEvent(st, e_join, 0), "io join");
            ck(cudaEventRecord(e_join, sout), "io join");
            ck(cudaStreamWaitEvent(st, e_join, 0), "io join");
        };
        wide_ffn_rows = Mg;
        std::vector<float*> inj0(R), inj1(Mg);
        std::vector<char> fetched(NS + 1, 0);
        if (NS > 0) { fetch(0); fetched[0] = 1; }
        for (int i = 0; i < NS; ++i) {
            const Seg& sg = segs[i];
            const int il = sg.il, b = i & 1, off = sg.off, n = sg.n;
            const Layer& L = m.layers()[il];
            if (i + 1 < NS && segs[i + 1].writer < i) { fetch(i + 1); fetched[i + 1] = 1; }
            if (wide_staged) {
                if (sg.ffn_first) {   // this layer's experts: the rest of its staging, then waited for
                    if (piece_layer == il) stage_end();
                    ck(cudaStreamWaitEvent(st, ev_st[il % wst_nb], 0), "staged");
                } else if (piece_layer >= 0) stage_some(piece_rate);
            }
            float* X = wide_io[b];
            float* Xn = wide_io[2 + b];
            if (sio != st) {
                ck(cudaStreamWaitEvent(st, e_inr[b], 0), "in ready");
                ck(cudaStreamWaitEvent(st, e_outf[b], 0), "out free");
            }
            fresh();
            if (sg.kind == 0) {
                // the pending commit belongs to each layer's first chunk; a later chunk follows full groups of G
                wide_cm = off == 0 ? d_commit : d_wcommit;
                int* const wide_pos = wide_posd + off;   // (a copy per chunk would queue behind the staging copies)
                if (il == hp.ple_layer) {   // the chunk's PLE rows (host gather into the pinned buffer, free once synced),
                                            // in two halves of whole W groups (the PLE layer needs about twice the room)
                    const int h1 = n > 2 * G ? (n / 2) / G * G : n;
                    for (int p0 = 0; p0 < n; p0 += h1) {
                        const int m = std::min(h1, n - p0);
                        const size_t keep = A.at;
                        ck(cudaStreamSynchronize(st), "ple sync");
                        const auto tp = clk::now();
                        wide_ple_gather(ctx.data() + off + p0, m);
                        wide_ple_ms += std::chrono::duration<double, std::milli>(clk::now() - tp).count();
                        char* prows = (char*) A.raw((size_t) m * nh * ple_prb);
                        ck(cudaMemcpyAsync(prows, wide_ple_h, (size_t) m * nh * ple_prb, cudaMemcpyHostToDevice, st), "PLE rows");
                        wide_cm = off == 0 && p0 == 0 ? d_commit : d_wcommit;
                        float* Xp = ple(il, X + (int64_t) p0 * hd, m, prows, G);
                        wide_cm = off == 0 ? d_commit : d_wcommit;
                        ck(cudaMemcpyAsync(X + (int64_t) p0 * hd, Xp, (size_t) m * hd * 4, cudaMemcpyDeviceToDevice, st), "ple");
                        A.at = keep;
                        q81c.clear(); q8kc.clear(); q81b.clear(); tgc.clear(); q8kic.clear();
                    }
                }
                float* xm = hc_mix(X, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, n, inj0.data());
                float* bo = hp.recurrent[il] ? gdn(il, xm, n, G) : attn(il, xm, n, wide_pos, G);
                const int64_t is0 = inj_stride;
                k::hc_post_rows(X, bo, inj0[0], is0, Xn, ne, hc, n, st);
                if (std::getenv("RUBY_WIDE_MEM") && off == 0 && (il < 4 || il == hp.ple_layer))
                    std::fprintf(stderr, "wide mem: layer %d (%s) %d rows: %.0f KiB a row\n", il, hp.recurrent[il] ? "GDN" : "attention",
                                 n, (double) (A.at - mark) / n / 1024.0);
            } else {   // the FFN half over groups of up to Mg rows (an expert's weights decoded once for more tokens)
                float* xf = hc_mix(X, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, n, inj1.data());
                const int64_t is1 = inj_stride;
                float* fo = moe_wide(il, xf, n);
                ck(cudaMemcpyAsync(wide_ids_h + ((size_t) il * span + off) * kx, wide_last_ids, (size_t) n * kx * 4,
                                   cudaMemcpyDeviceToHost, st), "routing out");
                k::hc_post_rows(X, fo, inj1[0], is1, Xn, ne, hc, n, st);
                if (std::getenv("RUBY_WIDE_MEM") && off == 0 && il < 1)
                    std::fprintf(stderr, "wide mem: FFN %d rows: %.0f KiB a row\n", n, (double) (A.at - mark) / n / 1024.0);
            }
            wide_peak = std::max(wide_peak, A.at);
            if (sio != st) {
                ck(cudaEventRecord(e_inf[b], st), "in free");
                ck(cudaEventRecord(e_outr[b], st), "out ready");
                ck(cudaStreamWaitEvent(sout, e_outr[b], 0), "out ready");
            }
            ck(cudaMemcpyAsync(wide_hres + (size_t) off * hd, Xn, (size_t) n * hd * 4, cudaMemcpyDeviceToHost, sout), "residual out");
            if (sio != st) {
                ck(cudaEventRecord(e_outf[b], sout), "out free");
                ck(cudaEventRecord(ev_wr[0][i % pool], sout), "rows written");
            }
            if (i + 1 < NS && !fetched[i + 1]) { fetch(i + 1); fetched[i + 1] = 1; }
            if (sg.ffn_last && wide_staged && il + wst_nb < hp.n_layer) {   // its buffer is free: layer il + nb's experts
                if (piece_layer >= 0) stage_end();   // (nb = 1: none pending; nb = 2: the next layer's, flushed)
                stage_begin(il + wst_nb, il % wst_nb);
                const int deadline = std::max(1, nch + (wst_nb - 1) * per_layer);   // segments until its FFN
                piece_rate = (pieces.size() + deadline - 1) / deadline;
                if (!io_pipe) stage_end();
            }
        }
        wide_cm = nullptr;
        join_io();   // (the MTP catch-up reads the host residual on st)
        // the prompt's routing is complete: the trunk is done with its slots, so the cache's seed copies (trunk slots
        // only) run on the copy stream under the MTP catch-up (the MTP layer's experts are its own)
        static const bool seed_early = std::getenv("RUBY_WIDE_SEED_EARLY") && std::atoi(std::getenv("RUBY_WIDE_SEED_EARLY")) != 0;
        const bool early = seed_early && wide_staged;
        if (early) ck(cudaEventRecord(ev_used[0], st), "trunk done");
        // the MTP catch-up on (token q, h_{q-1}): h_{pb-1} = h_prev, then the span's rows
        // (in half chunks of whole W groups: the MTP layer needs about twice a trunk layer's room)
        const int Rm = R > 2 * G ? (R / 2) / G * G : R;
        const int nchm = (span + Rm - 1) / Rm;
        for (int c = 0; c < nchm; ++c) {
            const int n = std::min(Rm, span - c * Rm), off = c * Rm;
            fresh();
            if (c == 0) k::copy_rows(h_prev, hd, Xn, hd, hd, 1, st);
            else ck(cudaMemcpyAsync(Xn, wide_hres + (size_t) (off - 1) * hd, (size_t) hd * 4, cudaMemcpyHostToDevice, st), "h prev");
            if (n > 1) ck(cudaMemcpyAsync(Xn + hd, wide_hres + (size_t) off * hd, (size_t) (n - 1) * hd * 4, cudaMemcpyHostToDevice, st), "h rows");
            int* const wide_pos = wide_posd + off;
            if (std::getenv("RUBY_WIDE_MEM") && c == 0) std::fprintf(stderr, "wide mem: MTP %d rows starting at %.0f MiB\n", n, A.at / 1048576.0);
            mtp_pass(n, d_toks + pb + off, wide_pos, Xn, true);
            if (std::getenv("RUBY_WIDE_MEM") && c == 0) std::fprintf(stderr, "wide mem: MTP %d rows: %.0f KiB a row\n", n, (double) (A.at - mark) / n / 1024.0);
            wide_peak = std::max(wide_peak, A.at);
        }
        if (early) {   // the MTP passes are queued: wait for the trunk alone, then the replay and the copies
            ck(cudaEventSynchronize(ev_used[0]), "trunk done");
            ck(cudaStreamWaitEvent(st_copy, ev_used[0], 0), "seed after trunk");
            wide_seed(st_copy);
            wide_seeded = true;
        }
        if (wide_seeded) {
            ck(cudaEventRecord(ev_used[1 % std::max(1, wst_nb)], st_copy), "seeded");
            ck(cudaStreamWaitEvent(st, ev_used[1 % std::max(1, wst_nb)], 0), "seeded");
        }
        ck(cudaMemcpyAsync(h_prev, wide_hres + (size_t) (span - 1) * hd, (size_t) hd * 4, cudaMemcpyHostToDevice, st), "h_prev");
        const int last = (rows_of(nch - 1) - 1) % G + 1;   // the last group, logged: committed by the next pass
        ck(cudaMemcpyAsync(d_commit, &last, 4, cudaMemcpyHostToDevice, st), "wide commit");
        ck(cudaStreamSynchronize(st), "wide prefill");
        if (std::getenv("RUBY_WIDE_LOG"))
            std::fprintf(stderr, "wide prefill: %d tokens from %d in %d chunks of %d (FFN groups of %d), %.2f s (PLE gather %.0f ms)\n",
                         span, pb, nch, R, Mg, std::chrono::duration<double>(clk::now() - t0).count(), wide_ple_ms);
        if (std::getenv("RUBY_WIDE_LOG") && !wide_staged) {   // the routed experts read from host memory
            long dist = 0, miss = 0;
            std::vector<char> seen(hp.n_expert);
            for (int il = 0; il < hp.n_layer; ++il) {
                std::fill(seen.begin(), seen.end(), 0);
                for (int q = 0; q < span * kx; ++q) seen[wide_ids_h[(size_t) il * span * kx + q]] = 1;
                for (int e = 0; e < hp.n_expert; ++e)
                    if (seen[e]) { ++dist; miss += policy->slot(il, e) < 0; }
            }
            const Layer& L0 = m.layers()[0];
            const double eb = (double) (L0.gate_exps.t->nbytes + L0.up_exps.t->nbytes + L0.down_exps.t->nbytes) / hp.n_expert;
            std::fprintf(stderr, "wide prefill: %ld distinct experts (%.1f a layer), %ld from host memory (%.0f MiB)\n", dist,
                         dist / (double) hp.n_layer, miss, miss * eb / 1048576.0);
        }
    }
    int hc_ne() const { return hp.n_embd; }
    // arena bytes a chunk row needs (measured: GDN ~290 KiB, attention ~260 + the QSA score row, the PLE layer run in
    // half chunks; RUBY_WIDE_ROW_KB overrides)
    double wide_row_bytes() const {
        if (const char* e = std::getenv("RUBY_WIDE_ROW_KB")) return std::atof(e) * 1024.0;
        int kp = 0;
        for (int il = 0; il < hp.n_layer; ++il)
            if (qsa(il)) kp = kp ? std::min(kp, (int) hp.compress_ratio[il]) : (int) hp.compress_ratio[il];
        const double qsa_row = kp ? (double) (o.max_ctx / kp + 1) * 5.0 : 0.0;   // scores + selection
        return 340.0 * 1024.0 + qsa_row;
    }
    void wide_ple_gather(const int* ctx, int R) {   // ctx[back + t] = token t
        const int back = hp.ple_ngram - 1, nh = hp.ple_heads;
        const uint8_t* table = m.ple_table().host;
        std::vector<const uint8_t*> src;
        src.reserve((size_t) R * nh);
        for (int t = 0; t < R; ++t) {
            const auto idx = ple_rows(ctx, back, t);
            for (int h = 0; h < nh; ++h) src.push_back(table + ple_prb * (size_t) idx[h]);
        }
#ifdef _WIN32
        for (size_t i0 = 0; i0 < src.size(); i0 += 64) {
            WIN32_MEMORY_RANGE_ENTRY rng[64];
            int nr = 0;
            for (size_t i = i0; i < src.size() && nr < 64; ++i, ++nr) { rng[nr].VirtualAddress = (void*) src[i]; rng[nr].NumberOfBytes = ple_prb; }
            PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) nr, rng, 0);
        }
#endif
        for (size_t i = 0; i < src.size(); ++i) std::memcpy(wide_ple_h + i * ple_prb, src[i], ple_prb);
    }
    // the expert cache seeded from the prompt: its routing replayed through the policy in the W-token windows of the
    // passes it replaced (every layer, then the tick: what the W-token prefill would have run; RUBY_WIDE_SEED = the
    // last N windows only), without copies; then the slots whose final expert differs from their content are copied
    // (fetch admissions, landed and pending tier swaps alike). No window is in flight; the coordinator is idle.
    int wide_seed_copies = 0;
    double wide_seed_ms = 0;
    bool wide_seeded = false;
    void wide_seed(cudaStream_t cs = nullptr) {   // cs: the copies on it, not waited for (the caller joins it)
        const int span = wide_span, kx = hp.n_expert_used, W = Wn, ne_ = hp.n_expert, nl = hp.n_layer;
        if (wide_seeded) { wide_seeded = false; return; }
        if (span <= 0 || pf_static) return;
        if (!cs) cs = st;
        const auto t0 = std::chrono::steady_clock::now();
        static const int maxw = std::getenv("RUBY_WIDE_SEED") ? std::atoi(std::getenv("RUBY_WIDE_SEED")) : 4096;
        const int nslot = (int) slot_ptr.size();
        // each slot's content now: the policy's residency, except slots with a pending copy (unknown: always copied)
        std::vector<int64_t> have(nslot, -1), want(nslot, -1);
        for (int l = 0; l < nl; ++l)
            for (int e = 0; e < ne_; ++e)
                if (policy->slot(l, e) >= 0) have[policy->slot(l, e)] = (int64_t) l * ne_ + e;
        std::vector<int64_t> pend(nslot, -1);   // the last copy scheduled into each slot (landing later)
        for (const ExpertPolicy::Copy& c : copy_queue) { have[c.slot] = -2; pend[c.slot] = (int64_t) c.layer * ne_ + c.expert; }
        copy_queue.clear();
        const int nwin = (span + W - 1) / W, w0 = std::max(0, nwin - maxw);
        std::vector<Routed> in;
        std::vector<Where> where;
        std::vector<int> qidx(ne_, -1);
        for (int w = w0; w < nwin; ++w) {
            const int t0w = w * W, n = std::min(W, span - t0w);
            for (int l = 0; l < nl; ++l) {
                const int* id = wide_ids_h + ((size_t) l * span + t0w) * kx;
                in.clear();
                for (int i = 0; i < n * kx; ++i) {
                    int& q = qidx[id[i]];
                    if (q < 0) { q = (int) in.size(); in.push_back({id[i], 0}); }
                    ++in[q].rows;
                }
                for (const Routed& r : in) qidx[r.expert] = -1;
                policy->dispatch(l, in, where);
            }
            policy->tick();
            for (const ExpertPolicy::Copy& c : policy->new_copies) pend[c.slot] = (int64_t) c.layer * ne_ + c.expert;
            policy->new_copies.clear();
        }
        for (int s = 0; s < nslot; ++s) want[s] = pend[s];
        for (int l = 0; l < nl; ++l)
            for (int e = 0; e < ne_; ++e)
                if (policy->slot(l, e) >= 0) want[policy->slot(l, e)] = (int64_t) l * ne_ + e;
        for (int s = 0; s < nslot; ++s) {
            if (want[s] < 0 || want[s] == have[s]) continue;
            const int l = (int) (want[s] / ne_), e = (int) (want[s] % ne_);
            const Layer& L = m.layers()[l];
            const size_t bg = L.gate_exps.t->nbytes / ne_, bu = L.up_exps.t->nbytes / ne_, bd = L.down_exps.t->nbytes / ne_;
            const SlotPtr& d = slot_ptr[s];
            ck(cudaMemcpyAsync((void*) d.g, L.gate_exps.host + bg * e, bg, cudaMemcpyHostToDevice, cs), "seed g");
            ck(cudaMemcpyAsync((void*) d.u, L.up_exps.host + bu * e, bu, cudaMemcpyHostToDevice, cs), "seed u");
            ck(cudaMemcpyAsync((void*) d.d, L.down_exps.host + bd * e, bd, cudaMemcpyHostToDevice, cs), "seed d");
            ++wide_seed_copies;
        }
        if (cs == st) ck(cudaStreamSynchronize(st), "seed copies");
        wide_seed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // PLE on R residuals X [R][hd] (replaced), rows staged by the CPU into the PLE box
    float* ple(int il, float* X, int R, const char* wrows = nullptr, int G = 0) {   // wide: rows given, groups of G
        const Layer& L = m.layers()[il];
        const int ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim(), nh = hp.ple_heads;
        const GTensor& pt = *m.ple_table().t;
        const char* rows = wrows;
        if (!rows) {
            char* r = (char*) A.raw((size_t) R * nh * ple_prb);
            k::box_wait_copy(ple_box.d, nullptr, ple_box.pd + prow_off, r, (size_t) nh * ple_prb, R, st);
            rows = r;
        }
        float* emb = A.f((int64_t) R * nh * pt.ne[0]);
        k::dequant((int) pt.type, rows, (int64_t) R * nh, pt.ne[0], ple_prb, emb, st);
        float *key = A.f((int64_t) R * hd), *val = A.f((int64_t) R * ne);
        mv2(L.ple_key, key, L.ple_value, val, emb, R);
        float *kn = A.f((int64_t) R * hd), *qn = A.f((int64_t) R * hd), *gvb = A.f((int64_t) R * hd), *nrm = A.f((int64_t) R * hd);
        k::rms_norm_rows(key, 0, f(L.ple_norm_key), hc, kn, 0, ne, R * hc, 1, hp.eps, 1.0f, st);
        k::rms_norm_rows(X, 0, f(L.ple_norm_query), hc, qn, 0, ne, R * hc, 1, hp.eps, 1.0f, st);
        k::ple_gate_rows(kn, qn, val, gvb, ne, hc, R, st);
        k::rms_norm_rows(gvb, 0, f(L.ple_norm_conv), hc, nrm, 0, ne, R * hc, 1, hp.eps, 1.0f, st);
        float *cv = A.f((int64_t) R * hd), *cs = A.f((int64_t) R * hd), *out = A.f((int64_t) R * hd);
        if (G > 0) k::dconv_chunk(ple_hist, ple_log, cm(), nrm, f(L.ple_conv1d), cv, hd, hp.ple_conv, hp.ple_ngram, R, G, st);
        else k::dconv_window(ple_hist, ple_log, d_commit, nrm, f(L.ple_conv1d), cv, hd, hp.ple_conv, hp.ple_ngram, R, st);
        k::act(k::Act::Silu, cv, cs, (int64_t) R * hd, st);
        k::add(X, gvb, out, (int64_t) R * hd, (int64_t) R * hd, st);
        k::add(out, cs, out, (int64_t) R * hd, (int64_t) R * hd, st);
        return out;
    }

    // the trunk over the window d_win[0..R) at positions d_vpos: logits_win, h_win, d_am
    // head = false: the trunk only (a prefill pass that is not the prompt's last: no logits, no argmax)
    void verify(int R, bool head = true) {
        const int ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim();
        const GTensor& te = *m.tok_embd().t;
        k::box_publish_toks(ple_box.d, d_toks, d_vpos, hp.ple_ngram - 1, R, (int*) (ple_box.pd + pt_off), st);
        float* e = A.f((int64_t) R * ne);
        k::embed_rows((int) te.type, tok_dev, row_bytes(te), ne, d_win, R, e, st);
        float* X = A.f((int64_t) R * hd);
        for (int c = 0; c < hc; ++c) k::copy_rows(e, ne, X + (int64_t) c * ne, hd, ne, R, st);
        std::vector<float*> inj0(R), inj1(R);
        float* xn_next = nullptr;   // the next hc_mix's norm, made by the fused hc_post
        // hc_post into a new residual; with wn, also its norm for the hc_mix that follows
        auto post = [&](const float* res, const float* bo, const float* inj, int64_t is, const W* wn) {
            float* Xo = A.f((int64_t) R * hd);
            if (wn && post_norm) {
                xn_next = A.f((int64_t) R * hd);
                k::hc_post_norm_rows(res, bo, inj, is, Xo, f(*wn), xn_next, q81_for(xn_next, (int64_t) R * hd), ne, hc,
                                     R, hp.eps, st);
            } else {
                xn_next = nullptr;
                k::hc_post_rows(res, bo, inj, is, Xo, ne, hc, R, st);
            }
            return Xo;
        };
        for (int il = 0; il < hp.n_layer; ++il) {
            const Layer& L = m.layers()[il];
            if (il == hp.ple_layer) { X = ple(il, X, R); xn_next = nullptr; }
            float* xm = hc_mix(X, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, R, inj0.data(), xn_next);
            if (probe_n && probe_slot[il] >= 0)   // (white-box probe) the layer's input rows
                k::copy_rows(xm, ne, d_probe + (int64_t) probe_slot[il] * kMaxW * ne, ne, ne, R, st);
            float* bo = hp.recurrent[il] ? gdn(il, xm, R) : attn(il, xm, R, d_vpos);
            const int64_t is0 = inj_stride;
            float* Xa = post(X, bo, inj0[0], is0, &L.hc_ffn_norm);
            float* xf = hc_mix(Xa, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, R, inj1.data(), xn_next, true);
            const int64_t is1 = inj_stride;
            const bool more = il + 1 < hp.n_layer && il + 1 != hp.ple_layer;
            if (fuse_small && !(more && post_norm)) {   // moe's combine writes the post residual
                post_fuse = {Xa, inj1[0], is1, A.f((int64_t) R * hd)};
                X = moe(il, xf, R, true);
                xn_next = nullptr;
            } else {
                float* fo = moe(il, xf, R, true);
                X = post(Xa, fo, inj1[0], is1, more ? &m.layers()[il + 1].hc_attn_norm : nullptr);
            }
        }
        k::copy_rows(X, hd, h_win, hd, hd, R, st);
        if (head) {
            float* rn = hc_mix(X, m.head_norm(), m.head_down(), m.head_up(), R, nullptr);
            mv(m.output(), rn, logits_win, R);
            if (sampled)   // row r predicts the token after position vpos[r]
                k::sample_rows(logits_win, R, hp.n_vocab, d_vpos, d_samp, d_am, st);
            else
                k::argmax_rows(logits_win, R, hp.n_vocab, d_am, st);
            if (sig_on) k::sig_stats(logits_win, R, hp.n_vocab, d_sigrow, st);
        }
        if (tier_open) {   // the window's tier copies are done before the next window (and the arena's reuse)
            ck(cudaEventRecord(ev_tjoin, st_tier), "tier join");
            ck(cudaStreamWaitEvent(st, ev_tjoin, 0), "tier join wait");
            tier_open = false;
        }
    }

    // the MTP layer on R rows: tokens d_tok, positions posarr, trunk residuals hin [R][hd] -> mtp_h [R][hd]
    void mtp_pass(int R, const int* d_tok, const int* posarr, const float* hin, bool wide = false) {
        const int il = hp.n_layer, ne = hp.n_embd, hc = hp.hc, hd = hp.hc_dim();
        const Layer& L = m.layers()[il];
        const GTensor& te = *m.tok_embd().t;
        float* e = A.f((int64_t) R * ne);
        k::embed_rows((int) te.type, tok_dev, row_bytes(te), ne, d_tok, R, e, st);
        float *hn = A.f((int64_t) R * hd), *en = A.f((int64_t) R * ne), *cat = A.f((int64_t) R * 2 * hd);
        k::rms_norm_rows(hin, 0, f(L.hnorm), hc, hn, 0, ne, R * hc, 1, hp.eps, 1.0f, st);
        k::rms_norm(e, f(L.enorm), en, ne, R, hp.eps, false, 1.0f, st);
        for (int c = 0; c < hc; ++c) k::copy_rows(en, ne, cat + (int64_t) c * 2 * ne, (int64_t) hc * 2 * ne, ne, R, st);
        k::copy_rows(hn, ne, cat + ne, 2 * ne, ne, R * hc, st);
        float* X = A.f((int64_t) R * hd);
        mv(L.eh_proj, cat, X, R * hc);
        std::vector<float*> inj0(R), inj1(R);
        float* xm = hc_mix(X, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, R, inj0.data());
        const int64_t is0 = inj_stride;
        float* bo = attn(il, xm, R, posarr, wide ? Wn : 0);
        float* Xa = A.f((int64_t) R * hd);
        k::hc_post_rows(X, bo, inj0[0], is0, Xa, ne, hc, R, st);
        float* xf = hc_mix(Xa, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, R, inj1.data());
        const int64_t is1 = inj_stride;
        float* fo = wide ? moe_wide(il, xf, R) : moe(il, xf, R, false);
        k::hc_post_rows(Xa, fo, inj1[0], is1, wide ? wide_mtp_out : mtp_h, ne, hc, R, st);
    }
    // the MTP head on one residual -> its argmax token
    void mtp_head(const float* h, int* tok) {
        const Layer& L = m.layers()[hp.n_layer];
        float* rn = hc_mix(h, L.nx_head_norm, L.nx_head_down, L.nx_head_up, 1, nullptr);
        if (dv_n) {
            float* lg = A.f(dv_n);
            mvt(*m.output().t, dv_w, dv_n, rn, lg, 1);
            k::argmax_rows(lg, 1, dv_n, d_vidx, st);
            k::map_token(d_vidx, d_vmap, tok, st);
            return;
        }
        float* lg = A.f(hp.n_vocab);
        mv(m.output(), rn, lg, 1);
        k::argmax_rows(lg, 1, hp.n_vocab, tok, st);
    }
    // chained drafts d_win[2..W) from h_sel (the residual that drafted d_win[1])
    void chain() {
        const int hd = hp.hc_dim();
        for (int t = 2; t < Wn; ++t) {
            k::chain_setup(d_win, t, d_dpos, d_mtok, d_mpos, st);
            mtp_pass(1, d_mtok, d_mpos, h_sel);
            k::copy_rows(mtp_h, hd, h_sel, hd, hd, 1, st);
            mtp_head(h_sel, d_win + t);
        }
    }

    void round() {
        const int hd = hp.hc_dim();
        k::round_begin(d_win, Wn, d_pos, d_vpos, d_toks, st);
        verify(Wn);
        k::accept(d_am, d_win, Wn, d_toks, d_pos, d_p0, d_a, d_commit, d_dpos, d_mtok, d_mpos, ring_d, ringn_d, ring_cap,
                  d_gen, d_eog, n_eog, d_stop, st);
        if (sig_on)
            k::sig_commit(logits_win, hp.n_vocab, d_sigrow, d_toks, d_p0, d_a, Wn, ringn_d, ring_cap, sig_d, d_winids,
                          hp.n_layer, kMaxW * hp.n_expert_used, hp.n_expert_used, hp.n_expert, d_hist, d_sigst, st);
        if (probe_cap) k::probe_commit(d_probe, probe_n, kMaxW, hp.n_embd, d_a, ringn_d, probe_cap, probe_d, st);
        mtp_pass(Wn, d_mtok, d_mpos, h_win);   // catch-up: rows 1..a real, the rest overwritten before they are read
        k::select_row(mtp_h, d_a, -1, hd, h_sel, st);
        mtp_head(h_sel, d_win + 1);
        chain();
    }

    // ---- the CPU side
    std::vector<int64_t> ple_rows(const int* toks, int back, int t) const {   // toks[back + t] is the token
        std::vector<int64_t> ctx(hp.ple_ngram), idx(hp.ple_heads);
        ctx[0] = toks[back + t];
        bool cut = false;
        for (int s = 1; s < hp.ple_ngram; ++s) {
            const int64_t v = cut ? -1 : toks[back + t - s];
            cut = cut || v < 0 || v == hp.ple_eos;
            ctx[s] = cut ? hp.ple_eos : v;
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
    // spins while the GPU is busy; after 50 ms without a door (the engine idle: a chat waiting for input) it polls
    // once a millisecond instead, so an idle session costs no CPU core
    bool wait_door(const Box& b, uint32_t& seen) {
        auto t0 = std::chrono::steady_clock::now();
        bool idle = false;
        for (uint32_t i = 1;; ++i) {
            const uint32_t d = b.h->door.v;
            if (d != seen) { seen = d; std::atomic_thread_fence(std::memory_order_acquire); return true; }
            if (quit.load(std::memory_order_relaxed)) return false;
            if (idle) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            else {
                _mm_pause();
                if ((i & 4095) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(50)) idle = true;
            }
        }
    }
    void answer_plan(const Box& b, uint32_t seen) {
        std::atomic_thread_fence(std::memory_order_release);
        b.h->plan.v = seen;
    }
    SlotPtr host_expert(int l, int e) const {   // device-mapped addresses of expert e's bytes in pinned host memory
        const Layer& L = m.layers()[l];
        const size_t bg = L.gate_exps.t->nbytes / hp.n_expert, bu = L.up_exps.t->nbytes / hp.n_expert,
                     bd = L.down_exps.t->nbytes / hp.n_expert;
        return {devmap(L.gate_exps.host + bg * e), devmap(L.up_exps.host + bu * e), devmap(L.down_exps.host + bd * e)};
    }
    void add_copy(k::Plan& P, const SlotPtr& src, const SlotPtr& dst, int l) {
        const Layer& L = m.layers()[l];
        const uint64_t b[3] = {L.gate_exps.t->nbytes / hp.n_expert, L.up_exps.t->nbytes / hp.n_expert,
                               L.down_exps.t->nbytes / hp.n_expert};
        const void* s3[3] = {src.g, src.u, src.d};
        const void* d3[3] = {dst.g, dst.u, dst.d};
        for (int i = 0; i < 3; ++i) P.jobs[P.njobs++] = {s3[i], (void*) d3[i], b[i]};
        if (!prefilling.load()) ps.pcie_bytes += (double) (b[0] + b[1] + b[2]);   // decode statistics
    }
    // the dispatch plan of layer l for the published window: the policy's decision (static residency in prefill)
    void plan(int l, int R, const int* ids, k::Plan& P) {
        const int kx = hp.n_expert_used;
        int qidx[512];
        for (int i = 0; i < R * kx; ++i) qidx[ids[i]] = -1;
        std::vector<Routed> in;
        for (int i = 0; i < R * kx; ++i) {
            int& q = qidx[ids[i]];
            if (q < 0) { q = (int) in.size(); in.push_back({ids[i], 0}); }
            ++in[q].rows;
        }
        std::vector<Where> where;
        const bool pre = prefilling.load();
        if (pre && pf_static) {
            where.resize(in.size());
            for (size_t q = 0; q < in.size(); ++q)
                where[q] = policy->resident(l, in[q].expert) ? Where::Vram : o.deterministic ? Where::Pcie : Where::Cpu;
        } else {
            policy->dispatch(l, in, where);
            if (o.deterministic)   // (white-box) the GPU's kernels for every expert: the CPU's rounding differs
                for (auto& w : where) if (w == Where::Cpu) w = Where::Pcie;
            int nmiss = 0;
            for (size_t q = 0; q < in.size() && !pre; ++q) {
                ps.w_rows += in[q].rows;
                if (where[q] == Where::Vram) ps.w_res += in[q].rows;
                else ++nmiss;
            }
            if (rdump && !pre) {
                std::fprintf(rdump, "%d %d %zu %d |", l, R, in.size(), nmiss);
                for (size_t q = 0; q < in.size(); ++q)
                    std::fprintf(rdump, " %d:%d:%d", in[q].expert, in[q].rows, where[q] == Where::Vram ? 1 : 0);
                std::fprintf(rdump, "\n");
            }
        }
        P.njobs = 0;
        P.pad[0] = -1;   // (no tier copies)
        std::vector<SlotPtr> dst(in.size());
        std::vector<char> streamed(in.size(), 0);
        int nf = 0;
        const Layer& L = m.layers()[l];
        const size_t bg = L.gate_exps.t->nbytes / hp.n_expert, bu = L.up_exps.t->nbytes / hp.n_expert;
        for (size_t q = 0; q < in.size(); ++q) {
            const int e = in[q].expert;
            if (where[q] == Where::Cpu) { ps.cpu += !pre; continue; }
            const int32_t s = policy->slot(l, e);
            if (where[q] == Where::Vram) { dst[q] = slot_ptr[s]; ps.vram += !pre; continue; }
            streamed[q] = 1;
            ps.pcie += !pre;   // streamed: into its new slot when admitted, else into the fetch area
            if (s >= 0) dst[q] = slot_ptr[s];
            else {
                if (nf >= kFetchMax) throw std::runtime_error("engine: too many streamed experts in a layer");
                char* a = fetch_area + (size_t) nf++ * fetch_stride;
                dst[q] = {a, a + bg, a + bg + bu};
            }
            add_copy(P, host_expert(l, e), dst[q], l);
        }
        for (int i = 0; i < R * kx; ++i) {
            const int q = qidx[ids[i]];
            P.cpu[i] = where[q] == Where::Cpu;
            P.str[i] = streamed[q];
            P.pg[i] = dst[q].g;
            P.pu[i] = dst[q].u;
            P.pd[i] = dst[q].d;
        }
        if (!(pre && pf_static)) {
            for (int t = 0; t < R; ++t) {
                last_cpu[l][t].clear();
                for (int s = 0; s < kx; ++s)
                    if (P.cpu[t * kx + s]) last_cpu[l][t].push_back(ids[t * kx + s]);
            }
            P.pad[0] = P.njobs;   // jobs from here on are tier copies
            for (size_t n = 0; n < copy_quota && !copy_queue.empty() && P.njobs + 3 <= k::kPlanJobs; ++n) {
                const ExpertPolicy::Copy c = copy_queue.back();
                copy_queue.pop_back();
                add_copy(P, host_expert(c.layer, c.expert), slot_ptr[c.slot], c.layer);
                ++ps.tier_copies;
            }
        }
    }
    void answer(const Box& b, uint32_t seen) {
        std::atomic_thread_fence(std::memory_order_release);
        b.h->ack.v = seen;
    }
    // the PLE rows, on their own thread: a cold row is a disk read, so this must not hold up layer 0's MoE plan
    void ple_server() {
        const int back = hp.ple_ngram - 1, nh = hp.ple_heads;
        const uint8_t* table = m.ple_table().host;
        uint32_t seen_ple = 0;
        using clk = std::chrono::steady_clock;
        auto us_since = [](clk::time_point a) { return std::chrono::duration<double, std::micro>(clk::now() - a).count(); };
        for (;;) {
            const auto tw = clk::now();
            if (!wait_door(ple_box, seen_ple)) return;
            ct.ple_wait.push_back(us_since(tw));
            {
                const auto t0 = std::chrono::steady_clock::now();
                const int R = ple_box.h->W;
                const int* toks = (const int*) (ple_box.ph + pt_off);
                char* rows = ple_box.ph + prow_off;
                // the window's rows sit at hashed places in an 11 GiB mapped table: a row not in the file cache is a
                // disk read. Ask for all of them at once (the SSD serves them in parallel), then copy.
                ple_src.clear();
                for (int t = 0; t < R; ++t) {
                    const auto idx = ple_rows(toks, back, t);
                    for (int h = 0; h < nh; ++h) ple_src.push_back(table + ple_prb * (size_t) idx[h]);
                }
#ifdef _WIN32
                if (ple_prefetch) {
                    WIN32_MEMORY_RANGE_ENTRY rng[64];
                    int nr = 0;
                    for (const uint8_t* a : ple_src) {
                        if (nr == 64) break;
                        rng[nr].VirtualAddress = (void*) a;
                        rng[nr].NumberOfBytes = ple_prb;
                        ++nr;
                    }
                    PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) nr, rng, 0);
                }
#endif
                for (size_t i = 0; i < ple_src.size(); ++i) std::memcpy(rows + i * ple_prb, ple_src[i], ple_prb);
                answer(ple_box, seen_ple);
                ct.ple.push_back(us_since(t0));
                cs.ple_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                ++cs.ple_n;
            }
        }
    }
    void coordinator() {
        const int ne = hp.n_embd, kx = hp.n_expert_used;
        std::vector<cpu::ExpertMat> mg, mu, md;
        for (int il = 0; il < hp.n_layer; ++il) {
            const Layer& L = m.layers()[il];
            mg.push_back(cpu::ExpertMat::of(*L.gate_exps.t, L.gate_exps.host));
            mu.push_back(cpu::ExpertMat::of(*L.up_exps.t, L.up_exps.host));
            md.push_back(cpu::ExpertMat::of(*L.down_exps.t, L.down_exps.host));
        }
        std::vector<uint32_t> seen(hp.n_layer, 0);
        std::vector<float> tmp((size_t) kx * ne);
        using clk = std::chrono::steady_clock;
        auto us_since = [](clk::time_point a) { return std::chrono::duration<double, std::micro>(clk::now() - a).count(); };
        for (;;) {
            for (int il = 0; il < hp.n_layer; ++il) {
                const Box& b = moe_box[il];
                const auto td = clk::now();
                if (!wait_door(b, seen[il])) return;
                if (il == 0) ct.l0_door.push_back(us_since(td));
                const auto t0 = std::chrono::steady_clock::now();
                int nexp = 0;
                const int R = b.h->W;
                const float* x = (const float*) (b.ph + mx_off);
                const int* ids = (const int*) (b.ph + mids_off);
                float* res = (float*) (b.ph + mres_off);
                k::Plan& P = *(k::Plan*) (b.ph + mplan_off);
                plan(il, R, ids, P);
                answer_plan(b, seen[il]);
                ct.plan.push_back(us_since(t0));
                const int* cpu = P.cpu;
                for (int t = 0; t < R; ++t) {
                    int sl[64], ce[64], n = 0;
                    for (int s = 0; s < kx; ++s)
                        if (cpu[t * kx + s]) { sl[n] = s; ce[n] = ids[t * kx + s]; ++n; }
                    if (!n) continue;
                    nexp += n;
                    pool->ffn(mg[il], mu[il], md[il], x + (size_t) t * ne, ce, n, tmp.data());
                    for (int i = 0; i < n; ++i)
                        std::memcpy(res + ((size_t) t * kx + sl[i]) * ne, tmp.data() + (size_t) i * ne, (size_t) ne * 4);
                }
                answer(b, seen[il]);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                cs.moe_us += us;
                ++cs.moe_n;
                if (nexp) { ++cs.cpu_layers; cs.cpu_experts += nexp; cs.layer_us.push_back(us); }
            }
            const auto tt = clk::now();
            const bool pre = prefilling.load();
            if (!(pre && pf_static)) {   // a window is done: the adaptive tier's clock (prefill passes too)
                if (!copy_queue.empty()) throw std::runtime_error("engine: tier copies left over at the window's end");
                policy->tick();
                if (!pre) {   // decode statistics
                    ++ps.windows;
                    ps.series.push_back(ps.w_rows > 0 ? ps.w_res / ps.w_rows : 0.0);
                    ps.rows += ps.w_rows;
                    ps.res_rows += ps.w_res;
                    ps.w_rows = ps.w_res = 0;
                }
                copy_queue.insert(copy_queue.end(), policy->new_copies.begin(), policy->new_copies.end());
                policy->new_copies.clear();
                copy_quota = (copy_queue.size() + hp.n_layer - 1) / hp.n_layer;
            }
            ct.tick.push_back(us_since(tt));
        }
    }
};

Engine::Engine(const Model& m, const EngineOptions& o) : I(std::make_unique<Impl>(m, o)) {
    Impl& E = *I;
    const HParams& hp = m.hp();
    static const bool llog = std::getenv("RUBY_LOAD_LOG") != nullptr;
    auto lt = std::chrono::steady_clock::now();
    auto lmark = [&](const char* w) {
        if (!llog) return;
        static const bool lsync = std::atoi(std::getenv("RUBY_LOAD_LOG")) > 1;
        if (lsync) cudaDeviceSynchronize();
        const auto n = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[load] engine %s %.0f ms\n", w, std::chrono::duration<double, std::milli>(n - lt).count());
        lt = n;
    };
    lmark("impl");
    if (o.W < 2 || o.W > kMaxW) throw std::runtime_error("engine: W must be 2..4");
    if (o.deterministic && o.W * hp.n_expert_used > Impl::kFetchMax)
        throw std::runtime_error("engine: deterministic mode needs W <= 3 (the fetch area)");
    if (hp.n_layer_all <= hp.n_layer) throw std::runtime_error("engine: the model has no MTP layer");
    ck(cudaStreamCreateWithFlags(&E.st, cudaStreamNonBlocking), "stream");
    ck(cudaStreamCreateWithFlags(&E.st_side, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreateWithFlags(&E.ev_fork, cudaEventDisableTiming), "event");
    ck(cudaEventCreateWithFlags(&E.ev_join, cudaEventDisableTiming), "event");
    ck(cudaStreamCreateWithFlags(&E.st_tier, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreateWithFlags(&E.ev_tfork, cudaEventDisableTiming), "event");
    ck(cudaEventCreateWithFlags(&E.ev_tjoin, cudaEventDisableTiming), "event");
    ck(cudaStreamCreateWithFlags(&E.st_copy, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreateWithFlags(&E.ev_cfork, cudaEventDisableTiming), "event");
    ck(cudaEventCreateWithFlags(&E.ev_cjoin, cudaEventDisableTiming), "event");
    E.A.init(256u << 20);
    const int hd = hp.hc_dim(), W8 = 8;
    for (int il = 0; il < hp.n_layer_all; ++il) {
        if (hp.recurrent[il]) {
            E.S[il] = E.keep<float>((int64_t) hp.ssm_v_heads * hp.ssm_state * hp.ssm_state);
            E.conv[il] = E.keep<float>((int64_t) hp.conv_dim() * (hp.ssm_conv - 1));
            E.logk[il] = E.keep<float>((int64_t) W8 * hp.ssm_v_heads * hp.ssm_state);
            E.logd[il] = E.keep<float>((int64_t) W8 * hp.ssm_v_heads * hp.ssm_state);
            E.logg[il] = E.keep<float>((int64_t) W8 * hp.ssm_v_heads);
            E.convlog[il] = E.keep<float>((int64_t) W8 * hp.conv_dim());
        } else {
            E.K[il] = E.keep<uint16_t>((int64_t) o.max_ctx * hp.n_head_kv * hp.head_dim);
            E.V[il] = E.keep<uint16_t>((int64_t) o.max_ctx * hp.n_head_kv * hp.head_dim);
            if (E.qsa(il)) {
                E.qsa_kp = hp.compress_ratio[il];
                E.KR[il] = E.keep<float>((int64_t) o.max_ctx * hp.idx_dim);
                E.KP[il] = E.keep<float>((int64_t) (o.max_ctx / E.qsa_kp + 1) * hp.idx_dim);
            }
        }
    }
    E.ple_hist = E.keep<float>((int64_t) (hp.ple_conv - 1) * hp.ple_ngram * hd);
    E.ple_log = E.keep<float>((int64_t) W8 * hd);
    for (int il = 0; il < hp.n_layer_all; ++il)
        if (hp.recurrent[il]) {
            const int64_t sv = (int64_t) hp.ssm_v_heads * hp.ssm_state;
            E.fixed_state.push_back({E.S[il], (size_t) (sv * hp.ssm_state) * 4});
            E.fixed_state.push_back({E.conv[il], (size_t) hp.conv_dim() * (hp.ssm_conv - 1) * 4});
            E.fixed_state.push_back({E.logk[il], (size_t) (W8 * sv) * 4});
            E.fixed_state.push_back({E.logd[il], (size_t) (W8 * sv) * 4});
            E.fixed_state.push_back({E.logg[il], (size_t) W8 * hp.ssm_v_heads * 4});
            E.fixed_state.push_back({E.convlog[il], (size_t) W8 * hp.conv_dim() * 4});
        }
    E.fixed_state.push_back({E.ple_hist, (size_t) (hp.ple_conv - 1) * hp.ple_ngram * hd * 4});
    E.fixed_state.push_back({E.ple_log, (size_t) W8 * hd * 4});
    E.d_samp = E.keep<k::SampleParams>(1);
    {
        k::SampleParams sp;
        sp.temp = o.temp;
        sp.top_p = o.top_p;
        sp.min_p = o.min_p;
        sp.top_k = o.top_k;
        sp.seed = o.seed;
        ck(cudaMemcpy(E.d_samp, &sp, sizeof sp, cudaMemcpyHostToDevice), "sampling");
        E.sampled = o.temp > 0.0f;
    }
    {
        void* d;
        E.abort_h = (volatile int*) E.mapped(256, &d);
        E.abort_d = (volatile int*) d;
    }
    for (int** p : {&E.d_commit, &E.d_pos, &E.d_p0, &E.d_a, &E.d_dpos, &E.d_gen, &E.d_limit, &E.d_stop, &E.d_pf_end,
                    &E.d_zero})
        *p = E.keep<int>(1);
    ck(cudaMalloc(&E.d_pubcnt, 4 * (size_t) hp.n_layer_all), "pubcnt");
    ck(cudaMemset(E.d_pubcnt, 0, 4 * (size_t) hp.n_layer_all), "pubcnt");
    if (o.stop_tokens.size() > 8) throw std::runtime_error("engine: at most 8 stop tokens");
    E.n_eog = (int) o.stop_tokens.size();
    E.d_eog = E.keep<int>(8);
    if (E.n_eog) ck(cudaMemcpy(E.d_eog, o.stop_tokens.data(), (size_t) E.n_eog * 4, cudaMemcpyHostToDevice), "stop tokens");
    E.d_toks = E.keep<int>(o.max_ctx + 16);
    for (int** p : {&E.d_win, &E.d_vpos, &E.d_mtok, &E.d_mpos, &E.d_am}) *p = E.keep<int>(8);
    E.h_win = E.keep<float>((int64_t) kMaxW * hd);
    E.logits_win = E.keep<float>((int64_t) kMaxW * hp.n_vocab);
    E.mtp_h = E.keep<float>((int64_t) kMaxW * hd);
    E.h_sel = E.keep<float>(hd);
    E.h_prev = E.keep<float>(hd);
    E.h_cat = E.keep<float>((int64_t) kMaxW * hd);
    // expert pointer tables; the MTP layer must be resident whole (its passes never hand off)
    for (int il = 0; il < hp.n_layer_all; ++il) {
        std::vector<const void*> t((size_t) hp.n_expert * 3);
        for (int e = 0; e < hp.n_expert; ++e) {
            const Model::ExpertDev d = m.expert_dev(il, e);
            t[e * 3] = d.gate;
            t[e * 3 + 1] = d.up;
            t[e * 3 + 2] = d.down;
            if (il >= hp.n_layer && !d.gate) throw std::runtime_error("engine: MTP experts must all be resident");
        }
        const void** dt = E.keep<const void*>((int64_t) t.size());
        ck(cudaMemcpy(dt, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice), "expert table");
        E.d_etab.push_back(dt);
    }
    // the embedding table, pinned and mapped (rows read by the GPU)
    {
        const W& te = m.tok_embd();
        void* h = E.mapped(te.t->nbytes, &E.tok_dev);
        std::memcpy(h, te.host, te.t->nbytes);
    }
    // the output ring and the boxes
    E.ring_cap = o.max_ctx + 16;
    {
        void* d;
        E.ring_h = (int*) E.mapped((size_t) E.ring_cap * 4, &d);
        E.ring_d = (int*) d;
        E.ringn_h = (volatile int*) E.mapped(256, &d);
        E.ringn_d = (volatile int*) d;
    }
    if (o.signals) {   // white-box signals: nothing allocated without them
        E.sig_on = true;
        void* d;
        E.sig_h = (k::SigTok*) E.mapped((size_t) E.ring_cap * sizeof(k::SigTok), &d);
        E.sig_d = (k::SigTok*) d;
        E.d_sigrow = E.keep<k::SigRow>(kMaxW);
        E.d_sigst = E.keep<k::SigState>(1);
        E.d_hist = E.keep<unsigned>((int64_t) 2 * hp.n_layer * hp.n_expert);
        E.d_winids = E.keep<int>((int64_t) hp.n_layer * kMaxW * hp.n_expert_used);
        ck(cudaMemset(E.d_winids, 0xff, (size_t) hp.n_layer * kMaxW * hp.n_expert_used * 4), "signals");
        ck(cudaMemset(E.d_hist, 0, (size_t) 2 * hp.n_layer * hp.n_expert * 4), "signals");
    }
    if (!o.probe_layers.empty()) {   // white-box probes: nothing allocated without them
        E.probe_slot.assign(hp.n_layer, -1);
        for (int l : o.probe_layers) {
            if (l < 0 || l >= hp.n_layer) throw std::runtime_error("engine: probe layer " + std::to_string(l) + " out of range");
            if (E.probe_slot[l] < 0) E.probe_slot[l] = E.probe_n++;
        }
        if (E.probe_n != (int) o.probe_layers.size()) throw std::runtime_error("engine: probe layers repeat");
        E.d_probe = E.keep<float>((int64_t) E.probe_n * kMaxW * hp.n_embd);
        if (o.probe_tokens > 0) {
            E.probe_cap = o.probe_tokens;
            void* d;
            E.probe_h = (uint16_t*) E.mapped((size_t) E.probe_cap * E.probe_n * hp.n_embd * 2, &d);
            E.probe_d = (uint16_t*) d;
        }
    }
    const int ne = hp.n_embd, kx = hp.n_expert_used;
    E.mx_off = 0;
    E.mids_off = al((size_t) kMaxW * ne * 4);
    E.mcpu_off = E.mids_off + al((size_t) kMaxW * kx * 4);
    E.mres_off = E.mcpu_off + al((size_t) kMaxW * kx * 4);
    E.mplan_off = E.mres_off + al((size_t) kMaxW * kx * ne * 4);
    const size_t moe_bytes = E.mplan_off + al(sizeof(k::Plan));
    if (kMaxW * kx > k::kPlanSlots) throw std::runtime_error("engine: plan slots");
    for (int il = 0; il < hp.n_layer; ++il) E.moe_box.push_back(E.box(moe_bytes));
    E.ple_prb = row_bytes(*m.ple_table().t);
    if ((hp.ple_heads * E.ple_prb) % 16) throw std::runtime_error("engine: PLE rows of a token not a multiple of 16 bytes");
    E.pt_off = 0;
    E.prow_off = al((size_t) (hp.ple_ngram - 1 + kMaxW) * 4);
    E.ple_box = E.box(E.prow_off + al((size_t) kMaxW * hp.ple_heads * E.ple_prb));
    lmark("buffers+boxes");
    // pin every trunk expert in place: register the mapped GGUF ranges holding them (read-only, device-mapped)
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<uintptr_t, uintptr_t>> rg;
        for (int il = 0; il < hp.n_layer; ++il) {
            const Layer& L = m.layers()[il];
            for (const W* w : {&L.gate_exps, &L.up_exps, &L.down_exps}) {
                const uintptr_t a = (uintptr_t) w->host, b = a + w->t->nbytes;
                rg.push_back({a & ~(uintptr_t) 4095, (b + 4095) & ~(uintptr_t) 4095});
            }
        }
        std::sort(rg.begin(), rg.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        for (const auto& r : rg)
            if (!merged.empty() && r.first <= merged.back().second) merged.back().second = std::max(merged.back().second, r.second);
            else merged.push_back(r);
        // fault the pages in from several threads first: the driver locks them on its next CUDA call (measured
        // 2.9 s single-threaded -> 0.6 s here + 1.5 s lock with 8 threads); RUBY_PREFAULT=0: off
        static const int pft = std::getenv("RUBY_PREFAULT") ? std::atoi(std::getenv("RUBY_PREFAULT")) : 8;
        if (pft > 0) {
            uint64_t all = 0;
            for (const auto& r : merged) all += r.second - r.first;
            std::atomic<uint64_t> next{0};
            const uint64_t step = 64ull << 20;
            std::vector<std::thread> th;
            for (int t = 0; t < pft; ++t)
                th.emplace_back([&] {
                    volatile uint8_t sink = 0;
                    for (uint64_t at; (at = next.fetch_add(step)) < all;) {
                        uint64_t off = at;   // the merged range holding byte 'at' of the concatenation
                        for (const auto& r : merged) {
                            const uint64_t n = r.second - r.first;
                            if (off >= n) { off -= n; continue; }
                            const uint8_t* p0 = (const uint8_t*) r.first + off;
                            const uint64_t len = std::min<uint64_t>(step, n - off);
                            for (uint64_t i = 0; i < len; i += 4096) sink ^= p0[i];
                            break;
                        }
                    }
                    (void) sink;
                });
            for (auto& t : th) t.join();
        }
        uint64_t total = 0;
        for (const auto& r : merged) {
            void* d;
            ck(cudaHostRegister((void*) r.first, r.second - r.first, cudaHostRegisterMapped | cudaHostRegisterReadOnly),
               "registering the expert pages");
            ck(cudaHostGetDevicePointer(&d, (void*) r.first, 0), "registered pointer");
            E.regs.push_back({(const uint8_t*) r.first, r.second - r.first, (const uint8_t*) d});
            total += r.second - r.first;
        }
        std::fprintf(stderr, "engine: %.2f GiB of experts pinned in place (%zu ranges, %.1f s)\n", total / 1073741824.0,
                     merged.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    lmark("register");
    // the policy: slot s = the s-th trunk expert the model placed in the arena, in placement order
    {
        Ranking pr;
        std::vector<uint8_t> seen((size_t) hp.n_layer * hp.n_expert, 0);
        for (const auto& [l, e] : m.ranking())
            if (l < hp.n_layer && m.placement().slot_of(l, e) >= 0 && !seen[(size_t) l * hp.n_expert + e]) {
                seen[(size_t) l * hp.n_expert + e] = 1;
                pr.emplace_back(l, e);
                const Model::ExpertDev d = m.expert_dev(l, e);
                E.slot_ptr.push_back({d.gate, d.up, d.down});
            }
        const int n_slots = (int) pr.size();
        for (const auto& [l, e] : m.ranking())
            if (l < hp.n_layer && !seen[(size_t) l * hp.n_expert + e]) { seen[(size_t) l * hp.n_expert + e] = 1; pr.emplace_back(l, e); }
        PolicyParams pp;
        // RUBY_BUDGET=window_us[,cpu_fixed,cpu_row,pcie_expert][,cpu]: ruby's per-layer CPU/PCIe split (experiment)
        if (const char* b = std::getenv("RUBY_BUDGET")) {
            float v[4] = {100.0f, 35.0f, 90.0f, 45.0f};
            int nv = std::sscanf(b, "%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3]);
            (void) nv;
            pp.budget = true;
            pp.window_us = v[0];
            pp.prefer_pcie = std::strstr(b, "cpu") == nullptr;
            pp.cost.assign(hp.n_layer, PolicyParams::LayerCost{v[1], v[2], v[3]});
        }
        if (const char* q = std::getenv("RUBY_PCIE_NUM")) pp.pcie_num = std::atoi(q);   // Strata share, of 256
        E.policy = std::make_unique<ExpertPolicy>(hp.n_layer, hp.n_expert, pr, n_slots, pp);
        size_t mx = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            const Layer& L = m.layers()[il];
            mx = std::max(mx, (size_t) ((L.gate_exps.t->nbytes + L.up_exps.t->nbytes + L.down_exps.t->nbytes) / hp.n_expert));
        }
        E.fetch_stride = al(mx);
        E.fetch_area = (char*) E.keep<char>((int64_t) E.fetch_stride * Impl::kFetchMax);
        E.last_cpu.assign(hp.n_layer, std::vector<std::vector<int>>(kMaxW));
    }
    lmark("policy");
    if (o.draft_vocab > 0) {
        std::vector<int> ids;
        if (!o.draft_vocab_file.empty()) {
            std::FILE* f = std::fopen(o.draft_vocab_file.c_str(), "r");
            if (!f) throw std::runtime_error("engine: cannot read " + o.draft_vocab_file);
            std::vector<uint8_t> seen(hp.n_vocab, 0);
            int v;
            while (std::fscanf(f, "%d", &v) == 1 && (int) ids.size() < o.draft_vocab)
                if (v >= 0 && v < hp.n_vocab && !seen[v]) { seen[v] = 1; ids.push_back(v); }
            std::fclose(f);
        } else
            for (int i = 0; i < (int) (sizeof(kDraftVocab) / sizeof(kDraftVocab[0])) && (int) ids.size() < o.draft_vocab; ++i)
                if (kDraftVocab[i] < hp.n_vocab) ids.push_back(kDraftVocab[i]);
        const W& ow = m.output();
        if (!ow.host) throw std::runtime_error("engine: the output head has no host copy to gather from");
        const size_t rb = ow.t->nbytes / ow.t->nrows();
        std::vector<uint8_t> buf(rb * ids.size());
        for (size_t r = 0; r < ids.size(); ++r) std::memcpy(buf.data() + r * rb, ow.host + rb * ids[r], rb);
        E.dv_w = E.keep<uint8_t>((int64_t) buf.size());
        ck(cudaMemcpy(E.dv_w, buf.data(), buf.size(), cudaMemcpyHostToDevice), "draft head");
        E.d_vmap = E.keep<int>((int64_t) ids.size());
        ck(cudaMemcpy(E.d_vmap, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "draft vocab");
        E.d_vidx = E.keep<int>(1);
        E.dv_n = (int) ids.size();
        std::fprintf(stderr, "engine: draft heads over %d tokens (%.1f MiB)\n", E.dv_n, buf.size() / 1048576.0);
    }
    if (!o.route_dump.empty() && !(E.rdump = std::fopen(o.route_dump.c_str(), "w")))
        throw std::runtime_error("engine: cannot write " + o.route_dump);
    lmark("draft");
    E.pool = std::make_unique<cpu::ExpertPool>(o.cpu_threads);
    lmark("pool");
    // RUBY_PRIO: 1 = coordinator, PLE and pool threads at THREAD_PRIORITY_HIGHEST; 2 = also HIGH_PRIORITY_CLASS
    const char* pe = std::getenv("RUBY_PRIO");
    const int prio = pe ? std::atoi(pe) : 0;
    auto raise = [prio]() {
#ifdef _WIN32
        if (prio >= 1) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    };
#ifdef _WIN32
    if (prio >= 2) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    if (prio >= 1) E.pool->set_priority(THREAD_PRIORITY_HIGHEST);
#endif
    E.coord = std::thread([&E, raise] { raise(); E.coordinator(); });
    E.ple_thr = std::thread([&E, raise] { raise(); E.ple_server(); });
}

Engine::~Engine() = default;

cudaStream_t Engine::stream() const { return I->st; }
void Engine::sync() { ck(cudaStreamSynchronize(I->st), "sync"); }

void Engine::prefill(const std::vector<int32_t>& prompt) {
    reset_session();
    extend(prompt);
}

bool Engine::extend(const std::vector<int32_t>& prompt) {
    Impl& E = *I;
    const HParams& hp = E.hp;
    const int n_in = (int) prompt.size(), W = E.Wn, hd = hp.hc_dim();
    const int p0 = pos(), P = p0 + n_in;   // P: positions after the input
    if (n_in < 1 || P + 2 * kMaxW + 16 > E.o.max_ctx) throw std::runtime_error("engine: the context is full");
    // RUBY_EXTEND_LOG: a phase breakdown (each phase synced: for diagnosis only)
    static const bool xlog = std::getenv("RUBY_EXTEND_LOG") && std::atoi(std::getenv("RUBY_EXTEND_LOG")) != 0;
    using xclk = std::chrono::steady_clock;
    auto xt = xclk::now();
    std::string xs;
    auto mark = [&](const char* what) {
        if (!xlog) return;
        cudaDeviceSynchronize();
        const auto n = xclk::now();
        char b[64];
        std::snprintf(b, sizeof b, " %s %.1f", what, std::chrono::duration<double, std::milli>(n - xt).count());
        xs += b;
        xt = n;
    };
    if (p0 > 0) {
        if (!E.hprev_ready) {   // h_{p0-1}: the last verify's row a-1
            E.reset();
            k::select_row(E.h_win, E.d_a, -1, hd, E.h_prev, E.st);
        }
    } else
        ck(cudaMemsetAsync(E.h_prev, 0, (size_t) hd * 4, E.st), "h_prev");
    E.hprev_ready = false;
    *E.abort_h = 0;
    int last = 0;
    E.prefilling = true;   // static residency, no policy (Strata's decode windows start from the profile prefix)
    // the prompt's tokens into the history (round_begin rewrites them; the graph's passes read them from here)
    ck(cudaMemcpyAsync(E.d_toks + p0, prompt.data(), (size_t) n_in * 4, cudaMemcpyHostToDevice, E.st), "prompt");
    const int c_last = (n_in - 1) / W * W;   // the last pass (it alone needs the head, for the next token)
    auto eager = [&](int c0) {   // one pass from the host
        const int n = std::min(W, n_in - c0), pc = p0 + c0;
        const bool head = c0 == c_last || on_logits || E.pf_head_all;
        E.reset();
        ck(cudaMemcpyAsync(E.d_win, prompt.data() + c0, (size_t) n * 4, cudaMemcpyHostToDevice, E.st), "prefill window");
        ck(cudaMemcpyAsync(E.d_pos, &pc, 4, cudaMemcpyHostToDevice, E.st), "prefill pos");
        const int key = n * 2 + (head ? 1 : 0);
        if (E.pf_graph && !on_logits && !E.pf_head_all && E.pass_seen.count(key)) {
            auto it = E.g_pass.find(key);
            if (it == E.g_pass.end()) {
                cudaGraph_t g;
                ck(cudaStreamBeginCapture(E.st, cudaStreamCaptureModeThreadLocal), "capture");
                E.reset();
                E.pf_pass(n, head);
                ck(cudaStreamEndCapture(E.st, &g), "capture end");
                cudaGraphExec_t ex;
                ck(cudaGraphInstantiateWithFlags(&ex, g, 0), "instantiate");
                cudaGraphDestroy(g);
                it = E.g_pass.emplace(key, ex).first;
            }
            ck(cudaGraphLaunch(it->second, E.st), "prefill pass");
        } else {
            E.pf_pass(n, head);
            E.pass_seen.insert(key);
        }
        ck(cudaMemcpyAsync(E.d_commit, &n, 4, cudaMemcpyHostToDevice, E.st), "prefill commit");
        sync();
        if (on_logits)
            for (int t = 0; t < n; ++t) on_logits(pc + t, E.logits_win + (int64_t) t * hp.n_vocab);
        if (on_row)
            for (int t = 0; t < n; ++t) on_row(pc + t, t);
        last = n;
    };
    // wide prefill (M5.2): the passes between the first and the last in chunks of many tokens (RUBY_WIDE=0: off)
    static const int wide_chunk = std::getenv("RUBY_WIDE") ? std::atoi(std::getenv("RUBY_WIDE")) : 510;
    int wch = wide_chunk / W * W;
    // below RUBY_WIDE_MIN span tokens the WHILE graph of W-token passes is quicker (no chunk setup, no seed, CPU
    // experts for the misses instead of host reads; measured with the first pass folded in: 24 tokens 115 ms either
    // way, 30 tokens 144 ms passes vs 120 wide, 47 tokens 226 vs 152)
    static const int wide_min = std::getenv("RUBY_WIDE_MIN") ? std::atoi(std::getenv("RUBY_WIDE_MIN")) : 27;
    // a cached extend (passes already run: the small weights converted) needs no eager first pass: the chunks start at
    // the span's first token (their recurrent kernels apply the pending commit as a pass would). RUBY_WIDE_FIRST=0: off
    static const bool wide_first = !std::getenv("RUBY_WIDE_FIRST") || std::atoi(std::getenv("RUBY_WIDE_FIRST")) != 0;
    const int wf = wide_first && p0 > 0 && !E.pass_seen.empty() ? 0 : W;   // the first chunk's offset
    bool wide = wch >= W && c_last > 2 * W && (c_last - wf >= wide_min || !E.pf_graph || on_logits || E.pf_head_all);
    if (on_row) wide = false;   // (white-box probe dumps: every pass through verify, each position reported)
    std::vector<int> wctx;   // the tokens from position p0 - back (-1 before 0), for the PLE rows
    const int back = hp.ple_ngram - 1;
    // a short span reads its few routed missing experts from host memory instead of staging them all (measured,
    // cached extends at 4k / 32k context, host reads vs staging: 200 tokens 356 vs 449 ms at 4k, 300 tokens 475 vs
    // 545 at 4k and 600 vs 643 at 32k, 400 tokens 579 vs 624 at 4k but 766 vs 750 at 32k, where fewer are resident)
    static const int stage_min = std::getenv("RUBY_WIDE_STAGE_MIN") ? std::atoi(std::getenv("RUBY_WIDE_STAGE_MIN")) : 384;
    const bool wstage = c_last - wf >= stage_min;
    if (wide) {
        // the chunk from the free VRAM: the arena (~0.62 MiB a row measured at 510 rows: 0.75 taken), the row buffers,
        // the expert staging (two layers' missing experts), a margin left free (RUBY_WIDE_MARGIN MiB)
        E.snap_land();   // a deferred snapshot's device copy freed before the chunk is sized
        static const double margin = (std::getenv("RUBY_WIDE_MARGIN") ? std::atof(std::getenv("RUBY_WIDE_MARGIN")) : 128.0) * 1048576.0;
        if (!E.wb.base) {
            size_t nmax = 0, eb = 0;
            for (int il = 0; il < hp.n_layer; ++il) {
                size_t n = 0;
                for (int e = 0; e < hp.n_expert; ++e) n += E.policy->slot(il, e) < 0;
                nmax = std::max(nmax, n);
                const Layer& L = E.m.layers()[il];
                eb = std::max(eb, (size_t) ((L.gate_exps.t->nbytes + L.up_exps.t->nbytes + L.down_exps.t->nbytes) / hp.n_expert));
            }
            double stage = wstage ? 2.0 * (nmax + 16) * eb : 0.0;
            const double per_row = E.wide_row_bytes() + (4.0 * 1.25 + 1.0) * hd * 4 + 4.0 * hp.n_expert_used * hp.n_layer;
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            double rows = ((double) fr - margin - stage - 32.0 * 1048576.0) / per_row;
            E.wst_nb = 2;
            // one staging buffer when the second one costs chunk rows (a layer's copy is ~1% of its compute; a chunk
            // of 132 rows instead of ~330 cost ~25%), or forced by RUBY_WIDE_NB
            static const int nb_env = std::getenv("RUBY_WIDE_NB") ? std::atoi(std::getenv("RUBY_WIDE_NB")) : 0;
            const double rows1 = ((double) fr - margin - stage / 2 - 32.0 * 1048576.0) / per_row;
            const int span_rows = c_last - wf;
            if (wstage && (nb_env == 1 || (nb_env != 2 && (rows < 96 || (rows < wch && rows < span_rows && rows1 > 1.15 * rows))))) {
                stage /= 2;
                E.wst_nb = 1;
                rows = rows1;
            }
            if (rows < wch) wch = std::max(0, (int) rows) / W * W;
        }
        const int span = c_last - wf;   // the passes the chunks replace
        if (wch < 8 * W) wide = false;
        else {
            const int nch = (span + wch - 1) / wch;
            wch = ((span + nch - 1) / nch + W - 1) / W * W;   // equal chunks (the last one seeds the cache)
        }
    }
    mark("setup");
    if (wide) {
        try {
            E.wide_alloc(wch, (size_t) (E.wide_row_bytes() * wch) + (32u << 20));
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "engine: wide prefill off (%s)\n", ex.what());
            cudaGetLastError();
            wide = false;
        }
    }
    if (wide) {
        wctx.assign(back, -1);
        const int have = std::min(back, p0);
        if (have > 0)
            ck(cudaMemcpy(wctx.data() + back - have, E.d_toks + p0 - have, (size_t) have * 4, cudaMemcpyDeviceToHost), "context");
        wctx.insert(wctx.end(), prompt.begin(), prompt.end());   // wctx[back + i] = the token at p0 + i
    }
    for (int c0 = 0; c0 < n_in;) {
        if (*E.abort_h) { E.prefilling = false; return false; }
        if (wide && c0 >= wf && c0 < c_last) {   // every pass up to the last, layer-major
            mark("alloc+first");
            E.wide_tables(wstage);   // the residency now (the eager pass admits and swaps experts)
            mark("tables");
            E.wide_prefill(p0 + c0, c_last - c0, wch, std::vector<int>(wctx.begin() + c0, wctx.begin() + back + c_last));
            mark("wide");
            E.wide_seed();     // before the last pass: decode starts from the prompt's residency
            mark("seed");
            c0 = c_last;
            continue;
        }
        // the full passes between the first (eager: small weights get converted on first use, before any capture)
        // and the last: one WHILE graph, no host in the loop
        if (c0 > 0 && c0 < c_last && E.pf_graph && !on_logits && !E.pf_head_all) {
            if (!E.g_prefill) {
                cudaGraph_t outer;
                ck(cudaGraphCreate(&outer, 0), "graph");
                cudaGraphConditionalHandle h;
                ck(cudaGraphConditionalHandleCreate(&h, outer, 1, cudaGraphCondAssignDefault), "conditional");
                cudaGraphNodeParams cp{};
                cp.type = cudaGraphNodeTypeConditional;
                cp.conditional.handle = h;
                cp.conditional.type = cudaGraphCondTypeWhile;
                cp.conditional.size = 1;
                cudaGraphNode_t loop;
                ck(cudaGraphAddNode(&loop, outer, nullptr, nullptr, 0, &cp), "while node");
                ck(cudaStreamBeginCaptureToGraph(E.st, cp.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal), "capture");
                E.reset();
                k::pf_begin(E.d_toks, E.d_pos, W, E.d_win, E.st);
                E.pf_pass(W, false);
                k::pf_end(E.d_pos, W, E.d_commit, E.st);
                k::loop_ctl(E.d_pos, E.d_pf_end, E.d_zero, E.abort_d, E.d_pos, 0x7fffffff, h, E.st);
                cudaGraph_t cap;
                ck(cudaStreamEndCapture(E.st, &cap), "capture end");
                ck(cudaGraphInstantiateWithFlags(&E.g_prefill, outer, 0), "instantiate");
                cudaGraphDestroy(outer);
            }
            const int pc = p0 + c0, pe = p0 + c_last;
            ck(cudaMemcpy(E.d_pos, &pc, 4, cudaMemcpyHostToDevice), "prefill pos");
            ck(cudaMemcpy(E.d_pf_end, &pe, 4, cudaMemcpyHostToDevice), "prefill end");
            ck(cudaGraphLaunch(E.g_prefill, E.st), "prefill launch");
            sync();
            int reached;
            ck(cudaMemcpy(&reached, E.d_pos, 4, cudaMemcpyDeviceToHost), "prefill pos");
            c0 = reached - p0;
            last = W;
            continue;
        }
        eager(c0);
        c0 += W;
    }
    E.prefilling = false;
    if (wide && std::getenv("RUBY_WIDE_LOG")) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::fprintf(stderr, "wide prefill: chunk %d, arena peak %.0f MiB of %.0f, staging %s %.0f MiB, copied %.0f MiB, VRAM free %.0f MiB, seed copies %d (%.0f ms)\n",
                     wch, E.wide_peak / 1048576.0, E.wb.cap / 1048576.0, E.wide_staged ? "on" : "off", (double) E.wst_nb * E.wst_cap / 1048576.0,
                     E.wide_copy_mb, fr / 1048576.0, E.wide_seed_copies, E.wide_seed_ms);
    }
    mark("passes");
    if (wide && !std::getenv("RUBY_WIDE_KEEP")) { E.wide_free(); E.wide_host_free(); }
    mark("free");
    // the token after the prompt, the first window and its drafts
    int am[8];
    ck(cudaMemcpy(am, E.d_am, sizeof(am), cudaMemcpyDeviceToHost), "prefill argmax");
    const int c = am[last - 1], gen = 1;
    E.reset();
    ck(cudaMemcpy(E.d_pos, &P, 4, cudaMemcpyHostToDevice), "pos");
    ck(cudaMemcpy(E.d_dpos, &P, 4, cudaMemcpyHostToDevice), "dpos");
    ck(cudaMemcpy(E.d_win, &c, 4, cudaMemcpyHostToDevice), "win");
    ck(cudaMemcpy(E.d_mtok, &c, 4, cudaMemcpyHostToDevice), "mtok");
    ck(cudaMemcpy(E.d_mpos, &P, 4, cudaMemcpyHostToDevice), "mpos");
    ck(cudaMemcpy(E.d_gen, &gen, 4, cudaMemcpyHostToDevice), "gen");
    ck(cudaMemcpy(E.d_a, &last, 4, cudaMemcpyHostToDevice), "a");   // h_{P-1} = h_win row a-1, as after a round
    ck(cudaMemcpy(E.d_toks + P, &c, 4, cudaMemcpyHostToDevice), "pending");
    int stop = 0;
    for (int32_t t : E.o.stop_tokens) stop |= t == c;
    ck(cudaMemcpy(E.d_stop, &stop, 4, cudaMemcpyHostToDevice), "stop");
    E.ring_h[0] = c;
    *E.ringn_h = 1;
    if (E.sig_on) {   // the first token's signals: the last pass's row last - 1
        k::SigRow r;
        float lg;
        ck(cudaMemcpy(&r, E.d_sigrow + (last - 1), sizeof r, cudaMemcpyDeviceToHost), "signals");
        ck(cudaMemcpy(&lg, E.logits_win + (int64_t) (last - 1) * hp.n_vocab + c, 4, cudaMemcpyDeviceToHost), "signals");
        k::SigTok& g = E.sig_h[0];
        g.tok = c;
        g.lp = lg - r.lse;
        g.ent = r.ent;
        g.margin = r.tv[0] - r.tv[1];
        g.acc = g.rej = 0;
        g.span = 1;
        for (int i = 0; i < k::kSigK; ++i) { g.ti[i] = r.ti[i]; g.tlp[i] = r.tv[i] - r.lse; }
    }
    E.mtp_pass(1, E.d_mtok, E.d_mpos, E.h_win + (int64_t) (last - 1) * hd);
    k::copy_rows(E.mtp_h, hd, E.h_sel, hd, hd, 1, E.st);
    E.mtp_head(E.h_sel, E.d_win + 1);
    E.chain();
    sync();
    mark("tail");
    if (xlog) std::fprintf(stderr, "  [extend] %d tok at %d%s: ms%s\n", n_in, p0, wide ? " wide" : "", xs.c_str());
    return true;
}

void Engine::enqueue_round() {
    I->reset();
    I->round();
}

void Engine::round_graph() {
    Impl& E = *I;
    if (!E.g_round) {   // captured on first use (after prefill: every small weight is converted by then)
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(E.st, cudaStreamCaptureModeThreadLocal), "capture");
        E.reset();
        E.round();
        ck(cudaStreamEndCapture(E.st, &g), "capture end");
        ck(cudaGraphInstantiateWithFlags(&E.g_round, g, 0), "instantiate");
        cudaGraphDestroy(g);
    }
    ck(cudaGraphLaunch(E.g_round, E.st), "launch");
    sync();
    report();
}

void Engine::generate_async(int n_total) {
    Impl& E = *I;
    if (!E.g_while) {
        cudaGraph_t outer;
        ck(cudaGraphCreate(&outer, 0), "graph");
        cudaGraphConditionalHandle h;
        ck(cudaGraphConditionalHandleCreate(&h, outer, 1, cudaGraphCondAssignDefault), "conditional");
        cudaGraphNodeParams cp{};
        cp.type = cudaGraphNodeTypeConditional;
        cp.conditional.handle = h;
        cp.conditional.type = cudaGraphCondTypeWhile;
        cp.conditional.size = 1;
        cudaGraphNode_t loop;
        ck(cudaGraphAddNode(&loop, outer, nullptr, nullptr, 0, &cp), "while node");
        cudaGraph_t body = cp.conditional.phGraph_out[0];
        ck(cudaStreamBeginCaptureToGraph(E.st, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal), "capture");
        E.reset();
        E.round();
        k::loop_ctl(E.d_gen, E.d_limit, E.d_stop, E.abort_d, E.d_pos, E.o.max_ctx - 2 * kMaxW - 2, h, E.st);
        cudaGraph_t cap;
        ck(cudaStreamEndCapture(E.st, &cap), "capture end");
        ck(cudaGraphInstantiateWithFlags(&E.g_while, outer, 0), "instantiate");
        cudaGraphDestroy(outer);
    }
    int gen;
    ck(cudaMemcpy(&gen, E.d_gen, 4, cudaMemcpyDeviceToHost), "gen");
    if (gen >= n_total || stopped()) return;
    *E.abort_h = 0;
    ck(cudaMemcpy(E.d_limit, &n_total, 4, cudaMemcpyHostToDevice), "limit");
    ck(cudaGraphLaunch(E.g_while, E.st), "launch");
}
void Engine::generate(int n_total) {
    generate_async(n_total);
    sync();
}
bool Engine::running() const { return cudaStreamQuery(I->st) == cudaErrorNotReady; }
void Engine::wait() { sync(); }
void Engine::request_stop() { *I->abort_h = 1; }
int Engine::max_ctx() const { return I->o.max_ctx; }
void Engine::set_sampling(const Sampling& s) {
    Impl& E = *I;
    k::SampleParams sp;
    sp.temp = s.temp;
    sp.top_p = s.top_p;
    sp.min_p = s.min_p;
    sp.top_k = s.top_k;
    sp.seed = s.seed;
    sync();
    ck(cudaMemcpy(E.d_samp, &sp, sizeof sp, cudaMemcpyHostToDevice), "sampling");
    const bool sm = s.temp > 0.0f;
    if (sm != E.sampled) {   // argmax <-> sampler: the graphs hold the other kernel
        E.sampled = sm;
        if (E.g_round) { cudaGraphExecDestroy(E.g_round); E.g_round = nullptr; }
        if (E.g_while) { cudaGraphExecDestroy(E.g_while); E.g_while = nullptr; }
        E.drop_pass_graphs();
    }
}
std::vector<int32_t> Engine::history() const {
    const int p = pos();
    std::vector<int32_t> h((size_t) p + 1);
    ck(cudaMemcpy(h.data(), I->d_toks, h.size() * 4, cudaMemcpyDeviceToHost), "history");
    return h;
}
void Engine::reset_session() {
    Impl& E = *I;
    sync();
    for (auto& [p, n] : E.fixed_state) ck(cudaMemset(p, 0, n), "reset");
    ck(cudaMemset(E.h_prev, 0, (size_t) E.hp.hc_dim() * 4), "reset");
    for (int* p : {E.d_commit, E.d_pos, E.d_gen, E.d_stop, E.d_a}) ck(cudaMemset(p, 0, 4), "reset");
    *E.ringn_h = 0;
    E.hprev_ready = false;
}
// the KV rows of positions [0, n): every attention layer's K and V
static void kv_rows(std::map<int, uint16_t*>& K, std::map<int, uint16_t*>& V, size_t row_bytes, int n,
                    std::vector<std::pair<void*, size_t>>& out) {
    for (auto& [il, p] : K) out.push_back({p, row_bytes * n});
    for (auto& [il, p] : V) out.push_back({p, row_bytes * n});
}
// the QSA rows of positions [0, n): raw keys, and the pooled keys of the pools complete before n
static void qsa_rows(std::map<int, float*>& KR, std::map<int, float*>& KP, int D, int kp, int n,
                     std::vector<std::pair<void*, size_t>>& out) {
    for (auto& [il, p] : KR) out.push_back({p, (size_t) D * 4 * n});
    for (auto& [il, p] : KP) out.push_back({p, (size_t) D * 4 * (n / kp)});
}
void Engine::flush_saves() { I->snap_land(); }
void Engine::save(Snapshot& s, bool deferred) {
    Impl& E = *I;
    E.snap_land();
    sync();
    const auto ts0 = std::chrono::steady_clock::now();
    const int p = pos(), hd = E.hp.hc_dim();
    if (p > 0 && !E.hprev_ready) {   // h_{pos-1}: the last verify's row a-1
        E.reset();
        k::select_row(E.h_win, E.d_a, -1, hd, E.h_prev, E.st);
        sync();
        E.hprev_ready = true;
    }
    std::vector<std::pair<void*, size_t>> parts = E.fixed_state;
    parts.push_back({E.h_prev, (size_t) hd * 4});
    parts.push_back({E.d_commit, 4});
    if (s.kv) {
        kv_rows(E.K, E.V, (size_t) E.hp.n_head_kv * E.hp.head_dim * 2, p, parts);
        if (E.qsa_kp) qsa_rows(E.KR, E.KP, E.hp.idx_dim, E.qsa_kp, p, parts);
    }
    size_t total = 0;
    for (auto& pr : parts) total += pr.second;
    size_t at = 0;
    uint8_t* b = total <= ((size_t) 128 << 20) ? E.snap_bounce(total) : nullptr;
    if (b && deferred && !s.kv) {
        if (cudaMalloc((void**) &E.snap_dev, total) == cudaSuccess) {
            if (!E.st_snap) {
                ck(cudaStreamCreateWithFlags(&E.st_snap, cudaStreamNonBlocking), "stream");
                ck(cudaEventCreateWithFlags(&E.ev_snap, cudaEventDisableTiming), "event");
                ck(cudaEventCreateWithFlags(&E.ev_snap0, cudaEventDisableTiming), "event");
            }
            for (auto& [ptr, n] : parts) {
                ck(cudaMemcpyAsync(E.snap_dev + at, ptr, n, cudaMemcpyDeviceToDevice, E.st), "snapshot");
                at += n;
            }
            ck(cudaEventRecord(E.ev_snap0, E.st), "snapshot");
            ck(cudaStreamWaitEvent(E.st_snap, E.ev_snap0, 0), "snapshot");
            ck(cudaMemcpyAsync(b, E.snap_dev, total, cudaMemcpyDeviceToHost, E.st_snap), "snapshot");
            ck(cudaEventRecord(E.ev_snap, E.st_snap), "snapshot");
            s.pos = p;
            s.history = history();
            s.data.resize(total);
            E.snap_pend = &s;
            E.snap_pend_n = total;
            return;
        }
        cudaGetLastError();
        E.snap_dev = nullptr;
    }
    s.data.resize(total);
    if (b) {
        for (auto& [ptr, n] : parts) {
            ck(cudaMemcpyAsync(b + at, ptr, n, cudaMemcpyDeviceToHost, E.st), "snapshot");
            at += n;
        }
        sync();
        const auto tm = std::chrono::steady_clock::now();
        std::memcpy(s.data.data(), b, total);
        static const bool slog = std::getenv("RUBY_SNAP_LOG") != nullptr;
        if (slog) std::fprintf(stderr, "  [snap] %.1f MiB in %zu parts, copy+sync to %.1f ms, memcpy %.1f ms\n", total / 1048576.0, parts.size(),
                               std::chrono::duration<double, std::milli>(tm - ts0).count(),
                               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm).count());
    } else
        for (auto& [ptr, n] : parts) {
            ck(cudaMemcpy(s.data.data() + at, ptr, n, cudaMemcpyDeviceToHost), "snapshot");
            at += n;
        }
    s.pos = p;
    s.history = history();
}
void Engine::load(const Snapshot& s) {
    Impl& E = *I;
    if (s.pos < 0 || s.pos + 16 > E.o.max_ctx || (int) s.history.size() != s.pos + 1)
        throw std::runtime_error("engine: snapshot does not fit this context");
    E.snap_land();
    sync();
    const int hd = E.hp.hc_dim();
    std::vector<std::pair<void*, size_t>> parts = E.fixed_state;
    parts.push_back({E.h_prev, (size_t) hd * 4});
    parts.push_back({E.d_commit, 4});
    if (s.kv) {
        kv_rows(E.K, E.V, (size_t) E.hp.n_head_kv * E.hp.head_dim * 2, s.pos, parts);
        if (E.qsa_kp) qsa_rows(E.KR, E.KP, E.hp.idx_dim, E.qsa_kp, s.pos, parts);
    }
    size_t total = 0;
    for (auto& pr : parts) total += pr.second;
    if (total != s.data.size()) throw std::runtime_error("engine: snapshot size mismatch");
    size_t at = 0;
    if (uint8_t* b = total <= ((size_t) 128 << 20) ? E.snap_bounce(total) : nullptr) {
        std::memcpy(b, s.data.data(), total);
        for (auto& [ptr, n] : parts) {
            ck(cudaMemcpyAsync(ptr, b + at, n, cudaMemcpyHostToDevice, E.st), "restore");
            at += n;
        }
        sync();
    } else
        for (auto& [ptr, n] : parts) {
            ck(cudaMemcpy(ptr, s.data.data() + at, n, cudaMemcpyHostToDevice), "restore");
            at += n;
        }
    ck(cudaMemcpy(E.d_toks, s.history.data(), s.history.size() * 4, cudaMemcpyHostToDevice), "restore");
    ck(cudaMemcpy(E.d_pos, &s.pos, 4, cudaMemcpyHostToDevice), "restore");
    for (int* p : {E.d_gen, E.d_stop}) ck(cudaMemset(p, 0, 4), "restore");
    *E.ringn_h = 0;
    E.hprev_ready = s.pos > 0;
}

#define kv_parts(E_, rows_) kv_parts_((E_).K, (E_).V, (E_).KR, (E_).KP, (E_).hp, (E_).qsa_kp, rows_)
static std::vector<std::pair<void*, size_t>> kv_parts_(std::map<int, uint16_t*>& K, std::map<int, uint16_t*>& V,
                                                       std::map<int, float*>& KR, std::map<int, float*>& KP,
                                                       const HParams& hp, int qsa_kp, int rows) {
    struct { std::map<int, uint16_t*>&K, &V; std::map<int, float*>&KR, &KP; const HParams& hp; int qsa_kp; } E{K, V, KR, KP, hp, qsa_kp};
    std::vector<std::pair<void*, size_t>> parts;
    kv_rows(E.K, E.V, (size_t) E.hp.n_head_kv * E.hp.head_dim * 2, rows, parts);
    if (E.qsa_kp) qsa_rows(E.KR, E.KP, E.hp.idx_dim, E.qsa_kp, rows, parts);
    return parts;
}
void Engine::save_kv(std::vector<uint8_t>& blob, int rows) {
    sync();
    const auto parts = kv_parts(*I, rows);
    size_t total = 0;
    for (auto& pr : parts) total += pr.second;
    blob.resize(total);
    size_t at = 0;
    for (auto& [ptr, n] : parts) {
        if (n) ck(cudaMemcpy(blob.data() + at, ptr, n, cudaMemcpyDeviceToHost), "save_kv");
        at += n;
    }
}
void Engine::load_kv(const std::vector<uint8_t>& blob, int blob_rows, int rows) {
    if (rows > blob_rows || rows + 16 > I->o.max_ctx) throw std::runtime_error("engine: load_kv rows out of range");
    sync();
    const auto src = kv_parts(*I, blob_rows), dst = kv_parts(*I, rows);
    size_t at = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        if (dst[i].second) ck(cudaMemcpy(dst[i].first, blob.data() + at, dst[i].second, cudaMemcpyHostToDevice), "load_kv");
        at += src[i].second;
    }
    if (at != blob.size()) throw std::runtime_error("engine: load_kv blob size mismatch");
}
size_t Engine::kv_row_bytes() const {
    const auto& hp = I->hp;
    size_t b = I->K.size() * 2 * (size_t) hp.n_head_kv * hp.head_dim * 2;
    if (I->qsa_kp) b += I->KR.size() * (size_t) hp.idx_dim * 4 * 5 / 4;
    return b;
}

void Engine::round() {
    enqueue_round();
    sync();
    report();
}

void Engine::report() {
    if (on_logits || on_row) {
        int a, p0;
        ck(cudaMemcpy(&a, I->d_a, 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(&p0, I->d_p0, 4, cudaMemcpyDeviceToHost), "p0");
        if (on_logits)
            for (int t = 0; t < a; ++t) on_logits(p0 + t, I->logits_win + (int64_t) t * I->hp.n_vocab);
        if (on_row)
            for (int t = 0; t < a; ++t) on_row(p0 + t, t);
    }
}
std::vector<float> Engine::probe_row(int k, int row) const {
    if (k < 0 || k >= I->probe_n || row < 0 || row >= kMaxW) throw std::runtime_error("engine: probe_row out of range");
    std::vector<float> v(I->hp.n_embd);
    ck(cudaMemcpy(v.data(), I->d_probe + ((int64_t) k * kMaxW + row) * I->hp.n_embd, v.size() * 4, cudaMemcpyDeviceToHost), "probe");
    return v;
}
int Engine::probe_count() const {
    if (!I->probe_cap) return 0;
    return std::max(0, std::min((int) *I->ringn_h - 1, I->probe_cap));
}
std::vector<uint16_t> Engine::probe_live(int n) const {
    n = std::max(0, std::min(n, probe_count()));
    const size_t per = (size_t) I->probe_n * I->hp.n_embd;
    return std::vector<uint16_t>(I->probe_h, I->probe_h + (size_t) n * per);
}

std::string Engine::cpu_report() const {
    const auto& c = I->cs;
    std::vector<double> v = c.layer_us;
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) { return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t) (p * v.size()))]; };
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "coordinator: PLE %lld boxes %.1f us avg; MoE %lld boxes, %lld with CPU work (%.2f experts avg), "
                  "CPU layer time p50 %.0f p90 %.0f p99 %.0f us, avg over all boxes %.1f us",
                  (long long) c.ple_n, c.ple_n ? c.ple_us / c.ple_n : 0.0, (long long) c.moe_n, (long long) c.cpu_layers,
                  c.cpu_layers ? (double) c.cpu_experts / c.cpu_layers : 0.0, pct(0.5), pct(0.9), pct(0.99),
                  c.moe_n ? c.moe_us / c.moe_n : 0.0);
    std::string r = buf;
    auto line = [&](const char* nm, std::vector<double> v) {
        if (v.empty()) return;
        std::sort(v.begin(), v.end());
        double tot = 0, big = 0;
        int nbig = 0;
        for (double x : v) { tot += x; if (x > 1000) { big += x; ++nbig; } }
        char b2[256];
        std::snprintf(b2, sizeof(b2), "\n  %-9s n %zu p50 %.1f p99 %.1f max %.0f us; >1 ms: %d (%.1f ms)", nm, v.size(),
                      v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 99 / 100)], v.back(), nbig, big / 1000);
        r += b2;
    };
    line("ple wait", I->ct.ple_wait);
    line("ple", I->ct.ple);
    line("l0 door", I->ct.l0_door);
    line("plan", I->ct.plan);
    line("tick", I->ct.tick);
    return r;
}
void Engine::set_spin(bool on) { I->pool->set_spin(on); }
std::string Engine::policy_report() const {
    const auto& p = I->ps;
    const double n = (double) (p.vram + p.pcie + p.cpu);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "policy: %lld decode windows, %d slots; routed entries resident at dispatch %.2f%%; "
                  "distinct layer-window experts: VRAM %.2f%%, PCIe %.2f%%, CPU %.2f%%; "
                  "fetch admitted %lld, tier swaps %lld (landed %lld, copies run %lld); PCIe %.1f MB/window",
                  (long long) p.windows, (int) I->slot_ptr.size(), p.rows > 0 ? 100 * p.res_rows / p.rows : 0.0, 100 * p.vram / n, 100 * p.pcie / n, 100 * p.cpu / n,
                  (long long) I->policy->fetch_admitted, (long long) I->policy->tier_swaps, (long long) I->policy->tier_landed,
                  (long long) p.tier_copies, p.windows ? p.pcie_bytes / 1e6 / p.windows : 0.0);
    return buf;
}
std::vector<double> Engine::residency_series() const { return I->ps.series; }
int Engine::expert_slots() const { return (int) I->slot_ptr.size(); }
std::vector<int32_t> Engine::window() const {
    std::vector<int32_t> w(I->Wn);
    ck(cudaMemcpy(w.data(), I->d_win, w.size() * 4, cudaMemcpyDeviceToHost), "window");
    return w;
}
std::vector<float> Engine::window_logits(int t) const {
    std::vector<float> v(I->hp.n_vocab);
    ck(cudaMemcpy(v.data(), I->logits_win + (int64_t) t * v.size(), v.size() * 4, cudaMemcpyDeviceToHost), "logits");
    return v;
}
const std::vector<std::vector<std::vector<int>>>& Engine::last_cpu() const { return I->last_cpu; }

int Engine::pos() const {
    int p;
    ck(cudaMemcpy(&p, I->d_pos, 4, cudaMemcpyDeviceToHost), "pos");
    return p;
}
int Engine::last_accepted() const {
    int a;
    ck(cudaMemcpy(&a, I->d_a, 4, cudaMemcpyDeviceToHost), "a");
    return a;
}
bool Engine::stopped() const {
    int v = 0;
    ck(cudaMemcpy(&v, I->d_stop, 4, cudaMemcpyDeviceToHost), "stop");
    return v != 0;
}

bool Engine::signals_on() const { return I->sig_on; }
void Engine::signals_begin(int32_t think_end, bool in_thinking) {
    Impl& E = *I;
    if (!E.sig_on) return;
    sync();
    const int32_t c = *E.ringn_h > 0 ? E.ring_h[0] : -1;
    k::SigState s{};
    s.last_span = in_thinking ? 0 : 1;   // the first token (from the prompt's last pass)
    s.span = in_thinking && c != think_end ? 0 : 1;
    s.think_end = think_end;
    if (*E.ringn_h > 0) E.sig_h[0].span = s.last_span;
    ck(cudaMemcpy(E.d_sigst, &s, sizeof s, cudaMemcpyHostToDevice), "signals");
    ck(cudaMemset(E.d_hist, 0, (size_t) 2 * E.hp.n_layer * E.hp.n_expert * 4), "signals");
}
std::vector<TokenSignal> Engine::signals(int n_top) const {
    std::vector<TokenSignal> v;
    if (!I->sig_on) return v;
    const int n = std::min((int) *I->ringn_h, I->ring_cap);
    n_top = std::max(0, std::min(n_top, k::kSigK));
    v.resize(n);
    for (int i = 0; i < n; ++i) {
        const k::SigTok& g = I->sig_h[i];
        TokenSignal& t = v[i];
        t.token = g.tok;
        t.logprob = g.lp;
        t.entropy = g.ent;
        t.margin = g.margin;
        t.drafts_accepted = g.acc;
        t.drafts_rejected = g.rej;
        t.span = g.span;
        for (int k = 0; k < n_top; ++k) t.top.push_back({g.ti[k], g.tlp[k]});
    }
    return v;
}
std::vector<uint32_t> Engine::routing_hist() const {
    std::vector<uint32_t> h;
    if (!I->sig_on) return h;
    h.resize((size_t) 2 * I->hp.n_layer * I->hp.n_expert);
    ck(cudaMemcpy(h.data(), I->d_hist, h.size() * 4, cudaMemcpyDeviceToHost), "signals");
    return h;
}
std::vector<int32_t> Engine::generated() const {
    const int n = std::min((int) *I->ringn_h, I->ring_cap);
    return std::vector<int32_t>(I->ring_h, I->ring_h + n);
}

}  // namespace ruby
