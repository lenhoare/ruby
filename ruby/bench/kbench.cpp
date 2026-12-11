// ruby.cpp kbench - how close each quantized mat-vec kernel gets to the RTX 3060's memory bandwidth, on the real
// tensors of the Qwen4-35B-A3B GGUF.
//
//   dense   : every weight format of the model as a plain mat-vec at T = 1, 3, 5 columns, warm (L2 left as it is)
//             and cold (a 32 MiB write between calls evicts the 3 MiB L2). The routed-expert formats are measured as
//             a 16-expert slice of one layer's gate / down tensor (one [K x 16*rows] matrix).
//   experts : real 3-token verify rounds (Strata --dump-routing traces) replayed through all 40 MoE layers:
//             gate/up + SwiGLU + down for the experts each round routed to.
//
// Implementations: llama.cpp's CUDA kernels through ggml (the build in ref/llama.cpp/build-host) and Strata's
// (strata_kernels.lib from ref/strata-niko/build-q4). Timing is GPU kernel time from CUPTI; correctness is checked
// against a CPU reference (dense) or between the two implementations (experts).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include "strata/core/nv_defaults.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/fused_gr.hpp"

#include "gguf.hpp"
#include "ktimer.hpp"
#include "rexp.hpp"
#include "rhc.hpp"

namespace sk = strata::kernels;
using ruby::Gguf;
using ruby::GgufTensor;
using ruby::KTimer;

namespace {

void cuda_ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

struct Opts {
    std::string gguf = "D:/models/qw4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    std::string routing = "C:/dev/infer/tools/step0/prof/code-routing.bin";
    std::string ggml_dir = "C:/dev/infer/ref/llama.cpp/build-host/bin/Release";
    std::string csv = "kbench.csv";
    std::string suite = "all";
    std::string only;      // dense: only cases whose label contains this
    bool strata_defaults = true;   // apply Strata's sm_86 speed switches, as strata.exe does
    int iters = 20;
    int rounds = 4;
    double peak = 360.0;   // GB/s, the RTX 3060's 192-bit GDDR6 at 15 Gbps
};

// ---------------------------------------------------------------------------------------------------------------
// device memory and L2 flush

struct DevBuf {
    void* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) : n(bytes) { cuda_ck(cudaMalloc(&p, std::max<size_t>(bytes, 256)), "cudaMalloc"); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <class T> T* as() const { return (T*) p; }
};

DevBuf* g_flush = nullptr;
DevBuf* g_flush_rd = nullptr;
}  // namespace
void ruby_flush_read_launch(const void* p, size_t bytes, int* sink);   // flush.cu
namespace {
void flush_l2() {
    cuda_ck(cudaDeviceSynchronize(), "sync before flush");
    cuda_ck(cudaMemset(g_flush->p, 0x5a, g_flush->n), "flush memset");   // a memset is not a kernel: CUPTI skips it
    ruby_flush_read_launch(g_flush_rd->p, g_flush_rd->n, g_flush->as<int>());   // then clean lines only (dropped by name)
    cuda_ck(cudaDeviceSynchronize(), "sync after flush");
}

// ---------------------------------------------------------------------------------------------------------------
// measurement

struct Meas {
    double main_us = 0, aux_us = 0;          // per call
    std::map<std::string, double> by_name;   // per call, us
    std::string main_names() const {
        std::string s;
        for (auto& [k, v] : by_name) if (k.find("quantize") == std::string::npos) s += (s.empty() ? "" : "+") + k;
        return s;
    }
};

bool is_aux(const std::string& n) { return n.find("quantize") != std::string::npos; }

// Runs fn() `iters` times after 3 warm-up calls; cold: an L2 flush before every call.
Meas measure(const std::function<void()>& fn, int iters, bool cold) {
    for (int i = 0; i < 3; ++i) fn();
    cuda_ck(cudaDeviceSynchronize(), "warm-up");
    KTimer::get().reset();
    for (int i = 0; i < iters; ++i) {
        if (cold) flush_l2();
        fn();
        cuda_ck(cudaDeviceSynchronize(), "call");
    }
    Meas m;
    for (auto& r : KTimer::get().take()) {
        if (r.name.find("ruby_flush") != std::string::npos) continue;
        const double us = r.ns / 1000.0 / iters;
        m.by_name[r.name] += us;
        (is_aux(r.name) ? m.aux_us : m.main_us) += us;
    }
    return m;
}

double practical_peak() {
    const size_t n = 512u << 20;
    DevBuf a(n), b(n);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaMemcpy(b.p, a.p, n, cudaMemcpyDeviceToDevice);
    float best = 1e30f;
    for (int i = 0; i < 5; ++i) {
        cudaEventRecord(e0);
        cudaMemcpy(b.p, a.p, n, cudaMemcpyDeviceToDevice);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        best = std::min(best, ms);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return 2.0 * n / (best * 1e-3) / 1e9;   // read + write
}

// ---------------------------------------------------------------------------------------------------------------
// ggml (llama.cpp's CUDA backend)

struct Ggml {
    ggml_backend_t be = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    explicit Ggml(const std::string& dir) {
        ggml_log_set([](ggml_log_level lvl, const char* t, void*) { if (lvl >= GGML_LOG_LEVEL_WARN) std::fputs(t, stderr); }, nullptr);
        ggml_backend_load_all_from_path(dir.c_str());
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) { std::fprintf(stderr, "ggml: no GPU backend in %s\n", dir.c_str()); std::exit(1); }
        be = ggml_backend_dev_init(dev, nullptr);
        buft = ggml_backend_get_default_buffer_type(be);
        std::printf("ggml backend: %s (%s)\n", ggml_backend_name(be), ggml_backend_dev_description(dev));
    }
    ~Ggml() { if (be) ggml_backend_free(be); }
};

// A no_alloc context whose tensors live in one backend buffer.
struct GCtx {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    explicit GCtx(size_t n_tensors) {
        ggml_init_params p{ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(4096, false) + 4096, nullptr, true};
        ctx = ggml_init(p);
    }
    void alloc(Ggml& g) { buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, g.buft); }
    ~GCtx() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
};

// ---------------------------------------------------------------------------------------------------------------
// CSV

FILE* g_csv = nullptr;
void csv_row(const std::string& suite, const std::string& tensor, int type, int64_t k, int64_t n, double mb, int t,
             const std::string& impl, const std::string& mode, const Meas& m, double gbs, double err) {
    if (!g_csv) return;
    std::fprintf(g_csv, "%s,%s,%s,%lld,%lld,%.3f,%d,%s,%s,%.3f,%.3f,%.1f,%.3g,%s\n", suite.c_str(), tensor.c_str(),
                 ggml_type_name((ggml_type) type), (long long) k, (long long) n, mb, t, impl.c_str(), mode.c_str(),
                 m.main_us, m.aux_us, gbs, err, m.main_names().c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// dense suite

struct DenseCase {
    std::string label;           // tensor name, or "<name>[16 experts]"
    const GgufTensor* t;
    int64_t k, n;                // reduction length, rows
    uint64_t off, bytes;         // the slice of the tensor this case reads
};

std::vector<DenseCase> pick_dense(const Gguf& g) {
    std::vector<DenseCase> out;
    // non-expert 2-D tensors of blocks 0..39: per type the largest and the smallest (when >2x apart)
    std::map<int, std::vector<const GgufTensor*>> by_type;
    for (auto& t : g.tensors()) {
        if (t.ne.size() != 2 || t.name.rfind("blk.", 0) != 0 || t.name.rfind("blk.40.", 0) == 0) continue;
        if (t.name.find("_exps") != std::string::npos || t.type == GGML_TYPE_F32) continue;
        if (t.ne[0] < 256) continue;   // conv kernels and the like, not mat-vec weights
        by_type[t.type].push_back(&t);
    }
    for (auto& [ty, v] : by_type) {
        std::sort(v.begin(), v.end(), [](auto* a, auto* b) { return a->nbytes > b->nbytes; });
        auto add = [&](const GgufTensor* t) { out.push_back({t->name, t, t->ne[0], t->ne[1], 0, t->nbytes}); };
        add(v.front());
        if (v.size() > 1 && v.front()->nbytes > 2 * v.back()->nbytes) add(v.back());
    }
    if (auto* h = g.find("output.weight")) out.push_back({h->name, h, h->ne[0], h->ne[1], 0, h->nbytes});
    // routed-expert formats: a 16-expert slice of the first layer whose gate (or down) tensor has the type
    std::set<int> seen;
    for (auto& t : g.tensors()) {
        if (t.ne.size() != 3 || t.name.rfind("blk.40.", 0) == 0) continue;
        const bool gate = t.name.find("ffn_gate_exps") != std::string::npos;
        const bool down = t.name.find("ffn_down_exps") != std::string::npos;
        if (!gate && !down) continue;
        if (!seen.insert(t.type).second) continue;
        const uint64_t per_expert = t.nbytes / t.ne[2];
        out.push_back({t.name + "[16 experts]", &t, t.ne[0], t.ne[1] * 16, 0, per_expert * 16});
    }
    return out;
}

void run_dense(const Opts& o, const Gguf& g, Ggml& gg) {
    std::printf("\n== dense mat-vec (us per call = GPU kernel time; GB/s = weight bytes / main kernel time)\n");
    std::printf("%-44s %-8s %6s x%-7s %7s %2s %-12s %-4s %9s %8s %6s %5s %8s  %s\n", "tensor", "type", "K", "N", "MB", "T",
                "impl", "mode", "main us", "GB/s", "%peak", "aux", "err", "kernels");
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s;
    cuda_ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");

    for (auto& c : pick_dense(g)) {
        const int ty = c.t->type;
        if (!o.only.empty() && c.label.find(o.only) == std::string::npos) continue;
        std::fprintf(stderr, "[case %s %s %lldx%lld]\n", c.label.c_str(), ggml_type_name((ggml_type) ty), (long long) c.k, (long long) c.n);
        const double mb = c.bytes / 1e6;
        std::vector<uint8_t> hw(c.bytes);
        g.read(*c.t, c.off, c.bytes, hw.data());
        DevBuf w(c.bytes);
        cuda_ck(cudaMemcpy(w.p, hw.data(), c.bytes, cudaMemcpyHostToDevice), "upload w");

        // CPU reference rows: up to 4096 evenly spread rows
        const int64_t stride = std::max<int64_t>(1, c.n / 4096);
        std::vector<int64_t> rows;
        for (int64_t r = 0; r < c.n; r += stride) rows.push_back(r);
        const auto* tr = ggml_get_type_traits((ggml_type) ty);
        const uint64_t rb = ruby::row_bytes(ty, c.k);
        std::vector<float> deq(rows.size() * c.k);
        for (size_t i = 0; i < rows.size(); ++i) tr->to_float(hw.data() + rows[i] * rb, deq.data() + i * c.k, c.k);
        hw.clear(); hw.shrink_to_fit();

        // ggml weight tensor in its own buffer
        GCtx wc(1);
        ggml_tensor* gw = ggml_new_tensor_2d(wc.ctx, (ggml_type) ty, c.k, c.n);
        wc.alloc(gg);
        cuda_ck(cudaMemcpy(gw->data, w.p, c.bytes, cudaMemcpyDeviceToDevice), "ggml w");

        for (int T : {1, 3, 5}) {
            std::vector<float> hx(c.k * T);
            for (auto& v : hx) v = nd(rng);
            std::vector<double> ref(rows.size() * T);
            double ref_max = 0;
            for (int t = 0; t < T; ++t)
                for (size_t i = 0; i < rows.size(); ++i) {
                    double acc = 0;
                    const float* wr = deq.data() + i * c.k;
                    const float* xr = hx.data() + (size_t) t * c.k;
                    for (int64_t j = 0; j < c.k; ++j) acc += (double) wr[j] * xr[j];
                    ref[t * rows.size() + i] = acc;
                    ref_max = std::max(ref_max, std::abs(acc));
                }
            auto check = [&](const float* dy) {   // dy: device [T][n]
                std::vector<float> y((size_t) c.n * T);
                cuda_ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "download y");
                double e = 0;
                for (int t = 0; t < T; ++t)
                    for (size_t i = 0; i < rows.size(); ++i)
                        e = std::max(e, std::abs(y[(size_t) t * c.n + rows[i]] - ref[t * rows.size() + i]));
                return e / std::max(ref_max, 1e-30);
            };
            auto report = [&](const std::string& impl, const char* mode, const Meas& m, double err) {
                const double gbs = m.main_us > 0 ? c.bytes / (m.main_us * 1e-6) / 1e9 : 0;
                std::printf("%-44s %-8s %6lld x%-7lld %7.2f %2d %-12s %-4s %9.2f %8.1f %5.0f%% %5.1f %8.1e  %s\n",
                            c.label.substr(0, 44).c_str(), ggml_type_name((ggml_type) ty), (long long) c.k, (long long) c.n,
                            mb, T, impl.c_str(), mode, m.main_us, gbs, 100 * gbs / o.peak, m.aux_us, err,
                            m.main_names().c_str());
                csv_row("dense", c.label, ty, c.k, c.n, mb, T, impl, mode, m, gbs, err);
            };

            DevBuf x(c.k * T * 4), y((size_t) c.n * T * 4);
            cuda_ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "upload x");

            // --- llama.cpp (ggml): one MUL_MAT node, x quantized to q8_1 inside (counted as aux)
            {
                GCtx gc(8);
                ggml_tensor* gx = ggml_new_tensor_2d(gc.ctx, GGML_TYPE_F32, c.k, T);
                ggml_set_input(gx);
                ggml_tensor* gy = ggml_mul_mat(gc.ctx, gw, gx);
                ggml_set_output(gy);
                ggml_cgraph* gf = ggml_new_graph_custom(gc.ctx, 16, false);
                ggml_build_forward_expand(gf, gy);
                ggml_gallocr_t ga = ggml_gallocr_new(gg.buft);
                ggml_gallocr_alloc_graph(ga, gf);
                ggml_backend_tensor_set(gx, hx.data(), 0, hx.size() * 4);
                auto fn = [&] { ggml_backend_graph_compute(gg.be, gf); };
                fn();
                cuda_ck(cudaDeviceSynchronize(), "ggml compute");
                const double err = check((const float*) gy->data);
                for (bool cold : {true, false}) report("llama.cpp", cold ? "cold" : "warm", measure(fn, o.iters, cold), err);
                ggml_gallocr_free(ga);
            }

            // --- Strata: native_mmvq (K-quants, Q8_0, IQ4_XS), native_mmvq_il (2-4 columns), iq_mmvq (i-quants)
            DevBuf xq(sk::native_q8_1_bytes((int) c.k, T) + 256), xil(T >= 2 && T <= 4 ? sk::native_q8_1_il_bytes((int) c.k, T) : 256);
            struct V { std::string name; std::function<void()> fn; };
            std::vector<V> vs;
            if (sk::native_mmvq_supported(ty)) {
                vs.push_back({"strata", [&] {
                    sk::native_quantize_q8_1(x.as<float>(), xq.p, (int) c.k, T, s);
                    sk::native_mmvq(ty, w.p, xq.p, y.as<float>(), (int) c.k, (int) c.n, T, s);
                }});
                if (T >= 2 && T <= 4 && sk::native_mmvq_il_supported(ty, T, (int) c.n))
                    vs.push_back({"strata-il", [&] {
                        sk::native_quantize_q8_1_il(x.as<float>(), xq.p, xil.p, (int) c.k, T, s);
                        sk::native_mmvq_il(ty, w.p, xq.p, xil.p, y.as<float>(), (int) c.k, (int) c.n, T, s);
                    }});
            } else if (sk::iq_supported(ty)) {
                vs.push_back({"strata-iq", [&] {
                    sk::quantize_q8_1_rows(x.as<float>(), T, c.k, xq.p, s);
                    sk::iq_mmvq(ty, w.p, xq.p, y.as<float>(), (int) c.k, (int) c.n, T, s);
                }});
            }
            for (auto& v : vs) {
                cuda_ck(cudaMemset(y.p, 0, y.n), "clear y");
                v.fn();
                cuda_ck(cudaDeviceSynchronize(), v.name.c_str());
                const double err = check(y.as<float>());
                for (bool cold : {true, false}) report(v.name, cold ? "cold" : "warm", measure(v.fn, o.iters, cold), err);
            }
        }
        std::fflush(stdout);
    }
    cudaStreamDestroy(s);
}

// ---------------------------------------------------------------------------------------------------------------
// experts suite

constexpr int kLayers = 40, kUsed = 8, kT = 3;

// rounds[r][layer] = the window's 3 x 8 expert ids (token-major)
std::vector<std::array<std::array<int, kT * kUsed>, kLayers>> load_rounds(const std::string& path, int want) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    std::vector<std::pair<int, std::array<int, kUsed>>> recs;
    while (true) {
        int32_t hdr[2];
        if (!f.read((char*) hdr, 8)) break;
        std::vector<int32_t> ids(hdr[1]);
        std::vector<float> wts(hdr[1]);
        f.read((char*) ids.data(), 4 * hdr[1]);
        f.read((char*) wts.data(), 4 * hdr[1]);
        if (hdr[1] != kUsed) { std::fprintf(stderr, "routing: k = %d, expected 8\n", hdr[1]); std::exit(1); }
        std::array<int, kUsed> a;
        std::copy(ids.begin(), ids.end(), a.begin());
        recs.push_back({hdr[0], a});
    }
    // a verify window = a run of records of one layer; a 3-token round = 40 runs of 3, layers 0..39 in order
    struct Run { int layer; size_t at, len; };
    std::vector<Run> runs;
    for (size_t i = 0; i < recs.size();) {
        size_t j = i;
        while (j < recs.size() && recs[j].first == recs[i].first) ++j;
        runs.push_back({recs[i].first, i, j - i});
        i = j;
    }
    std::vector<std::array<std::array<int, kT * kUsed>, kLayers>> out;
    for (size_t i = 0; i + kLayers <= runs.size() && (int) out.size() < want; ++i) {
        bool ok = true;
        for (int l = 0; l < kLayers && ok; ++l) ok = runs[i + l].layer == l && runs[i + l].len == kT;
        if (!ok) continue;
        out.emplace_back();
        for (int l = 0; l < kLayers; ++l)
            for (int t = 0; t < kT; ++t)
                for (int k = 0; k < kUsed; ++k) out.back()[l][t * kUsed + k] = recs[runs[i + l].at + t].second[k];
        i += kLayers - 1;
    }
    return out;
}

void run_experts(const Opts& o, const Gguf& g, Ggml& gg) {
    auto rounds = load_rounds(o.routing, o.rounds);
    const int R = (int) rounds.size();
    std::printf("\n== experts: %d real 3-token rounds from %s, all 40 layers (gate/up + SwiGLU + down)\n", R, o.routing.c_str());
    if (R == 0) return;
    const int64_t E = 2048, F = 512;
    cudaStream_t s;
    cuda_ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx(E * kT);
    for (auto& v : hx) v = nd(rng);
    DevBuf x(hx.size() * 4);
    cuda_ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x");
    DevBuf xq(sk::native_q8_1_bytes((int) E, kT) + 256);
    DevBuf scratch(sk::native_expert_scratch_bytes(kT * kUsed, F));
    flush_l2();

    struct LayerRes { int gt, dt; double bytes_per_round; Meas gm, sm; double err; };
    std::vector<LayerRes> res;
    std::printf("%5s %-8s %-8s %8s %8s | %10s %7s %5s | %10s %7s %5s | %8s  %s\n", "layer", "gate/up", "down", "experts",
                "MB/rnd", "llama us", "GB/s", "%pk", "strata us", "GB/s", "%pk", "err", "strata kernels");
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const GgufTensor *tg = g.find(p + "ffn_gate_exps.weight"), *tu = g.find(p + "ffn_up_exps.weight"),
                         *td = g.find(p + "ffn_down_exps.weight");
        const int gt = tg->type, dt = td->type;
        // the experts any round touches in this layer, with local indices
        std::map<int, int> local;
        for (auto& rd : rounds) for (int e : rd[l]) local.emplace(e, 0);
        int nsel = 0;
        for (auto& [e, i] : local) i = nsel++;
        const uint64_t gsz = tg->nbytes / 256, dsz = td->nbytes / 256;

        // --- ggml: [E, F, nsel] gate/up, [F, E, nsel] down, ids remapped
        GCtx wc(4);
        ggml_tensor* gw = ggml_new_tensor_3d(wc.ctx, (ggml_type) gt, E, F, nsel);
        ggml_tensor* uw = ggml_new_tensor_3d(wc.ctx, (ggml_type) gt, E, F, nsel);
        ggml_tensor* dw = ggml_new_tensor_3d(wc.ctx, (ggml_type) dt, F, E, nsel);
        wc.alloc(gg);
        // --- Strata: one [gate | up | down] blob per expert
        const sk::NativeExpertLayout L = sk::native_expert_layout(gt, dt, E, F);
        if (L.bytes != 2 * gsz + dsz) { std::fprintf(stderr, "layer %d: blob layout %zu != %llu\n", l, L.bytes, 2 * gsz + dsz); std::exit(1); }
        const bool strata_ok = sk::native_expert_supported(gt, dt, E, F);
        DevBuf blobs((size_t) nsel * L.bytes);
        {
            std::vector<uint8_t> hg(gsz), hu(gsz), hd(dsz);
            for (auto& [e, i] : local) {
                g.read(*tg, (uint64_t) e * gsz, gsz, hg.data());
                g.read(*tu, (uint64_t) e * gsz, gsz, hu.data());
                g.read(*td, (uint64_t) e * dsz, dsz, hd.data());
                ggml_backend_tensor_set(gw, hg.data(), (size_t) i * gsz, gsz);
                ggml_backend_tensor_set(uw, hu.data(), (size_t) i * gsz, gsz);
                ggml_backend_tensor_set(dw, hd.data(), (size_t) i * dsz, dsz);
                uint8_t* b = blobs.as<uint8_t>() + (size_t) i * L.bytes;
                cudaMemcpy(b, hg.data(), gsz, cudaMemcpyHostToDevice);
                cudaMemcpy(b + L.up_off, hu.data(), gsz, cudaMemcpyHostToDevice);
                cudaMemcpy(b + L.down_off, hd.data(), dsz, cudaMemcpyHostToDevice);
            }
        }

        // llama.cpp's MoE graph (llm_graph_context::build_moe_ffn): up, gate, swiglu_split, down
        GCtx gc(16);
        ggml_tensor* gx = ggml_new_tensor_3d(gc.ctx, GGML_TYPE_F32, E, 1, kT);
        ggml_tensor* gids = ggml_new_tensor_2d(gc.ctx, GGML_TYPE_I32, kUsed, kT);
        ggml_set_input(gx); ggml_set_input(gids);
        ggml_tensor* up = ggml_mul_mat_id(gc.ctx, uw, gx, gids);
        ggml_tensor* gate = ggml_mul_mat_id(gc.ctx, gw, gx, gids);
        ggml_tensor* h = ggml_swiglu_split(gc.ctx, gate, up);
        ggml_tensor* down = ggml_mul_mat_id(gc.ctx, dw, h, gids);
        ggml_set_output(down);
        ggml_cgraph* gf = ggml_new_graph_custom(gc.ctx, 32, false);
        ggml_build_forward_expand(gf, down);
        ggml_gallocr_t ga = ggml_gallocr_new(gg.buft);
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(gx, hx.data(), 0, hx.size() * 4);

        // Strata's grouped call: per round, groups = distinct experts, entries = (token, slot) -> out row token*8+slot
        struct Grp { std::vector<unsigned long long> ptr; std::vector<int32_t> start, dst, tok; int32_t n; };
        std::vector<Grp> grps(R);
        double bytes_total = 0;
        for (int r = 0; r < R; ++r) {
            std::map<int, std::vector<std::pair<int, int>>> by_e;   // expert -> (token, slot)
            for (int t = 0; t < kT; ++t) for (int k = 0; k < kUsed; ++k) by_e[rounds[r][l][t * kUsed + k]].push_back({t, k});
            Grp& G = grps[r];
            G.n = (int32_t) by_e.size();
            for (auto& [e, v] : by_e) {
                G.ptr.push_back((unsigned long long) (blobs.as<uint8_t>() + (size_t) local[e] * L.bytes));
                G.start.push_back((int32_t) G.tok.size());
                for (auto [t, k] : v) { G.tok.push_back(t); G.dst.push_back(t * kUsed + k); }
            }
            G.start.push_back((int32_t) G.tok.size());
            G.ptr.resize(kT * kUsed, 0); G.start.resize(kT * kUsed + 1, G.start.back());
            bytes_total += (double) G.n * L.bytes;
        }
        const int cap = kT * kUsed;
        DevBuf d_ptr((size_t) R * cap * 8), d_start((size_t) R * (cap + 1) * 4), d_n((size_t) R * 4),
            d_dst((size_t) R * cap * 4), d_tok((size_t) R * cap * 4), out((size_t) cap * E * 4);
        for (int r = 0; r < R; ++r) {
            cudaMemcpy(d_ptr.as<unsigned long long>() + r * cap, grps[r].ptr.data(), cap * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(d_start.as<int32_t>() + r * (cap + 1), grps[r].start.data(), (cap + 1) * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_n.as<int32_t>() + r, &grps[r].n, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_dst.as<int32_t>() + r * cap, grps[r].dst.data(), cap * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_tok.as<int32_t>() + r * cap, grps[r].tok.data(), cap * 4, cudaMemcpyHostToDevice);
        }
        // ggml ids per round, remapped to the local experts
        std::vector<std::vector<int32_t>> gid(R, std::vector<int32_t>(cap));
        for (int r = 0; r < R; ++r) for (int i = 0; i < cap; ++i) gid[r][i] = local[rounds[r][l][i]];

        int rr = 0;   // the round the next call runs (cycles)
        auto g_fn = [&] {
            ggml_backend_tensor_set(gids, gid[rr].data(), 0, cap * 4);
            ggml_backend_graph_compute(gg.be, gf);
            rr = (rr + 1) % R;
        };
        auto s_fn = [&] {
            sk::native_quantize_q8_1(x.as<float>(), xq.p, (int) E, kT, s);
            sk::native_expert_grouped(L, d_ptr.as<unsigned long long>() + rr * cap, d_start.as<int32_t>() + rr * (cap + 1),
                                      d_n.as<int32_t>() + rr, d_dst.as<int32_t>() + rr * cap, d_tok.as<int32_t>() + rr * cap,
                                      cap, cap, xq.p, scratch.p, out.as<float>(), s);
            rr = (rr + 1) % R;
        };
        // correctness: round 0 through both, every routed (token, slot) row
        double err = -1;
        {
            rr = 0; g_fn(); cuda_ck(cudaDeviceSynchronize(), "ggml experts");
            std::vector<float> a((size_t) cap * E), b((size_t) cap * E);
            ggml_backend_tensor_get(down, a.data(), 0, a.size() * 4);
            if (strata_ok) {
                cudaMemset(out.p, 0, out.n);
                rr = 0; s_fn(); cuda_ck(cudaDeviceSynchronize(), "strata experts");
                cudaMemcpy(b.data(), out.p, b.size() * 4, cudaMemcpyDeviceToHost);
                double mx = 0, e = 0;
                for (size_t i = 0; i < a.size(); ++i) { mx = std::max(mx, (double) std::abs(a[i])); e = std::max(e, (double) std::abs(a[i] - b[i])); }
                err = mx > 0 ? e / mx : 1.0;   // an all-zero llama.cpp output counts as a failure
                if (mx == 0) std::fprintf(stderr, "layer %d: llama.cpp's expert output is all zeros\n", l);
            }
        }
        // timing: every call is one round of one layer, L2 flushed before it (cold, as in a real forward pass)
        const int iters = std::max(o.iters, R) / R * R;
        rr = 0;
        Meas gm = measure(g_fn, iters, true);
        rr = 0;
        Meas sm = strata_ok ? measure(s_fn, iters, true) : Meas{};
        const double per_round = bytes_total / R;
        auto gbs = [&](const Meas& m) { return m.main_us > 0 ? per_round / (m.main_us * 1e-6) / 1e9 : 0; };
        std::printf("%5d %-8s %-8s %8.1f %8.1f | %10.1f %7.1f %4.0f%% | %10.1f %7.1f %4.0f%% | %8.1e  %s\n", l,
                    ggml_type_name((ggml_type) gt), ggml_type_name((ggml_type) dt), per_round / L.bytes, per_round / 1e6,
                    gm.main_us + gm.aux_us, gbs(gm), 100 * gbs(gm) / o.peak, sm.main_us + sm.aux_us, gbs(sm),
                    100 * gbs(sm) / o.peak, err, strata_ok ? sm.main_names().c_str() : "(not supported)");
        std::fflush(stdout);
        const std::string tn = p + "experts";
        csv_row("experts", tn, gt, E, F, per_round / 1e6, kT, "llama.cpp", "cold", gm, gbs(gm), -1);
        csv_row("experts", tn, gt, E, F, per_round / 1e6, kT, "strata", "cold", sm, gbs(sm), err);
        res.push_back({gt, dt, per_round, gm, sm, err});
        ggml_gallocr_free(ga);
    }
    // the round: every layer's time summed
    double b = 0, gu = 0, su = 0, gmain = 0, smain = 0;
    std::map<std::string, double> gk, sk_;
    for (auto& r : res) {
        b += r.bytes_per_round; gu += r.gm.main_us + r.gm.aux_us; su += r.sm.main_us + r.sm.aux_us;
        gmain += r.gm.main_us; smain += r.sm.main_us;
        for (auto& [k, v] : r.gm.by_name) gk[k] += v;
        for (auto& [k, v] : r.sm.by_name) sk_[k] += v;
    }
    std::printf("\n   one 3-token round, 40 layers: %.0f MB of expert weights\n", b / 1e6);
    std::printf("   llama.cpp : %7.0f us (%7.0f us main kernels -> %5.1f GB/s, %3.0f%% of %.0f)\n", gu, gmain, b / (gmain * 1e3), 100 * b / (gmain * 1e3) / o.peak, o.peak);
    std::printf("   strata    : %7.0f us (%7.0f us main kernels -> %5.1f GB/s, %3.0f%% of %.0f)\n", su, smain, b / (smain * 1e3), 100 * b / (smain * 1e3) / o.peak, o.peak);
    std::printf("   floor at %.0f GB/s: %.0f us\n", o.peak, b / (o.peak * 1e3));
    std::printf("   per kernel (us per round)  llama.cpp:");
    for (auto& [k, v] : gk) std::printf("  %s %.0f", k.c_str(), v);
    std::printf("\n                              strata   :");
    for (auto& [k, v] : sk_) std::printf("  %s %.0f", k.c_str(), v);
    std::printf("\n");
    cudaStreamDestroy(s);
}

// ---------------------------------------------------------------------------------------------------------------
// egroups suite: Strata's grouped expert call against the number of experts in it (fixed cost vs cost per expert)

void run_egroups(const Opts& o, const Gguf& g) {
    const int64_t E = 2048, F = 512;
    const int kMaxN = 24, kMaxEnt = kMaxN * kT;
    std::printf("\n== egroups: Strata's grouped expert call, n experts per call (cold), one layer per format pair\n");
    cudaStream_t s;
    cuda_ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx(E * kT);
    for (auto& v : hx) v = nd(rng);
    DevBuf x(hx.size() * 4);
    cuda_ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x");
    DevBuf xq(sk::native_q8_1_bytes((int) E, kT) + 256);
    sk::native_quantize_q8_1(x.as<float>(), xq.p, (int) E, kT, s);
    DevBuf scratch(sk::native_expert_scratch_bytes(kMaxEnt, F)), out((size_t) kMaxEnt * E * 4);
    std::set<std::pair<int, int>> seen;
    std::printf("%5s %-8s %-8s %3s %4s | %9s %9s %9s | %7s %5s\n", "layer", "gate/up", "down", "tok", "n", "gu us", "down us",
                "total us", "GB/s", "%pk");
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const GgufTensor *tg = g.find(p + "ffn_gate_exps.weight"), *tu = g.find(p + "ffn_up_exps.weight"),
                         *td = g.find(p + "ffn_down_exps.weight");
        const int gt = tg->type, dt = td->type;
        if (!o.only.empty() && std::string(ggml_type_name((ggml_type) gt)).find(o.only) == std::string::npos) continue;
        if (!seen.insert({gt, dt}).second) continue;
        if (!sk::native_expert_supported(gt, dt, E, F)) continue;
        const sk::NativeExpertLayout L = sk::native_expert_layout(gt, dt, E, F);
        const uint64_t gsz = tg->nbytes / 256, dsz = td->nbytes / 256;
        DevBuf blobs((size_t) kMaxN * L.bytes);
        {
            std::vector<uint8_t> hg(gsz), hu(gsz), hd(dsz);
            for (int i = 0; i < kMaxN; ++i) {
                const int e = i * 10;   // any experts do for timing
                g.read(*tg, (uint64_t) e * gsz, gsz, hg.data());
                g.read(*tu, (uint64_t) e * gsz, gsz, hu.data());
                g.read(*td, (uint64_t) e * dsz, dsz, hd.data());
                uint8_t* b = blobs.as<uint8_t>() + (size_t) i * L.bytes;
                cudaMemcpy(b, hg.data(), gsz, cudaMemcpyHostToDevice);
                cudaMemcpy(b + L.up_off, hu.data(), gsz, cudaMemcpyHostToDevice);
                cudaMemcpy(b + L.down_off, hd.data(), dsz, cudaMemcpyHostToDevice);
            }
        }
        DevBuf d_ptr(kMaxN * 8), d_start((kMaxN + 1) * 4), d_n(4), d_dst(kMaxEnt * 4), d_tok(kMaxEnt * 4);
        for (int tpe : {1, 3}) {
            std::vector<double> ns, gus, dns;
            for (int n : {1, 2, 4, 8, 12, 16, 20, 24}) {
                std::vector<unsigned long long> ptr(kMaxN, 0);
                std::vector<int32_t> start, dst, tok;
                for (int i = 0; i < n; ++i) {
                    ptr[i] = (unsigned long long) (blobs.as<uint8_t>() + (size_t) i * L.bytes);
                    start.push_back((int32_t) tok.size());
                    for (int t = 0; t < tpe; ++t) { tok.push_back(tpe == 1 ? i % kT : t); dst.push_back((int32_t) dst.size()); }
                }
                start.push_back((int32_t) tok.size());
                start.resize(kMaxN + 1, start.back());
                cudaMemcpy(d_ptr.p, ptr.data(), kMaxN * 8, cudaMemcpyHostToDevice);
                cudaMemcpy(d_start.p, start.data(), (kMaxN + 1) * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_n.p, &n, 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_dst.p, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_tok.p, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
                const int cap_e = std::max(kT * kUsed, (int) tok.size());   // the engine passes cap = 24 at T = 3
                auto fn = [&] {
                    sk::native_expert_grouped(L, d_ptr.as<unsigned long long>(), d_start.as<int32_t>(), d_n.as<int32_t>(),
                                              d_dst.as<int32_t>(), d_tok.as<int32_t>(), kMaxN, cap_e, xq.p, scratch.p,
                                              out.as<float>(), s);
                };
                Meas m = measure(fn, o.iters, true);
                double gu = 0, dn = 0;
                for (auto& [k, v] : m.by_name) (k.find("down") != std::string::npos ? dn : gu) += v;
                const double bytes = (double) n * L.bytes, gbs = bytes / (m.main_us * 1e-6) / 1e9;
                std::printf("%5d %-8s %-8s %3d %4d | %9.1f %9.1f %9.1f | %7.1f %4.0f%%   %s\n", l, ggml_type_name((ggml_type) gt),
                            ggml_type_name((ggml_type) dt), tpe, n, gu, dn, m.main_us, gbs, 100 * gbs / o.peak, m.main_names().c_str());
                std::fflush(stdout);
                csv_row("egroups", p + "n" + std::to_string(n) + "t" + std::to_string(tpe), gt, E, F, bytes / 1e6, tpe,
                        "strata", "cold", m, gbs, -1);
                ns.push_back(n); gus.push_back(gu); dns.push_back(dn);
            }
            auto fit = [&](const std::vector<double>& y) {   // least squares y = a + b n
                double sx = 0, sy = 0, sxx = 0, sxy = 0; const double N = (double) ns.size();
                for (size_t i = 0; i < ns.size(); ++i) { sx += ns[i]; sy += y[i]; sxx += ns[i] * ns[i]; sxy += ns[i] * y[i]; }
                const double b = (N * sxy - sx * sy) / (N * sxx - sx * sx);
                return std::make_pair((sy - b * sx) / N, b);
            };
            auto [ga, gb] = fit(gus);
            auto [da, db] = fit(dns);
            const double gfl = 2.0 * gsz / (o.peak * 1e3), dfl = (double) dsz / (o.peak * 1e3);   // us per expert at peak
            std::printf("      fit, %d tok/expert:  gu = %.1f + %.2f n us (floor %.2f/expert)   down = %.1f + %.2f n us (floor %.2f/expert)\n\n",
                        tpe, ga, gb, gfl, da, db, dfl);
        }
    }
    cudaStreamDestroy(s);
}

// ---------------------------------------------------------------------------------------------------------------
// proto suite: ruby's prototype expert kernels (bench/rexp.cu) against Strata's, IQ3_S gate/up + IQ3_S down layers

void run_proto(const Opts& o, const Gguf& g) {
    const int64_t E = 2048, F = 512;
    constexpr int kIq3s = 21;
    const int kMaxN = 24, kMaxEnt = kMaxN * kT;
    std::printf("\n== proto: ruby x-stationary IQ3_S expert kernels vs Strata (cold)\n");
    cudaStream_t s;
    cuda_ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx(E * kT);
    for (auto& v : hx) v = nd(rng);
    DevBuf x(hx.size() * 4);
    cuda_ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x");
    DevBuf xq(sk::native_q8_1_bytes((int) E, kT) + 256);
    sk::native_quantize_q8_1(x.as<float>(), xq.p, (int) E, kT, s);
    DevBuf scratch(sk::native_expert_scratch_bytes(kMaxEnt, F)), hq((size_t) kMaxEnt * 16 * 36);
    DevBuf out_s((size_t) kMaxEnt * E * 4), out_r((size_t) kMaxEnt * E * 4);
    DevBuf d_ptr_s(kMaxN * 8), d_ptr_r(kMaxN * 8), d_start((kMaxN + 1) * 4), d_n(4), d_dst(kMaxEnt * 4), d_tok(kMaxEnt * 4);

    std::vector<int> layers;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (g.find(p + "ffn_gate_exps.weight")->type == kIq3s && g.find(p + "ffn_down_exps.weight")->type == kIq3s) layers.push_back(l);
    }
    std::printf("IQ3_S/IQ3_S layers: %zu\n", layers.size());

    // uploads the given experts of layer l in both layouts; returns bytes per expert
    struct Up { std::unique_ptr<DevBuf> s, r; size_t bytes; };
    auto upload = [&](int l, const std::vector<int>& experts) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const GgufTensor *tg = g.find(p + "ffn_gate_exps.weight"), *tu = g.find(p + "ffn_up_exps.weight"),
                         *td = g.find(p + "ffn_down_exps.weight");
        const uint64_t gsz = tg->nbytes / 256, dsz = td->nbytes / 256;
        const size_t bytes = 2 * gsz + dsz;
        Up u{std::make_unique<DevBuf>(experts.size() * bytes), std::make_unique<DevBuf>(experts.size() * bytes), bytes};
        std::vector<uint8_t> hs(bytes), hr(bytes);
        for (size_t i = 0; i < experts.size(); ++i) {
            const int e = experts[i];
            g.read(*tg, (uint64_t) e * gsz, gsz, hs.data());
            g.read(*tu, (uint64_t) e * gsz, gsz, hs.data() + gsz);
            g.read(*td, (uint64_t) e * dsz, dsz, hs.data() + 2 * gsz);
            ruby::rx_repack_iq3s_rows(hs.data(), hr.data(), (int) F, (int) E);
            ruby::rx_repack_iq3s_rows(hs.data() + gsz, hr.data() + gsz, (int) F, (int) E);
            ruby::rx_repack_iq3s_rows(hs.data() + 2 * gsz, hr.data() + 2 * gsz, (int) E, (int) F);
            cudaMemcpy(u.s->as<uint8_t>() + i * bytes, hs.data(), bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(u.r->as<uint8_t>() + i * bytes, hr.data(), bytes, cudaMemcpyHostToDevice);
        }
        return u;
    };
    const sk::NativeExpertLayout L = sk::native_expert_layout(kIq3s, kIq3s, E, F);

    // groups: per group the local expert index and its entries (token); dst = entry index
    struct Res { Meas ms, mr; double err; };
    auto run_case = [&](const Up& u, const std::vector<std::pair<int, std::vector<int>>>& groups) {
        std::vector<unsigned long long> ps(kMaxN, 0), pr(kMaxN, 0);
        std::vector<int32_t> start, tok, dst;
        for (size_t i = 0; i < groups.size(); ++i) {
            ps[i] = (unsigned long long) (u.s->as<uint8_t>() + (size_t) groups[i].first * u.bytes);
            pr[i] = (unsigned long long) (u.r->as<uint8_t>() + (size_t) groups[i].first * u.bytes);
            start.push_back((int32_t) tok.size());
            for (int t : groups[i].second) { tok.push_back(t); dst.push_back((int32_t) dst.size()); }
        }
        start.push_back((int32_t) tok.size());
        start.resize(kMaxN + 1, start.back());
        const int n = (int) groups.size(), nent = (int) tok.size();
        cudaMemcpy(d_ptr_s.p, ps.data(), kMaxN * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ptr_r.p, pr.data(), kMaxN * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_start.p, start.data(), (kMaxN + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_n.p, &n, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dst.p, dst.data(), nent * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok.p, tok.data(), nent * 4, cudaMemcpyHostToDevice);
        const int cap_e = std::max(kT * kUsed, nent);
        auto fs = [&] {
            sk::native_expert_grouped(L, d_ptr_s.as<unsigned long long>(), d_start.as<int32_t>(), d_n.as<int32_t>(),
                                      d_dst.as<int32_t>(), d_tok.as<int32_t>(), kMaxN, cap_e, xq.p, scratch.p, out_s.as<float>(), s);
        };
        auto fr = [&] {
            ruby::rx_expert_iq3s(d_ptr_r.as<unsigned long long>(), d_start.as<int32_t>(), d_n.as<int32_t>(), d_dst.as<int32_t>(),
                                 d_tok.as<int32_t>(), kMaxN, xq.p, hq.p, out_r.as<float>(), s);
        };
        cudaMemset(out_s.p, 0, out_s.n); cudaMemset(out_r.p, 0, out_r.n);
        fs(); fr();
        cuda_ck(cudaDeviceSynchronize(), "proto correctness");
        std::vector<float> a((size_t) nent * E), b((size_t) nent * E);
        cudaMemcpy(a.data(), out_s.p, a.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), out_r.p, b.size() * 4, cudaMemcpyDeviceToHost);
        double mx = 0, e = 0;
        for (size_t i = 0; i < a.size(); ++i) { mx = std::max(mx, (double) std::abs(a[i])); e = std::max(e, (double) std::abs(a[i] - b[i])); }
        Res r{measure(fs, o.iters, true), measure(fr, o.iters, true), mx > 0 ? e / mx : 1.0};
        return r;
    };
    auto split = [](const Meas& m) {
        double gu = 0, dn = 0;
        for (auto& [k, v] : m.by_name) (k.find("down") != std::string::npos ? dn : gu) += v;
        return std::make_pair(gu, dn);
    };
    auto print = [&](const char* what, const Res& r, double bytes) {
        auto [sg, sd] = split(r.ms);
        auto [rg, rd] = split(r.mr);
        const double bs = bytes / (r.ms.main_us * 1e-6) / 1e9, br = bytes / (r.mr.main_us * 1e-6) / 1e9;
        std::printf("%-22s | strata gu %6.1f dn %6.1f = %6.1f us %4.0f%% | ruby gu %6.1f dn %6.1f = %6.1f us %4.0f%% | x%.2f  err %.1e\n",
                    what, sg, sd, r.ms.main_us, 100 * bs / o.peak, rg, rd, r.mr.main_us, 100 * br / o.peak,
                    r.ms.main_us / r.mr.main_us, r.err);
        std::fflush(stdout);
    };

    // A: n sweep on the first layer
    if (!layers.empty()) {
        const int l = layers[0];
        std::vector<int> ex;
        for (int i = 0; i < kMaxN; ++i) ex.push_back(i * 10);
        Up u = upload(l, ex);
        for (int tpe : {1, 3})
            for (int n : {1, 4, 8, 16, 24}) {
                std::vector<std::pair<int, std::vector<int>>> gr;
                for (int i = 0; i < n; ++i) {
                    std::vector<int> t;
                    for (int k = 0; k < tpe; ++k) t.push_back(tpe == 1 ? i % kT : k);
                    gr.push_back({i, t});
                }
                char lab[64];
                std::snprintf(lab, sizeof lab, "L%d n=%d tok/exp=%d", l, n, tpe);
                print(lab, run_case(u, gr), (double) n * u.bytes);
            }
    }
    // B: real 3-token rounds, every IQ3_S/IQ3_S layer
    auto rounds = load_rounds(o.routing, o.rounds);
    const int R = (int) rounds.size();
    double ts = 0, tr = 0, worst = 0;
    std::printf("\nreal rounds (%d), per layer, time per round:\n", R);
    for (int l : layers) {
        std::map<int, int> local;
        for (auto& rd : rounds) for (int e : rd[l]) local.emplace(e, 0);
        std::vector<int> ex;
        for (auto& [e, i] : local) { i = (int) ex.size(); ex.push_back(e); }
        Up u = upload(l, ex);
        double ls = 0, lr = 0, bytes = 0;
        for (int r = 0; r < R; ++r) {
            std::map<int, std::vector<int>> by_e;
            for (int t = 0; t < kT; ++t) for (int k = 0; k < kUsed; ++k) by_e[rounds[r][l][t * kUsed + k]].push_back(t);
            std::vector<std::pair<int, std::vector<int>>> gr;
            for (auto& [e, v] : by_e) gr.push_back({local[e], v});
            Res res = run_case(u, gr);
            ls += res.ms.main_us; lr += res.mr.main_us; bytes += (double) gr.size() * u.bytes;
            worst = std::max(worst, res.err);
            if (r == 0) { char lab[64]; std::snprintf(lab, sizeof lab, "L%d round0 n=%zu", l, gr.size()); print(lab, res, (double) gr.size() * u.bytes); }
        }
        ts += ls / R; tr += lr / R;
    }
    std::printf("\nIQ3_S/IQ3_S layers, one round: strata %.0f us, ruby %.0f us (x%.2f), worst rel err %.1e\n", ts, tr, ts / tr, worst);
    cudaStreamDestroy(s);
}

// ---------------------------------------------------------------------------------------------------------------
// hc suite: the hyper-connection read (3 tokens), ruby's prototype (bench/rhc.cu) vs Strata's fused_gr_read_multi on
// the GGUF's Q8_0 hc tensors, both checked against a CPU reference in double

void run_hc(const Opts& o, const Gguf& g) {
    constexpr int T = 3, N = 2048, HC = 4, D = N * HC, LR = 256, NR = LR + HC;
    constexpr int kQ8 = 8;
    std::printf("\n== hc: hyper-connection read, 3 tokens, Q8_0 (cold)\n");
    std::printf("strata fused_gr_supported(2048, 4, 256) = %d\n", (int) sk::fused_gr_supported(N, HC, LR));
    cudaStream_t s;
    cuda_ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hR(T * D), hB(T * N), hI(T * HC);
    for (auto& v : hR) v = nd(rng);
    for (auto& v : hB) v = 0.5f * nd(rng);
    for (auto& v : hI) v = nd(rng);
    DevBuf R0(T * D * 4), Rs(T * D * 4), Rr(T * D * 4), Rp(T * D * 4), B(T * N * 4), I(T * HC * 4), wn(D * 4);
    DevBuf wdi_g((size_t) NR * D / 32 * 34), wup_g((size_t) D * LR / 32 * 34), wdi_r(wdi_g.n), wup_r(wup_g.n);
    DevBuf P(ruby::rhc_scratch_floats() * 4), cnt(4), inj_r(T * HC * 4), mix_r(T * N * 4);
    DevBuf PF(ruby::rhc_fused_scratch_floats() * 4), wdi_f(wdi_g.n), wup_f(wup_g.n), inj_f(T * HC * 4), mix_f(T * N * 4), xr_f(T * D * 4), ss_f(T * 64 * 4), Rp_f(T * D * 4);
    const bool fused_ok = ruby::rhc_fused_check();
    if (fused_ok) for (int ns : {0, 1, 2, 8}) {
        Meas m = measure([&] { ruby::rhc_sync_probe(ns, PF.as<float>(), s); }, 50, true);
        std::printf("cooperative kernel with %d grid syncs: %.2f us\n", ns, m.main_us);
    }
    double tf = 0, tp = 0, te = 0, ef_worst = 0;
    bool graph_checked = false;
    DevBuf lo_s(T * LR * 4), rs_s(T * HC * 4), inj_s(T * HC * 4), mix_s(T * N * 4), xn_s((size_t) T * D * 4);
    cudaMemcpy(R0.p, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(B.p, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(I.p, hI.data(), hI.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(P.p, 0, P.n); cudaMemset(cnt.p, 0, 4);
    const float eps = 1e-6f;
    const auto* q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);

    double ts = 0, tr = 0; int n = 0;
    std::printf("%-26s | %9s %5s %8s | %9s %5s %8s | %5s\n", "tensor pair", "strata us", "%pk", "err", "ruby us", "%pk", "err", "x");
    for (int l = 0; l < kLayers; ++l)
        for (const char* half : {"attn", "ffn"}) {
            const std::string p = "blk." + std::to_string(l) + ".hc_" + half + "_";
            const GgufTensor *tdi = g.find(p + "down_inject.weight"), *tup = g.find(p + "up.weight"), *tn = g.find(p + "norm.weight");
            if (!tdi || !tup || !tn || tdi->type != kQ8 || tup->type != kQ8) continue;
            if (!o.only.empty() && p.find(o.only) == std::string::npos) continue;
            std::vector<uint8_t> hdi(tdi->nbytes), hup(tup->nbytes), rdi(tdi->nbytes), rup(tup->nbytes);
            std::vector<float> hwn(D);
            g.read(*tdi, 0, tdi->nbytes, hdi.data());
            g.read(*tup, 0, tup->nbytes, hup.data());
            g.read(*tn, 0, D * 4, hwn.data());
            ruby::rhc_repack_q8_0_rows(hdi.data(), rdi.data(), NR, D);
            if (std::getenv("RHC_UP_MODE") && std::atoi(std::getenv("RHC_UP_MODE")) >= 1 && std::atoi(std::getenv("RHC_UP_MODE")) <= 4)
                ruby::rhc_repack_q8_0_rows(hup.data(), rup.data(), D, LR);
            else ruby::rhc_repack_up_interleaved(hup.data(), rup.data());
            cudaMemcpy(wdi_g.p, hdi.data(), hdi.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(wup_g.p, hup.data(), hup.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(wdi_r.p, rdi.data(), rdi.size(), cudaMemcpyHostToDevice);
            {
                std::vector<uint8_t> fdi(tdi->nbytes);
                ruby::rhc_fused_repack_down(hdi.data(), fdi.data());
                cudaMemcpy(wdi_f.p, fdi.data(), fdi.size(), cudaMemcpyHostToDevice);
                std::vector<uint8_t> fup(wup_g.n);
                ruby::rhc_fused_repack_up(hup.data(), fup.data());
                cudaMemcpy(wup_f.p, fup.data(), fup.size(), cudaMemcpyHostToDevice);
            }
            cudaMemcpy(wup_r.p, rup.data(), rup.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(wn.p, hwn.data(), D * 4, cudaMemcpyHostToDevice);

            // CPU reference (double)
            std::vector<float> Wd((size_t) NR * D), Wu((size_t) D * LR);
            q8->to_float(hdi.data(), Wd.data(), (int64_t) NR * D);
            q8->to_float(hup.data(), Wu.data(), (int64_t) D * LR);
            std::vector<double> ref_mix(T * N), ref_inj(T * HC);
            for (int t = 0; t < T; ++t) {
                std::vector<double> rp(D), xn(D), lo(LR);
                double rs[HC];
                for (int c = 0; c < HC; ++c) {
                    const double gate = 2.0 / (1.0 + std::exp(-hI[t * HC + c] / (double) HC));
                    double ss = 0;
                    for (int d = 0; d < N; ++d) { const int i = c * N + d; rp[i] = hR[t * D + i] + hB[t * N + d] * gate; ss += rp[i] * rp[i]; }
                    rs[c] = 1.0 / std::sqrt(ss / N + eps);
                    for (int d = 0; d < N; ++d) { const int i = c * N + d; xn[i] = rp[i] * hwn[i] * rs[c]; }
                }
                for (int k = 0; k < NR; ++k) {
                    double v = 0;
                    for (int i = 0; i < D; ++i) v += Wd[(size_t) k * D + i] * xn[i];
                    if (k < LR) { v /= HC; lo[k] = v / (1.0 + std::exp(-v)); } else ref_inj[t * HC + k - LR] = v;
                }
                for (int d = 0; d < N; ++d) {
                    double m = 0;
                    for (int c = 0; c < HC; ++c) {
                        double v = 0;
                        for (int k = 0; k < LR; ++k) v += Wu[(size_t) (c * N + d) * LR + k] * lo[k];
                        m += xn[c * N + d] / (1.0 + std::exp(-v));
                    }
                    ref_mix[t * N + d] = m / HC;
                }
            }
            auto rel = [&](const std::vector<float>& mix, const std::vector<float>& inj) {
                double mx = 0, e = 0, mi = 0, ei = 0;
                for (int i = 0; i < T * N; ++i) { mx = std::max(mx, std::abs(ref_mix[i])); e = std::max(e, std::abs(mix[i] - ref_mix[i])); }
                for (int i = 0; i < T * HC; ++i) { mi = std::max(mi, std::abs(ref_inj[i])); ei = std::max(ei, std::abs(inj[i] - ref_inj[i])); }
                return std::max(e / mx, ei / mi);
            };

            // Strata: fused_gr_read_multi with the GGUF Q8_0 projections (down rows 0..255, inject rows 256..259)
            sk::FusedGrArgs sa[T];
            for (int t = 0; t < T; ++t) {
                sk::FusedGrArgs& a = sa[t];
                a.R = Rs.as<float>() + t * D; a.R_out = Rs.as<float>() + t * D; a.apply = true;
                a.bo_prev = B.as<float>() + t * N; a.inj_prev = I.as<float>() + t * HC; a.w_norm = wn.as<float>();
                a.eps = eps; a.lo = lo_s.as<float>() + t * LR; a.rs = rs_s.as<float>() + t * HC;
                a.inject_out = inj_s.as<float>() + t * HC; a.mixed = mix_s.as<float>() + t * N;
                a.q8_down = wdi_g.as<uint8_t>(); a.q8_inject = wdi_g.as<uint8_t>() + (size_t) LR * (D / 32) * 34;
                a.q8_up = wup_g.as<uint8_t>();
            }
            auto fs = [&] {
                cudaMemcpyAsync(Rs.p, R0.p, Rs.n, cudaMemcpyDeviceToDevice, s);   // in place: restore R (a copy, not a kernel)
                sk::fused_gr_read_multi(sa, T, xn_s.as<float>(), s);
            };
            ruby::RhcArgs ra{R0.as<float>(), Rp.as<float>(), true, B.as<float>(), I.as<float>(), wn.as<float>(), wdi_r.as<uint8_t>(),
                             wup_r.as<uint8_t>(), P.as<float>(), P.as<float>() + NR * T * HC, cnt.as<unsigned>(),
                             inj_r.as<float>(), mix_r.as<float>(), eps};
            auto fr = [&] { ruby::rhc_read3(ra, s); };
            fs(); fr();
            cuda_ck(cudaDeviceSynchronize(), "hc correctness");
            std::vector<float> m1(T * N), i1(T * HC), m2(T * N), i2(T * HC);
            cudaMemcpy(m1.data(), mix_s.p, m1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(i1.data(), inj_s.p, i1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(m2.data(), mix_r.p, m2.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(i2.data(), inj_r.p, i2.size() * 4, cudaMemcpyDeviceToHost);
            const double es = rel(m1, i1), er = rel(m2, i2);
            Meas ms = measure(fs, o.iters, true), mr = measure(fr, o.iters, true);
            const double bytes = (double) tdi->nbytes + tup->nbytes;
            auto pk = [&](const Meas& m) { return 100 * bytes / (m.main_us * 1e-6) / 1e9 / o.peak; };
            std::printf("%-26s | %9.1f %4.0f%% %8.1e | %9.1f %4.0f%% %8.1e | x%.2f   %s\n", p.c_str(), ms.main_us, pk(ms), es,
                        mr.main_us, pk(mr), er, ms.main_us / mr.main_us, ms.main_names().c_str());
            for (auto* m : {&ms, &mr}) { std::printf("        "); for (auto& [k, v] : m->by_name) std::printf(" %s %.1f", k.c_str(), v); std::printf("\n"); }
            std::fflush(stdout);
            ts += ms.main_us; tr += mr.main_us; ++n;
            if (fused_ok) {
                ruby::RhcArgs fa = ra;
                fa.wdi = wdi_f.as<uint8_t>(); fa.wup = wup_f.as<uint8_t>(); fa.P = PF.as<float>(); fa.Rp = Rp_f.as<float>();
                fa.inject_out = inj_f.as<float>(); fa.mixed = mix_f.as<float>(); fa.pf_frac = std::getenv("RHC_PF") ? std::atoi(std::getenv("RHC_PF")) : 4;
                ruby::RhcArgs pa = fa;
                pa.xr_in = xr_f.as<float>(); pa.ss_in = ss_f.as<float>();
                auto ff = [&] { ruby::rhc_fused_read3(fa, s, false); };
                auto fe = [&] { ruby::rhc_epilogue_standin_launch(fa, xr_f.as<float>(), ss_f.as<float>(), s); };
                auto fp = [&] { ruby::rhc_fused_read3(pa, s, true); };
                std::vector<float> m3(T * N), i3(T * HC);
                auto check = [&](const char* what) {
                    cuda_ck(cudaDeviceSynchronize(), what);
                    cudaMemcpy(m3.data(), mix_f.p, m3.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(i3.data(), inj_f.p, i3.size() * 4, cudaMemcpyDeviceToHost);
                    const double e = rel(m3, i3);
                    ef_worst = std::max(ef_worst, e);
                    return e;
                };
                cudaMemset(mix_f.p, 0, mix_f.n); ff(); const double e1 = check("fused");
                cudaMemset(mix_f.p, 0, mix_f.n); fe(); fp(); const double e2 = check("fused pre");
                if (!graph_checked) {   // does the cooperative launch capture into a graph, and replay right?
                    graph_checked = true;
                    cudaGraph_t gr; cudaGraphExec_t gx;
                    cuda_ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
                    ff();
                    cudaError_t ce = cudaStreamEndCapture(s, &gr);
                    if (ce == cudaSuccess) ce = cudaGraphInstantiate(&gx, gr, 0);
                    if (ce == cudaSuccess) {
                        cudaMemset(mix_f.p, 0, mix_f.n);
                        for (int i = 0; i < 3; ++i) cudaGraphLaunch(gx, s);
                        std::printf("graph capture of the cooperative launch: ok, replay err %.1e\n", check("graph"));
                        cudaGraphExecDestroy(gx); cudaGraphDestroy(gr);
                    } else { std::printf("graph capture of the cooperative launch FAILED: %s\n", cudaGetErrorString(ce)); cudaGetLastError(); }
                }
                if (std::getenv("RHC_STAMP")) {   // phase timeline of the pre-fused kernel, cold L2
                    DevBuf tsb(64 * 8 * 8);
                    cudaMemset(tsb.p, 0, tsb.n);
                    ruby::RhcArgs sa = pa; sa.tstamp = (unsigned long long*) tsb.p;
                    std::vector<unsigned long long> h(64 * 8);
                    for (int rep = 0; rep < 3; ++rep) {
                        fe(); flush_l2(); ruby::rhc_fused_read3(sa, s, true);
                        cuda_ck(cudaDeviceSynchronize(), "stamp");
                        cudaMemcpy(h.data(), tsb.p, h.size() * 8, cudaMemcpyDeviceToHost);
                        unsigned long long t0 = ~0ull;
                        for (int b = 0; b < 64; ++b) t0 = std::min(t0, h[b * 8]);
                        std::printf("  stamps (us from first block start; min / mean / max over blocks):");
                        for (int k = 0; k < 7; ++k) {
                            double mn = 1e9, mx = 0, sm = 0;
                            for (int b = 0; b < 64; ++b) { const double v = (h[b * 8 + k] - t0) / 1e3; mn = std::min(mn, v); mx = std::max(mx, v); sm += v; }
                            std::printf(" [%d] %.1f/%.1f/%.1f", k, mn, sm / 64, mx);
                        }
                        std::printf("\n");
                        if (rep == 0) {   // per SM: how many blocks it holds vs those blocks' phase-1 end (stamp 3)
                            std::vector<int> cnt(128, 0);
                            for (int b = 0; b < 64; ++b) cnt[h[b * 8 + 7] & 127]++;
                            double e[4] = {}, m[4] = {};
                            int nb[4] = {};
                            for (int b = 0; b < 64; ++b) {
                                const int c = std::min(3, cnt[h[b * 8 + 7] & 127]);
                                const double v = (h[b * 8 + 3] - t0) / 1e3;
                                e[c] += v; m[c] = std::max(m[c], v); nb[c]++;
                            }
                            for (int c = 1; c <= 3; ++c)
                                if (nb[c]) std::printf("    blocks on SMs holding %d: %d blocks, phase-1 end mean %.1f max %.1f us\n", c, nb[c], e[c] / nb[c], m[c]);
                        }
                    }
                }
                Meas mf = measure(ff, o.iters, true), me = measure(fe, o.iters, true), mp = measure(fp, o.iters, true);
                std::printf("        fused %.1f us %3.0f%% err %.1e | pre-fused %.1f us %3.0f%% err %.1e (+ epilogue stand-in %.1f us)\n",
                            mf.main_us, pk(mf), e1, mp.main_us, pk(mp), e2, me.main_us);
                tf += mf.main_us; tp += mp.main_us; te += me.main_us;
            }
        }
    if (n) std::printf("\nmean per read: strata %.1f us, ruby %.1f us (x%.2f); x80 reads a round: strata %.2f ms, ruby %.2f ms; floor %.2f ms\n",
                       ts / n, tr / n, ts / tr, ts / n * 80 / 1e3, tr / n * 80 / 1e3, 80 * (2.0 * 260 * 8192 * 34 / 32) / (o.peak * 1e9) * 1e3 / 2 * 2);
    cudaStreamDestroy(s);
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--gguf") o.gguf = next();
        else if (a == "--routing") o.routing = next();
        else if (a == "--ggml-dir") o.ggml_dir = next();
        else if (a == "--csv") o.csv = next();
        else if (a == "--suite") o.suite = next();
        else if (a == "--only") o.only = next();
        else if (a == "--no-strata-defaults") o.strata_defaults = false;
        else if (a == "--iters") o.iters = std::stoi(next());
        else if (a == "--rounds") o.rounds = std::stoi(next());
        else if (a == "--peak") o.peak = std::stod(next());
        else { std::fprintf(stderr, "usage: kbench [--suite dense|experts|all] [--iters N] [--rounds R] [--gguf F] [--routing F] [--ggml-dir D] [--csv F] [--peak GB/s]\n"); return 2; }
    }
    if (!std::getenv("RUBY_NO_CUPTI")) KTimer::get().init();   // off under ncu / nsys (one CUPTI subscriber only)
    cuda_ck(cudaSetDevice(0), "set device");
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    std::printf("device: %s, %d SMs, L2 %d KiB\n", p.name, p.multiProcessorCount, p.l2CacheSize / 1024);
    // Strata's per-card speed switches (environment defaults), as strata.exe applies them at startup
    if (o.strata_defaults) {
        auto set = strata::core::apply_nv_defaults(p.major, p.minor, p.totalGlobalMem, CUDART_VERSION);
        std::printf("strata defaults for sm_%d%d: %zu switches set\n", p.major, p.minor, set.size());
    }
    DevBuf flush(32u << 20), flush_rd(32u << 20);
    cuda_ck(cudaMemset(flush_rd.p, 0, flush_rd.n), "flush_rd");
    g_flush = &flush;
    g_flush_rd = &flush_rd;
    std::printf("device-to-device copy: %.1f GB/s (read + write); %%peak below is against %.0f GB/s\n", practical_peak(), o.peak);

    Gguf g(o.gguf);
    Ggml gg(o.ggml_dir);
    g_csv = std::fopen(o.csv.c_str(), "w");
    if (g_csv) std::fprintf(g_csv, "suite,tensor,type,k,n,mb,t,impl,mode,main_us,aux_us,gbs,err,kernels\n");
    if (o.suite == "dense" || o.suite == "all") run_dense(o, g, gg);
    if (o.suite == "experts" || o.suite == "all") run_experts(o, g, gg);
    if (o.suite == "egroups") run_egroups(o, g);
    if (o.suite == "proto") run_proto(o, g);
    if (o.suite == "hc") run_hc(o, g);
    if (g_csv) std::fclose(g_csv);
    return 0;
}
