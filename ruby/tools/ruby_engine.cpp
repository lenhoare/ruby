// ruby-engine: the device-side decode engine (src/engine.cpp) against plain greedy step() decoding, bit for bit: every
// committed position's logits (prefill and accepted rounds) must be byte-identical and the generated tokens equal.
//
// Usage: ruby-engine model.gguf (-p text | --tokens-file f) [-n 64] [--window 3] [--profile file] [--expert-gib G]
//                    [--no-ref] [--lockstep] [--mode eager|graph|while] [--spin]
//                    white-box (off by default): [--signals] [--signals-check] [--deterministic]
//                    [--dump-layers 12,20,28 --dump-out file [--dump-every N] [--dump-check]]
// --dump-layers (eager): the chosen trunk layers' inputs (after the hyper-connection mix) at every committed
// position (prompt and generated; with --dump-every N, positions divisible by N) to --dump-out as records of
// int32 position, int32 token, [layers][n_embd] fp16 (a .json beside it says so). --dump-check: the dumped prompt
// rows against the reference forward pass's (run with RUBY_TC=0 for an exact engine)
// --signals-check (eager): every generated token's signals (logprob, entropy, margin, top-5, drafts) against the
// same quantities computed on the host in double precision from the committed logits rows
// --lockstep (eager): the engine's expert dispatch is dynamic (the policy streams and swaps experts, so which ones the
// CPU computes changes with history); instead of step() decoding the reference replays every round with verify(),
// running on the CPU exactly the experts the engine did, and every committed row must be byte-identical.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "../src/engine.hpp"
#include "../src/kl_ref.hpp"
#include "../src/kernels/engine_k.hpp"
#include "../src/forward.hpp"
#include "../src/model.hpp"
#include "../src/tokenizer.hpp"

namespace {
uint16_t to_half(float f) {   // IEEE fp16, round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t) (sign | 0x7c00u | (m ? 0x200u : 0));
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t hm = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t) (sign | hm);
    }
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) h;
}
float from_half(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu, x;
    if (e == 0) {
        if (!m) x = sign;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            x = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const auto* b = (const unsigned char*) v.data();
    for (size_t i = 0; i < v.size() * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
int argmax(const std::vector<float>& v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
}  // namespace

int main(int argc, char** argv) {
    std::string model, prompt, tokens_file, profile, prompt_file;
    int prompt_tokens = 0;
    int n_gen = 64, W = 3;
    double expert_gib = -1, reserve_gib = -1;
    int ctx_opt = 0;   // --ctx: the context to size for (its KV cache kept free in VRAM)
    bool ref = true;
    std::string mode = "eager";
    bool spin = false, lockstep = false;
    std::string kl_ref, kl_out;
    int score_from = 0;
    std::string route_dump, draft_vocab_file;
    int series = 0, draft_vocab = 32768;   // --draft-vocab 0: the full head
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 20;
    unsigned long long seed = 1;
    bool show = false, eos_stop = true, chat = false, no_think = false;
    bool signals = false, signals_check = false, deterministic = false;
    std::vector<int> dump_layers;
    std::string dump_out;
    int dump_every = 1;
    bool dump_check = false, probe_live = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "-p") prompt = next();
        else if (a == "--tokens-file") tokens_file = next();
        else if (a == "--prompt-file") prompt_file = next();   // text, tokenized (with --prompt-tokens N: its first N)
        else if (a == "--prompt-tokens") prompt_tokens = std::atoi(next().c_str());
        else if (a == "-n") n_gen = std::atoi(next().c_str());
        else if (a == "--window") W = std::atoi(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--expert-gib") expert_gib = std::atof(next().c_str());
        else if (a == "--ctx") ctx_opt = std::atoi(next().c_str());
        else if (a == "--reserve-gib") reserve_gib = std::atof(next().c_str());   // VRAM left free (default the model's)
        else if (a == "--no-ref") ref = false;
        else if (a == "--kl-ref") kl_ref = next();   // KL vs a float reference: prefill --score-from tokens, force the rest
        else if (a == "--score-from") score_from = std::atoi(next().c_str());
        else if (a == "--kl-out") kl_out = next();
        else if (a == "--spin") spin = true;
        else if (a == "--lockstep") lockstep = true;
        else if (a == "--route-dump") route_dump = next();
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());
        else if (a == "--draft-vocab-file") draft_vocab_file = next();
        else if (a == "--series") series = std::atoi(next().c_str());   // residency per this many windows
        else if (a == "--mode") mode = next();   // eager | graph | while
        else if (a == "--show") show = true;
        else if (a == "--chat") chat = true;   // -p as a user turn in the model's chat template
        else if (a == "--no-think") chat = no_think = true;   // --chat with an empty think block (answer directly)
        else if (a == "--no-eos-stop") eos_stop = false;   // run to -n past end-of-generation tokens
        else if (a == "--temp") temp = (float) std::atof(next().c_str());   // > 0: sampled (verify samples)
        else if (a == "--top-k") top_k = std::atoi(next().c_str());
        else if (a == "--top-p") top_p = (float) std::atof(next().c_str());
        else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--signals") signals = true;
        else if (a == "--signals-check") signals = signals_check = true;
        else if (a == "--deterministic") deterministic = true;
        else if (a == "--dump-layers") {
            std::string v = next();
            for (char& ch : v) if (ch == ',') ch = ' ';
            std::istringstream is(v);
            for (int l; is >> l;) dump_layers.push_back(l);
        } else if (a == "--dump-out") dump_out = next();
        else if (a == "--dump-every") dump_every = std::max(1, std::atoi(next().c_str()));
        else if (a == "--dump-check") dump_check = true;
        else if (a == "--probe-live") probe_live = true;   // (benchmarks) the live probe ring for --dump-layers, no dump
        else if (model.empty()) model = a;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!prompt_file.empty()) {
        std::ifstream f(prompt_file, std::ios::binary);
        prompt.assign((std::istreambuf_iterator<char>(f)), {});
    }
    if (model.empty() || (prompt.empty() && tokens_file.empty())) {
        std::fprintf(stderr, "usage: ruby-engine model.gguf (-p text | --tokens-file f) [-n 64] [--window 3]\n");
        return 2;
    }
    try {
        ruby::ModelOptions mo;
        mo.path = model;
        mo.expert_profile = profile;
        mo.expert_gib = expert_gib;
        if (reserve_gib >= 0) mo.reserve_gib = reserve_gib;
        std::vector<int32_t> toks, xtail;   // xtail: the file's tokens after --prompt-tokens (RUBY_XBENCH)
        if (!tokens_file.empty()) {
            std::ifstream f(tokens_file);
            std::string all((std::istreambuf_iterator<char>(f)), {});
            for (char& ch : all) if (ch == ',') ch = ' ';
            std::istringstream is(all);
            long long v;
            while (is >> v) toks.push_back((int32_t) v);
        } else {
            ruby::Tokenizer tk(model);
            toks = tk.encode(chat ? tk.chat_prompt({{"user", prompt}}) + (no_think ? "<think>\n\n</think>\n\n" : "") : prompt, true);
        }
        if (prompt_tokens > 0) {
            if ((int) toks.size() < prompt_tokens) {
                std::fprintf(stderr, "the prompt has %zu tokens, fewer than --prompt-tokens %d\n", toks.size(), prompt_tokens);
                return 2;
            }
            xtail.assign(toks.begin() + prompt_tokens, toks.begin() + std::min<size_t>(toks.size(), (size_t) prompt_tokens + 4096));
            toks.resize(prompt_tokens);
        }
        if (const char* w = std::getenv("RUBY_WRITE_IDS")) {   // the prompt's token ids, for --tokens-file
            std::ofstream f(w);
            for (int32_t t : toks) f << t << ' ';
            std::printf("wrote %zu ids to %s\n", toks.size(), w);
            return 0;
        }
        const int P = (int) toks.size(), ctx = P + n_gen + 16;
        mo.ctx = std::max(ctx_opt, ctx) + 8;   // the KV cache kept free of experts (else WDDM pages it to host memory)
        ruby::Model m(mo);
        const int nv = m.hp().n_vocab;

        std::vector<int32_t> rseq = toks;
        std::vector<uint64_t> rhash;
        if (lockstep && mode != "eager") { std::fprintf(stderr, "--lockstep needs --mode eager\n"); return 2; }
        if (ref && !lockstep) {
            const auto t0 = clk::now();
            ruby::Forward F(m, ruby::Numerics::Llama, ctx, 6);
            for (int q = 0; q < P + n_gen - 1; ++q) {
                F.step(rseq[q]);
                const auto lg = F.logits_host();
                rhash.push_back(fnv(lg));
                if (q + 1 >= (int) rseq.size()) rseq.push_back(argmax(lg));
            }
            std::printf("reference: %d steps, %.1f s\n", P + n_gen - 1, since(t0));
        }

        ruby::EngineOptions eo;
        eo.W = W;
        eo.max_ctx = std::max(ctx, ctx_opt) + 8;
        eo.route_dump = route_dump;
        eo.draft_vocab = draft_vocab;
        eo.draft_vocab_file = draft_vocab_file;
        if (eos_stop) {   // the vocabulary's end-of-generation tokens (<|endoftext|>, end of turn, ...)
            ruby::Tokenizer tk(model);
            for (int32_t t = 0; t < tk.n_vocab() && eo.stop_tokens.size() < 8; ++t)
                if (tk.is_eog(t)) eo.stop_tokens.push_back(t);
        }
        eo.temp = temp;
        eo.top_k = top_k;
        eo.top_p = top_p;
        eo.seed = seed;
        eo.signals = signals;
        eo.deterministic = deterministic;
        eo.probe_layers = dump_layers;
        if (probe_live) eo.probe_tokens = n_gen + 16;
        if (!dump_layers.empty() && !probe_live && (dump_out.empty() || mode != "eager")) {
            std::fprintf(stderr, "--dump-layers needs --dump-out and --mode eager\n");
            return 2;
        }
        if (signals_check && mode != "eager") { std::fprintf(stderr, "--signals-check needs --mode eager\n"); return 2; }
        if (temp > 0.0f && (ref || lockstep)) {
            std::fprintf(stderr, "sampling: the reference checks are greedy; use --no-ref without --lockstep\n");
            return 2;
        }
        ruby::Engine E(m, eo);
        if (spin) E.set_spin(true);
        std::map<int, uint64_t> ehash;
        // RUBY_LOGIT_HASH=1: every committed position's logits hashed (A/B bit-identity checks of kernel changes)
        const bool logit_hash = std::getenv("RUBY_LOGIT_HASH") && std::atoi(std::getenv("RUBY_LOGIT_HASH")) != 0;
        if (ref || lockstep || logit_hash) E.on_logits = [&](int pos, const float* dev) {   // (a callback forces eager prefill)
            std::vector<float> v(nv);
            cudaMemcpy(v.data(), dev, (size_t) nv * 4, cudaMemcpyDeviceToHost);
            if (ehash.count(pos)) std::printf("position %d committed twice\n", pos);
            ehash[pos] = fnv(v);
        };
        std::unique_ptr<ruby::Forward> LF;
        std::map<int, uint64_t> lhash;
        int lock_bad = 0;
        if (lockstep) {   // the reference prefills in the engine's passes, each with the experts the engine ran on the
                          // CPU in that pass (prefill runs the dynamic policy too)
            LF = std::make_unique<ruby::Forward>(m, ruby::Numerics::Llama, ctx + 8, 6);
            E.on_logits = [&, cb = E.on_logits](int pos, const float* dev) {
                if (pos < P && pos % W == 0) {
                    // positions prefilled in wide chunks (no callbacks, every expert on the GPU): replayed in the
                    // passes they replace, from the reference's position, no expert on the CPU
                    static const std::vector<std::vector<std::vector<int>>> none(
                        m.hp().n_layer_all, std::vector<std::vector<int>>(8));
                    while (LF->pos() < pos) {
                        const int q = LF->pos(), n = std::min(W, pos - q);
                        LF->force_cpu = &none;
                        LF->verify(toks.data() + q, n);
                        LF->commit(n);
                        LF->force_cpu = nullptr;
                    }
                    const int n = std::min(W, P - pos);
                    LF->force_cpu = &E.last_cpu();
                    LF->verify(toks.data() + pos, n);
                    for (int t = 0; t < n; ++t) lhash[pos + t] = fnv(LF->window_logits_host(t));
                    LF->commit(n);
                    LF->force_cpu = nullptr;
                }
                cb(pos, dev);
            };
        }
        if (!kl_ref.empty()) {   // the prefill path's quality: KL of the teacher-forced positions after it
            int64_t rv = 0;
            const std::vector<ruby::klref::Pos> refs = ruby::klref::read(kl_ref, &rv);
            if (rv != nv || score_from < 1 || score_from >= P) { std::fprintf(stderr, "--kl-ref: vocab or --score-from\n"); return 2; }
            const int n = std::min<int>(P, (int) refs.size());
            const auto tk0 = clk::now();
            E.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + score_from));
            const double tp = since(tk0);
            ruby::klref::Summary sum;
            std::vector<float> v(nv);
            E.on_logits = [&](int pos, const float* dev) {
                if (pos < score_from || pos >= n || refs[pos].argmax < 0) return;
                cudaMemcpy(v.data(), dev, (size_t) nv * 4, cudaMemcpyDeviceToHost);
                sum.add(ruby::klref::kl(refs[pos], v.data(), nv), ruby::klref::argmax(v.data(), nv) == refs[pos].argmax);
            };
            while (E.pos() < n - 1) {
                const int q = E.pos();
                E.extend(std::vector<int32_t>(toks.begin() + q, toks.begin() + std::min(n, q + W)));
            }
            std::printf("kl: prefill %d tokens %.2f s; %zu positions scored: mean %.6e p99 %.6e top1 %.4f\n", score_from, tp,
                        sum.v.size(), sum.mean(), sum.p99(), sum.top1());
            if (!kl_out.empty()) {
                std::FILE* f = std::fopen(kl_out.c_str(), "w");
                if (f) { sum.write(f, "ruby"); std::fclose(f); }
            }
            return 0;
        }
        // --signals-check: the committed logits rows of the generated positions, kept on the host
        std::map<int, std::vector<float>> srows;
        if (signals_check) E.on_logits = [&, cb = E.on_logits](int pos, const float* dev) {
            if (pos >= P - 1) {
                std::vector<float> v(nv);
                cudaMemcpy(v.data(), dev, (size_t) nv * 4, cudaMemcpyDeviceToHost);
                srows[pos] = std::move(v);
            }
            if (cb) cb(pos, dev);
        };
        // --dump-layers: the chosen layers' rows at each committed position (fp16), from on_row
        std::map<int, std::vector<uint16_t>> drows;
        if (!dump_layers.empty() && !probe_live) {
            if (!E.on_logits) E.on_logits = [](int, const float*) {};   // (eager prefill: every pass through verify)
            E.on_row = [&](int pos, int row) {
                if (pos % dump_every) return;
                std::vector<uint16_t> r;
                for (int k = 0; k < (int) dump_layers.size(); ++k)
                    for (float v : E.probe_row(k, row)) r.push_back(to_half(v));
                drows[pos] = std::move(r);
            };
        }
        auto t0 = clk::now();
        E.prefill(toks);
        const double t_pre = since(t0);
        if (signals) E.signals_begin(-1, false);
        // RUBY_XBENCH=n1,n2,...[:reps]: after the prefill, time extends of n tokens (the file's next tokens), each from
        // the same restored state (a snapshot of the session: the server's cached-turn case), then exit
        if (const char* xb = std::getenv("RUBY_XBENCH")) {
            std::string spec = xb;
            int reps = 3;
            if (auto c = spec.find(':'); c != std::string::npos) { reps = std::atoi(spec.c_str() + c + 1); spec.resize(c); }
            // RUBY_XBENCH_GEN0=k: k eager rounds first (the extend then follows a decode round, as in a server turn)
            if (const char* g0 = std::getenv("RUBY_XBENCH_GEN0"))
                for (int r = 0; r < std::atoi(g0); ++r) E.round();
            const int xpos0 = E.pos();
            ruby::Snapshot snap;
            E.save(snap);
            for (size_t at = 0; at < spec.size();) {
                size_t c = spec.find(',', at);
                if (c == std::string::npos) c = spec.size();
                const int n = std::atoi(spec.substr(at, c - at).c_str());
                at = c + 1;
                if (n < 1 || n > (int) xtail.size()) continue;
                std::vector<int32_t> x(xtail.begin(), xtail.begin() + n);
                std::vector<double> ms;
                for (int r = 0; r < reps; ++r) {
                    E.load(snap);
                    static const bool xprof = std::getenv("RUBY_XBENCH_PROF") != nullptr;   // nsys: the last rep
                    if (xprof && r == reps - 1) cudaProfilerStart();
                    const auto tx = clk::now();
                    E.extend(x);
                    cudaDeviceSynchronize();
                    if (xprof && r == reps - 1) cudaProfilerStop();
                    ms.push_back(since(tx) * 1000);
                }
                std::printf("xbench: %d tokens:", n);
                for (double v : ms) std::printf(" %.1f", v);
                std::printf(" ms\n");
                if (logit_hash) {   // (A/B exactness) the extend's last row and 16 eager rounds after it, hashed
                    E.load(snap);
                    ehash.clear();
                    E.extend(x);
                    for (int r = 0; r < 16; ++r) E.round();
                    uint64_t h = 1469598103934665603ull;
                    int cnt = 0;
                    const int last = E.pos() - 1;
                    for (const auto& [q, v] : ehash)
                        if (q >= xpos0 + n - 1) {
                            h = (h ^ v) * 1099511628211ull;
                            ++cnt;
                            if (std::getenv("RUBY_XBENCH_POS")) std::printf("  pos %d %016llx\n", q, (unsigned long long) v);
                        }
                    std::printf("xbench: %d tokens: logit hash over %d positions: %016llx (pos %d)\n", n, cnt,
                                (unsigned long long) h, last);
                }
            }
            return 0;
        }
        std::vector<int> hist(W + 1, 0);
        int rounds = 0;
        t0 = clk::now();
        if (mode == "while") {
            E.on_logits = nullptr;   // no host between rounds: tokens only
            E.generate(1 + W);       // the first launch instantiates the graph; time the rest
            static const bool box_stats = std::getenv("RUBY_BOX_STATS") && std::atoi(std::getenv("RUBY_BOX_STATS")) != 0;
            double bs[4];
            if (box_stats) { cudaDeviceSynchronize(); ruby::k::box_spin_read(bs, true); }
            t0 = clk::now();
            const int g0 = (int) E.generated().size();
            E.generate(n_gen);
            const double t = since(t0);
            const int g1 = (int) E.generated().size();
            std::printf("while: %d tokens in %.3f s = %.1f tok/s (reference kernels)\n", g1 - g0, t, (g1 - g0) / t);
            if (box_stats) {
                cudaDeviceSynchronize();
                ruby::k::box_spin_read(bs, true);
                std::printf("box spin: plan %.1f ms (%.0f waits), ack %.1f ms (%.0f waits)\n", bs[0] / 1e6, bs[2], bs[1] / 1e6, bs[3]);
            }
        } else
            while ((int) E.generated().size() < n_gen && !E.stopped()) {
                const int p0 = E.pos();
                const std::vector<int32_t> w = lockstep ? E.window() : std::vector<int32_t>{};
                // RUBY_CUPROF=N: the profiler (ncu --profile-from-start off) sees eager rounds 10 .. 10 + N - 1
                static const int cuprof = std::getenv("RUBY_CUPROF") ? std::atoi(std::getenv("RUBY_CUPROF")) : 0;
                if (cuprof && rounds == 10) cudaProfilerStart();
                if (mode == "graph") E.round_graph();
                else E.round();
                if (cuprof && rounds == 9 + cuprof) cudaProfilerStop();
                const int a = E.last_accepted();
                ++hist[a];
                ++rounds;
                if (lockstep) {
                    LF->force_cpu = &E.last_cpu();
                    LF->verify(w.data(), W);
                    for (int t = 0; t < a; ++t) {
                        const uint64_t h = fnv(LF->window_logits_host(t));
                        lhash[p0 + t] = h;
                        if (ehash.count(p0 + t) && ehash[p0 + t] != h && lock_bad++ < 10)
                            std::printf("  lockstep: position %d differs (round %d, accepted %d)\n", p0 + t, rounds, a);
                    }
                    LF->commit(a);
                    LF->force_cpu = nullptr;
                }
            }
        const double t_rounds = since(t0);
        auto gen = E.generated();
        const int ng = std::min<int>(n_gen, (int) gen.size());
        {
            uint64_t h = 1469598103934665603ull;
            for (int i = 0; i < ng; ++i) { h ^= (uint32_t) gen[i]; h *= 1099511628211ull; }
            std::printf("generated %d tokens, stream hash %016llx\n", ng, (unsigned long long) h);
            if (logit_hash) {
                uint64_t lh = 1469598103934665603ull;
                for (const auto& [q, v] : ehash) { lh ^= v + (uint64_t) q; lh *= 1099511628211ull; }
                std::printf("logit hash over %zu positions: %016llx\n", ehash.size(), (unsigned long long) lh);
                if (std::getenv("RUBY_LOGIT_DUMP"))   // per position, with the token committed there
                    for (const auto& [q, v] : ehash)
                        std::printf("  lh %d %016llx tok %d\n", q, (unsigned long long) v, q + 1 < (int) toks.size() ? toks[q + 1] : (q + 1 - (int) toks.size() < (int) gen.size() ? gen[q + 1 - toks.size()] : -1));
            }
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            std::printf("VRAM free at the end: %.0f MiB of %.0f MiB\n", fr / 1048576.0, tot / 1048576.0);
            if (show) {   // the generated text
                ruby::Tokenizer tk(model);
                std::printf("---- text\n%s\n----\n", tk.decode(std::vector<int32_t>(gen.begin(), gen.begin() + ng)).c_str());
            }
            if (const char* f = std::getenv("RUBY_GEN_OUT")) {   // the token ids, one a line
                if (std::FILE* o = std::fopen(f, "w")) { for (int i = 0; i < ng; ++i) std::fprintf(o, "%d\n", gen[i]); std::fclose(o); }
            }
        }
        if (!dump_layers.empty() && !probe_live) {
            const int ne = m.hp().n_embd, Lp = (int) dump_layers.size();
            const auto hist = E.history();
            std::FILE* f = std::fopen(dump_out.c_str(), "wb");
            if (!f) throw std::runtime_error("cannot write " + dump_out);
            for (const auto& [q, r] : drows) {
                const int32_t hdr[2] = {q, q < (int) hist.size() ? hist[q] : -1};
                std::fwrite(hdr, 4, 2, f);
                std::fwrite(r.data(), 2, r.size(), f);
            }
            std::fclose(f);
            if (std::FILE* j = std::fopen((dump_out + ".json").c_str(), "w")) {
                std::fprintf(j, "{\"format\": \"records of int32 position, int32 token, then [layers][dim] fp16, little-endian\", "
                                "\"what\": \"each layer's input after the hyper-connection mix (hc_mixed)\", \"layers\": [");
                for (int k = 0; k < Lp; ++k) std::fprintf(j, "%s%d", k ? ", " : "", dump_layers[k]);
                std::fprintf(j, "], \"dim\": %d, \"records\": %zu, \"record_bytes\": %d, \"every\": %d, \"prompt_tokens\": %d}\n",
                             ne, drows.size(), 8 + Lp * ne * 2, dump_every, P);
                std::fclose(j);
            }
            std::printf("dump: %zu positions x %d layers to %s (%.1f MiB)\n", drows.size(), Lp, dump_out.c_str(),
                        drows.size() * (8.0 + Lp * ne * 2) / 1048576.0);
            if (dump_check) {   // the prompt's rows against the reference's windows (the engine's passes), every
                                // expert on the GPU as in --deterministic (exact with RUBY_TC=0)
                ruby::Forward F(m, ruby::Numerics::Llama, ctx, 6);
                static const std::vector<std::vector<std::vector<int>>> none(m.hp().n_layer_all, std::vector<std::vector<int>>(8));
                std::map<std::string, int> want;
                for (int k = 0; k < Lp; ++k) want["hc_mixed_w-" + std::to_string(dump_layers[k])] = k;
                std::vector<std::vector<std::vector<float>>> gotw(Lp, std::vector<std::vector<float>>(8));
                F.probe = [&](const std::string& name, int occ, const float* dev, int64_t n) {
                    auto it = want.find(name);
                    if (it == want.end() || occ < 0 || occ >= 8) return;
                    auto& g = gotw[it->second][occ];
                    g.resize((size_t) n);
                    cudaMemcpy(g.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost);
                };
                double worst = 0;
                int checked = 0;
                const int upto = std::min(P, 258) / W * W;
                for (int q0 = 0; q0 < upto; q0 += W) {
                    F.force_cpu = &none;
                    F.verify(toks.data() + q0, W);
                    F.commit(W);
                    F.force_cpu = nullptr;
                    for (int t = 0; t < W; ++t) {
                        auto it = drows.find(q0 + t);
                        if (it == drows.end()) continue;
                        for (int k = 0; k < Lp; ++k) {
                            const std::vector<float>& ref_row = gotw[k][t];
                            double mx = 1e-6, err = 0;
                            for (int i = 0; i < ne; ++i) mx = std::max(mx, (double) std::abs(ref_row[i]));
                            for (int i = 0; i < ne; ++i)
                                err = std::max(err, (double) std::abs(from_half(it->second[(size_t) k * ne + i]) - ref_row[i]));
                            worst = std::max(worst, err / mx);
                        }
                        ++checked;
                    }
                }
                const bool ok = checked > 0 && worst < 2e-3;
                std::printf("dump-check: %d prompt positions x %d layers vs the reference: worst |err| / max|row| %.2e => %s\n",
                            checked, Lp, worst, ok ? "PASS" : "FAIL");
                if (!ok) return 1;
            }
        }
        if (signals_check) {
            const auto sg = E.signals(5);
            const int n = std::min<int>(ng, (int) sg.size());
            double elp = 0, eent = 0, emg = 0;
            int top_bad = 0, missing = 0, tok_bad = 0, acc = 0, rej = 0;
            for (int i = 0; i < n; ++i) {
                auto it = srows.find(P - 1 + i);   // the row that predicted generated token i
                if (it == srows.end()) { ++missing; continue; }
                const auto& x = it->second;
                double M = -1e300;
                for (float v : x) M = std::max(M, (double) v);
                double S = 0, SX = 0;
                for (float v : x) { const double e = std::exp((double) v - M); S += e; SX += e * v; }
                const double lse = M + std::log(S), ent = lse - SX / S;
                std::vector<int> idx(x.size());
                for (size_t q = 0; q < idx.size(); ++q) idx[q] = (int) q;
                std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
                const auto& s = sg[i];
                if (s.token != gen[i]) ++tok_bad;
                elp = std::max(elp, std::abs(s.logprob - (x[gen[i]] - lse)));
                eent = std::max(eent, std::abs(s.entropy - ent));
                emg = std::max(emg, std::abs(s.margin - ((double) x[idx[0]] - x[idx[1]])));
                for (int k = 0; k < 5; ++k)
                    if (s.top[k].first != idx[k] || std::abs(s.top[k].second - (x[idx[k]] - lse)) > 1e-3) { ++top_bad; break; }
                acc += s.drafts_accepted;
                rej += s.drafts_rejected;
            }
            // every round after the first token: drafts W-1 = accepted + rejected; accepted = tokens - 1 - rounds
            const int r_used = rounds;
            const bool counts_ok = acc + rej == r_used * (W - 1) && acc == (int) gen.size() - 1 - r_used;
            const bool ok = missing == 0 && tok_bad == 0 && top_bad == 0 && elp < 2e-3 && eent < 2e-3 && emg < 1e-4 && counts_ok;
            std::printf("signals-check: %d tokens; max |err| logprob %.2e entropy %.2e margin %.2e; top-5 mismatches %d; "
                        "token mismatches %d; missing rows %d; drafts accepted %d rejected %d over %d rounds (%s) => %s\n",
                        n, elp, eent, emg, top_bad, tok_bad, missing, acc, rej, r_used, counts_ok ? "consistent" : "INCONSISTENT",
                        ok ? "PASS" : "FAIL");
            if (!ok) return 1;
        }
        if (!rounds) rounds = 1;
        std::printf("engine %s W=%d: prefill %d tokens %.2f s; %d rounds %.2f s (%.1f ms/round eager, reference kernels); "
                    "%.3f tokens/round:",
                    mode.c_str(), W, P, t_pre, rounds, t_rounds, 1000 * t_rounds / rounds, (double) gen.size() / rounds);
        for (int a = 1; a <= W; ++a) std::printf(" %d:%d", a, hist[a]);
        std::printf("\n");
        std::printf("%s\n", E.cpu_report().c_str());
        std::printf("%s\n", E.policy_report().c_str());
        if (series > 0) {
            const auto sr = E.residency_series();
            std::printf("residency per %d windows:", series);
            for (size_t i = 0; i < sr.size(); i += series) {
                double s = 0;
                size_t n = 0;
                for (size_t j = i; j < sr.size() && j < i + series; ++j, ++n) s += sr[j];
                std::printf(" %.3f", s / n);
            }
            std::printf("\n");
        }
        if (lockstep) {
            int miss = 0, bad = 0;
            for (const auto& [q, h] : ehash) {
                auto it = lhash.find(q);
                if (it == lhash.end()) ++miss;
                else if (it->second != h) ++bad;
            }
            std::printf("lockstep: %zu committed positions, %d differ, %d without a reference row\n", ehash.size(), bad, miss);
            return bad == 0 && miss == 0 ? 0 : 1;
        }
        if (!ref) return 0;
        int diff_tok = -1, diff_lg = 0, missing = 0;
        for (int i = 0; i < ng; ++i)
            if (gen[i] != rseq[P + i]) { diff_tok = P + i; break; }
        for (int q = 0; q < P + ng - 1 && mode != "while"; ++q) {
            auto it = ehash.find(q);
            if (it == ehash.end()) { ++missing; continue; }
            if (it->second != rhash[q]) {
                if (diff_lg < 10) std::printf("  position %d: logits differ\n", q);
                ++diff_lg;
            }
        }
        std::printf("tokens %s the reference%s; %d positions with differing logits, %d not committed\n",
                    diff_tok < 0 ? "EQUAL to" : "DIFFER from",
                    diff_tok < 0 ? "" : (" from position " + std::to_string(diff_tok)).c_str(), diff_lg, missing);
        return diff_tok < 0 && diff_lg == 0 && missing == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
