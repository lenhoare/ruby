// ruby-engine: the device-side decode engine (src/engine.cpp) against plain greedy step() decoding, bit for bit: every
// committed position's logits (prefill and accepted rounds) must be byte-identical and the generated tokens equal.
//
// Usage: ruby-engine model.gguf (-p text | --tokens-file f) [-n 64] [--window 3] [--profile file] [--expert-gib G]
//                    [--no-ref] [--lockstep] [--mode eager|graph|while] [--spin]
// --lockstep (eager): the engine's expert dispatch is dynamic (the policy streams and swaps experts, so which ones the
// CPU computes changes with history); instead of step() decoding the reference replays every round with verify(),
// running on the CPU exactly the experts the engine did, and every committed row must be byte-identical.
#include <algorithm>
#include <chrono>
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
        auto t0 = clk::now();
        E.prefill(toks);
        const double t_pre = since(t0);
        // RUBY_XBENCH=n1,n2,...[:reps]: after the prefill, time extends of n tokens (the file's next tokens), each from
        // the same restored state (a snapshot of the session: the server's cached-turn case), then exit
        if (const char* xb = std::getenv("RUBY_XBENCH")) {
            std::string spec = xb;
            int reps = 3;
            if (auto c = spec.find(':'); c != std::string::npos) { reps = std::atoi(spec.c_str() + c + 1); spec.resize(c); }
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
