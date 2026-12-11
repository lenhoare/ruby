// ruby-greedy: ruby's chained reference forward pass against a ruby-oracle dump (llama.cpp, greedy, one token a batch).
//   forced (default): feed the dump's token stream; at every position ruby's argmax must equal llama.cpp's, except at
//                     near-ties (llama.cpp's top-2 gap <= --tie, default 1e-2), which are counted and listed.
//   --free:           feed the prompt, then ruby's own argmax; the text must equal llama.cpp's greedy text until the
//                     first divergence, and there llama.cpp's top-2 gap must be <= --tie, otherwise it is a bug.
// At the dumped positions it also compares the logits and each layer's router top-k (set) with llama.cpp's.
//
// Usage: ruby-greedy model.gguf dump_dir [--free] [--numerics llama|native] [--tie 0.01] [--profile file]
//                    [--expert-gib G] [--max N] [--csv file]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../src/forward.hpp"
#include "../src/model.hpp"
#include "../src/oracle_dump.hpp"

namespace {
struct Row { int pos, token, prompt, argmax, top1, top2; float l1, l2, gap; };
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: ruby-greedy model.gguf dump_dir [--free] [--numerics llama|native] [--tie 0.01] "
                             "[--profile file] [--expert-gib G] [--max N] [--csv file]\n");
        return 2;
    }
    bool free_run = false;
    ruby::Numerics num = ruby::Numerics::Llama;
    double tie = 1e-2, expert_gib = -1;
    int max_n = 1 << 30, cpu_threads = 6;
    bool cpu_all = false;
    std::string profile = "D:/models/qw4-strata/expert-profile-40x256.bin", csv;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--free") free_run = true;
        else if (a == "--numerics") {
            const std::string v = next();
            num = v == "native" ? ruby::Numerics::Native : v == "float" ? ruby::Numerics::Float : ruby::Numerics::Llama;
        }
        else if (a == "--tie") tie = std::atof(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--expert-gib") expert_gib = std::atof(next().c_str());
        else if (a == "--max") max_n = std::atoi(next().c_str());
        else if (a == "--csv") csv = next();
        else if (a == "--cpu") cpu_threads = std::atoi(next().c_str());   // 0: stage misses to the GPU
        else if (a == "--cpu-all") cpu_all = true;
    }
    try {
        const std::string dir = argv[2];
        std::vector<Row> R;
        {
            std::ifstream tf(dir + "/tokens.tsv");
            if (!tf) throw std::runtime_error("cannot read " + dir + "/tokens.tsv");
            std::string line;
            std::getline(tf, line);
            while (std::getline(tf, line)) {
                std::istringstream is(line);
                Row r;
                is >> r.pos >> r.token >> r.prompt >> r.argmax >> r.top1 >> r.l1 >> r.top2 >> r.l2 >> r.gap;
                R.push_back(r);
            }
        }
        std::printf("reading %s/dump.bin ...\n", dir.c_str());
        ruby::OracleDump D(dir + "/dump.bin");
        ruby::ModelOptions mo;
        mo.path = argv[1];
        mo.expert_profile = profile;
        mo.expert_gib = expert_gib;
        ruby::Model m(mo);
        const ruby::HParams& hp = m.hp();
        const int n = std::min<int>((int) R.size(), max_n);
        ruby::Forward F(m, num, n + 8, cpu_threads);
        F.cpu_all = cpu_all;
        std::FILE* cf = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w");
        if (cf) std::fprintf(cf, "pos,token,ruby_top1,ruby_l1,ruby_top2,ruby_l2,llama_top1,llama_l1,llama_top2,llama_gap,logit_rel\n");

        // --probe P: compare every probed intermediate with the dump at position P, print the first 60
        int probe_pos = -1;
        for (int i = 3; i < argc; ++i) if (!std::strcmp(argv[i], "--probe") && i + 1 < argc) probe_pos = std::atoi(argv[i + 1]);
        int cur = 0;
        if (probe_pos >= 0)
            F.probe = [&](const std::string& name, int occ, const float* d, int64_t cnt) {
                if (cur != probe_pos) return;
                const int o = occ < 0 ? D.count(cur, name) - 1 : occ;
                const ruby::DumpRec* r = o >= 0 ? D.find(cur, name, o) : nullptr;
                if (!r) return;
                std::vector<float> h(cnt);
                cudaMemcpy(h.data(), d, cnt * 4, cudaMemcpyDeviceToHost);
                double d2 = 0, r2 = 0;
                for (int64_t i = 0; i < std::min<int64_t>(cnt, r->n()); ++i) {
                    d2 += ((double) h[i] - r->f()[i]) * ((double) h[i] - r->f()[i]);
                    r2 += (double) r->f()[i] * r->f()[i];
                }
                std::printf("  probe p%d %-22s occ %d  n %lld/%lld  rel %.2e\n", cur, name.c_str(), o, (long long) cnt,
                            (long long) r->n(), std::sqrt(d2 / std::max(r2, 1e-30)));
            };
        int n_prompt = 0;
        while (n_prompt < n && R[n_prompt].prompt) ++n_prompt;
        if (free_run && n_prompt == n) throw std::runtime_error("--free needs a dump with generated tokens (oracle -n > 0)");
        int checked = 0, ties = 0, bad = 0, first_div = -1, topk_n = 0, topk_bad = 0;
        double lsum = 0, lworst = 0;
        int ln = 0;
        std::vector<std::string> notes;
        int32_t next_tok = R[0].token;
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t staged = 0, experts = 0, on_cpu = 0;
        double cpu_ms = 0;
        for (int p = 0; p < n; ++p) {
            // the token fed at p: the dump's (forced, or prompt), else ruby's previous argmax
            if (free_run && first_div >= 0) break;   // past the first divergence the two texts differ
            cur = p;
            F.step(free_run && p >= n_prompt ? next_tok : R[p].token);
            staged += F.last_stats().staged;
            on_cpu += F.last_stats().cpu;
            cpu_ms += F.last_stats().cpu_ms;
            experts += F.last_stats().experts;
            const auto t = F.top2();
            next_tok = t.id1;
            // logits and router at the dumped positions
            double rel = -1;
            if (const ruby::DumpRec* lr = D.find(p, "logits")) {
                const std::vector<float> lh = F.logits_host();
                double d2 = 0, r2 = 0;
                for (int64_t i = 0; i < lr->n(); ++i) {
                    const double d = (double) lh[i] - lr->f()[i];
                    d2 += d * d;
                    r2 += (double) lr->f()[i] * lr->f()[i];
                }
                rel = std::sqrt(d2 / r2);
                lsum += rel;
                lworst = std::max(lworst, rel);
                ++ln;
                for (int il = 0; il < hp.n_layer; ++il)
                    if (const ruby::DumpRec* tk = D.find(p, "ffn_moe_topk-" + std::to_string(il))) {
                        std::vector<int> a(tk->i(), tk->i() + hp.n_expert_used), b = F.last_choice()[il];
                        std::sort(a.begin(), a.end());
                        std::sort(b.begin(), b.end());
                        ++topk_n;
                        if (a != b) ++topk_bad;
                    }
            }
            if (cf) std::fprintf(cf, "%d,%d,%d,%.6f,%d,%.6f,%d,%.6f,%d,%.6f,%.3e\n", p, R[p].token, t.id1, t.l1, t.id2, t.l2,
                                 R[p].top1, R[p].l1, R[p].top2, R[p].gap, rel);
            // the prediction made at p is for p+1; only positions whose next token matters are judged
            if (p + 1 >= n_prompt || !free_run) {
                ++checked;
                if (t.id1 != R[p].argmax) {
                    const bool near = R[p].gap <= tie;
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "  pos %d: ruby %d (%.4f) vs llama.cpp %d; llama.cpp's top-2 %d/%d gap %.4f, ruby's gap %.4f -> %s",
                                  p, t.id1, t.l1, R[p].argmax, R[p].top1, R[p].top2, R[p].gap, t.l1 - t.l2,
                                  near ? "near-tie" : "REAL DIFFERENCE");
                    notes.push_back(buf);
                    (near ? ties : bad) += 1;
                    if (free_run && p + 1 >= n_prompt && first_div < 0) first_div = p;
                }
            }
            if (p % 16 == 0 || p == n - 1) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("\rpos %d/%d  %.2f s/token", p + 1, n, s / (p + 1));
                std::fflush(stdout);
            }
        }
        if (cf) std::fclose(cf);
        std::printf("\n\n%s run, numerics %s, %d positions (%d prompt)\n", free_run ? "free greedy" : "forced",
                    num == ruby::Numerics::Llama ? "llama" : num == ruby::Numerics::Native ? "native" : "float", n, n_prompt);
        for (const auto& s : notes) std::printf("%s\n", s.c_str());
        std::printf("argmax judged at %d positions: %d near-ties (gap <= %.3g), %d real differences\n", checked, ties, tie, bad);
        if (free_run) {
            if (first_div < 0) std::printf("free greedy: identical to llama.cpp for all %d generated tokens\n", n - n_prompt);
            else std::printf("free greedy: identical for %d generated tokens, first divergence at pos %d\n",
                             first_div + 1 - n_prompt, first_div);
        }
        std::printf("logits at %d dumped positions: mean rel %.2e, worst %.2e\n", ln, ln ? lsum / ln : 0.0, lworst);
        std::printf("router top-%d set differs in %d of %d (layer, position) at the dumped positions\n", hp.n_expert_used,
                    topk_bad, topk_n);
        std::printf("experts: %llu routed, %llu on the CPU path (%.2f ms a token, %.1f us an expert, %d threads), %llu "
                    "staged from host\n", (unsigned long long) experts, (unsigned long long) on_cpu, cpu_ms / std::max(n, 1),
                    on_cpu ? 1000.0 * cpu_ms / on_cpu : 0.0, cpu_threads, (unsigned long long) staged);
        return bad ? 3 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-greedy: %s\n", e.what());
        return 1;
    }
}
