// ruby-session: checks of the engine's session API (M4a).
//  1. chunked extend == one prefill, bit for bit: extend(p[0:k]) then extend(p[k:]) (k a multiple of the window)
//     against prefill(p): every committed logits row and the next window's drafts (the MTP's h_prev hand-over)
//  2. snapshot exactness: after a generated turn, save; extend(turn 2) -> rows L1; load; extend(turn 2) -> L2:
//     bit-identical (with and without the KV rows in the snapshot)
//  3. continuation after a generation vs the same history prefilled fresh: per-position logits (not bit-exact: the
//     decode ran some experts on the CPU, prefill the static placement), the next tokens, and tokens/round of each
//     turn (a wrong h_prev after a generation would lower turn 2's)
// Usage: ruby-session model.gguf [--profile f] [-n 96]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

#include <cuda_runtime.h>

#include "../src/engine.hpp"
#include "../src/model.hpp"
#include "../src/tokenizer.hpp"

namespace {
double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (double) (a[i] - b[i]) * (a[i] - b[i]); den += (double) b[i] * b[i]; }
    return std::sqrt(num / std::max(den, 1e-30));
}
int argmax(const std::vector<float>& v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }
using Rows = std::map<int, std::vector<float>>;
}  // namespace

int main(int argc, char** argv) {
    std::string model, profile = "D:/models/qw4-strata/expert-profile-40x256.bin";
    int n = 96;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (a == "-n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else model = a;
    }
    try {
        ruby::ModelOptions mo;
        mo.path = model;
        mo.expert_profile = profile;
        mo.ctx = 4096;
        mo.verbose = false;
        ruby::Model m(mo);
        ruby::Tokenizer tk(model);
        const int nv = m.hp().n_vocab;
        ruby::EngineOptions eo;
        eo.max_ctx = 4096;
        for (int32_t t = 0; t < tk.n_vocab() && eo.stop_tokens.size() < 8; ++t)
            if (tk.is_eog(t)) eo.stop_tokens.push_back(t);
        ruby::Engine E(m, eo);
        E.set_spin(true);
        Rows rows;
        E.on_logits = [&](int pos, const float* dev) {
            auto& v = rows[pos];
            v.resize(nv);
            cudaMemcpy(v.data(), dev, (size_t) nv * 4, cudaMemcpyDeviceToHost);
        };
        auto extend = [&](const std::vector<int32_t>& t) { rows.clear(); E.extend(t); return rows; };
        int windows = 0;
        auto gen = [&](int k, double& tpr) {   // greedy WHILE generation; tokens per decode window
            const auto cb = E.on_logits;
            E.on_logits = nullptr;
            E.generate(k);
            E.on_logits = cb;
            const int w = (int) E.residency_series().size();
            const auto g = E.generated();
            tpr = (double) (g.size() - 1) / std::max(1, w - windows);   // the first token came from the extend
            windows = w;
            return g;
        };
        int bad = 0;
        const auto p1 = tk.encode(tk.chat_prompt({{"user", "Write a C function that reverses a singly linked list, "
                                                           "and explain each step of the loop in two sentences."}}) +
                                      "<think>\n\n</think>\n\n", true);
        // 0. prefill as a graph (no host callback: middle passes in the WHILE graph, no head) vs eager passes with
        // the head on every pass (a host callback forces that): the whole state afterwards, bit for bit
        {
            std::vector<int32_t> lp;
            for (int r = 0; r < 12; ++r) lp.insert(lp.end(), p1.begin(), p1.end());
            E.reset_session();
            extend(lp);   // on_logits set: eager
            ruby::Snapshot se;
            E.save(se);
            const auto we = E.window();
            const auto cb = E.on_logits;
            E.on_logits = nullptr;
            E.reset_session();
            const auto t0 = std::chrono::steady_clock::now();
            E.extend(lp);
            const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ruby::Snapshot sg;
            E.save(sg);
            const auto wg = E.window();
            E.on_logits = cb;
            const bool same = se.data == sg.data && se.history == sg.history && we == wg;
            std::printf("0. prefill %zu tokens, graph vs eager: state %s, window %s (graph %.2f s, %.0f tok/s)\n", lp.size(),
                        se.data == sg.data ? "bit-identical" : "DIFFERS", we == wg ? "identical" : "DIFFERS", tg,
                        lp.size() / tg);
            bad += !same;
        }
        // 1. chunked extend vs one prefill
        {
            E.reset_session();
            const Rows full = extend(p1);
            const auto wfull = E.window();
            const int k = (int) p1.size() / 2 / 3 * 3;
            E.reset_session();
            Rows split = extend(std::vector<int32_t>(p1.begin(), p1.begin() + k));
            const Rows b = extend(std::vector<int32_t>(p1.begin() + k, p1.end()));
            split.insert(b.begin(), b.end());
            const auto wsplit = E.window();
            int diff = 0;
            for (const auto& [q, v] : full) diff += !split.count(q) || split[q] != v;
            std::printf("1. extend(%d) + extend(%zu) vs prefill(%zu): %d of %zu rows differ; drafts %s\n", k, p1.size() - k,
                        p1.size(), diff, full.size(), wfull == wsplit ? "identical" : "DIFFER");
            bad += diff != 0 || wfull != wsplit;
        }
        // turn 1, generated
        E.reset_session();
        extend(p1);
        double tpr1, tpr2, tpr2f;
        const auto g1 = gen(n, tpr1);
        const int pos1 = E.pos();
        std::vector<int32_t> c2 = {g1.back()};
        {
            const auto r = tk.encode("<|im_end|>\n<|im_start|>user\nNow make it recursive, and compare the two versions."
                                     "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
            c2.insert(c2.end(), r.begin(), r.end());
        }
        std::printf("turn 1: prompt %zu, generated %zu (%.2f tok/window), pos %d\n", p1.size(), g1.size(), tpr1, pos1);
        // 2. snapshots
        for (int kv = 1; kv >= 0; --kv) {
            ruby::Snapshot s;
            s.kv = kv != 0;
            E.save(s);
            const Rows a = extend(c2);
            E.load(s);
            const Rows b = extend(c2);
            const bool same = a == b && !a.empty();
            std::printf("2. snapshot%s (%.1f MiB): extend after load %s (%zu rows)\n", kv ? "" : " without KV",
                        s.bytes() / 1048576.0, same ? "bit-identical" : "DIFFERS", a.size());
            bad += !same;
            E.load(s);
        }
        // 2b. a stop request while a long input is read in (Ctrl-C in ruby-cli), then the undo snapshot: the turn
        // afterwards must equal one that was never interrupted
        {
            ruby::Snapshot undo;
            undo.kv = false;
            E.save(undo);
            const Rows ref = extend(c2);
            E.load(undo);
            std::vector<int32_t> lng;
            for (int r = 0; r < 40; ++r) lng.insert(lng.end(), c2.begin() + 1, c2.end());
            lng.insert(lng.begin(), c2[0]);
            std::thread stopper([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); E.request_stop(); });
            const int before = E.pos();
            rows.clear();
            const bool done = E.extend(lng);
            stopper.join();
            const int reached = E.pos();
            E.load(undo);
            const Rows again = extend(c2);
            const bool ok = !done && reached > before && again == ref;
            std::printf("2b. stop during a %zu-token input: %s at pos %d (from %d); after the undo the turn is %s\n", lng.size(),
                        done ? "NOT stopped" : "stopped", reached, before, again == ref ? "bit-identical" : "DIFFERENT");
            bad += !ok;
            E.load(undo);
        }
        // 3. continuation vs fresh
        const Rows cont = extend(c2);
        const auto g2 = gen(n, tpr2);
        const auto hist = E.history();
        std::vector<int32_t> h12(hist.begin(), hist.begin() + pos1);
        h12.insert(h12.end(), c2.begin(), c2.end());
        E.reset_session();
        const Rows fresh = extend(h12);
        std::printf("3. continuation vs fresh prefill, logits rel per turn-2 position:");
        double worst = 0;
        int am = 0;
        for (const auto& [q, v] : cont) {
            auto it = fresh.find(q);
            if (it == fresh.end()) { std::printf(" [%d missing]", q); ++bad; continue; }
            const double r = rel(v, it->second);
            worst = std::max(worst, r);
            am += argmax(v) != argmax(it->second);
            std::printf(" %.0e", r);
        }
        std::printf("\n   worst %.2e, argmax differs at %d of %zu\n", worst, am, cont.size());
        // the turn-1 rows, prefill vs fresh prefill of the same tokens: identical by construction (the calibration
        // of 'fresh': the rows of turn 1's generated tokens are where the two differ)
        const auto g2f = gen(n, tpr2f);
        int same_tok = 0;
        while (same_tok < (int) std::min(g2.size(), g2f.size()) && g2[same_tok] == g2f[same_tok]) ++same_tok;
        std::printf("   turn 2 tokens: continued vs fresh agree for the first %d of %zu\n", same_tok, g2.size());
        std::printf("   tokens/window: turn 1 %.2f, turn 2 continued %.2f, turn 2 fresh %.2f\n", tpr1, tpr2, tpr2f);
        // 4. calibration, no session involved: turn 1's decoded rows (eager rounds) vs the same tokens prefilled
        {
            E.reset_session();
            extend(p1);
            Rows dec;
            E.on_logits = [&](int pos, const float* dev) {
                auto& v = dec[pos];
                v.resize(nv);
                cudaMemcpy(v.data(), dev, (size_t) nv * 4, cudaMemcpyDeviceToHost);
            };
            while ((int) E.generated().size() < n && !E.stopped()) E.round();
            const auto g = E.generated();
            std::vector<int32_t> all = p1;
            all.insert(all.end(), g.begin(), g.end() - 1);
            E.reset_session();
            rows.clear();
            E.on_logits = [&](int pos, const float* dev) {
                auto& v = rows[pos];
                v.resize(nv);
                cudaMemcpy(v.data(), dev, (size_t) nv * 4, cudaMemcpyDeviceToHost);
            };
            E.extend(all);
            const Rows pre = rows;
            double s = 0, w = 0;
            int c = 0, amd = 0;
            for (const auto& [q, v] : dec) {
                if (q < (int) p1.size()) continue;
                auto it = pre.find(q);
                if (it == pre.end()) continue;
                const double r = rel(v, it->second);
                s += r;
                w = std::max(w, r);
                ++c;
                amd += argmax(v) != argmax(it->second);
            }
            std::printf("4. calibration (one turn, decoded vs prefilled rows): mean rel %.2e, worst %.2e, argmax differs %d of %d\n",
                        s / std::max(c, 1), w, amd, c);
        }
        std::printf("%s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
