// ruby-study: the chained acceptance rules on one forced token stream (an oracle dump's tokens.tsv). Everything is
// computed in-process, position by position; only summaries are kept.
//   Rule 2 (noise floor): ruby vs llama.cpp must sit inside the spread of ruby vs ruby-nudged, over several random
//          nudges of the embedding (each element x (1 + eps u), u uniform in [-1, 1], a seed each).
//   Rule 3 (quality): KL(float || test) against ruby's float-activation reference (fp32 activations and KV cache, the
//          same quantized weights), reference first as llama.cpp's --kl-divergence: mean, 99th percentile, top-1
//          agreement. The reference forward pass runs side by side with the others. Its adaptive top-k + tail summary
//          (kl_ref.hpp) is the one file written: ruby-oracle --kl-ref computes llama.cpp's KL against it in-process.
//
// Usage: ruby-study model.gguf dump_dir --ref ref.bin [--make-ref] [--llama-kl kl.txt] [--nudges 5] [--eps 1e-6]
//                   [--topk 1000] [--tail-max 1e-6] [--max N] [--profile file] [--expert-gib G]
//   --make-ref: run the float reference only and write ref.bin (then: ruby-oracle ... --kl-ref ref.bin)
//   otherwise:  the full study; ref.bin, if present, is checked against the reference computed now; --llama-kl
//               (ruby-oracle's kl.txt) adds llama.cpp's KL and the rule-3 verdict.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../src/forward.hpp"
#include "../src/kl_ref.hpp"
#include "../src/model.hpp"
#include "../src/oracle_dump.hpp"

namespace {

namespace kr = ruby::klref;

double rel(const float* a, const float* b, int64_t n) {
    double d2 = 0, r2 = 0;
    for (int64_t i = 0; i < n; ++i) { const double d = (double) a[i] - b[i]; d2 += d * d; r2 += (double) b[i] * b[i]; }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

// exact KL(ref || test) over the whole vocabulary, from both full logit vectors
double kl_full(const float* ref, const float* test, int64_t n) {
    const double lr = kr::logsumexp(ref, n), lt = kr::logsumexp(test, n);
    double k = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double a = (double) ref[i] - lr;
        if (a < -80) continue;
        k += std::exp(a) * (a - ((double) test[i] - lt));
    }
    return std::max(k, 0.0);
}

bool same_set(std::vector<int> a, std::vector<int> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

// a pair's distance: argmax differences (all positions), logits rel and router set differences (dumped positions)
struct Dist {
    int arg = 0, route_diff = 0, route_n = 0, lrel_n = 0;
    double lrel = 0;
    double route() const { return route_n ? (double) route_diff / route_n : 0; }
    double logit() const { return lrel_n ? lrel / lrel_n : 0; }
};

std::map<std::string, std::string> read_kv(const std::string& path) {
    std::map<std::string, std::string> m;
    std::ifstream f(path);
    std::string k, v;
    while (f >> k >> v) m[k] = v;
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: ruby-study model.gguf dump_dir --ref ref.bin [--make-ref] [--llama-kl kl.txt] "
                             "[--nudges 5] [--eps 1e-6] [--topk 1000] [--tail-max 1e-6] [--max N] [--profile file] [--expert-gib G]\n");
        return 2;
    }
    int nudges = 5, max_n = 1 << 30, K = 1000;
    double tail_max = 1e-4;
    int score_from = 0;   // KL is scored from this position on (the generated part; llama.cpp scores a window's 2nd half)
    double eps = 1e-6, expert_gib = -1;
    bool make_ref = false;
    std::string profile = "D:/models/qw4-strata/expert-profile-40x256.bin", ref_path, llama_kl, kl_out;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--nudges") nudges = std::atoi(next().c_str());
        else if (a == "--eps") eps = std::atof(next().c_str());
        else if (a == "--topk") K = std::atoi(next().c_str());   // the least kept a position
        else if (a == "--tail-max") tail_max = std::atof(next().c_str());   // the most probability left in the tail
        else if (a == "--max") max_n = std::atoi(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--expert-gib") expert_gib = std::atof(next().c_str());
        else if (a == "--ref") ref_path = next();
        else if (a == "--make-ref") make_ref = true;
        else if (a == "--llama-kl") llama_kl = next();
        else if (a == "--kl-out") kl_out = next();   // per-position KL of ruby and the nudges (pooling streams)
        else if (a == "--score-from") score_from = std::atoi(next().c_str());
    }
    if (ref_path.empty()) { std::fprintf(stderr, "ruby-study: --ref is required\n"); return 2; }
    try {
        const std::string dir = argv[2];
        std::vector<int32_t> toks;
        std::vector<int> llama_arg;
        {
            std::ifstream tf(dir + "/tokens.tsv");
            if (!tf) throw std::runtime_error("cannot read " + dir + "/tokens.tsv");
            std::string line;
            std::getline(tf, line);
            while (std::getline(tf, line)) {
                std::istringstream is(line);
                int p, t, pr, am;
                is >> p >> t >> pr >> am;
                toks.push_back(t);
                llama_arg.push_back(am);
            }
        }
        ruby::ModelOptions mo;
        mo.path = argv[1];
        mo.expert_profile = profile;
        mo.expert_gib = expert_gib;
        ruby::Model m(mo);
        const ruby::HParams& hp = m.hp();
        const int n = std::min<int>((int) toks.size(), max_n);
        const int64_t V = hp.n_vocab;
        const int nl = hp.n_layer, kx = hp.n_expert_used;

        // a position's reference entry; before score_from an empty one (not scored: ruby-oracle skips it too)
        auto ref_at = [&](const float* logits, int p) {
            if (p >= score_from) return kr::make(logits, V, K, tail_max, toks[p]);
            kr::Pos e;
            e.token = toks[p];
            e.argmax = -1;
            return e;
        };

        if (make_ref) {   // the float reference alone, written as its top-k summary
            ruby::Forward F(m, ruby::Numerics::Float, n + 8);
            kr::Writer w(ref_path, K, V, tail_max);
            for (int p = 0; p < n; ++p) {
                F.step(toks[p]);
                w.add(ref_at(F.logits_host().data(), p));
                if (p % 32 == 0 || p == n - 1) { std::printf("\rfloat reference pos %d/%d", p + 1, n); std::fflush(stdout); }
            }
            std::printf("\nwrote %s (%d positions, scored from %d, k >= %d, tail <= %.0e)\n", ref_path.c_str(), n,
                        score_from, K, tail_max);
            return 0;
        }

        ruby::OracleDump D(dir + "/dump.bin");
        std::vector<kr::Pos> ref_file;
        {
            std::ifstream probe(ref_path, std::ios::binary);
            if (probe) ref_file = kr::read(ref_path);
        }
        // side by side: the float reference, ruby, and the nudged rubies
        ruby::Forward Fref(m, ruby::Numerics::Float, n + 8), Fb(m, ruby::Numerics::Llama, n + 8);
        std::vector<std::unique_ptr<ruby::Forward>> Fn;
        for (int k = 0; k < nudges; ++k) {
            Fn.push_back(std::make_unique<ruby::Forward>(m, ruby::Numerics::Llama, n + 8));
            Fn.back()->noise_eps = (float) eps;
            Fn.back()->noise_seed = (uint32_t) (k + 1);
        }
        kr::Summary kl_ruby, kl_ruby_full;
        std::vector<kr::Summary> kl_n(nudges);
        Dist rl;                         // ruby vs llama.cpp
        std::vector<Dist> nd(nudges);    // nudged ruby vs ruby
        double est_err = 0, ref_file_err = 0, est_full = 0, est_est = 0, est_tail = 0, est_qtail = 0;
        int est_at = -1;
        int dumped = 0;
        for (int p = 0; p < n; ++p) {
            Fref.step(toks[p]);
            Fb.step(toks[p]);
            const std::vector<float> lr = Fref.logits_host(), lb = Fb.logits_host();
            const bool scored = p >= score_from;
            const kr::Pos rp = ref_at(lr.data(), p);
            if (p < (int) ref_file.size()) {   // the file must be this reference
                if (ref_file[p].ids.size() != rp.ids.size()) ref_file_err = 1e9;
                for (size_t j = 0; j < rp.ids.size(); ++j)
                    ref_file_err = std::max(ref_file_err, j < ref_file[p].ids.size() && ref_file[p].ids[j] == rp.ids[j]
                                                              ? (double) std::fabs(ref_file[p].logp[j] - rp.logp[j]) : 1e9);
            }
            const double kb = scored ? kr::kl(rp, lb.data(), V) : 0, kbf = scored ? kl_full(lr.data(), lb.data(), V) : 0;
            const int ab = kr::argmax(lb.data(), V);
            if (scored) {
                kl_ruby.add(kb, ab == rp.argmax);
                kl_ruby_full.add(kbf, ab == rp.argmax);
            }
            if (scored && std::fabs(kbf - kb) > est_err) {
                est_err = std::fabs(kbf - kb);
                est_at = p; est_full = kbf; est_est = kb; est_tail = rp.tail;
                double qt = 0;
                const double lse = kr::logsumexp(lb.data(), V);
                for (int32_t id : rp.ids) qt += std::exp((double) lb[id] - lse);
                est_qtail = 1 - qt;
            }
            // ruby vs llama.cpp
            rl.arg += ab != llama_arg[p];
            const ruby::DumpRec* dl = D.find(p, "logits");
            if (dl) { rl.lrel += rel(lb.data(), dl->f(), V); ++rl.lrel_n; ++dumped; }
            for (int il = 0; il < nl; ++il)
                if (const ruby::DumpRec* tk = D.find(p, "ffn_moe_topk-" + std::to_string(il))) {
                    ++rl.route_n;
                    rl.route_diff += !same_set(std::vector<int>(tk->i(), tk->i() + kx), Fb.last_choice()[il]);
                }
            // the nudged rubies vs ruby, measured the same way
            for (int k = 0; k < nudges; ++k) {
                ruby::Forward& F = *Fn[k];
                F.step(toks[p]);
                const std::vector<float> ln = F.logits_host();
                const int an = kr::argmax(ln.data(), V);
                if (scored) kl_n[k].add(kr::kl(rp, ln.data(), V), an == rp.argmax);
                nd[k].arg += an != ab;
                if (dl) { nd[k].lrel += rel(ln.data(), lb.data(), V); ++nd[k].lrel_n; }
                for (int il = 0; il < nl; ++il)
                    if (D.find(p, "ffn_moe_topk-" + std::to_string(il))) {
                        ++nd[k].route_n;
                        nd[k].route_diff += !same_set(F.last_choice()[il], Fb.last_choice()[il]);
                    }
            }
            if (p % 16 == 0 || p == n - 1) { std::printf("\rpos %d/%d", p + 1, n); std::fflush(stdout); }
        }

        // ---- report
        auto spread = [&](auto get) {
            std::vector<double> v;
            for (int k = 0; k < nudges; ++k) v.push_back(get(k));
            std::sort(v.begin(), v.end());
            return std::vector<double>{v.front(), v[v.size() / 2], v.back()};
        };
        auto verdict = [](double x, const std::vector<double>& s) {
            return x < s[0] ? "below the spread" : x <= s[2] ? "inside" : "ABOVE the spread";
        };
        std::printf("\n\n%d positions, %d nudges of %.0e; logits and router compared at %d dumped positions\n", n, nudges,
                    eps, dumped);
        if (!ref_file.empty())
            std::printf(ref_file_err < 1e8
                            ? "reference file %s: matches the reference computed now (worst log-prob difference %.1e)\n"
                            : "reference file %s: DIFFERS from the reference computed now (top-token lists differ: remake it "
                              "with --make-ref; %.0e)\n",
                        ref_path.c_str(), ref_file_err);
        std::printf("\nRule 2: ruby vs llama.cpp against the noise floor (ruby vs nudged ruby: min / median / max)\n");
        {
            auto s = spread([&](int k) { return (double) nd[k].arg; });
            std::printf("  argmax differs        %10d        %6.0f / %6.0f / %6.0f   %s\n", rl.arg, s[0], s[1], s[2], verdict(rl.arg, s));
            s = spread([&](int k) { return nd[k].logit(); });
            std::printf("  logits mean rel       %10.3e   %.3e / %.3e / %.3e   %s\n", rl.logit(), s[0], s[1], s[2], verdict(rl.logit(), s));
            s = spread([&](int k) { return nd[k].route(); });
            std::printf("  router top-%d differs  %9.1f%%       %5.1f%% / %5.1f%% / %5.1f%%   %s\n", kx, 100 * rl.route(),
                        100 * s[0], 100 * s[1], 100 * s[2], verdict(rl.route(), s));
        }
        std::printf("\nRule 3: KL(float || test) over positions %d-%d, top-k (k >= %d, tail <= %.0e) + tail\n"
                    "  (ruby's exact full-vocabulary KL differs from the estimate by at most %.1e)\n",
                    score_from, n - 1, K, tail_max, est_err);
        std::printf("  (worst at pos %d: exact %.4e, estimate %.4e; reference tail mass %.3e, ruby's mass outside it %.3e)\n",
                    est_at, est_full, est_est, est_tail, est_qtail);
        std::printf("  %-26s %12s %12s %10s\n", "", "mean KL", "p99 KL", "top-1 =");
        double llama_mean = -1, llama_p99 = -1;
        if (!llama_kl.empty()) {
            auto kv = read_kv(llama_kl);
            if (!kv.count("mean")) throw std::runtime_error("cannot read " + llama_kl);
            llama_mean = std::atof(kv["mean"].c_str());
            llama_p99 = std::atof(kv["p99"].c_str());
            std::printf("  %-26s %12.4e %12.4e %9.2f%%   (%s positions)\n", "llama.cpp", llama_mean, llama_p99,
                        100 * std::atof(kv["top1"].c_str()), kv["positions"].c_str());
        }
        std::printf("  %-26s %12.4e %12.4e %9.2f%%\n", "ruby", kl_ruby.mean(), kl_ruby.p99(), 100 * kl_ruby.top1());
        if (!kl_out.empty()) {
            if (std::FILE* f = std::fopen(kl_out.c_str(), "w")) {
                kl_ruby.write(f, "ruby");
                for (size_t k = 0; k < kl_n.size(); ++k) kl_n[k].write(f, ("nudge" + std::to_string(k + 1)).c_str());
                std::fclose(f);
            }
        }
        std::printf("  %-26s %12.4e %12.4e %9.2f%%\n", "ruby (exact, full vocab)", kl_ruby_full.mean(), kl_ruby_full.p99(),
                    100 * kl_ruby_full.top1());
        for (int k = 0; k < nudges; ++k) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "ruby nudge %d", k + 1);
            std::printf("  %-26s %12.4e %12.4e %9.2f%%\n", nm, kl_n[k].mean(), kl_n[k].p99(), 100 * kl_n[k].top1());
        }
        if (llama_mean >= 0) {
            const auto sm = spread([&](int k) { return kl_n[k].mean(); });
            const auto sp = spread([&](int k) { return kl_n[k].p99(); });
            // rule 3: ruby is no worse when llama.cpp's KL sits inside or above ruby's own nudge spread
            const bool pm = llama_mean >= sm[0], pp = llama_p99 >= sp[0];
            std::printf("  llama.cpp against ruby's nudge spread: mean KL %s, p99 KL %s\n", verdict(llama_mean, sm),
                        verdict(llama_p99, sp));
            std::printf("  Rule 3: %s (mean %s, p99 %s)\n", pm && pp ? "PASS" : "FAIL", pm ? "pass" : "FAIL: ruby worse",
                        pp ? "pass" : "FAIL: ruby worse");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-study: %s\n", e.what());
        return 1;
    }
    return 0;
}
