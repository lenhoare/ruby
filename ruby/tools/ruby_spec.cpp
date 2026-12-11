// ruby-spec: greedy speculative decoding with the MTP head and a W-token verify window (deferred-commit rollback),
// checked bit for bit against plain greedy step() decoding: every accepted position's logits must be byte-identical
// and the token streams equal.
//   reference: step() over the prompt, then greedy step() for n tokens; logits hashed per position
//   spec:      step() over the prompt (the MTP head catching up after each), then rounds: verify [c, d1 .. d_{W-1}],
//              accept the drafts that match the trunk's argmax, commit, MTP catch-up on the accepted positions, then
//              chained MTP drafts
//
// Usage: ruby-spec model.gguf (-p text | --tokens-file f) [-n 64] [--window 3] [--profile file] [--expert-gib G]
//                  [--numerics llama|native]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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
    std::string model, prompt, tokens_file, profile;
    int n_gen = 64, W = 3;
    double expert_gib = -1;
    ruby::Numerics num = ruby::Numerics::Llama;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "-p") prompt = next();
        else if (a == "--tokens-file") tokens_file = next();
        else if (a == "-n") n_gen = std::atoi(next().c_str());
        else if (a == "--window") W = std::atoi(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--expert-gib") expert_gib = std::atof(next().c_str());
        else if (a == "--numerics") num = next() == "native" ? ruby::Numerics::Native : ruby::Numerics::Llama;
        else if (model.empty()) model = a;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || (prompt.empty() && tokens_file.empty()) || W < 1 || W > 8) {
        std::fprintf(stderr, "usage: ruby-spec model.gguf (-p text | --tokens-file f) [-n 64] [--window 3]\n");
        return 2;
    }
    try {
        ruby::ModelOptions mo;
        mo.path = model;
        mo.expert_profile = profile;
        mo.expert_gib = expert_gib;
        ruby::Model m(mo);
        std::vector<int32_t> toks;
        if (!tokens_file.empty()) {
            std::ifstream f(tokens_file);
            std::string all((std::istreambuf_iterator<char>(f)), {});
            for (char& ch : all) if (ch == ',') ch = ' ';
            std::istringstream is(all);
            long long v;
            while (is >> v) toks.push_back((int32_t) v);
        } else {
            ruby::Tokenizer tk(model);
            toks = tk.encode(prompt, true);
        }
        const int P = (int) toks.size(), ctx = P + n_gen + 16;

        // ---- reference: plain greedy step()
        std::vector<int32_t> ref = toks;
        std::vector<uint64_t> ref_hash;   // ref_hash[q]: logits after the token at q
        auto t0 = clk::now();
        {
            ruby::Forward F(m, num, ctx, 6);
            for (int q = 0; q < P + n_gen - 1; ++q) {
                F.step(ref[q]);
                const auto lg = F.logits_host();
                ref_hash.push_back(fnv(lg));
                if (q + 1 >= (int) ref.size()) ref.push_back(argmax(lg));
            }
        }
        const double t_ref = since(t0);

        // ---- speculative
        ruby::Forward F(m, num, ctx, 6);
        std::vector<int32_t> out = toks;
        int mism = 0, rounds = 0, accepted_total = 0;
        std::vector<int> hist(W + 1, 0);
        t0 = clk::now();
        // prompt: step() each token; the MTP head catches up on (token q+1, h_q) at q+1, and (token 0, h = 0) at 0
        F.mtp(out[0], 0, nullptr);
        std::vector<float> lg;
        for (int q = 0; q < P; ++q) {
            F.step(out[q]);
            lg = F.logits_host();
            if (fnv(lg) != ref_hash[q]) { ++mism; std::printf("prompt pos %d: logits differ from the reference\n", q); }
            if (q + 1 < P) F.mtp(out[q + 1], q + 1, F.h_last());
        }
        int c = argmax(lg);   // the token at position P
        out.push_back(c);
        // drafts for the first window: MTP on (c, h_{P-1}) at P, then chained on its own residual
        std::vector<int32_t> win(W);
        auto draft = [&](int pos_c, const float* h) {
            win[0] = out[pos_c];
            F.mtp(win[0], pos_c, h);
            for (int t = 1; t < W; ++t) {
                win[t] = argmax(F.mtp_logits_host());
                if (t + 1 < W) F.mtp(win[t], pos_c + t, F.mtp_h());
            }
        };
        draft(P, F.h_last());
        const double t_prefill = since(t0);
        t0 = clk::now();
        while ((int) out.size() < P + n_gen) {
            const int p0 = F.pos();   // == position of win[0]
            F.verify(win.data(), W);
            int a = 1;
            std::vector<std::vector<float>> L(W);
            L[0] = F.window_logits_host(0);
            while (a < W && argmax(L[a - 1]) == win[a]) { L[a] = F.window_logits_host(a); ++a; }
            for (int t = 0; t < a; ++t)
                if (p0 + t < (int) ref_hash.size() && fnv(L[t]) != ref_hash[p0 + t]) {
                    ++mism;
                    std::printf("pos %d (round %d, window token %d): logits differ from the reference\n", p0 + t, rounds, t);
                }
            F.commit(a);
            ++rounds;
            accepted_total += a;
            ++hist[a];
            for (int t = 1; t < a; ++t) out.push_back(win[t]);
            const int nc = argmax(L[a - 1]);   // the token after the accepted ones
            out.push_back(nc);
            // MTP catch-up: (token p0+r, h_{p0+r-1}) for r = 1..a; the last one (the new token) starts the drafts
            for (int r = 1; r < a; ++r) F.mtp(out[p0 + r], p0 + r, F.h_window(r - 1));
            draft(p0 + a, F.h_window(a - 1));
        }
        const double t_spec = since(t0);
        out.resize(P + n_gen);
        int first_diff = -1;
        for (int q = 0; q < P + n_gen; ++q)
            if (out[q] != ref[q]) { first_diff = q; break; }
        std::printf("window %d: %d rounds, %d tokens, %.3f tokens/round; accepted per round:", W, rounds, accepted_total,
                    (double) accepted_total / rounds);
        for (int a = 1; a <= W; ++a) std::printf(" %d:%d", a, hist[a]);
        std::printf("\nreference %.1f s (%d steps), spec prefill %.1f s + %.1f s (reference kernels, no speed meaning)\n",
                    t_ref, P + n_gen - 1, t_prefill, t_spec);
        std::printf("tokens %s the reference%s; %d positions with differing logits\n",
                    first_diff < 0 ? "EQUAL to" : "DIFFER from",
                    first_diff < 0 ? "" : (" from position " + std::to_string(first_diff)).c_str(), mism);
        return first_diff < 0 && mism == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
