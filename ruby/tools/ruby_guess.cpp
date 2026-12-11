// ruby-guess: can layer L's experts be guessed before layer L's router runs? Each guess applies layer L's router
// (its gate_inp, softmax, top-k) to an earlier activation:
//   prev-router  layer L-1's router input (hc_mixed-(L-1) #1): known a whole layer ahead
//   prev-out     layer L-1's output state (l_last-(L-1)) through layer L's FFN hyper-connection mixer: known at the
//                start of layer L, ahead by layer L's attention / GDN block
//   attn-in      layer L's attention input (hc_mixed-L #0): the same moment, no extra mixer
//   (exact       layer L's real router input, hc_mixed-L #1: a sanity check, should be 100%)
// against the real top-8. "Miss" experts are those outside VRAM under the static placement (the profile's hottest
// --slots (layer, expert) pairs), the ones a CPU / PCIe start would be for.
//
// Sources: --dump dir (an oracle dump with hc_mixed and l_last: llama.cpp's own tensors, teacher-forced), or
// --stream ids (ruby's forward pass, --numerics llama|float, on a token-id file; its own tensors).
//
// Usage: ruby-guess model.gguf profile.bin (--dump dir | --stream ids) [--slots 5644] [--numerics llama] [--max N]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../src/expert_policy.hpp"
#include "../src/forward.hpp"
#include "../src/model.hpp"
#include "../src/oracle_dump.hpp"
#include "../src/placement.hpp"

namespace {

std::vector<int> topk(const std::vector<float>& lg, int k) {
    std::vector<int> o(lg.size());
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return lg[a] > lg[b]; });   // softmax keeps the order
    o.resize(k);
    return o;
}

constexpr int kK[] = {8, 12, 16, 24};
constexpr int nK = 4;

struct Score {
    const char* name = "";
    long layers = 0, real = 0, miss = 0;
    long hit[nK] = {}, miss_hit[nK] = {}, miss_guessed[nK] = {}, miss_wasted[nK] = {};
    long exact_set = 0;   // all 8 right (top-8 guess)
    void add(const std::vector<int>& real8, const std::vector<int>& guess, const std::vector<char>& resident_row) {
        ++layers;
        real += (long) real8.size();
        auto in = [](const std::vector<int>& v, int n, int e) { return std::find(v.begin(), v.begin() + n, e) != v.begin() + n; };
        int top8 = 0;
        for (int e : real8) {
            const bool m = !resident_row[e];
            miss += m;
            for (int j = 0; j < nK; ++j)
                if (in(guess, kK[j], e)) { ++hit[j]; miss_hit[j] += m; if (j == 0) ++top8; }
        }
        exact_set += top8 == (int) real8.size();
        for (int j = 0; j < nK; ++j)
            for (int q = 0; q < kK[j]; ++q)
                if (!resident_row[guess[q]]) {
                    ++miss_guessed[j];
                    if (!in(real8, (int) real8.size(), guess[q])) ++miss_wasted[j];
                }
    }
    void print() const {
        std::printf("%-15s %6ld |", name, layers);
        for (int j = 0; j < nK; ++j) std::printf(" %5.1f%%", 100.0 * hit[j] / real);
        std::printf(" | %5.1f%% |", 100.0 * exact_set / layers);
        for (int j = 0; j < nK; ++j) std::printf(" %5.1f%%", miss ? 100.0 * miss_hit[j] / miss : 0.0);
        std::printf(" |");
        for (int j = 0; j < nK; ++j) std::printf(" %5.2f", (double) miss_wasted[j] / layers);
        std::printf("\n");
    }
};

void header(long miss, long real) {
    std::printf("\nguess           layers | real top-8 found in guess top-K     | all 8  | miss experts found in top-K       | "
                "wasted miss guesses a layer\n");
    std::printf("%-15s %6s |", "", "");
    for (int j = 0; j < nK; ++j) std::printf(" %6s", ("K=" + std::to_string(kK[j])).c_str());
    std::printf(" | top-8  |");
    for (int j = 0; j < nK; ++j) std::printf(" %6s", ("K=" + std::to_string(kK[j])).c_str());
    std::printf(" |");
    for (int j = 0; j < nK; ++j) std::printf(" %5s", ("K=" + std::to_string(kK[j])).c_str());
    std::printf("\n(miss experts: %ld of %ld real picks, %.1f%%)\n", miss, real, 100.0 * miss / real);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: ruby-guess model.gguf profile.bin (--dump dir | --stream ids) [--slots 5644] [--numerics llama|float] [--max N]\n");
        return 2;
    }
    std::string dump, stream, numerics = "llama";
    int slots = 5644, max_n = 1 << 30;
    for (int i = 3; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump") dump = argv[++i];
        else if (a == "--stream") stream = argv[++i];
        else if (a == "--slots") slots = std::atoi(argv[++i]);
        else if (a == "--numerics") numerics = argv[++i];
        else if (a == "--max") max_n = std::atoi(argv[++i]);
    }
    try {
        ruby::ModelOptions mo;
        mo.path = argv[1];
        mo.expert_profile = argv[2];
        ruby::Model m(mo);
        const ruby::HParams& hp = m.hp();
        const int nl = hp.n_layer, ne = hp.n_expert, kx = hp.n_expert_used, nd = hp.n_embd;
        std::vector<std::vector<char>> resident(nl, std::vector<char>(ne, 0));
        {
            const auto rank = ruby::read_strata_profile(argv[2], nl, ne);
            for (int i = 0; i < std::min<int>(slots, (int) rank.size()); ++i) resident[rank[i].first][rank[i].second] = 1;
        }
        const ruby::Numerics num = numerics == "float" ? ruby::Numerics::Float : ruby::Numerics::Llama;
        Score s_exact{"exact"}, s_prev{"prev-router"}, s_out{"prev-out"}, s_ain{"attn-in"};
        std::vector<std::string> names;
        std::vector<Score> scores;   // stream mode: the variants

        if (!dump.empty()) {
            std::printf("reading %s/dump.bin ...\n", dump.c_str());
            ruby::OracleDump D(dump + "/dump.bin");
            ruby::Forward F(m, num, 8, 0);   // only its router and mixer are used
            for (int p = 0; p <= std::min(D.max_pos(), max_n - 1); ++p) {
                if (!D.find(p, "ffn_moe_probs-0")) continue;
                for (int L = 1; L < nl; ++L) {
                    const std::string sl = "-" + std::to_string(L), sp = "-" + std::to_string(L - 1);
                    const ruby::DumpRec& pr = D.get(p, "ffn_moe_probs" + sl);
                    const std::vector<int> real = topk(std::vector<float>(pr.f(), pr.f() + ne), kx);
                    s_exact.add(real, topk(F.router_logits(L, D.get(p, "hc_mixed" + sl, 1).f()), 24), resident[L]);
                    s_prev.add(real, topk(F.router_logits(L, D.get(p, "hc_mixed" + sp, 1).f()), 24), resident[L]);
                    const auto mx = F.ffn_mix(L, D.get(p, "l_last" + sp).f());
                    s_out.add(real, topk(F.router_logits(L, mx.data()), 24), resident[L]);
                    s_ain.add(real, topk(F.router_logits(L, D.get(p, "hc_mixed" + sl, 0).f()), 24), resident[L]);
                }
            }
        } else {
            std::vector<int32_t> ids;
            {
                std::ifstream f(stream);
                if (!f) throw std::runtime_error("cannot read " + stream);
                std::string t;
                while (f >> t) {
                    for (char& c : t) if (c == ',') c = ' ';
                    std::istringstream is(t);
                    int v;
                    while (is >> v) ids.push_back(v);
                }
            }
            const int n = std::min<int>((int) ids.size(), max_n);
            const int hd = hp.hc_dim(), hc = hp.hc;
            // host routers: f32, bf16-rounded, int8 with a scale per expert row (the GPU guess would read these)
            std::vector<std::vector<float>> Wf(nl), Wb(nl), Wq(nl);
            std::vector<std::vector<float>> Ws(nl);
            for (int L = 0; L < nl; ++L) {
                const float* w = (const float*) m.layers()[L].gate_inp.host;
                Wf[L].assign(w, w + (size_t) ne * nd);
                Wb[L].resize(Wf[L].size());
                for (size_t i = 0; i < Wf[L].size(); ++i) {
                    uint32_t u;
                    std::memcpy(&u, &Wf[L][i], 4);
                    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                    std::memcpy(&Wb[L][i], &u, 4);
                }
                Wq[L].resize(Wf[L].size());
                Ws[L].resize(ne);
                for (int e = 0; e < ne; ++e) {
                    float mx = 0;
                    for (int i = 0; i < nd; ++i) mx = std::max(mx, std::fabs(Wf[L][(size_t) e * nd + i]));
                    const float sc = mx / 127.0f;
                    Ws[L][e] = sc;
                    for (int i = 0; i < nd; ++i)
                        Wq[L][(size_t) e * nd + i] = sc > 0 ? std::nearbyint(Wf[L][(size_t) e * nd + i] / sc) : 0.0f;
                }
            }
            auto route = [&](int prec, int L, const float* x) {   // prec 0 f32, 1 bf16, 2 int8
                const std::vector<float>& W = prec == 0 ? Wf[L] : prec == 1 ? Wb[L] : Wq[L];
                std::vector<float> lg(ne);
                for (int e = 0; e < ne; ++e) {
                    const float* r = W.data() + (size_t) e * nd;
                    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    for (int i = 0; i < nd; i += 4) { a0 += r[i] * x[i]; a1 += r[i + 1] * x[i + 1]; a2 += r[i + 2] * x[i + 2]; a3 += r[i + 3] * x[i + 3]; }
                    lg[e] = (a0 + a1 + a2 + a3) * (prec == 2 ? Ws[L][e] : 1.0f);
                }
                return topk(lg, 24);
            };
            // the FFN mixer of layer L on state X with a given raw gate (nullptr: constant gate)
            auto mix = [&](int L, const float* X, const float* gate) {
                const float* wn = (const float*) m.layers()[L].hc_ffn_norm.host;
                std::vector<float> out(nd, 0.0f);
                for (int c = 0; c < hc; ++c) {
                    const float* xr = X + (size_t) c * nd;
                    double ss = 0;
                    for (int i = 0; i < nd; ++i) ss += (double) xr[i] * xr[i];
                    const float sc = 1.0f / std::sqrt((float) (ss / nd) + hp.eps);
                    for (int i = 0; i < nd; ++i) {
                        const float g = gate ? 1.0f / (1.0f + std::exp(-gate[(size_t) c * nd + i])) : 0.5f;
                        out[i] += xr[i] * sc * wn[(size_t) c * nd + i] * g;
                    }
                }
                for (float& v : out) v /= hc;
                return out;
            };

            ruby::Forward F(m, num, n + 8, 0);
            std::vector<std::vector<float>> rin(nl, std::vector<float>(nd)), ain(nl, std::vector<float>(nd)),
                out(nl, std::vector<float>(hd)), gat(nl, std::vector<float>(hd)), gff(nl, std::vector<float>(hd)),
                gff_prev(nl);
            std::vector<std::vector<std::vector<float>>> ghist(3, std::vector<std::vector<float>>(nl));   // FFN gates of p-1..p-3
            F.probe = [&](const std::string& name, int occ, const float* d, int64_t cnt) {
                const size_t dash = name.rfind('-');
                if (dash == std::string::npos) return;
                const std::string base = name.substr(0, dash);
                const int L = std::atoi(name.c_str() + dash + 1);
                std::vector<float>* dst = nullptr;
                if (base == "hc_mixed") dst = occ == 1 ? &rin[L] : &ain[L];
                else if (base == "l_last") dst = &out[L];
                else if (base == "hc_gate_raw") dst = occ == 1 ? &gff[L] : &gat[L];
                if (dst) cudaMemcpy(dst->data(), d, cnt * 4, cudaMemcpyDeviceToHost);
            };
            names = {"exact", "prev-router", "attn-in", "mixer f32", "mixer bf16", "mixer int8", "lastgate f32",
                     "wingate int8", "lastgate int8", "attngate f32", "gate-3 int8", "constgate f32", "constgate int8"};
            const int V = (int) names.size();
            scores.assign(V, Score{});
            for (int v = 0; v < V; ++v) scores[v].name = names[v].c_str();

            ruby::PolicyParams pp;
            pp.swap_lag = 1;
            ruby::ExpertPolicy pol(nl, ne, ruby::read_strata_profile(argv[2], nl, ne), slots, pp);
            struct PosRec { std::vector<std::vector<int>> real; std::vector<std::vector<std::vector<int>>> g; };
            std::vector<PosRec> win;
            std::vector<ruby::Where> where;
            auto flush = [&] {
                for (int L = 1; L < nl; ++L) {
                    std::vector<char> res(ne);
                    for (int e = 0; e < ne; ++e) res[e] = pol.resident(L, e);
                    std::vector<ruby::Routed> routed;
                    for (const PosRec& r : win) {
                        for (int v = 0; v < V; ++v) scores[v].add(r.real[L], r.g[v][L], res);
                        for (int e : r.real[L]) {
                            auto it = std::find_if(routed.begin(), routed.end(), [&](const ruby::Routed& q) { return q.expert == e; });
                            if (it == routed.end()) routed.push_back({e, 1});
                            else ++it->rows;
                        }
                    }
                    pol.dispatch(L, routed, where);
                }
                pol.tick();
                win.clear();
            };
            for (int p = 0; p < n; ++p) {
                F.step(ids[p]);
                PosRec r;
                r.real = F.last_choice();
                r.g.assign(V, std::vector<std::vector<int>>(nl));
                for (int L = 1; L < nl; ++L) {
                    const float* X = out[L - 1].data();
                    r.g[0][L] = topk(F.router_logits(L, rin[L].data()), 24);
                    r.g[1][L] = topk(F.router_logits(L, rin[L - 1].data()), 24);
                    r.g[2][L] = topk(F.router_logits(L, ain[L].data()), 24);
                    const auto mx = F.ffn_mix(L, X);
                    r.g[3][L] = topk(F.router_logits(L, mx.data()), 24);
                    r.g[4][L] = route(1, L, mx.data());
                    r.g[5][L] = route(2, L, mx.data());
                    const auto ml = mix(L, X, gff_prev[L].empty() ? nullptr : gff_prev[L].data());
                    r.g[6][L] = route(0, L, ml.data());
                    // wingate: the newest gate a 3-token window can have, the previous round's last token's
                    const auto& gw = ghist[(size_t) (p - p % 3 + 2) % 3][L];   // position p - p%3 - 1
                    const auto mw = mix(L, X, p >= 3 || (p % 3 == 0 && p > 0) ? (gw.empty() ? nullptr : gw.data()) : nullptr);
                    r.g[7][L] = route(2, L, mw.data());
                    r.g[8][L] = route(2, L, ml.data());
                    const auto ma = mix(L, X, gat[L].data());
                    r.g[9][L] = route(0, L, ma.data());
                    const auto& g3 = ghist[(size_t) p % 3][L];   // position p - 3
                    const auto m3 = mix(L, X, p >= 3 ? g3.data() : nullptr);
                    r.g[10][L] = route(2, L, m3.data());
                    const auto mc = mix(L, X, nullptr);
                    r.g[11][L] = route(0, L, mc.data());
                    r.g[12][L] = route(2, L, mc.data());
                }
                gff_prev = gff;
                ghist[(size_t) p % 3] = gff;
                win.push_back(std::move(r));
                if (win.size() == 3) flush();
                if ((p + 1) % 50 == 0) std::fprintf(stderr, "  %d/%d\n", p + 1, n);
            }
            if (!win.empty()) flush();
        }
        std::printf("source %s, numerics %s, residency: %s, %d slots\n", dump.empty() ? stream.c_str() : dump.c_str(),
                    numerics.c_str(), dump.empty() ? "replay policy (swap lag 1), 3-token windows" : "static, profile's hottest",
                    slots);
        if (scores.empty()) {
            header(s_exact.miss, s_exact.real);
            for (const Score* s : {&s_exact, &s_prev, &s_out, &s_ain}) s->print();
        } else {
            header(scores[0].miss, scores[0].real);
            for (const Score& s : scores) s.print();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
