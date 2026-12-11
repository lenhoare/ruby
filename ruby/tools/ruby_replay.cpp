// ruby-replay: run Strata's dumped routing (STRATA_ROUTE_DUMP) through ruby's port of its expert policy and compare
// residency window by window; also a Belady oracle (furthest next use, free swaps) as an upper bound.
// Usage: ruby-replay model.gguf profile.bin dump.txt [--slots N] [--lags 0,1,2] [--csv prefix] [--budget 55,105]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../src/expert_policy.hpp"
#include "../src/gguf.hpp"
#include "../src/placement.hpp"
#include "../src/route_dump.hpp"

using ruby::LayerWin;
using ruby::Window;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: ruby-replay model.gguf profile.bin dump.txt [--slots N] [--lags 0,1,2] [--csv prefix] [--budget 55,105]\n");
        return 2;
    }
    int slots = 5644;
    std::vector<float> budget_ws;   // --budget 55,105: GPU windows (us) to compare Strata's share and the budget at
    std::vector<int> lags = {0, 1, 2};
    std::string csv;
    for (int i = 4; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--slots") && i + 1 < argc) slots = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else if (!std::strcmp(argv[i], "--budget") && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) budget_ws.push_back((float) std::atof(t.c_str()));
        }
        else if (!std::strcmp(argv[i], "--lags") && i + 1 < argc) {
            lags.clear();
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) lags.push_back(std::atoi(t.c_str()));
        }
    }
    try {
        ruby::Gguf g(argv[1]);
        const int nl = (int) g.i64("qwen4exp.block_count") - (int) g.i64("qwen4exp.nextn_predict_layers", 0);
        const int ne = (int) g.i64("qwen4exp.expert_count");
        const auto lay = ruby::expert_layout(g, nl, ne);
        const auto rank = ruby::read_strata_profile(argv[2], nl, ne);
        const auto wins = ruby::read_route_dump(argv[3]);
        const double link_gbps = 24.6;   // Strata's probe of this card's host->device link

        // Strata's own residency per window (from the dump flags)
        std::vector<double> s_rate(wins.size());
        double s_rows = 0, s_res = 0;
        for (size_t w = 0; w < wins.size(); ++w) {
            double rows = 0, res = 0;
            for (const auto& lw : wins[w])
                for (size_t q = 0; q < lw.routed.size(); ++q) {
                    rows += lw.routed[q].rows;
                    res += lw.strata_res[q] == 1 ? lw.routed[q].rows : 0;
                }
            s_rate[w] = res / rows;
            s_rows += rows;
            s_res += res;
        }
        std::printf("dump: %zu windows, %.0f routed entries; Strata resident at dispatch %.4f; slots %d\n\n", wins.size(),
                    s_rows, s_res / s_rows, slots);
        std::printf("%-6s %8s %8s %8s %9s %9s %10s %9s | %s\n", "lag", "resident", "GPU", "CPU", "flag-agree", "win|d|avg",
                    "win|d|max", "win<1%", "PCIe MB/window avg p50 max (ms at 24.6 GB/s)");
        for (int lag : lags) {
            ruby::PolicyParams pp;
            pp.swap_lag = lag;
            ruby::ExpertPolicy pol(nl, ne, rank, slots, pp);
            std::vector<ruby::Where> where;
            double rows = 0, res = 0, gpu = 0, agree = 0, flags = 0, dsum = 0, dmax = 0;
            int within = 0;
            std::vector<long> cpu_layer_hist(7, 0), cpu_rows_hist(6, 0);   // per (window, layer)
            std::vector<double> pcie_mb;
            std::FILE* fc = csv.empty() ? nullptr : std::fopen((csv + "-lag" + std::to_string(lag) + ".csv").c_str(), "w");
            if (fc) std::fprintf(fc, "window,strata_resident,ruby_resident,pcie_mb,pcie_experts,cpu_experts\n");
            for (size_t w = 0; w < wins.size(); ++w) {
                double wr = 0, wres = 0, mb = 0;
                int npcie = 0, ncpu = 0;
                for (const auto& lw : wins[w]) {
                    for (size_t q = 0; q < lw.routed.size(); ++q) {   // residency before this layer's dispatch
                        const bool ours = pol.resident(lw.layer, lw.routed[q].expert);
                        const bool theirs = lw.strata_res[q] == 1;
                        agree += ours == theirs;
                        flags += 1;
                        wr += lw.routed[q].rows;
                        wres += ours ? lw.routed[q].rows : 0;
                    }
                    pol.dispatch(lw.layer, lw.routed, where);
                    int ncl = 0;
                    for (size_t q = 0; q < where.size(); ++q) {
                        if (where[q] != ruby::Where::Cpu) gpu += lw.routed[q].rows;
                        if (where[q] == ruby::Where::Pcie) { mb += lay.bytes_per_expert[lw.layer] / 1048576.0; ++npcie; }
                        if (where[q] == ruby::Where::Cpu) {
                            ++ncpu;
                            ++ncl;
                            ++cpu_rows_hist[std::min<int>((int) lw.routed[q].rows, 5)];
                        }
                    }
                    ++cpu_layer_hist[std::min(ncl, 6)];
                }
                pol.tick();
                rows += wr;
                res += wres;
                const double d = std::fabs(wres / wr - s_rate[w]);
                dsum += d;
                dmax = std::max(dmax, d);
                within += d <= 0.01;
                pcie_mb.push_back(mb);
                if (fc) std::fprintf(fc, "%zu,%.5f,%.5f,%.3f,%d,%d\n", w, s_rate[w], wres / wr, mb, npcie, ncpu);
            }
            if (fc) std::fclose(fc);
            {
                long tot = 0, with = 0;
                for (int i = 0; i < 7; ++i) { tot += cpu_layer_hist[i]; with += i ? cpu_layer_hist[i] : 0; }
                std::printf("lag %d: CPU experts per (window, layer):", lag);
                for (int i = 0; i < 7; ++i) std::printf(" %d%s:%.1f%%", i, i == 6 ? "+" : "", 100.0 * cpu_layer_hist[i] / tot);
                std::printf("; of layers with any, %.1f%% have 2+\n", with ? 100.0 * (with - cpu_layer_hist[1]) / with : 0.0);
                long rt = 0;
                for (long v : cpu_rows_hist) rt += v;
                std::printf("lag %d: tokens a CPU expert serves in its window:", lag);
                for (int i = 1; i < 6; ++i) std::printf(" %d%s:%.1f%%", i, i == 5 ? "+" : "", rt ? 100.0 * cpu_rows_hist[i] / rt : 0.0);
                std::printf("\n");
            }
            std::vector<double> sorted = pcie_mb;
            std::sort(sorted.begin(), sorted.end());
            double mbsum = 0;
            for (double v : pcie_mb) mbsum += v;
            const double avg = mbsum / pcie_mb.size(), p50 = sorted[sorted.size() / 2], mx = sorted.back();
            auto ms = [&](double mb) { return mb * 1048576.0 / (link_gbps * 1e9) * 1e3; };
            std::printf("%-6d %8.4f %8.4f %8.4f %9.4f %9.4f %10.4f %5d/%zu | %5.1f %5.1f %5.1f  (%.2f %.2f %.2f ms)\n", lag,
                        res / rows, gpu / rows, 1 - gpu / rows, agree / flags, dsum / wins.size(), dmax, within, wins.size(),
                        avg, p50, mx, ms(avg), ms(p50), ms(mx));
            std::printf("       fetch admissions %lld (%.2f a window), tier swaps chosen %lld, landed %lld\n",
                        (long long) pol.fetch_admitted, (double) pol.fetch_admitted / wins.size(), (long long) pol.tier_swaps,
                        (long long) pol.tier_landed);
        }

        // Belady oracle: per layer, the same slot count as the start (slots never change layer); on a miss, admit the
        // expert if some resident one not routed in this window is next used later (or never); evict the furthest.
        {
            ruby::ExpertPolicy start(nl, ne, rank, slots, ruby::PolicyParams{});
            const int64_t inf = std::numeric_limits<int64_t>::max();
            // next use: per (layer, expert), the sorted windows that route it
            std::vector<std::vector<int>> uses((size_t) nl * ne);
            for (size_t w = 0; w < wins.size(); ++w)
                for (const auto& lw : wins[w])
                    for (const auto& r : lw.routed) uses[(size_t) lw.layer * ne + r.expert].push_back((int) w);
            auto next_use = [&](int l, int e, int after) -> int64_t {
                const auto& v = uses[(size_t) l * ne + e];
                auto it = std::upper_bound(v.begin(), v.end(), after);
                return it == v.end() ? inf : *it;
            };
            std::vector<std::set<int>> resid(nl);
            for (int l = 0; l < nl; ++l)
                for (int e = 0; e < ne; ++e)
                    if (start.resident(l, e)) resid[l].insert(e);
            double rows = 0, hit = 0;
            for (size_t w = 0; w < wins.size(); ++w)
                for (const auto& lw : wins[w]) {
                    auto& R = resid[lw.layer];
                    std::set<int> now;
                    for (const auto& r : lw.routed) now.insert(r.expert);
                    for (const auto& r : lw.routed) {
                        rows += r.rows;
                        if (R.count(r.expert)) hit += r.rows;
                    }
                    for (const auto& r : lw.routed) {   // admit the misses where a later-used resident one can go
                        if (R.count(r.expert)) continue;
                        const int64_t mine = next_use(lw.layer, r.expert, (int) w);
                        int victim = -1;
                        int64_t far = -1;
                        for (int e : R) {
                            if (now.count(e)) continue;
                            const int64_t nu = next_use(lw.layer, e, (int) w);
                            if (nu > far) { far = nu; victim = e; }
                        }
                        if (victim >= 0 && far > mine) { R.erase(victim); R.insert(r.expert); }
                    }
                }
            std::printf("\nBelady oracle (free swaps, perfect future): resident at dispatch %.4f\n", hit / rows);
        }
        // the per-layer budget against Strata's fixed share, under one cost model (lag 1): per window, the CPU's and
        // the PCIe stream's finish per layer, past the GPU's own window W, summed over the round's layers
        if (!budget_ws.empty()) {
            std::vector<ruby::PolicyParams::LayerCost> cost(nl);
            for (int l = 0; l < nl; ++l) cost[l].pcie_expert = (float) (lay.bytes_per_expert[l] / (link_gbps * 1e3));
            float pmin = 1e9f, pmax = 0;
            for (const auto& c : cost) { pmin = std::min(pmin, c.pcie_expert); pmax = std::max(pmax, c.pcie_expert); }
            std::printf("\ncost model: CPU %.0f + %.0f us a row; PCIe %.0f-%.0f us an expert + %.0f us staging\n",
                        cost[0].cpu_fixed, cost[0].cpu_row, pmin, pmax, ruby::PolicyParams{}.stage_us);
            std::printf("%-22s %6s | %8s %10s %10s %10s | %12s %12s\n", "policy", "W us", "resident", "CPU rows/w",
                        "PCIe exp/w", "PCIe MB/w", "exposed ms/w", "worst ms/w");
            for (float W : budget_ws)
                for (int mode = 0; mode < 3; ++mode) {
                    ruby::PolicyParams pp;
                    pp.swap_lag = 1;
                    pp.cost = cost;
                    pp.window_us = W;
                    pp.budget = mode > 0;
                    pp.prefer_pcie = mode == 1;
                    ruby::ExpertPolicy pol(nl, ne, rank, slots, pp);
                    std::vector<ruby::Where> where;
                    double rows = 0, res = 0, cpu_rows = 0, npcie = 0, mb = 0, expo = 0, worst = 0;
                    for (const auto& win : wins) {
                        double wexp = 0;
                        for (const auto& lw : win) {
                            for (const auto& r : lw.routed) {
                                rows += r.rows;
                                res += pol.resident(lw.layer, r.expert) ? r.rows : 0;
                            }
                            pol.dispatch(lw.layer, lw.routed, where);
                            int cr = 0, np = 0;
                            for (size_t q = 0; q < where.size(); ++q) {
                                if (where[q] == ruby::Where::Cpu) cr += lw.routed[q].rows;
                                if (where[q] == ruby::Where::Pcie) ++np;
                            }
                            cpu_rows += cr;
                            npcie += np;
                            mb += np * lay.bytes_per_expert[lw.layer] / 1048576.0;
                            const float fin = std::max(pol.est_cpu_us(lw.layer, cr), pol.est_pcie_us(lw.layer, np));
                            wexp += std::max(0.0f, fin - W);
                        }
                        pol.tick();
                        expo += wexp;
                        worst = std::max(worst, wexp);
                    }
                    const double nw = (double) wins.size();
                    std::printf("%-22s %6.0f | %8.4f %10.2f %10.2f %10.1f | %12.3f %12.3f\n",
                                mode == 0 ? "Strata share 141/256" : mode == 1 ? "budget, prefer PCIe" : "budget, prefer CPU", W,
                                res / rows, cpu_rows / nw, npcie / nw, mb / nw, expo / nw / 1e3, worst / 1e3);
                }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-replay: %s\n", e.what());
        return 1;
    }
    return 0;
}
