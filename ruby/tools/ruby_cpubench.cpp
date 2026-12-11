// ruby-cpubench: the CPU expert path alone (cpu::ExpertPool::ffn), experts already in RAM.
// For a few layers (their expert types), thread counts and experts per call: median time per call and the rate at
// which expert weights are read; plus the machine's plain read bandwidth over the same bytes, for scale.
//
// Usage: ruby-cpubench model.gguf [--layers 0,3,7,37] [--threads 1,2,4,6,8,12] [--experts 1,4,8] [--reps 40] [--slow] [--spin]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/cpu/cpu_experts.hpp"
#include "../src/gguf.hpp"

namespace {
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string p;
    while (std::getline(ss, p, ',')) v.push_back(std::atoi(p.c_str()));
    return v;
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: ruby-cpubench model.gguf [--layers 0,3,7,37] [--threads 1,2,4,6,8,12] "
                             "[--experts 1,4,8] [--reps 40] [--slow] [--spin]\n");
        return 2;
    }
    std::vector<int> layers{0, 3, 7, 37}, threads{1, 2, 4, 6, 8, 12}, nexp{1, 4, 8};
    int reps = 40;
    bool fast = true, spin = false, pin = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--slow") { fast = false; continue; }   // ggml's kernels only
        if (a == "--spin") { spin = true; continue; }    // workers busy-wait between calls (as inside a round)
        if (a == "--pin") { pin = true; continue; }      // one pool thread per physical core
        if (i + 1 >= argc) break;
        if (a == "--layers") layers = ints(argv[++i]);
        else if (a == "--threads") threads = ints(argv[++i]);
        else if (a == "--experts") nexp = ints(argv[++i]);
        else if (a == "--reps") reps = std::atoi(argv[++i]);
    }
    try {
        ruby::Gguf g(argv[1]);
        g.map();
        std::mt19937 rng(7);
        std::vector<float> x(2048);
        for (float& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        std::printf("%-6s %-22s %7s %7s %10s %10s %9s\n", "layer", "types g/u/d", "threads", "experts", "ms/call",
                    "us/expert", "GB/s");
        for (int il : layers) {
            auto mat = [&](const char* w) {
                const auto& t = g.get("blk." + std::to_string(il) + ".ffn_" + w + "_exps.weight");
                return ruby::cpu::ExpertMat::of(t, g.data(t));
            };
            const auto G = mat("gate"), U = mat("up"), D = mat("down");
            const size_t per = G.expert_bytes + U.expert_bytes + D.expert_bytes;
            // 8 distinct experts, faulted in and read once (RAM-resident, as with pinned host experts)
            std::vector<int> ids(256);
            for (int e = 0; e < 256; ++e) ids[e] = e;
            std::shuffle(ids.begin(), ids.end(), rng);
            ids.resize(8);
            volatile uint64_t sink = 0;
            const double tf = now_ms();
            for (int e : ids)
                for (const auto* m : {&G, &U, &D}) {
                    const uint8_t* p = m->base + (size_t) e * m->expert_bytes;
                    for (size_t b = 0; b < m->expert_bytes; b += 64) sink += p[b];
                }
            const double t_fault = now_ms() - tf;
            // plain read bandwidth over the same bytes (one thread, 8-byte loads)
            double best_read = 1e30;
            for (int r = 0; r < 5; ++r) {
                const double t0 = now_ms();
                uint64_t acc = 0;
                for (int e : ids)
                    for (const auto* m : {&G, &U, &D}) {
                        const uint64_t* p = (const uint64_t*) (m->base + (size_t) e * m->expert_bytes);
                        for (size_t k = 0; k < m->expert_bytes / 8; ++k) acc += p[k];
                    }
                sink += acc;
                best_read = std::min(best_read, now_ms() - t0);
            }
            char types[64];
            std::snprintf(types, sizeof types, "%s/%s/%s", ruby::gtype_name(G.type), ruby::gtype_name(U.type),
                          ruby::gtype_name(D.type));
            std::printf("layer %d: %.2f MiB an expert; first touch of 8 experts %.1f ms; plain 1-thread read %.1f GB/s\n",
                        il, per / 1048576.0, t_fault, 8.0 * per / (best_read * 1e6));
            for (int nt : threads) {
                ruby::cpu::ExpertPool pool(nt, pin);
                pool.set_fast(fast);
                pool.set_spin(spin);
                std::vector<float> out((size_t) 8 * D.nrows);
                for (int n : nexp) {
                    std::vector<double> ts;
                    for (int r = 0; r < reps + 3; ++r) {
                        const double t0 = now_ms();
                        pool.ffn(G, U, D, x.data(), ids.data(), n, out.data());
                        if (r >= 3) ts.push_back(now_ms() - t0);
                    }
                    std::sort(ts.begin(), ts.end());
                    const double med = ts[ts.size() / 2];
                    std::printf("%-6d %-22s %7d %7d %10.3f %10.1f %9.2f\n", il, types, nt, n, med, 1000 * med / n,
                                n * per / (med * 1e6));
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-cpubench: %s\n", e.what());
        return 1;
    }
    return 0;
}
