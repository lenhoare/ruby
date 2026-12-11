// ruby-cpukern: ruby's faster CPU expert kernels (src/cpu/rbx_fast.inc) against ggml's (the port), per type:
// every row of a real expert matrix from the model, random activations quantized to Q8_K like the pool does; checks
// that every output is the same bits and times one thread: warm (one matrix, in L2) and cold (cycling through many
// experts' matrices of the layer, from RAM).
// Usage: ruby-cpukern model.gguf [--reps 200]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/gguf.hpp"

extern "C" {
typedef void (*rows_fn)(int n, float* s, const void* vx, size_t bx, const void* vy, int nr);
void rbx_quantize_row_q8_K(const float* x, void* y, int64_t k);
void rbx_rows_iq3_s_ref(int, float*, const void*, size_t, const void*, int);
void rbx_rows_iq3_s_g1(int, float*, const void*, size_t, const void*, int);
void rbx_rows_iq3_s_g4(int, float*, const void*, size_t, const void*, int);
#define RBX_DECL(T) void rbx_rows_##T##_ref(int, float*, const void*, size_t, const void*, int); \
                    void rbx_rows_##T##_g1(int, float*, const void*, size_t, const void*, int);
RBX_DECL(iq2_s)
RBX_DECL(iq2_xxs)
RBX_DECL(iq3_xxs)
RBX_DECL(iq2_xs)
}

namespace {

struct Cand { const char* name; rows_fn fn; };
struct TypeCase { ruby::GType type; const char* name; rows_fn ref; std::vector<Cand> cands; };

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ruby-cpukern model.gguf [--reps 200]\n"); return 2; }
    int reps = 200;
    for (int i = 2; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[++i]);
    ruby::Gguf g(argv[1]);
    g.map();
    const std::vector<TypeCase> cases = {
        {ruby::GType::IQ3_S, "IQ3_S", rbx_rows_iq3_s_ref, {{"gather x1", rbx_rows_iq3_s_g1}, {"gather x4", rbx_rows_iq3_s_g4}}},
        {ruby::GType::IQ2_S, "IQ2_S", rbx_rows_iq2_s_ref, {{"gather", rbx_rows_iq2_s_g1}}},
        {ruby::GType::IQ2_XXS, "IQ2_XXS", rbx_rows_iq2_xxs_ref, {{"gather", rbx_rows_iq2_xxs_g1}}},
        {ruby::GType::IQ3_XXS, "IQ3_XXS", rbx_rows_iq3_xxs_ref, {{"gather", rbx_rows_iq3_xxs_g1}}},
        {ruby::GType::IQ2_XS, "IQ2_XS", rbx_rows_iq2_xs_ref, {{"gather", rbx_rows_iq2_xs_g1}}},
    };
    std::printf("%-8s %-6s %-12s | %9s %9s | %9s %9s | %8s %8s\n", "type", "matrix", "kernel", "warm ns/r", "speedup",
                "cold ns/r", "speedup", "GB/s w", "bits");
    for (const auto& tc : cases) {
        // a gate (2048 columns) and a down (512 columns) matrix of this type, if the model has them
        for (const char* mat : {"gate", "down"}) {
            const ruby::GTensor* t = nullptr;
            for (int il = 0; il < 40 && !t; ++il) {
                const auto& c = g.get("blk." + std::to_string(il) + ".ffn_" + mat + "_exps.weight");
                if (c.type == tc.type) t = &c;
            }
            if (!t) continue;
            const int ncols = (int) t->ne[0], nrows = (int) t->ne[1], nexp = (int) t->ne[2];
            const size_t eb = t->nbytes / nexp, rb = eb / nrows;
            const uint8_t* base = g.data(*t);
            std::mt19937 rng(7);
            std::vector<float> xf(ncols);
            for (auto& v : xf) v = std::normal_distribution<float>(0, 1)(rng);
            std::vector<uint8_t> xq((size_t) (ncols / 256) * 292);
            rbx_quantize_row_q8_K(xf.data(), xq.data(), ncols);
            const int ncold = std::min(nexp, 64);
            // reference outputs for every cold expert
            std::vector<float> ref((size_t) ncold * nrows), out((size_t) ncold * nrows);
            for (int e = 0; e < ncold; ++e) tc.ref(ncols, &ref[(size_t) e * nrows], base + (size_t) e * eb, rb, xq.data(), nrows);
            auto time1 = [&](rows_fn fn, bool cold) {
                fn(ncols, out.data(), base, rb, xq.data(), nrows);
                const int rr = cold ? ncold * 2 : reps / 4;
                const double t0 = now_us();
                for (int k = 0; k < rr; ++k) {
                    const int e = cold ? k % ncold : 0;
                    fn(ncols, &out[(size_t) e * nrows], base + (size_t) e * eb, rb, xq.data(), nrows);
                }
                return (now_us() - t0) * 1e3 / ((double) rr * nrows);
            };
            // best of 7 trials, the reference and the candidates interleaved trial by trial
            std::vector<rows_fn> fns{tc.ref};
            for (const auto& c : tc.cands) fns.push_back(c.fn);
            std::vector<double> bw(fns.size(), 1e30), bc(fns.size(), 1e30);
            for (int trial = 0; trial < 7; ++trial)
                for (size_t f = 0; f < fns.size(); ++f) {
                    bw[f] = std::min(bw[f], time1(fns[f], false));
                    bc[f] = std::min(bc[f], time1(fns[f], true));
                }
            auto time = [&](rows_fn fn, bool cold) {
                const size_t f = (size_t) (std::find(fns.begin(), fns.end(), fn) - fns.begin());
                return cold ? bc[f] : bw[f];
            };
            const double rw = time(tc.ref, false), rc = time(tc.ref, true);
            std::printf("%-8s %-6s %-12s | %9.1f %9s | %9.1f %9s | %8.2f %8s\n", tc.name, mat, "ggml", rw, "1.00", rc,
                        "1.00", rb / rw, "-");
            for (const auto& c : tc.cands) {
                const double w = time(c.fn, false), cl = time(c.fn, true);
                for (int e = 0; e < ncold; ++e) c.fn(ncols, &out[(size_t) e * nrows], base + (size_t) e * eb, rb, xq.data(), nrows);
                long diff = 0;
                for (size_t i = 0; i < ref.size(); ++i) diff += std::memcmp(&ref[i], &out[i], 4) != 0;
                char bits[32];
                std::snprintf(bits, sizeof bits, diff ? "%ld DIFF" : "exact", diff);
                std::printf("%-8s %-6s %-12s | %9.1f %9.2f | %9.1f %9.2f | %8.2f %8s\n", tc.name, mat, c.name, w, rw / w, cl,
                            rc / cl, rb / w, bits);
            }
        }
    }
    return 0;
}
