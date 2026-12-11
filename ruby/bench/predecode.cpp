// ruby-predecode: is the CPU expert cost the IQ decode? Compares, per expert (gate + up + down, 3 x 2048 x 512):
//   ggml   the bit-exact path (ExpertPool::ffn), as in ruby-cpubench
//   int8   the same shapes with weights already decoded to int8 (+ a float scale per 32), an AVX-VNNI dot against
//          Q8 activations: what the work after the router would be if the guessed experts were decoded beforehand
// warm = the expert's int8 image in cache (L2/L3, 3 MiB); cold = cycling through 48 experts' images (144 MiB, RAM).
// Usage: ruby-predecode model.gguf
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include <immintrin.h>

#include "../src/cpu/cpu_experts.hpp"
#include "../src/gguf.hpp"

namespace {

constexpr int kD = 2048, kF = 512;
constexpr size_t kExpertInt8 = (size_t) 3 * kD * kF;        // bytes of int8 weights an expert
constexpr size_t kExpertScales = kExpertInt8 / 32;           // floats

// one row: n int8 weights (scale per 32) . n int8 activations (scale per 32)
inline float dot_row(const int8_t* w, const float* ws, const int8_t* x, const float* xs, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n / 32; ++b) {
        const __m256i wv = _mm256_loadu_si256((const __m256i*) (w + 32 * b));
        const __m256i xv = _mm256_loadu_si256((const __m256i*) (x + 32 * b));
        const __m256i aw = _mm256_sign_epi8(wv, wv), sx = _mm256_sign_epi8(xv, wv);
        const __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sx);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(ws[b] * xs[b]), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// one expert's int8 FFN, rows [r0, r1) of each of the three matrices (gate/up rows then down rows; the SwiGLU
// between is ignored for timing): image = gate [kF][kD], up [kF][kD], down [kD][kF]
float expert_int8(const int8_t* img, const float* sc, const int8_t* x, const float* xs, const int8_t* h,
                  const float* hs, int part, int parts) {
    float sink = 0;
    const int g0 = kF * part / parts, g1 = kF * (part + 1) / parts;
    for (int r = g0; r < g1; ++r) {
        sink += dot_row(img + (size_t) r * kD, sc + (size_t) r * kD / 32, x, xs, kD);
        sink += dot_row(img + (size_t) (kF + r) * kD, sc + (size_t) (kF + r) * kD / 32, x, xs, kD);
    }
    const int d0 = kD * part / parts, d1 = kD * (part + 1) / parts;
    const int8_t* dn = img + (size_t) 2 * kF * kD;
    const float* dsc = sc + (size_t) 2 * kF * kD / 32;
    for (int r = d0; r < d1; ++r) sink += dot_row(dn + (size_t) r * kF, dsc + (size_t) r * kF / 32, h, hs, kF);
    return sink;
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ruby-predecode model.gguf\n"); return 2; }
    ruby::Gguf g(argv[1]);
    g.map();
    constexpr int kImgs = 48;
    std::vector<int8_t> img(kExpertInt8 * kImgs);
    std::vector<float> sc(kExpertScales * kImgs);
    std::mt19937 rng(1);
    for (auto& v : img) v = (int8_t) ((int) (rng() % 127) - 63);
    for (auto& v : sc) v = 1e-3f;
    std::vector<int8_t> x(kD), h(kF);
    std::vector<float> xs(kD / 32, 1e-2f), hs(kF / 32, 1e-2f);
    for (auto& v : x) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : h) v = (int8_t) ((int) (rng() % 255) - 127);

    std::printf("%-26s %8s %12s %12s\n", "path", "threads", "us/expert", "GB/s int8");
    for (int nt : {1, 6}) {
        for (int cold = 0; cold < 2; ++cold) {
            const int reps = cold ? kImgs * 4 : 200;
            std::atomic<int> go{0};
            std::atomic<float> sink{0};
            std::vector<std::thread> th;
            const double t0 = now_us();
            for (int t = 0; t < nt; ++t)
                th.emplace_back([&, t] {
                    float s = 0;
                    for (int r = 0; r < reps; ++r) {
                        const int i = cold ? r % kImgs : 0;
                        s += expert_int8(img.data() + kExpertInt8 * i, sc.data() + kExpertScales * i, x.data(),
                                         xs.data(), h.data(), hs.data(), t, nt);
                    }
                    sink.store(s);
                });
            for (auto& t : th) t.join();
            const double us = (now_us() - t0) / reps;
            std::printf("%-26s %8d %12.1f %12.1f\n", cold ? "int8 predecoded, cold" : "int8 predecoded, warm", nt, us,
                        kExpertInt8 / us / 1e3);
        }
    }
    // the ggml path for scale, same layers as ruby-cpubench
    for (int il : {7, 3, 0}) {
        auto m = [&](const char* w) {
            const auto& t = g.get("blk." + std::to_string(il) + ".ffn_" + w + "_exps.weight");
            return ruby::cpu::ExpertMat::of(t, g.data(t));
        };
        const auto gt = m("gate"), up = m("up"), dn = m("down");
        std::vector<float> xf(kD, 0.01f), out(kD);
        for (int nt : {1, 6}) {
            ruby::cpu::ExpertPool pool(nt);
            int id = 5;
            pool.ffn(gt, up, dn, xf.data(), &id, 1, out.data());
            const int reps = 200;
            const double t0 = now_us();
            for (int r = 0; r < reps; ++r) pool.ffn(gt, up, dn, xf.data(), &id, 1, out.data());
            const double us = (now_us() - t0) / reps;
            char nm[64];
            std::snprintf(nm, sizeof nm, "ggml layer %d, warm", il);
            std::printf("%-26s %8d %12.1f %12s\n", nm, nt, us, "-");
        }
    }
    return 0;
}
