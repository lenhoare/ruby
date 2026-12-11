// ebench: routed-expert kernel timing on synthetic expert arenas (one per type), the engine's job shapes.
// ebench [out.bin]: per type, gate+up (512 x 2048, two matrix sets) and down (2048 x 512) over 24 jobs (W 3 x 8)
// with the code stream's typical repeats (17 distinct experts); prints us/launch and GB/s of distinct weight bytes,
// and writes every output (to compare two builds' results).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "../src/kernels/mmvk.hpp"

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

struct T { const char* name; int type; int bb; int dbytes; };

int main(int argc, char** argv) {
    const T types[] = {{"IQ2_XXS", 16, 66, 2}, {"IQ2_S", 22, 82, 2}, {"IQ3_S", 21, 110, 2}, {"Q4_K", 12, 144, 4}};
    const int NE = 256, R = 3, K = 8, NJ = R * K;
    FILE* out = argc > 1 ? std::fopen(argv[1], "wb") : nullptr;
    std::mt19937 rng(7);
    // the jobs' experts: 17 distinct of 24 (7 repeats), as the code stream's windows average
    std::vector<int> ex(NJ);
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < K; ++k) ex[r * K + k] = (r == 0 || k >= 3 || (r == 2 && k == 2)) ? 10 * (r * K + k) % NE : 10 * k % NE;
    int distinct = 0;
    for (int j = 0; j < NJ; ++j) {
        bool seen = false;
        for (int i = 0; i < j; ++i) seen |= ex[i] == ex[j];
        distinct += !seen;
    }
    // activations: Q8_K image, R columns x 2048 (gate/up input) and NJ x 512 (down input)
    std::vector<int8_t> hq(NJ * 2048);
    for (auto& v : hq) v = (int8_t) (rng() % 255 - 127);
    std::vector<float> hd(NJ * 8, 0.01f);
    int8_t* xq; float* xd;
    ck(cudaMalloc(&xq, hq.size()), "xq"); ck(cudaMalloc(&xd, hd.size() * 4), "xd");
    ck(cudaMemcpy(xq, hq.data(), hq.size(), cudaMemcpyHostToDevice), "xq");
    ck(cudaMemcpy(xd, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice), "xd");
    float *y, *y2;
    ck(cudaMalloc(&y, NJ * 2048 * 4), "y"); ck(cudaMalloc(&y2, NJ * 2048 * 4), "y2");
    const void** dp;
    ck(cudaMalloc(&dp, 3 * NJ * sizeof(void*)), "ptrs");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::printf("jobs %d, distinct experts %d\n", NJ, distinct);
    double tot_us = 0;
    for (const T& t : types) {
        const size_t mat = (size_t) 512 * 2048 / 256 * t.bb;   // one expert matrix
        std::vector<uint8_t> h(mat * NE * 3);
        for (auto& b : h) b = (uint8_t) rng();
        const size_t nblk = h.size() / t.bb;
        const __half dh = __float2half(0.01f), mh = __float2half(0.002f);
        for (size_t b = 0; b < nblk; ++b) {
            std::memcpy(&h[b * t.bb], &dh, 2);
            if (t.dbytes == 4) std::memcpy(&h[b * t.bb + 2], &mh, 2);
        }
        uint8_t* w;
        ck(cudaMalloc(&w, h.size()), "w");
        ck(cudaMemcpy(w, h.data(), h.size(), cudaMemcpyHostToDevice), "w");
        std::vector<const void*> hp(3 * NJ);
        for (int j = 0; j < NJ; ++j) {
            hp[j] = w + (size_t) ex[j] * mat;                   // gate
            hp[NJ + j] = w + (size_t) (NE + ex[j]) * mat;       // up
            hp[2 * NJ + j] = w + (size_t) (2 * NE + ex[j]) * mat;   // down
        }
        ck(cudaMemcpy(dp, hp.data(), hp.size() * sizeof(void*), cudaMemcpyHostToDevice), "ptrs");
        const size_t rb_gu = 2048 / 256 * t.bb, rb_d = 512 / 256 * t.bb;
        auto gu = [&] { ruby::k::mmvk_ptrs_shared(t.type, dp, NJ, 512, 2048, rb_gu, xq, xd, K, y, 0, dp + NJ, y2); };
        auto dn = [&] { ruby::k::mmvk_ptrs_shared(t.type, dp + 2 * NJ, NJ, 2048, 512, rb_d, xq, xd, 1, y, 0); };
        for (int pass = 0; pass < 2; ++pass) {
            auto f = pass ? std::function<void()>(dn) : std::function<void()>(gu);
            for (int i = 0; i < 20; ++i) f();
            ck(cudaDeviceSynchronize(), "warm");
            const int reps = 400;
            cudaEventRecord(e0);
            for (int i = 0; i < reps; ++i) f();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / reps, bytes = (double) distinct * mat * (pass ? 1 : 2);
            tot_us += us;
            std::printf("%-8s %-8s %7.2f us  %6.1f GB/s\n", t.name, pass ? "down" : "gate+up", us, bytes / us / 1e3);
            if (out) {
                std::vector<float> hy(NJ * 2048);
                f();
                ck(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost), "y");
                std::fwrite(hy.data(), 4, pass ? NJ * 2048 : NJ * 512, out);
                if (!pass) {
                    ck(cudaMemcpy(hy.data(), y2, NJ * 512 * 4, cudaMemcpyDeviceToHost), "y2");
                    std::fwrite(hy.data(), 4, NJ * 512, out);
                }
            }
        }
        cudaFree(w);
    }
    std::printf("total %.1f us\n", tot_us);
    if (out) std::fclose(out);
}
