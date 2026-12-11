// ruby-topk: the router's softmax + top-k kernels. Times the serial reference kernel (0), the warp kernel (1, must be
// bit-identical to 0) and the float32 experiment (2); on random router-like logits counts how often 2 picks a
// different expert set or order than 0. Real logits are checked in Forward (RUBY_TOPK_CMP=1).
// Usage: ruby-topk [n_vectors]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "../src/kernels/ops.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const int nvec = argc > 1 ? std::atoi(argv[1]) : 20000, n = 256, k = 8;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> lg((size_t) nvec * n);
    for (auto& v : lg) v = nd(rng);
    for (int b = 0; b < nvec; b += 5) {   // exact ties among the top
        float* r = lg.data() + (size_t) b * n;
        const float t = 9.0f + (b % 3);
        r[(b * 7) % n] = t;
        r[(b * 13 + 5) % n] = t;
        if (b % 10 == 0) r[(b * 29 + 11) % n] = t;
    }
    float *dl, *dw[3];
    int* di[3];
    CK(cudaMalloc(&dl, lg.size() * 4));
    CK(cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    for (int v = 0; v < 3; ++v) {
        CK(cudaMalloc(&dw[v], (size_t) nvec * k * 4));
        CK(cudaMalloc(&di[v], (size_t) nvec * k * 4));
        for (int b = 0; b < nvec; ++b)
            ruby::k::router_topk_v(dl + (size_t) b * n, n, k, di[v] + (size_t) b * k, dw[v] + (size_t) b * k, 0, v);
    }
    CK(cudaDeviceSynchronize());
    std::vector<int> ids[3];
    std::vector<float> wts[3];
    for (int v = 0; v < 3; ++v) {
        ids[v].resize((size_t) nvec * k);
        wts[v].resize((size_t) nvec * k);
        CK(cudaMemcpy(ids[v].data(), di[v], ids[v].size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wts[v].data(), dw[v], wts[v].size() * 4, cudaMemcpyDeviceToHost));
    }
    int bad1 = 0, set2 = 0, ord2 = 0, w2 = 0;
    for (int b = 0; b < nvec; ++b) {
        const size_t o = (size_t) b * k;
        bad1 += std::memcmp(&ids[0][o], &ids[1][o], k * 4) || std::memcmp(&wts[0][o], &wts[1][o], k * 4);
        bool same_order = !std::memcmp(&ids[0][o], &ids[2][o], k * 4), same_set = true;
        for (int a = 0; a < k && same_set; ++a) {
            bool f = false;
            for (int c = 0; c < k; ++c) f |= ids[0][o + a] == ids[2][o + c];
            same_set = f;
        }
        set2 += !same_set;
        ord2 += same_set && !same_order;
        w2 += same_order && std::memcmp(&wts[0][o], &wts[2][o], k * 4) != 0;
    }
    std::printf("%d vectors: warp double vs serial: %d differ (ids or weights, bitwise)\n", nvec, bad1);
    std::printf("float32 vs serial: %d different expert sets, %d same set in another order, %d same ids with other weights\n",
                set2, ord2, w2);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const char* name[3] = {"serial double (old)", "warp double", "warp float32"};
    for (int v = 0; v < 3; ++v) {
        const int reps = 4000;
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r)
            ruby::k::router_topk_v(dl + (size_t) (r % nvec) * n, n, k, di[v], dw[v], 0, v);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("%-22s %.2f us per call (back to back, incl. launch)\n", name[v], 1000.0 * ms / reps);
    }
    return 0;
}
