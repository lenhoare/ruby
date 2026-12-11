// ruby-pcie: what does streaming n experts (1.1 MB each) host -> VRAM cost inside a CUDA graph, under WDDM?
//   memcpy   a graph memcpy node (DMA engine) from pinned memory, on a side stream, joined before the next kernel
//   kernel   a kernel reading mapped pinned memory (16-byte loads, B blocks), as Strata's fetch_blobs_kernel
// Each alone (copy only, back to back) and beside a 1-block busy kernel of the same length on the main stream.
// Times from the GPU's globaltimer around the whole layer, 40 layers a graph, median over rounds.
// Usage: ruby-pcie [--mb 1.1] [--rounds 50]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void k_stamp(uint64_t* t) { *t = now_ns(); }
__global__ void k_filler(uint64_t ns) {
    const uint64_t t0 = now_ns();
    while (now_ns() - t0 < ns) {}
}
__global__ void k_spin_clk(long long cycles) {   // busy without touching %globaltimer
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}
static long long g_khz = 1;
static void filler(int F, cudaStream_t s, bool clk) {
    if (clk) k_spin_clk<<<1, 32, 0, s>>>((long long) F * g_khz / 1000);
    else k_filler<<<1, 32, 0, s>>>((uint64_t) F * 1000);
}
static bool g_clk = false;
__global__ void k_fetch(const int4* __restrict__ src, int4* __restrict__ dst, size_t n16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = __ldcv(src + i);
}

int main(int argc, char** argv) {
    double mb = 1.1;
    int rounds = 50;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--clk")) { g_clk = true; continue; }
        if (i + 1 >= argc) break;
        if (!std::strcmp(argv[i], "--mb")) mb = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--rounds")) rounds = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--clk")) { g_clk = true; --i; ++i; }
    }
    constexpr int kL = 40;
    {
        int khz;
        CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
        g_khz = khz;
    }
    const size_t ex = (size_t) (mb * 1048576) & ~(size_t) 15;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    char* pin;
    CK(cudaHostAlloc((void**) &pin, ex * 8, cudaHostAllocMapped));
    std::memset(pin, 1, ex * 8);
    char* pin_dev;
    CK(cudaHostGetDevicePointer((void**) &pin_dev, pin, 0));
    char* dst;
    CK(cudaMalloc(&dst, ex * 64));
    uint64_t* ts;
    CK(cudaMalloc(&ts, kL * 2 * 8));
    cudaStream_t st, sp;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sp, cudaStreamNonBlocking));
    cudaEvent_t ef, ej, ef0;
    CK(cudaEventCreateWithFlags(&ef0, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ef, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ej, cudaEventDisableTiming));
    std::printf("expert %.2f MB; per layer (median us): copy n experts, alone / beside a busy kernel of F us\n", ex / 1048576.0);
    std::printf("%-16s %3s %7s | %10s %8s | %10s %10s\n", "path", "n", "F us", "layer us", "GB/s", "layer-F us", "exposed");
    for (int path = 0; path < 6; ++path)
        for (int n : {1, 2, 4})
            for (int F : {0, 100}) {
                const int blocks = path == 1 ? 16 : path == 2 ? 48 : 128;
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int l = 0; l < kL; ++l) {
                    k_stamp<<<1, 1, 0, st>>>(ts + 2 * l);
                    CK(cudaEventRecord(ef0, st));
                    if (path >= 4) {   // concurrency check: a second busy kernel (path 4) or 4 blocks of 1 (path 5) on the side branch
                        static const int p5b = std::getenv("P5B") ? std::atoi(std::getenv("P5B")) : 48;
                        static const bool swap = std::getenv("SWAP") != nullptr;
                        if (swap && F) filler(F, st, g_clk);
                        CK(cudaEventRecord(ef, st));
                        if (swap) { /* fork after the filler is launched but not dependent on it */ }
                        CK(cudaStreamWaitEvent(sp, swap ? ef0 : ef, 0));
                        if (path == 4) k_filler<<<1, 32, 0, sp>>>((uint64_t) 50000 * n);
                        else k_fetch<<<p5b, 256, 0, sp>>>((const int4*) (dst + ex * 4), (int4*) dst, ex * n / 16 * 8);   // VRAM -> VRAM, 8x the bytes
                        CK(cudaEventRecord(ej, sp));
                        if (!swap && F) filler(F, st, g_clk);
                        CK(cudaStreamWaitEvent(st, ej, 0));
                    } else if (path == 0) {
                        static const bool swp = std::getenv("SWAP") != nullptr;
                        if (swp && F) filler(F, st, g_clk);
                        CK(cudaStreamWaitEvent(sp, ef0, 0));
                        CK(cudaMemcpyAsync(dst, pin, ex * n, cudaMemcpyHostToDevice, sp));
                        CK(cudaEventRecord(ej, sp));
                        if (!swp && F) filler(F, st, g_clk);
                        CK(cudaStreamWaitEvent(st, ej, 0));
                    } else {
                        static const bool swp = std::getenv("SWAP") != nullptr;
                        if (swp && F) filler(F, st, g_clk);
                        CK(cudaStreamWaitEvent(sp, ef0, 0));
                        k_fetch<<<blocks, 256, 0, sp>>>((const int4*) pin_dev, (int4*) dst, ex * n / 16);
                        CK(cudaEventRecord(ej, sp));
                        if (!swp && F) filler(F, st, g_clk);
                        CK(cudaStreamWaitEvent(st, ej, 0));
                    }
                    k_stamp<<<1, 1, 0, st>>>(ts + 2 * l + 1);
                }
                CK(cudaStreamEndCapture(st, &g));
                cudaGraphExec_t e;
                CK(cudaGraphInstantiate(&e, g, 0));
                std::vector<double> v;
                std::vector<uint64_t> h(kL * 2);
                for (int r = 0; r < rounds + 2; ++r) {
                    CK(cudaGraphLaunch(e, st));
                    CK(cudaStreamSynchronize(st));
                    CK(cudaMemcpy(h.data(), ts, h.size() * 8, cudaMemcpyDeviceToHost));
                    if (r < 2) continue;
                    for (int l = 0; l < kL; ++l) v.push_back((h[2 * l + 1] - h[2 * l]) / 1000.0);
                }
                std::sort(v.begin(), v.end());
                const double us = v[v.size() / 2];
                char nm[48];
                std::snprintf(nm, sizeof nm, path == 0 ? "memcpy node" : path == 4 ? "busy 50us*n" : path == 5 ? "VRAM copy 8x" : "kernel %d blk", blocks);
                std::printf("%-16s %3d %7d | %10.1f %8.1f | %10.1f %10.1f\n", nm, n, F, us, F ? 0.0 : ex * n / us / 1e3,
                            us - F, std::max(0.0, us - F));
                CK(cudaGraphExecDestroy(e));
                CK(cudaGraphDestroy(g));
            }
    return 0;
}
