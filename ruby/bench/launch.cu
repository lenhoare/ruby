// ruby-launch: the cost of a kernel boundary inside a CUDA graph on this GPU (WDDM). A graph of N kernels in one
// stream, each a grid of B blocks x 128 threads doing a few loads and stores; time per kernel = graph time / N.
// Also two kernels' work merged into one launch of 2B blocks, to price what merging saves.
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

__global__ void k_work(const float* __restrict__ x, float* __restrict__ y, int per_thread) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.0f;
    for (int k = 0; k < per_thread; ++k) a += x[(i + k * 4096) & ((1 << 20) - 1)];
    y[i] = a;
}

int main() {
    float *x, *y;
    CK(cudaMalloc(&x, (1 << 20) * 4));
    CK(cudaMalloc(&y, (1 << 22) * 4));
    CK(cudaMemset(x, 0, (1 << 20) * 4));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int N = 2000;
    std::printf("%6s %6s | %12s\n", "blocks", "loads", "us/kernel");
    for (int B : {1, 28, 128, 512, 1024}) {
        for (int per : {1, 16}) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < N; ++i) k_work<<<B, 128, 0, s>>>(x, y, per);
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            float best = 1e30f;
            for (int r = 0; r < 5; ++r) {
                CK(cudaEventRecord(e0, s));
                CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (ms < best) best = ms;
            }
            std::printf("%6d %6d | %12.2f\n", B, per, 1000.0f * best / N);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(g));
        }
    }
    return 0;
}
