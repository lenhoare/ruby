// ruby-handoff: the bare GPU -> CPU -> GPU handoff a CPU expert needs, 40 a round like a real decode round, on this
// card under WDDM. Mapped pinned memory carries everything: the GPU publishes the activation (2048 floats) and rings
// a doorbell word; a CPU thread sees it, reads the activation, writes a result (n_out floats) and an ack word; the GPU
// waits for the ack and reads the result. Timing from the GPU's %globaltimer, inside the kernels.
//
// Modes (each R rounds of 40 handoffs, a CUDA graph a round unless noted):
//   graph      publish kernel -> wait kernel (spins on the ack) -> consume kernel; with --filler, a GPU busy kernel of
//              F us between publish and wait (the resident experts' work): the wait still exposed is what overlap
//              cannot hide
//   persistent one kernel does all 40 handoffs in a loop (no kernel boundaries): the floor
//   hostnode   publish kernel -> graph host node (the CPU's work, no spinning) -> consume kernel
// CPU thread: hot (spins across rounds) or park (sleeps between rounds, woken as the round is launched).
//
// Usage: ruby-handoff [--rounds 200] [--out 4096] [--fillers 0,50,100,200,400]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <immintrin.h>
#define NOMINMAX
#include <windows.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

constexpr int kLayers = 40, kN = 2048;

struct alignas(128) Word { volatile uint32_t v; };

// mapped pinned memory shared by the GPU and the CPU thread
struct Shared {
    Word door;       // GPU -> CPU: the handoff number published
    Word ack;        // CPU -> GPU: the handoff number answered
    Word quit;
    float x[kN];     // the activation
    float y[4 * kN]; // the result (up to 4 experts' outputs)
};

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// stamps[h][0] = doorbell rung, [1] = wait kernel started, [2] = ack seen, [3] = result read
__global__ void k_publish(Shared* s, const float* src, uint32_t val, uint64_t* stamp) {
    for (int i = threadIdx.x; i < kN; i += blockDim.x) s->x[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        stamp[0] = now_ns();
        s->door.v = val;
        __threadfence_system();
    }
}
__global__ void k_filler(uint64_t ns) {
    const uint64_t t0 = now_ns();
    while (now_ns() - t0 < ns) {}
}
__global__ void k_wait(const Shared* s, uint32_t val, uint64_t* stamp) {
    if (threadIdx.x == 0) {
        stamp[1] = now_ns();
        while (s->ack.v < val) {}
        __threadfence_system();
        stamp[2] = now_ns();
    }
}
__global__ void k_consume(const Shared* s, int n_out, float* dst, uint64_t* stamp) {
    float acc = 0;
    for (int i = threadIdx.x; i < n_out; i += blockDim.x) acc += ((const volatile float*) s->y)[i];
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float part[32];
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int w = 0; w < (int) blockDim.x / 32; ++w) t += part[w];
        dst[0] += t;
        stamp[3] = now_ns();
    }
}
// the result read wide: a 16-byte load a thread across n_out/1024 blocks, into device memory; the last block stamps
__device__ unsigned int g_done = 0;
__global__ void k_consume_wide(const Shared* s, int n_out, float* dst, uint64_t* stamp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i < n_out) {
        const float4 v = __ldcv((const float4*) s->y + i);
        ((float4*) dst)[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&g_done, 1u) == gridDim.x - 1) {
            g_done = 0;
            stamp[3] = now_ns();
        }
    }
}
static bool g_wide = false;
static void consume(cudaStream_t st, const Shared* ds, int n_out, float* dst, uint64_t* stamp) {
    if (g_wide) k_consume_wide<<<std::max(1, n_out / 1024), 256, 0, st>>>(ds, n_out, dst, stamp);
    else k_consume<<<1, 256, 0, st>>>(ds, n_out, dst, stamp);
}

// all 40 handoffs in one kernel
__global__ void k_persistent(Shared* s, const float* src, uint32_t base, int n_out, float* dst, uint64_t* stamps) {
    float total = 0;
    for (int l = 0; l < kLayers; ++l) {
        const uint32_t val = base + l + 1;
        uint64_t* st = stamps + 4 * l;
        for (int i = threadIdx.x; i < kN; i += blockDim.x) s->x[i] = src[i] + l;
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            st[0] = now_ns();
            s->door.v = val;
            __threadfence_system();
            st[1] = st[0];
            while (s->ack.v < val) {}
            __threadfence_system();
            st[2] = now_ns();
        }
        __syncthreads();
        float acc = 0;
        for (int i = threadIdx.x; i < n_out; i += blockDim.x) acc += ((const volatile float*) s->y)[i];
        total += acc;
        __syncthreads();
        if (threadIdx.x == 0) st[3] = now_ns();
    }
    if (threadIdx.x == 0) dst[0] += total;
}

// ---- the CPU side
struct Cpu {
    Shared* s = nullptr;
    int n_out = 0;
    bool park = false;
    std::atomic<uint32_t> round_end{0};   // park mode: handoffs this thread may serve before sleeping again
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    uint32_t served = 0;
    std::vector<double> busy_us;          // per handoff: doorbell seen -> ack written (CPU clock)

    void serve_one(uint32_t want) {
        while (s->door.v < want) _mm_pause();
        std::atomic_thread_fence(std::memory_order_acquire);   // the activation is read after the doorbell
        LARGE_INTEGER a, b, f;
        QueryPerformanceCounter(&a);
        float acc = 0;
        for (int i = 0; i < kN; ++i) acc += s->x[i];            // read the activation
        for (int i = 0; i < n_out; ++i) s->y[i] = acc * 1e-9f + (float) i;   // write a result
        std::atomic_thread_fence(std::memory_order_release);   // the result is written before the ack
        s->ack.v = want;
        QueryPerformanceCounter(&b);
        QueryPerformanceFrequency(&f);
        busy_us.push_back(1e6 * (double) (b.QuadPart - a.QuadPart) / (double) f.QuadPart);
    }
    void run() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        for (;;) {
            if (park) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return s->quit.v || round_end.load() > served; });
                if (s->quit.v) return;
            } else if (s->quit.v) {
                return;
            }
            const uint32_t want = served + 1;
            if (!park) {   // hot: spin for the next doorbell (or quit)
                while (s->door.v < want) {
                    if (s->quit.v) return;
                    _mm_pause();
                }
            }
            serve_one(want);
            served = want;
        }
    }
    void wake(uint32_t upto) {   // park mode: the round up to handoff `upto` is launched
        {
            std::lock_guard<std::mutex> lk(mu);
            round_end = upto;
        }
        cv.notify_one();
    }
};

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (v.size() - 1) + 0.5))];
}

std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string p;
    while (std::getline(ss, p, ',')) v.push_back(std::atoi(p.c_str()));
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    int rounds = 200, n_out = 2 * kN;
    std::vector<int> fillers{0, 50, 100, 200, 400};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool val = i + 1 < argc;
        if (a == "--rounds" && val) rounds = std::atoi(argv[++i]);
        else if (a == "--out" && val) n_out = std::min(4 * kN, std::atoi(argv[++i]));
        else if (a == "--fillers" && val) fillers = ints(argv[++i]);
        else if (a == "--wide") g_wide = true;   // read the result with n_out/1024 blocks of 16-byte loads
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, driver model %s, %d rounds x %d handoffs, result %d floats (%d KiB) back, activation %d floats out\n",
                prop.name, prop.tccDriver ? "TCC" : "WDDM", rounds, kLayers, n_out, n_out * 4 / 1024, kN);
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    Shared* hs;
    CK(cudaHostAlloc(&hs, sizeof(Shared), cudaHostAllocMapped));
    std::memset(hs, 0, sizeof(Shared));
    Shared* ds;
    CK(cudaHostGetDevicePointer((void**) &ds, hs, 0));
    float *src, *dst;
    CK(cudaMalloc(&src, kN * 4));
    CK(cudaMemset(src, 0, kN * 4));
    CK(cudaMalloc(&dst, 4 * kN * 4));
    uint64_t* stamps;
    CK(cudaMalloc(&stamps, (size_t) kLayers * 4 * 8));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::printf("\n%-34s %9s %9s %9s %9s %11s %11s\n", "mode", "p50 us", "p90 us", "p99 us", "max us", "round ms",
                "CPU us p50");
    auto report = [&](const char* name, std::vector<double>& h, std::vector<double>& rms, std::vector<double>& busy) {
        std::printf("%-34s %9.1f %9.1f %9.1f %9.1f %11.3f %11.2f\n", name, pct(h, .5), pct(h, .9), pct(h, .99),
                    pct(h, 1.0), pct(rms, .5), pct(busy, .5));
    };

    for (int park = 0; park < 2; ++park) {
        // ---- graph modes, one per filler
        for (int fill : fillers) {
            hs->door.v = hs->ack.v = hs->quit.v = 0;
            Cpu cpu;
            cpu.s = hs;
            cpu.n_out = n_out;
            cpu.park = park;
            cpu.th = std::thread([&] { cpu.run(); });
            // one round's graph; the handoff numbers continue across rounds through a per-round base
            std::vector<cudaGraphExec_t> execs;
            auto build = [&](uint32_t base) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int l = 0; l < kLayers; ++l) {
                    k_publish<<<1, 256, 0, st>>>(ds, src, base + l + 1, stamps + 4 * l);
                    if (fill) k_filler<<<1, 32, 0, st>>>((uint64_t) fill * 1000);
                    k_wait<<<1, 32, 0, st>>>(ds, base + l + 1, stamps + 4 * l);
                    consume(st, ds, n_out, dst, stamps + 4 * l);
                }
                CK(cudaStreamEndCapture(st, &g));
                cudaGraphExec_t e;
                CK(cudaGraphInstantiate(&e, g, 0));
                CK(cudaGraphDestroy(g));
                return e;
            };
            std::vector<double> hand, exposed, round_ms;
            std::vector<uint64_t> h_st((size_t) kLayers * 4);
            for (int r = 0; r < rounds + 5; ++r) {
                const uint32_t base = (uint32_t) r * kLayers;
                cudaGraphExec_t e = build(base);   // rebuilt with its numbers (instantiation is off the clock)
                const auto t0 = std::chrono::steady_clock::now();
                if (park) cpu.wake(base + kLayers);
                CK(cudaGraphLaunch(e, st));
                CK(cudaStreamSynchronize(st));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                CK(cudaGraphExecDestroy(e));
                CK(cudaMemcpy(h_st.data(), stamps, h_st.size() * 8, cudaMemcpyDeviceToHost));
                if (r < 5) continue;   // warm-up
                round_ms.push_back(ms);
                for (int l = 0; l < kLayers; ++l) {
                    const uint64_t* s4 = &h_st[(size_t) 4 * l];
                    hand.push_back((s4[3] - s4[0]) / 1000.0);       // doorbell -> result read
                    exposed.push_back((s4[2] - s4[1]) / 1000.0);    // the wait kernel's spin
                }
            }
            hs->quit.v = 1;
            cpu.wake(~0u);
            cpu.th.join();
            char nm[96];
            if (!fill) {
                std::snprintf(nm, sizeof nm, "graph, CPU %s: doorbell->result", park ? "park" : "hot");
                report(nm, hand, round_ms, cpu.busy_us);
            } else {
                std::snprintf(nm, sizeof nm, "graph, CPU %s, filler %d us: exposed", park ? "park" : "hot", fill);
                report(nm, exposed, round_ms, cpu.busy_us);
            }
        }
        // ---- persistent
        {
            hs->door.v = hs->ack.v = hs->quit.v = 0;
            Cpu cpu;
            cpu.s = hs;
            cpu.n_out = n_out;
            cpu.park = park;
            cpu.th = std::thread([&] { cpu.run(); });
            std::vector<double> hand, round_ms;
            std::vector<uint64_t> h_st((size_t) kLayers * 4);
            for (int r = 0; r < rounds + 5; ++r) {
                const uint32_t base = (uint32_t) r * kLayers;
                const auto t0 = std::chrono::steady_clock::now();
                if (park) cpu.wake(base + kLayers);
                k_persistent<<<1, 256, 0, st>>>(ds, src, base, n_out, dst, stamps);
                CK(cudaStreamSynchronize(st));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                CK(cudaMemcpy(h_st.data(), stamps, h_st.size() * 8, cudaMemcpyDeviceToHost));
                if (r < 5) continue;
                round_ms.push_back(ms);
                for (int l = 0; l < kLayers; ++l) hand.push_back((h_st[4 * l + 3] - h_st[4 * l]) / 1000.0);
            }
            hs->quit.v = 1;
            cpu.wake(~0u);
            cpu.th.join();
            char nm[96];
            std::snprintf(nm, sizeof nm, "persistent, CPU %s", park ? "park" : "hot");
            report(nm, hand, round_ms, cpu.busy_us);
        }
    }
    // ---- host nodes: the CPU's work as graph host nodes (no spinning thread)
    {
        struct Ctx { Shared* s; int n_out; };
        static Ctx ctx{hs, n_out};
        auto fn = [](void* p) {
            Ctx* c = (Ctx*) p;
            float acc = 0;
            for (int i = 0; i < kN; ++i) acc += c->s->x[i];
            for (int i = 0; i < c->n_out; ++i) c->s->y[i] = acc * 1e-9f + (float) i;
        };
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < kLayers; ++l) {
            k_publish<<<1, 256, 0, st>>>(ds, src, l + 1, stamps + 4 * l);
            CK(cudaLaunchHostFunc(st, fn, &ctx));
            consume(st, ds, n_out, dst, stamps + 4 * l);
        }
        CK(cudaStreamEndCapture(st, &g));
        cudaGraphExec_t e;
        CK(cudaGraphInstantiate(&e, g, 0));
        std::vector<double> hand, round_ms, none;
        std::vector<uint64_t> h_st((size_t) kLayers * 4);
        for (int r = 0; r < rounds + 5; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CK(cudaMemcpy(h_st.data(), stamps, h_st.size() * 8, cudaMemcpyDeviceToHost));
            if (r < 5) continue;
            round_ms.push_back(ms);
            for (int l = 0; l < kLayers; ++l) hand.push_back((h_st[4 * l + 3] - h_st[4 * l]) / 1000.0);
        }
        report("graph host node (no spin)", hand, round_ms, none);
        CK(cudaGraphExecDestroy(e));
        CK(cudaGraphDestroy(g));
    }
    // ---- for scale: the same graph with no CPU at all (publish -> consume of the old result)
    {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < kLayers; ++l) {
            k_publish<<<1, 256, 0, st>>>(ds, src, 0, stamps + 4 * l);
            consume(st, ds, n_out, dst, stamps + 4 * l);
        }
        CK(cudaStreamEndCapture(st, &g));
        cudaGraphExec_t e;
        CK(cudaGraphInstantiate(&e, g, 0));
        std::vector<double> hand, round_ms, none;
        std::vector<uint64_t> h_st((size_t) kLayers * 4);
        for (int r = 0; r < rounds + 5; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CK(cudaMemcpy(h_st.data(), stamps, h_st.size() * 8, cudaMemcpyDeviceToHost));
            if (r < 5) continue;
            round_ms.push_back(ms);
            for (int l = 0; l < kLayers; ++l) hand.push_back((h_st[4 * l + 3] - h_st[4 * l]) / 1000.0);
        }
        report("no CPU (publish->consume only)", hand, round_ms, none);
    }
    return 0;
}
