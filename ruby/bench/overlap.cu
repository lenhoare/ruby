// ruby-overlap: does the CPU expert work fit inside a layer? 40 layers a round, each:
//   GPU: publish the activation + ring the doorbell -> F us of other work (a busy kernel standing in for the shared and
//        resident experts) -> wait for the ack -> read the CPU's result wide (16-byte loads, n/1024 blocks)
//   CPU: a coordinator thread sees the doorbell, runs that layer's CPU experts on the real expert pool (real experts of
//        the layer's types from the GGUF, RAM-resident), writes their outputs into mapped memory, acks
// The number of CPU experts a layer gets is drawn from the replay of Strata's code run (per window and layer:
// 0: 36.9%, 1: 44.8%, 2: 13.3%, 3: 3.5%, 4: 1.1%, 5: 0.4%), a fixed seed so every setting sees the same rounds.
// Optional --pcie MB: a concurrent stream copies that many MB a round host -> device (the PCIe expert stream), which
// competes with the pool for RAM bandwidth.
// Reported: the wait the GPU still sees after its F us (exposed), the CPU time a layer, and the round's cost over
// the same round with no CPU work.
//
// Usage: ruby-overlap model.gguf [--rounds 100] [--fillers 100,200,300,450] [--threads 4,6] [--pcie 21]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <immintrin.h>
#define NOMINMAX
#include <windows.h>

#include "../src/cpu/cpu_experts.hpp"
#include "../src/expert_policy.hpp"
#include "../src/gguf.hpp"
#include "../src/placement.hpp"
#include "../src/route_dump.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

constexpr int kLayers = 40, kN = 2048, kMaxCpu = 32;

struct alignas(128) Word { volatile uint32_t v; };
struct Shared {
    Word door, ack, quit;
    float x[kN];
    float y[kMaxCpu * kN];
};

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// stamps per layer: [0] doorbell, [1] wait start, [2] ack seen, [3] result read
__global__ void k_publish(Shared* s, const float* src, uint32_t val, uint64_t* st) {
    for (int i = threadIdx.x; i < kN; i += blockDim.x) s->x[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { st[0] = now_ns(); s->door.v = val; __threadfence_system(); }
}
__global__ void k_filler(uint64_t ns) {
    const uint64_t t0 = now_ns();
    while (now_ns() - t0 < ns) {}
}
__global__ void k_wait(const Shared* s, uint32_t val, uint64_t* st) {
    if (threadIdx.x == 0) {
        st[1] = now_ns();
        while (s->ack.v < val) {}
        __threadfence_system();
        st[2] = now_ns();
    }
}
__device__ unsigned int g_done = 0;
__global__ void k_consume(const Shared* s, int n_out, float* dst, uint64_t* st) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i < n_out) ((float4*) dst)[i] = __ldcv((const float4*) s->y + i);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&g_done, 1u) == gridDim.x - 1) { g_done = 0; st[3] = now_ns(); }
    }
}

__global__ void k_fetch(const int4* __restrict__ src, int4* __restrict__ dst, size_t n16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = __ldcv(src + i);
}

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
double qpc_us() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER q; QueryPerformanceFrequency(&q); return q; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return 1e6 * (double) t.QuadPart / (double) f.QuadPart;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: ruby-overlap model.gguf [--rounds 100] [--fillers 100,200,300,450] [--threads 4,6] [--pcie 21] [--routes dump.txt [--profile p.bin] [--policies strata,budget]]\n");
        return 2;
    }
    int rounds = 100;
    double pcie_mb = 0;
    std::string routes, profile = "D:/models/qw4-strata/expert-profile-40x256.bin";
    std::vector<std::string> policies{"strata", "budget"};
    bool fast = true, pin = false;   // the CPU pool: ruby's fast kernels; pinning (--pin) stalls in the real loop
    bool cpu_free = false;            // bound: the CPU acks without computing
    double cost_scale = 1.0;          // the budget's CPU cost model scaled (0.01: the CPU looks almost free)
    std::vector<int> fillers{100, 200, 300, 450}, threads{4, 6};
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool val = i + 1 < argc;
        if (a == "--rounds" && val) rounds = std::atoi(argv[++i]);
        else if (a == "--fillers" && val) fillers = ints(argv[++i]);
        else if (a == "--threads" && val) threads = ints(argv[++i]);
        else if (a == "--pcie" && val) pcie_mb = std::atof(argv[++i]);
        else if (a == "--routes" && val) routes = argv[++i];
        else if (a == "--slow") fast = false;
        else if (a == "--nopin") pin = false;
        else if (a == "--pin") pin = true;
        else if (a == "--cpu-free") cpu_free = true;
        else if (a == "--cost-scale" && val) cost_scale = std::atof(argv[++i]);
        else if (a == "--profile" && val) profile = argv[++i];
        else if (a == "--policies" && val) { std::stringstream ss(argv[++i]); std::string t; while (std::getline(ss, t, ',')) policies.push_back(t); }
    }
    ruby::Gguf g(argv[1]);
    g.map();
    struct Mats { ruby::cpu::ExpertMat gate, up, down; };
    std::vector<Mats> L(kLayers);
    for (int il = 0; il < kLayers; ++il) {
        auto m = [&](const char* w) {
            const auto& t = g.get("blk." + std::to_string(il) + ".ffn_" + w + "_exps.weight");
            return ruby::cpu::ExpertMat::of(t, g.data(t));
        };
        L[il] = {m("gate"), m("up"), m("down")};
    }
    // the plan: rounds x layers -> CPU expert ids (one entry per row: an expert serving two tokens is two) and the
    // bytes the PCIe stream copies. Synthetic (fixed seed, the replay's CPU-experts-a-layer histogram), or from Strata's
    // routing dump through the expert policy (strata: its fixed share; budget: ruby's per-layer budget at window W)
    struct Item { std::vector<int> cpu; int npcie = 0; size_t pcie_bytes = 0; };
    using Plan = std::vector<Item>;
    const auto lay = ruby::expert_layout(g, kLayers, 256);
    std::vector<ruby::Window> wins;
    if (!routes.empty()) {
        wins = ruby::read_route_dump(routes);
        rounds = (int) wins.size();
    }
    // the budget's CPU cost per layer, measured on the pool as it will run (threads[0], fast kernels and pinning per
    // the flags): fixed + per row, from 1- and 2-expert calls on experts cycled from RAM
    std::vector<ruby::PolicyParams::LayerCost> cpu_cost(kLayers);
    {
        ruby::cpu::ExpertPool cal(threads[0], pin);
        cal.set_fast(fast);
        cal.set_spin(true);
        std::vector<float> xf(kN, 0.01f), out(2 * kN);
        for (int l = 0; l < kLayers; ++l) {
            {   // fault the calibration experts in first (the run's experts are in RAM)
                volatile uint64_t sink = 0;
                for (int e = 0; e < 64; ++e)
                    for (const auto* m : {&L[l].gate, &L[l].up, &L[l].down})
                        for (size_t k = 0; k < m->expert_bytes; k += 4096) sink += m->base[(size_t) e * m->expert_bytes + k];
            }
            auto med = [&](int n) {
                std::vector<double> v;
                for (int r = 0; r < 24; ++r) {
                    int ids[2] = {(r * 2) % 64, (r * 2 + 1) % 64};
                    const double t0 = qpc_us();
                    cal.ffn(L[l].gate, L[l].up, L[l].down, xf.data(), ids, n, out.data());
                    if (r >= 4) v.push_back(qpc_us() - t0);
                }
                return pct(v, .5);
            };
            const double t1 = med(1), t2 = med(2);
            cpu_cost[l].cpu_row = (float) std::max(1.0, t2 - t1);
            cpu_cost[l].cpu_fixed = (float) std::max(0.0, t1 - (t2 - t1));
        }
        cal.set_spin(false);
        double f = 0, r = 0;
        for (const auto& c : cpu_cost) { f += c.cpu_fixed; r += c.cpu_row; }
        std::printf("CPU cost (measured, %d threads, %s kernels, %s): fixed %.0f + %.0f us a row on average over layers\n",
                    threads[0], fast ? "fast" : "ggml", pin ? "pinned" : "unpinned", f / kLayers, r / kLayers);
    }
    auto make_plan = [&](const std::string& pol_name, int W) {
        Plan plan((size_t) (rounds + 3) * kLayers);
        if (routes.empty()) {
            std::mt19937 rng(11);
            const double cdf[] = {0.369, 0.817, 0.950, 0.985, 0.996, 1.0};
            for (auto& p : plan) {
                const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                int n = 0;
                while (n < 5 && u > cdf[n]) ++n;
                std::vector<int> all(256);
                for (int e = 0; e < 256; ++e) all[e] = e;
                std::shuffle(all.begin(), all.end(), rng);
                p.cpu.assign(all.begin(), all.begin() + n);
            }
            return plan;
        }
        ruby::PolicyParams pp;
        pp.swap_lag = 1;
        pp.budget = pol_name == "budget";
        pp.window_us = (float) W;
        pp.cost = cpu_cost;
        for (auto& c : pp.cost) { c.cpu_fixed *= (float) cost_scale; c.cpu_row *= (float) cost_scale; }
        for (int l = 0; l < kLayers; ++l) pp.cost[l].pcie_expert = (float) (lay.bytes_per_expert[l] / 24.6e3);
        ruby::ExpertPolicy pol(kLayers, 256, ruby::read_strata_profile(profile, kLayers, 256), 5644, pp);
        std::vector<ruby::Where> where;
        for (int r = 0; r < rounds; ++r) {
            for (const auto& lw : wins[r]) {
                pol.dispatch(lw.layer, lw.routed, where);
                Item& it = plan[(size_t) (r + 3) * kLayers + lw.layer];   // rounds 0-2: warm-up, empty
                for (size_t q = 0; q < where.size(); ++q) {
                    if (where[q] == ruby::Where::Cpu)
                        for (int k = 0; k < lw.routed[q].rows && (int) it.cpu.size() < kMaxCpu; ++k) it.cpu.push_back(lw.routed[q].expert);
                    if (where[q] == ruby::Where::Pcie) { ++it.npcie; it.pcie_bytes += lay.bytes_per_expert[lw.layer]; }
                }
            }
            pol.tick();
        }
        // the warm-up rounds repeat the first measured ones
        for (int r = 0; r < 3; ++r)
            for (int l = 0; l < kLayers; ++l) plan[(size_t) r * kLayers + l] = plan[(size_t) (r + 3) * kLayers + l];
        return plan;
    };
    size_t touched = 0;
    {   // fault in every expert any plan can give the CPU (all routed experts when replaying routes)
        volatile uint64_t sink = 0;
        std::vector<char> seen((size_t) kLayers * 256, 0);
        auto touch = [&](int il, int e) {
            if (seen[(size_t) il * 256 + e]) return;
            seen[(size_t) il * 256 + e] = 1;
            for (const auto* m : {&L[il].gate, &L[il].up, &L[il].down}) {
                const uint8_t* b = m->base + (size_t) e * m->expert_bytes;
                for (size_t k = 0; k < m->expert_bytes; k += 4096) sink += b[k];
                touched += m->expert_bytes;
            }
        };
        if (routes.empty()) {
            const Plan p0 = make_plan("", 0);
            for (size_t i = 0; i < p0.size(); ++i) for (int e : p0[i].cpu) touch((int) (i % kLayers), e);
        } else {
            for (const auto& w : wins) for (const auto& lw : w) for (const auto& r : lw.routed) touch(lw.layer, r.expert);
        }
    }
    double mean_n = 0;
    {
        const Plan p0 = make_plan(policies[0], fillers[0]);
        for (auto& p : p0) mean_n += p.cpu.size();
        mean_n /= p0.size();
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s (%s); %d rounds x %d layers, %.2f CPU rows a layer (first policy) (%.0f MiB of experts in RAM); "
                "PCIe stream %.0f MB a round\n", prop.name, prop.tccDriver ? "TCC" : "WDDM", rounds, kLayers, mean_n,
                touched / 1048576.0, pcie_mb);

    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    Shared* hs;
    CK(cudaHostAlloc(&hs, sizeof(Shared), cudaHostAllocMapped));
    std::memset(hs, 0, sizeof(Shared));
    Shared* ds;
    CK(cudaHostGetDevicePointer((void**) &ds, hs, 0));
    float *src, *dst;
    CK(cudaMalloc(&src, kN * 4));
    CK(cudaMemset(src, 0, kN * 4));
    CK(cudaMalloc(&dst, kMaxCpu * kN * 4));
    uint64_t* stamps;
    CK(cudaMalloc(&stamps, (size_t) kLayers * 4 * 8));
    cudaStream_t st, sp;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sp, cudaStreamNonBlocking));
    void *pin_src = nullptr, *dev_dst = nullptr;
    const size_t pcie_bytes = (size_t) (pcie_mb * 1e6);
    if (pcie_bytes) {
        CK(cudaHostAlloc(&pin_src, pcie_bytes, cudaHostAllocDefault));
        std::memset(pin_src, 1, pcie_bytes);
        CK(cudaMalloc(&dev_dst, pcie_bytes));
    }

    void *pin_exp = nullptr, *dev_exp = nullptr;   // the PCIe share's copies: up to 32 MB a layer
    CK(cudaHostAlloc(&pin_exp, 32u << 20, cudaHostAllocMapped));
    std::memset(pin_exp, 1, 32u << 20);
    void* pin_exp_dev;
    CK(cudaHostGetDevicePointer(&pin_exp_dev, pin_exp, 0));
    CK(cudaMalloc(&dev_exp, 32u << 20));
    cudaEvent_t ev_fork, ev_join;
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    std::printf("\n%-7s %7s %7s | %8s %8s %8s %8s | %9s %9s | %9s %9s %9s %7s\n", "policy", "filler", "threads", "exp p50", "exp p90",
                "exp p99", "exp max", "CPU p50", "CPU p99", "round ms", "base ms", "cost ms", ">100us");
    std::printf("(cost ms: mean over rounds of round - the same round with no CPU or PCIe work)\n");
    for (int nt : threads) {
        ruby::cpu::ExpertPool pool(nt, pin);
        pool.set_fast(fast);
        for (int fill : fillers)
        for (const std::string& pol_name : (routes.empty() ? std::vector<std::string>{"synth"} : policies)) {
            const Plan plan = make_plan(pol_name, fill);
            // the round's graph: the CPU results read back are sized per layer, so a graph per round
            hs->door.v = hs->ack.v = hs->quit.v = 0;
            std::atomic<int> round_idx{0};
            std::vector<double> cpu_us;
            std::thread coord([&] {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                std::vector<float> out(kMaxCpu * kN);
                uint32_t served = 0;
                for (;;) {
                    const uint32_t want = served + 1;
                    while (hs->door.v < want) {
                        if (hs->quit.v) return;
                        _mm_pause();
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const double t0 = qpc_us();
                    const size_t idx = (size_t) (want - 1);   // round r, layer l = want-1 = r*40 + l
                    const auto& ids = plan[idx % plan.size()].cpu;
                    const int il = (int) (idx % kLayers);
                    if (!ids.empty() && !cpu_free)
                        pool.ffn(L[il].gate, L[il].up, L[il].down, (const float*) hs->x, ids.data(), (int) ids.size(),
                                 hs->y);
                    std::atomic_thread_fence(std::memory_order_release);
                    hs->ack.v = want;
                    if (!ids.empty()) cpu_us.push_back(qpc_us() - t0);
                    served = want;
                }
            });
            auto build = [&](int r, bool with_cpu) {
                cudaGraph_t gr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int l = 0; l < kLayers; ++l) {
                    const uint32_t v = (uint32_t) (r * kLayers + l + 1);
                    const Item& it = plan[((size_t) r * kLayers + l) % plan.size()];
                    const int n = (int) it.cpu.size();
                    const bool hand = with_cpu && n > 0;   // no CPU expert in this layer: no handoff at all
                    const bool copy = with_cpu && it.npcie > 0;
                    if (hand) k_publish<<<1, 256, 0, st>>>(ds, src, v, stamps + 4 * l);
                    // the PCIe share, from the router on, beside the GPU's own work: a kernel reading mapped pinned memory
                    // (a graph memcpy node does not overlap under WDDM), launched after the main stream's work (a
                    // side-branch grid launched first holds back the main branch's kernel until it ends)
                    if (copy) CK(cudaEventRecord(ev_fork, st));
                    k_filler<<<1, 32, 0, st>>>((uint64_t) fill * 1000);
                    if (copy) {
                        CK(cudaStreamWaitEvent(sp, ev_fork, 0));
                        k_fetch<<<16, 256, 0, sp>>>((const int4*) pin_exp_dev, (int4*) dev_exp, it.pcie_bytes / 16);
                        CK(cudaEventRecord(ev_join, sp));
                    }
                    if (copy) {   // then the staged experts' compute (5 us each)
                        CK(cudaStreamWaitEvent(st, ev_join, 0));
                        k_filler<<<1, 32, 0, st>>>((uint64_t) it.npcie * 5000);
                    }
                    if (hand) {
                        k_wait<<<1, 32, 0, st>>>(ds, v, stamps + 4 * l);
                        k_consume<<<std::max(1, n * kN / 1024), 256, 0, st>>>(ds, n * kN, dst, stamps + 4 * l);
                    }
                }
                CK(cudaStreamEndCapture(st, &gr));
                cudaGraphExec_t e;
                CK(cudaGraphInstantiate(&e, gr, 0));
                CK(cudaGraphDestroy(gr));
                return e;
            };
            auto launch = [&](cudaGraphExec_t e) {
                const auto t0 = std::chrono::steady_clock::now();
                if (pcie_bytes) CK(cudaMemcpyAsync(dev_dst, pin_src, pcie_bytes, cudaMemcpyHostToDevice, sp));
                CK(cudaGraphLaunch(e, st));
                CK(cudaStreamSynchronize(st));
                if (pcie_bytes) CK(cudaStreamSynchronize(sp));
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            };
            std::vector<double> exposed, round_ms, base_ms;
            std::vector<uint64_t> h((size_t) kLayers * 4);
            int stalls = 0;
            pool.set_spin(true);
            for (int r = 0; r < rounds + 3; ++r) {
                cudaGraphExec_t e = build(r, true);
                const double ms = launch(e);
                CK(cudaGraphExecDestroy(e));
                CK(cudaMemcpy(h.data(), stamps, h.size() * 8, cudaMemcpyDeviceToHost));
                if (r < 3) continue;
                round_ms.push_back(ms);
                for (int l = 0; l < kLayers; ++l) {
                    if (plan[((size_t) r * kLayers + l) % plan.size()].cpu.empty()) continue;
                    const double x = (h[4 * l + 2] - h[4 * l + 1]) / 1000.0;
                    exposed.push_back(x);
                    stalls += x > 100;
                }
            }
            pool.set_spin(false);
            hs->quit.v = 1;
            coord.join();
            for (int r = 3; r < rounds + 3; ++r) {   // the same rounds without the CPU or PCIe: the base
                cudaGraphExec_t e = build(r, false);
                base_ms.push_back(launch(e));
                CK(cudaGraphExecDestroy(e));
            }
            const double rm = pct(round_ms, .5), bm = pct(base_ms, .5);
            double cost = 0;
            for (size_t i = 0; i < round_ms.size(); ++i) cost += round_ms[i] - base_ms[i];
            cost /= round_ms.size();
            std::printf("%-7s %4d us %7d | %8.1f %8.1f %8.1f %8.1f | %8.1fus %8.1fus | %9.3f %9.3f %9.3f %7d\n", pol_name.c_str(), fill, nt,
                        pct(exposed, .5), pct(exposed, .9), pct(exposed, .99), pct(exposed, 1), pct(cpu_us, .5),
                        pct(cpu_us, .99), rm, bm, cost, stalls);
        }
    }
    return 0;
}
