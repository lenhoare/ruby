// lbench: what does launching a ~1,400-node graph cost on this card under WDDM, and which launch method avoids it?
//   host  : cudaGraphLaunch from the host, graph built once, never touched
//   patch : the same, but SetParams on every kernel node before each launch (what a "patching" engine pays)
//   devexe: graph instantiated for device launch, launched from the host
//   tail  : device-launch graph whose last kernel tail-relaunches itself K times (one host launch in total)
//   while : WHILE conditional node around the body graph, K iterations (one host launch in total)
// Reported per round: host time inside the launch call(s) and GPU/wall time.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

template <int P> struct Pad { int id; char b[P]; };

template <int P> __global__ void knode(Pad<P> p, int* sink) {
    if (p.id < 0) sink[threadIdx.x] = p.b[threadIdx.x % P];   // never true: keeps the params live
}
__global__ void while_ctl(int* counter, cudaGraphConditionalHandle h) {
    if (threadIdx.x == 0) cudaGraphSetConditional(h, --*counter > 0);
}
__global__ void tail_ctl(int* counter) {
    if (threadIdx.x == 0 && --*counter > 0) cudaGraphLaunch(cudaGetCurrentGraphExec(), cudaStreamGraphTailLaunch);
}

struct Shape { int n; bool fork; };
static constexpr int kGrid = 28, kBlock = 128;

// Records n kernel nodes on s0 (with a 3-node branch on s1 every 10 nodes when fork) into the capture under way.
template <int P> static void record_nodes(const Shape& sh, cudaStream_t s0, cudaStream_t s1, cudaEvent_t* ev, int* sink) {
    Pad<P> p{}; p.id = 1;
    int i = 0, e = 0;
    while (i < sh.n) {
        if (sh.fork && i % 10 == 0 && i + 10 <= sh.n) {
            CK(cudaEventRecord(ev[e], s0)); CK(cudaStreamWaitEvent(s1, ev[e], 0)); ++e;
            for (int k = 0; k < 3; ++k) knode<P><<<kGrid, kBlock, 0, s1>>>(p, sink);
            for (int k = 0; k < 7; ++k) knode<P><<<kGrid, kBlock, 0, s0>>>(p, sink);
            CK(cudaEventRecord(ev[e], s1)); CK(cudaStreamWaitEvent(s0, ev[e], 0)); ++e;
            i += 10;
        } else { knode<P><<<kGrid, kBlock, 0, s0>>>(p, sink); ++i; }
    }
}

struct Ctx { cudaStream_t s0, s1, s2; std::vector<cudaEvent_t> ev; int* sink; int* counter; };

template <int P> static cudaGraph_t capture(Ctx& c, const Shape& sh, int extra /*0 none, 1 tail_ctl*/) {
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(c.s0, cudaStreamCaptureModeThreadLocal));
    record_nodes<P>(sh, c.s0, c.s1, c.ev.data(), c.sink);
    if (extra == 1) tail_ctl<<<1, 32, 0, c.s0>>>(c.counter);
    CK(cudaStreamEndCapture(c.s0, &g));
    return g;
}

struct Stat { double med, p90; };
static Stat stat(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 9 / 10)]};
}

static void set_counter(Ctx& c, int k) { CK(cudaMemcpy(c.counter, &k, 4, cudaMemcpyHostToDevice)); }

template <int P> static void run(Ctx& c, const Shape& sh, int K) {
    const char* shape = sh.fork ? "fork" : "chain";
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto gpu_ms = [&] { float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return (double)ms; };
    auto line = [&](const char* how, double host_us, double gpu_us, double wall_us) {
        std::printf("%-6s n=%4d args=%3d %-5s  host %8.1f us  (%5.2f us/node)  gpu %8.1f us  wall %8.1f us\n",
                    how, sh.n, (int)sizeof(Pad<P>), shape, host_us, host_us / sh.n, gpu_us, wall_us);
        std::fflush(stdout);
    };

    // --- host launch: isolated (queue empty), then back-to-back K
    cudaGraph_t g = capture<P>(c, sh, 0);
    size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn));
    cudaGraphExec_t x; CK(cudaGraphInstantiateWithFlags(&x, g, 0)); CK(cudaGraphUpload(x, c.s0)); CK(cudaStreamSynchronize(c.s0));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(x, c.s0));
    CK(cudaStreamSynchronize(c.s0));
    {
        std::vector<double> h, gp, w;
        for (int i = 0; i < 30; ++i) {
            auto t = clk::now();
            CK(cudaEventRecord(e0, c.s0));
            auto tl = clk::now(); CK(cudaGraphLaunch(x, c.s0)); h.push_back(us_since(tl));
            CK(cudaEventRecord(e1, c.s0)); CK(cudaStreamSynchronize(c.s0)); w.push_back(us_since(t));
            gp.push_back(gpu_ms() * 1e3);
        }
        line("host", stat(h).med, stat(gp).med, stat(w).med);
        std::vector<double> hb; auto t = clk::now(); CK(cudaEventRecord(e0, c.s0));
        for (int i = 0; i < K; ++i) { auto tl = clk::now(); CK(cudaGraphLaunch(x, c.s0)); hb.push_back(us_since(tl)); }
        CK(cudaEventRecord(e1, c.s0)); CK(cudaStreamSynchronize(c.s0));
        double wall = us_since(t);
        line("hostK", stat(hb).med, gpu_ms() * 1e3 / K, wall / K);
    }

    // --- patch: SetParams on every kernel node, then launch
    {
        std::vector<cudaGraphNode_t> nodes(nn); CK(cudaGraphGetNodes(g, nodes.data(), &nn));
        std::vector<cudaGraphNode_t> kn; std::vector<cudaKernelNodeParams> kp;
        for (auto n : nodes) { cudaGraphNodeType ty; CK(cudaGraphNodeGetType(n, &ty));
            if (ty == cudaGraphNodeTypeKernel) { cudaKernelNodeParams p; CK(cudaGraphKernelNodeGetParams(n, &p)); kn.push_back(n); kp.push_back(p); } }
        Pad<P> np{}; np.id = 2; void* args[2] = {&np, &c.sink};
        std::vector<double> hs, hl, gp;
        for (int i = 0; i < 20; ++i) {
            np.id = 2 + i;
            auto t = clk::now();
            for (size_t k = 0; k < kn.size(); ++k) { auto p = kp[k]; p.kernelParams = args; CK(cudaGraphExecKernelNodeSetParams(x, kn[k], &p)); }
            hs.push_back(us_since(t));
            CK(cudaEventRecord(e0, c.s0));
            auto tl = clk::now(); CK(cudaGraphLaunch(x, c.s0)); hl.push_back(us_since(tl));
            CK(cudaEventRecord(e1, c.s0)); CK(cudaStreamSynchronize(c.s0)); gp.push_back(gpu_ms() * 1e3);
        }
        std::printf("patch  n=%4d args=%3d %-5s  setparams %8.1f us  then launch %8.1f us  gpu %8.1f us\n",
                    sh.n, (int)sizeof(Pad<P>), shape, stat(hs).med, stat(hl).med, stat(gp).med);
        std::fflush(stdout);
    }
    CK(cudaGraphExecDestroy(x)); CK(cudaGraphDestroy(g));

    // --- device-launch graph: launched from the host, and tail-relaunching itself K times
    {
        cudaGraph_t gd = capture<P>(c, sh, 1);
        cudaGraphExec_t xd;
        cudaError_t ie = cudaGraphInstantiateWithFlags(&xd, gd, cudaGraphInstantiateFlagDeviceLaunch);
        if (ie != cudaSuccess) { std::printf("devexe n=%4d: instantiate failed: %s\n", sh.n, cudaGetErrorString(ie)); cudaGetLastError(); }
        else {
            CK(cudaGraphUpload(xd, c.s0)); CK(cudaStreamSynchronize(c.s0));
            std::vector<double> h, gp, w;
            for (int i = 0; i < 20; ++i) {
                set_counter(c, 1);
                auto t = clk::now(); CK(cudaEventRecord(e0, c.s0));
                auto tl = clk::now(); CK(cudaGraphLaunch(xd, c.s0)); h.push_back(us_since(tl));
                CK(cudaEventRecord(e1, c.s0)); CK(cudaStreamSynchronize(c.s0)); w.push_back(us_since(t)); gp.push_back(gpu_ms() * 1e3);
            }
            line("devexe", stat(h).med, stat(gp).med, stat(w).med);
            set_counter(c, K);
            auto t = clk::now(); CK(cudaEventRecord(e0, c.s0));
            auto tl = clk::now(); CK(cudaGraphLaunch(xd, c.s0)); double hl = us_since(tl);
            CK(cudaEventRecord(e1, c.s0)); CK(cudaStreamSynchronize(c.s0)); double wall = us_since(t);
            int left = -1; CK(cudaMemcpy(&left, c.counter, 4, cudaMemcpyDeviceToHost));
            std::printf("tail   n=%4d args=%3d %-5s  host %8.1f us once for K=%d  gpu %8.1f us/round  wall %8.1f us/round  (counter left %d)\n",
                        sh.n, (int)sizeof(Pad<P>), shape, hl, K, gpu_ms() * 1e3 / K, wall / K, left);
            std::fflush(stdout);
            CK(cudaGraphExecDestroy(xd));
        }
        CK(cudaGraphDestroy(gd));
    }

    // --- WHILE node around the body, K iterations per host launch
    {
        cudaGraph_t outer; CK(cudaGraphCreate(&outer, 0));
        cudaGraphConditionalHandle h; CK(cudaGraphConditionalHandleCreate(&h, outer, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams cp{}; cp.type = cudaGraphNodeTypeConditional; cp.conditional.handle = h;
        cp.conditional.type = cudaGraphCondTypeWhile; cp.conditional.size = 1;
        cudaGraphNode_t loop; CK(cudaGraphAddNode(&loop, outer, nullptr, nullptr, 0, &cp));
        cudaGraph_t body = cp.conditional.phGraph_out[0];
        CK(cudaStreamBeginCaptureToGraph(c.s2, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        record_nodes<P>(sh, c.s2, c.s1, c.ev.data(), c.sink);
        while_ctl<<<1, 32, 0, c.s2>>>(c.counter, h);
        cudaGraph_t cap; CK(cudaStreamEndCapture(c.s2, &cap));
        cudaGraphExec_t xw; CK(cudaGraphInstantiateWithFlags(&xw, outer, 0)); CK(cudaGraphUpload(xw, c.s0)); CK(cudaStreamSynchronize(c.s0));
        set_counter(c, 3); CK(cudaGraphLaunch(xw, c.s0)); CK(cudaStreamSynchronize(c.s0));
        std::vector<double> hv, gv, wv;
        for (int r = 0; r < 5; ++r) {
            set_counter(c, K);
            auto t = clk::now(); CK(cudaEventRecord(e0, c.s0));
            auto tl = clk::now(); CK(cudaGraphLaunch(xw, c.s0)); hv.push_back(us_since(tl));
            CK(cudaEventRecord(e1, c.s0)); CK(cudaStreamSynchronize(c.s0)); wv.push_back(us_since(t) / K);
            gv.push_back(gpu_ms() * 1e3 / K);
        }
        int left = -1; CK(cudaMemcpy(&left, c.counter, 4, cudaMemcpyDeviceToHost));
        std::printf("while  n=%4d args=%3d %-5s  host %8.1f us once for K=%d  gpu %8.1f us/round  wall %8.1f us/round  (counter left %d)\n",
                    sh.n, (int)sizeof(Pad<P>), shape, stat(hv).med, K, stat(gv).med, stat(wv).med, left);
        std::fflush(stdout);
        CK(cudaGraphExecDestroy(xw)); CK(cudaGraphDestroy(outer));
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    std::printf("\n");
}

int main(int argc, char** argv) {
    int K = argc > 1 ? std::atoi(argv[1]) : 50;
    if (argc > 2 && !std::freopen(argv[2], "w", stdout)) return 2;   // nsys swallows stdout on Windows
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int drv = 0; CK(cudaDriverGetVersion(&drv));
    std::printf("%s  SM%d%d  driver CUDA %d  K=%d  grid %dx%d per node\n\n", pr.name, pr.major, pr.minor, drv, K, kGrid, kBlock);
    Ctx c;
    CK(cudaStreamCreateWithFlags(&c.s0, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&c.s1, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&c.s2, cudaStreamNonBlocking));
    c.ev.resize(400); for (auto& e : c.ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaMalloc(&c.sink, 4096)); CK(cudaMalloc(&c.counter, 4));
    for (int n : {350, 1400}) {
        run<252>(c, {n, true}, K);
        run<4>(c, {n, true}, K);
        run<252>(c, {n, false}, K);
        run<4>(c, {n, false}, K);
    }
    return 0;
}
