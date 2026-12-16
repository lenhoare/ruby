// ruby.cpp CPU expert path: routed experts that are not resident in VRAM run on the CPU, from host memory.
// The arithmetic is llama.cpp's CPU backend bit for bit (ggml_port.c): x quantized to Q8_K once, gate and up rows by
// ggml's AVX2 vec_dot kernels, ggml's AVX2 SwiGLU, its output quantized to Q8_K, down rows. Outputs are the experts'
// unweighted down projections; the router weights and the sum are applied by the caller (on the GPU, as llama.cpp).
// Rows are split across a small thread pool; each row's result does not depend on the split.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "../gguf.hpp"

namespace ruby::cpu {

bool supported(GType t);   // a type the CPU path has a kernel for

// one expert tensor [ncols, nrows, n_expert] in host memory
struct ExpertMat {
    GType type{};
    const uint8_t* base = nullptr;   // expert 0
    size_t expert_bytes = 0, row_bytes = 0;
    int64_t nrows = 0, ncols = 0;
    static ExpertMat of(const GTensor& t, const uint8_t* host);
};

class ExpertPool {
public:
    // threads in all, the calling thread included; pin: the workers one per physical core (then hyperthreads),
    // leaving the first core free; the calling thread is not pinned (it may share a core with a host thread that
    // spins on the GPU, and two threads pinned to one logical processor time-slice in 15 ms quanta)
    explicit ExpertPool(int n_threads, bool pin = false);
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    // the FFN of experts ids[0..n) on x [gate.ncols]: out [n][down.nrows], unweighted.
    // Intermediates (gate, up, swiglu outputs: [n][gate.nrows] each) are kept for checks.
    void ffn(const ExpertMat& gate, const ExpertMat& up, const ExpertMat& down, const float* x, const int* ids, int n,
             float* out);
    const std::vector<float>& last_gate() const { return g_; }
    const std::vector<float>& last_up() const { return u_; }
    const std::vector<float>& last_swiglu() const { return h_; }
    int threads() const { return (int) workers_.size() + 1; }
    // spin mode (inside a decode round): idle workers busy-wait for the next job instead of sleeping, so a call does
    // not pay a thread wake-up; off between rounds
    void set_spin(bool on) { spin_.store(on); }
    // Windows thread priority for the workers (applied by each worker when it next wakes)
    void set_priority(int p) { prio_.store(p); }
    // ruby's faster kernels (src/cpu/rbx_fast.inc) for the types they win on; bit-exact either way; default on
    void set_fast(bool on) { fast_ = on; }

private:
    // run job(i) for i in [0, n) on every thread; returns when all are done
    void parallel(int64_t n, const std::function<void(int64_t)>& job);
    void worker();

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> spin_{false};
    std::atomic<int> prio_{-100};
    bool fast_ = true;
    bool pin_ = false;
    std::vector<int> order_;
    bool quit_ = false;
    const std::function<void(int64_t)>* job_ = nullptr;
    int64_t n_jobs_ = 0;
    std::atomic<int64_t> next_{0};
    std::atomic<int> busy_{0};
    // the claim counter, tagged: (job generation << 32) | next index. A worker claims an index only while the tag is
    // its job's, so parallel() returns once every INDEX is done (done_ == n) without waiting for workers that never
    // woke for the job: one descheduled worker no longer stalls the layer (RUBY_POOL_OLD=1: the old barrier)
    std::atomic<uint64_t> claim_{0};
    std::atomic<int64_t> done_{0};
    uint32_t jgen_ = 0;
    bool old_barrier_ = false;

    std::vector<uint8_t> xq_, hq_;   // Q8_K images of x and of each expert's SwiGLU output
    std::vector<float> g_, u_, h_;
};

}  // namespace ruby::cpu
