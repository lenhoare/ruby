// ruby.cpp CPU expert path (see cpu_experts.hpp).
#include "cpu_experts.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <immintrin.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

extern "C" {   // ggml_port.c (generated from the reference ggml)
typedef void (*rbx_vec_dot_t)(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by, int nrc);
void rbx_vec_dot_q4_K_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq2_xxs_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq2_xs_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq2_s_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq3_xxs_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq3_s_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq1_s_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_vec_dot_iq1_m_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void rbx_quantize_row_q8_K(const float* x, void* y, int64_t k);
// rbx_fast.inc: faster kernels, bit-exact against the ones above, many rows a call
typedef void (*rbx_rows_t)(int n, float* s, const void* vx, size_t bx, const void* vy, int nr);
void rbx_rows_iq3_s_g1(int, float*, const void*, size_t, const void*, int);
void rbx_rows_iq3_xxs_g1(int, float*, const void*, size_t, const void*, int);
void rbx_rows_iq2_xs_g1(int, float*, const void*, size_t, const void*, int);
void rbx_vec_swiglu_f32(int n, float* y, const float* x, const float* g);
}

namespace ruby::cpu {

namespace {

constexpr int kQK = 256;
constexpr size_t kQ8KBlock = 4 + kQK + 2 * (kQK / 16);   // block_q8_K: float d, int8 qs[256], int16 bsums[16]
constexpr int64_t kRowsPerJob = 16;

rbx_vec_dot_t dot_of(GType t) {
    switch (t) {
        case GType::Q4_K: return rbx_vec_dot_q4_K_q8_K;
        case GType::IQ2_XXS: return rbx_vec_dot_iq2_xxs_q8_K;
        case GType::IQ2_XS: return rbx_vec_dot_iq2_xs_q8_K;
        case GType::IQ2_S: return rbx_vec_dot_iq2_s_q8_K;
        case GType::IQ3_XXS: return rbx_vec_dot_iq3_xxs_q8_K;
        case GType::IQ3_S: return rbx_vec_dot_iq3_s_q8_K;
        case GType::IQ1_S: return rbx_vec_dot_iq1_s_q8_K;
        case GType::IQ1_M: return rbx_vec_dot_iq1_m_q8_K;
        default: return nullptr;
    }
}

// the faster kernel for a type, where one beats ggml's (ruby-cpukern, results/cpukern.txt)
rbx_rows_t fast_of(GType t) {
    switch (t) {
        case GType::IQ3_S: return rbx_rows_iq3_s_g1;
        case GType::IQ3_XXS: return rbx_rows_iq3_xxs_g1;
        case GType::IQ2_XS: return rbx_rows_iq2_xs_g1;
        default: return nullptr;
    }
}

// nr consecutive rows of bx bytes against one Q8_K vector
inline void rows(rbx_vec_dot_t dot, rbx_rows_t fast, int n, float* s, const uint8_t* w, size_t bx, const void* y, int nr) {
    if (fast) { fast(n, s, w, bx, y, nr); return; }
    for (int r = 0; r < nr; ++r) dot(n, s + r, 0, w + (size_t) r * bx, 0, y, 0, 1);
}

}  // namespace

bool supported(GType t) { return dot_of(t) != nullptr; }

ExpertMat ExpertMat::of(const GTensor& t, const uint8_t* host) {
    ExpertMat m;
    m.type = t.type;
    m.base = host;
    m.ncols = t.ne[0];
    m.nrows = t.ne[1];
    m.expert_bytes = t.nbytes / (size_t) t.ne[2];
    m.row_bytes = m.expert_bytes / (size_t) m.nrows;
    return m;
}

namespace {
// per physical core, the mask of its logical processors (both hyperthreads)
std::vector<uint64_t> core_masks() {
    std::vector<uint64_t> m;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (GetLogicalProcessorInformation(info.data(), &len))
        for (const auto& e : info)
            if (e.Relationship == RelationProcessorCore) m.push_back((uint64_t) e.ProcessorMask);
#endif
    return m;
}
// logical processors ordered one per physical core first, then their hyperthread siblings
std::vector<int> core_order() {
    std::vector<int> first, second;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (GetLogicalProcessorInformation(info.data(), &len))
        for (const auto& e : info) {
            if (e.Relationship != RelationProcessorCore) continue;
            bool seen = false;
            for (int b = 0; b < 64; ++b)
                if (e.ProcessorMask & (1ull << b)) { (seen ? second : first).push_back(b); seen = true; }
        }
#endif
    first.insert(first.end(), second.begin(), second.end());
    return first;
}
void pin_to(int logical) {
#ifdef _WIN32
    if (logical >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << logical);
#endif
}
}  // namespace

ExpertPool::ExpertPool(int n_threads, bool pin) : pin_(pin) {
    old_barrier_ = std::getenv("RUBY_POOL_OLD") && std::atoi(std::getenv("RUBY_POOL_OLD")) != 0;
    // worker i runs on physical core i (either of its hyperthreads, so the OS can still move it off a logical
    // processor something else wants), at raised priority; core 0 is left to the caller and the host threads
    const std::vector<uint64_t> cores = pin ? core_masks() : std::vector<uint64_t>{};
    for (int i = 1; i < std::max(1, n_threads); ++i)
        workers_.emplace_back([this, i, cores] {
#ifdef _WIN32
            if (!cores.empty()) {
                SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) cores[(size_t) i % cores.size()]);
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            }
#endif
            worker();
        });
}

ExpertPool::~ExpertPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
        ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ExpertPool::worker() {
    uint64_t seen = 0;
    int prio_applied = -100;
    for (;;) {
#ifdef _WIN32
        if (const int p = prio_.load(std::memory_order_relaxed); p != prio_applied && p != -100) {
            SetThreadPriority(GetCurrentThread(), p);
            prio_applied = p;
        }
#endif
        const std::function<void(int64_t)>* job;
        int64_t n;
        uint32_t jg;
        while (spin_.load(std::memory_order_relaxed) && gen_.load(std::memory_order_acquire) == seen) _mm_pause();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return gen_.load() != seen; });
            seen = gen_.load();
            if (quit_) return;
            job = job_;
            n = n_jobs_;
            jg = jgen_;
        }
        if (old_barrier_) {
            for (int64_t i; (i = next_.fetch_add(1)) < n;) (*job)(i);
            busy_.fetch_sub(1);
            continue;
        }
        // (job stays valid while this worker holds an unfinished claim: parallel() waits for done_ == n)
        for (;;) {
            uint64_t v = claim_.load(std::memory_order_acquire);
            if ((uint32_t) (v >> 32) != jg || (int64_t) (uint32_t) v >= n) break;
            if (!claim_.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) continue;
            (*job)((int64_t) (uint32_t) v);
            done_.fetch_add(1, std::memory_order_release);
        }
    }
}

void ExpertPool::parallel(int64_t n, const std::function<void(int64_t)>& job) {

    if (old_barrier_) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &job;
            n_jobs_ = n;
            next_ = 0;
            busy_ = (int) workers_.size();
            ++gen_;
        }
        cv_.notify_all();
        for (int64_t i; (i = next_.fetch_add(1)) < n;) job(i);
        while (busy_.load() > 0) std::this_thread::yield();
        return;
    }
    uint32_t jg;
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = &job;
        n_jobs_ = n;
        jg = ++jgen_;
        done_.store(0, std::memory_order_relaxed);
        claim_.store((uint64_t) jg << 32, std::memory_order_release);
        ++gen_;
    }
    cv_.notify_all();
    for (;;) {
        uint64_t v = claim_.load(std::memory_order_acquire);
        if ((int64_t) (uint32_t) v >= n) break;
        if (!claim_.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) continue;
        job((int64_t) (uint32_t) v);
        done_.fetch_add(1, std::memory_order_release);
    }
    while (done_.load(std::memory_order_acquire) < n) _mm_pause();
}

void ExpertPool::ffn(const ExpertMat& gate, const ExpertMat& up, const ExpertMat& down, const float* x, const int* ids,
                     int n, float* out) {
    const rbx_vec_dot_t dg = dot_of(gate.type), du = dot_of(up.type), dd = dot_of(down.type);
    const rbx_rows_t fg = fast_ ? fast_of(gate.type) : nullptr, fu = fast_ ? fast_of(up.type) : nullptr,
                     fd = fast_ ? fast_of(down.type) : nullptr;
    if (!dg || !du || !dd) throw std::runtime_error("cpu experts: no CPU kernel for this expert type");
    const int64_t nc = gate.ncols, ff = gate.nrows, ne = down.nrows;
    if (up.ncols != nc || up.nrows != ff || down.ncols != ff || nc % kQK || ff % kQK || ff % kRowsPerJob || down.nrows % kRowsPerJob)
        throw std::runtime_error("cpu experts: unexpected expert shapes");
    // x -> Q8_K once (ggml: from_float of src1)
    xq_.resize((size_t) (nc / kQK) * kQ8KBlock);
    rbx_quantize_row_q8_K(x, xq_.data(), nc);
    g_.resize((size_t) n * ff);
    u_.resize((size_t) n * ff);
    h_.resize((size_t) n * ff);
    // gate and up rows of every expert
    const int64_t gu_rows = 2 * n * ff;
    // (ff is a multiple of kRowsPerJob, so a job's rows are consecutive rows of one matrix of one expert)
    parallel((gu_rows + kRowsPerJob - 1) / kRowsPerJob, [&](int64_t c) {
        const int64_t r = c * kRowsPerJob;
        const bool is_up = r >= n * ff;
        const int64_t rem = is_up ? r - n * ff : r, j = rem / ff, row = rem % ff;
        const ExpertMat& m = is_up ? up : gate;
        const uint8_t* w = m.base + (size_t) ids[j] * m.expert_bytes + (size_t) row * m.row_bytes;
        rows(is_up ? du : dg, is_up ? fu : fg, (int) nc, &(is_up ? u_ : g_)[(size_t) rem], w, m.row_bytes, xq_.data(),
             (int) std::min<int64_t>(kRowsPerJob, ff - row));
    });
    // SwiGLU (silu(gate) * up) and its Q8_K image, per expert
    const size_t qb = (size_t) (ff / kQK) * kQ8KBlock;
    hq_.resize((size_t) n * qb);
    for (int j = 0; j < n; ++j) {
        rbx_vec_swiglu_f32((int) ff, &h_[(size_t) j * ff], &g_[(size_t) j * ff], &u_[(size_t) j * ff]);
        rbx_quantize_row_q8_K(&h_[(size_t) j * ff], &hq_[(size_t) j * qb], ff);
    }
    // down rows
    const int64_t d_rows = n * ne;
    parallel((d_rows + kRowsPerJob - 1) / kRowsPerJob, [&](int64_t c) {
        const int64_t r = c * kRowsPerJob;
        const int64_t j = r / ne, row = r % ne;
        const uint8_t* w = down.base + (size_t) ids[j] * down.expert_bytes + (size_t) row * down.row_bytes;
        rows(dd, fd, (int) ff, &out[(size_t) r], w, down.row_bytes, &hq_[(size_t) j * qb], (int) std::min<int64_t>(kRowsPerJob, ne - row));
    });
}

}  // namespace ruby::cpu
