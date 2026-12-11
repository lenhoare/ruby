// ruby.cpp KL reference: the float-activation reference distribution of a token stream, kept small.
// Per position: the most likely tokens with their log-probabilities, as many as it takes to leave at most
// `tail_max` of the probability in the rest (and at least `k_min`), plus that remaining mass lumped into one tail
// bucket. Peaked positions stay at k_min entries; only flat ones (often inside a prompt) grow.
// KL(ref || test) is computed in-process from the test's full logits:
//   sum over the stored tokens of p_i (log p_i - log q_i)  +  P_tail (log P_tail - log Q_tail)
// where Q_tail is the test's mass outside the stored tokens: a lower bound of the full KL, tight when P_tail is tiny.
//
// File: "RKL2", u32 n_pos, u32 k_min, u32 n_vocab, f64 tail_max, then per position: i32 token fed, i32 reference
//       argmax, f64 tail mass, u32 k, k x i32 ids, k x f32 log-probabilities (descending). Header only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ruby::klref {

struct Pos {
    int32_t token = 0, argmax = 0;
    double tail = 0;
    std::vector<int32_t> ids;
    std::vector<float> logp;
};

inline double logsumexp(const float* x, int64_t n) {
    double mx = x[0];
    for (int64_t i = 1; i < n; ++i) mx = std::max(mx, (double) x[i]);
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += std::exp((double) x[i] - mx);
    return mx + std::log(s);
}

// the reference entry of one position from its full logits
inline Pos make(const float* logits, int64_t n_vocab, int k_min, double tail_max, int32_t token) {
    Pos p;
    p.token = token;
    const double lse = logsumexp(logits, n_vocab);
    std::vector<int32_t> idx(n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    double top = 0;
    for (int64_t j = 0; j < n_vocab; ++j) {
        if (j >= k_min && 1.0 - top <= tail_max) break;
        const double lp = (double) logits[idx[j]] - lse;
        p.ids.push_back(idx[j]);
        p.logp.push_back((float) lp);
        top += std::exp(lp);
    }
    p.argmax = p.ids[0];
    p.tail = std::max(0.0, 1.0 - top);
    return p;
}

// KL(ref || test) for one position, from the test's full logits
inline double kl(const Pos& r, const float* logits, int64_t n_vocab) {
    const double lse = logsumexp(logits, n_vocab);
    double k = 0, qtop = 0;
    for (size_t j = 0; j < r.ids.size(); ++j) {
        const double lq = (double) logits[r.ids[j]] - lse, lp = r.logp[j];
        qtop += std::exp(lq);
        k += std::exp(lp) * (lp - lq);
    }
    if (r.tail > 0) k += r.tail * (std::log(r.tail) - std::log(std::max(1.0 - qtop, 1e-300)));
    return std::max(k, 0.0);
}

inline int argmax(const float* x, int64_t n) { return (int) (std::max_element(x, x + n) - x); }

class Writer {
public:
    Writer(const std::string& path, int k_min, int64_t n_vocab, double tail_max) {
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) throw std::runtime_error("cannot write " + path);
        const uint32_t h[3] = {0, (uint32_t) k_min, (uint32_t) n_vocab};
        std::fwrite("RKL2", 1, 4, f_);
        std::fwrite(h, 4, 3, f_);
        std::fwrite(&tail_max, 8, 1, f_);
    }
    ~Writer() {
        if (!f_) return;
        std::fseek(f_, 4, SEEK_SET);   // the position count
        const uint32_t n = (uint32_t) n_;
        std::fwrite(&n, 4, 1, f_);
        std::fclose(f_);
    }
    void add(const Pos& p) {
        const uint32_t k = (uint32_t) p.ids.size();
        std::fwrite(&p.token, 4, 1, f_);
        std::fwrite(&p.argmax, 4, 1, f_);
        std::fwrite(&p.tail, 8, 1, f_);
        std::fwrite(&k, 4, 1, f_);
        std::fwrite(p.ids.data(), 4, k, f_);
        std::fwrite(p.logp.data(), 4, k, f_);
        ++n_;
    }

private:
    std::FILE* f_ = nullptr;
    int64_t n_ = 0;
};

inline std::vector<Pos> read(const std::string& path, int64_t* n_vocab = nullptr) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    char m[4];
    uint32_t h[3];
    double tail_max;
    if (std::fread(m, 1, 4, f) != 4 || std::memcmp(m, "RKL2", 4) || std::fread(h, 4, 3, f) != 3 ||
        std::fread(&tail_max, 8, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error(path + ": not a KL reference (RKL2)");
    }
    if (n_vocab) *n_vocab = h[2];
    std::vector<Pos> v(h[0]);
    for (Pos& p : v) {
        uint32_t k = 0;
        bool ok = std::fread(&p.token, 4, 1, f) == 1 && std::fread(&p.argmax, 4, 1, f) == 1 &&
                  std::fread(&p.tail, 8, 1, f) == 1 && std::fread(&k, 4, 1, f) == 1 && k <= h[2];
        if (ok) {
            p.ids.resize(k);
            p.logp.resize(k);
            ok = std::fread(p.ids.data(), 4, k, f) == k && std::fread(p.logp.data(), 4, k, f) == k;
        }
        if (!ok) { std::fclose(f); throw std::runtime_error(path + ": truncated"); }
    }
    std::fclose(f);
    return v;
}

// running summary: mean, 99th percentile, top-1 agreement with the reference
struct Summary {
    std::vector<double> v;
    std::vector<char> tops;   // per position: the same top-1 as the reference
    int top_ok = 0;
    void add(double k, bool same_top) { v.push_back(k); tops.push_back(same_top ? '1' : '0'); top_ok += same_top; }
    // one line: name, then the per-position KL values and top-1 flags (pooling several streams: tools pool_kl.py)
    void write(std::FILE* f, const char* name) const {
        std::fprintf(f, "%s\t", name);
        for (size_t i = 0; i < v.size(); ++i) std::fprintf(f, i ? ",%.6e" : "%.6e", v[i]);
        std::fprintf(f, "\t%s\n", std::string(tops.begin(), tops.end()).c_str());
    }
    double mean() const { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
    double p99() const {
        if (v.empty()) return 0;
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        return s[std::min(s.size() - 1, (size_t) std::ceil(0.99 * s.size()) - 1)];
    }
    double top1() const { return v.empty() ? 0 : (double) top_ok / v.size(); }
};

}  // namespace ruby::klref
