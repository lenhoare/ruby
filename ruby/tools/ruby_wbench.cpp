// ruby-wbench: the wide-prefill mat-vecs on the model's own tensors. Per dense shape (mmvq types, and the float path's
// types) and per expert type: the wide launch (N columns at once) against the verify-window launches it replaces
// (3 columns each), bitwise; and its time (us, effective TMAC/s).
// Usage: ruby-wbench model.gguf [--cols N] [--only TYPE]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "gguf.hpp"
#include "kernels/mmv.hpp"
#include "kernels/mmvk.hpp"
#include "kernels/tgemm.hpp"
#include "kernels/mmq_port.hpp"
#include "kernels/mmvq.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {
template <typename F>
float time_ms(int reps, const F& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    f();
    float best = 1e30f;
    for (int r = 0; r < 3; ++r) {
        CK(cudaEventRecord(a));
        for (int k = 0; k < reps; ++k) f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms / reps);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}
}  // namespace

int run(int argc, char** argv);
// llama.cpp MMQ through ruby's launcher: off/jobs null = dense
template <typename F>
static void mmq_case(int type, const void* w, int nexp, size_t eb, int64_t nr, int64_t K, size_t row_bytes, const float* dx,
                     const int* doff, const int* djobs, int ncol, int x_div, int per_tile, const std::vector<float>& ref,
                     F&& time_ms) {
    if (!ruby::k::mmq_supported(type)) return;
    std::vector<const void*> tab(nexp);
    for (int e = 0; e < nexp; ++e) tab[e] = (const char*) w + eb * e;
    const void** dtab;
    void *y, *sc;
    float* dst;
    CK(cudaMalloc(&dtab, nexp * sizeof(void*)));
    CK(cudaMemcpy(dtab, tab.data(), nexp * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&y, ruby::k::mmq_y_bytes(ncol, K)));
    CK(cudaMalloc(&sc, ruby::k::mmq_scratch_bytes(ncol, nexp)));
    CK(cudaMalloc(&dst, ref.size() * 4));
    const int J = ruby::k::mmq_pick_J(type, nr, per_tile);
    ruby::k::MmqCall c;
    c.tab = dtab; c.ts = 1; c.nrows = nr; c.row_bytes = row_bytes; c.dst = dst;
    float* stmp = nullptr;
    if (!doff && nr <= 1024) {
        c.split_max = 8;
        CK(cudaMalloc(&stmp, (size_t) 8 * ncol * nr * 4));
        c.split_tmp = stmp;
    }
    auto f = [&] {
        ruby::k::mmq_prepare(type, dx, K, doff, djobs, nexp, ncol, x_div, J, y, sc, c, 0);
        ruby::k::mmq_run(type, J, c, 0);
    };
    f();
    CK(cudaDeviceSynchronize());
    std::vector<float> o(ref.size());
    CK(cudaMemcpy(o.data(), dst, o.size() * 4, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0;
    for (size_t i = 0; i < o.size(); ++i) { const double d = o[i] - ref[i]; se += d * d; sr += (double) ref[i] * ref[i]; }
    const float ms = time_ms(f);
    std::printf("    mmq J%-3d %7.0f us %6.2f TMAC/s  rel rms err %.2e\n", J, 1000 * ms, (double) ncol * nr * K / (ms * 1e9) * (doff ? 1 : 1),
                std::sqrt(se / std::max(sr, 1e-30)));
    cudaFree(dtab); cudaFree(y); cudaFree(sc); cudaFree(dst);
    if (stmp) cudaFree(stmp);
}
// tensor-core result vs the exact one: rms relative error, time
static void tc_report(const std::vector<float>& ref, float* dc, float ms, double macs) {
    std::vector<float> c(ref.size());
    CK(cudaMemcpy(c.data(), dc, c.size() * 4, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0;
    for (size_t i = 0; i < c.size(); ++i) { const double d = c[i] - ref[i]; se += d * d; sr += (double) ref[i] * ref[i]; }
    std::printf("    tc %8.0f us %6.2f TMAC/s  rel rms err %.2e\n", 1000 * ms, macs / (ms * 1e9), std::sqrt(se / std::max(sr, 1e-30)));
}
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); } catch (const std::exception& e) { std::printf("error: %s\n", e.what()); return 1; }
}
int run(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ruby-wbench model.gguf [--cols N] [--only TYPE] [--no-experts]\n"); return 2; }
    int N = 510;
    std::string only;
    bool experts = true, dense = true;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--cols") && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else if (!std::strcmp(argv[i], "--no-experts")) experts = false;
        else if (!std::strcmp(argv[i], "--no-dense")) dense = false;
    }
    ruby::Gguf g(argv[1]);
    std::mt19937 xr(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // dense: one tensor per (type, cols, rows)
    std::map<std::tuple<int, int64_t, int64_t>, const ruby::GTensor*> groups;
    for (const auto& t : g.tensors()) {
        if (t.ne.size() < 2 || t.name.find("_exps") != std::string::npos || t.name.find("token_embd") != std::string::npos ||
            t.name.find("ple") == 0 || t.name == "output.weight")
            continue;
        if (!ruby::k::mmvq_supported((int) t.type) && !ruby::k::supported((int) t.type)) continue;
        if (t.ne[0] < 256 || t.ne[0] % 256) continue;   // (conv kernels, norms)
        groups.emplace(std::make_tuple((int) t.type, t.ne[0], t.nrows()), &t);
    }
    double tot_ms = 0;
    bool all_exact = true;
    if (dense) {
        std::printf("%-8s %6s %7s | wide us  TMAC/s | window us | exact\n", "type", "cols", "rows");
        for (const auto& [key, tp] : groups) {
            const auto [type, ncols, nr] = key;
            const ruby::GTensor& t = *tp;
            if (!only.empty() && only != ruby::gtype_name(t.type)) continue;
            const auto sz = ruby::gtype_size(t.type);
            const size_t row_bytes = (size_t) (ncols / sz.block_elems) * sz.block_bytes, mb = (size_t) nr * row_bytes;
            std::vector<uint8_t> raw(mb);
            g.read_tensor(t, 0, mb, raw.data());
            void* dw;
            CK(cudaMalloc(&dw, mb));
            CK(cudaMemcpy(dw, raw.data(), mb, cudaMemcpyHostToDevice));
            std::vector<float> x((size_t) N * ncols);
            for (auto& v : x) v = nd(xr);
            float *dx, *dy, *dr, *dxq = nullptr;
            void* dq = nullptr;
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMalloc(&dy, (size_t) N * nr * 4));
            CK(cudaMalloc(&dr, (size_t) N * nr * 4));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            const bool q = ruby::k::mmvq_supported(type);
            if (q) {
                CK(cudaMalloc(&dq, ruby::k::q8_1_blocks_bytes((int64_t) x.size())));
                ruby::k::act_q8_1_blocks(dx, dq, (int64_t) x.size(), 0);
            } else if (ruby::k::uses_q8_1(type)) {
                CK(cudaMalloc(&dxq, x.size() * 4));
                ruby::k::act_q8_1(dx, dxq, (int64_t) x.size(), 0);
            }
            const float* xin = dxq ? dxq : dx;
            auto wide = [&] {
                if (q) ruby::k::mmvq(type, dw, nr, ncols, row_bytes, dq, dy, N, 0);
                else ruby::k::mmv(type, dw, nr, ncols, row_bytes, xin, dy, N, 0);
            };
            auto win = [&] {
                for (int c0 = 0; c0 < N; c0 += 3) {
                    const int n = std::min(3, N - c0);
                    if (q) ruby::k::mmvq(type, dw, nr, ncols, row_bytes, (const char*) dq + ruby::k::q8_1_blocks_bytes(ncols) * c0,
                                         dr + (int64_t) c0 * nr, n, 0);
                    else ruby::k::mmv(type, dw, nr, ncols, row_bytes, xin + (int64_t) c0 * ncols, dr + (int64_t) c0 * nr, n, 0);
                }
            };
            wide();
            win();
            CK(cudaDeviceSynchronize());
            std::vector<float> a((size_t) N * nr), b(a.size());
            CK(cudaMemcpy(a.data(), dy, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dr, b.size() * 4, cudaMemcpyDeviceToHost));
            const bool exact = !std::memcmp(a.data(), b.data(), a.size() * 4);
            all_exact &= exact;
            const float tw = time_ms(5, wide), tn = time_ms(2, win);
            tot_ms += tw;
            std::printf("%-8s %6lld %7lld | %8.0f %6.2f | %9.0f | %s  %s\n", ruby::gtype_name(t.type), (long long) ncols,
                        (long long) nr, 1000 * tw, (double) ncols * nr * N / (tw * 1e9), 1000 * tn, exact ? "yes" : "NO",
                        t.name.c_str());
            if (ruby::k::tgemm_supported(type) && ncols % ruby::k::tgemm_k_align() == 0) {
                void* xh; float* xs;
                CK(cudaMalloc(&xh, ruby::k::tgemm_act_bytes(N, ncols)));
                CK(cudaMalloc(&xs, N * 4));
                auto tcf = [&] {
                    ruby::k::tgemm_prep(dx, N, ncols, xh, xs, 0);
                    ruby::k::tgemm(type, dw, nr, ncols, row_bytes, xh, xs, N, dr, 0);
                };
                tcf();
                CK(cudaDeviceSynchronize());
                tc_report(a, dr, time_ms(5, tcf), (double) ncols * nr * N);
                cudaFree(xh); cudaFree(xs);
            }
            mmq_case(type, dw, 1, 0, nr, ncols, row_bytes, dx, nullptr, nullptr, N, 1, N, a,
                     [&](auto& g) { return time_ms(5, g); });
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dr);
            if (dq) cudaFree(dq);
            if (dxq) cudaFree(dxq);
        }
        std::printf("dense total (one tensor per shape): %.1f ms\n", tot_ms);
    }
    if (experts) {   // one layer's experts per type: N tokens x 8 routed (uniform random), wide vs per-job launches
        std::map<int, const ruby::GTensor*> per_type;
        for (const auto& t : g.tensors())
            if (t.name.find("_exps") != std::string::npos && t.name.find("blk.") == 0 && ruby::k::mmvk_supported((int) t.type))
                per_type.emplace(((int) t.type) * 4 + (t.name.find("down") != std::string::npos ? 1 : 0), &t);
        std::printf("%-8s %-5s %6s %6s | wide ms  TMAC/s | per-job ms | exact\n", "type", "mat", "cols", "rows");
        for (const auto& [key, tp] : per_type) {
            const ruby::GTensor& t = *tp;
            if (!only.empty() && only != ruby::gtype_name(t.type)) continue;
            const int nexp = (int) t.ne[2], kx = 8;
            const int64_t ncols = t.ne[0], nr = t.ne[1];
            const auto sz = ruby::gtype_size(t.type);
            const size_t row_bytes = (size_t) (ncols / sz.block_elems) * sz.block_bytes, eb = (size_t) nr * row_bytes;
            void* dw;
            CK(cudaMalloc(&dw, eb * nexp));
            std::vector<uint8_t> raw(eb * nexp);
            g.read_tensor(t, 0, eb * nexp, raw.data());
            CK(cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            const int nj = N * kx;
            std::vector<int> ids(nj);
            std::uniform_int_distribution<int> ue(0, nexp - 1);
            for (int tk = 0; tk < N; ++tk)
                for (int s = 0; s < kx; ++s) {
                    int e;
                    do { e = ue(xr); } while (std::find(ids.begin() + tk * kx, ids.begin() + tk * kx + s, e) != ids.begin() + tk * kx + s);
                    ids[tk * kx + s] = e;
                }
            std::vector<const void*> tab((size_t) nexp * 3), jp(nj);
            for (int e = 0; e < nexp; ++e) tab[e * 3] = (const char*) dw + eb * e;
            for (int j = 0; j < nj; ++j) jp[j] = tab[ids[j] * 3];
            const bool down = key % 4 == 1;
            const int xcols = down ? nj : N, xdiv = down ? 1 : kx;
            std::vector<float> x((size_t) xcols * ncols);
            for (auto& v : x) v = nd(xr);
            float *dx, *dy, *dr, *dxd;
            int8_t* dxq;
            int *dids, *doff, *djobs;
            const void **dtab, **djp;
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMalloc(&dxq, x.size()));
            CK(cudaMalloc(&dxd, x.size() / 256 * 4));
            CK(cudaMalloc(&dy, (size_t) nj * nr * 4));
            CK(cudaMalloc(&dr, (size_t) nj * nr * 4));
            CK(cudaMalloc(&dids, nj * 4));
            CK(cudaMalloc(&doff, (nexp + 1) * 4));
            CK(cudaMalloc(&djobs, nj * 4));
            CK(cudaMalloc(&dtab, tab.size() * sizeof(void*)));
            CK(cudaMalloc(&djp, jp.size() * sizeof(void*)));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dids, ids.data(), nj * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dtab, tab.data(), tab.size() * sizeof(void*), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(djp, jp.data(), jp.size() * sizeof(void*), cudaMemcpyHostToDevice));
            ruby::k::act_q8_K_int(dx, dxq, dxd, (int64_t) x.size(), 0);
            ruby::k::expert_csr(dids, nj, nexp, doff, djobs, 0);
            auto wide = [&] {
                ruby::k::mmvk_wide((int) t.type, dtab, dy, nullptr, nullptr, doff, djobs, nexp, nr, ncols, row_bytes, dxq, dxd,
                                   xdiv, 0, 3);
            };
            auto jobs = [&] {
                for (int j0 = 0; j0 < nj; j0 += 3 * kx)   // the verify windows: 3 tokens' jobs a launch
                    ruby::k::mmvk_ptrs_shared((int) t.type, djp + j0, std::min(3 * kx, nj - j0), nr, ncols, row_bytes,
                                              dxq + (down ? (int64_t) j0 * ncols : (int64_t) j0 / kx * ncols),
                                              dxd + (down ? (int64_t) j0 * ncols / 256 : (int64_t) j0 / kx * ncols / 256), xdiv,
                                              dr + (int64_t) j0 * nr, 0);
            };
            wide();
            jobs();
            CK(cudaDeviceSynchronize());
            std::vector<float> a((size_t) nj * nr), b(a.size());
            CK(cudaMemcpy(a.data(), dy, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dr, b.size() * 4, cudaMemcpyDeviceToHost));
            const bool exact = !std::memcmp(a.data(), b.data(), a.size() * 4);
            all_exact &= exact;
            const float tw = time_ms(3, wide), tj = time_ms(1, jobs);
            std::printf("%-8s %-5s %6lld %6lld | %7.2f %6.2f | %10.2f | %s\n", ruby::gtype_name(t.type), down ? "down" : "gate",
                        (long long) ncols, (long long) nr, tw, (double) ncols * nr * nj / (tw * 1e9), tj, exact ? "yes" : "NO");
            if (ruby::k::tgemm_supported((int) t.type)) {
                void* xh; float* xs;
                CK(cudaMalloc(&xh, ruby::k::tgemm_act_bytes(xcols, ncols)));
                CK(cudaMalloc(&xs, xcols * 4));
                auto tcf = [&] {
                    ruby::k::tgemm_prep(dx, xcols, ncols, xh, xs, 0);
                    ruby::k::tgemm_experts((int) t.type, dtab, 3, doff, djobs, nexp, N, nr, ncols, row_bytes, xh, xs, xdiv, dr, 0);
                };
                tcf();
                CK(cudaDeviceSynchronize());
                tc_report(a, dr, time_ms(3, tcf), (double) ncols * nr * nj);
                cudaFree(xh); cudaFree(xs);
            }
            mmq_case((int) t.type, dw, nexp, eb, nr, ncols, row_bytes, dx, doff, djobs, nj, xdiv, (nj + nexp - 1) / nexp, a,
                     [&](auto& g) { return time_ms(3, g); });
            cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dxd); cudaFree(dy); cudaFree(dr); cudaFree(dids);
            cudaFree(doff); cudaFree(djobs); cudaFree((void*) dtab); cudaFree((void*) djp);
        }
    }
    std::printf("%s\n", all_exact ? "ALL EXACT" : "NOT EXACT");
    return all_exact ? 0 : 1;
}
