// ruby-qcheck: ruby's weight kernels against ggml on the model's own tensors.
//   dequant: every value against ggml's CPU to_float (ggml_get_type_traits), max |diff| in units of the row's max |w|
//   mmv:     y = W x (1 and 4 tokens) against a double-precision sum over ggml's dequantized rows,
//            error / sum|w x| per row
// Usage: ruby-qcheck model.gguf [--rows N] [--per-type K]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <map>
#include <tuple>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../src/gguf.hpp"
#include "../src/kernels/mmv.hpp"
#include "../src/kernels/mmvq.hpp"
#include "../src/kernels/mmvk.hpp"
#include "../src/kernels/ops.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

// y = W x on llama.cpp's CUDA backend (the reference clone's ggml-cuda.dll, loaded from beside this exe)
static ggml_backend_t g_cuda = nullptr, g_cpu = nullptr;
static bool ggml_mul_mat_on(ggml_backend_t be, int type, const void* w, int64_t nr, int64_t ncols, const float* x, int nt,
                            float* y) {
    if (!be) return false;
    ggml_init_params ip{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* W = ggml_new_tensor_2d(ctx, (ggml_type) type, ncols, nr);
    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nt);
    ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_backend_tensor_set(W, w, 0, ggml_nbytes(W));
    ggml_backend_tensor_set(X, x, 0, ggml_nbytes(X));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_tensor_get(Y, y, 0, ggml_nbytes(Y));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ruby-qcheck model.gguf [--rows N] [--per-type K]\n"); return 2; }
    int want_rows = 256, per_type = 3;
    bool mmvq_mode = false, mmvk_mode = false, tune_mode = false;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) want_rows = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--per-type") && i + 1 < argc) per_type = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mmvq")) mmvq_mode = true;
        else if (!std::strcmp(argv[i], "--mmvk")) mmvk_mode = true;
        else if (!std::strcmp(argv[i], "--mmvq-tune")) tune_mode = true;   // rows per block per dense shape   // integer expert kernel vs llama.cpp CPU   // ruby's mmvq vs llama.cpp CUDA, bitwise + timing
    }
    {   // the producers' Q8_1 image (q81_put) against act_q8_1_blocks, byte for byte
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int64_t n = (int64_t) 1 << 22;
        std::vector<float> x(n);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = i / 32;
            const float sc = std::ldexp(1.0f, (int) (b % 61) - 30);   // scales 2^-30 .. 2^30
            x[i] = nd(rng) * sc;
            if (b % 97 == 0) x[i] = 0.0f;                                        // zero blocks
            if (b % 89 == 1) x[i] = std::ldexp(nd(rng), -130);                   // subnormals
            if (b % 83 == 2 && i % 32 < 16) x[i] = 0.0f;                         // half zero
            if (b % 79 == 3) x[i] = std::round(nd(rng) * 4.0f) * 0.5f;           // ties
        }
        float* dx;
        void *qa, *qb;
        const size_t qbytes = ruby::k::q8_1_blocks_bytes(n);
        CK(cudaMalloc(&dx, n * 4));
        CK(cudaMalloc(&qa, qbytes));
        CK(cudaMalloc(&qb, qbytes));
        CK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
        ruby::k::act_q8_1_blocks(dx, qa, n, 0);
        ruby::k::q81_put_test(dx, qb, n, 0);
        std::vector<unsigned char> ha(qbytes), hb(qbytes);
        CK(cudaMemcpy(ha.data(), qa, qbytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), qb, qbytes, cudaMemcpyDeviceToHost));
        int64_t diff = 0;
        for (size_t i = 0; i < qbytes; ++i) diff += ha[i] != hb[i];
        std::printf("q81_put vs act_q8_1_blocks: %lld of %zu bytes differ\n", (long long) diff, qbytes);
        CK(cudaFree(dx));
        CK(cudaFree(qa));
        CK(cudaFree(qb));
        if (diff) return 1;
    }
    {   // the q8_K activation image, bit for bit against the serial definition (first largest |x|, IEEE ops)
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int64_t nb = 4096, n = nb * 256;
        std::vector<float> x(n), got(n);
        for (int64_t i = 0; i < n; ++i) x[i] = nd(rng);
        for (int64_t b = 0; b < nb; b += 7) {   // ties of |x| with both signs, and zero blocks
            const float m = 9.0f + (float) (b % 5);
            x[b * 256 + (b * 37) % 256] = (b & 1) ? m : -m;
            x[b * 256 + (b * 91 + 3) % 256] = (b & 2) ? -m : m;
        }
        for (int64_t i = 0; i < 256; ++i) x[13 * 256 + i] = 0.0f;
        float *dx, *dq;
        CK(cudaMalloc(&dx, n * 4));
        CK(cudaMalloc(&dq, n * 4));
        CK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
        ruby::k::act_q8_K(dx, dq, n, 0);
        CK(cudaMemcpy(got.data(), dq, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(dx));
        CK(cudaFree(dq));
        int64_t bad = 0;
        for (int64_t b = 0; b < nb; ++b) {
            const float* xb = x.data() + b * 256;
            float amax = 0.0f, mx = 0.0f;
            for (int j = 0; j < 256; ++j)
                if (std::fabs(xb[j]) > amax) { amax = std::fabs(xb[j]); mx = xb[j]; }
            for (int j = 0; j < 256; ++j) {
                float want = 0.0f;
                if (amax != 0.0f) {
                    const float iscale = -127.0f / mx, d = 1.0f / iscale;
                    want = std::fmin(127.0f, std::nearbyint(iscale * xb[j])) * d;
                }
                if (std::memcmp(&want, &got[b * 256 + j], 4)) ++bad;
            }
        }
        std::printf("act_q8_K image: %lld of %lld values differ from the serial definition %s\n", (long long) bad,
                    (long long) n, bad ? "FAIL" : "ok");
        if (bad) return 1;
    }
    ggml_backend_load_all();
    if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        g_cuda = ggml_backend_dev_init(dev, nullptr);
        std::printf("llama.cpp backend: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    } else std::printf("llama.cpp CUDA backend not found: the ggml columns are skipped\n");
    if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) g_cpu = ggml_backend_dev_init(dev, nullptr);
    ruby::Gguf g(argv[1]);
    if (tune_mode) {
        // dense tensors grouped by (type, cols, rows); per group all tensors uploaded and launched back to back (3
        // columns, as a verify window), per rows-per-block choice: us per tensor and GB/s; outputs bitwise vs RPB 1
        std::map<std::tuple<int, int64_t, int64_t>, std::vector<const ruby::GTensor*>> groups;
        for (const auto& t : g.tensors()) {
            if (t.ne.size() < 2 || !ruby::k::mmvq_supported((int) t.type) || t.name.find("_exps") != std::string::npos) continue;
            groups[{(int) t.type, t.ne[0], t.nrows()}].push_back(&t);
        }
        std::mt19937 xr(3);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        std::printf("%-8s %6s %7s %4s | us per tensor (GB/s) at rows per block 1 / 2 / 4 / 8 | bit-exact\n", "type", "cols",
                    "rows", "n");
        for (const auto& [key, list] : groups) {
            const auto [type, ncols, nr] = key;
            const auto sz = ruby::gtype_size(list[0]->type);
            const size_t row_bytes = (size_t) (ncols / sz.block_elems) * sz.block_bytes, mb = (size_t) nr * row_bytes;
            const int n = (int) std::min<size_t>(list.size(), 40);
            std::vector<void*> dw(n);
            std::vector<uint8_t> raw(mb);
            for (int i = 0; i < n; ++i) {
                g.read_tensor(*list[i], 0, mb, raw.data());
                CK(cudaMalloc(&dw[i], mb));
                CK(cudaMemcpy(dw[i], raw.data(), mb, cudaMemcpyHostToDevice));
            }
            const int nt = 3;
            std::vector<float> x((size_t) nt * ncols);
            for (auto& v : x) v = nd(xr);
            float *dx, *dy;
            void* dq;
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMalloc(&dy, (size_t) nt * nr * 4));
            CK(cudaMalloc(&dq, ruby::k::q8_1_blocks_bytes((int64_t) x.size())));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            ruby::k::act_q8_1_blocks(dx, dq, (int64_t) x.size(), 0);
            std::vector<float> y1((size_t) nt * nr), yk(y1.size());
            std::printf("%-8s %6lld %7lld %4d |", ruby::gtype_name(list[0]->type), (long long) ncols, (long long) nr, n);
            bool exact = true;
            for (int rpb : {1, 2, 4, 8}) {
                ruby::k::mmvq_set_rpb(rpb);
                ruby::k::mmvq(type, dw[0], nr, ncols, row_bytes, dq, dy, nt, 0);
                CK(cudaMemcpy((rpb == 1 ? y1 : yk).data(), dy, y1.size() * 4, cudaMemcpyDeviceToHost));
                if (rpb > 1 && std::memcmp(y1.data(), yk.data(), y1.size() * 4)) exact = false;
                float best = 1e30f;
                const int reps = n < 4 ? 20 : 4;
                for (int r = 0; r < 3; ++r) {
                    CK(cudaEventRecord(e0));
                    for (int k = 0; k < reps; ++k)
                        for (int i = 0; i < n; ++i) ruby::k::mmvq(type, dw[i], nr, ncols, row_bytes, dq, dy, nt, 0);
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, ms / (reps * n));
                }
                std::printf(" %7.1f (%3.0f)", 1000.0 * best, mb / (best * 1e6));
            }
            ruby::k::mmvq_set_rpb(-1);
            std::printf(" | %s\n", exact ? "yes" : "NO");
            for (void* p : dw) CK(cudaFree(p));
            CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dq));
        }
        return 0;
    }
    if (mmvk_mode) {
        // routed-expert slices: ruby's integer kernel (mmvk) vs llama.cpp's CPU mul_mat (its Q8_K vec_dot, the
        // oracle's expert path) and vs ruby's float-image kernel (act_q8_K + mmv); 3 random activation columns
        std::mt19937 xr(5);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::mt19937_64 er(77);
        std::map<int, std::array<double, 4>> st;   // type -> max rel vs cpu, max rel float-kernel vs cpu, us mmvk, us float
        std::map<int, int64_t> nslices;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (const auto& t : g.tensors()) {
            const int type = (int) t.type;
            if (t.ne.size() < 3 || t.name.find("_exps") == std::string::npos) continue;
            if (!ruby::k::mmvk_supported(type)) {
                std::printf("%-8s %s: no integer kernel\n", ruby::gtype_name(t.type), t.name.c_str());
                continue;
            }
            if (nslices[type] >= 12) continue;
            const auto sz = ruby::gtype_size(t.type);
            const int64_t ncols = t.ne[0], nr = t.ne[1], nexp = t.ne[2];
            const size_t row_bytes = (size_t) (ncols / sz.block_elems) * sz.block_bytes;
            const int64_t e = std::uniform_int_distribution<int64_t>(0, nexp - 1)(er);
            std::vector<uint8_t> raw((size_t) nr * row_bytes);
            g.read_tensor(t, (uint64_t) e * nr * row_bytes, raw.size(), raw.data());
            const int nt = 3;
            std::vector<float> x((size_t) nt * ncols), yc((size_t) nt * nr), yk(yc.size()), yf(yc.size());
            for (auto& v : x) v = nd(xr) * 0.05f;
            for (int c = 0; c < nt; ++c)
                if (!ggml_mul_mat_on(g_cpu, type, raw.data(), nr, ncols, x.data() + (size_t) c * ncols, 1, yc.data() + (size_t) c * nr)) {
                    std::printf("ggml CPU failed\n");
                    return 1;
                }
            void* dw;
            float *dx, *dxf, *dy, *dd;
            int8_t* dq;
            const void** dptr;
            CK(cudaMalloc(&dw, raw.size()));
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMalloc(&dxf, x.size() * 4));
            CK(cudaMalloc(&dy, yc.size() * 4));
            CK(cudaMalloc(&dd, x.size() / 256 * 4));
            CK(cudaMalloc(&dq, x.size()));
            CK(cudaMalloc(&dptr, nt * sizeof(void*)));
            const void* hp[3] = {dw, dw, dw};
            CK(cudaMemcpy(dptr, hp, sizeof(hp), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            ruby::k::act_q8_K_int(dx, dq, dd, (int64_t) x.size(), 0);
            ruby::k::act_q8_K(dx, dxf, (int64_t) x.size(), 0);
            ruby::k::mmvk_ptrs(type, (const void* const*) dptr, nt, nr, ncols, row_bytes, dq, dd, 1, dy, 0);
            CK(cudaMemcpy(yk.data(), dy, yk.size() * 4, cudaMemcpyDeviceToHost));
            ruby::k::mmv_ptrs(type, (const void* const*) dptr, nt, nr, ncols, row_bytes, dxf, 1, dy, 0);
            CK(cudaMemcpy(yf.data(), dy, yf.size() * 4, cudaMemcpyDeviceToHost));
            double num_k = 0, num_f = 0, den = 0;
            for (size_t i = 0; i < yc.size(); ++i) {
                num_k += ((double) yk[i] - yc[i]) * ((double) yk[i] - yc[i]);
                num_f += ((double) yf[i] - yc[i]) * ((double) yf[i] - yc[i]);
                den += (double) yc[i] * yc[i];
            }
            float ms_k = 0, ms_f = 0;
            for (int pass = 0; pass < 2; ++pass) {
                CK(cudaEventRecord(e0));
                for (int r = 0; r < 20; ++r)
                    ruby::k::mmvk_ptrs(type, (const void* const*) dptr, nt, nr, ncols, row_bytes, dq, dd, 1, dy, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms_k, e0, e1));
                CK(cudaEventRecord(e0));
                for (int r = 0; r < 20; ++r)
                    ruby::k::mmv_ptrs(type, (const void* const*) dptr, nt, nr, ncols, row_bytes, dxf, 1, dy, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms_f, e0, e1));
            }
            auto& a = st[type];
            a[0] = std::max(a[0], std::sqrt(num_k / den));
            a[1] = std::max(a[1], std::sqrt(num_f / den));
            a[2] += 1000.0 * ms_k / 20;
            a[3] += 1000.0 * ms_f / 20;
            ++nslices[type];
            CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dxf)); CK(cudaFree(dy)); CK(cudaFree(dd)); CK(cudaFree(dq));
            CK(cudaFree((void*) dptr));
        }
        std::printf("%-8s %6s | rel L2 vs llama.cpp CPU: %-9s %-9s | us per slice (3 jobs): %-7s %-7s\n", "type",
                    "slices", "int", "float", "int", "float");
        for (const auto& [type, a] : st)
            std::printf("%-8s %6lld | %26.2e %9.2e | %29.1f %7.1f\n", ruby::gtype_name((ruby::GType) type),
                        (long long) nslices[type], a[0], a[1], a[2] / nslices[type], a[3] / nslices[type]);
        return 0;
    }
    if (mmvq_mode) {
        // every tensor of a routed type (whole matrices): 3 random activation columns; llama.cpp's CUDA mul_mat one
        // column at a time (its n_ubatch = 1 path) against ruby's mmvq computing the 3 columns in one launch
        std::mt19937 xr(99);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        int64_t tensors = 0, bad_tensors = 0;
        std::map<int, std::pair<double, double>> t_by_type;   // type -> (ruby mmvq us, ruby reference mmv us), summed
        std::map<int, double> bytes_by_type;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (const auto& t : g.tensors()) {
            const int type = (int) t.type;
            if (t.ne.size() < 2 || !ruby::k::mmvq_supported(type)) continue;
            if (t.name.find("_exps") != std::string::npos) continue;   // routed experts: not this path
            const auto sz = ruby::gtype_size(t.type);
            const int64_t ncols = t.ne[0], nr = t.nrows();
            const size_t row_bytes = (size_t) (ncols / sz.block_elems) * sz.block_bytes;
            std::vector<uint8_t> raw((size_t) nr * row_bytes);
            g.read_tensor(t, 0, raw.size(), raw.data());
            const int nt = 3;
            std::vector<float> x((size_t) nt * ncols), yg((size_t) nt * nr), yr((size_t) nt * nr);
            for (auto& v : x) v = nd(xr);
            bool ok_g = true;
            for (int c = 0; c < nt && ok_g; ++c)
                ok_g = ggml_mul_mat_on(g_cuda, type, raw.data(), nr, ncols, x.data() + (size_t) c * ncols, 1, yg.data() + (size_t) c * nr);
            void* dw;
            float *dx, *dy, *dxf;
            void* dq;
            CK(cudaMalloc(&dw, raw.size()));
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMalloc(&dxf, x.size() * 4));
            CK(cudaMalloc(&dy, yr.size() * 4));
            CK(cudaMalloc(&dq, ruby::k::q8_1_blocks_bytes((int64_t) x.size())));
            CK(cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            ruby::k::act_q8_1_blocks(dx, dq, (int64_t) x.size(), 0);
            if (std::getenv("RUBY_MMVQ_PERCOL"))
                for (int c = 0; c < nt; ++c)
                    ruby::k::mmvq(type, dw, nr, ncols, row_bytes, (const char*) dq + ruby::k::q8_1_blocks_bytes(ncols) * c,
                                  dy + (size_t) c * nr, 1, 0);
            else ruby::k::mmvq(type, dw, nr, ncols, row_bytes, dq, dy, nt, 0);
            CK(cudaMemcpy(yr.data(), dy, yr.size() * 4, cudaMemcpyDeviceToHost));
            if (bad_tensors == 0 && tensors == 0 && std::getenv("RUBY_MMVQ_PERCOL")) std::printf("(one column per launch)\n");
            int64_t bad = 0, badc[3] = {0, 0, 0};
            double maxrel = 0;
            for (size_t i = 0; i < yr.size(); ++i) {
                if (std::memcmp(&yr[i], &yg[i], 4)) { ++bad; ++badc[i / nr]; }
                maxrel = std::max(maxrel, std::fabs((double) yr[i] - yg[i]) / (std::fabs((double) yg[i]) + 1e-30));
            }
            // timing: 20 launches each, the weights re-read from DRAM (the tensors are larger than L2 or cycled)
            float ms_q = 0, ms_r = 0;
            ruby::k::act_q8_1(dx, dxf, (int64_t) x.size(), 0);
            for (int pass = 0; pass < 2; ++pass) {
                CK(cudaEventRecord(e0));
                for (int r = 0; r < 20; ++r) ruby::k::mmvq(type, dw, nr, ncols, row_bytes, dq, dy, nt, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms_q, e0, e1));
                CK(cudaEventRecord(e0));
                for (int r = 0; r < 20; ++r) ruby::k::mmv(type, dw, nr, ncols, row_bytes, dxf, dy, nt, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms_r, e0, e1));
            }
            t_by_type[type].first += 1000.0 * ms_q / 20;
            t_by_type[type].second += 1000.0 * ms_r / 20;
            bytes_by_type[type] += (double) raw.size();
            CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dxf)); CK(cudaFree(dy)); CK(cudaFree(dq));
            ++tensors;
            bad_tensors += !ok_g || bad;
            if (bad && bad_tensors < 3) std::printf("  per column: %lld %lld %lld; first: ruby %.9g llama %.9g\n", (long long) badc[0],
                                           (long long) badc[1], (long long) badc[2], yr[0], yg[0]);
            if (!ok_g || bad || tensors <= 3)
                std::printf("%-8s %-40s %6lld x %5lld: %s%lld of %lld outputs differ bitwise from llama.cpp (max rel %.1e); "
                            "mmvq %.1f us, reference %.1f us\n", ruby::gtype_name(t.type), t.name.c_str(), (long long) nr,
                            (long long) ncols, ok_g ? "" : "(ggml failed) ", (long long) bad, (long long) yr.size(), maxrel,
                            1000.0 * ms_q / 20, 1000.0 * ms_r / 20);
        }
        std::printf("\n%lld tensors, %lld with any bit difference from llama.cpp's CUDA mmvq\n", (long long) tensors,
                    (long long) bad_tensors);
        for (const auto& [type, tm] : t_by_type)
            std::printf("  %-8s all tensors once (3 columns): mmvq %.1f us (%.0f GB/s), reference mmv %.1f us\n",
                        ruby::gtype_name((ruby::GType) type), tm.first, bytes_by_type[type] / tm.first / 1e3, tm.second);
        return bad_tensors ? 1 : 0;
    }
    std::map<int, std::vector<const ruby::GTensor*>> by_type;
    for (const auto& t : g.tensors())
        if (t.ne.size() >= 2 && t.ne[0] % 8 == 0) by_type[(int) t.type].push_back(&t);
    std::mt19937_64 rng(1234);
    bool all_ok = true;
    std::printf("%-8s %-44s %6s %6s | %-9s | %-9s %-9s | vs llama.cpp CUDA: %-9s %-9s\n", "type", "tensor", "rows",
                "cols", "dequant", "mmv 1 tok", "mmv 4 tok", "float act", "q8_1 act");
    for (auto& [type, list] : by_type) {
        const auto* tr = ggml_get_type_traits((ggml_type) type);
        const bool is_f32 = type == 0;
        if (!ruby::k::supported(type) || (!is_f32 && (!tr || !tr->to_float))) {
            std::printf("%-8s (%zu tensors) NOT SUPPORTED\n", ruby::gtype_name((ruby::GType) type), list.size());
            all_ok = false;
            continue;
        }
        std::vector<const ruby::GTensor*> pick;
        if (per_type >= (int) list.size()) pick = list;
        else
            for (int j = 0; j < per_type; ++j) pick.push_back(list[(size_t) j * (list.size() - 1) / std::max(1, per_type - 1)]);
        pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
        for (const ruby::GTensor* t : pick) {
            const auto sz = ruby::gtype_size(t->type);
            const int64_t ncols = t->ne[0], nrows_all = t->nrows();
            const size_t row_bytes = (size_t) (ncols / sz.block_elems) * sz.block_bytes;
            const int64_t nr = std::min<int64_t>(want_rows, nrows_all);
            const int64_t r0 = std::uniform_int_distribution<int64_t>(0, nrows_all - nr)(rng);
            std::vector<uint8_t> raw((size_t) nr * row_bytes);
            g.read_tensor(*t, (uint64_t) r0 * row_bytes, raw.size(), raw.data());
            std::vector<float> ref((size_t) (nr * ncols)), got(ref.size());
            if (is_f32) std::memcpy(ref.data(), raw.data(), raw.size());
            else tr->to_float(raw.data(), ref.data(), nr * ncols);

            void* dw;
            float *dout, *dx, *dy;
            CK(cudaMalloc(&dw, raw.size()));
            CK(cudaMalloc(&dout, got.size() * 4));
            CK(cudaMalloc(&dx, (size_t) ruby::k::kMaxTok * ncols * 4));
            CK(cudaMalloc(&dy, (size_t) ruby::k::kMaxTok * nr * 4));
            CK(cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            ruby::k::dequant(type, dw, nr, ncols, row_bytes, dout, 0);
            CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
            double dq_err = 0;
            int64_t nonfinite = 0;
            for (int64_t r = 0; r < nr; ++r) {
                double mx = 0;
                for (int64_t c = 0; c < ncols; ++c) mx = std::max(mx, (double) std::fabs(ref[r * ncols + c]));
                for (int64_t c = 0; c < ncols; ++c) {
                    const float a = ref[r * ncols + c], b = got[r * ncols + c];
                    if (!std::isfinite(a) || !std::isfinite(b)) { nonfinite += !(std::isfinite(a) && std::isfinite(b) && a == b); continue; }
                    if (mx > 0) dq_err = std::max(dq_err, std::fabs((double) a - b) / mx);
                }
            }
            double mmv_err[2] = {0, 0}, gg_float = 0, gg_q8 = 0, gg_q8n[2] = {0, 0};
            bool gg_ran = false, cpu_ran = false;
            double cpu_q8k = 0;   // 1 token, against llama.cpp's CPU backend (where the oracle computes the experts)
            float* dxq;
            CK(cudaMalloc(&dxq, (size_t) ruby::k::kMaxTok * ncols * 4));
            const int nts[2] = {1, ruby::k::kMaxTok};
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int k = 0; k < 2; ++k) {
                const int nt = nts[k];
                std::vector<float> x((size_t) nt * ncols), y((size_t) nt * nr);
                for (float& v : x) v = nd(rng);
                CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
                ruby::k::mmv(type, dw, nr, ncols, row_bytes, dx, dy, nt, 0);
                CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                for (int tk = 0; tk < nt; ++tk)
                    for (int64_t r = 0; r < nr; ++r) {
                        double s = 0, sa = 0;
                        for (int64_t c = 0; c < ncols; ++c) {
                            const double p = (double) ref[r * ncols + c] * x[(size_t) tk * ncols + c];
                            s += p;
                            sa += std::fabs(p);
                        }
                        if (sa > 0) mmv_err[k] = std::max(mmv_err[k], std::fabs(s - y[(size_t) tk * nr + r]) / sa);
                    }
                // llama.cpp's own CUDA mat-vec, against ruby with float activations and with its Q8_1 image of them
                std::vector<float> yg(y.size()), yq(y.size());
                if (ggml_mul_mat_on(g_cuda, type, raw.data(), nr, ncols, x.data(), nt, yg.data())) {
                    gg_ran = true;
                    const bool q8 = ruby::k::uses_q8_1(type) && ncols % 32 == 0;
                    if (q8) ruby::k::act_q8_1(dx, dxq, (int64_t) nt * ncols, 0);
                    ruby::k::mmv(type, dw, nr, ncols, row_bytes, q8 ? dxq : dx, dy, nt, 0);
                    CK(cudaMemcpy(yq.data(), dy, yq.size() * 4, cudaMemcpyDeviceToHost));
                    for (int tk = 0; tk < nt; ++tk)
                        for (int64_t r = 0; r < nr; ++r) {
                            double sa = 0;
                            for (int64_t c = 0; c < ncols; ++c)
                                sa += std::fabs((double) ref[r * ncols + c] * x[(size_t) tk * ncols + c]);
                            if (sa == 0) continue;
                            const size_t i = (size_t) tk * nr + r;
                            gg_float = std::max(gg_float, std::fabs((double) yg[i] - y[i]) / sa);
                            gg_q8 = std::max(gg_q8, std::fabs((double) yg[i] - yq[i]) / sa); gg_q8n[k] = std::max(gg_q8n[k], std::fabs((double) yg[i] - yq[i]) / sa);
                        }
                }
                if (k == 0 && ruby::k::cpu_uses_q8_K(type) && ncols % 256 == 0 &&
                    ggml_mul_mat_on(g_cpu, type, raw.data(), nr, ncols, x.data(), nt, yg.data())) {
                    cpu_ran = true;
                    ruby::k::act_q8_K(dx, dxq, (int64_t) nt * ncols, 0);
                    ruby::k::mmv(type, dw, nr, ncols, row_bytes, dxq, dy, nt, 0);
                    CK(cudaMemcpy(yq.data(), dy, yq.size() * 4, cudaMemcpyDeviceToHost));
                    for (int64_t r = 0; r < nr; ++r) {
                        double sa = 0;
                        for (int64_t c = 0; c < ncols; ++c) sa += std::fabs((double) ref[r * ncols + c] * x[c]);
                        if (sa > 0) cpu_q8k = std::max(cpu_q8k, std::fabs((double) yg[r] - yq[r]) / sa);
                    }
                }
            }
            CK(cudaFree(dw)); CK(cudaFree(dout)); CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dxq));
            const bool ok = dq_err <= 1e-6 && nonfinite == 0 && mmv_err[0] <= 1e-5 && mmv_err[1] <= 1e-5 &&
                            (!gg_ran || gg_q8n[0] <= 1e-5) && (!cpu_ran || cpu_q8k <= 1e-5);   // 1 token: the path the oracle runs (n_ubatch 1)
            all_ok &= ok;
            std::printf("%-8s %-44s %6lld %6lld | %9.1e | %9.1e %9.1e | %18s %9.1e %9.1e %s%s\n", ruby::gtype_name(t->type),
                        t->name.c_str(), (long long) nr, (long long) ncols, dq_err, mmv_err[0], mmv_err[1], "", gg_float,
                        gg_q8, ok ? "ok" : "FAIL", nonfinite ? " (non-finite mismatch)" : "");
            std::printf("%96s q8_1 act by tokens: 1 -> %.1e, %d -> %.1e", "", gg_q8n[0], ruby::k::kMaxTok, gg_q8n[1]);
            if (cpu_ran) std::printf("   llama.cpp CPU, q8_K act: %.1e", cpu_q8k);
            std::printf("\n");
        }
    }
    std::printf("\n%s\n", all_ok ? "ALL OK" : "SOME FAILED");
    return all_ok ? 0 : 1;
}
