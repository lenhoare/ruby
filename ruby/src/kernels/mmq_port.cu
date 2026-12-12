// ruby.cpp wide prefill: llama.cpp's MMQ (ggml-cuda mmq.cuh, MIT; int8 tensor-core tiles, Q8_1 activations)
// through ruby's own launcher. One kernel serves dense and expert matrices: column tiles from a tile list
// (expert, column range) built from the jobs' CSR, the expert's weights from a pointer table (ruby's experts live in
// cache slots and staging buffers, not one tensor). Tiles always, never stream-k. Weight types MMQ lacks (IQ1_M)
// are not supported here (callers use tgemm).
#include "mmq_port.hpp"

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/quantize.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ruby::k {
namespace {

constexpr ggml_prec PREC = GGML_PREC_Q8;

int dev_cc() {
    static int cc = [] {
        int d = 0, ma = 0, mi = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d);
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d);
        return 100 * ma + 10 * mi;
    }();
    return cc;
}
size_t dev_smpbo() {
    static size_t v = [] {
        int d = 0, s = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&s, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);
        return (size_t) s;
    }();
    return v;
}

// tile list: per expert ceil(n / J) tiles of J columns; the rest of the list empty
__global__ void k_mmq_tiles(const int* off, int nexp, int ncols, int J, int ntj, ggml_cuda_mm_id_tile_spec* ts) {
    __shared__ int base[1025];
    if (threadIdx.x == 0) {
        int a = 0;
        for (int e = 0; e < nexp; ++e) {
            base[e] = a;
            const int n = off ? off[e + 1] - off[e] : ncols;
            a += (n + J - 1) / J;
        }
        base[nexp] = a;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < ntj; t += blockDim.x) ts[t] = {0, 0, 0, 0};
    __syncthreads();
    for (int e = threadIdx.x; e < nexp; e += blockDim.x) {
        const int lo = off ? off[e] : 0, hi = off ? off[e + 1] : ncols;
        for (int t = base[e], c = lo; c < hi; ++t, c += J) ts[t] = {e, c, min(c + J, hi), 0};
    }
}
__global__ void k_split_sum(const float* t, int n, int64_t stride, float* d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    float a = t[i];
    for (int z = 1; z < n; ++z) a += t[z * stride + i];
    d[i] = a;
}
int dev_nsm() {
    static int n = [] {
        int d = 0, v = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d);
        return v;
    }();
    return n;
}
// the activation row of each compact column (job / x_div) and the padded destination list
__global__ void k_mmq_rows(const int* jobs, int n, int pad, int x_div, int* src, int* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n + pad) {
        const int j = i < n ? (jobs ? jobs[i] : i) : 0;
        if (i < n) src[i] = j / x_div;
        dst[i] = j;
    }
}

template <ggml_type type, int J, bool fallback>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback, PREC), ggml_cuda_mmq_get_occupancy(type, J, fallback, PREC))
__global__ void k_mmq(const void* const* tab, int ts_stride, const int* __restrict__ y, const int* __restrict__ ids_dst,
                      const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec, float* __restrict__ dst, int nrows_x,
                      int stride_row_x, int ncols_y, int stride_col_dst, int blocks_per_ne00, int kb_per_split,
                      int64_t split_stride, float* __restrict__ dst2, int nti) {
    if (ggml_cuda_mmq_get_config(type, J, fallback, PREC).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, fallback, PREC) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback, PREC);
    extern __shared__ int ids_sm[];
    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[blockIdx.x];
    if (tsj.col_low == tsj.col_high) return;
    int it = blockIdx.y;
    int tab_off = 0;
    if (dst2 && it >= nti) { it -= nti; tab_off = 1; dst = dst2; }   // fused pair: the second matrix (tab entry + 1)
    const char* x = (const char*) tab[(int64_t) tsj.expert * ts_stride + tab_off];
    if (!x) return;
    // split K (dense matrices with few tiles): the blockIdx.z-th range of K blocks into its own copy of dst
    const int kb0 = blockIdx.z * kb_per_split, kb1 = min(blocks_per_ne00, kb0 + kb_per_split);
    if (kb0 >= kb1) return;
    dst += blockIdx.z * split_stride;
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
        const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
        if (j0 + nwarps * warp_size > J && j >= J) break;
        ids_sm[j] = ids_dst[tsj.col_low + j];
    }
    __syncthreads();
    const int offset_y = tsj.col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    const int tile_x_i_max = nrows_x - it * I - 1;
    const int offset_x = it * I * stride_row_x;
    mul_mat_q_process_tile<type, J, fallback, false, PREC, false>(
        x, nullptr, offset_x, y + offset_y, ids_sm, dst + it * I, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0.0f, nullptr,
        nullptr, stride_row_x, ncols_y, stride_col_dst, tile_x_i_max, tsj.col_high - tsj.col_low, kb0, kb1);
}

template <ggml_type type>
constexpr size_t block_bytes() {
    if constexpr (type == GGML_TYPE_Q4_K) return sizeof(block_q4_K);
    else if constexpr (type == GGML_TYPE_Q5_K) return sizeof(block_q5_K);
    else if constexpr (type == GGML_TYPE_Q6_K) return sizeof(block_q6_K);
    else if constexpr (type == GGML_TYPE_Q8_0) return sizeof(block_q8_0);
    else if constexpr (type == GGML_TYPE_IQ4_XS) return sizeof(block_iq4_xs);
    else if constexpr (type == GGML_TYPE_IQ2_XXS) return sizeof(block_iq2_xxs);
    else if constexpr (type == GGML_TYPE_IQ2_XS) return sizeof(block_iq2_xs);
    else if constexpr (type == GGML_TYPE_IQ2_S) return sizeof(block_iq2_s);
    else if constexpr (type == GGML_TYPE_IQ3_XXS) return sizeof(block_iq3_xxs);
    else if constexpr (type == GGML_TYPE_IQ3_S) return sizeof(block_iq3_s);
    else return 0;
}

template <ggml_type type, int J, bool fallback>
void launch(const MmqCall& c, cudaStream_t s) {
    const int cc = dev_cc();
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, PREC);
    const int nbytes = (int) mmq_get_nbytes_shared(config, cc);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_mmq<type, J, fallback>, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes);
        attr = true;
    }
    const int nti = (int) ((c.nrows + config.I - 1) / config.I);
    const int qk = ggml_cuda_type_traits<type>::qk;
    const int nkb = (int) (c.K / qk), bpi = config.K_vram / qk;
    // dense with few tiles: split K so the grid fills the GPU (partial sums into c.split_tmp, then summed)
    int split = 1;
    const int ntiles = (c.tiles_dense ? (c.ncols + J - 1) / J : c.ntj) * nti;
    if (c.split_tmp && !c.dst2 && c.tiles_dense && ntiles < 2 * dev_nsm()) {
        split = std::min((2 * dev_nsm() + ntiles - 1) / ntiles, std::max(1, nkb / bpi / 2));
        split = std::min(split, c.split_max);
    }
    const int kbs = ((nkb + split - 1) / split + bpi - 1) / bpi * bpi;
    split = (nkb + kbs - 1) / kbs;
    float* out = split > 1 ? c.split_tmp : c.dst;
    const int64_t sstride = (int64_t) c.ncols * c.nrows;
    const dim3 grid((unsigned) c.ntj, (unsigned) (c.dst2 ? 2 * nti : nti), (unsigned) split), block(32, config.nthreads / 32, 1);
    k_mmq<type, J, fallback><<<grid, block, nbytes, s>>>(c.tab, c.ts, (const int*) c.y, c.ids_dst, c.tiles, out,
                                                         (int) c.nrows, (int) (c.row_bytes / block_bytes<type>()),
                                                         c.ncols, (int) c.nrows, nkb, kbs, sstride, c.dst2, nti);
    if (split > 1) k_split_sum<<<(unsigned) ((sstride + 255) / 256), 256, 0, s>>>(c.split_tmp, split, sstride, c.dst);
}

using Fn = void (*)(const MmqCall&, cudaStream_t);
template <ggml_type type>
Fn pick(int J, bool fallback) {
#define C(j) if (J == j) return fallback ? launch<type, j, true> : launch<type, j, false>;
    C(16) C(32) C(64) C(128)
#undef C
    return nullptr;
}
Fn pick_type(int type, int J, bool fallback) {
    switch ((ggml_type) type) {
#define X(n) case GGML_TYPE_##n: return pick<GGML_TYPE_##n>(J, fallback);
        X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S)
#undef X
    default: return nullptr;
    }
}

}  // namespace

bool mmq_supported(int type) { return pick_type(type, 32, false) != nullptr; }

int mmq_pick_J(int type, int64_t nrows, int ncols_per_tile) {
    const bool fallback = ggml_cuda_mmq_needs_fallback(nrows);
    const int cc = dev_cc();
    for (int J : {16, 32, 64, 128}) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config((ggml_type) type, J, fallback, cc, PREC);
        if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, cc) > dev_smpbo()) continue;
        if (J >= ncols_per_tile || J == 128) return J;
    }
    return 32;
}

size_t mmq_y_bytes(int ncols, int64_t K) {
    const int64_t Kp = GGML_PAD(K, MATRIX_ROW_PADDING);
    return (size_t) ncols * Kp * sizeof(block_q8_1_mmq) / QK8_1_MMQ + 128 * sizeof(block_q8_1_mmq) + 4096;
}
size_t mmq_scratch_bytes(int ncols, int nexp) {
    return (size_t) (ncols / 16 + nexp + 2) * sizeof(ggml_cuda_mm_id_tile_spec) + (size_t) (2 * ncols + 256) * 4 + 256;
}

void mmq_prepare(int type, const float* x, int64_t K, const int* off, const int* jobs, int nexp, int ncols, int x_div,
                 int J, void* y, void* scratch, MmqCall& c, cudaStream_t s) {
    char* p = (char*) scratch;
    const int ntj = (ncols + J - 1) / J + nexp;
    c.tiles = (ggml_cuda_mm_id_tile_spec*) p;
    p += GGML_PAD((size_t) ntj * sizeof(ggml_cuda_mm_id_tile_spec), 256);
    int* src = (int*) p;
    p += GGML_PAD((size_t) ncols * 4, 256);
    int* dsti = (int*) p;
    c.ids_dst = dsti;
    c.ntj = ntj;
    c.ncols = ncols;
    c.K = K;
    c.y = y;
    c.tiles_dense = off == nullptr;
    k_mmq_tiles<<<1, 256, 0, s>>>(off, off ? nexp : 1, ncols, J, ntj, c.tiles);
    k_mmq_rows<<<(ncols + 128 + 255) / 256, 256, 0, s>>>(jobs, ncols, 128, x_div, src, dsti);
    const int64_t Kp = GGML_PAD(K, MATRIX_ROW_PADDING);
    quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, src, y, (ggml_type) type, K, K, 0, 0, Kp, ncols, 1, 1, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmq_prepare: ") + cudaGetErrorString(e));
}

void mmq_run(int type, int J, const MmqCall& c, cudaStream_t s) {
    Fn f = pick_type(type, J, ggml_cuda_mmq_needs_fallback(c.nrows));
    if (!f) throw std::runtime_error("mmq: unsupported type " + std::to_string(type));
    f(c, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmq: ") + cudaGetErrorString(e));
}

}  // namespace ruby::k

// ggml symbols the headers reference (ruby does not link ggml's CUDA backend)
extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "ggml abort %s:%d %s\n", file, line, fmt);
    std::abort();
}

// the ggml-cuda runtime the ported launch helpers call (quantize.cu): ruby's device, no PDL
void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line, const char* msg) {
    std::fprintf(stderr, "CUDA error %s in %s (%s:%d): %s\n", msg, func, file, line, stmt);
    std::abort();
}
int ggml_cuda_get_device() {
    int d = 0;
    cudaGetDevice(&d);
    return d;
}
bool ggml_cuda_kernel_can_use_pdl(const void*) { return false; }
const ggml_cuda_device_info& ggml_cuda_info() {
    static ggml_cuda_device_info info = [] {
        ggml_cuda_device_info i = {};
        int n = 0;
        cudaGetDeviceCount(&n);
        i.device_count = i.physical_device_count = n;
        for (int d = 0; d < n && d < GGML_CUDA_MAX_DEVICES; ++d) {
            cudaDeviceProp p;
            cudaGetDeviceProperties(&p, d);
            auto& v = i.devices[d];
            v.cc = 100 * p.major + 10 * p.minor;
            v.nsm = p.multiProcessorCount;
            v.smpb = p.sharedMemPerBlock;
            v.smpbo = p.sharedMemPerBlockOptin;
            v.warp_size = p.warpSize;
            v.total_vram = p.totalGlobalMem;
            v.physical_device = d;
            v.physical_share_count = 1;
        }
        return i;
    }();
    return info;
}
