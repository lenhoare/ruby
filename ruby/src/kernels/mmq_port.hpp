// ruby.cpp wide prefill: llama.cpp's MMQ kernels (int8 tensor cores) with per-expert weight pointers
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

struct ggml_cuda_mm_id_tile_spec;

namespace ruby::k {
struct MmqCall {
    const void* const* tab = nullptr;   // weights: tab[expert * ts] (dense: one entry)
    int ts = 1;
    const void* y = nullptr;            // the Q8_1 (MMQ layout) columns, compact (expert order)
    const int* ids_dst = nullptr;       // compact column -> destination row
    ggml_cuda_mm_id_tile_spec* tiles = nullptr;
    int ntj = 0, ncols = 0;
    int64_t nrows = 0, K = 0;
    size_t row_bytes = 0;
    float* dst = nullptr;               // dst[row][nrows]
    float* dst2 = nullptr;              // set: a fused pair, tab[e * ts + 1] (same type and shape) into dst2
    float* split_tmp = nullptr;         // dense: split_max copies of dst for split-K partial sums (null: no split)
    int split_max = 1;
    bool tiles_dense = false;
};
bool mmq_supported(int type);
int mmq_pick_J(int type, int64_t nrows, int ncols_per_tile);
size_t mmq_y_bytes(int ncols, int64_t K);
size_t mmq_scratch_bytes(int ncols, int nexp);
// the activations (x [rows][K] float; compact column c reads row jobs[c] / x_div, jobs null: c) quantized for type,
// and the tile list (off: the jobs' CSR per expert, null: dense). Fills c's y, ids_dst, tiles, ntj, ncols, K.
void mmq_prepare(int type, const float* x, int64_t K, const int* off, const int* jobs, int nexp, int ncols, int x_div,
                 int J, void* y, void* scratch, MmqCall& c, cudaStream_t s);
void mmq_run(int type, int J, const MmqCall& c, cudaStream_t s);
}  // namespace ruby::k
