// ruby.cpp wide-prefill GEMM on tensor cores (fp16 tiles, fp32 accumulation): not bit-identical to the mat-vecs
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ruby::k {
bool tgemm_supported(int type);
int tgemm_k_align();   // K must be a multiple of it
size_t tgemm_act_bytes(int ncol, int64_t K);
// the activation image: xh [ncol][K] fp16 (tgemm_act_bytes), xs [ncol] the column's power-of-two scale
void tgemm_prep(const float* x, int ncol, int64_t K, void* xh, float* xs, cudaStream_t s);
// y[c][nrows] = W x[c] for c < ncol
void tgemm(int type, const void* w, int64_t nrows, int64_t K, size_t row_bytes, const void* xh, const float* xs,
           int ncol, float* y, cudaStream_t s);
// experts: expert e's jobs jobs[off[e] .. off[e + 1]) (<= maxcols), weights tab[e * ts]; job j reads activation
// column j / x_div and writes y[j][nrows]
void tgemm_experts(int type, const void* const* tab, int ts, const int* off, const int* jobs, int nexp, int maxcols,
                   int64_t nrows, int64_t K, size_t row_bytes, const void* xh, const float* xs, int x_div, float* y,
                   cudaStream_t s);
}  // namespace ruby::k
