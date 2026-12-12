// ruby.cpp routed-expert mat-vec on the Q8_K image in integers: ggml's CPU vec_dot_<type>_q8_K superblock integers,
// exactly, with one float product per superblock (see mmvk.cu)
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ruby::k {

bool mmvk_supported(int type);   // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, Q4_K
// job j: y[j] [nrows] = W_j x_(j / x_div); x as act_q8_K_int's image (q [ncols] per column, d [ncols / 256])
void mmvk_ptrs(int type, const void* const* ptrs, int njobs, int64_t nrows, int64_t ncols, size_t row_bytes,
               const int8_t* xq, const float* xd, int x_div, float* y, cudaStream_t s);
// mmvk_ptrs where jobs with the same expert pointer (at most 4 of each) are done by one block, each weight sub-block
// decoded once for all their columns; the same results
void mmvk_ptrs_shared(int type, const void* const* ptrs, int njobs, int64_t nrows, int64_t ncols, size_t row_bytes,
                      const int8_t* xq, const float* xd, int x_div, float* y, cudaStream_t s,
                      const void* const* ptrs2 = nullptr, float* y2 = nullptr,   // + a second matrix set, same x
                      const int* mask = nullptr, int want = 0);   // mask: only jobs j with mask[j] == want
void mmvk(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, const int8_t* xq, const float* xd,
          float* y, cudaStream_t s);

// wide prefill: expert e's jobs jobs[off[e] .. off[e + 1]) (expert_csr), weights w[e] (null: skipped); y[j][nrows] as
// mmvk_ptrs, per column bit-identical; w2/y2: a second matrix set on the same jobs (or null)
void expert_csr(const int* ids, int nj, int nexp, int* off, int* jobs, cudaStream_t s);
void mmvk_wide(int type, const void* const* w, float* y, const void* const* w2, float* y2, const int* off,
               const int* jobs, int nexp, int64_t nrows, int64_t ncols, size_t row_bytes, const int8_t* xq,
               const float* xd, int x_div, cudaStream_t s, int ws = 1);   // ws: w[e * ws]
}  // namespace ruby::k
