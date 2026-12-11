// ruby.cpp reference weight kernels (milestone 2: correct first; the fast expert/HC kernels come in milestone 5).
// type is the ggml type id (GType). Rows are contiguous, row_bytes apart (ne0 / QK * block bytes for a packed tensor).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ruby::k {

constexpr int kMaxTok = 4;   // the verify window (W = 3) plus one

bool supported(int type);
// out[r][c] = W[r][c] as float
void dequant(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, float* out, cudaStream_t s);
// y[t][r] = sum_c W[r][c] * x[t][c] for t < nt (nt <= kMaxTok); x is nt x ncols, y is nt x nrows (fp32)
void mmv(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, const float* x, float* y, int nt,
         cudaStream_t s);

// out[i] = row ids[i] of a table (device or host-mapped memory) as floats, i < n
void embed_rows(int type, const void* table, size_t row_bytes, int64_t ncols, const int* ids, int n, float* out,
                cudaStream_t s);
// njobs mat-vecs with weights chosen on the device: y[j] = W_j x[j / x_div] with W_j = ptrs[j] (a device array; null
// skips the job, y[j] untouched). Each row is computed exactly as mmv with nt = 1 (bit-identical).
void mmv_ptrs(int type, const void* const* ptrs, int njobs, int64_t nrows, int64_t ncols, size_t row_bytes,
              const float* x, int x_div, float* y, cudaStream_t s);

// llama.cpp's CUDA mat-vec (mmvq) multiplies quantized weights by a Q8_1 image of the activations, not by the floats.
// True for the types it does that for (every quantized type; F32/F16/BF16 weights use float activations).
bool uses_q8_1(int type);
// out = the activations llama.cpp's mmvq effectively uses: per 32 values d = amax/127, q = round(x/d) (its
// quantize_q8_1, fast-math division), value q * half(d). n must be a multiple of 32. Feed `out` to mmv as x for an
// oracle-tight comparison.
void act_q8_1(const float* x, float* out, int64_t n, cudaStream_t s);

// out = the activations llama.cpp's CPU path effectively uses for K-quant and i-quant weights (its vec_dot_type Q8_K;
// the oracle computes the experts on the CPU): per 256 values, max = the signed value of largest magnitude,
// iscale = -127/max, q = round-half-even(iscale*x) (at most 127), value q * (1/iscale). n must be a multiple of 256.
// mmv of two matrices (same type, width, row bytes, x) in one launch: y0 [nt][n0] = W0 x, y1 [nt][n1] = W1 x
void mmv2(int type, const void* w0, int64_t n0, float* y0, const void* w1, int64_t n1, float* y1, int64_t ncols,
          size_t row_bytes, const float* x, int nt, cudaStream_t s);
void act_q8_K(const float* x, float* out, int64_t n, cudaStream_t s);
// the same Q8_K image as int8 values q [n] and block scales d [n/256] (value = q * d), for the integer expert kernels
// h = swiglu(g, u) (k_swiglu's; h may be null) and act_q8_K_int's image of h, in one kernel
void swiglu_q8_K_int(const float* g, const float* u, float* h, int8_t* q, float* d, int64_t n, cudaStream_t s);
void act_q8_K_int(const float* x, int8_t* q, float* d, int64_t n, cudaStream_t s);
// true for the types whose CPU vec_dot_type is Q8_K
bool cpu_uses_q8_K(int type);

}  // namespace ruby::k
