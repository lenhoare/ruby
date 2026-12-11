// ruby.cpp dense mat-vec on int8 (Q8_1 block) activations: llama.cpp's CUDA mmvq arithmetic, each column
// bit-identical to llama.cpp's one-token kernel on this GPU; up to 4 columns in one launch (see mmvq.cu)
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ruby::k {

bool mmvq_supported(int type);   // Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS
// bytes of the Q8_1 block image of n values (n a multiple of 32)
size_t q8_1_blocks_bytes(int64_t n);
// llama.cpp's quantize_q8_1: x [n] (columns of ncols values back to back, ncols a multiple of 32) -> block_q8_1 [n/32]
void act_q8_1_blocks(const float* x, void* yq, int64_t n, cudaStream_t s);
// y [nt][nrows] = W x for the nt columns of yq (each ncols / 32 blocks)
void mmvq(int type, const void* w, int64_t nrows, int64_t ncols, size_t row_bytes, const void* yq, float* y, int nt,
          cudaStream_t s);
// nseg (1..4) matrices of one type and width on the same activation, one launch: y[i] [nt][nrows[i]] = W_i x
void mmvq_multi(int type, int nseg, const void* const* w, const int64_t* nrows, float* const* y, int64_t ncols,
                size_t row_bytes, const void* yq, int nt, cudaStream_t s);
// tuning: force rows per block (1, 2, 4, 8; <= 0 = the tuned table)
void mmvq_set_rpb(int rpb);

}  // namespace ruby::k
