#pragma once
// ruby.cpp expert kernels, prototype (bench/rexp.cu). IQ3_S gate/up + down, n_embd 2048, n_ff 512.
#include <cuda_runtime.h>
#include <cstdint>

namespace ruby {

// Lossless repack of IQ3_S rows (k weights each) from GGUF super-blocks to the per-row array layout the kernels read.
void rx_repack_iq3s_rows(const uint8_t* src, uint8_t* dst, int nrows, int k);

// The grouped call, same contract as Strata's native_expert_grouped: groups = experts (blob = [gate | up | down],
// repacked), entries e in [grp_start[g], grp_start[g+1]) take token ent_tok[e] and write out row ent_dst[e].
// At most 3 entries a group (T = 3). hq: scratch for entries * 16 q8_1 blocks.
void rx_expert_iq3s(const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups, const int* ent_dst,
                    const int* ent_tok, int cap_groups, const void* xq, void* hq, float* out, cudaStream_t s);

}  // namespace ruby
