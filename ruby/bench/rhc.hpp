#pragma once
// ruby.cpp hyper-connection read prototype (bench/rhc.cu): 3 tokens, n_embd 2048, hc 4, hc_lr 256, Q8_0 weights.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ruby {

struct RhcArgs {
    const float* R;         // [3][8192] residual streams
    float* Rp;              // [3][8192] R', must not alias R (other blocks still read R while it is written)
    bool apply;             // fold the previous half's write
    const float* bo_prev;   // [3][2048]
    const float* inj_prev;  // [3][4]
    const float* w_norm;    // [8192]
    const uint8_t* wdi;     // hc_*_down_inject, 260 repacked Q8_0 rows of 8192
    const uint8_t* wup;     // hc_*_up, 8192 repacked Q8_0 rows of 256
    float* P;               // scratch, rhc_scratch_floats(): zero before the first read, kept zeroed by the kernels
    float* S;               // = P + 260 * 3 * 4
    unsigned* counter;      // zero before the first read
    float* inject_out;      // [3][4]
    float* mixed;           // [3][2048]
    float eps;
    const float* xr_in = nullptr;   // persistent kernel, pre-fused variant: R' * w_norm [3][8192] from the previous kernel
    const float* ss_in = nullptr;
    int pf_frac = 0;
    unsigned long long* tstamp = nullptr;   // debug: per block 8 globaltimer stamps                // persistent kernel: prefetch this many quarters of the up weights to L2 at launch   //   and its sums of squares per 128-column chunk [3][64]
};

void rhc_repack_q8_0_rows(const uint8_t* src, uint8_t* dst, int nrows, int k);
size_t rhc_scratch_floats();
// the up rows in the kernel's interleaved layout (default up kernel; RHC_UP_MODE=4 takes the plain repack instead)
void rhc_repack_up_interleaved(const uint8_t* src, uint8_t* dst);
void rhc_read3(const RhcArgs& a, cudaStream_t s);

// The persistent single-kernel read (bench/rhc_fused.cu): wdi in its own repack (rhc_fused_repack_down), wup in rhc_fused_repack_up; P = scratch of rhc_fused_scratch_floats(). pre: take xr_in / ss_in instead of R / bo.
void rhc_fused_repack_down(const uint8_t* src, uint8_t* dst);
void rhc_fused_repack_up(const uint8_t* src, uint8_t* dst);
size_t rhc_fused_scratch_floats();
bool rhc_fused_check();
void rhc_fused_read3(const RhcArgs& a, cudaStream_t s, bool pre);
void rhc_epilogue_standin_launch(const RhcArgs& a, float* xr, float* ss, cudaStream_t s);
void rhc_sync_probe(int ns, float* p, cudaStream_t s);

}  // namespace ruby
