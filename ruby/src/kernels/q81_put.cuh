// The Q8_1 block image of a value stream, written by the kernel that produces the values (instead of a separate
// quantize launch). Reproduces k_q8_1_blocks in mmvq.cu (llama.cpp's quantize_q8_1) as that TU compiles it with
// -use_fast_math: the PTX below is what nvcc emits there (abs.ftz, max.ftz, div.approx.ftz, round via
// add.rz.ftz + copysign 0.5, mul.ftz for d * sum), so the bytes are identical (ruby-qcheck --q81fold checks it).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

namespace ruby::k {

struct q81_block {   // ggml block_q8_1
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float q81_abs(float x) { float r; asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float q81_max(float a, float b) { float r; asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float q81_div(float a, float b) { float r; asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float q81_mul(float a, float b) { float r; asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float q81_round(float x) {   // roundf under fast-math
    float c, t, r;
    asm("copysign.f32 %0, %1, %2;" : "=f"(c) : "f"(x), "f"(0.5f));
    asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(c));
    asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(r) : "f"(t));
    return r;
}
__device__ __forceinline__ int q81_toint(float x) { int r; asm("cvt.rzi.ftz.s32.f32 %0, %1;" : "=r"(r) : "f"(x)); return r; }

// Called by all 32 lanes of a warp together, lane l holding value flat index i = 32 * b + l of the stream: writes
// block b of the image yq. (Each lane's index must share the block: i % 32 == lane.)
__device__ __forceinline__ void q81_put(float xi, int64_t i, void* yq) {
    q81_block* y = (q81_block*) yq + i / 32;
    float amax = q81_abs(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = q81_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q81_div(amax, 127.0f);
    const int8_t q = amax == 0.0f ? (int8_t) 0 : (int8_t) q81_toint(q81_round(q81_div(xi, d)));
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    y->qs[i % 32] = q;
    if (i % 32 == 0) y->ds = make_half2(d, q81_mul(d, (float) sum));
}

}  // namespace ruby::k
