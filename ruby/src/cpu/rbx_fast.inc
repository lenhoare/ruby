// ruby's faster CPU expert kernels. Included at the end of ggml_port.c (its helpers and grids are static there).
//
// Bit-exactness: ggml's IQ dot products are exact integer sums per 32-bit lane, then one float FMA per lane per
// super-block (accumf = fma(d, float(lane sum), accumf)), then hsum_float_8. These kernels change how the weights are
// decoded (gathers instead of scalar lookups) and how many rows run together (independent chains for the out-of-order
// core), but keep every lane's integer sum and every float operation in ggml's order, so each row's result is the
// same bits.
//
// rows functions: s[r] = dot(row r, y) for nr rows of bx bytes each starting at vx; n columns.

// ---- IQ3_S

// one super-block's two lane sums for a row (ggml: sumi1 + sumi2), weights by gather
static inline __m256i rbx_iq3s_block(const block_iq3_s* GGML_RESTRICT xb, const int8_t* GGML_RESTRICT q8,
                                     const __m256i mask1, const __m256i mask2, const __m256i idx_shift,
                                     const __m256i idx_mask) {
    const uint8_t* GGML_RESTRICT qs = xb->qs;
    const uint8_t* GGML_RESTRICT qh = xb->qh;
    const uint16_t* GGML_RESTRICT signs = (const uint16_t*) xb->signs;
    __m256i sumi1 = _mm256_setzero_si256();
    __m256i sumi2 = _mm256_setzero_si256();
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
        const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) qs)); qs += 16;
        __m256i i0 = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib32 + 0]), idx_shift), idx_mask);
        __m256i i1 = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib32 + 1]), idx_shift), idx_mask);
        i0 = _mm256_or_si256(i0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
        i1 = _mm256_or_si256(i1, _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));
        const __m256i q2_1 = _mm256_i32gather_epi32((const int*) iq3s_grid, i0, 4);
        const __m256i q2_2 = _mm256_i32gather_epi32((const int*) iq3s_grid, i1, 4);

        __m256i aux256 = _mm256_set1_epi32(signs[0] | (signs[1] << 16));
        aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
        const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
        const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
        aux256 = _mm256_set1_epi32(signs[2] | (signs[3] << 16));
        aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
        const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
        const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
        signs += 4;

        const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
        const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
        const uint16_t ls1 = xb->scales[ib32 / 2] & 0xf;
        const uint16_t ls2 = xb->scales[ib32 / 2] >> 4;
        sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1)));
        sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1)));
    }
    return _mm256_add_epi32(sumi1, sumi2);
}

#define RBX_IQ3S_CONSTS                                                                                               \
    static const uint8_t k_mask1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,                              \
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};                             \
    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04,           \
                                        0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20,           \
                                        0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};                \
    const __m256i mask1 = _mm256_loadu_si256((const __m256i*) k_mask1);                                             \
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*) k_mask2);                                             \
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);                                              \
    const __m256i idx_mask = _mm256_set1_epi32(256);

// gather, one row at a time
void rbx_rows_iq3_s_g1(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT vx, size_t bx,
                       const void* GGML_RESTRICT vy, int nr) {
    RBX_IQ3S_CONSTS
    const block_q8_K* GGML_RESTRICT y = vy;
    const int nb = n / QK_K;
    for (int r = 0; r < nr; ++r) {
        const block_iq3_s* GGML_RESTRICT x = (const block_iq3_s*) ((const char*) vx + (size_t) r * bx);
        __m256 accumf = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
            const __m256i sumi = rbx_iq3s_block(&x[i], y[i].qs, mask1, mask2, idx_shift, idx_mask);
            accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accumf);
        }
        s[r] = hsum_float_8(accumf);
    }
}

// gather, four rows interleaved per super-block (independent chains), the rest one by one
void rbx_rows_iq3_s_g4(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT vx, size_t bx,
                       const void* GGML_RESTRICT vy, int nr) {
    RBX_IQ3S_CONSTS
    const block_q8_K* GGML_RESTRICT y = vy;
    const int nb = n / QK_K;
    int r = 0;
    for (; r + 4 <= nr; r += 4) {
        const block_iq3_s* GGML_RESTRICT x0 = (const block_iq3_s*) ((const char*) vx + (size_t) (r + 0) * bx);
        const block_iq3_s* GGML_RESTRICT x1 = (const block_iq3_s*) ((const char*) vx + (size_t) (r + 1) * bx);
        const block_iq3_s* GGML_RESTRICT x2 = (const block_iq3_s*) ((const char*) vx + (size_t) (r + 2) * bx);
        const block_iq3_s* GGML_RESTRICT x3 = (const block_iq3_s*) ((const char*) vx + (size_t) (r + 3) * bx);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = y[i].d;
            const __m256i s0 = rbx_iq3s_block(&x0[i], y[i].qs, mask1, mask2, idx_shift, idx_mask);
            const __m256i s1 = rbx_iq3s_block(&x1[i], y[i].qs, mask1, mask2, idx_shift, idx_mask);
            const __m256i s2 = rbx_iq3s_block(&x2[i], y[i].qs, mask1, mask2, idx_shift, idx_mask);
            const __m256i s3 = rbx_iq3s_block(&x3[i], y[i].qs, mask1, mask2, idx_shift, idx_mask);
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x0[i].d) * yd), _mm256_cvtepi32_ps(s0), a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x1[i].d) * yd), _mm256_cvtepi32_ps(s1), a1);
            a2 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x2[i].d) * yd), _mm256_cvtepi32_ps(s2), a2);
            a3 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x3[i].d) * yd), _mm256_cvtepi32_ps(s3), a3);
        }
        s[r + 0] = hsum_float_8(a0);
        s[r + 1] = hsum_float_8(a1);
        s[r + 2] = hsum_float_8(a2);
        s[r + 3] = hsum_float_8(a3);
    }
    if (r < nr) rbx_rows_iq3_s_g1(n, s + r, (const char*) vx + (size_t) r * bx, bx, vy, nr - r);
}

// ggml's own kernel, row by row (the reference and the baseline)
void rbx_rows_iq3_s_ref(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT vx, size_t bx,
                        const void* GGML_RESTRICT vy, int nr) {
    for (int r = 0; r < nr; ++r) rbx_vec_dot_iq3_s_q8_K(n, s + r, 0, (const char*) vx + (size_t) r * bx, 0, vy, 0, 1);
}

// ---- IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS: ggml's kernels with the grid and sign lookups done by gathers

static inline float rbx_dot_iq2_s_g(int n, const block_iq2_s* GGML_RESTRICT x, const block_q8_K* GGML_RESTRICT y) {
    static const uint8_t k_mask1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    const __m256i mask1 = _mm256_loadu_si256((const __m256i*) k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*) k_mask2);
    const __m128i hshift = _mm_set_epi32(2, 4, 6, 8);
    const __m128i m300 = _mm_set1_epi32(0x300);
    const int nb = n / QK_K;
    uint64_t aux64;
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t* GGML_RESTRICT qs = x[i].qs;
        const uint8_t* GGML_RESTRICT qh = x[i].qh;
        const uint16_t* GGML_RESTRICT signs = (const uint16_t*) (x[i].qs + QK_K / 8);
        const int8_t* GGML_RESTRICT q8 = y[i].qs;
        memcpy(&aux64, x[i].scales, 8);
        const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64 >> 4, aux64), m4), 1), m1);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales8);
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            int32_t w0, w1;
            memcpy(&w0, qs, 4);
            memcpy(&w1, qs + 4, 4);
            const __m128i i1 = _mm_or_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(w0)),
                                            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh[ib32 + 0]), hshift), m300));
            const __m128i i2 = _mm_or_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(w1)),
                                            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh[ib32 + 1]), hshift), m300));
            const __m256i q2_1 = _mm256_i32gather_epi64((const long long*) iq2s_grid, i1, 8);
            const __m256i q2_2 = _mm256_i32gather_epi64((const long long*) iq2s_grid, i2, 8);
            qs += 8;
            __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
            aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t) signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
            signs += 4;
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32 + 0)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32 + 1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    return 0.125f * hsum_float_8(accumf);
}

static inline float rbx_dot_iq2_xxs_g(int n, const block_iq2_xxs* GGML_RESTRICT x, const block_q8_K* GGML_RESTRICT y) {
    const long long* signs64 = (const long long*) keven_signs_q2xs;
    const __m128i sshift = _mm_set_epi32(21, 14, 7, 0);
    const __m128i m127 = _mm_set1_epi32(127);
    const int nb = n / QK_K;
    uint32_t aux32[4];
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t* GGML_RESTRICT q2 = x[i].qs;
        const int8_t* GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_i32gather_epi64((const long long*) iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) aux32[0])), 8);
            const __m256i q2_2 = _mm256_i32gather_epi64((const long long*) iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) aux32[2])), 8);
            const __m256i s2_1 = _mm256_i32gather_epi64(signs64, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[1]), sshift), m127), 8);
            const __m256i s2_2 = _mm256_i32gather_epi64(signs64, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[3]), sshift), m127), 8);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[1] >> 28;
            const uint16_t ls2 = aux32[3] >> 28;
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1)));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1)));
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    return 0.125f * hsum_float_8(accumf);
}

static inline float rbx_dot_iq3_xxs_g(int n, const block_iq3_xxs* GGML_RESTRICT x, const block_q8_K* GGML_RESTRICT y) {
    const long long* signs64 = (const long long*) keven_signs_q2xs;
    const __m128i sshift = _mm_set_epi32(21, 14, 7, 0);
    const __m128i m127 = _mm_set1_epi32(127);
    const int nb = n / QK_K;
    uint32_t aux32[2];
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t* GGML_RESTRICT q3 = x[i].qs;
        const uint8_t* GGML_RESTRICT gas = x[i].qs + QK_K / 4;
        const int8_t* GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q2_1 = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q3)), 4);
            q3 += 8;
            const __m256i q2_2 = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q3)), 4);
            q3 += 8;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_i32gather_epi64(signs64, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[0]), sshift), m127), 8);
            const __m256i s2_2 = _mm256_i32gather_epi64(signs64, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[1]), sshift), m127), 8);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1)));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1)));
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    return 0.25f * hsum_float_8(accumf);
}

static inline float rbx_dot_iq2_xs_g(int n, const block_iq2_xs* GGML_RESTRICT x, const block_q8_K* GGML_RESTRICT y) {
    const __m256i mone = _mm256_set1_epi8(1);
    static const char block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06};
    static const char block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e};
    static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const __m256i bit_selector_mask = _mm256_loadu_si256((const __m256i*) bit_selector_mask_bytes);
    const __m256i block_sign_shuffle_1 = _mm256_loadu_si256((const __m256i*) block_sign_shuffle_mask_1);
    const __m256i block_sign_shuffle_2 = _mm256_loadu_si256((const __m256i*) block_sign_shuffle_mask_2);
    static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00};
    const __m256i bit_helper = _mm256_loadu_si256((const __m256i*) k_bit_helper);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    const long long* grid = (const long long*) iq2xs_grid;
    const int nb = n / QK_K;
    uint64_t aux64;
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t* GGML_RESTRICT q2 = x[i].qs;
        const int8_t* GGML_RESTRICT q8 = y[i].qs;
        memcpy(&aux64, x[i].scales, 8);
        __m128i stmp = _mm_set1_epi64x(aux64);
        stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 4) {
            const __m256i q2_data = _mm256_loadu_si256((const __m256i*) q2); q2 += 16;
            const __m256i gidx = _mm256_and_si256(q2_data, m511);
            const __m256i partial_sign_bits = _mm256_srli_epi16(q2_data, 9);
            const __m256i partial_sign_bits_upper = _mm256_srli_epi16(q2_data, 13);
            const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);
            const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
            const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
            const __m256i ilo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(gidx));        // gindex 0..7
            const __m256i ihi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(gidx, 1));   // gindex 8..15
            const __m256i q2_1 = _mm256_i32gather_epi64(grid, _mm256_castsi256_si128(ilo), 8);
            const __m256i q2_2 = _mm256_i32gather_epi64(grid, _mm256_extracti128_si256(ilo, 1), 8);
            const __m256i q2_3 = _mm256_i32gather_epi64(grid, _mm256_castsi256_si128(ihi), 8);
            const __m256i q2_4 = _mm256_i32gather_epi64(grid, _mm256_extracti128_si256(ihi, 1), 8);
            const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
            const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
            const __m256i full_signs_1 = MM256_SET_M128I(full_signs_l, full_signs_l);
            const __m256i full_signs_2 = MM256_SET_M128I(full_signs_h, full_signs_h);
            __m256i signs;
            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, _mm256_or_si256(signs, mone));
            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, _mm256_or_si256(signs, mone));
            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_3 = _mm256_sign_epi8(q8_3, _mm256_or_si256(signs, mone));
            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_4 = _mm256_sign_epi8(q8_4, _mm256_or_si256(signs, mone));
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i dot3 = _mm256_maddubs_epi16(q2_3, q8s_3);
            const __m256i dot4 = _mm256_maddubs_epi16(q2_4, q8s_4);
            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32 + 0)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32 + 1)));
            const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32 + 2)));
            const __m256i sc4 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32 + 3)));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc3));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc4));
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    return 0.125f * hsum_float_8(accumf);
}

#define RBX_ROWS(T, BT)                                                                                              \
    void rbx_rows_##T##_g1(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT vx, size_t bx,                  \
                           const void* GGML_RESTRICT vy, int nr) {                                                  \
        for (int r = 0; r < nr; ++r)                                                                                  \
            s[r] = rbx_dot_##T##_g(n, (const BT*) ((const char*) vx + (size_t) r * bx), (const block_q8_K*) vy);    \
    }                                                                                                                 \
    void rbx_rows_##T##_ref(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT vx, size_t bx,                 \
                            const void* GGML_RESTRICT vy, int nr) {                                                 \
        for (int r = 0; r < nr; ++r) rbx_vec_dot_##T##_q8_K(n, s + r, 0, (const char*) vx + (size_t) r * bx, 0, vy, 0, 1); \
    }
RBX_ROWS(iq2_s, block_iq2_s)
RBX_ROWS(iq2_xxs, block_iq2_xxs)
RBX_ROWS(iq3_xxs, block_iq3_xxs)
RBX_ROWS(iq2_xs, block_iq2_xs)
