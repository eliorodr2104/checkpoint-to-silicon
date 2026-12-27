// MXFP4 matrices as checkpoints store them (WIDTH_MX4, src/quant/quant.h): rows x cols / 2 bytes of E2M1 pairs (the even
// column in the low nibble), then rows x cols / 32 E8M0 block scales. Products read float inputs, unrotated (rounded to
// E4M3 blocks by the MoE when the experts declare it), as the packed reference does (its unpack_matrix gives the same
// values). NEON only: the SME expert path multiplies int8 panels of rotated inputs against affine codes, which an E2M1
// matrix would need its own kernel for. What that takes: the BF16 path's shape (FP32 FMOPA, bf16_multiply), with 32 rows
// decoded here into a panel instead of widened from BF16; a call in moe_experts, where expert_sme now excludes MX4, on the
// float inputs (rounded, not rotated); and an accepted change of last bits, since an outer product adds one column at a
// time where mx4_rows sums four lanes, so the packed reference's agreement has to be measured again on a real model.
#pragma once
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// 32 values of one block from its 16 bytes, unscaled: E2M1 codes through a table of twice their values (exact in int8).
static inline void mx4_decode(const uint8_t *pairs, float *out)
{
    static const int8_t twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int8x16_t table = vld1q_s8(twice);
    const uint8x16_t bytes = vld1q_u8(pairs), low = vandq_u8(bytes, vdupq_n_u8(15)), high = vshrq_n_u8(bytes, 4);
    const int8x16_t codes[2] = {vqtbl1q_s8(table, vzip1q_u8(low, high)), vqtbl1q_s8(table, vzip2q_u8(low, high))};
    for (unsigned h = 0; h < 2; ++h) {
        const int16x8_t wide[2] = {vmovl_s8(vget_low_s8(codes[h])), vmovl_high_s8(codes[h])};
        for (unsigned k = 0; k < 4; ++k) {
            const int32x4_t v = k & 1 ? vmovl_high_s16(wide[k / 2]) : vmovl_s16(vget_low_s16(wide[k / 2]));
            vst1q_f32(out + 16 * h + 4 * k, vmulq_n_f32(vcvtq_f32_s32(v), 0.5f));
        }
    }
}

// n dot products of one widened row, side by side: each is a chain of dependent fmas, so one alone waits on its latency.
static inline __attribute__((always_inline)) void mx4_dots(const float *w, const float *const *x, unsigned n, unsigned cols,
                                                           float *y, size_t ystride)
{
    float32x4_t sum[8];
    for (unsigned t = 0; t < n; ++t) sum[t] = vdupq_n_f32(0);
    for (unsigned c = 0; c < cols; c += 4) {
        const float32x4_t v = vld1q_f32(w + c);
        for (unsigned t = 0; t < n; ++t) sum[t] = vfmaq_f32(sum[t], v, vld1q_f32(x[t] + c));
    }
    for (unsigned t = 0; t < n; ++t) y[t * ystride] = vaddvq_f32(sum[t]);
}

// y[t * ystride + r] = row r . x[t] for rows [begin, end) and n inputs of cols floats each. Each row is widened once
// for all the inputs; a product sums four lanes in column order, then the lanes.
static void mx4_rows(const uint8_t *base, unsigned rows, unsigned cols, const float *const *x, unsigned n, float *y,
                     size_t ystride, unsigned begin, unsigned end)
{
    const uint8_t *scales = base + (size_t)rows * cols / 2;
    float w[cols];
    for (unsigned r = begin; r < end; ++r) {
        for (unsigned c = 0; c < cols; c += 32) {
            const size_t at = (size_t)r * cols + c;
            mx4_decode(base + at / 2, w + c);
            const float scale = ldexpf(1, (int)scales[at / 32] - 127);
            for (unsigned i = c; i < c + 32; i += 4) vst1q_f32(w + i, vmulq_n_f32(vld1q_f32(w + i), scale));
        }
        unsigned t = 0;
        for (; t + 8 <= n; t += 8) mx4_dots(w, x + t, 8, cols, y + t * ystride + r, ystride);
        for (; t < n; ++t) mx4_dots(w, x + t, 1, cols, y + t * ystride + r, ystride);
    }
}
