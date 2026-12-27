#pragma once
// Signed ternary, Q3, Q4 and Q8 rows with one FP16 scale per group. Reuse decoded weights across a small block of tokens.
struct g32_job {
    const unsigned char *matrix;
    const int8_t *input;
    const float *scale;
    float *output;
    unsigned rows, cols, tokens, bits;
};

static inline void g32_unpack(const int8_t *row, unsigned bits, int8x16_t *a, int8x16_t *b)
{
    if (bits >= 4) {
        const int8x16_t packed = vld1q_s8(row);
        *a = bits == 4 ? vshrq_n_s8(vshlq_n_s8(packed, 4), 4) : packed;
        *b = bits == 4 ? vshrq_n_s8(packed, 4) : vld1q_s8(row + 16);
        return;
    }
    const int8x8_t low = vld1_s8(row);
    const int8x16_t pairs = vcombine_s8(low, vshr_n_s8(low, 2));
    if (bits == 2) {
        *a = vshrq_n_s8(vshlq_n_s8(pairs, 6), 6);
        *b = vshrq_n_s8(vshlq_n_s8(pairs, 2), 6);
        return;
    }
    const int8x16_t shifts = {7,6,5,4,3,2,1,0,7,6,5,4,3,2,1,0};
    const int8x16_t sa = vcombine_s8(vdup_n_s8(row[8]), vdup_n_s8(row[9]));
    const int8x16_t sb = vcombine_s8(vdup_n_s8(row[10]), vdup_n_s8(row[11]));
    const int8x16_t mask = vdupq_n_s8(3);
    *a = vorrq_s8(vandq_s8(pairs, mask), vshlq_n_s8(vshrq_n_s8(vshlq_s8(sa, shifts), 7), 2));
    *b = vorrq_s8(vandq_s8(vshrq_n_s8(pairs, 4), mask), vshlq_n_s8(vshrq_n_s8(vshlq_s8(sb, shifts), 7), 2));
}

static inline __attribute__((always_inline)) void g32_kernel(const struct g32_job *p, unsigned first, unsigned end, unsigned tokens,
                                                             unsigned bits)
{
    const unsigned groups = p->cols / 32;
    const _Float16 *scales = (const _Float16 *)p->matrix;
    const int8_t *codes = (const int8_t *)(scales + (size_t)p->rows * groups);
    for (unsigned r = first; r < end; ++r) {
        float sum[8] = {0};
        for (unsigned g = 0; g < groups; ++g) {
            const size_t at = (size_t)r * groups + g;
            const int8_t *row = codes + at * (4 * bits);
            int8x16_t a, b;
            g32_unpack(row, bits, &a, &b);
            const float s = (float)scales[at];
            for (unsigned t = 0; t < tokens; ++t) {
                size_t i = t * groups + g;
                const int8_t *x = p->input + i * 32;
                int32x4_t dot = vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(x));
                dot = vdotq_s32(dot, b, vld1q_s8(x + 16));
                sum[t] += (float)vaddvq_s32(dot) * (s * p->scale[i]);
            }
        }
        for (unsigned t = 0; t < tokens; ++t)
            p->output[t * p->rows + r] = sum[t];
    }
}

static bool g32_specialize;
static void g32_rows(void *context, unsigned first, unsigned end)
{
    const struct g32_job *p = context;
    if (g32_specialize && p->bits == 2) {
        // Keep the ternary unpack and the accumulator count constant for shallow drafts.
        switch (p->tokens) {
        case 2: g32_kernel(p, first, end, 2, 2); break;
        case 3: g32_kernel(p, first, end, 3, 2); break;
        case 4: g32_kernel(p, first, end, 4, 2); break;
        case 8: g32_kernel(p, first, end, 8, 2); break;
        default: g32_kernel(p, first, end, p->tokens, 2);
        }
    } else if (g32_specialize && p->bits == 8 && p->tokens == 8)
        g32_kernel(p, first, end, 8, 8);
    else if (p->tokens == 1 && p->bits >= 4) {
        if (p->bits == 4)
            g32_kernel(p, first, end, 1, 4);
        else
            g32_kernel(p, first, end, 1, 8);
    } else
        g32_kernel(p, first, end, p->tokens, p->bits);
}

static inline float g32_scale(const float *v)
{
    float32x4_t peak = vdupq_n_f32(0);
    for (unsigned j = 0; j < 32; j += 4)
        peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(v + j)));
    return fmaxf(vmaxvq_f32(peak) / 127, 1e-30f);
}

static void g32_pack(const float *x, unsigned groups, int8_t *input, float *scale)
{
    for (unsigned i = 0; i < groups; ++i) {
        const float *v = x + i * 32;
        scale[i] = g32_scale(v);
        const float inv = 1 / scale[i];
        for (unsigned j = 0; j < 32; j += 8) {
            int16x4_t a = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j), inv)));
            int16x4_t b = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j + 4), inv)));
            vst1_s8(input + i * 32 + j, vmovn_s16(vcombine_s16(a, b)));
        }
    }
}
