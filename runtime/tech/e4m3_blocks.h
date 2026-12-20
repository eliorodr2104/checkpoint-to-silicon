// Dynamic FP8 activations in blocks (OCP microscaling): the products of matrices whose checkpoint declares them (the
// composition's binding round_input) read their input rounded in blocks of 32 to float8_e4m3fn under a power of two.
// Bit for bit the shared reference's e4m3_blocks_round (src/common/minifloat.h; tests/test_expert_widen.c).
#pragma once
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>

// n values (whole blocks of 32) in place. Per block the scale s = 2^(e - 8), e the exponent of the largest magnitude
// (at least -84); each x / s (exact: s is a power of two) rounds to nearest even at three fraction bits, below 2^-6 at
// the subnormal step 2^-9, saturates at 448, and is scaled back. Zero becomes +0, as e4m3_round gives it.
static void e4m3_blocks(float *x, size_t n)
{
    for (size_t b = 0; b < n; b += 32) {
        float32x4_t v[8], peak = vdupq_n_f32(0);
        for (unsigned k = 0; k < 8; ++k) v[k] = vld1q_f32(x + b + 4 * k), peak = vmaxq_f32(peak, vabsq_f32(v[k]));
        const float top = vmaxvq_f32(peak);
        if (top == 0) continue;
        const int e = ilogbf(top) < -84 ? -84 : ilogbf(top);
        const float s = ldexpf(1, e - 8), inverse = ldexpf(1, 8 - e);
        for (unsigned k = 0; k < 8; ++k) {
            const float32x4_t y = vmulq_n_f32(v[k], inverse);
            const uint32x4_t bits = vreinterpretq_u32_f32(y);
            const uint32x4_t odd = vandq_u32(vshrq_n_u32(bits, 20), vdupq_n_u32(1));
            const float32x4_t normal = vreinterpretq_f32_u32(
                vandq_u32(vaddq_u32(bits, vaddq_u32(odd, vdupq_n_u32(0x7ffff))), vdupq_n_u32(0xfff00000)));
            const float32x4_t tiny = vmulq_n_f32(vrndnq_f32(vmulq_n_f32(y, 512)), 1.0f / 512);
            const float32x4_t a = vabsq_f32(y);
            float32x4_t r = vbslq_f32(vcltq_f32(a, vdupq_n_f32(0x1p-6f)), tiny, normal);
            r = vmaxq_f32(vminq_f32(r, vdupq_n_f32(448)), vdupq_n_f32(-448));
            r = vbslq_f32(vceqzq_f32(a), vdupq_n_f32(0), r);
            vst1q_f32(x + b + 4 * k, vmulq_n_f32(r, s));
        }
    }
}
