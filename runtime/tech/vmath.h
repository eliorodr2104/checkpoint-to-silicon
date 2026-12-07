// NEON elementwise math shared by the technology kernels (runtime/tech/*.c). Self-contained so a kernel file compiles
// alone in its test; native.c's exp_neon is the same polynomial.
#pragma once

#include <arm_neon.h>
#include <math.h>

// e^x for |x| <= 88 (Cephes expf polynomial, relative error ~1e-7); below -88 it returns e^-88 (~6e-39), not 0.
static inline float32x4_t tech_exp(float32x4_t x)
{
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88)), vdupq_n_f32(-88));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0.693359375f)), n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), vdupq_n_f32(1.9875691500e-4f), r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1)), p, vmulq_f32(r, r));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}

static inline float32x4_t tech_sigmoid(float32x4_t x)
{
    return vdivq_f32(vdupq_n_f32(1), vaddq_f32(vdupq_n_f32(1), tech_exp(vnegq_f32(x))));
}

static inline float32x4_t tech_silu(float32x4_t x) { return vmulq_f32(x, tech_sigmoid(x)); }

static inline float tech_dot(const float *a, const float *b, unsigned n)  // n % 16 == 0
{
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (unsigned i = 0; i < n; i += 16)
        for (unsigned k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(a + i + 4 * k), vld1q_f32(b + i + 4 * k));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}

// y = x / sqrt(mean(x^2) + eps) * weight, n % 16 == 0 (weight NULL: none).
static inline void tech_rms(const float *x, unsigned n, const float *weight, float eps, float *y)
{
    const float32x4_t inverse = vdupq_n_f32(1 / sqrtf(tech_dot(x, x, n) / n + eps));
    for (unsigned i = 0; i < n; i += 4) {
        const float32x4_t v = vmulq_f32(vld1q_f32(x + i), inverse);
        vst1q_f32(y + i, weight ? vmulq_f32(v, vld1q_f32(weight + i)) : v);
    }
}
