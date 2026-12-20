#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float fp8_e4m3(uint8_t b)
{
    const int exponent = b >> 3 & 15, mantissa = b & 7;
    if (exponent == 15 && mantissa == 7) return NAN;
    const float magnitude = exponent ? ldexpf(1 + mantissa / 8.0f, exponent - 7) : ldexpf(mantissa / 8.0f, -6);
    return b & 0x80 ? -magnitude : magnitude;
}

static const float E2M1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};

// The nearest float8_e4m3fn value (ties to even), saturating at 448.
static inline float e4m3_round(float x)
{
    const float a = fabsf(x);
    if (a == 0) return 0;
    const int e = (int)floorf(log2f(a));
    const float step = ldexpf(1, (e < -6 ? -6 : e) - 3), r = fminf(rintf(a / step) * step, 448);
    return copysignf(r, x);
}

// Dynamic FP8 activations in blocks (OCP microscaling, a binding's round_input): n values (whole blocks of 32) rounded to
// float8_e4m3fn under the power of two 2^(e - 8), e the exponent of the block's largest magnitude, which so lands in
// [256, 512) and saturates at 448 above it. e is clamped at -84, so the scale stays a normal float. The runtime's NEON
// kernel (runtime/tech/e4m3_blocks.h) gives the same bits.
static inline void e4m3_blocks_round(float *x, size_t n)
{
    for (size_t b = 0; b < n; b += 32) {
        float top = 0;
        for (size_t i = b; i < b + 32; ++i) top = fmaxf(top, fabsf(x[i]));
        if (top == 0) continue;
        const int e = ilogbf(top);
        const float s = ldexpf(1, (e < -84 ? -84 : e) - 8);
        for (size_t i = b; i < b + 32; ++i) x[i] = e4m3_round(x[i] / s) * s;
    }
}
