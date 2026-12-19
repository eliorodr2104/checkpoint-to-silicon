#pragma once
#include <math.h>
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
