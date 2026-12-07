// Short causal convolutions in FP32, in place on x (T x C, rows of L, each its own sequence).
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "interpret.h"

// Depthwise (w: C x taps, the last tap on the current token) plus the input, over sqrt(taps + 1).
void tech_short_convolution(float *x, size_t T, size_t L, size_t C, const float *w, unsigned taps)
{
    float *out = checked_malloc(T * C * sizeof(float));
    const float divisor = (float)sqrt(taps + 1.0);
    for (size_t t = 0; t < T; ++t)
        for (size_t c = 0; c < C; ++c) {
            float sum = 0;
            for (unsigned j = 0; j < taps; ++j)
                if (t % L + j >= taps - 1) sum += w[c * taps + j] * x[(t + j - (taps - 1)) * C + c];
            out[t * C + c] = (sum + x[t * C + c]) / divisor;
        }
    memcpy(x, out, T * C * sizeof(float));
    free(out);
}

// Dynamic: tap j (backward distance) weighs x[t - j] by fixed[j] (taps x C) + the per-token, per-head weight projected
// from input; plus x, over sqrt(2 taps + 1). x: T x heads x D.
void tech_dynamic_convolution(float *x, const float *input, size_t T, size_t L, unsigned heads, unsigned D,
                              const float *fixed, const struct matrix *proj, unsigned taps)
{
    const size_t C = (size_t)heads * D;
    float *dynamic = checked_malloc(T * heads * taps * sizeof(float)), *out = checked_malloc(T * C * sizeof(float));
    tech_linear(input, T, proj, NULL, dynamic);
    const float divisor = (float)sqrt(2 * taps + 1.0);
    for (size_t t = 0; t < T; ++t)
        for (size_t c = 0; c < C; ++c) {
            float sum = 0;
            for (unsigned j = 0; j < taps && j <= t % L; ++j)
                sum += x[(t - j) * C + c] * (fixed[j * C + c] + dynamic[t * heads * taps + (c / D) * taps + j]);
            out[t * C + c] = (sum + x[t * C + c]) / divisor;
        }
    memcpy(x, out, T * C * sizeof(float));
    free(dynamic), free(out);
}
