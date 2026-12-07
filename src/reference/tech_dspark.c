#include "tech_dspark.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"

static float widen(uint16_t word)
{
    const uint32_t bits = (uint32_t)word << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float rounded(float value) { return widen(bfloat16_bits(value)); }

void dspark_mix(const uint16_t *features, const uint16_t *fuse, const uint16_t *norm, size_t taps, size_t width,
                float eps, uint16_t *mixed)
{
    check(taps && width, "DSpark: empty target features");
    float maximum = widen(fuse[0]), mass = 0;
    float *alpha = checked_malloc(taps * sizeof(*alpha)), *sum = checked_malloc(width * sizeof(*sum));
    for (size_t tap = 1; tap < taps; ++tap) maximum = fmaxf(maximum, widen(fuse[tap]));
    for (size_t tap = 0; tap < taps; ++tap) mass += alpha[tap] = expf(widen(fuse[tap]) - maximum);
    // The exported drafter stores the FP32 softmax in the BF16 fuse buffer before lifting it for the mix.
    for (size_t tap = 0; tap < taps; ++tap) alpha[tap] = rounded(alpha[tap] / mass);
    float squares = 0;
    for (size_t j = 0; j < width; ++j) {
        sum[j] = 0;
        for (size_t tap = 0; tap < taps; ++tap) sum[j] += alpha[tap] * widen(features[tap * width + j]);
        squares += sum[j] * sum[j];
    }
    const float inv = 1 / sqrtf(squares / width + eps);
    for (size_t j = 0; j < width; ++j) mixed[j] = bfloat16_bits(sum[j] * inv * widen(norm[j]));
    free(alpha), free(sum);
}

static float dot(const uint16_t *weights, const uint16_t *input, size_t columns)
{
    float sum = 0;
    for (size_t j = 0; j < columns; ++j) sum += widen(weights[j]) * widen(input[j]);
    return sum;
}

void dspark_markov_context(const uint16_t *projection, const uint16_t *bias, const uint16_t *hidden, const uint16_t *mixed,
                           size_t rank, size_t width, float *context)
{
    const size_t cols = 2 * (rank + width);
    for (size_t i = 0; i < 3 * rank; ++i) {
        const uint16_t *row = projection + i * cols + 2 * rank;
        context[i] = dot(row, hidden, width) + dot(row + width, mixed, width) + widen(bias[i]);
    }
}

void dspark_markov_step(const uint16_t *projection, const float *context, const uint16_t *state, const uint16_t *previous,
                        size_t rank, size_t width, uint16_t *next_state, uint16_t *latent)
{
    const size_t cols = 2 * (rank + width);
    for (size_t i = 0; i < rank; ++i) {
        float raw[3];
        for (size_t k = 0; k < 3; ++k) {
            const size_t row = k * rank + i;
            const uint16_t *weights = projection + row * cols;
            raw[k] = rounded(context[row] + (dot(weights, state, rank) + dot(weights + rank, previous, rank)));
        }
        // The reference rounds each elementwise BF16 step, including 1 - gate and the two products.
        const float gate = rounded(1 / (1 + expf(-raw[0]))), candidate = rounded(tanhf(raw[1]));
        const float retained = rounded(gate * widen(state[i])), added = rounded(rounded(1 - gate) * candidate);
        next_state[i] = bfloat16_bits(retained + added);
        latent[i] = bfloat16_bits(tanhf(raw[2]));
    }
}

void dspark_markov_logits(const uint16_t *base, const uint16_t *folded, const uint16_t *bias, const uint16_t *latent,
                          size_t vocab, size_t rank, float cap, uint16_t *logits)
{
    for (size_t id = 0; id < vocab; ++id) {
        const float correction = rounded(dot(folded + id * rank, latent, rank) + widen(bias[id]));
        logits[id] = bfloat16_bits(tanhf(rounded(widen(base[id]) + correction) / cap) * cap);
    }
}
