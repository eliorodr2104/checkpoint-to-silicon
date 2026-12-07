#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../frontend/dspark.h"
#include "dspark_head.h"
#include "tech_dspark.h"

enum { HEAD_TILE = 128 };

static float widen(uint16_t word)
{
    const uint32_t bits = (uint32_t)word << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

size_t dspark_fold_workspace(const struct dspark_checkpoint *d)
{
    const size_t W = d->width, R = (size_t)d->rank + 1;
    return (W * R + HEAD_TILE * (W + R)) * sizeof(double);
}

void dspark_fold_readout(const struct dspark_checkpoint *d, const uint16_t *readout, uint16_t *folded, uint16_t *bias)
{
    const size_t W = d->width, R = d->rank, V = d->vocab;
    double *projection = checked_malloc(dspark_fold_workspace(d));
    double *head = projection + W * (R + 1), *product = head + HEAD_TILE * W;
    for (size_t j = 0; j < W; ++j) {
        for (size_t r = 0; r < R; ++r) projection[j * (R + 1) + r] = widen(d->hidden_out[j * R + r]);
        projection[j * (R + 1) + R] = widen(d->hidden_out_bias[j]);
    }
    for (size_t from = 0; from < V; from += HEAD_TILE) {
        const size_t n = V - from < HEAD_TILE ? V - from : HEAD_TILE;
        for (size_t i = 0; i < n * W; ++i) head[i] = widen(readout[from * W + i]);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)(R + 1), (int)W,
                    1, head, (int)W, projection, (int)(R + 1), 0, product, (int)(R + 1));
        for (size_t i = 0; i < n; ++i) {
            for (size_t r = 0; r < R; ++r) folded[(from + i) * R + r] = bfloat16_bits((float)product[i * (R + 1) + r]);
            bias[from + i] = bfloat16_bits((float)product[i * (R + 1) + R]);
        }
    }
    free(projection);
}

size_t dspark_suggest_workspace(const struct dspark_checkpoint *d, unsigned steps)
{
    const size_t W = d->width, R = d->rank, V = d->vocab;
    return ((HEAD_TILE + (size_t)steps) * W + (size_t)steps * HEAD_TILE + 3 * R + W + d->taps) * sizeof(float)
           + (((size_t)steps + 1) * V + W + 3 * R) * sizeof(uint16_t);
}

void dspark_suggest(const struct dspark_checkpoint *d, const uint16_t *readout, const uint16_t *folded,
                    const uint16_t *bias, const uint16_t *hidden, const uint16_t *last_features, uint32_t anchor,
                    const bool *keep, unsigned steps, uint32_t *proposals)
{
    check(steps && steps < d->block && anchor < d->vocab, "DSpark: invalid proposal request");
    const size_t W = d->width, R = d->rank, V = d->vocab;
    float *weights = checked_malloc(((HEAD_TILE + (size_t)steps) * W + (size_t)steps * HEAD_TILE + 3 * R) * sizeof(*weights));
    float *input = weights + HEAD_TILE * W, *scores = input + (size_t)steps * W, *context = scores + (size_t)steps * HEAD_TILE;
    uint16_t *base = checked_malloc((((size_t)steps + 1) * V + W + 3 * R) * sizeof(*base));
    uint16_t *logits = base + (size_t)steps * V, *mixed = logits + V, *latent = mixed + W;
    uint16_t *state[2] = {latent + R, latent + 2 * R};
    memset(state[0], 0, R * sizeof(**state));
    for (size_t i = 0; i < (size_t)steps * W; ++i) input[i] = widen(hidden[W + i]);
    for (size_t from = 0; from < V; from += HEAD_TILE) {
        const size_t n = V - from < HEAD_TILE ? V - from : HEAD_TILE;
        for (size_t i = 0; i < n * W; ++i) weights[i] = widen(readout[from * W + i]);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)steps, (int)n, (int)W, 1, input, (int)W,
                    weights, (int)W, 0, scores, (int)n);
        for (size_t t = 0; t < steps; ++t)
            for (size_t i = 0; i < n; ++i) base[t * V + from + i] = bfloat16_bits(scores[t * n + i]);
    }
    dspark_mix(last_features, d->fuse + (size_t)d->layers * d->taps, d->markov_norm, d->taps, W, d->eps, mixed);
    uint32_t prev = anchor;
    for (size_t t = 0; t < steps; ++t) {
        dspark_markov_context(d->projection, d->projection_bias, hidden + (t + 1) * W, mixed, R, W, context);
        dspark_markov_step(d->projection, context, state[t % 2], d->previous + (size_t)prev * R, R, W, state[(t + 1) % 2], latent);
        dspark_markov_logits(base + t * V, folded, bias, latent, V, R, d->cap, logits);
        float peak = -INFINITY;
        prev = UINT32_MAX;
        for (uint32_t id = 0; id < V; ++id) {
            if (keep && !keep[id]) continue;
            const float value = widen(logits[id]);
            if (value > peak) peak = value, prev = id;
        }
        check(prev != UINT32_MAX && isfinite(peak), "DSpark: nonfinite proposal scores or empty readout");
        proposals[t] = prev;
    }
    free(base), free(weights);
}
