#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../frontend/dspark.h"
#include "dspark_block.h"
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
    const size_t W = d->width, R = d->rank, V = d->vocab, cols = 2 * (R + W);
    // The larger of the readout product and the Markov chain, over the logits both keep. The runtime charges a whole proposal
    // from this figure, so it also covers the block's widest product.
    size_t product = dspark_linear_workspace(steps, V, W);
    const size_t block = dspark_linear_workspace(d->block, W, d->hidden);
    if (block > product) product = block;
    const size_t chain = (HEAD_TILE * (cols + steps) + steps * (cols + 3 * R) + R + W + d->taps) * sizeof(float);
    return (product > chain ? product : chain) + (((size_t)steps + 1) * V + W + (6 * R + 4) * R) * sizeof(uint16_t);
}

struct readout {
    const struct dspark_checkpoint *d;
    const uint16_t *base, *folded, *bias, *latent;
    uint16_t *logits;
};

// dspark_markov_logits over a range of rows, the correction's sum in any order.
static void markov_logits(const void *context, size_t begin, size_t end)
{
    const struct readout *p = context;
    const size_t R = p->d->rank;
    const float cap = p->d->cap;
    for (size_t id = begin; id < end; ++id) {
        const uint16_t *row = p->folded + id * R;
        float sum = 0;
        {
#pragma clang fp reassociate(on) contract(fast)
            for (size_t r = 0; r < R; ++r) sum += widen(row[r]) * widen(p->latent[r]);
        }
        const float correction = widen(bfloat16_bits(sum + widen(p->bias[id])));
        p->logits[id] = bfloat16_bits(tanhf(widen(bfloat16_bits(widen(p->base[id]) + correction)) / cap) * cap);
    }
}

void dspark_suggest(const struct dspark_checkpoint *d, const uint16_t *readout, const uint16_t *folded,
                    const uint16_t *bias, const uint16_t *hidden, const uint16_t *last_features, uint32_t anchor,
                    const bool *keep, unsigned steps, uint32_t *proposals)
{
    check(steps && steps < d->block && anchor < d->vocab, "DSpark: invalid proposal request");
    const size_t W = d->width, R = d->rank, V = d->vocab, cols = 2 * (R + W), rows = 3 * R;
    uint16_t *base = checked_malloc((((size_t)steps + 1) * V + W + (6 * R + 4) * R) * sizeof(*base));
    uint16_t *logits = base + (size_t)steps * V, *mixed = logits + V, *recurrent = mixed + W, *latent = recurrent + rows * 2 * R;
    uint16_t *state[2] = {latent + R, latent + 2 * R}, *previous = latent + 3 * R;
    memset(state[0], 0, R * sizeof(**state));
    dspark_linear(false, readout, hidden + W, steps, V, W, base);
    dspark_mix(last_features, d->fuse + (size_t)d->layers * d->taps, d->markov_norm, d->taps, W, d->eps, mixed);

    // One pass over rnn_proj: every step's product with its draft state and the mixed context, which do not depend on the
    // proposals, and a BF16 copy of the state and previous-embedding columns for the recurrence.
    float *weights = checked_malloc((HEAD_TILE * (cols + steps) + steps * (cols + rows) + R) * sizeof(*weights));
    float *input = weights + HEAD_TILE * cols, *context = input + steps * cols, *partial = context + steps * rows;
    float *embedding = partial + HEAD_TILE * steps;
    memset(input, 0, steps * cols * sizeof(*input));
    for (size_t t = 0; t < steps; ++t)
        for (size_t j = 0; j < W; ++j)
            input[t * cols + 2 * R + j] = widen(hidden[(t + 1) * W + j]), input[t * cols + 2 * R + W + j] = widen(mixed[j]);
    for (size_t from = 0; from < rows; from += HEAD_TILE) {
        const size_t n = rows - from < HEAD_TILE ? rows - from : HEAD_TILE;
        dspark_widen(d->packed, d->projection, cols, from, n, weights);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)steps, (int)n, (int)cols, 1, input, (int)cols,
                    weights, (int)cols, 0, partial, (int)n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t t = 0; t < steps; ++t) context[t * rows + from + i] = partial[t * n + i] + widen(d->projection_bias[from + i]);
            for (size_t j = 0; j < 2 * R; ++j) recurrent[(from + i) * 2 * R + j] = bfloat16_bits(weights[i * cols + j]);
        }
    }
    uint32_t prev = anchor;
    for (size_t t = 0; t < steps; ++t) {
        dspark_widen(d->packed, d->previous, R, prev, 1, embedding);
        for (size_t r = 0; r < R; ++r) previous[r] = bfloat16_bits(embedding[r]);
        dspark_markov_step(recurrent, context + t * rows, state[t % 2], previous, R, 0, state[(t + 1) % 2], latent);
        const struct readout job = {d, base + t * V, folded, bias, latent, logits};
        parallel_for(V, 2048, &job, markov_logits);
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
