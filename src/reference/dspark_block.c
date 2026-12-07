// DSpark's single-request, single-rank dense draft reference, with BF16 round trips at tensor boundaries.
// vLLM: vllm/models/inkling2/nvidia/dspark.py and ops/{dspark,attention,linear}.py.
#include "dspark_block.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../frontend/dspark.h"
#include "tech_dspark.h"

static float widen(uint16_t word)
{
    const uint32_t bits = (uint32_t)word << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float dot(const uint16_t *x, const uint16_t *y, size_t n)
{
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum = fmaf(widen(x[i]), widen(y[i]), sum);
    return sum;
}

static void linear(const uint16_t *weights, const uint16_t *input, size_t rows, size_t cols, uint16_t *out)
{
    for (size_t r = 0; r < rows; ++r) out[r] = bfloat16_bits(dot(weights + r * cols, input, cols));
}

// Fused residual RMSNorm reads the FP32 sum before rounding it for the next residual update.
static void norm(uint16_t *x, uint16_t *residual, const uint16_t *gain, size_t n, float eps, float *work)
{
    float squares = 0;
    for (size_t i = 0; i < n; ++i) {
        float value = widen(x[i]);
        if (residual) {
            value += widen(residual[i]);
            residual[i] = bfloat16_bits(value);
        }
        work[i] = value;
        squares = fmaf(value, value, squares);
    }
    const float inv = 1.0f / sqrtf(squares / (float)n + eps);
    for (size_t i = 0; i < n; ++i) x[i] = bfloat16_bits(work[i] * inv * widen(gain[i]));
}

static void require_shape(const struct dspark_checkpoint *m)
{
    check(m->width && m->hidden && m->heads && m->kv_heads && m->heads % m->kv_heads == 0
              && m->head_dim && m->head_dim % 2 == 0 && m->block && m->layers && m->taps
              && isfinite(m->eps) && m->eps > 0 && isfinite(m->theta) && m->theta > 0,
          "DSpark: invalid draft shape");
}

static void frequency(const struct dspark_checkpoint *m, float *inv)
{
    for (size_t i = 0; i < m->head_dim / 2; ++i) inv[i] = 1.0f / powf(m->theta, (float)(2 * i) / m->head_dim);
}

static void rope_row(const float *inv, size_t dim, size_t position, float *row)
{
    for (size_t i = 0; i < dim / 2; ++i) {
        const float angle = (float)position * inv[i];
        row[i] = cosf(angle), row[dim / 2 + i] = sinf(angle);
    }
}

static void normalize_rotate(uint16_t *x, size_t heads, size_t dim, const uint16_t *gain, float eps,
                             const float *row, float *work)
{
    for (size_t h = 0; h < heads; ++h) {
        uint16_t *head = x + h * dim;
        norm(head, NULL, gain, dim, eps, work);
        for (size_t i = 0; i < dim / 2; ++i) {
            const size_t j = dim / 2 + i;
            const float a = widen(head[i]), b = widen(head[j]), c = row[i], s = row[j];
            head[i] = bfloat16_bits(a * c - b * s);
            head[j] = bfloat16_bits(b * c + a * s);
        }
    }
}

void dspark_build_context_kv(const struct dspark_checkpoint *m, unsigned layer, const uint16_t *features,
                             size_t count, size_t position, uint16_t *keys, uint16_t *values)
{
    require_shape(m);
    check(layer < m->layers && position <= m->context && count <= m->context - position, "DSpark: invalid context K/V range");
    if (!count) return;
    check(features && keys && values && keys != values, "DSpark: missing context K/V buffers");
    const struct dspark_layer *w = m->layer + layer;
    const size_t W = m->width, D = m->head_dim, K = (size_t)m->kv_heads * D, feature_width = (size_t)m->taps * W;
    float *work = checked_malloc(3 * D * sizeof(*work)), *inv = work + D, *row = inv + D;
    uint16_t *mixed = checked_malloc(W * sizeof(*mixed));
    frequency(m, inv);
    for (size_t t = 0; t < count; ++t) {
        dspark_mix(features + t * feature_width, w->fuse, w->dflare_norm, m->taps, W, m->eps, mixed);
        uint16_t *key = keys + t * K;
        linear(w->k_ctx, mixed, K, W, key);
        linear(w->v_ctx, mixed, K, W, values + t * K);
        rope_row(inv, D, position + t, row);
        normalize_rotate(key, m->kv_heads, D, w->k_ctx_norm, m->eps, row, work);
    }
    free(mixed), free(work);
}

// Stable untiled softmax reference. As in the GPU kernel, the unnormalized numerator weights round to BF16 for
// the V product while the denominator stays FP32. Tile/split ordering and hardware last bits are backend-dependent.
static void attend(const struct dspark_checkpoint *m, const struct dspark_context_kv *past, size_t history,
                   const uint16_t *query, const uint16_t *keys, const uint16_t *values,
                   float *score, float *sum, uint16_t *mixed)
{
    const size_t D = m->head_dim, K = (size_t)m->kv_heads * D, group = m->heads / m->kv_heads;
    const size_t start = past->count - history, n = history + m->block;
    const float scale = 1.0f / sqrtf((float)D);
    for (size_t h = 0; h < m->heads; ++h) {
        const size_t at = h / group * D;
        float peak = -INFINITY, total = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint16_t *k = i < history ? past->keys + (start + i) * K : keys + (i - history) * K;
            score[i] = dot(query + h * D, k + at, D) * scale;
            peak = fmaxf(peak, score[i]);
        }
        memset(sum, 0, D * sizeof(*sum));
        for (size_t i = 0; i < n; ++i) {
            const float weight = expf(score[i] - peak);
            total += weight;
            const float rounded = widen(bfloat16_bits(weight));
            const uint16_t *v = i < history ? past->values + (start + i) * K : values + (i - history) * K;
            for (size_t j = 0; j < D; ++j) sum[j] = fmaf(rounded, widen(v[at + j]), sum[j]);
        }
        for (size_t j = 0; j < D; ++j) mixed[h * D + j] = bfloat16_bits(sum[j] / total);
    }
}

void dspark_block_forward(const struct dspark_checkpoint *m, const uint16_t *anchor, size_t position,
                           const struct dspark_context_kv *context, uint16_t *hidden)
{
    require_shape(m);
    check(anchor && hidden && position <= m->context && m->block <= m->context - position && (context || !position),
          "DSpark: invalid draft block range");
    const size_t W = m->width, D = m->head_dim, H = m->hidden, B = m->block;
    const size_t Q = (size_t)m->heads * D, K = (size_t)m->kv_heads * D;
    const size_t wide = W > D ? W : D;
    float *scratch = checked_malloc((wide + (B + 1) * D + position + B) * sizeof(*scratch));
    float *inv = scratch + wide, *rope = inv + D, *score = rope + B * D;
    uint16_t *buffers = checked_malloc((B * (W + Q + 2 * K) + 2 * H + Q) * sizeof(*buffers));
    uint16_t *residual = buffers, *q = residual + B * W, *k = q + B * Q, *v = k + B * K;
    uint16_t *mixed = v + B * K, *gate = mixed + Q, *up = gate + H;
    frequency(m, inv);
    for (size_t t = 0; t < B; ++t) {
        memcpy(hidden + t * W, t ? m->mask : anchor, W * sizeof(*hidden));
        rope_row(inv, D, position + t, rope + t * D);
    }
    memcpy(residual, hidden, B * W * sizeof(*residual));
    const struct dspark_context_kv empty = {0};
    for (unsigned l = 0; l < m->layers; ++l) {
        const struct dspark_layer *w = m->layer + l;
        const struct dspark_context_kv *past = context ? context + l : &empty;
        const size_t history = w->context_window && w->context_window < position ? w->context_window : position;
        check(past->count <= position && past->count >= history && (!history || (past->keys && past->values)),
              "DSpark: missing committed history for draft layer");
        for (size_t t = 0; t < B; ++t) {
            uint16_t *x = hidden + t * W;
            norm(x, l ? residual + t * W : NULL, w->input_norm, W, m->eps, scratch);
            linear(w->q, x, Q, W, q + t * Q);
            linear(w->k, x, K, W, k + t * K);
            linear(w->v, x, K, W, v + t * K);
            normalize_rotate(q + t * Q, m->heads, D, w->q_norm, m->eps, rope + t * D, scratch);
            normalize_rotate(k + t * K, m->kv_heads, D, w->k_norm, m->eps, rope + t * D, scratch);
        }
        for (size_t t = 0; t < B; ++t) {
            uint16_t *x = hidden + t * W;
            attend(m, past, history, q + t * Q, k, v, score, scratch, mixed);
            linear(w->o, mixed, W, Q, x);
            norm(x, residual + t * W, w->post_norm, W, m->eps, scratch);
            linear(w->gate, x, H, W, gate);
            linear(w->up, x, H, W, up);
            for (size_t j = 0; j < H; ++j) {
                const float f = widen(gate[j]);
                gate[j] = bfloat16_bits(f / (1.0f + expf(-f)) * widen(up[j]));
            }
            linear(w->down, gate, W, H, x);
        }
    }
    for (size_t t = 0; t < B; ++t) norm(hidden + t * W, residual + t * W, m->norm, W, m->eps, scratch);
    free(buffers), free(scratch);
}
