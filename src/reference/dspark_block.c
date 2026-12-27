// DSpark's single-request, single-rank dense draft, with BF16 round trips at tensor boundaries.
// vLLM: vllm/models/inkling2/nvidia/dspark.py and ops/{dspark,attention,linear}.py.
#define ACCELERATE_NEW_LAPACK
#include "dspark_block.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
#pragma clang fp reassociate(on) contract(fast)
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += widen(x[i]) * widen(y[i]);
    return sum;
}

void dspark_widen(bool packed, const uint16_t *weights, size_t cols, size_t first, size_t rows, float *out)
{
    if (!packed) {
        weights += first * cols;
        for (size_t i = 0; i < rows * cols; ++i) out[i] = widen(weights[i]);
        return;
    }
    const uint8_t *in = (const uint8_t *)weights + first * (cols / DSPARK_GROUP) * DSPARK_GROUP_BYTES;
    for (size_t g = rows * (cols / DSPARK_GROUP); g; --g, in += DSPARK_GROUP_BYTES) {
        _Float16 head[2];
        memcpy(head, in, sizeof(head));
        const float32x4_t offset = vdupq_n_f32((float)head[0]), scale = vdupq_n_f32((float)head[1]);
        for (int i = 0; i < 4; ++i, out += 16) {
            const uint8x16_t pair = vld1q_u8(in + 4 + i % 2 * 16);
            const uint8x16_t code = i < 2 ? vandq_u8(pair, vdupq_n_u8(15)) : vshrq_n_u8(pair, 4);
            const uint16x8_t low = vmovl_u8(vget_low_u8(code)), high = vmovl_high_u8(code);
            vst1q_f32(out, vfmaq_f32(offset, vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))), scale));
            vst1q_f32(out + 4, vfmaq_f32(offset, vcvtq_f32_u32(vmovl_high_u16(low)), scale));
            vst1q_f32(out + 8, vfmaq_f32(offset, vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))), scale));
            vst1q_f32(out + 12, vfmaq_f32(offset, vcvtq_f32_u32(vmovl_high_u16(high)), scale));
        }
    }
}

enum { TILE_ROWS = 32 };  // a worker's share at a time: fewer rows than 32 halve sgemm's rate, more leave the cache

struct product {
    const uint16_t *weights;
    const float *input;  // [cols][tokens]
    float *tiles;
    uint16_t *out;
    size_t tokens, rows, cols;
    bool packed;
    _Atomic size_t next;
};

static void product_lane(void *context, size_t lane)
{
    struct product *p = context;
    float *tile = p->tiles + lane * TILE_ROWS * (p->cols + p->tokens), *y = tile + TILE_ROWS * p->cols;
    for (size_t r; (r = atomic_fetch_add_explicit(&p->next, TILE_ROWS, memory_order_relaxed)) < p->rows;) {
        const size_t n = p->rows - r < TILE_ROWS ? p->rows - r : TILE_ROWS;
        dspark_widen(p->packed, p->weights, p->cols, r, n, tile);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)p->tokens, (int)p->cols, 1, tile, (int)p->cols,
                    p->input, (int)p->tokens, 0, y, (int)p->tokens);
        for (size_t t = 0; t < p->tokens; ++t)
            for (size_t i = 0; i < n; ++i) p->out[t * p->rows + r + i] = bfloat16_bits(y[i * p->tokens + t]);
    }
}

static size_t lanes(size_t rows)
{
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    const size_t tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    size_t n = online > 0 && !serial_apply ? (size_t)online : 1;
    if (n > thread_cap()) n = thread_cap();
    return n < tiles ? n : tiles;
}

static size_t linear_workspace_for(size_t tokens, size_t cols, size_t workers)
{
    return (tokens * cols + workers * TILE_ROWS * (cols + tokens)) * sizeof(float);
}

size_t dspark_linear_workspace(size_t tokens, size_t rows, size_t cols)
{
    return linear_workspace_for(tokens, cols, lanes(rows));
}

void dspark_linear(bool packed, const uint16_t *weights, const uint16_t *input, size_t tokens, size_t rows, size_t cols,
                   uint16_t *out)
{
    const size_t workers = lanes(rows);
    float *wide = checked_malloc(linear_workspace_for(tokens, cols, workers));
    for (size_t t = 0; t < tokens; ++t)
        for (size_t j = 0; j < cols; ++j) wide[j * tokens + t] = widen(input[t * cols + j]);
    struct product job = {.weights = weights, .input = wide, .tiles = wide + tokens * cols, .out = out, .tokens = tokens,
                          .rows = rows, .cols = cols, .packed = packed};
    apply(workers, &job, product_lane);
    free(wide);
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

size_t dspark_context_workspace(const struct dspark_checkpoint *m, size_t count)
{
    if (!count) return 0;
    const size_t W = m->width, D = m->head_dim, K = (size_t)m->kv_heads * D;
    const size_t most = count < 64 ? count : 64;
    const size_t base = 3 * D * sizeof(float) + most * W * sizeof(uint16_t);
    return base + dspark_linear_workspace(most, K, W);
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
    enum { TOKENS = 64 };  // bounds the workspace of a long prefix
    const size_t most = count < TOKENS ? count : TOKENS;
    float *work = checked_malloc(3 * D * sizeof(*work)), *inv = work + D, *row = inv + D;
    uint16_t *mixed = checked_malloc(most * W * sizeof(*mixed));
    frequency(m, inv);
    for (size_t from = 0; from < count; from += most) {
        const size_t n = count - from < most ? count - from : most;
        uint16_t *key = keys + from * K;
        for (size_t t = 0; t < n; ++t)
            dspark_mix(features + (from + t) * feature_width, w->fuse, w->dflare_norm, m->taps, W, m->eps, mixed + t * W);
        dspark_linear(m->packed, w->k_ctx, mixed, n, K, W, key);
        dspark_linear(m->packed, w->v_ctx, mixed, n, K, W, values + from * K);
        for (size_t t = 0; t < n; ++t) {
            rope_row(inv, D, position + from + t, row);
            normalize_rotate(key + t * K, m->kv_heads, D, w->k_ctx_norm, m->eps, row, work);
        }
    }
    free(mixed), free(work);
}

// Stable untiled softmax reference. As in the GPU kernel, the unnormalized numerator weights round to BF16 for
// the V product while the denominator stays FP32. Tile/split ordering and hardware last bits are backend-dependent.
struct attention {
    const struct dspark_checkpoint *m;
    const struct dspark_context_kv *past;
    size_t history;
    const uint16_t *query, *keys, *values;
    uint16_t *mixed;
};

static void attend(const void *context, size_t begin, size_t end)  // over the block's (token, head) pairs
{
    const struct attention *a = context;
    const struct dspark_checkpoint *m = a->m;
    const size_t D = m->head_dim, K = (size_t)m->kv_heads * D, group = m->heads / m->kv_heads, history = a->history;
    const size_t start = a->past->count - history, n = history + m->block;
    const float scale = 1.0f / sqrtf((float)D);
    float *score = checked_malloc((n + D) * sizeof(*score)), *sum = score + n;
    for (size_t row = begin; row < end; ++row) {
        const size_t at = row % m->heads / group * D;
        float peak = -INFINITY, total = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint16_t *k = i < history ? a->past->keys + (start + i) * K : a->keys + (i - history) * K;
            score[i] = dot(a->query + row * D, k + at, D) * scale;
            peak = fmaxf(peak, score[i]);
        }
        memset(sum, 0, D * sizeof(*sum));
        for (size_t i = 0; i < n; ++i) {
            const float weight = expf(score[i] - peak);
            total += weight;
            const float rounded = widen(bfloat16_bits(weight));
            const uint16_t *v = i < history ? a->past->values + (start + i) * K : a->values + (i - history) * K;
            for (size_t j = 0; j < D; ++j) sum[j] = fmaf(rounded, widen(v[at + j]), sum[j]);
        }
        for (size_t j = 0; j < D; ++j) a->mixed[row * D + j] = bfloat16_bits(sum[j] / total);
    }
    free(score);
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
    float *scratch = checked_malloc((wide + (B + 1) * D) * sizeof(*scratch));
    float *inv = scratch + wide, *rope = inv + D;
    uint16_t *buffers = checked_malloc(B * (W + 2 * Q + 2 * K + 2 * H) * sizeof(*buffers));
    uint16_t *residual = buffers, *q = residual + B * W, *k = q + B * Q, *v = k + B * K;
    uint16_t *mixed = v + B * K, *gate = mixed + B * Q, *up = gate + B * H;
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
        for (size_t t = 0; t < B; ++t) norm(hidden + t * W, l ? residual + t * W : NULL, w->input_norm, W, m->eps, scratch);
        dspark_linear(m->packed, w->q, hidden, B, Q, W, q);
        dspark_linear(m->packed, w->k, hidden, B, K, W, k);
        dspark_linear(m->packed, w->v, hidden, B, K, W, v);
        for (size_t t = 0; t < B; ++t) {
            normalize_rotate(q + t * Q, m->heads, D, w->q_norm, m->eps, rope + t * D, scratch);
            normalize_rotate(k + t * K, m->kv_heads, D, w->k_norm, m->eps, rope + t * D, scratch);
        }
        const struct attention job = {m, past, history, q, k, v, mixed};
        parallel_for(B * m->heads, 4, &job, attend);
        dspark_linear(m->packed, w->o, mixed, B, W, Q, hidden);
        for (size_t t = 0; t < B; ++t) norm(hidden + t * W, residual + t * W, w->post_norm, W, m->eps, scratch);
        dspark_linear(m->packed, w->gate, hidden, B, H, W, gate);
        dspark_linear(m->packed, w->up, hidden, B, H, W, up);
        for (size_t j = 0; j < B * H; ++j) {
            const float f = widen(gate[j]);
            gate[j] = bfloat16_bits(f / (1.0f + expf(-f)) * widen(up[j]));
        }
        dspark_linear(m->packed, w->down, gate, B, W, H, hidden);
    }
    for (size_t t = 0; t < B; ++t) norm(hidden + t * W, residual + t * W, m->norm, W, m->eps, scratch);
    free(buffers), free(scratch);
}
