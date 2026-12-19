// Gated DeltaNet, FP32 reference (tech_deltanet.h). BLAS for the projections, plain loops for the rest.
#define ACCELERATE_NEW_LAPACK
#include "tech_deltanet.h"
#include "interpret.h"
#include "../common/util.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void linear(const float *x, unsigned T, unsigned in, const float *w, unsigned out, float *y)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)out, (int)in, 1, x, (int)in, w, (int)in, 0, y,
                (int)out);
}

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }
static float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }  // torch's threshold 20

struct conv_job {
    const struct deltanet_shape *s;
    const float *conv, *history;
    float *out;
};

static void conv_rows(const void *context, size_t begin, size_t end)
{
    const struct conv_job *j = context;
    const unsigned C = deltanet_channels(j->s);
    for (size_t t = begin; t < end; ++t)
        for (unsigned c = 0; c < C; ++c) {
            float acc = 0;
            for (unsigned k = 0; k < j->s->taps; ++k) acc += j->conv[c * j->s->taps + k] * j->history[(t + k) * C + c];
            j->out[t * C + c] = acc * sigmoid(acc);
        }
}

void reference_deltanet_conv(const struct deltanet_shape *s, const float *conv, const float *in, unsigned T, float *ring,
                             float *out)
{
    const unsigned C = deltanet_channels(s), back = s->taps - 1;
    float *history = calloc((size_t)(back + T) * C, sizeof(float));  // [back + T][C]: ring, then the inputs
    if (ring) memcpy(history, ring, (size_t)back * C * sizeof(float));
    memcpy(history + (size_t)back * C, in, (size_t)T * C * sizeof(float));
    parallel_for(T, 16, &(struct conv_job){s, conv, history, out}, conv_rows);  // tokens are independent
    if (ring) memcpy(ring, history + (size_t)T * C, (size_t)back * C * sizeof(float));
    free(history);
}

static void l2(float *x, unsigned n, float scale)
{
    float sum = 0;
    for (unsigned i = 0; i < n; ++i) sum += x[i] * x[i];
    const float inverse = scale / sqrtf(sum + 1e-6f);
    for (unsigned i = 0; i < n; ++i) x[i] *= inverse;
}

struct inputs_job {
    const struct deltanet_shape *s;
    const struct deltanet_weights *w;
    float *qkv, *g, *beta;
    const float *a, *b;
};

static void inputs_rows(const void *context, size_t begin, size_t end)
{
    const struct inputs_job *j = context;
    const struct deltanet_shape *s = j->s;
    const unsigned C = deltanet_channels(s), K = s->qk_heads * s->dk, U = s->updates;
    for (size_t t = begin; t < end; ++t) {
        float *row = j->qkv + t * C;
        for (unsigned h = 0; h < s->qk_heads; ++h) l2(row + h * s->dk, s->dk, 1 / sqrtf((float)s->dk));
        for (unsigned h = 0; h < s->qk_heads * U; ++h) l2(row + K + h * s->dk, s->dk, 1);
        for (unsigned h = 0; h < s->v_heads * U; ++h) j->beta[t * s->v_heads * U + h] = sigmoid(j->b[t * s->v_heads * U + h]);
        for (unsigned h = 0; h < s->v_heads; ++h) {
            const size_t i = t * s->v_heads + h;
            j->g[i] = -expf(j->w->a_log[h]) * softplus(j->a[i] + j->w->dt_bias[h]);
        }
    }
}

void reference_deltanet_inputs(const struct deltanet_shape *s, const struct deltanet_weights *w, float *qkv, const float *a,
                               const float *b, unsigned T, float *g, float *beta)
{
    parallel_for(T, 16, &(struct inputs_job){s, w, qkv, g, beta, a, b}, inputs_rows);
}

struct scan_job {
    const struct deltanet_shape *s;
    const float *qkv, *g, *beta;
    unsigned T;
    float *state, *out;
};

// Lanes of the value axis held in registers per block. Every lane j is independent of the others, so a block runs the
// token's whole recurrence for its lanes with the same additions, in the same ascending-i order, as one lane at a time.
#define SCAN_LANES 32

// n lanes starting at column c0 of S[dk][dv]: decay, memory, delta, update and output of one token.
static inline __attribute__((always_inline)) void scan_lanes(float *restrict S, const float *restrict q,
                                                             const float *restrict k, const float *restrict v,
                                                             float *restrict o, unsigned dk, unsigned dv, unsigned c0,
                                                             unsigned n, float decay, float b)
{
    float memory[SCAN_LANES] = {0}, delta[SCAN_LANES], sum[SCAN_LANES] = {0};
    for (unsigned i = 0; i < dk; ++i) {
        float *row = S + (size_t)i * dv + c0;
        const float ki = k[i];
        for (unsigned c = 0; c < n; ++c) {
            const float x = row[c] * decay;  // rounded to float before use, as in the separate decay pass
            row[c] = x;
            memory[c] += x * ki;
        }
    }
    for (unsigned c = 0; c < n; ++c) delta[c] = (v[c0 + c] - memory[c]) * b;
    for (unsigned i = 0; i < dk; ++i) {
        float *row = S + (size_t)i * dv + c0;
        const float ki = k[i], qi = q[i];
        for (unsigned c = 0; c < n; ++c) {
            const float x = row[c] + ki * delta[c];
            row[c] = x;
            sum[c] += x * qi;
        }
    }
    for (unsigned c = 0; c < n; ++c) o[c0 + c] = sum[c];
}

// One value head over all tokens: it owns its slice of state and out, so heads run side by side with the same
// per-head operation order.
static void scan_head(void *context, size_t head)
{
    const struct scan_job *j = context;
    const struct deltanet_shape *s = j->s;
    const unsigned C = deltanet_channels(s), K = s->qk_heads * s->dk, ratio = s->v_heads / s->qk_heads, U = s->updates;
    const unsigned dk = s->dk, dv = s->dv, h = (unsigned)head;
    float *S = j->state + (size_t)h * dk * dv;
    for (unsigned t = 0; t < j->T; ++t) {
        const float *q = j->qkv + (size_t)t * C + (h / ratio) * dk;
        float *o = j->out + ((size_t)t * s->v_heads + h) * dv;
        for (unsigned u = 0; u < U; ++u) {  // the decay before the first update; o, as the last one leaves it
            const float *k = j->qkv + (size_t)t * C + K + ((h / ratio) * U + u) * dk;
            const float *v = j->qkv + (size_t)t * C + (1 + U) * K + (h * U + u) * dv;
            const float decay = u ? 1 : expf(j->g[(size_t)t * s->v_heads + h]);
            const float b = j->beta[((size_t)t * s->v_heads + h) * U + u];
            unsigned c0 = 0;
            for (; c0 + SCAN_LANES <= dv; c0 += SCAN_LANES) scan_lanes(S, q, k, v, o, dk, dv, c0, SCAN_LANES, decay, b);
            if (c0 < dv) scan_lanes(S, q, k, v, o, dk, dv, c0, dv - c0, decay, b);
        }
    }
}

void reference_deltanet_scan(const struct deltanet_shape *s, const float *qkv, const float *g, const float *beta,
                             unsigned T, float *state, float *out)
{
    struct scan_job job = {s, qkv, g, beta, T, state, out};
    apply(s->v_heads, &job, scan_head);
}

struct norm_job {
    const struct deltanet_shape *s;
    const struct deltanet_weights *w;
    float *o;
    const float *z;
};

static void norm_rows(const void *context, size_t begin, size_t end)
{
    const struct norm_job *j = context;
    const struct deltanet_shape *s = j->s;
    for (size_t r = begin; r < end; ++r) {
        float *h = j->o + r * s->dv;
        const float *gate = j->z + r * s->dv, *weight = j->w->norm + (s->head_norm ? r % s->v_heads * s->dv : 0);
        if (s->gate_first)
            for (unsigned c = 0; c < s->dv; ++c) h[c] *= s->sigmoid_gate ? sigmoid(gate[c]) : gate[c] * sigmoid(gate[c]);
        float sum = 0;
        for (unsigned c = 0; c < s->dv; ++c) sum += h[c] * h[c];
        const float inverse = 1 / sqrtf(sum / s->dv + s->eps);
        for (unsigned c = 0; c < s->dv; ++c)
            h[c] = s->gate_first ? h[c] * inverse * weight[c]
                                 : h[c] * inverse * weight[c] * (s->sigmoid_gate ? sigmoid(gate[c]) : gate[c] * sigmoid(gate[c]));
    }
}

void reference_deltanet_tapped(const struct deltanet_shape *s, const struct deltanet_weights *w, const float *x, unsigned T,
                               float *state, float *ring, float *y, const struct interpret_taps *taps)
{
    const unsigned C = deltanet_channels(s), V = s->v_heads * s->dv, W = s->width;
    float *mixed = malloc((size_t)T * C * sizeof(float)), *qkv = malloc((size_t)T * C * sizeof(float));
    float *z = malloc((size_t)T * V * sizeof(float)), *o = malloc((size_t)T * V * sizeof(float));
    const size_t betas = (size_t)T * s->v_heads * s->updates;
    float *a = malloc((size_t)T * s->v_heads * sizeof(float)), *b = malloc(betas * sizeof(float));
    float *g = malloc((size_t)T * s->v_heads * sizeof(float)), *beta = malloc(betas * sizeof(float));
    float *S = state ? state : calloc((size_t)s->v_heads * s->dk * s->dv, sizeof(float));
    linear(x, T, W, w->qkv, C, mixed);
    linear(x, T, W, w->z, V, z);
    linear(x, T, W, w->b, s->v_heads * s->updates, b);
    linear(x, T, W, w->a, s->v_heads, a);
    reference_deltanet_conv(s, w->conv, mixed, T, ring, qkv);
    reference_deltanet_inputs(s, w, qkv, a, b, T, g, beta);
    reference_deltanet_scan(s, qkv, g, beta, T, S, o);
    parallel_for((size_t)T * s->v_heads, 64, &(struct norm_job){s, w, o, z}, norm_rows);  // gated RMSNorm per value head
    if (taps && taps->tap) taps->tap(taps->context, TAP_O, o, T, V);
    linear(o, T, V, w->out, W, y);
    if (!state) free(S);
    free(mixed), free(qkv), free(z), free(o), free(a), free(b), free(g), free(beta);
}

void reference_deltanet(const struct deltanet_shape *s, const struct deltanet_weights *w, const float *x, unsigned T,
                        float *state, float *ring, float *y)
{
    reference_deltanet_tapped(s, w, x, T, state, ring, y, NULL);
}
