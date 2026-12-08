// Gated DeltaNet, FP32 reference (tech_deltanet.h). BLAS for the projections, plain loops for the rest.
#define ACCELERATE_NEW_LAPACK
#include "tech_deltanet.h"
#include "interpret.h"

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

void reference_deltanet_conv(const struct deltanet_shape *s, const float *conv, const float *in, unsigned T, float *ring,
                             float *out)
{
    const unsigned C = deltanet_channels(s), back = s->taps - 1;
    float *history = calloc((size_t)(back + T) * C, sizeof(float));  // [back + T][C]: ring, then the inputs
    if (ring) memcpy(history, ring, (size_t)back * C * sizeof(float));
    memcpy(history + (size_t)back * C, in, (size_t)T * C * sizeof(float));
    for (unsigned t = 0; t < T; ++t)
        for (unsigned c = 0; c < C; ++c) {
            float acc = 0;
            for (unsigned j = 0; j < s->taps; ++j) acc += conv[c * s->taps + j] * history[(size_t)(t + j) * C + c];
            out[(size_t)t * C + c] = acc * sigmoid(acc);
        }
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

void reference_deltanet_inputs(const struct deltanet_shape *s, const struct deltanet_weights *w, float *qkv, const float *a,
                               const float *b, unsigned T, float *g, float *beta)
{
    const unsigned C = deltanet_channels(s), K = s->qk_heads * s->dk;
    for (unsigned t = 0; t < T; ++t) {
        float *row = qkv + (size_t)t * C;
        for (unsigned h = 0; h < s->qk_heads; ++h) {
            l2(row + h * s->dk, s->dk, 1 / sqrtf((float)s->dk));
            l2(row + K + h * s->dk, s->dk, 1);
        }
        for (unsigned h = 0; h < s->v_heads; ++h) {
            const size_t i = (size_t)t * s->v_heads + h;
            beta[i] = sigmoid(b[i]);
            g[i] = -expf(w->a_log[h]) * softplus(a[i] + w->dt_bias[h]);
        }
    }
}

void reference_deltanet_scan(const struct deltanet_shape *s, const float *qkv, const float *g, const float *beta,
                             unsigned T, float *state, float *out)
{
    const unsigned C = deltanet_channels(s), K = s->qk_heads * s->dk, ratio = s->v_heads / s->qk_heads;
    const unsigned dk = s->dk, dv = s->dv;
    float *delta = malloc(dv * sizeof(float));
    for (unsigned t = 0; t < T; ++t)
        for (unsigned h = 0; h < s->v_heads; ++h) {
            const float *q = qkv + (size_t)t * C + (h / ratio) * dk, *k = q + K;
            const float *v = qkv + (size_t)t * C + 2 * K + h * dv;
            const float decay = expf(g[(size_t)t * s->v_heads + h]), b = beta[(size_t)t * s->v_heads + h];
            float *S = state + (size_t)h * dk * dv, *o = out + ((size_t)t * s->v_heads + h) * dv;
            for (unsigned i = 0; i < dk * dv; ++i) S[i] *= decay;
            for (unsigned j = 0; j < dv; ++j) {
                float memory = 0;
                for (unsigned i = 0; i < dk; ++i) memory += S[i * dv + j] * k[i];
                delta[j] = (v[j] - memory) * b;
            }
            for (unsigned i = 0; i < dk; ++i)
                for (unsigned j = 0; j < dv; ++j) S[i * dv + j] += k[i] * delta[j];
            for (unsigned j = 0; j < dv; ++j) {
                float sum = 0;
                for (unsigned i = 0; i < dk; ++i) sum += S[i * dv + j] * q[i];
                o[j] = sum;
            }
        }
    free(delta);
}

void reference_deltanet_tapped(const struct deltanet_shape *s, const struct deltanet_weights *w, const float *x, unsigned T,
                               float *state, float *ring, float *y, const struct interpret_taps *taps)
{
    const unsigned C = deltanet_channels(s), V = s->v_heads * s->dv, W = s->width;
    float *mixed = malloc((size_t)T * C * sizeof(float)), *qkv = malloc((size_t)T * C * sizeof(float));
    float *z = malloc((size_t)T * V * sizeof(float)), *o = malloc((size_t)T * V * sizeof(float));
    float *a = malloc((size_t)T * s->v_heads * sizeof(float)), *b = malloc((size_t)T * s->v_heads * sizeof(float));
    float *g = malloc((size_t)T * s->v_heads * sizeof(float)), *beta = malloc((size_t)T * s->v_heads * sizeof(float));
    float *S = state ? state : calloc((size_t)s->v_heads * s->dk * s->dv, sizeof(float));
    linear(x, T, W, w->qkv, C, mixed);
    linear(x, T, W, w->z, V, z);
    linear(x, T, W, w->b, s->v_heads, b);
    linear(x, T, W, w->a, s->v_heads, a);
    reference_deltanet_conv(s, w->conv, mixed, T, ring, qkv);
    reference_deltanet_inputs(s, w, qkv, a, b, T, g, beta);
    reference_deltanet_scan(s, qkv, g, beta, T, S, o);
    for (size_t r = 0; r < (size_t)T * s->v_heads; ++r) {  // gated RMSNorm per value head
        float *h = o + r * s->dv;
        const float *gate = z + r * s->dv;
        float sum = 0;
        for (unsigned j = 0; j < s->dv; ++j) sum += h[j] * h[j];
        const float inverse = 1 / sqrtf(sum / s->dv + s->eps);
        for (unsigned j = 0; j < s->dv; ++j)
            h[j] = h[j] * inverse * w->norm[j] * (s->sigmoid_gate ? sigmoid(gate[j]) : gate[j] * sigmoid(gate[j]));
    }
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
