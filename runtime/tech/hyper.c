// Gated hyper-connections run-time kernels (hyper.h). Elementwise passes over the 4 x 2,048 carry (32 KB per token, in
// L1): the cost of the scheme is in its matrices (down [rank][n W], up [n W][rank], inject [n][n W]: 4.2M values per
// read, 80 reads per token on a 40-layer model), which are the driver's quantized products.
#include "hyper.h"

#include <string.h>

#include "vmath.h"

static void hyper_expand(const struct hyper_p *p, const float *x, unsigned T, float *H)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned s = 0; s < p->streams; ++s)
            memcpy(H + ((size_t)t * p->streams + s) * p->width, x + (size_t)t * p->width, p->width * sizeof(float));
}

static void hyper_norm(const struct hyper_p *p, const float *weight, const float *H, unsigned T, float *Hn)
{
    for (size_t r = 0; r < (size_t)T * p->streams; ++r)
        tech_rms(H + r * p->width, p->width, weight + (r % p->streams) * p->width, p->eps, Hn + r * p->width);
}

static void hyper_mid(const struct hyper_p *p, float *d, unsigned T)
{
    const float inverse = 1.0f / p->streams;
    for (size_t i = 0; i < (size_t)T * p->rank; i += 4) vst1q_f32(d + i, tech_silu(vmulq_n_f32(vld1q_f32(d + i), inverse)));
}

// x[i0 + i] = (sum over streams of sigmoid(m[s * stride + i]) Hn[s W + i0 + i], in stream order) / n for i < count, count % 4 == 0:
// m holds the mix of the columns [i0, i0 + count) of each stream, stride apart (the whole tensor: i0 = 0, stride W).
static inline void hyper_read_columns(const struct hyper_p *p, const float *hn, const float *m, unsigned stride, unsigned i0,
                                      unsigned count, float *x)
{
    const unsigned n = p->streams, W = p->width;
    const float inverse = 1.0f / n;
    for (unsigned i = 0; i < count; i += 4) {
        float32x4_t sum = vmulq_f32(tech_sigmoid(vld1q_f32(m + i)), vld1q_f32(hn + i0 + i));
        for (unsigned s = 1; s < n; ++s) sum = vfmaq_f32(sum, tech_sigmoid(vld1q_f32(m + s * stride + i)), vld1q_f32(hn + s * W + i0 + i));
        vst1q_f32(x + i0 + i, vmulq_n_f32(sum, inverse));
    }
}

static inline void hyper_inject_row(const struct hyper_p *p, float *inject)
{
    const float inverse = 1.0f / p->streams;
    for (unsigned s = 0; s < p->streams; ++s) inject[s] = 2 / (1 + expf(-inject[s] * inverse));
}

static void hyper_read(const struct hyper_p *p, const float *Hn, const float *m, unsigned T, float *x, float *inject)
{
    const unsigned n = p->streams, W = p->width;
    for (unsigned t = 0; t < T; ++t) {
        hyper_read_columns(p, Hn + (size_t)t * n * W, m + (size_t)t * n * W, W, 0, W, x + (size_t)t * W);
        if (inject) hyper_inject_row(p, inject + t * n);
    }
}

static void (*hyper_after_write)(const float *H, unsigned T);  // tech/draft.c sets it: keeps the final streams of every row

static void hyper_write_rows(const struct hyper_p *p, float *H, const float *y, const float *weights, unsigned T)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned s = 0; s < p->streams; ++s) {
            float *h = H + ((size_t)t * p->streams + s) * p->width;
            const float w = weights[t * p->streams + s];
            for (unsigned i = 0; i < p->width; i += 4)
                vst1q_f32(h + i, vfmaq_n_f32(vld1q_f32(h + i), vld1q_f32(y + (size_t)t * p->width + i), w));
        }
}

#ifndef HYPER_WRITE_POOLED  // the driver defines its own hyper_write, rows in the pool
static void hyper_write(const struct hyper_p *p, float *H, const float *y, const float *weights, unsigned T)
{
    hyper_write_rows(p, H, y, weights, T);
    if (hyper_after_write) hyper_after_write(H, T);
}
#endif
