// Gated hyper-connections, FP32 reference (tech_hyper.h).
#define ACCELERATE_NEW_LAPACK
#include "tech_hyper.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

void reference_hyper_expand(const struct hyper_shape *s, const float *x, unsigned T, float *H)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < s->streams; ++i)
            memcpy(H + ((size_t)t * s->streams + i) * s->width, x + (size_t)t * s->width, s->width * sizeof(float));
}

void reference_hyper_read(const struct hyper_shape *s, const struct hyper_weights *w, const float *H, unsigned T, float *x,
                          float *weights)
{
    const unsigned n = s->streams, W = s->width, N = n * W, R = s->rank;
    float *hn = malloc((size_t)T * N * sizeof(float)), *d = malloc((size_t)T * R * sizeof(float));
    float *m = malloc((size_t)T * N * sizeof(float));
    for (size_t r = 0; r < (size_t)T * n; ++r) {
        const float *h = H + r * W;
        float sum = 0;
        for (unsigned i = 0; i < W; ++i) sum += h[i] * h[i];
        const float inverse = 1 / sqrtf(sum / W + s->eps);
        for (unsigned i = 0; i < W; ++i) hn[r * W + i] = h[i] * inverse * w->norm[(r % n) * W + i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)R, (int)N, 1, hn, (int)N, w->down, (int)N, 0, d, (int)R);
    for (size_t i = 0; i < (size_t)T * R; ++i) d[i] = d[i] / n * sigmoid(d[i] / n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)N, (int)R, 1, d, (int)R, w->up, (int)R, 0, m, (int)N);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < W; ++i) {
            float sum = 0;
            for (unsigned k = 0; k < n; ++k) {
                const size_t at = (size_t)t * N + k * W + i;
                sum += sigmoid(m[at]) * hn[at];
            }
            x[(size_t)t * W + i] = sum / n;
        }
    if (w->inject)
        for (unsigned t = 0; t < T; ++t)
            for (unsigned k = 0; k < n; ++k) {
                float sum = 0;
                for (unsigned i = 0; i < N; ++i) sum += w->inject[(size_t)k * N + i] * hn[(size_t)t * N + i];
                weights[t * n + k] = 2 * sigmoid(sum / n);
            }
    free(hn), free(d), free(m);
}

void reference_hyper_write(const struct hyper_shape *s, float *H, const float *y, const float *weights, unsigned T)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned k = 0; k < s->streams; ++k)
            for (unsigned i = 0; i < s->width; ++i)
                H[((size_t)t * s->streams + k) * s->width + i] += weights[t * s->streams + k] * y[(size_t)t * s->width + i];
}
