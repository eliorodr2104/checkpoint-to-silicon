// Gated hyper-connections, FP32 reference (tech_hyper.h).
#define ACCELERATE_NEW_LAPACK
#include "tech_hyper.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

void reference_hyper_expand(const struct hyper_shape *s, const float *x, unsigned T, float *H)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < s->streams; ++i)
            memcpy(H + ((size_t)t * s->streams + i) * s->width, x + (size_t)t * s->width, s->width * sizeof(float));
}

struct read_job {
    const struct hyper_shape *s;
    const struct hyper_weights *w;
    const float *H, *m;
    float *hn, *x, *weights;
};

// Tokens [begin, end): each stream's RMSNorm. Tokens own their rows, so they run side by side in the same order.
static void read_norm(const void *context, size_t begin, size_t end)
{
    const struct read_job *j = context;
    const unsigned n = j->s->streams, W = j->s->width;
    for (size_t r = begin * n; r < end * n; ++r) {
        const float *h = j->H + r * W;
        float sum = 0;
        for (unsigned i = 0; i < W; ++i) sum += h[i] * h[i];
        const float inverse = 1 / sqrtf(sum / W + j->s->eps);
        for (unsigned i = 0; i < W; ++i) j->hn[r * W + i] = h[i] * inverse * j->w->norm[(r % n) * W + i];
    }
}

// Tokens [begin, end): the gated mean of the streams and the injection weights.
static void read_mix(const void *context, size_t begin, size_t end)
{
    const struct read_job *j = context;
    const unsigned n = j->s->streams, W = j->s->width, N = n * W;
    const float *m = j->m, *hn = j->hn;
    for (size_t t = begin; t < end; ++t)
        for (unsigned i = 0; i < W; ++i) {
            float sum = 0;
            for (unsigned k = 0; k < n; ++k) {
                const size_t at = t * N + k * W + i;
                sum += sigmoid(m[at]) * hn[at];
            }
            j->x[t * W + i] = sum / n;
        }
    if (j->w->inject)
        for (size_t t = begin; t < end; ++t)
            for (unsigned k = 0; k < n; ++k) {
                float sum = 0;
                for (unsigned i = 0; i < N; ++i) sum += j->w->inject[(size_t)k * N + i] * hn[t * N + i];
                j->weights[t * n + k] = 2 * sigmoid(sum / n);
            }
}

void reference_hyper_read(const struct hyper_shape *s, const struct hyper_weights *w, const float *H, unsigned T, float *x,
                          float *weights)
{
    const unsigned n = s->streams, N = n * s->width, R = s->rank;
    float *hn = malloc((size_t)T * N * sizeof(float)), *d = malloc((size_t)T * R * sizeof(float));
    float *m = malloc((size_t)T * N * sizeof(float));
    const struct read_job job = {s, w, H, m, hn, x, weights};
    parallel_for(T, 16, &job, read_norm);  // chunks of 16 tokens, whatever the threads
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)R, (int)N, 1, hn, (int)N, w->down, (int)N, 0, d, (int)R);
    for (size_t i = 0; i < (size_t)T * R; ++i) d[i] = d[i] / n * sigmoid(d[i] / n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)N, (int)R, 1, d, (int)R, w->up, (int)R, 0, m, (int)N);
    parallel_for(T, 16, &job, read_mix);
    free(hn), free(d), free(m);
}

void reference_hyper_write(const struct hyper_shape *s, float *H, const float *y, const float *weights, unsigned T)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned k = 0; k < s->streams; ++k)
            for (unsigned i = 0; i < s->width; ++i)
                H[((size_t)t * s->streams + k) * s->width + i] += weights[t * s->streams + k] * y[(size_t)t * s->width + i];
}
