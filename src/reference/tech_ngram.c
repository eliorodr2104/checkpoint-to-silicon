// Hashed n-gram embedding, FP32 reference (tech_ngram.h).
#define ACCELERATE_NEW_LAPACK
#include "tech_ngram.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"

#define GAMMA 0x9E3779B97F4A7C15ULL

static uint64_t splitmix64(uint64_t v)
{
    v += GAMMA;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

static bool prime(uint64_t v)
{
    if (v < 2 || (v % 2 == 0 && v != 2)) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

void ngram_hash_setup(struct ngram_hash *h, unsigned order, unsigned heads_per, uint32_t eos, uint64_t vocab,
                      uint64_t base, uint64_t divisible, uint64_t seed, unsigned layer_index)
{
    const unsigned heads = (order - 1) * heads_per;
    memset(h, 0, sizeof(*h));
    h->order = order, h->heads_per = heads_per, h->eos = eos;
    const uint64_t half = ((((uint64_t)1 << 63) - 1) / (vocab ? vocab : 1)) / 2, start = seed + 10007ULL * layer_index;
    for (unsigned i = 0; i < order; ++i) h->multiplier[i] = 2 * (splitmix64(start + GAMMA * (i + 1)) % (half ? half : 1)) + 1;
    uint64_t p = base - 1, total = 0;
    for (unsigned i = 0; i < layer_index * heads; ++i)  // the earlier layers' primes
        for (++p; !prime(p); ++p) {}
    for (unsigned i = 0; i < heads; ++i) {
        for (++p; !prime(p); ++p) {}
        h->size[i] = p, h->offset[i] = total, total += p;
    }
    h->rows = (total + divisible - 1) / divisible * divisible;
}

void ngram_rows(const struct ngram_hash *h, uint32_t *context, uint32_t id, uint64_t *rows)
{
    uint64_t mixed = (uint64_t)id * h->multiplier[0];
    for (unsigned n = 2; n <= h->order; ++n) {
        mixed ^= (uint64_t)context[n - 2] * h->multiplier[n - 1];
        for (unsigned i = 0; i < h->heads_per; ++i) {
            const unsigned head = (n - 2) * h->heads_per + i;
            rows[head] = h->offset[head] + mixed % h->size[head];
        }
    }
    for (unsigned i = h->order - 2; i > 0; --i) context[i] = id == h->eos ? h->eos : context[i - 1];
    context[0] = id;
}

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

static void group_norm(const float *x, unsigned groups, unsigned n, const float *weight, float eps, float *y)
{
    for (unsigned g = 0; g < groups; ++g) {
        float sum = 0;
        for (unsigned i = 0; i < n; ++i) sum += x[g * n + i] * x[g * n + i];
        const float inverse = 1 / sqrtf(sum / n + eps);
        for (unsigned i = 0; i < n; ++i) y[g * n + i] = x[g * n + i] * inverse * weight[g * n + i];
    }
}

struct ngram_job {
    const struct ngram_shape *s;
    const struct ngram_weights *w;
    float *H, *u, *history;
    const float *key, *value;
};

// Tokens [begin, end): the gate and the normed convolution input. Every token reads and writes rows of its own only.
static void ngram_gate(const void *context, size_t begin, size_t end)
{
    const struct ngram_job *j = context;
    const struct ngram_shape *s = j->s;
    const struct ngram_weights *w = j->w;
    const unsigned n = s->streams, W = s->width, N = n * W, back = (s->taps - 1) * s->dilation;
    const float *key = j->key, *value = j->value;
    float *H = j->H, *u = j->u, *history = j->history;
    float *kn = malloc(N * sizeof(float)), *qn = malloc(N * sizeof(float));
    for (size_t t = begin; t < end; ++t) {
        group_norm(key + (size_t)t * N, n, W, w->key_norm, s->eps, kn);
        group_norm(H + (size_t)t * N, n, W, w->query_norm, s->eps, qn);
        for (unsigned k = 0; k < n; ++k) {
            float a = 0;
            for (unsigned i = 0; i < W; ++i) a += kn[k * W + i] * qn[k * W + i];
            a /= sqrtf((float)W);
            a = (float)((a > 0) - (a < 0)) * sqrtf(fmaxf(fabsf(a), 1e-6f));  // torch: sign(0) = 0
            for (unsigned i = 0; i < W; ++i) u[(size_t)t * N + k * W + i] = sigmoid(a) * value[(size_t)t * W + i];
        }
        group_norm(u + (size_t)t * N, n, W, w->conv_norm, s->eps, history + (size_t)(back + t) * N);
    }
    free(kn), free(qn);
}

// Tokens [begin, end) of the causal convolution, once every token's history row is written.
static void ngram_conv(const void *context, size_t begin, size_t end)
{
    const struct ngram_job *j = context;
    const struct ngram_shape *s = j->s;
    const unsigned N = s->streams * s->width;
    for (size_t t = begin; t < end; ++t)
        for (unsigned c = 0; c < N; ++c) {
            float acc = 0;
            for (unsigned k = 0; k < s->taps; ++k)
                acc += j->w->conv[c * s->taps + k] * j->history[(t + k * s->dilation) * N + c];
            j->H[t * N + c] += j->u[t * N + c] + acc * sigmoid(acc);
        }
}

void reference_ngram(const struct ngram_shape *s, const struct ngram_weights *w, float *H, const float *e, unsigned T,
                     float *ring)
{
    const unsigned n = s->streams, W = s->width, N = n * W, E = s->embed, back = (s->taps - 1) * s->dilation;
    float *key = malloc((size_t)T * N * sizeof(float)), *value = malloc((size_t)T * W * sizeof(float));
    float *u = malloc((size_t)T * N * sizeof(float));
    float *history = calloc((size_t)(back + T) * N, sizeof(float));  // [back + T][N]: ring, then RMSNorm(u)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)N, (int)E, 1, e, (int)E, w->key, (int)E, 0, key, (int)N);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)W, (int)E, 1, e, (int)E, w->value, (int)E, 0, value,
                (int)W);
    if (ring) memcpy(history, ring, (size_t)back * N * sizeof(float));
    const struct ngram_job job = {s, w, H, u, history, key, value};
    parallel_for(T, 16, &job, ngram_gate);  // chunks of 16 tokens, whatever the threads
    parallel_for(T, 16, &job, ngram_conv);
    if (ring) memcpy(ring, history + (size_t)T * N, (size_t)back * N * sizeof(float));
    free(key), free(value), free(u), free(history);
}
