// FP32 attention supports two reference paths: causal GQA
// with RoPE (or none), biases and q/k norms (one row: T = L), and the clipped form (scaled L2 clips, k/v short convolutions,
// sinks from the hidden state, relative bias, output gate, sliding window, log scaling; rows of L).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "interpret.h"
#include "../../runtime/tech/expf.h"
#include "../../runtime/tech/qsa.h"

#define A(s) (w + (SLOT_##s - SLOT_Q))

// The rotary tables: cos and sin of position x frequency for every (position, pair), the same expressions per element
// as computing them in place, times YaRN's attention factor (1 for plain RoPE). Kept between calls, one pair per
// thread (plain, and YaRN for rows past its original context) and freed with it (as tech_scratch's buffers), and
// rebuilt when the frequencies change or a longer row comes. The parallel loops read them through their job (their
// workers are other threads). Their values depend only on (p, scale, position), so every thread's copy holds the
// same bits.
struct rotary { float *cos, *sin; double *frequency, gain; size_t pairs, positions; };
static pthread_key_t rotary_key;
static pthread_once_t rotary_once = PTHREAD_ONCE_INIT;

static void rotary_free(void *tables)
{
    struct rotary *r = tables;
    for (unsigned i = 0; i < 2; ++i) free(r[i].cos), free(r[i].sin), free(r[i].frequency);
    free(r);
}

static void rotary_key_make(void) { check(pthread_key_create(&rotary_key, rotary_free) == 0, "no thread key"); }

// scale 1: plain (rope_frequency); > 1: YaRN at that scale.
static const struct rotary *rotary_table(const struct attention_p *p, size_t positions, double scale)
{
    pthread_once(&rotary_once, rotary_key_make);
    struct rotary *r = pthread_getspecific(rotary_key);
    if (!r) check((r = calloc(2, sizeof(*r))) && pthread_setspecific(rotary_key, r) == 0, "out of memory");
    r += scale > 1;
    const size_t pairs = rotary_dimensions(p) / 2;
    const double gain = yarn_attention(scale);
    bool same = pairs == r->pairs && positions <= r->positions && gain == r->gain;
    for (size_t i = 0; same && i < pairs; ++i)
        same = r->frequency[i] == (scale > 1 ? yarn_frequency(p, scale, (unsigned)i) : rope_frequency(p, (unsigned)i));
    if (same) return r;
    if (positions < r->positions && pairs == r->pairs) positions = r->positions;
    free(r->cos), free(r->sin), free(r->frequency);
    r->pairs = pairs, r->positions = positions, r->gain = gain;
    r->cos = checked_malloc(positions * pairs * sizeof(float)), r->sin = checked_malloc(positions * pairs * sizeof(float));
    r->frequency = checked_malloc(pairs * sizeof(double));
    for (size_t i = 0; i < pairs; ++i)
        r->frequency[i] = scale > 1 ? yarn_frequency(p, scale, (unsigned)i) : rope_frequency(p, (unsigned)i);
    for (size_t t = 0; t < positions; ++t)
        for (size_t i = 0; i < pairs; ++i) {
            double angle = t * r->frequency[i];
            r->cos[t * pairs + i] = (float)(cos(angle) * gain), r->sin[t * pairs + i] = (float)(sin(angle) * gain);
        }
    return r;
}

// Rotary embedding, "rotate half" form: dimension i pairs with i + dim/2.
static void rope(const struct rotary *r, float *head, size_t dim, size_t position)
{
    const float *cosines = r->cos + position * (dim / 2), *sines = r->sin + position * (dim / 2);
    for (size_t i = 0; i < dim / 2; ++i) {
        float c = cosines[i], s = sines[i], a = head[i], b = head[i + dim / 2];
        head[i] = a * c - b * s;
        head[i + dim / 2] = b * c + a * s;
    }
}

// The loops that run in parallel: each iteration (token or query row) has sums of its own only.
struct rope_job { const struct attention_p *p; const struct rotary *rotary; const float *q_norm, *k_norm; float *q, *k; };

static void rope_rows(const void *context, size_t begin, size_t end)
{
    const struct rope_job *j = context;
    const struct attention_p *p = j->p;
    const size_t D = p->head_dim, Q = (size_t)p->heads * D, KV = (size_t)p->kv_heads * D;
    const size_t rotary = rotary_dimensions(p);
    for (size_t t = begin; t < end; ++t) {
        for (size_t a = 0; a < p->heads; ++a) {
            float *head = j->q + t * Q + a * D;
            if (j->q_norm) tech_rms_row(head, j->q_norm, D, p->eps, head);
            if (j->rotary) rope(j->rotary, head, rotary, t);
        }
        for (size_t a = 0; a < p->kv_heads; ++a) {
            float *head = j->k + t * KV + a * D;
            if (j->k_norm) tech_rms_row(head, j->k_norm, D, p->eps, head);
            if (j->rotary) rope(j->rotary, head, rotary, t);
        }
    }
}

struct softmax_job { float *scores; size_t T; };

static void softmax_rows(const void *context, size_t begin, size_t end)
{
    const struct softmax_job *j = context;
    const size_t T = j->T;
    for (size_t t = begin; t < end; ++t) {
        float *row = j->scores + t * T, peak = -INFINITY;
        for (size_t s = 0; s <= t; ++s) peak = fmaxf(peak, row[s]);
        double total = 0;
        expf_rows(row, t + 1, peak);  // libm's expf, four at a time
        for (size_t s = 0; s <= t; ++s) total += row[s];
        for (size_t s = 0; s <= t; ++s) row[s] = (float)(row[s] / total);
        for (size_t s = t + 1; s < T; ++s) row[s] = 0;
    }
}

// Causal GQA with RoPE on one row of T tokens (positions 0..T-1): q, k, v (+ biases), q/k norms, softmax in double, o.
// Dynamic YaRN, as the runtime runs a row: past yarn_original positions, rows from yarn_original on read every key
// and their query rotated at the row's scale (the runtime re-rotates the stored keys at the crossing); earlier rows
// keep plain RoPE, and so do the hidden states they produce.
static float sigmoid(float x);
static float *buffer(size_t floats);

struct sparse_rows {
    const struct attention_p *p;
    const float *queries, *pooled, *q, *k, *v;
    float *out;
    size_t tokens, index_stride;
    const float *weights;  // [tokens][index_heads], or NULL
};

static float sparse_dot(const float *a, const float *b, unsigned dim)
{
    float dot = 0;
    for (unsigned j = 0; j < dim; ++j) dot += a[j] * b[j];
    return dot;
}

static void sparse_attention_rows(const void *context, size_t begin, size_t end)
{
    const struct sparse_rows *j = context;
    const struct attention_p *p = j->p;
    const unsigned budget = p->index_budget, group = p->index_group, D = p->head_dim;
    const size_t Q = (size_t)p->heads * D, KV = (size_t)p->kv_heads * D;
    const unsigned sharing = p->heads / p->kv_heads;
    const float scale = (float)(1 / sqrt((double)D));
    const unsigned limit = budget / group;
    struct qsa_rank *work = j->tokens / group > limit ? checked_malloc((size_t)limit * sizeof(*work)) : NULL;
    uint16_t *mask = checked_malloc((j->tokens + QSA_MASK_BITS - 1) / QSA_MASK_BITS * sizeof(*mask));
    size_t capacity = (size_t)budget + group - 1;
    if (capacity > j->tokens) capacity = j->tokens;
    unsigned *positions = checked_malloc(capacity * sizeof(*positions));
    float *scores = checked_malloc(capacity * sizeof(*scores));
    for (size_t t = begin; t < end; ++t) {
        check(qsa_select_groups(j->queries + t * j->index_stride, j->weights ? j->weights + t * p->index_heads : NULL,
                               j->pooled, p->index_heads, p->index_dim,
                               group, budget, (unsigned)t + 1, work, mask, sparse_dot),
              "reference: sparse attention encountered nonfinite index scores");
        unsigned count = 0;
        for (size_t base = 0; base <= t; base += QSA_MASK_BITS) {
            unsigned bits = mask[base / QSA_MASK_BITS];
            while (bits) {
                positions[count++] = (unsigned)base + (unsigned)__builtin_ctz(bits);
                bits &= bits - 1;
            }
        }
        check(count && count <= capacity, "reference: invalid sparse selection");
        for (unsigned h = 0; h < p->heads; ++h) {
            const float *query = j->q + t * Q + h * D;
            const size_t kv_head = (size_t)(h / sharing) * D;
            float peak = -INFINITY;
            for (unsigned i = 0; i < count; ++i) {
                scores[i] = scale * sparse_dot(query, j->k + positions[i] * KV + kv_head, D);
                peak = fmaxf(peak, scores[i]);
            }
            expf_rows(scores, count, peak);
            double total = 0;
            for (unsigned i = 0; i < count; ++i) total += scores[i];
            float *target = j->out + t * Q + h * D;
            memset(target, 0, D * sizeof(*target));
            for (unsigned i = 0; i < count; ++i) {
                const float probability = (float)(scores[i] / total);
                const float *value = j->v + positions[i] * KV + kv_head;
                for (unsigned k = 0; k < D; ++k) target[k] += probability * value[k];
            }
        }
    }
    free(work), free(mask), free(positions), free(scores);
}

static void sparse_attention(const struct attention_p *p, const struct matrix *w, const struct rotary *rotary,
                             const float *x, size_t T, const float *q, const float *k, const float *v, float *out)
{
    const unsigned D = p->index_dim, group = p->index_group, prefix = rotary_dimensions(p);
    const size_t stride = (p->index_heads + 1ull) * D, queries = stride - D;
    check(T <= QSA_MAX_CONTEXT && stride <= SIZE_MAX / sizeof(float) / T,
          "reference: sparse attention workspace overflows");
    float *qk = checked_malloc(T * stride * sizeof(*qk));
    float *pooled = checked_malloc(T / group * D * sizeof(*pooled));
    float *norm = checked_malloc((size_t)D * 3 * sizeof(*norm));
    float *qn = norm, *kn = qn + D, *sum = kn + D;
    tech_linear(x, T, A(QSA_QK), NULL, qk);
    for (unsigned i = 0; i < D; ++i) {
        qn[i] = 1.f + A(QSA_Q_NORM)->data[i];
        kn[i] = 1.f + A(QSA_K_NORM)->data[i];
    }
    for (unsigned t = 0; t < T; ++t) {
        float *row = qk + t * stride;
        for (unsigned h = 0; h < p->index_heads; ++h) {
            float *head = row + (size_t)h * D;
            tech_rms_row(head, qn, D, p->eps, head);
            rope(rotary, head, prefix, t);
        }
        const unsigned g = t / group;
        float *key = pooled + (size_t)g * D;
        if (qsa_pool_key(key, sum, row + queries, D, group, t)) {
            tech_rms_row(key, kn, D, p->eps, key);
            rope(rotary, key, prefix, g * group);
        }
    }
    parallel_for(T, 8, &(struct sparse_rows){p, qk, pooled, q, k, v, out, T, stride, NULL}, sparse_attention_rows);
    free(qk), free(pooled), free(norm);
}

static void layer_norm(float *x, size_t T, size_t width, const float *weight, const float *bias, float eps)
{
    for (size_t t = 0; t < T; ++t) {
        float *row = x + t * width;
        double mean = 0, variance = 0;
        for (size_t i = 0; i < width; ++i) mean += row[i];
        mean /= width;
        for (size_t i = 0; i < width; ++i) variance += (row[i] - mean) * (row[i] - mean);
        const float inverse = (float)(1 / sqrt(variance / width + eps));
        for (size_t i = 0; i < width; ++i) row[i] = (float)(row[i] - mean) * inverse * weight[i] + bias[i];
    }
}

// The index with its own projections (index_layer_norm): queries from the LayerNorm'ed input, keys LayerNorm'ed, both
// without RoPE, and per-head weights of the query; a key per position (group 1).
// normed: the LayerNorm'ed input of the index queries (index_input).
static void sparse_attention_weighted(const struct attention_p *p, const struct matrix *w, const float *x, size_t T,
                                      const float *normed, const float *q, const float *k, const float *v, float *out)
{
    const size_t D = p->index_dim, H = p->index_heads;
    check(p->index_group == 1 && T <= QSA_MAX_CONTEXT, "reference: invalid weighted sparse attention");
    float *queries = buffer(T * H * D), *keys = buffer(T * D), *weights = buffer(T * H);
    tech_linear(normed, T, A(QSA_Q), NULL, queries);
    tech_linear(x, T, A(QSA_K), NULL, keys);
    layer_norm(keys, T, D, A(QSA_K_NORM)->data, A(QSA_K_NORM_BIAS)->data, p->index_eps);
    tech_linear(x, T, A(QSA_WEIGHTS), NULL, weights);
    parallel_for(T, 8, &(struct sparse_rows){p, queries, keys, q, k, v, out, T, H * D, weights}, sparse_attention_rows);
    free(queries), free(keys), free(weights);
}

// A weighted index's query input, the LayerNorm'ed x (tapped: TAP_INDEX, its quantized projection's input), or NULL.
static float *index_input(const struct attention_p *p, const struct matrix *w, const float *x, size_t T,
                          const struct interpret_taps *taps)
{
    if (!p->index_heads || !p->index_layer_norm) return NULL;
    const size_t W = A(QSA_Q)->columns;
    float *normed = buffer(T * W);
    memcpy(normed, x, T * W * sizeof(float));
    layer_norm(normed, T, W, A(QSA_Q_NORM)->data, A(QSA_Q_NORM_BIAS)->data, p->index_eps);
    if (taps && taps->tap) taps->tap(taps->context, TAP_INDEX, normed, T, W);
    return normed;
}

static void attention_rope(const struct attention_p *p, const struct matrix *w, const float *x, size_t T, float *out,
                           const struct interpret_taps *taps)
{
    const size_t D = p->head_dim, Q = (size_t)p->heads * D, KV = (size_t)p->kv_heads * D;
    const size_t group = p->heads / p->kv_heads;
    const double yarn = yarn_scale(p, T);
    check(!p->yarn_original || yarn, "reference: a row of %zu tokens is past YaRN's longest context", T);
    const size_t plain_rows = yarn > 1 ? (size_t)p->yarn_original : T;
    float *q = tech_scratch(SCRATCH_Q, T * Q), *k = tech_scratch(SCRATCH_K, T * KV), *v = tech_scratch(SCRATCH_V, T * KV);
    float *mixed = tech_scratch(SCRATCH_MIXED, T * Q);
    // Use bounded row scratch beyond 16 MiB of dense scores, even if all groups fit the index budget.
    const bool sparse = p->index_heads && (T > 2048 || T / p->index_group > p->index_budget / p->index_group);
    float *scores = sparse ? NULL : tech_scratch(SCRATCH_SCORES, T * T);
    float *qy = NULL, *ky = NULL;
    const struct rotary *rotary = p->rope == ROPE_NONE ? NULL : rotary_table(p, T, 1);
    const float scale = (float)(1 / sqrt((double)D));
    double blas = 0, t0 = seconds();
    float *gate = NULL;
    if (p->q_gate_packed) {
        gate = tech_scratch(SCRATCH_GATE, T * 2 * Q);
        tech_linear(x, T, A(Q), NULL, gate);
        for (size_t t = 0; t < T; ++t)
            for (size_t h = 0; h < p->heads; ++h) {
                const size_t at = t * Q + h * D;
                memcpy(q + at, gate + 2 * at, D * sizeof(float));
                memcpy(gate + at, gate + 2 * at + D, D * sizeof(float));
            }
    } else {
        tech_linear(x, T, A(Q), A(Q_BIAS)->data, q);
        if (A(GATE)->data) {
            gate = tech_scratch(SCRATCH_GATE, T * Q);
            tech_linear(x, T, A(GATE), NULL, gate);
        }
    }
    tech_linear(x, T, A(K), A(K_BIAS)->data, k);
    tech_linear(x, T, A(V), A(V_BIAS)->data, v);
    blas += seconds() - t0;
    const float *qn = A(Q_NORM)->data, *kn = A(K_NORM)->data;
    if (p->qk_norm_offset && (qn || kn)) {
        float *norm = tech_scratch(SCRATCH_WEIGHTS, 2 * D);
        for (size_t j = 0; j < D; ++j) {
            if (qn) norm[j] = 1 + qn[j];
            if (kn) norm[D + j] = 1 + kn[j];
        }
        if (qn) qn = norm;
        if (kn) kn = norm + D;
    }
    if (plain_rows < T) {  // the YaRN copies, before the plain rotation
        qy = checked_malloc(T * Q * sizeof(float)), ky = checked_malloc(T * KV * sizeof(float));
        memcpy(qy, q, T * Q * sizeof(float)), memcpy(ky, k, T * KV * sizeof(float));
        parallel_for(T, 16, &(struct rope_job){p, rotary_table(p, T, yarn), qn, kn, qy, ky}, rope_rows);
    }
    parallel_for(T, 16, &(struct rope_job){p, rotary, qn, kn, q, k}, rope_rows);
    float *normed = sparse || (taps && taps->tap) ? index_input(p, w, x, T, taps) : NULL;
    if (sparse && p->index_layer_norm) sparse_attention_weighted(p, w, x, T, normed, q, k, v, mixed);
    else if (sparse) sparse_attention(p, w, rotary, x, T, q, k, v, mixed);
    for (size_t a = 0; !sparse && a < p->heads; ++a) {  // causal attention, query head a reads KV head a / group
        const float *qa = q + a * D, *ka = k + (a / group) * D, *va = v + (a / group) * D;
        t0 = seconds();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)plain_rows, (int)T, (int)D, scale, qa, (int)Q, ka,
                    (int)KV, 0, scores, (int)T);
        if (plain_rows < T)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)(T - plain_rows), (int)T, (int)D, scale,
                        qy + plain_rows * Q + a * D, (int)Q, ky + (a / group) * D, (int)KV, 0, scores + plain_rows * T, (int)T);
        blas += seconds() - t0;
        parallel_for(T, 16, &(struct softmax_job){scores, T}, softmax_rows);
        t0 = seconds();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)T, (int)D, (int)T, 1, scores, (int)T, va, (int)KV,
                    0, mixed + a * D, (int)Q);
        blas += seconds() - t0;
    }
    free(qy), free(ky), free(normed);
    if (gate)
        for (size_t j = 0; j < T * Q; ++j) mixed[j] *= sigmoid(gate[j]);
    if (taps && taps->tap) taps->tap(taps->context, TAP_O, mixed, T, Q);
    t0 = seconds();
    tech_linear(mixed, T, A(O), A(O_BIAS)->data, out);
    blas += seconds() - t0;
    timers[TIME_BLOCK_BLAS] += blas;
}

static float *buffer(size_t floats) { return checked_malloc(floats * sizeof(float)); }
static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// Each D-long head scaled down to norm threshold when longer.
static void l2_clip(float *head, size_t D, float threshold)
{
    float sum = 0;
    for (size_t i = 0; i < D; ++i) sum += head[i] * head[i];
    float factor = threshold / (sqrtf(sum) + 1e-6f);
    if (factor > 1) factor = 1;
    for (size_t i = 0; i < D; ++i) head[i] *= factor;
}

// 1 + alpha log(max((position + 1) / floor, 1)).
static float log_scale(const struct attention_p *p, size_t position)
{
    return 1 + p->log_alpha * logf(fmaxf((float)(position + 1) / p->log_floor, 1));
}

// Scaled (and, with log scaling, log-scaled) L2 clip of T x heads x D states (rows of L), in place.
static void scaled_clip(const struct attention_p *p, float *x, size_t T, size_t L, size_t D, const float *scale,
                        float threshold)
{
    for (size_t t = 0; t < T; ++t)
        for (size_t h = 0; h < p->heads; ++h) {
            float *head = x + (t * p->heads + h) * D;
            for (size_t i = 0; i < D; ++i) head[i] *= scale[h * D + i];
            l2_clip(head, D, threshold);
            if (p->log_floor)
                for (size_t i = 0; i < D; ++i) head[i] *= log_scale(p, t % L);
        }
}

// The heads of one row of the clipped attention: each with scores of its own, writing its own columns of mixed, so
// the split over threads does not change a bit. q, key, value, sink and mixed start at the row.
struct clipped_job {
    const struct attention_p *p;
    const float *q, *key, *value, *sink, *bias;
    float *mixed;
    size_t L;
};

static void clipped_heads(const void *context, size_t begin, size_t end)
{
    const struct clipped_job *j = context;
    const struct attention_p *p = j->p;
    const size_t H = p->heads, KV = p->kv_heads, D = p->head_dim, X = p->extent, L = j->L;
    const size_t group = H / KV;
    const float scale = (float)(1 / sqrt((double)D));
    float *scores = buffer(L * L);
    for (size_t h = begin; h < end; ++h) {
        const float *qa = j->q + h * D, *ka = j->key + (h / group) * D;
        const float *va = j->value + (h / group) * D, *sk = j->sink;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)L, (int)D, scale, qa, (int)(H * D), ka,
                    (int)(KV * D), 0, scores, (int)L);
        for (size_t t = 0; t < L; ++t) {  // causal, within the window if any; one sink logit with value 0
            float *row = scores + t * L, peak = sk[t * H + h];
            const size_t first = !p->window || t < p->window ? 0 : t - p->window + 1;
            for (size_t s = first; s <= t; ++s) {
                if (t - s < X) row[s] += j->bias[(t * H + h) * X + (t - s)];
                peak = fmaxf(peak, row[s]);
            }
            float total = expf(sk[t * H + h] - peak);
            expf_rows(row + first, t + 1 - first, peak);
            for (size_t s = first; s <= t; ++s) total += row[s];
            for (size_t s = 0; s < L; ++s) row[s] = s >= first && s <= t ? row[s] / total : 0;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)L, (int)D, (int)L, 1, scores, (int)L, va,
                    (int)(KV * D), 0, j->mixed + h * D, (int)(H * D));
    }
    free(scores);
}

// Heads side by side each hold L x L scores: at most SCORE_BYTES of them at once, fewer if the budget has less room
// (besides `fixed` bytes still to be written), and one head at a time when only one fits.
// ponytail: a fixed ceiling per call; rows run side by side by a caller each take up to it.
#define SCORE_BYTES ((size_t)1 << 30)

static size_t clipped_workers(size_t L, size_t heads, size_t fixed)
{
    check(L && L <= SIZE_MAX / sizeof(float) / L, "reference: attention scores of %zu tokens overflow", L);
    const size_t each = L * L * sizeof(float);
    size_t workers = SCORE_BYTES / each;
    if (workers > heads) workers = heads;
    if (!workers) return 1;
    return memory_budget ? memory_workers(fixed, each, (unsigned)workers) : workers;
}

// The clipped attention on normed inputs (T x W each, rows of L): out T x W.
static void attention_clipped(const struct attention_p *p, const struct matrix *w, const float *qh, const float *kh,
                              const float *vh, size_t T, size_t L, float *out, const struct interpret_taps *taps,
                              bool reuse_workspace)
{
    const size_t H = p->heads, KV = p->kv_heads, D = p->head_dim, R = p->d_rel, X = p->extent;
    float *q = buffer(T * H * D), *key = buffer(T * KV * D), *value = buffer(T * KV * D), *rel = buffer(T * H * R);
    float *bias = buffer(L * H * X), *sink = buffer(T * H), *gate = reuse_workspace ? q : buffer(T * H * D);
    float *mixed = buffer(T * H * D);
    tech_linear(qh, T, A(Q), NULL, q);
    scaled_clip(p, q, T, L, D, A(Q_SCALE)->data, p->qk_clip);
    tech_linear(kh, T, A(K), NULL, key);
    tech_linear(vh, T, A(V), NULL, value);
    if (A(K_DYNAMIC)->data) {
        tech_dynamic_convolution(key, kh, T, L, (unsigned)KV, (unsigned)D, A(K_CONV)->data, A(K_DYNAMIC), p->taps);
        tech_dynamic_convolution(value, vh, T, L, (unsigned)KV, (unsigned)D, A(V_CONV)->data, A(V_DYNAMIC), p->taps);
    } else {
        tech_short_convolution(key, T, L, KV * D, A(K_CONV)->data, p->taps);
        tech_short_convolution(value, T, L, KV * D, A(V_CONV)->data, p->taps);
    }
    for (size_t i = 0; i < T * KV; ++i) l2_clip(key + i * D, D, p->qk_clip);
    if (p->value_norm) tech_rms(value, T * KV, D, p->eps, NULL, value);
    tech_linear(qh, T, A(RELATIVE), NULL, rel);  // relative position bias per backward distance < extent
    scaled_clip(p, rel, T, L, R, A(RELATIVE_SCALE)->data, p->relative_clip);
    tech_linear(qh, T, A(SINK), NULL, sink);
    if (!reuse_workspace) tech_linear(qh, T, A(GATE), NULL, gate);
    const size_t workers = clipped_workers(L, H, T * H * D * sizeof(float));
    for (size_t r0 = 0; r0 < T; r0 += L) {  // row by row: each its own sequence
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)(L * H), (int)X, (int)R, 1, rel + r0 * H * R, (int)R,
                    A(RELATIVE_PROJ)->data, (int)X, 0, bias, (int)X);
        // At most `workers` chunks of heads, so at most that many score buffers.
        parallel_for(H, (H + workers - 1) / workers, &(struct clipped_job){p, q + r0 * H * D, key + r0 * KV * D,
                     value + r0 * KV * D, sink + r0 * H, bias, mixed + r0 * H * D, L}, clipped_heads);
    }
    free(key), free(value), free(rel), free(bias), free(sink);
    // Q is dead after the last row's scores. The gate uses the same shape and can overwrite it.
    if (reuse_workspace) tech_linear(qh, T, A(GATE), NULL, gate);
    for (size_t i = 0; i < T * H * D; ++i) mixed[i] *= sigmoid(gate[i]);  // gated output projection
    if (taps && taps->tap) taps->tap(taps->context, TAP_O, mixed, T, H * D);
    tech_linear(mixed, T, A(O), NULL, out);
    if (!reuse_workspace) free(gate);
    free(q), free(mixed);
}

void tech_attention(const struct attention_p *p, const struct matrix *w, const float *const in[3], size_t T, size_t L,
                    float *out, const struct interpret_taps *taps, bool reuse_workspace)
{
    if (A(SINK)->data || A(RELATIVE)->data || p->qk_clip) {
        check(A(SINK)->data && A(RELATIVE)->data && A(GATE)->data && A(Q_SCALE)->data && A(K_CONV)->data && p->qk_clip
              && p->rope == ROPE_NONE, "reference: a clipped attention needs sinks, relative bias, gate, clips, k/v convolutions and no RoPE");
        attention_clipped(p, w, in[0], in[1], in[2], T, L, out, taps, reuse_workspace);
        return;
    }
    check(T == L && !p->window && p->inputs == 1, "reference: plain attention runs one row, no window, one input");
    attention_rope(p, w, in[0], T, out, taps);
}
