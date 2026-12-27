// Included by attention.c. Inference rows are contiguous, and the forward-only driver resets at a new request.
#include "qsa.h"

_Static_assert(ATTENTION_TILE == QSA_MASK_BITS, "QSA uses one mask word per attention tile");
#ifndef MODEL_QSA_MAX_ROWS
#define MODEL_QSA_MAX_ROWS (MODEL_Q + MODEL_KV)
#endif
#ifndef MODEL_QSA_WEIGHTED
#define MODEL_QSA_WEIGHTED 0  // lower: 1 with a weighted index (its queries, head weights and normed input in the scratch)
#endif

static struct qsa_state {
    const struct qsa_c *index;
    float *keys, *sum;
    unsigned end;
} qsa_states[MODEL_KV_LAYERS];
static float *qsa_trial[MODEL_KV_LAYERS];

static size_t qsa_key_bytes(const struct qsa_state *state)
{
    return (size_t)(state->end / state->index->group) * state->index->dim * sizeof(float);
}

static size_t qsa_cache_bytes(void)
{
    size_t bytes = 0;
    for (unsigned s = 0; s < MODEL_KV_LAYERS; ++s) {
        const struct qsa_state *state = qsa_states + s;
        if (state->index) bytes += page_bytes(qsa_key_bytes(state)) + page_bytes((size_t)state->index->dim * sizeof(float));
    }
    return bytes;
}

static void qsa_cache_reset(void)
{
    for (unsigned s = 0; s < MODEL_KV_LAYERS; ++s) {
        struct qsa_state *state = qsa_states + s;
        if (!state->index) continue;
        const size_t row = (size_t)state->index->dim * sizeof(float);
        check(!munmap(state->keys, page_bytes(MODEL_CONTEXT / state->index->group * row)), "QSA: could not release compressed keys");
        memory_uncharge(qsa_key_bytes(state));
        temporary_workspace_free(state->sum, row);
        *state = (struct qsa_state){0};
    }
}

// Text-only use of the same partial M-RoPE prefix as main Q/K: its three position coordinates coincide.
static void qsa_normalize_rotate(float *x, unsigned dim, const float *scale, float eps, unsigned position)
{
    rms_row(x, dim, eps, scale, x);
#ifdef MODEL_GENERAL_ROTARY_PAIRS
    for (unsigned j = 0; j < MODEL_GENERAL_ROTARY_PAIRS; ++j) {
        const unsigned k = j + MODEL_GENERAL_ROTARY_PAIRS;
        const float angle = position * model_frequency[j], c = cosf(angle), s = sinf(angle);
        const float a = x[j], b = x[k];
        x[j] = a * c - b * s;
        x[k] = b * c + a * s;
    }
#else
    (void)position;
#endif
}

// A weighted index's LayerNorm of n values in place, as src/reference/tech_attention.c's layer_norm.
static void qsa_layer_norm(float *x, unsigned n, const float *weight, const float *bias, float eps)
{
    double mean = 0, variance = 0;
    for (unsigned i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    for (unsigned i = 0; i < n; ++i) variance += (x[i] - mean) * (x[i] - mean);
    const float inverse = (float)(1 / sqrt(variance / n + eps));
    for (unsigned i = 0; i < n; ++i) x[i] = (float)(x[i] - mean) * inverse * weight[i] + bias[i];
}

static struct {
    const struct qsa_c *index;
    const float *keys, *q_norm, *weights;  // weights: a weighted index's [token][head], else NULL
    float *qk;
    unsigned position, rows, stride;
    float eps;
    uint16_t *mask;
    struct qsa_rank *work;
    float *scores;       // few tokens over many groups: [token][groups], scored by the pool (qsa_score_span)
    const float *query;  // and the row being selected
    unsigned groups, tokens;
} qsa_batch;

static void qsa_rotate_row(unsigned t)
{
    const struct qsa_c *index = qsa_batch.index;
    const unsigned position = qsa_batch.position + t;
    if (!qsa_batch.weights && (position + 1) / index->group > index->budget / index->group)
        for (unsigned h = 0; h < index->heads; ++h)
            qsa_normalize_rotate(qsa_batch.qk + (size_t)t * qsa_batch.rows + (size_t)h * index->dim, index->dim,
                                 qsa_batch.q_norm, qsa_batch.eps, position);
}

// The scores of groups [first, last) for every token, summed as qsa_select_groups does; NaN if one dot is not finite.
static void qsa_score_span(void *context, unsigned first, unsigned last)
{
    (void)context;
    const struct qsa_c *index = qsa_batch.index;
    for (unsigned g = first; g < last; ++g)
        for (unsigned t = 0; t < qsa_batch.tokens; ++t) {
            if (g >= (qsa_batch.position + t + 1) / index->group) continue;  // not complete at this token
            const float *query = qsa_batch.qk + (size_t)t * qsa_batch.rows;
            const float *weights = qsa_batch.weights ? qsa_batch.weights + (size_t)t * index->heads : NULL;
            float score = 0;
            for (unsigned h = 0; h < index->heads; ++h) {
                const float s = dot_f32(query + (size_t)h * index->dim, qsa_batch.keys + (size_t)g * index->dim, index->dim);
                if (!isfinite(s)) { score = NAN; break; }
                score += weights ? weights[h] * fmaxf(s, 0) : fmaxf(s, 0);
            }
            qsa_batch.scores[(size_t)t * qsa_batch.groups + g] = score;
        }
}

// qsa_select_groups' dot over ready scores: two heads weighted 1 and -1, as it clips each dot at 0 and a weighted score
// can be negative (max(s, 0) - max(-s, 0) is s).
static float qsa_scored(const float *query, const float *key, unsigned dim)
{
    const float s = qsa_batch.query[(size_t)(key - qsa_batch.keys) / dim];
    return query == qsa_batch.query ? s : -s;
}

static void qsa_select_row(const struct phase *p, unsigned t)
{
    (void)p;
    static const float split[] = {1, -1};
    const struct qsa_c *index = qsa_batch.index;
    const unsigned position = qsa_batch.position + t;
    const bool scored = qsa_batch.scores != NULL;
    const float *query = qsa_batch.qk + (size_t)t * qsa_batch.rows;
    const float *weights = qsa_batch.weights ? qsa_batch.weights + (size_t)t * index->heads : NULL;
    if (scored) query = qsa_batch.query = qsa_batch.scores + (size_t)t * qsa_batch.groups, weights = split;
    else qsa_rotate_row(t);
    check(qsa_select_groups(query, weights, qsa_batch.keys, scored ? 2 : index->heads, index->dim, index->group, index->budget,
                            position + 1, qsa_batch.work + (size_t)t * (index->budget / index->group),
                            qsa_batch.mask + (size_t)t * qsa_batch.stride, scored ? qsa_scored : dot_f32), "QSA: nonfinite index score");
}

// An operand of `bytes` at `at` inside the core payload, aligned to `align`.
static bool qsa_operand(size_t at, size_t bytes, size_t align)
{
    return at <= OPERAND_BYTES && bytes <= OPERAND_BYTES - at && !(at % align);
}

// A decode step or a draft (under SPREAD_TOKENS, which per_token keeps on main) scores its groups on the pool from this many values.
#define QSA_POOL ((size_t)1 << 19)
static bool qsa_pools(const struct qsa_c *index, unsigned end, unsigned T)
{
    return workers && T < SPREAD_TOKENS && (size_t)T * (end / index->group) * index->heads * index->dim >= QSA_POOL;
}

static void qsa_prepare(struct phase *options, const struct qsa_c *index, const float *input, float eps,
                        unsigned state, unsigned position, unsigned T)
{
    static struct scratch projection_scratch, mask_scratch, rank_scratch, score_scratch;
    check(state < MODEL_KV_LAYERS && position <= MODEL_CONTEXT && T && T <= BLOCK && T <= MODEL_CONTEXT - position,
          "QSA: invalid state or context");
    const bool weighted = index->q.bits != 0;
    const size_t HD = (size_t)index->heads * index->dim;
    const size_t rows = weighted ? index->dim : HD + index->dim;  // qk's BF16 rows: the key's, after the rotated queries
#ifdef MODEL_GENERAL_ROTARY_PAIRS
    const bool rotary = index->dim / 2 >= MODEL_GENERAL_ROTARY_PAIRS;
#else
    const bool rotary = false;
#endif
    check(index->heads && index->dim && !(index->dim % 4) && (weighted || rotary) && index->group
              && (!weighted || index->group == 1) && index->group <= MODEL_CONTEXT && index->budget >= index->group
              && rows <= MODEL_QSA_MAX_ROWS && (!weighted || (MODEL_QSA_WEIGHTED && HD + index->heads <= MODEL_QSA_MAX_ROWS)),
          "QSA: invalid index geometry");
    const size_t norm_bytes = (size_t)index->dim * sizeof(float), input_bytes = MODEL_WIDTH * sizeof(float);
    check(qsa_operand(index->qk, rows * MODEL_WIDTH * sizeof(uint16_t), sizeof(uint16_t))
              && qsa_operand(index->k_norm, norm_bytes, sizeof(float))
              && (weighted ? qsa_operand(index->q_norm, input_bytes, sizeof(float)) && qsa_operand(index->q_bias, input_bytes, sizeof(float))
                                 && qsa_operand(index->k_bias, norm_bytes, sizeof(float))
                                 && qsa_operand(index->weights, (size_t)index->heads * MODEL_WIDTH * sizeof(uint16_t), sizeof(uint16_t))
                           : qsa_operand(index->q_norm, norm_bytes, sizeof(float))),
          "QSA: index operands outside the core payload");
    struct qsa_state *saved = qsa_states + state;
    const unsigned end = position + T;
    const size_t groups = end / index->group;
    check(saved->end == position && (!saved->index || saved->index == index), "QSA: noncontiguous index state");
    if (!saved->index) {
        saved->keys = kv_reserve(page_bytes(MODEL_CONTEXT / index->group * norm_bytes));
        saved->sum = temporary_workspace(norm_bytes);
        check(saved->sum, "QSA: failed to allocate the incomplete group");
        saved->index = index;
    }
    memory_charge(page_bytes(groups * norm_bytes) - page_bytes(qsa_key_bytes(saved)));
    const unsigned limit = index->budget / index->group;
    const bool select = groups > limit;
    // Until the budget is reached every group is retained. Only the keys will be needed later. A weighted index's
    // queries and head weights follow its keys in the scratch: [T][dim] keys, [T][heads x dim] queries, [T][heads]
    // weights, [T][width] the LayerNorm'ed input.
    const unsigned projected_rows = weighted || !select ? index->dim : (unsigned)rows;
    const size_t extra = weighted && select ? HD + index->heads + MODEL_WIDTH : 0;
    float *qk = scratch_workspace(&projection_scratch, (size_t)T * (projected_rows + extra) * sizeof(float),
                                   (size_t)BLOCK * (MODEL_QSA_MAX_ROWS + (MODEL_QSA_MAX_ROWS + MODEL_WIDTH) * MODEL_QSA_WEIGHTED)
                                       * sizeof(float));
    const struct bf16_job job = {bf16_rows(index->qk) + (size_t)(rows - projected_rows) * MODEL_WIDTH, input, qk, projected_rows};
    // Keep the index projection's accumulation order fixed across prefill and decode.
    const struct kscope outer = kscope_set(K_INDEXER, KBITS_BF16);
    bf16_neon(1, &job, MODEL_WIDTH, T);
    kscope = outer;
    const float *k_norm = vector_f32(index->k_norm);
    for (unsigned t = 0; t < T; ++t) {
        const unsigned p = position + t, g = p / index->group;
        float *key = saved->keys + (size_t)g * index->dim;
        const float *projected_key = qk + (size_t)t * projected_rows + (projected_rows - index->dim);
        if (qsa_pool_key(key, saved->sum, projected_key, index->dim, index->group, p)) {
            if (weighted) qsa_layer_norm(key, index->dim, k_norm, vector_f32(index->k_bias), index->eps);
            else qsa_normalize_rotate(key, index->dim, k_norm, eps, g * index->group);
        }
        if (qsa_trial[state])
            memcpy(qsa_trial[state] + (size_t)t * index->dim, saved->sum, norm_bytes);
    }
    saved->end = end;

    const size_t tiles = ((size_t)MODEL_CONTEXT + QSA_MASK_BITS - 1) / QSA_MASK_BITS;
    const unsigned stride = (end + QSA_MASK_BITS - 1) / QSA_MASK_BITS;
    options->qsa_stride = stride;
    if (!select) return;
    float *queries = qk, *weights = NULL;
    unsigned query_rows = projected_rows;
    if (weighted) {  // queries from the LayerNorm'ed input (a quantized matrix), head weights from the input
        queries = qk + (size_t)T * index->dim, weights = queries + (size_t)T * HD, query_rows = (unsigned)HD;
        float *normed = weights + (size_t)T * index->heads;
        memcpy(normed, input, (size_t)T * input_bytes);
        for (unsigned t = 0; t < T; ++t)
            qsa_layer_norm(normed + (size_t)t * MODEL_WIDTH, MODEL_WIDTH, vector_f32(index->q_norm), vector_f32(index->q_bias), index->eps);
        kscope_set(K_INDEXER, index->q.bits);
        quant_multiply_many(1, &index->q, &queries, &query_rows, normed, MODEL_WIDTH, T, false, INPUT_OTHER);
        const struct bf16_job head = {bf16_rows(index->weights), input, weights, index->heads};
        kscope_set(K_INDEXER, KBITS_BF16);
        bf16_neon(1, &head, MODEL_WIDTH, T);
        kscope = outer;
    }
    uint16_t *mask = scratch_workspace(&mask_scratch, (size_t)T * stride * sizeof(*mask), BLOCK * tiles * sizeof(*mask));
    struct qsa_rank *work = scratch_workspace(&rank_scratch, (size_t)T * limit * sizeof(*work),
                                              (size_t)BLOCK * MODEL_CONTEXT * sizeof(*work));
    qsa_batch = (typeof(qsa_batch)){.index = index, .keys = saved->keys, .q_norm = vector_f32(index->q_norm), .weights = weights,
                                   .qk = queries, .position = position, .rows = query_rows, .stride = stride, .eps = eps,
                                   .mask = mask, .work = work, .groups = (unsigned)groups, .tokens = T};
    kscope_set(K_INDEXER, 0);
    if (qsa_pools(index, end, T)) {
        qsa_batch.scores = scratch_workspace(&score_scratch, T * groups * sizeof(float), (size_t)SPREAD_TOKENS * MODEL_CONTEXT * sizeof(float));
        for (unsigned t = 0; t < T; ++t) qsa_rotate_row(t);
        span_run(qsa_score_span, NULL, (unsigned)groups, 2);
    }
    per_token(qsa_select_row, T);
    kscope = outer;
    options->qsa_mask = mask;
}
