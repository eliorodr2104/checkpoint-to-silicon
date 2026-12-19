// Included by attention.c. Inference rows are contiguous, and the forward-only driver resets at a new request.
#include "qsa.h"

_Static_assert(ATTENTION_TILE == QSA_MASK_BITS, "QSA uses one mask word per attention tile");
#ifndef MODEL_QSA_MAX_ROWS
#define MODEL_QSA_MAX_ROWS (MODEL_Q + MODEL_KV)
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
    for (unsigned j = 0; j < MODEL_GENERAL_ROTARY_PAIRS; ++j) {
        const unsigned k = j + MODEL_GENERAL_ROTARY_PAIRS;
        const float angle = position * model_frequency[j], c = cosf(angle), s = sinf(angle);
        const float a = x[j], b = x[k];
        x[j] = a * c - b * s;
        x[k] = b * c + a * s;
    }
}

static struct {
    const struct qsa_c *index;
    const float *keys, *q_norm;
    float *qk;
    unsigned position, rows, stride;
    float eps;
    uint16_t *mask;
    struct qsa_rank *work;
} qsa_batch;

static void qsa_select_row(const struct phase *p, unsigned t)
{
    (void)p;
    const struct qsa_c *index = qsa_batch.index;
    const unsigned position = qsa_batch.position + t;
    float *query = qsa_batch.qk + (size_t)t * qsa_batch.rows;
    if ((position + 1) / index->group > index->budget / index->group)
        for (unsigned h = 0; h < index->heads; ++h)
            qsa_normalize_rotate(query + (size_t)h * index->dim, index->dim, qsa_batch.q_norm, qsa_batch.eps, position);
    check(qsa_select_groups(query, NULL, qsa_batch.keys, index->heads, index->dim, index->group, index->budget,
                            position + 1, qsa_batch.work + (size_t)t * (index->budget / index->group),
                            qsa_batch.mask + (size_t)t * qsa_batch.stride, dot_f32), "QSA: nonfinite index score");
}

static void qsa_prepare(struct phase *options, const struct qsa_c *index, const float *input, float eps,
                        unsigned state, unsigned position, unsigned T)
{
    static struct scratch projection_scratch, mask_scratch, rank_scratch;
    check(state < MODEL_KV_LAYERS && position <= MODEL_CONTEXT && T && T <= BLOCK && T <= MODEL_CONTEXT - position,
          "QSA: invalid state or context");
    const size_t rows = ((size_t)index->heads + 1) * index->dim;
    check(index->heads && index->dim && !(index->dim % 4) && index->dim / 2 >= MODEL_GENERAL_ROTARY_PAIRS &&
          index->group && index->group <= MODEL_CONTEXT && index->budget >= index->group && rows <= MODEL_QSA_MAX_ROWS,
          "QSA: invalid index geometry");
    const size_t projection_bytes = rows * MODEL_WIDTH * sizeof(uint16_t), norm_bytes = (size_t)index->dim * sizeof(float);
    check(index->qk <= OPERAND_BYTES && projection_bytes <= OPERAND_BYTES - index->qk && !(index->qk % sizeof(uint16_t)) &&
          index->q_norm <= OPERAND_BYTES && norm_bytes <= OPERAND_BYTES - index->q_norm && !(index->q_norm % sizeof(float)) &&
          index->k_norm <= OPERAND_BYTES && norm_bytes <= OPERAND_BYTES - index->k_norm && !(index->k_norm % sizeof(float)),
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
    const unsigned projected_rows = select ? (unsigned)rows : index->dim;
    // Until the budget is reached every group is retained. Only the keys will be needed later.
    const unsigned skip_rows = (unsigned)rows - projected_rows;
    float *qk = scratch_workspace(&projection_scratch, (size_t)T * projected_rows * sizeof(float),
                                   (size_t)BLOCK * MODEL_QSA_MAX_ROWS * sizeof(float));
    const struct bf16_job job = {bf16_rows(index->qk) + (size_t)skip_rows * MODEL_WIDTH, input, qk, projected_rows};
    // Keep the index projection's accumulation order fixed across prefill and decode.
    const struct kscope outer = kscope_set(K_INDEXER, KBITS_BF16);
    bf16_neon(1, &job, MODEL_WIDTH, T);
    kscope = outer;
    const float *k_norm = vector_f32(index->k_norm);
    for (unsigned t = 0; t < T; ++t) {
        const unsigned p = position + t, g = p / index->group;
        float *key = saved->keys + (size_t)g * index->dim;
        const float *projected_key = qk + (size_t)t * projected_rows + (projected_rows - index->dim);
        if (qsa_pool_key(key, saved->sum, projected_key, index->dim, index->group, p))
            qsa_normalize_rotate(key, index->dim, k_norm, eps, g * index->group);
        if (qsa_trial[state])
            memcpy(qsa_trial[state] + (size_t)t * index->dim, saved->sum, norm_bytes);
    }
    saved->end = end;

    const size_t tiles = ((size_t)MODEL_CONTEXT + QSA_MASK_BITS - 1) / QSA_MASK_BITS;
    const unsigned stride = (end + QSA_MASK_BITS - 1) / QSA_MASK_BITS;
    options->qsa_stride = stride;
    if (!select) return;
    uint16_t *mask = scratch_workspace(&mask_scratch, (size_t)T * stride * sizeof(*mask), BLOCK * tiles * sizeof(*mask));
    struct qsa_rank *work = scratch_workspace(&rank_scratch, (size_t)T * limit * sizeof(*work),
                                              (size_t)BLOCK * MODEL_CONTEXT * sizeof(*work));
    qsa_batch = (typeof(qsa_batch)){.index = index, .keys = saved->keys, .q_norm = vector_f32(index->q_norm), .qk = qk,
                                   .position = position, .rows = projected_rows, .stride = stride, .eps = eps, .mask = mask, .work = work};
    kscope_set(K_INDEXER, 0);
    per_token(qsa_select_row, T);
    kscope = outer;
    options->qsa_mask = mask;
}
