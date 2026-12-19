// The sum residual (technology write with residual sum): carry += the op's output, applied by the next norm's per-token
// pass (one pool round for both). Included by native.c.

static inline void step_add_residual(unsigned t)
{
    if (step.add)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i) step.x[t][i] += step.residual[t][i];
}

static void step_norm(const struct phase *p, unsigned t)
{
    (void)p;
    step_add_residual(t);
    if (step.norm != SIZE_MAX) norm_half(step.x[t], step.norm, step.normalized[t]);
}

static void norm_tokens_apply(unsigned T, bool add, size_t norm, void (*weighted)(const struct phase *, unsigned))
{
    step.add = add, step.norm = norm;
    const struct kscope outer = kscope_set(K_NORM, 0);
    per_token(norm == SIZE_MAX ? step_norm : weighted, T);
    kscope = outer;
}

// The residual add of the layer before (none in the first), then the norm (SIZE_MAX: none).
static void norm_tokens(unsigned T, bool add, size_t norm)
{
    norm_tokens_apply(T, add, norm, step_norm);
}

// ---- Block attention residuals (residual scheme block attention, technologies read and write) ----
// The carry is the completed block states B[0..n) and the partial sum h; a read attends with its queries over the
// RMS-normed (eps 1e-6) states and its input, a partial write adds the attention's output to h (at a block boundary,
// layer % block == 0, h joins the states and the partial restarts), a block write makes the next h. Rows of BLOCK
// tokens of the width, from a pool of buffers reused across applications.
typedef float row_t[MODEL_WIDTH];
#define CARRY_SOURCES 8  // sources of any read: block states and the partial sum (stack rows of the width each)
static row_t *spare[64];
static unsigned spares, allocated_row_buffers;
static row_t *take(void)
{
    if (spares) return spare[--spares];
    memory_charge(sizeof(row_t) * BLOCK);
    row_t *b = malloc(sizeof(row_t) * BLOCK);
    check(b != NULL, "buffer allocation failed");
    ++allocated_row_buffers;
    return b;
}
static void give(row_t *b)
{
    check(spares < 64, "too many buffers");
    if (b) spare[spares++] = b;
}

struct carry {
    row_t *h, *B[MODEL_LAYERS + 2], *pre_h, *previous[CARRY_SOURCES];
#ifdef MODEL_STREAMS
    float *streams;  // [tokens][streams][width] (tech/streams.c)
#endif
#if MODEL_HYPER_STREAMS
    float *hyper;  // [tokens][streams][width], independent of the width-only block residual
#if MODEL_PLE_FORMAT
    const unsigned *ids;  // original IDs for the PLE hash in this carry
#endif
#endif
    const row_t *normalized_previous;
    unsigned n, pre_n, previous_count;
};

static struct { const float *const *sources, *const *queries; unsigned n, count; row_t *const *out; } res;

static inline void residual_mix(const row_t *normed, unsigned n, const float *const *queries,
                                unsigned count, unsigned t, row_t *const *out)
{
    float logit[CARRY_SOURCES];
    const float scale = 1.0f / sqrtf((float)MODEL_WIDTH);
    for (unsigned q = 0; q < count; ++q) {
        float peak = -INFINITY, total = 0;
        for (unsigned i = 0; i < n; ++i) peak = fmaxf(peak, logit[i] = dot_f32(queries[q], normed[i], MODEL_WIDTH) * scale);
        for (unsigned i = 0; i < n; ++i) total += logit[i] = expf(logit[i] - peak);
        for (unsigned i = 0; i < n; ++i) logit[i] /= total;
        float *o = out[q][t];
        for (unsigned c = 0; c < MODEL_WIDTH; c += 4) {
            float32x4_t acc = vdupq_n_f32(0);
            for (unsigned i = 0; i < n; ++i) acc = vfmaq_f32(acc, vdupq_n_f32(logit[i]), vld1q_f32(normed[i] + c));
            vst1q_f32(o + c, acc);
        }
    }
}

static void residual_task(const struct phase *p, unsigned t)
{
    (void)p;
    row_t normed[CARRY_SOURCES];
    for (unsigned i = 0; i < res.n; ++i) rms_row(res.sources[i] + (size_t)t * MODEL_WIDTH, MODEL_WIDTH, 1e-6f, NULL, normed[i]);
    residual_mix(normed, res.n, res.queries, res.count, t, res.out);
}

// count query vectors over the same n sources of T rows each: out[q] gets T rows.
static void attention_residual_many(const float *const *sources, unsigned n, const float *const *queries,
                                    unsigned count, unsigned T, row_t *const *out)
{
    const uint64_t mark = detail_start();
    check(n <= CARRY_SOURCES, "too many residual sources");
    res.sources = sources, res.n = n, res.count = count, res.queries = queries, res.out = out;
    const struct kscope outer = kscope_set(K_BLOCK_RESIDUAL, 0);
    per_token(residual_task, T);  // a few tokens on main: a pool round's wake-up costs more than their work
    kscope = outer;
    detail_end(DETAIL_RESIDUAL, mark);
}

static void attention_residual(const float *const *sources, unsigned n, const float *queries, unsigned count, unsigned T,
                               row_t *const *out)
{
    const float *rows[count];
    for (unsigned q = 0; q < count; ++q) rows[q] = queries + (size_t)q * MODEL_WIDTH;
    attention_residual_many(sources, n, rows, count, T, out);
}

// A read: over the block states and in (rows first.. of each, T rows), count queries at offset into out; without
// queries (SIZE_MAX) out[0] is a copy of in.
static void residual_read(const struct carry *s, row_t *in, size_t queries, unsigned count, unsigned first, unsigned T,
                          row_t *const *out)
{
    if (queries == SIZE_MAX) {
        memcpy(out[0], in[first], T * sizeof(row_t));
        return;
    }
    const float *sources[MODEL_LAYERS + 3];
    check(s->n < CARRY_SOURCES, "too many residual sources");
    for (unsigned i = 0; i < s->n; ++i) sources[i] = s->B[i][first];
    sources[s->n] = in[first];
#if MODEL_GPU_HYBRID_RESIDUAL
    if (hybrid_prefill && (hybrid_ops & HYBRID_RESIDUAL) && T > 1 && count && count <= 3) {
        float *result[3] = {out[0][0], count > 1 ? out[1][0] : NULL, count > 2 ? out[2][0] : NULL};
        if (gpu_hybrid_residual(sources, s->n + 1, queries, count, T, result)) {
            ++hybrid_residual_batches;
            return;
        }
    }
#endif
    attention_residual(sources, s->n + 1, vector_f32(queries), count, T, out);
}

// A write of buffer in plus buffer base into buffer out (b: the application's buffers, b[0] the carry's h). partial at
// a block boundary: h joins the states and out = in.
static void residual_write(struct carry *s, row_t **b, unsigned in, unsigned base, unsigned out, bool partial,
                           bool boundary, unsigned T)
{
    if (partial && boundary) {
        s->B[s->n++] = b[0], b[0] = NULL;
        if (!b[out]) b[out] = take();
        memcpy(b[out], b[in], T * sizeof(row_t));
        return;
    }
    if (!b[out]) b[out] = take();
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; i += 4)
            vst1q_f32(b[out][t] + i, vaddq_f32(vld1q_f32(b[in][t] + i), vld1q_f32(b[base][t] + i)));
}
