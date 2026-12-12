// The loop (technology message and the run list's controls): a pass restarts the carry from where the loop began, and
// gated messages from the previous pass's block states mix into its inputs. Included by native.c, after residual.c.

static const row_t *cache_message_sources(const struct carry *s, unsigned T)
{
    if (T != 1) return NULL;
    static int enabled = -1;
    if (enabled < 0) enabled = setting("CACHE_MESSAGE_SOURCES", 0, 1);
    if (!enabled) return NULL;

    static row_t *normed;
    if (!normed) {
        const size_t bytes = CARRY_SOURCES * sizeof(row_t), charge = page_bytes(bytes);
        if (memory.bounded && memory_room() < charge) return NULL;
        normed = malloc(bytes);
        if (!normed) return NULL;
        memory_charge(charge);
    }
    const uint64_t mark = detail_start();
    for (unsigned i = 0; i < s->previous_count; ++i)
        rms_row(s->previous[i][0], MODEL_WIDTH, 1e-6f, NULL, normed[i]);
    detail_end(DETAIL_RESIDUAL, mark);
    return normed;
}

// The control before an application: save the carry entering the loop, or restart from it with the previous pass's
// block states after its first (that one is pre_h, the same in every pass) and its output as message sources.
static void carry_control(struct carry *s, unsigned control, unsigned T)
{
    if (control & 1) {  // CONTROL_SAVE
        s->pre_h = take(), s->pre_n = s->n;
        memcpy(s->pre_h, s->h, T * sizeof(row_t));
    }
    if (!(control & 2)) return;  // CONTROL_RESTART
    for (unsigned i = 0; i < s->previous_count; ++i) give(s->previous[i]);
    s->previous_count = s->n - s->pre_n;
    check(s->previous_count <= CARRY_SOURCES, "loop: message sources");
    for (unsigned i = 0; i + 1 < s->previous_count; ++i) s->previous[i] = s->B[s->pre_n + 1 + i];
    s->previous[s->previous_count - 1] = s->h;
    give(s->B[s->pre_n]);
    s->h = take(), s->n = s->pre_n;
    memcpy(s->h, s->pre_h, T * sizeof(row_t));
    // The snapshots in previous[] are read-only until the next restart. A new block_run starts with a clear carry,
    // including after prompt rewind. The scratch can persist across calls, while its readable contents cannot.
    s->normalized_previous = cache_message_sources(s, T);
}

static void carry_free(struct carry *s)
{
    for (unsigned i = 0; i < s->n; ++i) give(s->B[i]);
    for (unsigned i = 0; i < s->previous_count; ++i) give(s->previous[i]);
    give(s->h), give(s->pre_h);
}

static float message_inputs[BLOCK][2 * MODEL_WIDTH], message_forget[BLOCK][MODEL_WIDTH], message_gain[BLOCK][MODEL_WIDTH];
static float *message_down;

static void message_reserve(unsigned rank)
{
    if (!message_down) {
        memory_charge(sizeof(float) * BLOCK * MODEL_WIDTH);  // rank <= width
        message_down = malloc(sizeof(float) * BLOCK * MODEL_WIDTH);
    }
    check(message_down && rank <= MODEL_WIDTH && rank % 8 == 0, "message gate: rank");
}

static void message_blend(const float *h, const float *message, const float *forget, const float *gain, float *out,
                          unsigned rows)
{
    for (unsigned i = 0; i < rows; i += 4) {
        float f[4], g[4];
        for (unsigned j = 0; j < 4; ++j) {
            f[j] = tanhf(forget[i + j]);
            g[j] = tanhf(gain[i + j]);
        }
        const float32x4_t stay = vmulq_f32(vsubq_f32(vdupq_n_f32(1), vld1q_f32(f)), vld1q_f32(h + i));
        const float32x4_t add = vmulq_f32(vld1q_f32(g), vld1q_f32(message + i));
        vst1q_f32(out + i, vaddq_f32(stay, add));
    }
}

struct message_gate_job {
    const uint16_t *forget, *gain;
    const float *latent, *hidden, *message;
    float *out;
};
enum { MESSAGE_ROWS = 16, MESSAGE_UNITS = (MODEL_WIDTH + MESSAGE_ROWS - 1) / MESSAGE_ROWS };
static struct { const struct message_gate_job *job; unsigned rank; } message_decode;

static inline void message_decode_rows(const struct message_gate_job *job, unsigned rank, unsigned begin)
{
    const unsigned rows = MODEL_WIDTH - begin < MESSAGE_ROWS ? MODEL_WIDTH - begin : MESSAGE_ROWS;
    float forget[MESSAGE_ROWS], gain[MESSAGE_ROWS];
    dot_bf16_rows(job->forget + (size_t)begin * rank, job->latent, rank, rows, forget);
    dot_bf16_rows(job->gain + (size_t)begin * rank, job->latent, rank, rows, gain);
    message_blend(job->hidden + begin, job->message + begin, forget, gain, job->out + begin, rows);
}

static void message_decode_task(const struct phase *p, unsigned u)
{
    (void)p;
    message_decode_rows(message_decode.job + u / MESSAGE_UNITS, message_decode.rank, (u % MESSAGE_UNITS) * MESSAGE_ROWS);
}

static bool message_rows_overlap(const float *a, const float *b)
{
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return (x < y ? y - x : x - y) < sizeof(row_t);
}

static bool message_pool_gates(unsigned count, unsigned rank)
{
    if ((size_t)2 * count * MODEL_WIDTH * rank <= BF16_MAIN || !workers || rank > MODEL_WIDTH || rank % 8 || MODEL_WIDTH % 4)
        return false;
#if SME_PREFILL
    if (use_sme && sme_tokens <= 1) return false;
#endif
    // Both down and gate projections have the same weight count. The down call has already opened the pool here.
    static int fuse = -1;
    if (fuse < 0) fuse = setting("FUSE_MESSAGE", 0, 1);
    return fuse != 0;
}

static bool message_outputs_disjoint(const struct message_gate_job *jobs, unsigned count)
{
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j < count; ++j) {
            const float *out = jobs[i].out, *h = jobs[j].hidden, *m = jobs[j].message;
            if ((i != j && message_rows_overlap(out, jobs[j].out))
                || ((i != j || out != h) && message_rows_overlap(out, h))
                || ((i != j || out != m) && message_rows_overlap(out, m)))
                return false;
        }
    return true;
}

static bool message_gates_neon(const struct message_gate_job *jobs, unsigned count, unsigned rank)
{
    if (!message_outputs_disjoint(jobs, count)) return false;
    // Both gates still use the same dot products and rows per unit. Their paired unit also owns those output rows,
    // including an exactly in-place blend. The BF16 work alone decides whether to use the pool.
    message_decode = (typeof(message_decode)){jobs, rank};
    bf16_neon_units(message_decode_task, count * MESSAGE_UNITS, (size_t)2 * count * MODEL_WIDTH * rank, 1);
    return true;
}

static struct { const struct bf16_job *down; const struct message_gate_job *gate; unsigned rank; } message_chain;

static void message_chain_task(const struct phase *p, unsigned u)
{
    (void)p;
    const struct bf16_job *down = message_chain.down + u;
    const unsigned rank = message_chain.rank;
    // The unit owns one controller's latent and output. It does all its dependent work before returning.
    dot_bf16_rows(down->weight, down->input, 2 * MODEL_WIDTH, rank, down->output);
    for (unsigned begin = 0; begin < MODEL_WIDTH; begin += MESSAGE_ROWS)
        message_decode_rows(message_chain.gate + u, rank, begin);
}

static void message_triplet_neon(const struct bf16_job down[3], const struct message_gate_job gates[3], unsigned rank, bool chain)
{
    const size_t phase_elements = (size_t)6 * MODEL_WIDTH * rank;
    if (chain && workers && phase_elements > BF16_MAIN && MODEL_WIDTH % 4 == 0 && message_outputs_disjoint(gates, 3)) {
        message_chain = (typeof(message_chain)){down, gates, rank};
        bf16_neon_units(message_chain_task, 3, 2 * phase_elements, 1);
        return;
    }

    bf16_neon(3, down, 2 * MODEL_WIDTH, 1);
    if (message_pool_gates(3, rank) && message_gates_neon(gates, 3, rank)) return;
    struct bf16_job projections[6];
    for (unsigned i = 0; i < 3; ++i) {
        projections[2 * i] = (struct bf16_job){gates[i].forget, gates[i].latent, message_forget[i], MODEL_WIDTH};
        projections[2 * i + 1] = (struct bf16_job){gates[i].gain, gates[i].latent, message_gain[i], MODEL_WIDTH};
    }
    bf16_neon(6, projections, rank, 1);
    const uint64_t mark = detail_start();
    for (unsigned i = 0; i < 3; ++i)
        message_blend(gates[i].hidden, gates[i].message, message_forget[i], message_gain[i], gates[i].out, MODEL_WIDTH);
    detail_end(DETAIL_MESSAGE, mark);
}

#if MODEL_GPU_HYBRID_MESSAGE
static bool message_metal(const struct carry *s, const struct gpu_message *message, unsigned count, unsigned rank, float eps, unsigned T)
{
    const float *previous[CARRY_SOURCES];
    for (unsigned i = 0; i < s->previous_count; ++i) previous[i] = s->previous[i][0];
    if (!gpu_hybrid_messages(previous, s->previous_count, message, count, rank, eps, T)) return false;
    hybrid_message_batches += count;
    return true;
}
#endif

static void message_read(const struct carry *s, const float *const *queries, unsigned count, unsigned T, row_t *const *out)
{
    if (T == 1 && s->normalized_previous) {
        const uint64_t mark = detail_start();
        residual_mix(s->normalized_previous, s->previous_count, queries, count, 0, out);
        detail_end(DETAIL_RESIDUAL, mark);
        return;
    }
    const float *previous[CARRY_SOURCES];
    for (unsigned i = 0; i < s->previous_count; ++i) previous[i] = s->previous[i][0];
    attention_residual_many(previous, s->previous_count, queries, count, T, out);
}

// A message gate: m = the read of the previous pass's sources with the query, g = down [rms(h), rms(m)],
// out = (1 - tanh(forget g)) h + tanh(gain g) m.
static void message_gate(const struct carry *s, const struct message_w *w, unsigned rank, float eps, row_t *h, unsigned T,
                         row_t *out)
{
#if MODEL_GPU_HYBRID_MESSAGE
    if (hybrid_prefill && (hybrid_ops & HYBRID_MESSAGE_FULL) && T > 1 && rank % 8 == 0) {
        const struct gpu_message message = {w->query, w->down, w->forget, w->gain, h[0], out[0]};
        if (message_metal(s, &message, 1, rank, eps, T)) return;
    }
#endif
    message_reserve(rank);
    row_t *message = take();
    const float *query = vector_f32(w->query);
    message_read(s, &query, 1, T, &message);
    for (unsigned t = 0; t < T; ++t) {
        rms_row(h[t], MODEL_WIDTH, eps, NULL, message_inputs[t]);
        rms_row(message[t], MODEL_WIDTH, eps, NULL, message_inputs[t] + MODEL_WIDTH);
    }
    bool projected = false;
#if MODEL_GPU_HYBRID_MESSAGE
    if (hybrid_prefill && (hybrid_ops & HYBRID_MESSAGE) && T > 1) {
        projected = gpu_hybrid_message_linear(message_inputs[0], w->down, w->forget, w->gain, rank, T, bf16_uses_sme(T),
                                               message_forget[0], message_gain[0]);
        if (projected) ++hybrid_message_batches;
    }
#endif
    const struct kscope outer = kscope_set(K_LOOP_MESSAGE, KBITS_BF16);
    if (!projected) {
        bf16_multiply(1, &w->down, &rank, &message_down, message_inputs[0], 2 * MODEL_WIDTH, T);
        if (T == 1 && message_pool_gates(1, rank)) {
            const struct message_gate_job job = {bf16_rows(w->forget), bf16_rows(w->gain), message_down, h[0], message[0], out[0]};
            if (message_gates_neon(&job, 1, rank)) {
                kscope = outer;
                give(message);
                return;
            }
        }
        const unsigned width = MODEL_WIDTH, rows[2] = {width, width};
        float *gates[2] = {message_forget[0], message_gain[0]};
        const size_t offsets[2] = {w->forget, w->gain};
        bf16_multiply(2, offsets, rows, gates, message_down, rank, T);
    }
    kscope = outer;
    const uint64_t mark = detail_start();
    for (unsigned t = 0; t < T; ++t)
        message_blend(h[t], message[t], message_forget[t], message_gain[t], out[t], MODEL_WIDTH);
    give(message);
    detail_end(DETAIL_MESSAGE, mark);
}

// Three independent controllers on one decode token. They read the same previous-pass states in one pass.
static void message_gate_triplet(const struct carry *s, const struct message_w *const w[3], unsigned rank, float eps,
                                 row_t *const h[3], unsigned T, row_t *const out[3])
{
#if MODEL_GPU_HYBRID_MESSAGE
    if (hybrid_prefill && (hybrid_ops & HYBRID_MESSAGE_FULL) && T > 1 && rank % 8 == 0) {
        struct gpu_message messages[3];
        for (unsigned i = 0; i < 3; ++i)
            messages[i] = (struct gpu_message){w[i]->query, w[i]->down, w[i]->forget, w[i]->gain, h[i][0], out[i][0]};
        if (message_metal(s, messages, 3, rank, eps, T)) return;
    }
#endif
    bool group = T == 1;
#if SME_PREFILL
    group &= !use_sme || T < sme_tokens;
#endif
    if (!group) {
        for (unsigned i = 0; i < 3; ++i) message_gate(s, w[i], rank, eps, h[i], T, out[i]);
        return;
    }

    message_reserve(rank);
    const float *queries[3];
    row_t message[3];
    row_t *destinations[3] = {message, message + 1, message + 2};
    for (unsigned i = 0; i < 3; ++i) queries[i] = vector_f32(w[i]->query);
    message_read(s, queries, 3, 1, destinations);

    struct bf16_job down[3];
    struct message_gate_job gates[3];
    for (unsigned i = 0; i < 3; ++i) {
        rms_row(h[i][0], MODEL_WIDTH, eps, NULL, message_inputs[i]);
        rms_row(message[i], MODEL_WIDTH, eps, NULL, message_inputs[i] + MODEL_WIDTH);
        float *latent = message_down + (size_t)i * rank;
        down[i] = (struct bf16_job){bf16_rows(w[i]->down), message_inputs[i], latent, rank};
        gates[i] = (struct message_gate_job){bf16_rows(w[i]->forget), bf16_rows(w[i]->gain), latent, h[i][0], message[i], out[i][0]};
    }
    static int chain = -1;
    if (chain < 0) chain = setting("MESSAGE_CHAIN", 0, 1);
    const struct kscope outer = kscope_set(K_LOOP_MESSAGE, KBITS_BF16);
    message_triplet_neon(down, gates, rank, chain);
    kscope = outer;
}
