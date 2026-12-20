// Feed-forward (technology ffn): SwiGLU, or the clamped squared ReLU without a gate. Included by native.c, one translation
// unit.

// An FFN instance's constants (forward.h: one static const per op).
struct ffn_c { unsigned hidden; };

// One FFN op over the block, step.normalized in, step.residual out: gate and up in one pool phase whose units apply
// SiLU(gate) up and prepare down's input, then down. plan: the op's gate/up entry in model_plan (down is the next).
static void ffn_layer(const struct ffn_c *c, const struct ffn_w *w, unsigned T, unsigned plan)
{
    unsigned width = MODEL_WIDTH, inner = c->hidden;
    float *out = step.residual[0];
    struct weight gate_up[2] = {w->gate, w->up};
    float *gate_up_out[2] = {step.hidden[0], step.up[0]};
    unsigned gate_up_rows[2] = {inner, inner};
    upcoming = pool_after(plan, T);
    quant_multiply_many(2, gate_up, gate_up_out, gate_up_rows, step.normalized[0], MODEL_WIDTH, T, true, INPUT_GATE_UP);
    upcoming = pool_after(plan + 1, T);
    quant_multiply_many(1, &w->down, &out, &width, step.hidden[0], inner, T, false, INPUT_DOWN);
#ifdef MODEL_DENSE_PAGE_SELECTION
    if (attention_page_prefetch.pending) attention_prefetch_pending(attention_prefetch_line);
#endif
}

#ifdef MODEL_FFN_HIDDEN
// The general driver's FFN op on x into out: down(relu2(up x)), relu2(z) = (clamp max(tanh(z / clamp), 0))^2 as
// src/reference/tech_ffn.c computes it, or down(SiLU(gate x) up x). plan: its up (and gate) entry, down the next.
struct ffn_op_c { unsigned hidden; bool relu2; float clamp; };

static void ffn_op(const struct ffn_op_c *c, const struct ffn_w *w, row_t *x, unsigned T, row_t *out, unsigned plan)
{
    static struct scratch workspace;
    unsigned F = c->hidden, width = MODEL_WIDTH;
    float *hidden = scratch_workspace(&workspace, 2 * (size_t)T * F * sizeof(float),
                                      2 * (size_t)BLOCK * MODEL_FFN_HIDDEN * sizeof(float));
    float *up = hidden + (size_t)T * F, *y = out[0];
    upcoming = pool_after(plan, T);
    if (c->relu2) {
        quant_multiply_many(1, &w->up, &hidden, &F, x[0], MODEL_WIDTH, T, false, INPUT_GATE_UP);
        for (size_t i = 0; i < (size_t)T * F; ++i) {
            const float r = c->clamp * fmaxf(tanhf(hidden[i] / c->clamp), 0);
            hidden[i] = r * r;
        }
    } else {
        const struct weight gate_up[2] = {w->gate, w->up};
        float *const outputs[2] = {hidden, up};
        const unsigned rows[2] = {F, F};
        quant_multiply_many(2, gate_up, outputs, rows, x[0], MODEL_WIDTH, T, true, INPUT_GATE_UP);
    }
    upcoming = pool_after(plan + 1, T);
    quant_multiply_many(1, &w->down, &y, &width, hidden, F, T, false, INPUT_DOWN);
}
#endif

#ifdef MODEL_MOE_LATENT
// A gate-free MoE op (technology moe; src/reference/tech_moe.c moe_two_matrix): the router on z (the op's second input),
// the experts (tech/moe.c) on z's latent reduction (none: z itself), their weighted sum RMS-normed and expanded, plus the
// shared expert (ffn_op, relu2) on x: out = expand(norm(sum)) + shared(x). Every input is read before out is written, so
// out may be either input. plan: the experts' entry (the latent and shared products' prefetch hints count from it).
static void moe_latent(const struct moe_c *c, const struct moe_w *w, const struct latent_moe_w *l, const struct moe_w *next,
                       unsigned next_layer, unsigned layer, row_t *x, row_t *z, unsigned T, row_t *out,
                       float (*hidden)[MODEL_HIDDEN], float (*up)[MODEL_HIDDEN], unsigned plan)
{
    typedef float latent_t[MODEL_EXPERT_WIDTH];
    static struct scratch workspace;
    latent_t *in = scratch_workspace(&workspace, 2 * (size_t)T * sizeof(latent_t) + (size_t)T * sizeof(row_t),
                                     2 * (size_t)BLOCK * sizeof(latent_t) + BLOCK * sizeof(row_t));
    latent_t *sum = in + T;
    row_t *shared = (row_t *)(sum + T);
    unsigned latent = MODEL_EXPERT_WIDTH, width = MODEL_WIDTH;
    if (l->down.bits) quant_multiply_many(1, &l->down, (float *const[]){in[0]}, &latent, z[0], MODEL_WIDTH, T, false, INPUT_OTHER);
    const bool round = fp8_inputs && c->round_inputs;
    if (round && !l->down.bits) memcpy(in, z, (size_t)T * sizeof(latent_t));  // the router reads z unrounded
    // The experts' input as their products read it: every expert path (grouped, SME, MX4) reads this one copy.
    if (round) e4m3_blocks(in[0], (size_t)T * MODEL_EXPERT_WIDTH);
    moe_experts(c, w, next, next_layer, layer, z, l->down.bits || round ? in : (latent_t *)z, T, sum, hidden, up, plan);
#ifdef MODEL_FFN_HIDDEN
    if (c->shared_hidden) ffn_op(&(struct ffn_op_c){c->shared_hidden, true, c->clamp}, &l->shared, x, T, shared, plan);
#endif
    if (l->down.bits) {
        const float *weight = l->norm == SIZE_MAX ? NULL : vector_f32(l->norm);
        for (unsigned t = 0; t < T; ++t) rms_row(sum[t], MODEL_EXPERT_WIDTH, c->eps, weight, sum[t]);
        quant_multiply_many(1, &l->up, (float *const[]){out[0]}, &width, sum[0], MODEL_EXPERT_WIDTH, T, false, INPUT_OTHER);
    } else memcpy(out, sum, (size_t)T * sizeof(row_t));
    for (unsigned t = 0; c->shared_hidden && t < T; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i) out[t][i] += shared[t][i];
}
#endif
