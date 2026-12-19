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
