// Feed-forward (technology ffn, SwiGLU). Included by native.c, one translation unit.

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
