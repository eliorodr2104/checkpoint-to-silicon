// Fixed-weight control for comparing straight-line block calls with instruction dispatch.
static __attribute__((noinline)) void interpret_block(struct carry *s, const struct run_entry *r, struct compiled_model *model,
                                                       unsigned T, unsigned position, const struct block_op *op, unsigned count,
                                                       const unsigned char *weights)
{
    row_t *b[PROGRAM_BUFFERS] = {s->h};
    row_t *scratch[PROGRAM_BUFFERS];
    unsigned slots = 0;
#if MODEL_HAS_WORKSPACE_PLAN
    if (count && workspace_plan_selected()) slots = op->scratch;
#endif
    for (unsigned j = 0; j < slots; ++j) scratch[j] = take();
    float *conv = conv_state + r->conv * CONV_RING;
    for (unsigned i = 0; i < count; ++i, ++op) {
        const unsigned char *w = weights + op->field[0];
        const unsigned char *in = op->in, *out = op->out;
        const bool swap = op->code == BC_CONV && in[0] == out[0];
        if (!swap) {
            if (slots) {
                for (unsigned j = 0; j < 3; ++j)
                    if (op->slot[j]) b[out[j]] = scratch[op->slot[j] - 1];
            } else if (op->code != BC_WRITE) {
                for (unsigned j = 0; j < 3; ++j)
                    if (out[j] && !b[out[j]]) b[out[j]] = take();
            }
        }
        switch (op->code) {
        case BC_READ:
            residual_read(s, b[in[0]], *(const size_t *)w, op->arg, 0, T, (row_t *const[]){b[out[0]], b[out[1]], b[out[2]]});
            break;
        case BC_NORM: PROGRAM_NORM(b[in[0]], *(const size_t *)w, op->eps, T, b[out[0]]); break;
        case BC_CONV: {
            row_t *y = b[out[0]];
            if (swap) y = slots ? scratch[op->slot[0] - 1] : take();
            conv_rows(b[in[0]], conv + op->ring * CONV_RING, *(const size_t *)w, op->arg, T, position, y);
            if (swap) {
                if (!slots) give(b[in[0]]);
                b[out[0]] = y;
            }
            break;
        }
        case BC_MESSAGE:
            message_gate(s, (const struct message_w *)w, op->arg, op->eps, b[in[0]], T, b[out[0]]);
            break;
        case BC_TRIPLET:
            message_gate_triplet(s, (const struct message_w *const[]){(const struct message_w *)w,
                                 (const struct message_w *)(weights + op->field[1]), (const struct message_w *)(weights + op->field[2])},
                                 op->arg, op->eps, (row_t *const[]){b[in[0]], b[in[1]], b[in[2]]}, T,
                                 (row_t *const[]){b[out[0]], b[out[1]], b[out[2]]});
            break;
        case BC_WRITE: residual_write(s, b, in[0], in[1], out[0], op->partial, r->layer % op->arg == 0, T); break;
        case BC_ATTENTION: {
            const struct attention_c *a = op->params;
            float *key = a->taps ? conv + op->ring * CONV_RING : NULL;
            float *value = key ? key + (size_t)a->kv_heads * a->head_width * CONV_RING : NULL;
            attention_block(a, (const struct attention_w *)w, model, r->state, key, value, b[in[0]], b[in[1]], b[in[2]],
                            T, position, b[out[0]], r->plan + op->plan);
            break;
        }
#ifdef MODEL_EXPERTS
        case BC_MOE:
            moe_block(op->params, (const struct moe_w *)w, r->next, r->next_layer, r->layer, b[in[0]], T, b[out[0]],
                      moe_hidden, moe_up, r->plan + op->plan);
            break;
#endif
        default: check(false, "unknown block program instruction");
        }
    }
    s->h = b[0];
    if (slots)
        for (unsigned j = 0; j < slots; ++j) give(scratch[j]);
    else
        for (unsigned j = 1; j < PROGRAM_BUFFERS; ++j) give(b[j]);
}
