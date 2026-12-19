// Embedding and readout (technologies embed and unembed): a token's row from the quantized codes; the output norm and
// the head. Included by native.c.

// The embedding row of a token: the codes, then R q (the rows are stored rotated).
static void embed(unsigned id, float *x)
{
    quant_lookup(embedding, MODEL_EMBED_PERMUTED ? row_of(id) : id, x, MODEL_WIDTH);
}

// The per-token start of a block: the token's row, and the rotary angles of its position that the attention reads.
static void step_embed(const struct phase *p, unsigned t)
{
    if (p) embed(step.ids[t], step.x[t]);  // a pool task runs on several threads: only main's rows are counted
    else {
        const uint64_t at = kernel_begin();
        const struct kscope outer = kscope_set(K_EMBED, embedding.bits);
        embed(step.ids[t], step.x[t]);
        kernel_end(at, (double)quant_row_bytes(embedding.bits, MODEL_WIDTH), 0);  // before the scope ends: it names the class
        kscope = outer;
    }
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 2; ++j) {
        float angle = (step.position + t) * step.frequency[j];
        step.cosine[t][j] = cosf(angle) * rope_gain;  // 1 below YaRN's crossing: the same bits
        step.sine[t][j] = sinf(angle) * rope_gain;
    }
}

// Output norm and readout of T <= BLOCK hidden states: T rows of MODEL_READOUT logits.
enum { READOUT_CHUNK = 64 };
static void readout_capped(float (*x)[MODEL_WIDTH], unsigned T, float *logits, float cap);

static void readout_rows(float (*x)[MODEL_WIDTH], unsigned T, float *logits)
{
    static float normalized[BLOCK][MODEL_WIDTH];
    unsigned vocab = MODEL_READOUT;
    for (unsigned t = 0; t < T; ++t) norm_half(x[t], output_norm, normalized[t]);
    if (vocab % (head.bits & WEIGHT_TABLE ? TABLE_PANEL : 4)) readout_capped(normalized, T, logits, 0);
    else quant_multiply_many(1, &head, &logits, &vocab, normalized[0], MODEL_WIDTH, T, false, INPUT_READOUT);
}

static void cap_readout_row(const float *src, float *dst, unsigned cols, float cap)
{
    for (unsigned v = 0; v < cols; ++v) dst[v] = tanhf(src[v] / cap) * cap;
}

static void cap_readout_task(const struct phase *p, unsigned unit)
{
    const unsigned t = unit / p->chunks, part = unit % p->chunks;
    const unsigned first = (size_t)part * p->cols / p->chunks, end = (size_t)(part + 1) * p->cols / p->chunks;
    cap_readout_row(p->x + (size_t)t * p->unit + first, p->y[0] + (size_t)t * p->cols + first, end - first, p->logit_cap);
}

static void finish_readout(const float *src, unsigned stride, float *dst, unsigned cols, unsigned tokens, float cap)
{
    if (cap && (size_t)tokens * cols >= 32768 && workers) {
        const unsigned chunks = (workers + tokens) / tokens;  // split a wide row when there are fewer tokens than threads
        struct phase *p = next_phase();
        *p = (struct phase){.x = src, .unit = stride, .y = {dst}, .cols = cols, .chunks = chunks, .logit_cap = cap,
                            .first = {tokens * chunks}, .task = cap_readout_task};
        const struct kscope outer = kscope_set(K_LM_HEAD, head.bits);
        run_pool(p);
        kscope = outer;
    } else if (cap || src != dst) {
        for (unsigned t = 0; t < tokens; ++t) {
            if (cap) cap_readout_row(src, dst, cols, cap);
            else memcpy(dst, src, (size_t)cols * sizeof(*dst));
            src += stride;
            dst += cols;
        }
    }
}

// The readout of T normed rows (the general driver's epilogue: its norm is an op before it), with a logit softcap
// tanh(x / cap) cap (0: none). The head's rows in whole tiles: a readout that is not a multiple of 4 goes through a
// padded buffer in chunks (then best_token scans the logits).
static void readout_capped(float (*x)[MODEL_WIDTH], unsigned T, float *logits, float cap)
{
#if COMPACT_HEAD_AVAILABLE
    const bool greedy = compact_head.greedy && !compact_head.k && !cap && T <= TILE_TOKENS;
    if (greedy) {
        compact_head.k = 1;
        compact_head.rows = MODEL_READOUT;
        compact_head.tiles = NULL;
    }
#endif
    const unsigned tile = head.bits & WEIGHT_TABLE ? TABLE_PANEL : 4, ROWS = (MODEL_READOUT + tile - 1) / tile * tile;
    static struct scratch padded;
    float *rows = NULL;
    if (ROWS != MODEL_READOUT)
        rows = scratch_workspace(&padded, sizeof(float) * (T < READOUT_CHUNK ? T : READOUT_CHUNK) * ROWS,
                                 sizeof(float) * READOUT_CHUNK * ROWS);
    unsigned count = ROWS;
    for (unsigned t0 = 0; t0 < T; t0 += READOUT_CHUNK) {
        const unsigned n = T - t0 < READOUT_CHUNK ? T - t0 : READOUT_CHUNK;
        float *y = ROWS == MODEL_READOUT ? logits + (size_t)t0 * MODEL_READOUT : rows;
        quant_multiply_many(1, &head, &y, &count, x[t0], MODEL_WIDTH, n, false, INPUT_READOUT);
        finish_readout(y, ROWS, logits + (size_t)t0 * MODEL_READOUT, MODEL_READOUT, n, cap);
    }
    if (ROWS != MODEL_READOUT) argmax.logits = NULL;
#if COMPACT_HEAD_AVAILABLE
    if (greedy) compact_head.k = 0;
#endif
}
