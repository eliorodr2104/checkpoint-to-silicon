// Generated DeltaNet op. Each application has a single forward-only FP32 state and its own convolution history.
#include "deltanet.c"

struct delta_state {
    float *storage;
    size_t bytes;
    unsigned end;
};
static struct delta_state delta_state[MODEL_DELTANET_STATES];
static unsigned delta_direct_tokens = 1;
static struct {
    struct deltanet_p shape;
    float *rows;
} delta_trial[MODEL_DELTANET_STATES];

static void delta_project(unsigned count, const struct weight *weight, const unsigned *rows, float *const *y,
                          const float *input, unsigned columns, unsigned T, unsigned plan)
{
    struct weight quant[6];
    struct bf16_job bf16[6];
    unsigned nquant = 0, nb = 0, quant_rows[6];
    float *quant_out[6];
    for (unsigned i = 0; i < count; ++i) {
        if (weight[i].bits) {
            quant[nquant] = weight[i], quant_rows[nquant] = rows[i], quant_out[nquant++] = y[i];
        } else {
            bf16[nb++] = (struct bf16_job){bf16_rows(weight[i].offset), input, y[i], rows[i]};
        }
    }
    if (nquant) {
        upcoming = pool_after(plan, T);
        quant_multiply_many(nquant, quant, quant_out, quant_rows, input, columns, T, false, INPUT_OTHER);
    }
    if (nb) {
        const struct kscope outer = kscope_set(K_LINEAR_PROJ, KBITS_BF16);
        bf16_neon(nb, bf16, columns, T);
        kscope = outer;
    }
}

static struct {
    const struct deltanet_p *config;
    const float *qkv, *g, *beta;
    float *state, *mixed, *scratch;
    size_t scratch_stride;
    unsigned T, shards;
    bool direct;
} delta_scan;

// The prefill passes around the scan, in the pool (span_run) over channel groups (convolution) or tokens; each
// is bit for bit one call over everything.
#define DELTA_SPAN_TOKENS 16
struct delta_pass {
    const struct deltanet_p *p;
    const float *weight, *a_log, *dt_bias, *z, *in;
    float *ring, *qkv, *a, *b, *mixed, *out;
    unsigned position, T;
};

static void delta_conv_span(void *context, unsigned first, unsigned last)
{
    const struct delta_pass *c = context;
    deltanet_conv_channels(c->p, c->weight, c->ring, c->position, c->in, c->T, c->out, 4 * first, 4 * last);
}

static void delta_inputs_span(void *context, unsigned first, unsigned last)
{
    const struct delta_pass *c = context;
    const size_t C = deltanet_width(c->p), H = c->p->v_heads;  // multiple updates: one row per update (delta_updates)
    deltanet_inputs(c->p, c->a_log, c->dt_bias, c->qkv + first * C, c->a + first * H, c->b + first * H, last - first,
                    c->a + first * H, c->b + first * H);
}

static void delta_norm_span(void *context, unsigned first, unsigned last)
{
    const struct delta_pass *c = context;
    const size_t V = (size_t)c->p->v_heads * c->p->dv;
    deltanet_gated_norm(c->p, c->weight, c->mixed + first * V, c->z + first * V, last - first, c->mixed + first * V);
}

static void delta_heads(const struct phase *phase, unsigned unit)
{
    (void)phase;
    const struct deltanet_p *p = delta_scan.config;
    const unsigned h0 = (unsigned)((size_t)unit * p->v_heads / delta_scan.shards);
    const unsigned h1 = (unsigned)((size_t)(unit + 1) * p->v_heads / delta_scan.shards);
    if (delta_scan.direct) {
        const unsigned C = deltanet_width(p), H = p->v_heads, V = H * p->dv;
        for (unsigned t = 0; t < delta_scan.T; ++t)
            deltanet_step(p, delta_scan.state, delta_scan.qkv + (size_t)t * C,
                          delta_scan.g + (size_t)t * H, delta_scan.beta + (size_t)t * H,
                          delta_scan.mixed + (size_t)t * V, h0, h1);
    } else {
        deltanet_chunk(p, delta_scan.state, delta_scan.qkv, delta_scan.g, delta_scan.beta, delta_scan.T,
                       delta_scan.mixed, h0, h1, delta_scan.scratch + (size_t)pool_index * delta_scan.scratch_stride);
    }
}

// Reapply only the causal recurrence and ring writes, without another pass over model weights.
static void delta_commit_rows(unsigned visit, unsigned position, unsigned T, unsigned kept)
{
    const struct deltanet_p *p = &delta_trial[visit].shape;
    struct delta_state *state = delta_state + visit;
    const size_t C = deltanet_width(p), H = p->v_heads, V = H * p->dv;
    float *raw = delta_trial[visit].rows, *qkv = raw + T * C, *g = qkv + T * C;
    float *ring = state->storage + V * p->dk;
    for (unsigned t = 0; t < kept; ++t)
        memcpy(ring + ((position + t) % p->ring) * C, raw + t * C, C * sizeof(float));
    const unsigned shards = workers + 1 < H ? workers + 1 : (unsigned)H;
    delta_scan = (typeof(delta_scan)){p, qkv, g, g + T * H, state->storage, raw, NULL, 0, kept, shards, true};
    if (shards == 1) delta_heads(NULL, 0);
    else tasks(delta_heads, shards);
    state->end = position + kept;
}

// Floats per token of delta_block's workspace: the projected and convolved channels, z, the output, a, b; with updates
// also the expanded rows, their g, beta and outputs.
static size_t delta_row_floats(const struct deltanet_p *p)
{
    const size_t C = deltanet_width(p), Cin = deltanet_conv_width(p), V = (size_t)p->v_heads * p->dv, H = p->v_heads;
    const size_t U = p->updates > 1 ? p->updates : 1;
    return 2 * (Cin + V) + H + H * U + (U > 1 ? U * (C + 2 * H + V) : 0);
}

// Multiple updates as consecutive rows: token t's update u is row t U + u, q | k_u | v_u (k and v [head][update][dim]),
// its a the token's (g, set to 0 after deltanet_inputs for u > 0: no decay) and its b b[t][head][u].
static void delta_updates(const struct deltanet_p *p, const float *qkv, const float *a, const float *b, unsigned T,
                          float *rows, float *g, float *beta)
{
    const unsigned U = p->updates, K = p->qk_heads * p->dk, H = p->v_heads, C = deltanet_width(p), Cin = deltanet_conv_width(p);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned u = 0; u < U; ++u) {
            const float *x = qkv + (size_t)t * Cin;
            float *row = rows + ((size_t)t * U + u) * C;
            memcpy(row, x, K * sizeof(float));
            for (unsigned h = 0; h < p->qk_heads; ++h)
                memcpy(row + K + h * p->dk, x + K + ((size_t)h * U + u) * p->dk, p->dk * sizeof(float));
            for (unsigned h = 0; h < H; ++h) {
                memcpy(row + 2 * K + h * p->dv, x + (size_t)(1 + U) * K + ((size_t)h * U + u) * p->dv, p->dv * sizeof(float));
                beta[((size_t)t * U + u) * H + h] = b[((size_t)t * H + h) * U + u];
                g[((size_t)t * U + u) * H + h] = a[(size_t)t * H + h];
            }
        }
}

static void delta_block(const struct deltanet_p *p, const struct delta_w *w, unsigned visit, row_t *input,
                        unsigned T, unsigned position, row_t *out, unsigned plan)
{
    check(visit < MODEL_DELTANET_STATES && T && T <= BLOCK && position <= MODEL_CONTEXT && T <= MODEL_CONTEXT - position,
          "DeltaNet: invalid visit, position or block length");
#ifdef MODEL_EXPERTS
    if (demand_trace.decode) demand_trace.mixer_enter = demand_tick();
#endif
    // Cin: the projected and convolved channels; C: one update's row of q | k | v; U rows per token (delta_updates).
    const unsigned C = deltanet_width(p), Cin = deltanet_conv_width(p), V = p->v_heads * p->dv, H = p->v_heads;
    const unsigned U = p->updates > 1 ? p->updates : 1;
    const size_t tiled = (size_t)V * p->dk, state_bytes = (tiled + (size_t)Cin * p->ring) * sizeof(float);
    struct delta_state *state = delta_state + visit;
    if (!state->storage) {
        check(!position, "DeltaNet: a new state needs its prefix replayed");
        memory_charge(page_bytes(state_bytes));
        state->storage = kv_reserve(state_bytes);
        state->bytes = state_bytes;
    } else if (!position) {
        memset(state->storage, 0, state_bytes);
        state->end = 0;
    }
    check(position == state->end, "DeltaNet: cannot resume from an earlier position without replaying the prefix");

#if VERIFY_FORK
    if (verify_fork.active && T == 6) {
        // Evaluate the sibling first, then leave the primary path in the journal and live state.
        delta_block(p, w, visit, input+3, 3, position, out+3, plan);
        memcpy(state->storage, verify_fork.delta[visit], state->bytes);
        state->end = position;
        T = 3;
    }
#endif
    static struct scratch workspace;
    const struct deltanet_p limit = {.dk = MODEL_DELTANET_MAX_DK, .dv = MODEL_DELTANET_MAX_DV};
    const bool direct = T <= delta_direct_tokens;
    // A prefill block's scan has a unit per value head, so threads that finish early take more (H over the threads
    // leaves some a head short); a scratch per thread, whichever thread runs a unit. The direct scan (QSA builds) keeps
    // each head's tokens in order inside its unit, so it splits the same way.
    const unsigned threads = workers + 1;
    const unsigned shards = T >= DELTA_SPAN_TOKENS ? H : (threads < H ? threads : H);
    const size_t stride = direct ? 0 : deltanet_scratch(p);
    const size_t rows = delta_row_floats(p);
    const size_t capacity = (size_t)BLOCK * MODEL_DELTANET_ROW_FLOATS + POOL_MAX * deltanet_scratch(&limit);
    float *mixed_qkv = scratch_workspace(&workspace, ((size_t)T * rows + threads * stride) * sizeof(float),
                                         capacity * sizeof(float));
    float *qkv = mixed_qkv + (size_t)T * Cin, *z = qkv + (size_t)T * Cin, *mixed = z + (size_t)T * V;
    float *a = mixed + (size_t)T * V, *b = a + (size_t)T * H, *expanded = b + (size_t)T * H * U;
    if (p->split) {  // q, k and v into the convolution's output, then interleaved per token as q | k | v
        const unsigned K = p->qk_heads * p->dk, part[3] = {K, U * K, U * V};
        const struct weight input_weight[] = {w->q, w->k, w->v, w->z, w->a, w->b};
        const unsigned input_rows[] = {part[0], part[1], part[2], V, H, H * U};
        float *output[] = {qkv, qkv + (size_t)T * part[0], qkv + (size_t)T * (part[0] + part[1]), z, a, b};
        delta_project(6, input_weight, input_rows, output, input[0], MODEL_WIDTH, T, plan);
        for (unsigned t = 0; t < T; ++t)
            for (unsigned i = 0, at = 0; i < 3; at += part[i], ++i)
                memcpy(mixed_qkv + (size_t)t * Cin + at, output[i] + (size_t)t * part[i], part[i] * sizeof(float));
    } else {
        const struct weight input_weight[] = {w->qkv, w->z, w->a, w->b};
        const unsigned input_rows[] = {C, V, H, H};
        float *output[] = {mixed_qkv, z, a, b};
        delta_project(4, input_weight, input_rows, output, input[0], MODEL_WIDTH, T, plan);
    }
    const struct kscope prep = kscope_set(K_LINEAR_PREP, 0);  // MODEL_PROFILE=kernels: the convolution, gates and norm
    struct delta_pass pass = {.p = p, .weight = vector_f32(w->conv), .ring = state->storage + tiled, .position = position,
                              .in = mixed_qkv, .T = T, .out = qkv};
    span_run(delta_conv_span, &pass, Cin / 4, T >= DELTA_SPAN_TOKENS ? 1 : ~0u);  // channel groups: a token's ring write is a later token's tap
    float *scan_qkv = qkv, *scan_g = a, *scan_beta = b, *scan_out = mixed;
    if (U > 1) {
        scan_qkv = expanded, scan_g = scan_qkv + (size_t)T * U * C, scan_beta = scan_g + (size_t)T * U * H;
        scan_out = scan_beta + (size_t)T * U * H;
        delta_updates(p, qkv, a, b, T, scan_qkv, scan_g, scan_beta);
    }
    pass.a_log = vector_f32(w->a_log), pass.dt_bias = vector_f32(w->dt_bias), pass.qkv = scan_qkv, pass.a = scan_g, pass.b = scan_beta;
    span_run(delta_inputs_span, &pass, T * U, DELTA_SPAN_TOKENS);
    for (size_t t = 0; U > 1 && t < (size_t)T * U; ++t)  // no decay before the later updates of a token
        if (t % U) memset(scan_g + t * H, 0, H * sizeof(float));
    delta_trial[visit].shape = *p;
    float *journal = delta_trial[visit].rows;
    if (journal) {
        check(direct && U == 1, "draft: expected direct recurrence with one update per token");
        memcpy(journal, mixed_qkv, (size_t)T * C * sizeof(float));
        memcpy(journal + T * C, qkv, (size_t)T * C * sizeof(float));
        memcpy(journal + 2 * T * C, a, (size_t)2 * T * H * sizeof(float));
    }
    kscope = prep;
    float *chunk_scratch = mixed_qkv + (size_t)T * rows;
    delta_scan = (typeof(delta_scan)){p, scan_qkv, scan_g, scan_beta, state->storage, scan_out, chunk_scratch, stride, T * U, shards, direct};
    const struct kscope core = kscope_set(K_LINEAR_CORE, 0);
    const uint64_t scan = kernel_begin();
    if (shards == 1) delta_heads(NULL, 0);
    else tasks(delta_heads, shards);
    if (shards == 1) kernel_end(scan, 0, 0);
    kscope = core;
    kscope_set(K_LINEAR_PREP, 0);
    for (unsigned t = 0; U > 1 && t < T; ++t)  // a token's output: after its last update
        memcpy(mixed + (size_t)t * V, scan_out + ((size_t)t * U + U - 1) * V, V * sizeof(float));
    pass.weight = vector_f32(w->norm), pass.mixed = mixed, pass.z = z;
    span_run(delta_norm_span, &pass, T, DELTA_SPAN_TOKENS);
    kscope = prep;
    const unsigned width = MODEL_WIDTH;
    float *row = out[0];
    delta_project(1, &w->out, &width, &row, mixed, V, T, plan + 1);
    state->end = position + T;
}
