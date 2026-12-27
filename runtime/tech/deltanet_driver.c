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
    unsigned sme;  // value heads [0, sme) on the SME unit, all of them unit 0; the others one unit each
} delta_scan;

// The prefill passes around the scan, in the pool (span_run) over channel groups (convolution) or tokens; each
// is bit for bit one call over everything. So are the copies between them (the interleaved projections, the rows per
// update, the last updates' outputs).
#define DELTA_SPAN_TOKENS 16
struct delta_pass {
    const struct deltanet_p *p;
    const float *weight, *a_log, *dt_bias, *z, *in;
    float *ring, *qkv, *a, *b, *mixed, *out;
    unsigned position, T;
    float *rows, *g, *beta;  // delta_updates' outputs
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
    const unsigned U = c->p->updates > 1 ? c->p->updates : 1;
    for (size_t r = first; U > 1 && r < last; ++r)  // no decay before the later updates of a token
        if (r % U) memset(c->a + r * H, 0, H * sizeof(float));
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
#if DELTANET_SME
    if (delta_scan.sme) {
        const unsigned h0 = unit ? delta_scan.sme + unit - 1 : 0, h1 = delta_scan.sme + unit;
        (unit ? deltanet_chunk : deltanet_chunk_sme)(p, delta_scan.state, delta_scan.qkv, delta_scan.g, delta_scan.beta,
                                                     delta_scan.T, delta_scan.mixed, h0, h1,
                                                     delta_scan.scratch + (size_t)pool_index * delta_scan.scratch_stride);
        return;
    }
#endif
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
    delta_scan = (typeof(delta_scan)){p, qkv, g, g + T * H, state->storage, raw, NULL, 0, kept, shards, true, 0};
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
static void delta_updates_span(void *context, unsigned first, unsigned last)
{
    const struct delta_pass *c = context;
    const struct deltanet_p *p = c->p;
    const float *qkv = c->qkv, *a = c->a, *b = c->b;
    float *rows = c->rows, *g = c->g, *beta = c->beta;
    const unsigned U = p->updates, K = p->qk_heads * p->dk, H = p->v_heads, C = deltanet_width(p), Cin = deltanet_conv_width(p);
    for (unsigned t = first; t < last; ++t)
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

// Three projections (in: q, k and v one after the other, [T][part] each) interleaved per token as q | k | v.
static void delta_split_span(void *context, unsigned first, unsigned last)
{
    const struct delta_pass *c = context;
    const struct deltanet_p *p = c->p;
    const size_t U = p->updates > 1 ? p->updates : 1, K = (size_t)p->qk_heads * p->dk, V = (size_t)p->v_heads * p->dv;
    const size_t Cin = deltanet_conv_width(p), part[3] = {K, U * K, U * V};
    for (size_t t = first; t < last; ++t)
        for (size_t i = 0, at = 0; i < 3; at += part[i], ++i)
            memcpy(c->out + t * Cin + at, c->in + c->T * at + t * part[i], part[i] * sizeof(float));
}

// A token's output with several updates: after its last one (in: [T][updates][V], out: [T][V]).
static void delta_last_span(void *context, unsigned first, unsigned last)
{
    const struct delta_pass *c = context;
    const size_t U = c->p->updates, V = (size_t)c->p->v_heads * c->p->dv;
    for (size_t t = first; t < last; ++t) memcpy(c->out + t * V, c->in + (t * U + U - 1) * V, V * sizeof(float));
}

// MODEL_SME_DELTA_SCAN=1 (off by default; it changes last bits, within the parity limits of the NEON chunks): a prefill
// scan of sme_tokens tokens or more puts half of the value heads on the SME unit (deltanet_chunk_sme) as one pool unit,
// the kernel being for one thread per unit. The split is fixed, not claimed, so the bits do not depend on the threads.
// ponytail: half of the heads, from a 32-head bench on one M4; tune the share if a real model's prefill favours another.
static unsigned delta_sme_heads(const struct deltanet_p *p, unsigned T, bool direct)
{
#if DELTANET_SME && SME_PREFILL
    static int enabled = -1;
    if (enabled < 0) enabled = setting("SME_DELTA_SCAN", 0, 1);
    if (enabled && use_sme && !direct && T >= DELTA_SPAN_TOKENS && T >= sme_tokens) return p->v_heads / 2;
#endif
    (void)p, (void)T, (void)direct;
    return 0;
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
    const unsigned sme = delta_sme_heads(p, T, direct);
    const unsigned shards = sme ? 1 + H - sme : T >= DELTA_SPAN_TOKENS ? H : (threads < H ? threads : H);
    const size_t stride = direct ? 0 : deltanet_scratch(p);
    const size_t rows = delta_row_floats(p);
    const size_t capacity = (size_t)BLOCK * MODEL_DELTANET_ROW_FLOATS + POOL_MAX * deltanet_scratch(&limit);
    float *mixed_qkv = scratch_workspace(&workspace, ((size_t)T * rows + threads * stride) * sizeof(float),
                                         capacity * sizeof(float));
    float *qkv = mixed_qkv + (size_t)T * Cin, *z = qkv + (size_t)T * Cin, *mixed = z + (size_t)T * V;
    float *a = mixed + (size_t)T * V, *b = a + (size_t)T * H, *expanded = b + (size_t)T * H * U;
    struct delta_pass pass = {.p = p, .position = position, .T = T};
    if (p->split) {  // q, k and v into the convolution's output, then interleaved per token as q | k | v
        const unsigned K = p->qk_heads * p->dk, part[3] = {K, U * K, U * V};
        const struct weight input_weight[] = {w->q, w->k, w->v, w->z, w->a, w->b};
        const unsigned input_rows[] = {part[0], part[1], part[2], V, H, H * U};
        float *output[] = {qkv, qkv + (size_t)T * part[0], qkv + (size_t)T * (part[0] + part[1]), z, a, b};
        delta_project(6, input_weight, input_rows, output, input[0], MODEL_WIDTH, T, plan);
        pass.in = qkv, pass.out = mixed_qkv;
        const struct kscope outer = kscope_set(K_LINEAR_PREP, 0);
        span_run(delta_split_span, &pass, T, DELTA_SPAN_TOKENS);
        kscope = outer;
    } else {
        const struct weight input_weight[] = {w->qkv, w->z, w->a, w->b};
        const unsigned input_rows[] = {C, V, H, H};
        float *output[] = {mixed_qkv, z, a, b};
        delta_project(4, input_weight, input_rows, output, input[0], MODEL_WIDTH, T, plan);
    }
    const struct kscope prep = kscope_set(K_LINEAR_PREP, 0);  // MODEL_PROFILE=kernels: the convolution, gates and norm
    pass.weight = vector_f32(w->conv), pass.ring = state->storage + tiled, pass.in = mixed_qkv, pass.out = qkv;
    span_run(delta_conv_span, &pass, Cin / 4, T >= DELTA_SPAN_TOKENS ? 1 : ~0u);  // channel groups: a token's ring write is a later token's tap
    float *scan_qkv = qkv, *scan_g = a, *scan_beta = b, *scan_out = mixed;
    if (U > 1) {
        scan_qkv = expanded, scan_g = scan_qkv + (size_t)T * U * C, scan_beta = scan_g + (size_t)T * U * H;
        scan_out = scan_beta + (size_t)T * U * H;
        pass.qkv = qkv, pass.a = a, pass.b = b, pass.rows = scan_qkv, pass.g = scan_g, pass.beta = scan_beta;
        span_run(delta_updates_span, &pass, T, DELTA_SPAN_TOKENS);
    }
    pass.a_log = vector_f32(w->a_log), pass.dt_bias = vector_f32(w->dt_bias), pass.qkv = scan_qkv, pass.a = scan_g, pass.b = scan_beta;
    span_run(delta_inputs_span, &pass, T * U, DELTA_SPAN_TOKENS);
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
    delta_scan = (typeof(delta_scan)){p, scan_qkv, scan_g, scan_beta, state->storage, scan_out, chunk_scratch, stride, T * U, shards, direct, sme};
    const struct kscope core = kscope_set(K_LINEAR_CORE, 0);
    const uint64_t scan = kernel_begin();
    if (shards == 1) delta_heads(NULL, 0);
    else tasks(delta_heads, shards);
    if (shards == 1) kernel_end(scan, 0, 0);
    kscope = core;
    kscope_set(K_LINEAR_PREP, 0);
    pass.in = scan_out, pass.out = mixed;
    if (U > 1) span_run(delta_last_span, &pass, T, DELTA_SPAN_TOKENS);
    pass.weight = vector_f32(w->norm), pass.mixed = mixed, pass.z = z;
    span_run(delta_norm_span, &pass, T, DELTA_SPAN_TOKENS);
    kscope = prep;
    const unsigned width = MODEL_WIDTH;
    float *row = out[0];
    delta_project(1, &w->out, &width, &row, mixed, V, T, plan + 1);
    state->end = position + T;
}
