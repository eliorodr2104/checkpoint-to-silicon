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
    struct weight quant[4];
    struct bf16_job bf16[4];
    unsigned nquant = 0, nb = 0, quant_rows[4];
    float *quant_out[4];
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
    const size_t C = deltanet_width(c->p), H = c->p->v_heads;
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

static void delta_block(const struct deltanet_p *p, const struct delta_w *w, unsigned visit, row_t *input,
                        unsigned T, unsigned position, row_t *out, unsigned plan)
{
    check(visit < MODEL_DELTANET_STATES && T && T <= BLOCK && position <= MODEL_CONTEXT && T <= MODEL_CONTEXT - position,
          "DeltaNet: invalid visit, position or block length");
#ifdef MODEL_EXPERTS
    if (demand_trace.decode) demand_trace.mixer_enter = demand_tick();
#endif
    const unsigned C = deltanet_width(p), V = p->v_heads * p->dv, H = p->v_heads;
    const size_t tiled = (size_t)V * p->dk, state_bytes = (tiled + (size_t)C * p->ring) * sizeof(float);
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
    const size_t rows = 2 * ((size_t)C + V + H);
    const size_t capacity = (size_t)BLOCK * MODEL_DELTANET_ROW_FLOATS + POOL_MAX * deltanet_scratch(&limit);
    float *mixed_qkv = scratch_workspace(&workspace, ((size_t)T * rows + threads * stride) * sizeof(float),
                                         capacity * sizeof(float));
    float *qkv = mixed_qkv + (size_t)T * C, *z = qkv + (size_t)T * C, *mixed = z + (size_t)T * V;
    float *a = mixed + (size_t)T * V, *b = a + (size_t)T * H;
    const struct weight input_weight[] = {w->qkv, w->z, w->a, w->b};
    const unsigned input_rows[] = {C, V, H, H};
    float *output[] = {mixed_qkv, z, a, b};
    delta_project(4, input_weight, input_rows, output, input[0], MODEL_WIDTH, T, plan);
    const struct kscope prep = kscope_set(K_LINEAR_PREP, 0);  // MODEL_PROFILE=kernels: the convolution, gates and norm
    struct delta_pass pass = {.p = p, .weight = vector_f32(w->conv), .ring = state->storage + tiled, .position = position,
                              .in = mixed_qkv, .T = T, .out = qkv};
    span_run(delta_conv_span, &pass, C / 4, T >= DELTA_SPAN_TOKENS ? 1 : ~0u);  // channel groups: a token's ring write is a later token's tap
    pass.a_log = vector_f32(w->a_log), pass.dt_bias = vector_f32(w->dt_bias), pass.qkv = qkv, pass.a = a, pass.b = b;
    span_run(delta_inputs_span, &pass, T, DELTA_SPAN_TOKENS);
    delta_trial[visit].shape = *p;
    float *journal = delta_trial[visit].rows;
    if (journal) {
        check(direct, "draft: expected direct recurrence");
        memcpy(journal, mixed_qkv, (size_t)T * C * sizeof(float));
        memcpy(journal + T * C, qkv, (size_t)T * C * sizeof(float));
        memcpy(journal + 2 * T * C, a, (size_t)2 * T * H * sizeof(float));
    }
    kscope = prep;
    delta_scan = (typeof(delta_scan)){p, qkv, a, b, state->storage, mixed, b + (size_t)T * H, stride, T, shards, direct};
    const struct kscope core = kscope_set(K_LINEAR_CORE, 0);
    const uint64_t scan = kernel_begin();
    if (shards == 1) delta_heads(NULL, 0);
    else tasks(delta_heads, shards);
    if (shards == 1) kernel_end(scan, 0, 0);
    kscope = core;
    kscope_set(K_LINEAR_PREP, 0);
    pass.weight = vector_f32(w->norm), pass.mixed = mixed, pass.z = z;
    span_run(delta_norm_span, &pass, T, DELTA_SPAN_TOKENS);
    kscope = prep;
    const unsigned width = MODEL_WIDTH;
    float *row = out[0];
    delta_project(1, &w->out, &width, &row, mixed, V, T, plan + 1);
    state->end = position + T;
}
