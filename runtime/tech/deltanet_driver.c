// Generated DeltaNet op. Each application has a single forward-only FP32 state and its own convolution history.
#include "deltanet.c"

struct delta_state {
    float *storage;
    size_t bytes;
    unsigned end;
};
static struct delta_state delta_state[MODEL_DELTANET_STATES];
static unsigned delta_direct_tokens = 1;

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
                       delta_scan.mixed, h0, h1, delta_scan.scratch + (size_t)unit * delta_scan.scratch_stride);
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

    static struct scratch workspace;
    const struct deltanet_p limit = {.dk = MODEL_DELTANET_MAX_DK, .dv = MODEL_DELTANET_MAX_DV};
    const unsigned shards = workers + 1 < H ? workers + 1 : H;
    const bool direct = T <= delta_direct_tokens;
    const size_t stride = direct ? 0 : deltanet_scratch(p);
    const size_t rows = 2 * ((size_t)C + V + H);
    const size_t capacity = (size_t)BLOCK * MODEL_DELTANET_ROW_FLOATS + POOL_MAX * deltanet_scratch(&limit);
    float *mixed_qkv = scratch_workspace(&workspace, ((size_t)T * rows + shards * stride) * sizeof(float),
                                         capacity * sizeof(float));
    float *qkv = mixed_qkv + (size_t)T * C, *z = qkv + (size_t)T * C, *mixed = z + (size_t)T * V;
    float *a = mixed + (size_t)T * V, *b = a + (size_t)T * H;
    const struct weight input_weight[] = {w->qkv, w->z, w->a, w->b};
    const unsigned input_rows[] = {C, V, H, H};
    float *output[] = {mixed_qkv, z, a, b};
    delta_project(4, input_weight, input_rows, output, input[0], MODEL_WIDTH, T, plan);
    const struct kscope prep = kscope_set(K_LINEAR_PREP, 0);  // MODEL_PROFILE=kernels: the main thread's convolution, gates and norm
    uint64_t at = kernel_begin();
    deltanet_conv(p, vector_f32(w->conv), state->storage + tiled, position, mixed_qkv, T, qkv);
    deltanet_inputs(p, vector_f32(w->a_log), vector_f32(w->dt_bias), qkv, a, b, T, a, b);
    kernel_end(at, 0, 0);
    kscope = prep;
    delta_scan = (typeof(delta_scan)){p, qkv, a, b, state->storage, mixed, b + (size_t)T * H, stride, T, shards, direct};
    const struct kscope core = kscope_set(K_LINEAR_CORE, 0);
    const uint64_t scan = kernel_begin();
    if (shards == 1) delta_heads(NULL, 0);
    else tasks(delta_heads, shards);
    if (shards == 1) kernel_end(scan, 0, 0);
    kscope = core;
    kscope_set(K_LINEAR_PREP, 0);
    at = kernel_begin();
    deltanet_gated_norm(p, vector_f32(w->norm), mixed, z, T, mixed);
    kernel_end(at, 0, 0);
    kscope = prep;
    const unsigned width = MODEL_WIDTH;
    float *row = out[0];
    delta_project(1, &w->out, &width, &row, mixed, V, T, plan + 1);
    state->end = position + T;
}
