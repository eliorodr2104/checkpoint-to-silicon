// Feed-forward (technology ffn): SwiGLU, or the clamped squared ReLU without a gate. Included by native.c, one translation
// unit.

// Apple libm's tanhf bit for bit, four lanes at a time, by libm's own method (as tech/expf.h does for expf; the table is
// expf's). On |x|, the sign put back last: below 0.75 an odd polynomial in float32 with one coefficient set per range
// (< 0.125, < 0.5, < 0.75); from 0.75 (1 - e) / (1 + e) in float64, e = exp(-2|x|), rounded once; from 9.0109 it is 1.
// 0 mismatches over all 2^32 inputs, NaN payloads included (tests/test_tech_parity.c, `all`).
// unsafe: coupled to this OS's libm, like expf.h: with another tanhf the vector and scalar paths (the packed reference)
// would differ in last bits, which the sampled check in that test catches. The fmas are explicit, so -ffp-contract does not matter.
static inline float64x2_t tanh_pair(float64x2_t x)  // x = -2|x|
{
    const float64x2_t c3 = vreinterpretq_f64_u64(vdupq_n_u64(0x40671547652b82feULL));  // 128 / ln 2
    const float64x2_t p2 = vreinterpretq_f64_u64(vdupq_n_u64(0x3eeebfbdff30d656ULL));
    const float64x2_t p1 = vreinterpretq_f64_u64(vdupq_n_u64(0x3f762e4453e10daeULL));
    const float64x2_t one = vdupq_n_f64(1), z = vmulq_f64(c3, x), n = vrndaq_f64(z), r = vsubq_f64(z, n);
    const uint64x2_t k = vreinterpretq_u64_s64(vcvtq_s64_f64(n));
    const uint64x2_t t = {expf_table[vgetq_lane_u64(k, 0) & 127], expf_table[vgetq_lane_u64(k, 1) & 127]};
    const float64x2_t s = vreinterpretq_f64_u64(vaddq_u64(t, vshlq_n_u64(k, 45)));
    const float64x2_t e = vfmaq_f64(s, vmulq_f64(vfmaq_f64(p1, p2, r), r), s);
    return vdivq_f64(vsubq_f64(one, e), vaddq_f64(one, e));
}

static inline float32x4_t tanhf_libm(float32x4_t x)
{
    static const uint32_t set[5][3] = {{0, 0xbbd621d2, 0xbb883ecc}, {0, 0x3cadd2b4, 0x3c991673}, {0, 0xbd5cb058, 0xbd585d60},
                                       {0x3e075604, 0x3e088701, 0x3e0851d2}, {0xbeaaa9ed, 0xbeaaaaa6, 0xbeaaa8ae}};
    const uint32x4_t sign = vdupq_n_u32(0x80000000);
    const float32x4_t a = vabsq_f32(x), square = vmulq_f32(a, a);
    const uint32x4_t middle = vcgeq_f32(a, vdupq_n_f32(0.125f)), upper = vcgeq_f32(a, vdupq_n_f32(0.5f));
    float32x4_t p = vdupq_n_f32(0);  // a zero leading coefficient leaves the next one exact
    for (unsigned i = 0; i < 5; ++i) {
        const uint32x4_t c = vbslq_u32(upper, vdupq_n_u32(set[i][2]), vbslq_u32(middle, vdupq_n_u32(set[i][1]), vdupq_n_u32(set[i][0])));
        p = vfmaq_f32(vreinterpretq_f32_u32(c), square, p);
    }
    float32x4_t y = vfmaq_f32(a, a, vmulq_f32(square, p));
    const uint32x4_t large = vcgeq_f32(a, vdupq_n_f32(0.75f));
    if (vmaxvq_u32(large)) {
        const float32x4_t twice = vnegq_f32(vaddq_f32(a, a));
        const float32x4_t e = vcvt_high_f32_f64(vcvt_f32_f64(tanh_pair(vcvt_f64_f32(vget_low_f32(twice)))),
                                                tanh_pair(vcvt_high_f64_f32(twice)));
        const uint32x4_t one = vcgeq_f32(a, vreinterpretq_f32_u32(vdupq_n_u32(0x41102cb4)));
        y = vbslq_f32(large, vbslq_f32(one, vdupq_n_f32(1), e), y);
    }
    return vbslq_f32(vceqq_f32(x, x), vbslq_f32(sign, x, y), vaddq_f32(x, x));
}

// h = (clamp max(tanh(h / clamp), 0))^2 on n values, as src/reference/tech_ffn.c computes it.
static void relu2_rows(float *h, size_t n, float clamp)
{
    const float32x4_t scale = vdupq_n_f32(clamp);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t r = vmulq_f32(scale, vmaxnmq_f32(tanhf_libm(vdivq_f32(vld1q_f32(h + i), scale)), vdupq_n_f32(0)));
        vst1q_f32(h + i, vmulq_f32(r, r));
    }
    for (; i < n; ++i) {
        const float r = clamp * fmaxf(tanhf(h[i] / clamp), 0);
        h[i] = r * r;
    }
}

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

// The activation of token rows [first, last): every value is its own, so the pool's split (span_run) changes no bit.
struct relu2_pass { float *hidden; unsigned width; float clamp; };

static void relu2_span(void *context, unsigned first, unsigned last)
{
    const struct relu2_pass *r = context;
    relu2_rows(r->hidden + (size_t)first * r->width, (size_t)(last - first) * r->width, r->clamp);
}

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
        span_run(relu2_span, &(struct relu2_pass){hidden, F, c->clamp}, T, SPREAD_TOKENS);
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
