// Mixture of experts: the router and the experts it
// chose, run as groups on USDOT or one by one on SME, summed in id order. Every op instance's parameters (router kind,
// top-k, expert FFN, collection) come as a static const struct moe_c (forward.h). Included by native.c, one translation
// unit, after the expert-tier service (where the experts are; native.c).

struct route { unsigned expert[MOE_K]; float weight[MOE_K]; };  // most weight first
static struct {
    const struct moe_c *c;
    const struct moe_w *w;
    unsigned layer;
    const float *x;
    struct route *routes;
} moe;

// The index of the largest of n scores, the lower one on ties: the maximum four at a time, then its first place. The
// scalar search it replaces waited for a reload of the best score at every step, 5.8 us for 8 of 256 experts against
// 0.5 us, once per layer on the caller while the pool waits.
static unsigned first_largest(const float *p, unsigned n)
{
    if (n && isnan(p[0])) return 0;  // match scalar loop: leading NaN keeps index 0
    float32x4_t top = vdupq_n_f32(-INFINITY);
    unsigned e = 0;
    for (; e + 4 <= n; e += 4) top = vmaxnmq_f32(top, vld1q_f32(p + e));
    float peak = vmaxnmvq_f32(top);
    for (; e < n; ++e) peak = fmaxf(peak, p[e]);
    for (e = 0; e < n; ++e) if (p[e] == peak) return e;
    return 0;  // every score is NaN
}

// The route from one token's router logits p (overwritten): softmax over all experts or sigmoid scores (c->sigmoid),
// the top_k largest (ties: the lower id), weights as the C model computes them (src/reference/tech_moe.c). Softmax:
// libm's expf four at a time, the sum in double, renormalized when c->renormalize. Sigmoid: libm's expf, the top_k of
// score + bias (bias: the router's selection bias, FP32 per expert; it only selects), weights renormalized with 1e-20
// and times c->scale. With MODEL_EXPERT_LOW_WIDTHS the pruned experts are never chosen (the softmax still runs over
// all of them, as the C model's moe_route_softmax).
static void moe_select(const struct moe_c *c, unsigned layer, float *p, const float *bias, struct route *r)
{
    const struct expert_collection *experts = c->experts;
    const unsigned E = experts->count, K = c->top_k;
    float sum = 0;
    (void)layer, (void)experts;
    if (c->sigmoid) {
        float biased[MODEL_EXPERTS];
        const float32x4_t one = vdupq_n_f32(1);
        unsigned e = 0;
        for (; e + 4 <= E; e += 4) {
            const float32x4_t exp = expf_libm(vnegq_f32(vld1q_f32(p + e)));
            const float32x4_t score = vdivq_f32(one, vaddq_f32(one, exp));
            vst1q_f32(p + e, score);
            vst1q_f32(biased + e, vaddq_f32(score, vld1q_f32(bias + e)));
        }
        for (; e < E; ++e) p[e] = 1 / (1 + expf(-p[e])), biased[e] = p[e] + bias[e];
#ifdef MODEL_EXPERT_LOW_WIDTHS
        for (unsigned e = 0; e < E; ++e) if (!expert_extent(experts, layer, e).bits) biased[e] = -INFINITY;  // pruned
#endif
        for (unsigned k = 0; k < K; ++k) {
            const unsigned best = first_largest(biased, E);
            r->expert[k] = best, biased[best] = -INFINITY;
            sum += r->weight[k] = p[best];
        }
        for (unsigned k = 0; k < K; ++k) r->weight[k] = r->weight[k] / (sum + 1e-20f) * c->scale;
        return;
    }
    float peak = -INFINITY;
    for (unsigned e = 0; e < E; ++e) peak = fmaxf(peak, p[e]);
    double total = 0;
    expf_rows(p, E, peak);  // libm's expf, four at a time
    for (unsigned e = 0; e < E; ++e) total += p[e];
    for (unsigned e = 0; e < E; ++e) p[e] = (float)(p[e] / total);
#ifdef MODEL_EXPERT_LOW_WIDTHS
    for (unsigned e = 0; e < E; ++e) if (!expert_extent(experts, layer, e).bits) p[e] = -1;  // pruned
#endif
    for (unsigned k = 0; k < K; ++k) {  // the largest not yet taken (taken ones are set to -1)
        const unsigned best = first_largest(p, E);
        r->expert[k] = best, sum += r->weight[k] = p[best], p[best] = -1;
    }
    for (unsigned k = 0; c->renormalize && k < K; ++k) r->weight[k] /= sum;
}

// Every output row keeps its original accumulation and reduction order.
static void router_rows(const uint16_t *weights, const float *x, unsigned count, bool bf16, float *p)
{
    if (bf16) {
        dot_bf16_rows(weights, x, MODEL_WIDTH, count, p);
    } else {
        const float16_t *router = (const float16_t *)weights;
        for (unsigned e = 0; e < count; ++e, router += MODEL_WIDTH) {
            float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
            for (unsigned i = 0; i < MODEL_WIDTH; i += 16)
                for (unsigned k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(x + i + 4 * k), vcvt_f32_f16(vld1_f16(router + i + 4 * k)));
            p[e] = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
        }
    }
}

static struct {
    const uint16_t *weights;
    const float *x;
    float *scores;
    unsigned rows, unit;
    bool bf16;
} router_decode;

static void router_rows_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned start = u * router_decode.unit, left = router_decode.rows - start;
    router_rows(router_decode.weights + (size_t)start * MODEL_WIDTH, router_decode.x,
                left < router_decode.unit ? left : router_decode.unit, router_decode.bf16, router_decode.scores + start);
}

// Rows per decode task, always a whole number of BF16 four-row groups. The old unit divided the rows by the lane count
// (4 with three or more workers) and then multiplied by four again: 64 rows and four tasks for 256 rows, so four threads
// of ten read the router (3.7 active in the profile). Now about two tasks per thread: sixteen 16-row (64 KiB) tasks for
// 256 rows on ten threads, and a thread that finishes early claims more. Each row keeps its own reduction.
static unsigned router_unit(unsigned rows, unsigned pool_workers)
{
    const unsigned groups = (rows + 3) / 4, wanted = 2 * (pool_workers + 1), tasks = wanted < groups ? wanted : groups;
    return (groups + tasks - 1) / tasks * 4;
}

static void router_logits(const uint16_t *weights, const float *x, unsigned rows, bool bf16, bool decode, float *p)
{
    const size_t bytes = (size_t)rows * MODEL_WIDTH * sizeof(*weights);
    const struct kscope outer = kscope_set(K_ROUTER, bf16 ? KBITS_BF16 : 16);
    // At the audit's half-MiB router size the row slices can repay the dispatch. Prefill already parallelizes tokens.
    if (!decode || !workers || rows < 8 || bytes < (512u << 10)) {
        const uint64_t at = kernel_begin();
        router_rows(weights, x, rows, bf16, p);
        kernel_end(at, (double)bytes, 2.0 * rows * MODEL_WIDTH);
        kscope = outer;
        return;
    }
    const unsigned unit = router_unit(rows, workers);
    router_decode = (typeof(router_decode)){weights, x, p, rows, unit, bf16};
    struct phase *phase = next_phase();
    *phase = (struct phase){.task = router_rows_task, .first = {(rows + unit - 1) / unit}, .task_bytes = (double)bytes};
    run_pool(phase);
    kscope = outer;
}

// Selection stays on the caller, in expert-id order, after the disjoint row slices finish.
static void route_token(const struct moe_c *c, const struct moe_w *w, unsigned layer, const float *x, bool decode, struct route *r)
{
    float p[MODEL_EXPERTS];
    router_logits(operand(w->router), x, c->experts->count, c->bf16_router, decode, p);
    const uint64_t mark = detail_start();
    moe_select(c, layer, p, w->bias == SIZE_MAX ? NULL : vector_f32(w->bias), r);
    detail_end(DETAIL_ROUTE, mark);
}

static void route_task(const struct phase *p, unsigned t)
{
    (void)p;
    route_token(moe.c, moe.w, moe.layer, moe.x + (size_t)t * MODEL_WIDTH, false, moe.routes + t);
}

static inline float32x4_t tanhf_libm(float32x4_t x);         // tech/ffn.c, included later
static void relu2_rows(float *h, size_t n, float clamp);

// The expert FFN's activation on n inner values (n % 4 == 0, whole tiles of rows): g = SiLU(g) u, or the softcapped
// SwiGLU when c->gate_cap is set, tanh(g / cap) cap sigmoid(g) tanh(u / cap') cap', its expf and tanhf four at a time
// (expf_libm and ffn.c's tanhf_libm, bit for bit libm's), the products in the C model's order.
static void moe_activate(const struct moe_c *c, float *g, const float *u, unsigned n)
{
    if (!c->gate_cap) {
        for (unsigned i = 0; i < n; i += 4) vst1q_f32(g + i, silu_up(vld1q_f32(g + i), vld1q_f32(u + i)));
        return;
    }
    const float32x4_t one = vdupq_n_f32(1), gate_cap = vdupq_n_f32(c->gate_cap), up_cap = vdupq_n_f32(c->up_cap);
    for (unsigned i = 0; i < n; i += 4) {
        const float32x4_t v = vld1q_f32(g + i), sigmoid = vdivq_f32(one, vaddq_f32(one, expf_libm(vnegq_f32(v))));
        const float32x4_t gate = vmulq_f32(vmulq_f32(tanhf_libm(vdivq_f32(v, gate_cap)), gate_cap), sigmoid);
        vst1q_f32(g + i, vmulq_f32(gate, vmulq_f32(tanhf_libm(vdivq_f32(vld1q_f32(u + i), up_cap)), up_cap)));
    }
}

// One expert's activation over its tokens' rows of `width` inner values, in the pool from EXPERT_SPAN_ROWS rows
// (span_run): u NULL, a gate-free expert's (relu2_rows, then rounded when down reads E4M3 blocks), else moe_activate.
// Rows are independent and hold whole blocks, so the split changes no bit.
#define EXPERT_SPAN_ROWS 16
struct expert_activation {
    const struct moe_c *c;
    float *g;
    const float *u;
    unsigned width;
};

static void expert_activate_span(void *context, unsigned first, unsigned last)
{
    const struct expert_activation *a = context;
    for (size_t t = first; t < last; ++t) {
        float *g = a->g + t * a->width;
        if (a->u) moe_activate(a->c, g, a->u + t * a->width, a->width);
        else {
            relu2_rows(g, a->width, a->c->clamp);
            if (fp8_inputs && a->c->round_inputs) e4m3_blocks(g, a->width);
        }
    }
}

static void expert_activate(const struct moe_c *c, float *g, const float *u, unsigned tokens, unsigned width)
{
    const struct kscope outer = kscope_set(K_OTHER, 0);
    span_run(expert_activate_span, &(struct expert_activation){c, g, u, width}, tokens, EXPERT_SPAN_ROWS);
    kscope = outer;
}

#if SME_PREFILL
static void moe_sme_gate_up(const struct moe_c *c, const struct weight *weights, float *const *output,
                           unsigned hidden, const float *x, unsigned tokens)
{
    const unsigned rows[] = {hidden, hidden};
    if (MODEL_EXPERT_MATRICES == 2) {  // gate-free: up into output[0], then its activation (down's input)
        quant_multiply_many(1, weights + 1, output, rows, x, MODEL_EXPERT_WIDTH, tokens, false, INPUT_GATE_UP);
        expert_activate(c, output[0], NULL, tokens, hidden);
        return;
    }
    if (sme_capped_epilogue && c->gate_cap && sme_fused && hidden % 32 == 0) {
        sme_fused_many(2, weights, output, rows, x, MODEL_WIDTH, tokens, true, !(sme_int16 & INPUT_GATE_UP), c);
        ++sme_capped_batches;
        return;
    }
    quant_multiply_many(2, weights, output, rows, x, MODEL_WIDTH, tokens, !c->gate_cap, INPUT_GATE_UP);
    if (c->gate_cap) expert_activate(c, output[0], output[1], tokens, hidden);
}
#endif

#if SME_PREFILL
// One expert's n tokens on SME: gate and up (the expert's gate/up width), then down (its own width); expert_matrix
// gives each matrix its descriptor, so a projection expert needs no other case. hidden: n x F, up: n x F, down: n x MODEL_EXPERT_WIDTH.
static void moe_sme_expert(const struct moe_c *c, struct weight where, const float *x, unsigned n, float *hidden, float *up,
                           float *down)
{
    const struct expert_collection *experts = c->experts;
    const struct weight gate_up[2] = {MODEL_EXPERT_MATRICES == 3 ? expert_matrix(experts, where, 0) : (struct weight){0, 0, false},
                                      expert_matrix(experts, where, 1)};
    const struct weight own = expert_matrix(experts, where, 2);
    float *gate_up_out[2] = {hidden, up};
    unsigned width = MODEL_EXPERT_WIDTH;
    const struct kscope outer = kscope_set(K_EXPERT_GATE_UP, where.bits);
    moe_sme_gate_up(c, gate_up, gate_up_out, experts->hidden, x, n);
    kscope_set(K_EXPERT_DOWN, where.bits);
    quant_multiply_many(1, &own, &down, &width, hidden, experts->hidden, n, false, INPUT_DOWN);
    kscope = outer;
}
#endif

// acc += weight x down: the C model's sum, expert by expert in id order.
static void expert_add(float *acc, const float *down, float weight)
{
    for (unsigned i = 0; i < MODEL_EXPERT_WIDTH; ++i) acc[i] += down[i] * weight;
}

#if SME_PREFILL
// An SME expert's n tokens are n different rows of the block (a token picks an expert once), so gathering their inputs
// and adding their outputs split over the pool (span_run) change no row's sum or order: the same bits as one loop on main.
struct expert_rows {
    const unsigned *token;
    const float *weight;
    float (*x)[MODEL_EXPERT_WIDTH], (*gathered)[MODEL_EXPERT_WIDTH], (*out)[MODEL_EXPERT_WIDTH], (*down)[MODEL_EXPERT_WIDTH];
};

static void expert_gather_span(void *context, unsigned first, unsigned last)
{
    const struct expert_rows *r = context;
    for (unsigned j = first; j < last; ++j) memcpy(r->gathered[j], r->x[r->token[j]], sizeof(r->x[0]));
}

static void expert_add_span(void *context, unsigned first, unsigned last)
{
    const struct expert_rows *r = context;
    for (unsigned j = first; j < last; ++j) expert_add(r->out[r->token[j]], r->down[j], r->weight[j]);
}

// Each token routed to an SME expert is rotated and quantized once per layer visit (expert_prepare_span, the same
// sme_prepare_row), and an expert only places those rows into its tiles (expert_place_span, the same sme_place) instead
// of gathering its tokens' FP32 rows and preparing them again (a token chosen by several experts did that once per
// expert): the same words, scales and sums, so the same bits, and one pool phase less per expert. The rows live in the
// storage the gather used (a row is smaller than an FP32 row), so no scratch is added. The panel path (MODEL_SME_FUSED=0),
// a hidden width that is not a multiple of 32 and blocks under sme_tokens still gather.
struct sme_row {
    uint32_t pairs[MODEL_EXPERT_WIDTH / 2];             // int16 (narrow: int8) activations, row-major
    float scale[MODEL_EXPERT_WIDTH / QUANT_GROUP], sum;  // per span, and the sum of the rotated input
};
static union {
    float gathered[BLOCK][MODEL_EXPERT_WIDTH];
    struct sme_row rows[BLOCK];
} expert_scratch;

static struct {
    const float (*x)[MODEL_EXPERT_WIDTH];
    const unsigned *list;
} expert_prepare_job;

static void expert_prepare_span(void *context, unsigned first, unsigned last)
{
    (void)context;
    for (unsigned j = first; j < last; ++j) {
        const unsigned t = expert_prepare_job.list[j];
        struct sme_row *r = expert_scratch.rows + t;
        sme_prepare_row(&fused_input, expert_prepare_job.x[t], r->pairs, r->scale, &r->sum);
    }
}

// Items are groups of 4 tokens of the expert, up to whole tiles of 32 (the tokens past n are zero, as sme_prepare leaves them).
struct expert_place {
    const unsigned *token;
    unsigned n;
};

static void expert_place_span(void *context, unsigned first, unsigned last)
{
    const struct expert_place *e = context;
    static const uint32_t zero[MODEL_EXPERT_WIDTH / 2];
    for (unsigned g = first; g < last; ++g) {
        const uint32_t *rows[4];
        for (unsigned u = 0; u < 4; ++u) {
            const unsigned t = 4 * g + u;
            if (t < e->n) {
                const struct sme_row *r = expert_scratch.rows + e->token[t];
                rows[u] = r->pairs;
                memcpy(fused_input.scale[t], r->scale, fused_input.spans * sizeof(float));
                fused_input.sum[t] = r->sum;
            } else {
                rows[u] = zero;
                memset(fused_input.scale[t], 0, fused_input.spans * sizeof(float));
                fused_input.sum[t] = 0;
            }
        }
        sme_place(&fused_input, rows, 4 * g);
    }
}
#endif

// Rows per unit: about unit_bytes of weights in whole tiles, a divisor of `block` when it is set. bits: the group's
// widest; a table width (tech/table.c) takes whole 32-row panels, so one-token units run its panel kernel.
static unsigned expert_unit(size_t row_bytes, unsigned rows, unsigned block, unsigned bits)
{
    unsigned tile = bits & WEIGHT_TABLE && (!block || block % TABLE_PANEL == 0) ? TABLE_PANEL : 4;
    unsigned unit = (unsigned)(unit_bytes / row_bytes) / tile * tile, most = unit < tile ? tile : unit;
    if (!block) return most;
    for (unit = tile; unit * 2 <= most && block % (unit * 2) == 0;) unit *= 2;
    return unit < rows ? unit : rows;
}

// A group of experts on USDOT in two pool phases, whatever their number: gate and up
// of all of them as one row space, unit u = (expert, rows) over all of the expert's tokens, the activation in the unit,
// and the unit that completes a rotation block prepares its columns of the expert's down input; then all the downs.
// Expert j's tokens are the group's rows [first[j], first[j + 1]); its gate/up input rows start at in_row[j] of `in`.
// With reads in flight, the experts already in memory run first (both phases), then the rest once read (9).
static struct {
    const struct moe_c *c;
    unsigned count, rows, expert[MODEL_EXPERTS], first[MODEL_EXPERTS + 1], in_row[MODEL_EXPERTS], token[BLOCK];
    float weight[BLOCK];
    struct weight where[MODEL_EXPERTS];
    _Atomic uint32_t *pending[MODEL_EXPERTS];
    const struct activations *in;
    float (*xe)[MODEL_EXPERT_WIDTH];  // the experts' float inputs, by token (an MX4 matrix reads them)
#if MODEL_DFLASH
    bool direct[MODEL_EXPERTS];
#endif
    unsigned run[MODEL_EXPERTS], unit, units, block;  // the experts of the current phases
} group;
static struct activations group_x, group_in, group_down_in;  // the block's inputs, gathered inputs, down inputs
// The grouped products write with the collection's row stride. MODEL_HIDDEN sizes the backing buffers.
static float group_hidden[BLOCK * MODEL_HIDDEN], group_up[BLOCK * MODEL_HIDDEN];
static float group_down[BLOCK][MODEL_EXPERT_WIDTH];
static _Atomic unsigned group_ready[MODEL_EXPERTS][MODEL_HIDDEN / 4];

// One of the group's expert matrices on expert rows [r0, r0 + n), as quant_rows_at; an MX4 matrix (tech/mx4.h) reads the
// float inputs instead: its tokens' rows of the experts' input (gate, up) or the hidden rows (down).
static void group_rows(struct weight w, unsigned rows, const struct activations *in, unsigned in_row, unsigned r0,
                       unsigned n, float *y, unsigned begin, unsigned end, bool down)
{
#if MODEL_EXPERT_MX4
    if (w.bits == WEIGHT_MX4) {
        const unsigned F = group.c->experts->hidden;
        const float *x[BLOCK];
        for (unsigned t = 0; t < n; ++t) x[t] = down ? group_hidden + (size_t)(r0 + t) * F : group.xe[group.token[r0 + t]];
        mx4_rows(weight_base(w), rows, down ? F : MODEL_EXPERT_WIDTH, x, n, y, rows, begin, end);
        return;
    }
#endif
    (void)r0, (void)down;
    quant_rows_at(w, rows, in, in_row, n, y, begin, end);
}

static void group_gate_up(const struct phase *p, unsigned u)
{
    (void)p;
    const struct expert_collection *experts = group.c->experts;
    const unsigned F = experts->hidden, j = group.run[u / group.units], begin = u % group.units * group.unit;
    const unsigned end = begin + group.unit < F ? begin + group.unit : F;
    const unsigned r0 = group.first[j], n = group.first[j + 1] - r0;
    float *hidden = group_hidden + (size_t)r0 * F, *up = group_up + (size_t)r0 * F;
    const struct activations *input = group.in;
#if MODEL_DFLASH
    if (group.direct[j]) input = &group_x;
#endif
    if (MODEL_EXPERT_MATRICES == 2) {  // gate-free: up, then its activation in place
        group_rows(expert_matrix(experts, group.where[j], 1), F, input, group.in_row[j], r0, n, hidden, begin, end, false);
        for (unsigned t = 0; t < n; ++t) relu2_rows(hidden + (size_t)t * F + begin, end - begin, group.c->clamp);
    } else {
        group_rows(expert_matrix(experts, group.where[j], 0), F, input, group.in_row[j], r0, n, hidden, begin, end, false);
        group_rows(expert_matrix(experts, group.where[j], 1), F, input, group.in_row[j], r0, n, up, begin, end, false);
        for (unsigned t = 0; t < n; ++t)
            moe_activate(group.c, hidden + (size_t)t * F + begin, up + (size_t)t * F + begin, end - begin);
    }
    // The unit completing a rotation block prepares its columns of down's input (rounded first when down reads it so:
    // a block holds whole groups of 32, which MX4 downs read from group_hidden).
    const unsigned block = group.block, first = begin / block * block;
    if (atomic_fetch_add_explicit(group_ready[j] + begin / block, end - begin, memory_order_acq_rel) + (end - begin) == block)
        for (unsigned t = 0; t < n; ++t) {
            if (fp8_inputs && group.c->round_inputs) e4m3_blocks(hidden + (size_t)t * F + first, block);
            prepare_span(&group_down_in, hidden + (size_t)t * F, r0 + t, first, first + block);
        }
}

static void group_down_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned j = group.run[u / group.units], begin = u % group.units * group.unit;
    const unsigned end = begin + group.unit < MODEL_EXPERT_WIDTH ? begin + group.unit : MODEL_EXPERT_WIDTH;
    const unsigned r0 = group.first[j];
    group_rows(expert_matrix(group.c->experts, group.where[j], 2), MODEL_EXPERT_WIDTH, &group_down_in, r0, r0, group.first[j + 1] - r0,
               group_down[r0], begin, end, true);
}

// plan: the layer's experts entry in the prefetch plan (model_plan); the last down phase announces what follows it.
static void group_phases(unsigned plan, unsigned m, bool last)  // the experts group.run[0..m)
{
    if (!m) return;
    ++expert_stats.groups;
    const unsigned F = group.c->experts->hidden;
    unsigned gate_bits = 0, down_bits = 0;
    double bytes[2] = {0, 0}, flops[2] = {0, 0};
    for (unsigned i = 0; i < m; ++i) {
        const unsigned j = group.run[i], b = group.where[j].bits;
        const unsigned gate = projected_expert(b) ? expert_gate_width(b) : b;
        const unsigned down = projected_expert(b) ? expert_down_width(b) : b;
        gate_bits = gate > gate_bits ? gate : gate_bits;
        down_bits = down > down_bits ? down : down_bits;
        for (unsigned k = 0; k < F / group.block; ++k) atomic_store_explicit(group_ready[j] + k, 0, memory_order_relaxed);
        const double W = MODEL_EXPERT_WIDTH, gated = MODEL_EXPERT_MATRICES - 1;
        bytes[0] += gated * F * quant_row_bytes(gate, MODEL_EXPERT_WIDTH), bytes[1] += W * quant_row_bytes(down, F);
        const double n = group.first[j + 1] - group.first[j];  // the expert's tokens
        flops[0] += 2.0 * n * gated * F * W, flops[1] += 2.0 * n * W * F;
    }
    if (demand_trace.visit) {
        const uint64_t consume = demand_tick();
        for (unsigned i = 0; i < m; ++i) {
            struct demand_expert *d = demand_for(group.expert[group.run[i]]);
            if (d) d->consume = consume;
        }
    }
    group.unit = expert_unit((MODEL_EXPERT_MATRICES - 1) * quant_row_bytes(gate_bits, MODEL_EXPERT_WIDTH), F, group.block, gate_bits);
    group.units = (F + group.unit - 1) / group.unit;
    struct phase *p = next_phase();
    *p = (struct phase){.task = group_gate_up, .first = {m * group.units}, .task_bytes = bytes[0], .flops = flops[0]};
    const struct kscope outer = kscope_set(K_EXPERT_GATE_UP, gate_bits);  // the widest layout of the run's experts
    run_pool(p);
    kscope_set(K_EXPERT_DOWN, down_bits);
    group.unit = expert_unit(quant_row_bytes(down_bits, F), MODEL_EXPERT_WIDTH, 0, down_bits);
    group.units = (MODEL_EXPERT_WIDTH + group.unit - 1) / group.unit;
    p = next_phase();
    *p = (struct phase){.task = group_down_task, .first = {m * group.units}, .task_bytes = bytes[1], .flops = flops[1]};
    if (last) {
        upcoming = pool_after(plan, 1);
        announce(p);
    }
    run_pool(p);
    kscope = outer;
}

// The shared branch (moe_add_shared, below) depends only on the layer's input, so while a routed expert's read is
// still in flight it runs in the pool instead of the main thread waiting: moe_shared_arm (called by the generated
// block before moe_block) reserves its scratch while the layer holds no experts, since growing it later could shrink
// the expert tier under a slot being read; shared_ahead computes it before a blocking wait. The contribution is
// still added after every routed expert, in moe_add_shared, so the sums keep their order: the same bits.
// The SME path (MODEL_SME_SHARED) grows panels while it computes, so it stays after moe_block.
#if MODEL_MOE_SHARED_HIDDEN
static struct shared_job {
    const struct moe_c *c;
    const struct shared_moe_w *w;
    const float (*x)[MODEL_WIDTH];
    unsigned T;
    float *gate, *up, *down, *mix;
    enum { SHARED_NONE, SHARED_ARMED, SHARED_GPU, SHARED_DONE } state;
} shared_job;
static void shared_compute(void);
static bool shared_on_sme(unsigned T)
{
#if SME_PREFILL && MODEL_COMPACT_SHARED
    // On NEON, after an SME hyper read g32_product's workspace may still have to grow: run after moe_block releases slots.
    return use_sme && T >= sme_tokens;
#elif SME_PREFILL
    return sme_shared && use_sme && T >= sme_tokens;  // MODEL_SME_SHARED
#else
    (void)T;
    return false;
#endif
}

// While the read behind `ready` (1: in memory) is still in flight.
static void shared_ahead(_Atomic uint32_t *ready)
{
#if MODEL_COMPACT_SHARED
    if (shared_job.c && shared_job.c->shared_hidden > MODEL_WIDTH) return;
#endif
    if (shared_job.state == SHARED_ARMED && ready && !atomic_load_explicit(ready, memory_order_acquire) && !shared_on_sme(shared_job.T))
        shared_compute();
}
#else
#define shared_ahead(ready) ((void)(ready))
#endif

static unsigned expert_ready_first;
static unsigned expert_ready_batches;
static unsigned expert_coalesce_ns;

// Append newly ready experts and leave only outstanding reads in later.
static unsigned group_collect(unsigned *later, unsigned *waiting, unsigned ready)
{
    unsigned pending = 0;
    for (unsigned i = 0; i < *waiting; ++i) {
        const unsigned j = later[i];
        if (atomic_load_explicit(group.pending[j], memory_order_acquire)) group.run[ready++] = j;
        else later[pending++] = j;
    }
    *waiting = pending;
    return ready;
}

static unsigned group_ready_batch(unsigned *later, unsigned *waiting)
{
    unsigned ready = group_collect(later, waiting, 0);
    if (!expert_coalesce_ns || ready != 1 || !*waiting) return ready;
    const unsigned j = group.run[0];
    if (group.first[j + 1] - group.first[j] != 1) return ready;

    // Poll outside tier.lock. Stop on the first useful rescan, never extend the window.
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t elapsed;
    do {
        ready = group_collect(later, waiting, ready);
        elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    } while (ready == 1 && elapsed < expert_coalesce_ns);
    ++expert_stats.windows;
    expert_stats.merged += ready > 1;
    expert_stats.coalesce_ns += elapsed;
    expert_stats.wait_ms += elapsed / 1e6;
    return ready;
}

// Reads publish readiness under tier.lock. Recheck under the same lock before
// sleeping and after each wake, including completions outside this group.
static void expert_wait_any(const unsigned *later, unsigned waiting)
{
    const uint64_t mark = detail_start(), outside = kernel_begin();
    const double start = milliseconds();
    const uint64_t tick = demand_trace.visit ? demand_tick() : 0;
    pthread_mutex_lock(&tier.lock);
    unsigned i;
    for (;;) {
        for (i = 0; i < waiting; ++i)
            if (atomic_load_explicit(group.pending[later[i]], memory_order_acquire)) break;
        if (i < waiting) break;
        tier.waiting_any = true;
        check(!pthread_cond_wait(&tier.completed, &tier.lock), "expert completion wait failed");
    }
    tier.waiting_any = false;
    pthread_mutex_unlock(&tier.lock);
    ++expert_stats.multi_waits;
    expert_stats.bypasses += i != 0;
    struct demand_expert *d = demand_for(group.expert[later[i]]);
    if (d) d->wait_start = tick, d->wait_end = demand_tick();
    expert_stats.wait_ms += milliseconds() - start;
    detail_end(DETAIL_EXPERT_WAIT, mark);
    outside_end(OUT_SSD, outside);
}
#if MODEL_DFLASH
static void df_ahead(_Atomic uint32_t *ready);
#else
#define df_ahead(ready) ((void)(ready))
#endif

// Runs the group and adds its experts' outputs into out, expert by expert in id order (the C model's sums).
static void group_flush(unsigned plan, float (*out)[MODEL_EXPERT_WIDTH], bool last)
{
    if (!group.count) return;
    const signed char *signs;
    rotation_of(group.c->experts->hidden, &group.block, &signs);
    group_down_in.cols = group.c->experts->hidden, group_down_in.tokens = group.rows;
    group_down_in.residual = (RESIDUAL_INPUTS & INPUT_DOWN) != 0;
    unsigned m = 0, later[MODEL_EXPERTS], waiting = 0;
    if (demand_trace.visit) {
        const uint64_t eligible = demand_tick();
        for (unsigned j = 0; j < group.count; ++j) {
            struct demand_expert *d = demand_for(group.expert[j]);
            if (d) d->eligible = eligible;
        }
    }
    for (unsigned j = 0; j < group.count; ++j)
        if (!group.pending[j] || atomic_load_explicit(group.pending[j], memory_order_acquire)) group.run[m++] = j;
        else later[waiting++] = j;
    group_phases(plan, m, last && !waiting);
    if (waiting) shared_ahead(group.pending[later[0]]);  // the resident experts are done; reads are still in flight
    while (waiting) {
        if (expert_ready_first) {
            // New completions can run while the straggler reads. Keep the final addition in id order.
            const unsigned ready = group_ready_batch(later, &waiting);
            if (ready) {
                expert_ready_batches += waiting != 0;
                group_phases(plan, ready, last && !waiting);
                continue;
            }
        }
        df_ahead(group.pending[later[0]]);
        if (expert_ready_first) {
            if (expert_ready_first == 2 && waiting > 1) expert_wait_any(later, waiting);
            else expert_wait_record(group.pending[later[0]], demand_for(group.expert[later[0]]));
            continue;
        }
        for (unsigned i = 0; i < waiting; ++i) {
            const unsigned j = later[i];
            expert_wait_record(group.pending[j], demand_for(group.expert[j]));
            group.run[i] = j;
        }
        group_phases(plan, waiting, last);
        break;
    }
    for (unsigned j = 0; j < group.count; ++j)
        for (unsigned r = group.first[j]; r < group.first[j + 1]; ++r) expert_add(out[group.token[r]], group_down[r], group.weight[r]);
    group.count = group.rows = 0;
}

// One observed successor per application. The same stored layer can have different successors on different visits.
struct route_forecast {
    unsigned source, count, experts[MOE_K];
};
static struct {
    struct route_forecast *rows, *pending;
    const struct moe_w *target;
    const struct expert_collection *collection;
    unsigned layer, source, requested;
    uint64_t predictions, matches;
    bool history;
} forecast;

static void open_expert_forecasts(void)
{
    forecast.history = tier.skip == 0 && (tier.prefetch || adaptive_experts.enabled) && tier.count && setting("PREFETCH_HISTORY", 0, 1);
}

static void reserve_expert_forecasts(void)
{
    // expert_fit has already activated slots if other work needed room from a fully mapped prefix.
    if (!forecast.history || !tier.active || forecast.rows) return;
    if (adaptive_experts.enabled && !adaptive_experts.explicit_depth && !expert_tuning.depth
        && expert_prefetch_basis(&expert_tuning, expert_effective_bytes(), expert_active_equivalent(), false) == EXPERT_PREFETCH_TUNED) return;
    const size_t bytes = MODEL_PLAN * sizeof(*forecast.rows), floor = MOE_K * (size_t)MODEL_EXPERT_SLOT_BYTES;
    if (memory.bounded) {
        const size_t room = memory_room();
        if (room < floor || room - floor < page_bytes(bytes)) return;
    }
    // Charging workspace can shrink the expert tier. Do it before a batch acquires its weights.
    forecast.rows = calloc(MODEL_PLAN, sizeof(*forecast.rows));
    if (forecast.rows) memory_charge(bytes);
}

static void forget_expert_forecasts(void)
{
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (expert_scheduler.enabled) expert_scheduler_reset();
#endif
    forecast.pending = NULL;
    adaptive_experts.predicted.count = 0;
    if (forecast.rows) memset(forecast.rows, 0, MODEL_PLAN * sizeof(*forecast.rows));
}

static void observe_successor(const struct moe_c *c, const struct moe_w *weights, unsigned layer,
                              unsigned T, const struct route *actual)
{
    struct route_forecast *row = forecast.pending;
    if (!row) return;
    forecast.pending = NULL;
    if (T != 1 || weights != forecast.target || layer != forecast.layer || c->experts != forecast.collection) return;
    forecast.predictions += forecast.requested;
    for (unsigned i = 0; i < forecast.requested; ++i)
        for (unsigned k = 0; k < c->top_k; ++k)
            if (row->experts[i] == actual->expert[k]) { ++forecast.matches; break; }
    row->source = forecast.source;
    row->count = c->top_k;
    memcpy(row->experts, actual->expert, row->count * sizeof(*row->experts));
}

// Next-application prefetch (decode): the next MoE application's router (next: its weights, NULL when there is
// none; next_layer: its stored layer, which a loop takes back to its start) on this layer's FFN input predicts its
// experts; the service reads the cold ones of the first MODEL_PREFETCH of them into free slots now, behind this layer's
// own reads, so that they overlap this layer's experts and the next attention.
static void prefetch_next(const struct moe_c *c, const struct moe_w *next, unsigned next_layer, const float *x,
                          unsigned plan, unsigned first_expert, unsigned spare_slots)
{
    if ((!tier.prefetch && !adaptive_experts.enabled) || !tier.count || !next) return;
    const unsigned limit = expert_prefetch_limit(spare_slots);
    if (!limit) return;
    if (forecast.history) {
        if (!adaptive_experts.enabled && (memory.level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))) return;
        if (forecast.rows) {
            struct route_forecast *row = forecast.rows + plan;
            forecast.pending = row;
            forecast.target = next;
            forecast.collection = c->experts;
            forecast.layer = next_layer;
            forecast.source = first_expert;
            forecast.requested = 0;
            if (row->count && row->source == first_expert) {
                const unsigned n = limit < row->count ? limit : row->count;
                forecast.requested = n;
                prefetch_experts(c->experts, next_layer, row->experts, n);
                return;
            }
        }
    }
    struct route r;
    route_token(c, next, next_layer, x, true, &r);
    prefetch_experts(c->experts, next_layer, r.expert, limit < c->top_k ? limit : c->top_k);
}

#ifdef MODEL_EXPERT_SCHEDULE_V1
static bool expert_scheduler_begin(const struct moe_c *config, const struct moe_w *weights, unsigned layer,
                                   unsigned plan, unsigned T, const struct route *actual)
{
    if (!expert_scheduler.decode) return false;
    const struct expert_collection *c = config->experts;
    const unsigned top = config->top_k;
    const unsigned visit = plan < MODEL_PLAN ? model_expert_visit_at_plan[plan] : 0;
    if (T != 1 || !visit || c->base || c->count != MODEL_EXPERTS ||
        model_expert_visits[visit - 1].entry_base != expert_entry(c, layer, 0)) {
        if (expert_scheduler.previous) expert_scheduler_reset();
        return false;
    }
    const struct expert_visit *v = model_expert_visits + visit - 1;
    const unsigned previous = expert_scheduler.previous;
    const unsigned source = expert_scheduler.leading;
    typeof(expert_scheduler.routes[0]) *r = expert_scheduler.routes + visit - 1;
    const bool consecutive = previous && model_expert_visits[previous - 1].next + 1 == visit;
    if (consecutive) {
        const uint64_t now = mach_absolute_time();
        const double interval = (double)(now - expert_scheduler.previous_end);
        const double cadence = interval / expert_visit_distance(previous, visit);
        expert_scheduler.ticks_per_run = expert_average(expert_scheduler.ticks_per_run, cadence);
        r->arrival_ticks = expert_average(r->arrival_ticks, interval);
        for (unsigned i = 0; i < r->predicted_count; ++i) {
            bool matched = false;
            for (unsigned j = 0; j < top; ++j) matched |= r->predicted[i] == actual->expert[j];
            double *hits = &r->hits[r->method][i], *trials = &r->trials[r->method][i];
            // Bounded, decayed sample counts keep observations relevant as routing changes.
            *hits = 0.875 * *hits + matched;
            *trials = 0.875 * *trials + 1;
        }
        r->predicted_count = 0;
        r->source = source, r->count = top;
        memcpy(r->experts, actual->expert, top * sizeof(*r->experts));
    } else if (previous) expert_scheduler_reset();
    r->config = config, r->weights = weights;

    ++expert_scheduler.metrics.visits;
    expert_scheduler.visit = visit;
    // After initialization, only the group just visited advances its next-use cursor.
    if (!consecutive) {
        memset(expert_scheduler.next_group, 0, sizeof(expert_scheduler.next_group));
        for (unsigned at = v->next; at + 1 != visit; at = model_expert_visits[at].next) {
            const unsigned group = model_expert_visits[at].entry_base / MODEL_EXPERTS;
            if (!expert_scheduler.next_group[group]) expert_scheduler.next_group[group] = at + 1;
        }
    }
    expert_scheduler.next_group[layer] = v->next_same + 1;
    return true;
}

static double expert_prefetch_value(double probability, double service, double window, double dispatch, double eviction)
{
    const double overlap = fmin(service, fmax(0, window - dispatch));
    const double overhang = service - overlap;
    // Unused reads spend device time; any service left at the deadline can slow the next demand.
    return probability * overlap - (1 - probability) * service - overhang - eviction;
}

static void expert_scheduler_end(const struct expert_collection *experts, const float *x, unsigned first_expert)
{
    const unsigned visit = expert_scheduler.visit, next = model_expert_visits[visit - 1].next + 1;
    const unsigned layer = model_expert_visits[next - 1].layer;
    const uint64_t end = mach_absolute_time();
    expert_scheduler.previous = visit, expert_scheduler.previous_end = end, expert_scheduler.leading = first_expert;
    typeof(expert_scheduler.routes[0]) *r = expert_scheduler.routes + next - 1;
    const unsigned level = atomic_load_explicit(&memory.level, memory_order_relaxed);
    if (tier.active <= MOE_K || (level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))) goto done;
    // The batch used at most K slots. Keep demand's K-slot floor unencumbered by speculative I/O.
    if (!expert_prefetch_limit(tier.active - MOE_K)) goto done;

    struct route routed;
    const bool history = forecast.history && r->count && r->source == first_expert;
    if (!r->config || r->config->experts != experts) goto done;
    if (!history) route_token(r->config, r->weights, layer, x, true, &routed);
    const unsigned *predicted = history ? r->experts : routed.expert;
    const unsigned candidates = history ? r->count : r->config->top_k;
    r->predicted_count = candidates, r->method = history;
    memcpy(r->predicted, predicted, candidates * sizeof(*r->predicted));

    pthread_mutex_lock(&tier.lock);
    const bool busy = tier.inflight || expert_scheduler.job;
    const unsigned samples = expert_scheduler.samples;
    const double dispatch = expert_scheduler.dispatch_ticks, per_byte = expert_scheduler.ticks_per_byte;
    pthread_mutex_unlock(&tier.lock);
    if (busy) { ++expert_scheduler.metrics.denied_busy; goto done; }
    if (!samples || !per_byte || !expert_scheduler.ticks_per_run) goto done;

    const double due = r->arrival_ticks > 0 ? r->arrival_ticks :
                       expert_scheduler.ticks_per_run * expert_visit_distance(visit, next);
    const double window = due - (mach_absolute_time() - end);
    unsigned best = UINT_MAX;
    int slot = -1;
    double value = 0;
    int victim[EXPERT_CLASSES];  // the replacement slot per class of candidate (-2: not looked up yet)
    for (unsigned i = 0; i < EXPERT_CLASSES; ++i) victim[i] = -2;
    for (unsigned i = 0; i < candidates; ++i) {
        const unsigned e = predicted[i];
        if (expert_resident(experts, layer, e)) continue;
        const unsigned class = tier.entry_class[expert_entry(experts, layer, e)];
        if (victim[class] == -2) victim[class] = victim_slot_for(experts, true, false, class);
        if (victim[class] < 0) continue;  // no slot to read it into
        ++expert_scheduler.metrics.considered;
        const double evict = expert_slot_cost(experts, (unsigned)victim[class]) * per_byte;
        const double service = expert_transfer_bytes(experts, expert_extent(experts, layer, e)) * per_byte;
        // Beta(1,1) prior per predictor and rank. Router mixing weights are not probabilities of future use.
        const double probability = (1 + r->hits[r->method][i]) / (2 + r->trials[r->method][i]);
        const double gain = expert_prefetch_value(probability, service, window, dispatch, evict);
        if (gain > value) best = e, value = gain, slot = victim[class];
        else if (gain <= 0) ++expert_scheduler.metrics.denied_value;
    }
    if (best != UINT_MAX) {
        assign_slot((unsigned)slot, experts, layer, best);
        tier.fetched[slot] = true;
        read_slot((unsigned)slot, experts, expert_extent(experts, layer, best), true, NULL);
    }
done:
    expert_scheduler.visit = 0;
}
#endif

#if MODEL_GPU_HYBRID
static struct gpu_expert_input expert_gpu_input(const struct activations *in, unsigned tokens, const unsigned *select)
{
    return (struct gpu_expert_input){in->q[0], in->r[0], in->scale[0], in->sums[0], in->rest[0], select,
                                    in->tokens, tokens, in->cols, MAX_COLS, MAX_COLS / QUANT_GROUP,
                                    in->residual, CENTERED_CORRECTION};
}

// Two ready neighbours in the same acquired batch. Each phase writes disjoint rows.
// Keep the host activation boundary and publish neither result on any failure.
static bool expert_gpu_pair(const struct moe_c *c, const struct weight *slots, const unsigned *tokens,
                            unsigned n, unsigned m, float *hidden, float *up, float *down)
{
    const unsigned F = c->experts->hidden;
    struct gpu_expert_input in[] = {expert_gpu_input(&group_x, n, tokens), expert_gpu_input(&group_x, m, tokens + n)};
    struct gpu_expert_matrix gate_up[4], projection[2];
    for (unsigned j = 0; j < 2; ++j) {
        const struct weight g = expert_matrix(c->experts, slots[j], 0), u = expert_matrix(c->experts, slots[j], 1),
                            d = expert_matrix(c->experts, slots[j], 2);
        size_t start = j ? n : 0;
        gate_up[2*j] = (struct gpu_expert_matrix){weight_base(g), hidden + start * F, F, g.bits};
        gate_up[2*j+1] = (struct gpu_expert_matrix){weight_base(u), up + start * F, F, u.bits};
        projection[j] = (struct gpu_expert_matrix){weight_base(d), down + start * MODEL_WIDTH, MODEL_WIDTH, d.bits};
    }
    if (!gpu_hybrid_expert_groups(in, gate_up, 2, 2)) return false;
    expert_activate(c, hidden, up, n + m, F);
    quant_prepare(&group_down_in, hidden, F, n + m, (RESIDUAL_INPUTS & INPUT_DOWN) != 0);
    in[0] = expert_gpu_input(&group_down_in, n, NULL);
    in[1] = expert_gpu_input(&group_down_in, m, NULL);
    in[1].q = group_down_in.q[n], in[1].r = group_down_in.r[n];
    in[1].scale = group_down_in.scale[n], in[1].sum = group_down_in.sums[n], in[1].rest = group_down_in.rest[n];
    in[1].rows = m;
    return gpu_hybrid_expert_groups(in, projection, 1, 2);
}

// The expert has an acquired slot (or a live mapped extent) before staging. Keep the CPU nonlinear activation and
// quantized down preparation. No contributions enter the residual until all slices have completed successfully.
static bool expert_gpu(const struct moe_c *c, struct weight gate, const unsigned *token, unsigned n, unsigned capacity,
                       float *hidden, float *up, float *down)
{
    const unsigned F = c->experts->hidden;
    const struct weight gate_w = expert_matrix(c->experts, gate, 0), up_w = expert_matrix(c->experts, gate, 1),
                        down_w = expert_matrix(c->experts, gate, 2);
    for (unsigned first = 0; first < n; first += capacity) {
        const unsigned T = n - first < capacity ? n - first : capacity;
        const struct gpu_expert_input input = expert_gpu_input(&group_x, T, token + first);
        const struct gpu_expert_matrix gate_up[] = {{weight_base(gate_w), hidden, F, gate_w.bits},
                                                    {weight_base(up_w), up, F, up_w.bits}};
        if (!gpu_hybrid_expert_project(&input, gate_up, 2)) return false;
        expert_activate(c, hidden, up, T, F);
        quant_prepare(&group_down_in, hidden, F, T, (RESIDUAL_INPUTS & INPUT_DOWN) != 0);
        const struct gpu_expert_input next = expert_gpu_input(&group_down_in, T, NULL);
        const struct gpu_expert_matrix projection = {weight_base(down_w), down + (size_t)first * MODEL_WIDTH, MODEL_WIDTH, down_w.bits};
        if (!gpu_hybrid_expert_project(&next, &projection, 1)) return false;
    }
    return true;
}
#endif

// The expert layer of T tokens: the router (by rows in large decode routers, by tokens or BF16 panels in prefill),
// then the chosen experts in id
// order, read as the slots allow (issue_experts). Experts with TUNE_SME_TOKENS or more tokens run one by one on SME
// (gate/up and down as a dense FFN's phases); the others gather into groups of up to BLOCK rows (group_flush).
#ifdef MODEL_TEST_REFIT_TRACE
static void trace_refit_routes(unsigned layer, unsigned T, const float *x, const struct route *routes, unsigned K)
{
    static bool opened;
    static FILE *out;
    if (!opened) {
        const char *path = getenv("MODELC_TEST_REFIT_TRACE_FILE");
        opened = true;
        if (path) check((out = fopen(path, "wb")) != NULL, "cannot write refit fixture trace");
    }
    if (!out) return;
    const uint32_t header[] = {layer, T};
    check(fwrite(header, sizeof(header), 1, out) == 1 && fwrite(x, sizeof(float) * MODEL_WIDTH, T, out) == T,
          "cannot write refit fixture inputs");
    for (unsigned t = 0; t < T; ++t)
        check(fwrite(routes[t].expert, sizeof(unsigned), K, out) == K, "cannot write refit fixture choices");
}
#endif

#ifdef MODEL_EXPERT_SCHEDULE_V1
// Only bindings observed on an earlier token may supply the next visit's router. No expert read is issued.
static void probe_successor_router(const struct moe_c *c, const struct moe_w *w, const struct moe_w *next,
                                   unsigned next_layer, const float *x)
{
    struct demand_moe *v = demand_trace.visit;
    v->config = c;
    v->weights = w;
    const unsigned visit = model_expert_visit_at_plan[v->plan];
    if (!visit || !next || demand_trace.visit_count < MODEL_EXPERT_VISITS) return;
    const struct expert_visit *src = &model_expert_visits[visit - 1];
    const struct expert_visit *dst = &model_expert_visits[src->next];
    if (dst->run <= src->run || dst->layer != next_layer) return;
    const struct demand_moe *last = &demand_trace.visits[demand_trace.visit_count - MODEL_EXPERT_VISITS];
    if (last->position + 1 != v->position || last->plan != dst->plan || last->weights != next ||
        !last->config || last->config->experts != c->experts) return;

    struct route predicted;
    v->early_start = demand_tick();
    route_token(last->config, next, next_layer, x, true, &predicted);
    v->early_end = demand_tick();
    v->next_plan = dst->plan;
    v->early_count = last->config->top_k;
    for (unsigned i = 0; i < v->early_count; ++i) {
        const unsigned e = predicted.expert[i];
        v->early_ids[i] = e;
        v->cold_bytes[i] = expert_resident(c->experts, next_layer, e) ? 0 :
            expert_transfer_bytes(c->experts, expert_extent(c->experts, next_layer, e));
    }
}
#endif

// MODEL_ROUTE_DUMP=FILE (research capture, decode only): per MoE application a record of u32 plan, layer, K, then K u16
// experts, K f32 weights and the FFN input row as MODEL_WIDTH f16 values. It feeds offline expert-lookahead studies.
static void route_dump_write(unsigned plan, unsigned layer, unsigned K, const struct route *r, const float *x)
{
    static FILE *file;
    static bool opened;
    if (!opened) {
        opened = true;
        const char *path = getenv("MODEL_ROUTE_DUMP");
        if (path) check((file = fopen(path, "ab")) != NULL, "MODEL_ROUTE_DUMP: cannot open the file");
    }
    if (!file) return;
    uint16_t ids[MOE_K];
    __fp16 row[MODEL_WIDTH];
    for (unsigned k = 0; k < K; ++k) ids[k] = (uint16_t)r->expert[k];
    for (unsigned i = 0; i < MODEL_WIDTH; ++i) row[i] = (__fp16)x[i];
    const uint32_t header[] = {plan, layer, K};
    check(fwrite(header, sizeof(header), 1, file) == 1 && fwrite(ids, sizeof(*ids), K, file) == K &&
          fwrite(r->weight, sizeof(*r->weight), K, file) == K && fwrite(row, sizeof(row[0]), MODEL_WIDTH, file) == MODEL_WIDTH,
          "MODEL_ROUTE_DUMP: write failed");
    fflush(file);
}

// A block's routes by expert: one stable list per expert of the (token, weight) pairs that chose it, token order then rank,
// from one pass over the routes and the histogram's prefix sums, instead of one scan of every route per expert. The same
// pairs in the same order as the scan.
static struct {
    unsigned start[MODEL_EXPERTS + 1], token[BLOCK * MOE_K];
    float weight[BLOCK * MOE_K];
} route_list;

// Count the ordered routes, including the end of long prefill blocks. With room
// for only one or two tokens of experts, favor recent hits over prompt totals.
static void recent_uses(const struct expert_collection *c, unsigned layer, const struct route *routes,
                        unsigned T, unsigned K)
{
    if (!tier.decay) return;
    const double rounds = (double)tier.active / (K * c->layers);
    const double fade = pow(tier.decay, 10.0 / fmin(10.0, fmax(1.0, rounds)));
    const double old = pow(fade, T);
    for (unsigned e = 0; e < c->count; ++e) tier.score[expert_entry(c, layer, e)] *= old;
    double weight = 1;
    for (unsigned t = T; t-- > 0; weight *= fade)
        for (unsigned k = 0; k < K; ++k)
            tier.score[expert_entry(c, layer, routes[t].expert[k])] += weight;
}

static void route_lists_build(const struct route *routes, unsigned T, unsigned K, const unsigned *tokens, unsigned E)
{
    unsigned fill[MODEL_EXPERTS];
    route_list.start[0] = 0;
    for (unsigned e = 0; e < E; ++e) fill[e] = route_list.start[e], route_list.start[e + 1] = route_list.start[e] + tokens[e];
    for (unsigned t = 0; t < T; ++t)
        for (unsigned k = 0; k < K; ++k) {
            const unsigned at = fill[routes[t].expert[k]]++;
            route_list.token[at] = t, route_list.weight[at] = routes[t].weight[k];
        }
}

// Expert e's rows: how many, and their tokens and weights.
static unsigned route_rows(unsigned e, const unsigned **token, const float **weight)
{
    *token = route_list.token + route_list.start[e], *weight = route_list.weight + route_list.start[e];
    return route_list.start[e + 1] - route_list.start[e];
}

// Each BF16 router token's selection (moe_select) reads and writes only its own logits row and route: token ranges in
// the pool give the bits of the loop on main. Under 16 tokens stays on main.
#define ROUTE_SPAN_TOKENS 16
static struct {
    const struct moe_c *c;
    unsigned layer;
    float *logits;
    const float *bias;
    struct route *routes;
} route_select_job;

static void route_select_span(void *context, unsigned first, unsigned last)
{
    (void)context;
    const struct moe_c *c = route_select_job.c;
    for (unsigned t = first; t < last; ++t)
        moe_select(c, route_select_job.layer, route_select_job.logits + (size_t)t * c->experts->count, route_select_job.bias,
                   route_select_job.routes + t);
}

// quant_prepare of the experts' input into group_x, token ranges in the pool: a token's row is prepared on its own
// (prepare_span), so the bytes are those of the loop on main, where fewer than EXPERT_SPAN_ROWS tokens stay.
static void expert_quant_span(void *context, unsigned first, unsigned last)
{
    const float *x = context;
    for (unsigned t = first; t < last; ++t) prepare_span(&group_x, x + (size_t)t * MODEL_EXPERT_WIDTH, t, 0, MODEL_EXPERT_WIDTH);
}

static void expert_quant(float *x, unsigned T, bool residual)
{
    if (T < EXPERT_SPAN_ROWS) {
        quant_prepare(&group_x, x, MODEL_EXPERT_WIDTH, T, residual);
        return;
    }
    check(T <= BLOCK, "invalid quantized input");
    group_x.cols = MODEL_EXPERT_WIDTH, group_x.tokens = T, group_x.residual = residual;
    const struct kscope outer = kscope_set(K_OTHER, 0);
    span_run(expert_quant_span, x, T, EXPERT_SPAN_ROWS);
    kscope = outer;
}

#if MODEL_GPU_HYBRID
// MODEL_GPU_BATCH: the whole visit in one Metal command, once its reads have landed. A plain SwiGLU gives the CPU's bits, a
// softcapped one its values up to int8 roundings. False, with out untouched, leaves the visit to the CPU: an expert kept as
// a table, MX4 or 5 to 8 bits, a visit SME would share, memory pressure, or a range Metal cannot map.
static bool expert_batch(const struct moe_c *c, const unsigned *used, const struct weight *where, _Atomic uint32_t *const *pending,
                         unsigned count, unsigned T, const float *x, float *out)
{
    if (!gpu_batch.visit || T > METAL_BATCH_TOKENS || metal_pressure() || demand_trace.visit || (fp8_inputs && c->round_inputs)) return false;
#if SME_PREFILL
    if (use_sme && T >= sme_tokens) return false;
#endif
    struct gpu_batch_expert visit[METAL_BATCH_TOKENS * MOE_K];
    for (unsigned i = 0; i < count; ++i) {
        struct weight part[3];
        for (unsigned j = 0; j < 3; ++j) {
            part[j] = expert_matrix(c->experts, where[i], j);
            if (part[j].bits < 2 || part[j].bits > 4) return false;
        }
        visit[i] = (struct gpu_batch_expert){weight_base(part[0]), weight_base(part[1]), weight_base(part[2]),
                                             part[0].bits, part[1].bits, part[2].bits, 0, NULL, NULL};
        visit[i].tokens = route_rows(used[i], &visit[i].token, &visit[i].weight);
    }
    if (!gpu_batch.bound) {
        gpu_batch.bound = (!tier.prefix_bytes || gpu_batch.bind(tier.prefix, tier.prefix_bytes))
                          && (!tier.active || gpu_batch.bind(tier.slots, slot_at(tier.active)));
        if (!gpu_batch.bound) {
            gpu_batch.bind(NULL, 0), gpu_batch.visit = NULL;
            fputs("metal: the experts in memory do not fit a Metal buffer; batched expert visits use the CPU\n", stderr);
            return false;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        shared_ahead(pending[i]);
        df_ahead(pending[i]);
        expert_wait(pending[i]);
    }
    gpu_batch.softcap(c->gate_cap, c->up_cap);
    if (!gpu_batch.visit(visit, count, T, x, out)) return false;
    ++gpu_batch.visits;
    return true;
}
#endif

// Decode reads the next layer's predicted experts ahead (prefetch_next). MODEL_SKIP=tau (decode, off by default; it
// changes the output): a chosen expert that would be read from the SSD and whose weight is below tau is dropped and the
// others renormalized (11). plan: the op's entry in model_plan (its experts, unknown before routing). x: the router's
// input rows; xe: the experts' (a latent MoE's latent, else x); out: the experts' weighted sum, at their width.
static void moe_experts(const struct moe_c *c, const struct moe_w *w, const struct moe_w *next, unsigned next_layer, unsigned layer,
                        float (*x)[MODEL_WIDTH], float (*xe)[MODEL_EXPERT_WIDTH], unsigned T, float (*out)[MODEL_EXPERT_WIDTH],
                        float (*hidden)[MODEL_HIDDEN], float (*up)[MODEL_HIDDEN], unsigned plan)
{
    static struct route routes[BLOCK];
#if SME_PREFILL
    float (*const gathered)[MODEL_EXPERT_WIDTH] = expert_scratch.gathered;
    static float down[BLOCK][MODEL_EXPERT_WIDTH];
#else
    static float gathered[BLOCK][MODEL_EXPERT_WIDTH], down[BLOCK][MODEL_EXPERT_WIDTH];
#endif
    const struct expert_collection *experts = c->experts;
    const unsigned E = experts->count, F = experts->hidden;
    const uint64_t demand_enter = demand_trace.decode ? demand_tick() : 0;
    if (T == 1) route_token(c, w, layer, x[0], true, routes);
    else if (c->bf16_router) {  // a BF16 router: one product for the block (SME from sme_tokens), then each token's choice
        static float logits[BLOCK][MODEL_EXPERTS];
        const unsigned rows = E;
        float *y = logits[0];
        const struct kscope outer = kscope_set(K_ROUTER, KBITS_BF16);
        bf16_multiply(1, &w->router, &rows, &y, x[0], MODEL_WIDTH, T);
        kscope = outer;
        const float *bias = w->bias == SIZE_MAX ? NULL : vector_f32(w->bias);
        route_select_job = (typeof(route_select_job)){c, layer, logits[0], bias, routes};
        const struct kscope selecting = kscope_set(K_ROUTER, KBITS_BF16);
        span_run(route_select_span, NULL, T, ROUTE_SPAN_TOKENS);
        kscope = selecting;
    } else {
        moe.c = c, moe.w = w, moe.layer = layer, moe.x = x[0], moe.routes = routes;
        struct phase *p = next_phase();
        *p = (struct phase){.task = route_task, .first = {T}};
        const struct kscope outer = kscope_set(K_ROUTER, 0);
        run_pool(p);
        kscope = outer;
    }
#ifdef MODEL_TEST_REFIT_TRACE
    trace_refit_routes(layer, T, x[0], routes, c->top_k);
#endif
    observe_successor(c, w, layer, T, routes);
    speculation_resolve(experts, layer, T == 1 ? routes[0].expert : NULL, c->top_k);
#ifdef MODEL_EXPERT_SCHEDULE_V1
    const bool scheduled = expert_scheduler_begin(c, w, layer, plan, T, routes);
#else
    const bool scheduled = false;
#endif
    unsigned K = c->top_k;
    if (T == 1 && tier.skip > 0) {  // drop cold low-weight experts; the first (largest weight) always stays
        struct route *r = routes;
        float kept = 0;
        K = 0;
        for (unsigned k = 0; k < c->top_k; ++k)
            if (!k || r->weight[k] >= tier.skip || expert_resident(experts, layer, r->expert[k]))
                r->expert[K] = r->expert[k], kept += r->weight[K++] = r->weight[k];
            else ++expert_stats.skipped;
        for (unsigned k = 0; K < c->top_k && k < K; ++k) r->weight[k] /= kept;
    }
    if (demand_enter) {
        check(T == 1, "demand trace requires one-token decode");
        demand_route(demand_enter, plan, layer, routes[0].expert, K);
    }
    if (bench_routes) {
        const uint32_t header[] = {plan, layer, T, K};
        bench_route_write(header, sizeof(header));
        uint8_t chosen[MOE_K];
        for (unsigned t = 0; t < T; ++t) {
            for (unsigned k = 0; k < K; ++k) chosen[k] = (uint8_t)routes[t].expert[k];
            bench_route_write(chosen, K);
        }
    }
    if (T == 1) route_dump_write(plan, layer, K, routes, x[0]);
    memset(out, 0, (size_t)T * MODEL_EXPERT_WIDTH * sizeof(float));
    unsigned tokens[MODEL_EXPERTS] = {0}, used[MODEL_EXPERTS], count = 0, loaded = 0;
    struct weight where[MODEL_EXPERTS];
    _Atomic uint32_t *pending[MODEL_EXPERTS];
    for (unsigned t = 0; t < T; ++t)
        for (unsigned k = 0; k < K; ++k) {
            const unsigned e = routes[t].expert[k];
#if MODEL_DFLASH
            if (verify_batch.active && !tokens[e]) {
                ++verify_batch.unique;
                if ((verify_batch.marginal || verify_batch.meter_reads) && !expert_resident(experts, layer, e)) {
                    const struct weight w = expert_extent(experts, layer, e);
                    if (w.bits) verify_batch.cold[t] += expert_transfer_bytes(experts, w);
                }
            }
#endif
            ++tokens[e];
        }
#if MODEL_DFLASH
    if (verify_batch.active) verify_batch.routes += T * K;
#endif
    for (unsigned e = 0; e < E; ++e)
        if (tokens[e]) used[count++] = e;
    route_lists_build(routes, T, K, tokens, E);
#if SME_PREFILL
    // Panel growth can release cache pages. Reserve both shapes while this layer holds no experts.
    if (memory.bounded && use_sme && !sme_fused && T >= sme_tokens)
        for (unsigned i = 0; i < count; ++i)
            if (tokens[used[i]] >= sme_tokens) {
                sme_panel_reserve((MODEL_EXPERT_MATRICES - 1) * F, MODEL_EXPERT_WIDTH, sme_input_spans(MODEL_EXPERT_WIDTH));
                sme_panel_reserve(MODEL_EXPERT_WIDTH, F, sme_input_spans(F));
                break;
            }
#endif
    tier.ahead = tier.decay > 0 && T * K >= E ? expert_entry(experts, layer + 1, 0) : 0;  // enough tokens to use most of a layer
    if (expert_recent) recent_uses(experts, layer, routes, T, K);
    else count_uses(experts, layer, tokens, T);
    const bool residual = (RESIDUAL_INPUTS & INPUT_GATE_UP) != 0;
#if SME_PREFILL
    // Every token routed to an SME expert, rotated and quantized once for all the experts of this visit. Their gate/up is
    // the fused phase (sme_fused, whole 32-row panels), the one that takes a placed input.
    const bool act_reuse = MODEL_EXPERT_MATRICES == 3 && sme_fused && use_sme && F % 32 == 0 && T >= sme_tokens;
    if (act_reuse) {
        static unsigned list[BLOCK];
        unsigned needed = 0;
        for (unsigned t = 0; t < T; ++t)
            for (unsigned k = 0; k < K; ++k)
                if (tokens[routes[t].expert[k]] >= sme_tokens) {
                    list[needed++] = t;
                    break;
                }
        if (needed) {
            sme_shape(&fused_input, MODEL_EXPERT_WIDTH, 1, !(sme_int16 & INPUT_GATE_UP));
            expert_prepare_job.x = xe, expert_prepare_job.list = list;
            const struct kscope outer = kscope_set(K_OTHER, 0);
            span_run(expert_prepare_span, NULL, needed, 4);
            kscope = outer;
        }
    }
#endif
    group.c = c, group.xe = xe;
    group.in = T == 1 ? &group_x : &group_in;
    group_in.cols = MODEL_EXPERT_WIDTH, group_in.residual = residual;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned e = used[i];
        if (i == loaded) {
            group_flush(plan, out, false);  // the next batch may take its slots
            const struct expert_batch batch = issue_experts(experts, layer, used + i, count - i, where + i, pending + i,
                                                           !i && T == 1 && next && !scheduled);
            loaded += batch.count;
            if (!i) {
                // Preparing activations uses fixed storage and can run while the first expert reads are in flight.
                if (!scheduled && T == 1 && batch.spare_slots) prefetch_next(c, next, next_layer, x[0], plan, routes[0].expert[0], batch.spare_slots);
#if MODEL_GPU_HYBRID
                if (loaded == count && expert_batch(c, used, where, pending, count, T, xe[0], out[0])) break;
#endif
                const uint64_t mark = detail_start();
                expert_quant(xe[0], T, residual);
                detail_end(DETAIL_QUANT, mark);
            }
        }
        // A mixed descriptor (also one whose ternary matrix makes the slot layout a scalar 2-bit one) is off the GPU path.
        const bool mixed = projected_expert(expert_extent(experts, layer, e).bits);
        (void)mixed;
#if SME_PREFILL
        const bool expert_sme = use_sme && tokens[e] >= sme_tokens && where[i].bits != WEIGHT_MX4;  // MX4: NEON (tech/mx4.h)
#elif MODEL_GPU_HYBRID
        const bool expert_sme = false;
#endif
#if MODEL_GPU_HYBRID
        // Metal takes scalar affine extents. Mixed widths use NEON, and token groups using SME keep that arithmetic.
        // Gate-free and latent experts are not in the Metal expert kernels yet.
        const unsigned capacity = MODEL_EXPERT_MATRICES == 3 && MODEL_EXPERT_WIDTH == MODEL_WIDTH && hybrid_prefill
                                  && (hybrid_ops & HYBRID_EXPERT) ? gpu_hybrid_expert_capacity() : 0;
        if (capacity && !expert_sme && !mixed && T > 1 && (tokens[e] >= 2 || hybrid_verifying)
            && F <= MODEL_HIDDEN && F % QUANT_GROUP == 0
            && where[i].bits >= 2 && where[i].bits <= 4) {
            group_flush(plan, out, false);
            const unsigned *rows_token;
            const float *rows_weight;
            const unsigned n = route_rows(e, &rows_token, &rows_weight);
            shared_ahead(pending[i]);
            df_ahead(pending[i]);
            expert_wait(pending[i]);
            // The route lists are contiguous in the same ascending expert order as used[].
            // Never delay an eligible dispatch to wait for a second expert.
            if (gpu_hybrid_expert_batching() && i + 1 < loaded) {
                const unsigned next_id = used[i + 1], m = tokens[next_id];
                if ((m >= 2 || hybrid_verifying) && n + m <= capacity && !projected_expert(expert_extent(experts, layer, next_id).bits)
                    && where[i + 1].bits >= 2 && where[i + 1].bits <= 4
                    && (!pending[i + 1] || atomic_load_explicit(pending[i + 1], memory_order_acquire))
                    && expert_gpu_pair(c, where + i, rows_token, n, m, hidden[0], up[0], down[0])) {
                    hybrid_expert_batches += 2;
                    for (unsigned j = 0; j < n + m; ++j) expert_add(out[rows_token[j]], down[j], rows_weight[j]);
                    ++i;
                    continue;
                }
            }
            if (n >= 2 && expert_gpu(c, where[i], rows_token, n, capacity, hidden[0], up[0], down[0])) {
                ++hybrid_expert_batches;
                for (unsigned j = 0; j < n; ++j) expert_add(out[rows_token[j]], down[j], rows_weight[j]);
                continue;
            }
        }
#endif
#if SME_PREFILL
        if (expert_sme) {
            ++sme_expert_batches, sme_mixed_expert_batches += mixed;
            group_flush(plan, out, false);
            const unsigned *rows_token;
            const float *rows_weight;
            const unsigned n = route_rows(e, &rows_token, &rows_weight);
            const struct expert_rows rows = {rows_token, rows_weight, xe, gathered, out, down};
            const struct kscope outer = kscope_set(K_OTHER, 0);
            struct expert_place place = {rows_token, n};
            if (act_reuse) {
                sme_shape(&fused_input, MODEL_EXPERT_WIDTH, n, !(sme_int16 & INPUT_GATE_UP));
                span_run(expert_place_span, &place, (n + 31) / 32 * 8, 2);
            } else
                span_run(expert_gather_span, (void *)&rows, n, EXPERT_SPAN_ROWS);
            kscope = outer;
            shared_ahead(pending[i]);
            df_ahead(pending[i]);
            expert_wait(pending[i]);
            if (act_reuse) fused_x_ready = gathered[0];  // gate/up's first SME call takes fused_input as it is
            moe_sme_expert(c, where[i], gathered[0], n, hidden[0], up[0], down[0]);
            fused_x_ready = NULL;
            kscope_set(K_OTHER, 0);
            span_run(expert_add_span, (void *)&rows, n, EXPERT_SPAN_ROWS);
            kscope = outer;
            continue;
        }
#endif
        (void)hidden, (void)up, (void)gathered, (void)down, (void)F;
        if (group.rows + tokens[e] > BLOCK) group_flush(plan, out, false);
        const unsigned j = group.count++;
        group.expert[j] = e, group.where[j] = where[i], group.pending[j] = pending[i], group.first[j] = group.rows;
        group.in_row[j] = T == 1 ? 0 : group.rows;
        const unsigned *rows_token;
        const float *rows_weight;
        const unsigned n = route_rows(e, &rows_token, &rows_weight);
#if MODEL_DFLASH
        group.direct[j] = verify_batch.active && verify_batch.share && verify_contiguous(rows_token, n);
        if (group.direct[j]) {
            group.in_row[j] = rows_token[0];
            verify_batch.direct += n;
        }
#endif
        for (unsigned q = 0; q < n; ++q) {
            const unsigned r = group.rows++, t = rows_token[q];
            group.token[r] = t, group.weight[r] = rows_weight[q];
#if MODEL_DFLASH
            if (group.direct[j]) continue;
#endif
            if (T == 1) continue;
            const size_t groups = MODEL_EXPERT_WIDTH / QUANT_GROUP;
            memcpy(group_in.q[r], group_x.q[t], MODEL_EXPERT_WIDTH);
            if (residual) memcpy(group_in.r[r], group_x.r[t], MODEL_EXPERT_WIDTH);
            memcpy(group_in.scale[r], group_x.scale[t], groups * sizeof(float));
            memcpy(group_in.sums[r], group_x.sums[t], groups * sizeof(float));
            memcpy(group_in.rest[r], group_x.rest[t], groups * sizeof(float));
        }
        group.first[j + 1] = group.rows;
        group_in.tokens = group.rows;
    }
    group_flush(plan, out, true);
    if (demand_trace.visit) {
#ifdef MODEL_EXPERT_SCHEDULE_V1
        if (demand_trace.router_probe) probe_successor_router(c, w, next, next_layer, x[0]);
#endif
        demand_trace.visit->exit = demand_tick();
        demand_trace.visit = NULL;
    }
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (scheduled) expert_scheduler_end(experts, x[0], routes[0].expert[0]);
#endif
}

#if MODEL_EXPERT_WIDTH == MODEL_WIDTH
// The experts on the router's own input.
static void moe_block(const struct moe_c *c, const struct moe_w *w, const struct moe_w *next, unsigned next_layer, unsigned layer,
                      float (*x)[MODEL_WIDTH], unsigned T, float (*out)[MODEL_WIDTH], float (*hidden)[MODEL_HIDDEN],
                      float (*up)[MODEL_HIDDEN], unsigned plan)
{
    moe_experts(c, w, next, next_layer, layer, x, x, T, out, hidden, up, plan);
}
#endif

#if MODEL_MOE_SHARED_HIDDEN
_Static_assert(MODEL_EXPERT_WIDTH == MODEL_WIDTH, "a BF16 shared expert adds into the experts' sum");
// The shared branch always runs on the input rows. It contributes after the routed sum, independently of expert I/O.
static void shared_prepare(const struct moe_c *c, const struct shared_moe_w *w, const float (*x)[MODEL_WIDTH], unsigned T)
{
    static struct scratch shared;
    const unsigned F = c->shared_hidden;
    const size_t row = (2 * (size_t)F + MODEL_WIDTH + 1) * sizeof(float);
    const size_t limit = (2 * (size_t)MODEL_MOE_SHARED_HIDDEN + MODEL_WIDTH + 1) * sizeof(float);
    float *gate = scratch_workspace(&shared, T * row, BLOCK * limit);
    shared_job = (struct shared_job){c, w, x, T, gate, gate + (size_t)T * F, gate + 2 * (size_t)T * F,
                                     gate + (2 * (size_t)F + MODEL_WIDTH) * T, SHARED_ARMED};
}

static void moe_shared_arm(const struct moe_c *c, const struct shared_moe_w *w, const float (*x)[MODEL_WIDTH], unsigned T)
{
#if MODEL_GPU_HYBRID
    if (shared_job.state == SHARED_GPU) gpu_shared_join(shared_job.down, shared_job.mix);
#endif
    shared_job.state = SHARED_NONE;
    shared_prepare(c, w, x, T);
#if MODEL_GPU_HYBRID && !MODEL_COMPACT_SHARED
    const bool batched = gpu_batch.visit && T <= METAL_BATCH_TOKENS && !metal_pressure();  // MODEL_GPU_BATCH: decode too
    if ((batched || (hybrid_prefill && T > 1)) && (hybrid_ops & HYBRID_SHARED)
        && gpu_shared_begin(x[0], T, c->shared_hidden, w->gate, w->up, w->down, w->mix))
        shared_job.state = SHARED_GPU;
#endif
}

static void shared_compute(void)
{
    const struct moe_c *c = shared_job.c;
    const struct shared_moe_w *w = shared_job.w;
    const float (*x)[MODEL_WIDTH] = shared_job.x;
    const unsigned T = shared_job.T, F = c->shared_hidden;
    float *gate = shared_job.gate, *up = shared_job.up, *down = shared_job.down, *mix = shared_job.mix;
    const bool gated = w->mix != SIZE_MAX;
    const struct kscope outer = kscope_set(K_SHARED_GATE_UP, KBITS_BF16);
    const bool sme = shared_on_sme(T);
#if MODEL_COMPACT_SHARED  // link-staged MODELC_SHARED_COMPACT=1: gate, up and down in signed Q8 groups of 32
    kscope_set(K_SHARED_GATE_UP, 8);
    g32_product(w->gate, 8, F, MODEL_WIDTH, x[0], gate, T), g32_product(w->up, 8, F, MODEL_WIDTH, x[0], up, T);
    if (gated) bf16_neon(1, &(struct bf16_job){bf16_rows(w->mix), x[0], mix, 1}, MODEL_WIDTH, T);
#else
    if (sme) {
        const size_t offsets[3] = {w->gate, w->up, w->mix};
        const unsigned rows[3] = {F, F, 1};
        float *const outputs[3] = {gate, up, mix};
        bf16_multiply(gated ? 3 : 2, offsets, rows, outputs, x[0], MODEL_WIDTH, T);
    } else {
        struct bf16_job jobs[3] = {{bf16_rows(w->gate), x[0], gate, F}, {bf16_rows(w->up), x[0], up, F}};
        if (gated) jobs[2] = (struct bf16_job){bf16_rows(w->mix), x[0], mix, 1};
        bf16_neon(gated ? 3 : 2, jobs, MODEL_WIDTH, T);
    }
#endif
    for (size_t j = 0; j < (size_t)T * F; j += 4)
        vst1q_f32(gate + j, silu_up(vld1q_f32(gate + j), vld1q_f32(up + j)));
#if MODEL_COMPACT_SHARED
    (void)sme;
    kscope_set(K_SHARED_DOWN, 8);
    g32_product(w->down, 8, MODEL_WIDTH, F, gate, down, T);
#else
    kscope_set(K_SHARED_DOWN, KBITS_BF16);
    if (sme) {
        const unsigned rows = MODEL_WIDTH;
        float *const output = down;
        bf16_multiply(1, &w->down, &rows, &output, gate, F, T);
    } else {
        const struct bf16_job project = {bf16_rows(w->down), gate, down, MODEL_WIDTH};
        bf16_neon(1, &project, F, T);
    }
#endif
    kscope = outer;
    shared_job.state = SHARED_DONE;
}

static void moe_add_shared(const struct moe_c *c, const struct shared_moe_w *w, const float (*x)[MODEL_WIDTH], unsigned T,
                           float (*out)[MODEL_WIDTH])
{
    const bool match = shared_job.state != SHARED_NONE && shared_job.c == c && shared_job.w == w
                    && shared_job.x == x && shared_job.T == T;
    bool weighted = false;
#if MODEL_GPU_HYBRID
    // Even an obsolete submission must drain before its scratch can be reused.
    if (shared_job.state == SHARED_GPU) {
        weighted = gpu_shared_join(shared_job.down, shared_job.mix) && match;
        shared_job.state = weighted ? SHARED_DONE : SHARED_ARMED;
    }
#endif
    if (!match) shared_prepare(c, w, x, T);
    if (shared_job.state == SHARED_ARMED) shared_compute();
    const bool gated = w->mix != SIZE_MAX;
    const float *down = shared_job.down, *mix = shared_job.mix;
    shared_job.state = SHARED_NONE;
    for (unsigned t = 0; t < T; ++t) {
        const float factor = !gated ? 1 : weighted ? mix[t] : 1 / (1 + expf(-mix[t]));
        expert_add(out[t], down + (size_t)t * MODEL_WIDTH, factor);
    }
}
#endif
