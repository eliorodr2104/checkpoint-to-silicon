// MoE layers routed on the GPU: router, top-k, expert list and indirect dispatches of every layer in one command.
// Parity against the runtime's selection and experts on the CPU, a missing expert and the resumed chain, then with `bench`
// the time of a step against a CPU router with a wait per layer.
//   make build/metal_ops.metallib
//   xcrun clang -O2 -mcpu=native -fobjc-arc -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function
//     tests/test_metal_indirect_moe.m -framework Metal -framework Foundation
//     -Wl,-sectcreate,__TEXT,__metallib,build/metal_ops.metallib -o build/test_metal_indirect_moe
//   build/test_metal_indirect_moe [bench [pool MiB]]
// The runtime's own visits (MODEL_GPU_BATCH) on a linked model, greedy tokens with and without them, equal for plain SwiGLU:
//   MODELC_METAL_HYBRID=1 build/test_moe_native data/models/tiny-qwen3moe tests/fixtures/tiny-qwen3moe-bits.json 2
//   build/test_metal_indirect_moe runtime build/moe.XXXXXX/bin build/moe.XXXXXX/ids
#define main decode_batch_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "test_metal_decode_batch.m"  // the CPU's affine and BF16 products, the weight fixtures and the medians
#pragma clang diagnostic pop
#undef main
#include "../runtime/tech/expf.h"

enum { CHAIN = 28, E_MAX = METAL_ROUTE_EXPERTS };
struct moe { unsigned experts; bool sigmoid; float scale, gate_cap, up_cap; };
static const struct moe qwen4 = {256, false, 1, 0, 0}, inkling = {128, true, 8, 4, 25}, small = {40, false, 1, 0, 0};
static struct moe m;
static const unsigned (*expert_bits)[3];  // of the experts with id % 4
static struct metal_route_kernels routing;
static id<MTLComputePipelineState> normalize;
static unsigned char *experts_at;
static size_t expert_stride, expert_slots;

static struct shared_state {
    // The residual stream, then every layer's output and normalized input: a check can replay each layer of a chain.
    float h[BLOCK * MAX_COLS], y[CHAIN][BLOCK * MAX_COLS], x[CHAIN + 1][BLOCK * MAX_COLS];
    signed char signs[2][MAX_COLS];
    float bias[CHAIN][E_MAX];
    struct metal_route_expert table[CHAIN][E_MAX];
    struct metal_route_choice choice[CHAIN];
    unsigned halted;
} *shared;
static id<MTLBuffer> shared_buffer;
static struct metal_loop_view ref(const void *p) { return (struct metal_loop_view){shared_buffer, (size_t)((const char *)p - (const char *)shared)}; }
static const uint16_t *router_of(unsigned layer) { return (const uint16_t *)(const void *)(pool + (size_t)layer * E_MAX * MAX_COLS * 2); }

static struct gpu_batch_expert expert_of(unsigned layer, unsigned e)
{
    struct gpu_batch_expert r = {0};
    place(&r, experts_at + (layer * 96 + e) % expert_slots * expert_stride, expert_bits[e % 4]);  // slot % 4 == e % 4
    return r;
}

static void open_shape(unsigned width, unsigned hidden, struct moe moe, const unsigned (*bits)[3], size_t slots)
{
    shape(width, hidden);
    m = moe, expert_bits = bits, expert_stride = 0;
    for (unsigned i = 0; i < 4; ++i) expert_stride = MAX(expert_stride, (expert_bytes(bits[i]) + 15) & ~(size_t)15);
    experts_at = pool + (size_t)CHAIN * E_MAX * MAX_COLS * 2;
    expert_slots = MIN(slots, (size_t)(pool + pool_bytes - experts_at) / expert_stride) / 4 * 4;
    assert(expert_slots);
    for (size_t s = 0; s < expert_slots; ++s) fill_expert(experts_at + s * expert_stride, bits[s % 4]);
    memcpy(shared->signs, signs, sizeof(signs));
    for (unsigned l = 0; l < CHAIN; ++l) {
        fill_bf16((uint16_t *)(uintptr_t)router_of(l), m.experts, W);
        for (unsigned e = 0; e < m.experts; ++e) {
            const struct gpu_batch_expert r = expert_of(l, e);
            const uint64_t base = pool_buffer.gpuAddress;
            shared->bias[l][e] = 0.2f * uniform() - 0.1f;
            shared->table[l][e] = (struct metal_route_expert){{base + (size_t)(r.gate - pool), base + (size_t)(r.up - pool), base + (size_t)(r.down - pool)},
                                                              {r.gate_bits, r.up_bits, r.down_bits}};
        }
    }
}

static struct metal_batch_routed visit_of(unsigned layer, unsigned T, unsigned K)
{
    unsigned widths = 0;
    for (unsigned i = 0; i < 4; ++i) for (unsigned j = 0; j < 3; ++j) widths |= 1u << expert_bits[i][j];
    return (struct metal_batch_routed){
        .width = W, .hidden = F, .tokens = T, .experts = m.experts, .top_k = K, .layer = layer, .widths = widths,
        .sigmoid = m.sigmoid, .renormalize = true, .scale = m.scale, .gate_cap = m.gate_cap, .up_cap = m.up_cap,
        .router = pool_view(router_of(layer)), .bias = ref(shared->bias[layer]), .table = ref(shared->table[layer]),
        .input = ref(shared->x[layer]), .output = ref(shared->y[layer]), .width_signs = ref(shared->signs[0]), .hidden_signs = ref(shared->signs[1]),
        .scratch = work(), .choice = ref(shared->choice + layer), .halted = ref(&shared->halted)};
}

static bool encode_routed(id<MTLComputeCommandEncoder> e, unsigned layer, unsigned T, unsigned K)
{
    const struct metal_batch_routed p = visit_of(layer, T, K);
    return metal_batch_routed(e, &kernels, &routing, &p);
}

// After a layer: h += step * y, and the next input is h over its RMS. A step of 0 leaves h out: y over its RMS.
static void encode_between(id<MTLComputeCommandEncoder> e, unsigned layer, unsigned T, float step)
{
    if (step > 0) {
        struct metal_mix_args mix = {.width = W};
        for (unsigned t = 0; t < T; ++t)
            mix.count[t] = 2, mix.route[t][0] = (struct metal_route){t, 1}, mix.route[t][1] = (struct metal_route){(layer + 1) * (BLOCK * MAX_COLS / W) + t, step};
        [e setComputePipelineState:kernels.mix];
        bind_view(e, ref(shared->h), 0), bind_view(e, ref(shared->h), 1);
        [e setBytes:&mix length:sizeof(mix) atIndex:2];
        [e dispatchThreads:MTLSizeMake(W / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    const struct metal_norm_args norm = {W, 0, 1e-6f};
    [e setComputePipelineState:normalize];
    bind_view(e, ref(step > 0 ? shared->h : shared->y[layer]), 0), bind_view(e, ref(shared->h), 1), bind_view(e, ref(shared->x[layer + 1]), 2);
    [e setBytes:&norm length:sizeof(norm) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_THREADS, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void cpu_normalize(const float *h, unsigned T, float *x)
{
    for (unsigned t = 0; t < T; ++t, h += W, x += W) {
        double sum = 0;
        for (unsigned i = 0; i < W; ++i) sum += (double)h[i] * h[i];
        const float inverse = (float)(1 / sqrt(sum / W + 1e-6));
        for (unsigned i = 0; i < W; ++i) x[i] = h[i] * inverse;
    }
}

// runtime/tech/bf16.c dot_bf16_rows for whole groups of four rows.
static void cpu_router(const uint16_t *w, const float *x, unsigned rows, float *y)
{
    for (unsigned r = 0; r < rows; r += 4) {
        float32x4_t sum[4][2] = {0};
        for (unsigned i = 0; i < W; i += 8) {
            const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
            for (unsigned j = 0; j < 4; ++j) {
                const uint16x8_t b = vld1q_u16(w + (size_t)(r + j) * W + i);
                sum[j][0] = vfmaq_f32(sum[j][0], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), x0);
                sum[j][1] = vfmaq_f32(sum[j][1], vreinterpretq_f32_u32(vshll_high_n_u16(b, 16)), x1);
            }
        }
        for (unsigned j = 0; j < 4; ++j) y[r + j] = vaddvq_f32(vaddq_f32(sum[j][0], sum[j][1]));
    }
}

// runtime/tech/moe.c moe_select.
static void cpu_select(float *p, const float *bias, unsigned K, unsigned *expert, float *weight)
{
    float key[E_MAX], sum = 0, peak = -INFINITY;
    double total = 0;
    for (unsigned e = 0; e < m.experts; ++e) peak = fmaxf(peak, p[e]);
    if (m.sigmoid) for (unsigned e = 0; e < m.experts; ++e) p[e] = 1 / (1 + expf(-p[e])), key[e] = p[e] + bias[e];
    else {
        expf_rows(p, m.experts, peak);
        for (unsigned e = 0; e < m.experts; ++e) total += p[e];
        for (unsigned e = 0; e < m.experts; ++e) key[e] = p[e] = (float)(p[e] / total);
    }
    for (unsigned k = 0; k < K; ++k) {
        unsigned best = 0;
        for (unsigned e = 1; e < m.experts; ++e) if (key[e] > key[best]) best = e;
        expert[k] = best, sum += weight[k] = p[best], key[best] = -INFINITY;
    }
    for (unsigned k = 0; k < K; ++k) weight[k] = m.sigmoid ? weight[k] / (sum + 1e-20f) * m.scale : weight[k] / sum;
}

static void cpu_choose(unsigned layer, const float *x, unsigned T, unsigned K, struct metal_route_choice *c)
{
    float logits[E_MAX];
    for (unsigned t = 0; t < T; ++t)
        cpu_router(router_of(layer), x + (size_t)t * W, m.experts, logits), cpu_select(logits, shared->bias[layer], K, c->expert[t], c->weight[t]);
}

// The visit's experts in ascending order with their rows, as runtime route_lists_build leaves them.
static void lists(unsigned layer, const struct metal_route_choice *c, unsigned T, unsigned K, struct routes *r)
{
    static unsigned rows[E_MAX], row[E_MAX][BLOCK];
    static float weight[E_MAX][BLOCK];
    memset(rows, 0, sizeof(rows));
    for (unsigned t = 0; t < T; ++t)
        for (unsigned k = 0; k < K; ++k) {
            const unsigned e = c->expert[t][k], j = rows[e]++;
            row[e][j] = t, weight[e][j] = c->weight[t][k];
        }
    r->count = 0;
    for (unsigned e = 0; e < m.experts; ++e) {
        if (!rows[e]) continue;
        const unsigned i = r->count++;
        memcpy(r->token[i], row[e], sizeof(row[e])), memcpy(r->weight[i], weight[e], sizeof(weight[e]));
        r->expert[i] = expert_of(layer, e);
        r->expert[i].tokens = rows[e], r->expert[i].token = r->token[i], r->expert[i].weight = r->weight[i];
    }
}

static id<MTLComputeCommandEncoder> begin(struct metal_pass *pass)
{
    id<MTLComputeCommandEncoder> e = metal_pass_begin(pass, queue);
    assert(e);
    [e useResource:pool_buffer usage:MTLResourceUsageRead];
    return e;
}

// Rows that share most of their experts, as neighbouring tokens do: `common` of the variance is one vector.
static void rows_of(unsigned T, float common, float *x)
{
    static float base[MAX_COLS], raw[BLOCK * MAX_COLS];
    for (unsigned i = 0; i < W; ++i) base[i] = uniform() + uniform() + uniform() - 1.5f;
    for (size_t i = 0; i < (size_t)T * W; ++i)
        raw[i] = sqrtf(common) * base[i % W] + sqrtf(1 - common) * (uniform() + uniform() + uniform() - 1.5f);
    cpu_normalize(raw, T, x);
}

static const unsigned qmix[4][3] = {{4, 4, 4}, {3, 3, 3}, {2, 2, 2}, {4, 2, 3}}, q4[4][3] = {{4, 4, 4}, {4, 4, 4}, {4, 4, 4}, {4, 4, 4}},
                      q3[4][3] = {{3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}};

// What layer l of the last command chose and wrote for the rows in x[l]: the CPU's experts in the CPU's order, weights a few
// units in the last place off, and with those weights the CPU's output (bit for bit without softcaps).
struct parity { double weights, output; };
static void replay(unsigned l, unsigned T, unsigned K, struct parity *worst)
{
    static struct metal_route_choice expected;
    static struct routes r;
    cpu_choose(l, shared->x[l], T, K, &expected);
    for (unsigned t = 0; t < T; ++t) {
        const float *a = shared->choice[l].weight[t], *b = expected.weight[t];
        assert(!memcmp(shared->choice[l].expert[t], expected.expert[t], K * sizeof(unsigned)));
        for (unsigned k = 0; k < K; ++k) worst->weights = fmax(worst->weights, fabs((double)a[k] - b[k]) / b[k]);
    }
    lists(l, shared->choice + l, T, K, &r);
    cpu_experts(r.expert, r.count, T, m.gate_cap, m.up_cap, shared->x[l], want);
    worst->output = fmax(worst->output, compare(shared->y[l], want, (size_t)T * W).rel);
    if (m.gate_cap == 0) assert(!memcmp(shared->y[l], want, (size_t)T * W * sizeof(float)));
    assert(worst->weights < 2e-6 && worst->output < 2e-3);
}

static void single(const char *name, unsigned width, unsigned hidden, struct moe moe)
{
    static const float commons[] = {0, 0.9f, 1};  // no shared experts, most, all
    open_shape(width, hidden, moe, qmix, 64);
    struct parity worst = {0};
    unsigned visits = 0;
    for (unsigned K = 1; K <= ROUTES; K += K == 1 ? 2 : 5)
        for (unsigned T = 1; T <= BLOCK; ++T)
            for (unsigned c = 0; c < 3; ++c, ++visits) @autoreleasepool {
                const unsigned l = visits % CHAIN;
                rows_of(T, commons[c], shared->x[l]);
                if (T == 3) memset(shared->x[l] + W, 0, W * sizeof(float));  // tied scores: the lowest ids
                float *const guard = T < BLOCK ? shared->y[l] + (size_t)T * W : NULL;
                shared->halted = 0;
                if (guard) *guard = 1234;
                struct metal_pass pass = {0};
                assert(encode_routed(begin(&pass), l, T, K));
                assert(hybrid_finish(&pass, M_EXPERT, 0) && !shared->halted && (!guard || *guard == 1234));
                replay(l, T, K, &worst);
            }
    printf("| %s %u/%u, %u experts, %s | %u | equal | %.2g | %s |\n", name, W, F, m.experts, m.sigmoid ? "sigmoid + bias" : "softmax",
           visits, worst.weights, m.gate_cap == 0 ? "bit for bit" : [NSString stringWithFormat:@"%.2g", worst.output].UTF8String);
}

static void load(const float *x)
{
    memcpy(shared->h, x, sizeof(shared->h)), memcpy(shared->x[0], x, sizeof(shared->x[0]));
    shared->halted = 0;
}

static void run(unsigned from, unsigned to, unsigned T, float step)
{
    @autoreleasepool {
        struct metal_pass pass = {0};
        id<MTLComputeCommandEncoder> e = begin(&pass);
        for (unsigned l = from; l < to; ++l) assert(encode_routed(e, l, T, ROUTES)), encode_between(e, l, T, step);
        assert(hybrid_finish(&pass, M_EXPERT, 0));
    }
}

// The same step on the CPU alone, from the rows in x0. Returns the share of `chosen` it agrees with, and its own choices.
static double cpu_chain(unsigned layers, unsigned T, float step, const float *x0, const struct metal_route_choice *chosen,
                        struct metal_route_choice *own, float *h)
{
    static struct routes r;
    static struct metal_route_choice c;
    static float x[BLOCK * MAX_COLS], y[BLOCK * MAX_COLS];
    unsigned same = 0;
    memcpy(h, x0, sizeof(x)), memcpy(x, x0, sizeof(x));
    for (unsigned l = 0; l < layers; ++l) {
        cpu_choose(l, x, T, ROUTES, &c), lists(l, &c, T, ROUTES, &r);
        if (own) own[l] = c;
        for (unsigned t = 0; t < T; ++t) for (unsigned i = 0; i < ROUTES * ROUTES; ++i) same += chosen[l].expert[t][i / ROUTES] == c.expert[t][i % ROUTES];
        cpu_experts(r.expert, r.count, T, m.gate_cap, m.up_cap, x, y);
        for (size_t i = 0; i < (size_t)T * W; ++i) h[i] += y[i] * step;
        cpu_normalize(h, T, x);
    }
    return (double)same / (layers * T * ROUTES);
}

// Every layer of one command replayed on the CPU from that layer's own input. Then, reported only, the whole chain on the CPU
// alone: one flipped rounding of an integer activation grows over these random layers, so the same distance is given for a
// CPU chain whose first input is off by one last bit.
static void chained(const char *name, unsigned width, unsigned hidden, struct moe moe, unsigned layers)
{
    open_shape(width, hidden, moe, qmix, 64);
    struct parity worst = {0};
    double drift = 0, control = 0, agree = 1, control_agree = 1;
    for (unsigned T = 1; T <= 4; ++T) {
        static float free_run[BLOCK * MAX_COLS], nudged[BLOCK * MAX_COLS];
        static struct metal_route_choice own[CHAIN];
        rows_of(T, 0.9f, given);
        load(given), run(0, layers, T, 0.1f);
        assert(!shared->halted);
        for (unsigned l = 0; l < layers; ++l) replay(l, T, ROUTES, &worst);
        agree = fmin(agree, cpu_chain(layers, T, 0.1f, given, shared->choice, own, free_run));
        drift = fmax(drift, compare(shared->h, free_run, (size_t)T * W).rel);
        for (unsigned t = 0; t < T; ++t) given[t * W] = nextafterf(given[t * W], 2);
        control_agree = fmin(control_agree, cpu_chain(layers, T, 0.1f, given, own, NULL, nudged));
        control = fmax(control, compare(nudged, free_run, (size_t)T * W).rel);
    }
    printf("| %s, %u layers in one command, 1 to 4 rows | %u | equal | %.2g | %s; free-running CPU %.2g off, %.1f%% same experts (control %.2g, %.1f%%) |\n",
           name, layers, 4 * layers, worst.weights, m.gate_cap == 0 ? "bit for bit" : [NSString stringWithFormat:@"%.2g", worst.output].UTF8String,
           drift, 100 * agree, control, 100 * control_agree);
}

// An expert outside memory stops the chain at its layer, with that layer's input in place and no later output. After its
// load the rest of the chain gives the uninterrupted bytes. Scores that are not finite stop it too.
static void missing(void)
{
    enum { LAYER = 3, LAST = 8, T = 3 };
    open_shape(2048, 512, qwen4, q4, 64);
    static float whole[BLOCK * MAX_COLS], before[BLOCK * MAX_COLS];
    rows_of(T, 0.9f, given);
    const size_t bytes = (size_t)T * W * sizeof(float);
    for (unsigned part = 0; part < 4; ++part) {
        load(given), run(0, LAST, T, 0);
        assert(!shared->halted);
        memcpy(before, shared->x[LAYER], bytes), memcpy(whole, shared->x[LAST], bytes);
        const unsigned lost = shared->choice[LAYER].expert[T - 1][ROUTES - 1];
        struct metal_route_expert *entry = shared->table[LAYER] + lost;
        const struct metal_route_expert kept = *entry;
        if (part < 3) entry->part[part] = 0;
        else entry->bits[1] = 3;  // a width without a dispatch
        memset(shared->y, 0, sizeof(shared->y)), memset(shared->choice, 0, sizeof(shared->choice));
        load(given), run(0, LAST, T, 0);
        assert(shared->halted == LAYER + 1 && !memcmp(shared->x[LAYER], before, bytes));
        assert(shared->choice[LAYER].expert[T - 1][ROUTES - 1] == lost && !shared->choice[LAYER + 1].expert[0][0] && !shared->choice[LAYER + 1].expert[0][1]);
        for (size_t i = 0; i < sizeof(shared->y[0]) / sizeof(float); ++i) assert(shared->y[LAYER][i] == 0 && shared->y[LAST - 1][i] == 0);
        *entry = kept, shared->halted = 0, run(LAYER, LAST, T, 0);
        assert(!shared->halted && !memcmp(shared->x[LAST], whole, bytes));
    }
    for (unsigned bad = 0; bad < 2; ++bad) {
        load(given), shared->x[0][W + 5] = bad ? NAN : INFINITY, shared->y[0][0] = 7;
        run(0, 1, T, 0);
        assert(shared->halted == 1 && shared->y[0][0] == 7);
    }
    printf("a missing part or width and non-finite scores halt the chain in place, and it resumes to the same bytes\n");
}

static void refuses(void)
{
    open_shape(2048, 512, qwen4, q4, 4);
    struct metal_pass pass = {0};
    id<MTLComputeCommandEncoder> e = begin(&pass);
    const struct metal_batch_routed good = visit_of(0, 2, ROUTES);
    struct metal_batch_routed p = good;
    #define REFUSED(change) (p = good, change, assert(!metal_batch_routed(e, &kernels, &routing, &p)))
    REFUSED(p.tokens = 0), REFUSED(p.tokens = 9), REFUSED(p.top_k = 0), REFUSED(p.top_k = 17), REFUSED(p.experts = 257);
    REFUSED(p.experts = 4), REFUSED(p.width = 96), REFUSED(p.widths = 0), REFUSED(p.widths = 1 << 5), REFUSED(p.layer = UINT_MAX);
    REFUSED(p.gate_cap = 1), REFUSED(p.output = p.input), REFUSED(p.scratch = p.input), REFUSED(p.router.offset = pool_bytes - 4096);
    REFUSED(p.table.offset += 4), REFUSED(p.halted.buffer = nil), REFUSED(p.output = p.table);
    REFUSED(p.choice = p.halted), REFUSED(p.choice = p.table), REFUSED(p.choice = p.input);
    REFUSED(p.halted = p.table), REFUSED(p.halted = p.input);
    REFUSED((p.sigmoid = true, p.bias.offset = shared_buffer.length));
    metal_pass_cancel(&pass);
    printf("invalid shapes, ranges, widths and overlaps encode nothing\n");
}

// known: the routes given in advance, one command, as no model can. indirect: one command routed on the GPU. waits: the CPU
// routes each layer after waiting for the one before. polls: the same, spinning on a shared event instead of sleeping.
// The runtime's shared expert: up to 8 rows take the batch kernels once they are open, longer calls stay on the tiled ones.
static void shared_expert(void)
{
    enum { D = 256, H = 128, ROWS = 12 };
    static const unsigned size[4][2] = {{H, D}, {H, D}, {D, H}, {1, D}};
    size_t at[4], end = 0;
    const uint16_t *w[4];
    for (unsigned i = 0; i < 4; ++i) {
        at[i] = end, w[i] = (const uint16_t *)(void *)(pool + end), end += size[i][0] * size[i][1] * sizeof(uint16_t);
        fill_bf16((uint16_t *)(void *)(pool + at[i]), size[i][0], size[i][1]);
    }
    W = D, F = H;
    static float x[ROWS * D], expected[ROWS * D], down[ROWS * D];
    float logit[ROWS], factor[ROWS];
    for (unsigned i = 0; i < ROWS * D; ++i) x[i] = uniform() - .5f;
    cpu_ffn(w, H, ROWS, x, expected), cpu_bf16(w[3], x, 1, D, ROWS, logit);
    const struct gpu_hybrid_config config = {.weights = pool, .weight_bytes = end, .budget = 64 << 20, .width = D, .capacity = ROWS, .shared_hidden = H};
    const struct gpu_batch_config batch = {D, H, ROUTES, 0, 0, signs[0], signs[1]};
    assert(gpu_hybrid_open(&config));
    for (unsigned open = 0; open < 2; ++open) {
        if (open) assert(gpu_batch_open(&batch, 64 << 20));
        for (unsigned T = 1; T <= ROWS; ++T)
            for (unsigned gated = 0; gated < 2; ++gated) {
                const bool taken = gpu_shared_begin(x, T, H, at[0], at[1], at[2], gated ? at[3] : SIZE_MAX), exact = open && T <= BLOCK;
                assert(taken == (open || T > 1));
                if (!taken) continue;
                assert(gpu_shared_join(down, factor));
                const double error = compare(down, expected, (size_t)T * D).rel;
                assert(exact ? !memcmp(down, expected, (size_t)T * D * sizeof(float)) : error < 1e-4);
                for (unsigned t = 0; gated && t < T; ++t) {
                    const float want = 1 / (1 + expf(-logit[t]));
                    assert(exact ? factor[t] == want : fabsf(factor[t] - want) < 1e-5f);
                }
            }
    }
    printf("\nShared expert: 1 to 8 rows equal the CPU's bit for bit on the batch kernels, 9 to 12 rows within 1e-4 on the tiled ones\n");
}

static void runtime(const char *binary, const char *ids)
{
    enum { TEXT = 1 << 20 };
    char *text[2];
    unsigned visits = 0;
    setenv("MODEL_PREFILL", "neon", 1);
    for (unsigned on = 0; on < 2; ++on) {
        char command[2048];
        assert(snprintf(command, sizeof(command), "MODEL_GPU_BATCH=%u '%s' generate 200 < '%s'", on, binary, ids) < (int)sizeof(command));
        FILE *run = popen(command, "r");
        assert(run && (text[on] = calloc(1, TEXT)));
        fread(text[on], 1, TEXT - 1, run);
        assert(!pclose(run));
        char *metrics = strstr(text[on], "METRICS");
        assert(metrics);
        const char *count = strstr(metrics, "\"gpu_batch_visits\":");
        assert(!on == !count);
        if (on) visits = (unsigned)atoi(strchr(count, ':') + 1);
        *metrics = 0;
    }
    assert(visits && *text[0] && !strcmp(text[0], text[1]));
    printf("MODEL_GPU_BATCH: %u visits on Metal, 200 greedy tokens equal the CPU's\n", visits);
    free(text[0]), free(text[1]);
}

enum arm { KNOWN, INDIRECT, WAITS, POLLS, ARMS };
struct cost { double wall, gpu, router; };  // microseconds per step
static struct cost step(enum arm arm, unsigned layers, unsigned T, const struct metal_route_choice *known)
{
    static struct routes r[CHAIN];
    static struct metal_route_choice c;
    static id<MTLSharedEvent> event;
    static uint64_t signal;
    if (!event) event = [device newSharedEvent];
    struct cost cost = {0};
    load(given);
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (unsigned l = 0; l < layers;) {
        const unsigned end = arm < WAITS ? layers : l + 1;
        struct metal_pass pass = {0};
        id<MTLComputeCommandEncoder> e = begin(&pass);
        for (; l < end; ++l) {
            if (arm >= WAITS) {
                const uint64_t from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                cpu_choose(l, shared->x[l], T, ROUTES, &c);
                cost.router += (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - from) / 1e3;
            }
            if (arm == INDIRECT) assert(encode_routed(e, l, T, ROUTES));
            else {
                lists(l, arm == KNOWN ? known + l : &c, T, ROUTES, r + l);
                struct metal_batch_expert list[BLOCK * ROUTES];
                for (unsigned i = 0; i < r[l].count; ++i) {
                    const struct gpu_batch_expert *x = r[l].expert + i;
                    list[i] = (struct metal_batch_expert){pool_view(x->gate), pool_view(x->up), pool_view(x->down), x};
                }
                const struct metal_batch_layer layer = {W, F, T, r[l].count, m.gate_cap, m.up_cap, ref(shared->x[l]), ref(shared->y[l]),
                                                        ref(shared->signs[0]), ref(shared->signs[1]), work(), list};
                assert(metal_batch_experts(e, &kernels, &layer));
            }
            encode_between(e, l, T, 0.1f);
        }
        if (arm == POLLS) {
            [pass.encoder endEncoding], pass.encoder = nil;
            [pass.command encodeSignalEvent:event value:++signal];
        }
        metal_pass_submit(&pass);
        if (arm == POLLS) while (event.signaledValue < signal) __asm__ volatile("yield");
        else [pass.command waitUntilCompleted];
        if (arm != POLLS) {
            assert(pass.command.status == MTLCommandBufferStatusCompleted);
            cost.gpu += (pass.command.GPUEndTime - pass.command.GPUStartTime) * 1e6;
        }
    }
    cost.wall = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e3;
    assert(!shared->halted);
    return cost;
}

static double experts_per_layer(float common, unsigned T)
{
    static struct metal_route_choice c;
    static struct routes r;
    unsigned count = 0;
    for (unsigned l = 0; l < CHAIN; ++l) rows_of(T, common, given), cpu_choose(l, given, T, ROUTES, &c), lists(l, &c, T, ROUTES, &r), count += r.count;
    return (double)count / CHAIN;
}

static void bench_step(const char *name, unsigned bits, float common)
{
    static double wall[ARMS][REPEATS], gpu[ARMS][REPEATS], router[ARMS][REPEATS];
    static struct metal_route_choice known[CHAIN];
    for (unsigned layers = 8; layers <= CHAIN; layers += CHAIN - 8)
        for (unsigned T = 1; T <= 4; ++T) {
            static struct routes r;
            unsigned count = 0;
            rows_of(T, common, given);
            step(INDIRECT, layers, T, NULL), memcpy(known, shared->choice, sizeof(known));
            for (unsigned l = 0; l < layers; ++l) lists(l, known + l, T, ROUTES, &r), count += r.count;
            static float h[ARMS][BLOCK * MAX_COLS];
            for (unsigned n = 0; n < REPEATS; ++n)
                for (unsigned arm = 0; arm < ARMS; ++arm) @autoreleasepool {
                    const struct cost c = step(arm, layers, T, known);
                    wall[arm][n] = c.wall, gpu[arm][n] = c.gpu, router[arm][n] = c.router;
                    memcpy(h[arm], shared->h, sizeof(h[arm]));
                }
            assert(!memcmp(h[KNOWN], h[INDIRECT], (size_t)T * W * sizeof(float)) && !memcmp(h[WAITS], h[POLLS], (size_t)T * W * sizeof(float)));
            const double floor = median(wall[KNOWN]), one = median(wall[INDIRECT]), waits = median(wall[WAITS]), polls = median(wall[POLLS]);
            printf("| %s Q%u | %u | %u | %.1f | %.2f | **%.2f** | **%.2f** | %.2f | %.2f | %.2f | %.0f | %.0f | %.0f |\n", name, bits, layers, T,
                   (double)count / layers, floor / 1e3, one / 1e3, waits / 1e3, median(router[WAITS]) / 1e3, polls / 1e3, waits / one,
                   (waits - one) / layers, (median(gpu[INDIRECT]) - median(gpu[KNOWN])) / layers, one / layers);
            fflush(stdout);
        }
}

static void bench_empty(void)
{
    static double wall[REPEATS];
    for (unsigned n = 0; n < REPEATS; ++n) @autoreleasepool {
        const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        for (unsigned i = 0; i < 100; ++i) {
            struct metal_pass pass = {0};
            encode_between(begin(&pass), 0, 1, 0);
            metal_pass_submit(&pass);
            [pass.command waitUntilCompleted];
        }
        wall[n] = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e5;
    }
    printf("\nA command with one small dispatch, submit to wake: %.0f µs.\n", median(wall));
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "runtime")) return runtime(argv[2], argv[3]), 0;
    const bool benchmark = argc > 1 && !strcmp(argv[1], "bench");
    @autoreleasepool {
        pool_bytes = (size_t)(benchmark ? argc > 2 ? atoi(argv[2]) : 768 : 512) << 20;
        pool = mmap(NULL, pool_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(pool != MAP_FAILED);
        id<MTLLibrary> library = open_library();
        assert(library && metal_batch_open(&kernels, ^(NSString *n) { return pipeline(library, n); }));
        assert(metal_route_open(&routing, ^(NSString *n) { return pipeline(library, n); }) && (normalize = pipeline(library, @"rms_norm_f32")));
        assert(!metal_route_open(&(struct metal_route_kernels){0}, ^(NSString *n) { (void)n; return (id<MTLComputePipelineState>)nil; }));
        queue = [device newCommandQueue];
        pool_buffer = [device newBufferWithBytesNoCopy:pool length:pool_bytes options:MTLResourceStorageModeShared deallocator:nil];
        shared_buffer = [device newBufferWithLength:sizeof(*shared) options:MTLResourceStorageModeShared];
        shared = shared_buffer.contents;
        work_buffer = private_buffer(MAX(metal_batch_routed_scratch(2304, 1152, BLOCK, E_MAX, ROUTES),
                                         metal_batch_experts_scratch(2304, 1152, BLOCK, BLOCK * ROUTES)));
        assert(queue && pool_buffer && shared && work_buffer);

        if (!benchmark) {
            printf("| case | visits | experts | weights, relative | output, relative |\n|---|---:|---|---:|---:|\n");
            single("small", 128, 192, small), single("Qwen4", 2048, 512, qwen4), single("Inkling", 2304, 1152, inkling);
            chained("Qwen4", 2048, 512, qwen4, 8), chained("Qwen4", 2048, 512, qwen4, CHAIN);
            chained("Inkling", 2304, 1152, inkling, 8), chained("Inkling", 2304, 1152, inkling, CHAIN);
            missing(), refuses(), shared_expert();
            return 0;
        }
        printf("Medians of %d interleaved steps, ms per step. known: routes given in advance, one command. indirect: one command routed on the\n"
               "GPU. CPU waits: a command and a wait per layer, with its NEON router on one thread (listed apart). polls: spinning on an event.\n"
               "| shape | layers | rows | experts per layer | known | indirect | CPU waits | of it router | CPU polls | waits / indirect | "
               "saved µs per layer | GPU routing µs per layer | indirect µs per layer |\n"
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n", REPEATS);
        for (unsigned s = 0; s < 2; ++s)
            for (unsigned bits = 4; bits >= 3; --bits) {
                s ? open_shape(2304, 1152, inkling, bits == 4 ? q4 : q3, SIZE_MAX) : open_shape(2048, 512, qwen4, bits == 4 ? q4 : q3, SIZE_MAX);
                float low = 0, high = 1;  // rows as correlated as the measured share of new experts asks for
                for (unsigned i = 0; i < 10; ++i) {
                    const float middle = (low + high) / 2;
                    if (experts_per_layer(middle, 2) > ROUTES * (1 + fresh_share)) low = middle;
                    else high = middle;
                }
                bench_step(s ? "Inkling" : "Qwen4", bits, low);
            }
        bench_empty();
    }
    return 0;
}
