// Generated hyper-connection ops. Per-token carry lasts through the current forward only.
#define HYPER_WRITE_POOLED
#include "hyper.c"

#if SME_PREFILL
// MODEL_SME_HYPER=1: a pass of SME_TOKENS tokens or more does the read's three BF16 products (down and inject on one input,
// then up) as FP32 outer products on SME, the weights widened exactly, instead of NEON dot products. The sums come in
// another order than NEON's, so other last bits: off by default.
static bool sme_hyper;
#endif

// The elementwise passes are per token, so token ranges of them in the pool give the bits of one pass (span_run).
#define HYPER_SPAN_TOKENS 16
struct hyper_pass {
    const struct hyper_p *p;
    const float *weight, *a, *b;
    float *x, *y, *inject;
    const float *in;
};

static void hyper_expand_span(void *context, unsigned first, unsigned last)
{
    const struct hyper_pass *c = context;
    hyper_expand(c->p, c->in + (size_t)first * c->p->width, last - first, c->y + (size_t)first * c->p->streams * c->p->width);
}

static void hyper_norm_span(void *context, unsigned first, unsigned last)
{
    const struct hyper_pass *c = context;
    const size_t channels = (size_t)c->p->streams * c->p->width;
    hyper_norm(c->p, c->weight, c->a + first * channels, last - first, c->y + first * channels);
}

static void hyper_mid_span(void *context, unsigned first, unsigned last)
{
    const struct hyper_pass *c = context;
    hyper_mid(c->p, c->y + (size_t)first * c->p->rank, last - first);
}

static void hyper_read_span(void *context, unsigned first, unsigned last)
{
    const struct hyper_pass *c = context;
    const size_t channels = (size_t)c->p->streams * c->p->width;
    hyper_read(c->p, c->a + first * channels, c->b + first * channels, last - first, c->x + (size_t)first * c->p->width,
               c->inject ? c->inject + (size_t)first * c->p->streams : NULL);
}

static void hyper_write_span(void *context, unsigned first, unsigned last)
{
    const struct hyper_pass *c = context;
    hyper_write_rows(c->p, c->y + (size_t)first * c->p->streams * c->p->width, c->in + (size_t)first * c->p->width,
                     c->weight + (size_t)first * c->p->streams, last - first);
}

static void hyper_write(const struct hyper_p *p, float *H, const float *y, const float *weights, unsigned T)
{
    const struct kscope outer = kscope_set(K_HYPER_MIX, 0);
    const struct hyper_pass pass = {.p = p, .weight = weights, .y = H, .in = y};
    span_run(hyper_write_span, (void *)&pass, T, HYPER_SPAN_TOKENS);
    kscope = outer;
    if (hyper_after_write) hyper_after_write(H, T);
}

static float *hyper_rows_storage(unsigned rows, unsigned injections, unsigned T)
{
    static struct scratch buffers;
    const unsigned widest = MODEL_WIDTH > MODEL_HYPER_STREAMS ? MODEL_WIDTH : MODEL_HYPER_STREAMS;
    const size_t elements = (size_t)T * ((size_t)rows * MODEL_WIDTH + (size_t)injections * MODEL_HYPER_STREAMS);
    check(T && T <= BLOCK && rows + injections < MODEL_HYPER_BUFFERS, "hyper: invalid buffer shape");
    return scratch_workspace(&buffers, elements * sizeof(float), (size_t)BLOCK * widest * (MODEL_HYPER_BUFFERS - 1) * sizeof(float));
}

static float *hyper_begin(const row_t *input, unsigned T)
{
    static struct scratch carry;
    const struct hyper_p p = {.streams = MODEL_HYPER_STREAMS, .width = MODEL_WIDTH};
    const size_t row = (size_t)p.streams * p.width * sizeof(float);
    float *H = scratch_workspace(&carry, T * row, BLOCK * row);
    const struct kscope outer = kscope_set(K_HYPER_MIX, 0);
    const struct hyper_pass pass = {.p = &p, .in = input[0], .y = H};
    span_run(hyper_expand_span, (void *)&pass, T, HYPER_SPAN_TOKENS);
    kscope = outer;
    return H;
}

static void hyper_read_rows(const struct hyper_p *p, const struct hyper_w *w, const float *H, unsigned first,
                            unsigned T, row_t *output, float *inject)
{
    static struct scratch workspace;
    const unsigned channels = p->streams * p->width;
    const size_t row = (2 * (size_t)channels + p->rank) * sizeof(float);
    const size_t limit = (2 * (size_t)channels + MODEL_HYPER_RANK_MAX) * sizeof(float);
    float *Hn = scratch_workspace(&workspace, T * row, BLOCK * limit);
    float *mix = Hn + (size_t)T * channels, *down = mix + (size_t)T * channels;
    const struct kscope outer = kscope_set(K_HYPER, KBITS_BF16);  // the BF16 products of the read (MODEL_PROFILE=kernels)
    kscope_set(K_HYPER_MIX, 0);
    struct hyper_pass pass = {.p = p, .weight = vector_f32(w->norm), .a = H + (size_t)first * channels, .y = Hn};
    span_run(hyper_norm_span, &pass, T, HYPER_SPAN_TOKENS);
    kscope_set(K_HYPER, KBITS_BF16);
#if SME_PREFILL
    const bool sme = sme_hyper;  // bf16_multiply takes SME for T >= sme_tokens and NEON below
#else
    const bool sme = false;
#endif
    if (sme) {
        const size_t offsets[2] = {w->down, w->inject};
        const unsigned rows[2] = {p->rank, p->streams};
        float *const outputs[2] = {down, inject};
        bf16_multiply(inject ? 2 : 1, offsets, rows, outputs, Hn, channels, T);
    } else {
        struct bf16_job jobs[2] = {{bf16_rows(w->down), Hn, down, p->rank}};
        if (inject) jobs[1] = (struct bf16_job){bf16_rows(w->inject), Hn, inject, p->streams};
        bf16_neon(inject ? 2 : 1, jobs, channels, T);
    }
    kscope_set(K_HYPER_MIX, 0);
    pass.y = down;
    span_run(hyper_mid_span, &pass, T, HYPER_SPAN_TOKENS);
    kscope_set(K_HYPER, KBITS_BF16);
    if (sme) {
        const unsigned rows = channels;
        float *const output = mix;
        bf16_multiply(1, &w->up, &rows, &output, down, p->rank, T);
    } else {
        const struct bf16_job up = {bf16_rows(w->up), down, mix, channels};
        bf16_neon(1, &up, p->rank, T);
    }
    kscope_set(K_HYPER_MIX, 0);
    pass = (struct hyper_pass){.p = p, .a = Hn, .b = mix, .x = output[0], .inject = inject};
    span_run(hyper_read_span, &pass, T, HYPER_SPAN_TOKENS);
    kscope = outer;
}
