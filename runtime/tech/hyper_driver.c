// Generated hyper-connection ops. Per-token carry lasts through the current forward only.
#define HYPER_WRITE_POOLED
#include "hyper.c"

#if SME_PREFILL
// MODEL_SME_HYPER (on by default, =0 for NEON): a pass of SME_TOKENS tokens or more does the read's three BF16 products (down and inject on one input,
// then up) as FP32 outer products on SME, the weights widened exactly, instead of NEON dot products. The sums come in
// another order than NEON's, so other last bits: on by default where there is SME.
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

// A one-token read (decode) is one pool phase whose units are 8 columns of all the streams: each computes its up rows
// with dot_bf16_rows, applies the sigmoid and the ordered stream sum (hyper_read_columns) and stores x, so there is no
// mix tensor and no serial pass (the `hyper_mix` row, 81 reads a token). Only where the up product is a pool phase
// (weights x tokens above BF16_MAIN), without MODEL_SME_HYPER; prefill and the other cases take the read below.
static size_t hyper_fuse_elements = BF16_MAIN;  // the pool threshold (tests lower it)
#define HYPER_FUSE_COLUMNS 8
static struct {
    const struct hyper_p *p;
    const uint16_t *up;
    const float *down, *hn;
    float *x;
} hyper_fused;

static void hyper_fused_task(const struct phase *phase, unsigned u)
{
    (void)phase;
    const struct hyper_p *p = hyper_fused.p;
    const unsigned i0 = u * HYPER_FUSE_COLUMNS, count = p->width - i0 < HYPER_FUSE_COLUMNS ? p->width - i0 : HYPER_FUSE_COLUMNS;
    float mix[MODEL_HYPER_STREAMS][HYPER_FUSE_COLUMNS];
    for (unsigned s = 0; s < p->streams; ++s)
        dot_bf16_rows(hyper_fused.up + ((size_t)s * p->width + i0) * p->rank, hyper_fused.down, p->rank, count, mix[s]);
    hyper_read_columns(p, hyper_fused.hn, mix[0], HYPER_FUSE_COLUMNS, i0, count, hyper_fused.x);
}

static bool hyper_fuse_applies(const struct hyper_p *p, unsigned T, bool sme)
{
    return T == 1 && !sme && workers && p->streams <= MODEL_HYPER_STREAMS && p->width % 4 == 0 && p->rank % 8 == 0 &&
           (size_t)p->streams * p->width * p->rank > hyper_fuse_elements;
}

static void hyper_read_product(const struct hyper_p *p, const struct hyper_w *w, const float *H, unsigned first,
                            unsigned T, row_t *output, float *inject)
{
    static struct scratch workspace;
    const unsigned channels = p->streams * p->width;
    const size_t row = (2 * (size_t)channels + p->rank) * sizeof(float);
    const size_t limit = (2 * (size_t)channels + MODEL_HYPER_RANK_MAX) * sizeof(float);
#if MODEL_MIXED_HYPER
    const struct mixed_projection *packed = NULL;
#if !MODEL_COMPACT_HYPER
    if (mixed_hyper && inject)
#endif
    {
        for (size_t i = 0; i < sizeof(mixed_rows) / sizeof(*mixed_rows); ++i)
            if (mixed_rows[i].source == w->down) {
                packed = mixed_rows + i;
                break;
            }
        check(packed && p->rank == MIX_RANK && channels == MIX_CHANNELS, "mixed hyper: unbound projection");
#if MODEL_COMPACT_HYPER
        const size_t groups = (size_t)MIX_CHANNELS * MIX_RANK / 32;
        check(packed->down == w->down && packed->up == w->up &&
              (packed->db == 4 || packed->db == 8) && (packed->ub == 4 || packed->ub == 8) &&
              w->up == w->down + groups * (2 + 4 * packed->db) &&
              w->up + groups * (2 + 4 * packed->ub) <= OPERAND_BYTES &&
              (inject ? w->inject == w->up + groups * (2 + 4 * packed->ub) &&
                        w->inject + (size_t)p->streams * MIX_CHANNELS / 32 * 34 <= OPERAND_BYTES : w->inject == SIZE_MAX),
              "compact hyper: invalid projection");
#else
        check(w->up == w->down + 2ull * MIX_CHANNELS * MIX_RANK, "mixed hyper: unbound projection pair");
#endif
    }
#endif
#if MODEL_GPU_HYBRID
    if (hybrid_prefill && (hybrid_ops & HYBRID_HYPER)
#if MODEL_MIXED_HYPER
        && !packed
#endif
    ) {
        const struct gpu_hyper_read read = {p->width, p->streams, p->rank, T, p->eps, w->norm, w->down, w->up, w->inject};
        if (gpu_hyper_read(&read, H + (size_t)first * channels, output[0], inject)) return;
    }
#endif
    float *Hn = scratch_workspace(&workspace, T * row, BLOCK * limit);
    float *mix = Hn + (size_t)T * channels, *down = mix + (size_t)T * channels;
    const struct kscope outer = kscope_set(K_HYPER, KBITS_BF16);  // the BF16 products of the read (MODEL_PROFILE=kernels)
    kscope_set(K_HYPER_MIX, 0);
    struct hyper_pass pass = {.p = p, .weight = vector_f32(w->norm), .a = H + (size_t)first * channels, .y = Hn};
    span_run(hyper_norm_span, &pass, T, HYPER_SPAN_TOKENS);
    kscope_set(K_HYPER, KBITS_BF16);
#if SME_PREFILL
    const bool sme = sme_hyper && use_sme && T >= sme_tokens;  // decode (T = 1) and shorter passes keep the NEON path and MODEL_HYPER_FUSE
#else
    const bool sme = false;
#endif
#if MODEL_MIXED_HYPER
    if (packed) {
        kscope_set(K_HYPER, packed->db);
#if MODEL_COMPACT_HYPER
        if (inject && T == 1) {
            // Down and injection see the same normalized row. Pack it once per decode read.
            int8_t input[MIX_CHANNELS];
            float scales[MIX_CHANNELS / 32];
            g32_pack(Hn, MIX_CHANNELS / 32, input, scales);
            g32_packed_product(packed->down, packed->db, MIX_RANK, MIX_CHANNELS, input, scales, down, 1);
            kscope_set(K_HYPER, 8);
            g32_packed_product(w->inject, 8, p->streams, MIX_CHANNELS, input, scales, inject, 1);
        } else {
            g32_product(packed->down, packed->db, MIX_RANK, MIX_CHANNELS, Hn, down, T);
            if (inject) {
                kscope_set(K_HYPER, 8);
                g32_product(w->inject, 8, p->streams, MIX_CHANNELS, Hn, inject, T);
            }
        }
#else
        g32_product(packed->down, packed->db, MIX_RANK, MIX_CHANNELS, Hn, down, T);
        const struct bf16_job job = {bf16_rows(w->inject), Hn, inject, p->streams};
        kscope_set(K_HYPER, KBITS_BF16);
        bf16_neon(1, &job, channels, T);
#endif
    } else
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
#if MODEL_MIXED_HYPER
    if (packed) {
        kscope_set(K_HYPER, packed->ub);
        g32_product(packed->up, packed->ub, MIX_CHANNELS, MIX_RANK, down, mix, T);
    } else
#endif
    if (hyper_fuse_applies(p, T, sme)) {
        hyper_fused = (typeof(hyper_fused)){p, bf16_rows(w->up), down, Hn, output[0]};
        const unsigned units = (p->width + HYPER_FUSE_COLUMNS - 1) / HYPER_FUSE_COLUMNS;
        const size_t elements = (size_t)channels * p->rank;
        struct phase *phase = next_phase();
        *phase = (struct phase){.task = hyper_fused_task, .first = {units}, .task_bytes = (double)elements * sizeof(uint16_t),
                                .flops = 2.0 * elements};
        run_pool(phase);
        kscope_set(K_HYPER_MIX, 0);
        if (inject) hyper_inject_row(p, inject);
        kscope = outer;
        return;
    } else if (sme) {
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

static void hyper_read_rows(const struct hyper_p *p, const struct hyper_w *w, const float *H, unsigned first,
                            unsigned T, row_t *output, float *inject)
{
    hyper_read_product(p, w, H, first, T, output, inject);
#if MODEL_DFLASH
    if (inject) df_capture(output, T);
#endif
}
