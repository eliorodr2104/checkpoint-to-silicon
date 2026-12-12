// Generated hyper-connection ops. Per-token carry lasts through the current forward only.
#include "hyper.c"

#if SME_PREFILL
// MODEL_SME_HYPER=1: a pass of SME_TOKENS tokens or more does the read's three BF16 products (down and inject on one input,
// then up) as FP32 outer products on SME, the weights widened exactly, instead of NEON dot products. The sums come in
// another order than NEON's, so other last bits: off by default.
static bool sme_hyper;
#endif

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
    const uint64_t at = kernel_begin();
    hyper_expand(&p, input[0], T, H);
    const struct kscope outer = kscope_set(K_HYPER_MIX, 0);
    kernel_end(at, 0, 0);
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
    uint64_t at = kernel_begin();
    hyper_norm(p, vector_f32(w->norm), H + (size_t)first * channels, T, Hn);
    kernel_end(at, 0, 0);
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
    at = kernel_begin();
    hyper_mid(p, down, T);
    kernel_end(at, 0, 0);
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
    at = kernel_begin();
    hyper_read(p, Hn, mix, T, output[0], inject);
    kernel_end(at, 0, 0);
    kscope = outer;
}
