// An expert on SME with a width per matrix (gate/up, down, a ternary one at its 2-bit compute codes), without a
// checkpoint: moe_sme_expert, the call the MoE block makes, on random packed matrices of the formats an expert can have.
// Against exact weights (the rows quant_lookup decodes) the SME expert stays within a few times NEON's error, the fused
// and panel paths agree bit for bit, and the panel reservation does not depend on the widths.
#define TEST_SME_OUTLIERS 1
#define MODEL_EXPERT_PROJECTION_V1 1
#define MODEL_EXPERT_PROJECTION_V2 1
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

#if SME_PREFILL
enum { F = MODEL_HIDDEN, W = MODEL_WIDTH, TOKENS = 70 };
static const unsigned char section_anchor __attribute__((used, section("__MODEL,__weights"))) = 0;
_Alignas(16) static unsigned char extent[3 * 13440];  // the widest expert: three 4-bit matrices of F x W
static float x[TOKENS][W], gate_rows[F][W], up_rows[F][W], down_rows[W][F];
static float reference[TOKENS][W], neon[TOKENS][W], fused[TOKENS][W], panel[TOKENS][W], hidden[TOKENS][F], up[TOKENS][F];
static uint32_t seed = 12345;

static unsigned random_below(unsigned n)
{
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) % n;
}

// rows x cols in the runtime's tile layout at `bits`, random codes; ternary: the 2-bit codes 0..2 around a zero of 2
// half steps, i.e. -scale, 0, scale (what a T1 matrix is after the unpack). Affine: codes around the middle of the range.
static unsigned char *fill(unsigned char *p, unsigned bits, bool ternary, unsigned rows, unsigned cols)
{
    const unsigned group = 4 * (2 + 8 * bits);
    for (unsigned tile = 0; tile < rows / 4; ++tile) {
        _Float16 units[4];
        for (unsigned r = 0; r < 4; ++r) units[r] = (_Float16)(.015625f * (1 + random_below(3)));
        memcpy(p, units, sizeof(units)), p += 8;
        for (unsigned g = 0; g < cols / QUANT_GROUP; ++g, p += group) {
            for (unsigned r = 0; r < 4; ++r) p[r] = (unsigned char)(1 + random_below(4)), p[4 + r] = (unsigned char)(ternary ? 2 : (1u << bits) - 1);
            for (unsigned i = 0; i < 32 * bits; ++i)
                p[8 + i] = ternary ? (unsigned char)(random_below(3) | random_below(3) << 2 | random_below(3) << 4 | random_below(3) << 6)
                                   : (unsigned char)random_below(256);
        }
    }
    return p;
}

static double relative_error(const float *a, const float *b, size_t n)
{
    double difference = 0, power = 0;
    for (size_t i = 0; i < n; ++i) difference += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), power += (double)b[i] * b[i];
    return sqrt(difference / power);
}

static void expert(const struct moe_c *c, struct weight where, unsigned n, float (*out)[W])
{
    moe_sme_expert(c, where, x[0], n, hidden[0], up[0], out[0]);
}

// Gate/up width g and down width d (1: ternary). Returns SME's error against the exact weights.
static void check_format(unsigned g, unsigned d, unsigned tokens, double tolerance_sme, double tolerance_neon)
{
    const unsigned format = expert_projection_v1(g, d), compute = expert_compute_format(format);
    const unsigned gate_width = g == 1 ? 2 : g, down_width = d == 1 ? 2 : d;
    unsigned char *p = fill(extent, gate_width, g == 1, F, W);
    p = fill(p, gate_width, g == 1, F, W);
    fill(p, down_width, d == 1, W, F);
    const struct expert_collection collection = {1, 1, F, 0, NULL, NULL};
    const struct moe_c c = {.experts = &collection};
    const struct weight where = at_address(extent, compute);
    assert(expert_has_ternary(format) == (g == 1 || d == 1));

    // Exact weights, then the expert as the C model computes it: down(silu(gate x) up x).
    const struct weight matrices[3] = {expert_matrix(&collection, where, 0), expert_matrix(&collection, where, 1), expert_matrix(&collection, where, 2)};
    assert(matrices[0].bits == gate_width && matrices[1].bits == gate_width && matrices[2].bits == down_width);
    for (unsigned r = 0; r < F; ++r) quant_lookup(matrices[0], r, gate_rows[r], W), quant_lookup(matrices[1], r, up_rows[r], W);
    for (unsigned r = 0; r < W; ++r) quant_lookup(matrices[2], r, down_rows[r], F);
    for (unsigned t = 0; t < tokens; ++t) {
        double inner[F];
        for (unsigned i = 0; i < F; ++i) {
            double a = 0, b = 0;
            for (unsigned k = 0; k < W; ++k) a += (double)gate_rows[i][k] * x[t][k], b += (double)up_rows[i][k] * x[t][k];
            inner[i] = a / (1 + exp(-a)) * b;
        }
        for (unsigned i = 0; i < W; ++i) {
            double sum = 0;
            for (unsigned k = 0; k < F; ++k) sum += (double)down_rows[i][k] * inner[k];
            reference[t][i] = (float)sum;
        }
    }

    use_sme = false;
    expert(&c, where, tokens, neon);
    use_sme = true;
    sme_fused = true;
    expert(&c, where, tokens, fused);
    sme_fused = false;
    expert(&c, where, tokens, panel);
    sme_fused = true;
    const double e_neon = relative_error(neon[0], reference[0], (size_t)tokens * W);
    const double e_sme = relative_error(fused[0], reference[0], (size_t)tokens * W);
    printf("test_sme_expert: gate/up %u down %u, %u tokens, int%u operands: relative error vs exact weights NEON %.2e SME %.2e\n", g, d,
           tokens, sme_int16 & INPUT_GATE_UP ? 16 : 8, e_neon, e_sme);
    assert(!memcmp(fused, panel, (size_t)tokens * sizeof(*fused)));  // integer sums: both paths give the same bits
    assert(e_neon <= tolerance_neon && e_sme <= tolerance_sme);
    if (sme_int16 & INPUT_GATE_UP) {  // int16 operands of 2-4 bit codes come through low/high byte tables or arithmetic: the same words
        fused_s16_lut = false;
        expert(&c, where, tokens, panel);
        fused_s16_lut = true;
        assert(!memcmp(fused, panel, (size_t)tokens * sizeof(*fused)));
    }
    if (!(sme_int16 & INPUT_GATE_UP)) {  // int8 operands expand 2-5 bit codes through tables or arithmetic: the same integers
        fused_tables = false;
        expert(&c, where, tokens, panel);
        fused_tables = true;
        assert(!memcmp(fused, panel, (size_t)tokens * sizeof(*fused)));
    }
}
#endif

// The block's gather and accumulate for one expert, in the pool and on main alone: the same bytes (a token picks an expert once).
static void idle(const struct phase *phase, unsigned unit) { (void)phase, (void)unit; }

static void check_expert_rows(void)
{
    static float gathered[2][TOKENS][W], down[TOKENS][W], out[2][TOKENS][W];
    static unsigned token[TOKENS];
    static float weight[TOKENS];
    unsigned n = 0;
    for (unsigned t = 0; t < TOKENS; ++t)
        if (random_below(4)) token[n] = t, weight[n++] = (float)random_below(1000) / 997;
    for (unsigned j = 0; j < n; ++j)
        for (unsigned c = 0; c < W; ++c) down[j][c] = ((int)random_below(2001) - 1000) / 777.f;
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned c = 0; c < W; ++c) out[0][t][c] = out[1][t][c] = ((int)random_below(2001) - 1000) / 1000.f;
    tasks(idle, 1);
    for (unsigned pooled = 0; pooled < 2; ++pooled) {
        elementwise_pool = pooled;
        const struct expert_rows rows = {token, weight, x, gathered[pooled], out[pooled], down};
        span_run(expert_gather_span, (void *)&rows, n, EXPERT_SPAN_ROWS);
        span_run(expert_add_span, (void *)&rows, n, EXPERT_SPAN_ROWS);
    }
    elementwise_pool = true;
    for (unsigned j = 0; j < n; ++j) assert(!memcmp(gathered[0][j], x[token[j]], sizeof(x[0])));
    assert(n > 2 * EXPERT_SPAN_ROWS && !memcmp(gathered[0], gathered[1], sizeof(gathered[0])) && !memcmp(out[0], out[1], sizeof(out[0])));
}


// MODEL_SME_ACT_REUSE: a layer's tokens prepared once (expert_prepare_span) and placed into an expert's tiles
// (expert_place_span) hold the words, scales and sums sme_prepare makes from the gathered rows, and the expert run on them
// gives the same bytes as the expert on the gathered rows, int16 and int8 operands, plain and softcapped, 33 and 67 rows
// of overlapping selections (a token in several experts). The expert's x is garbage on the placed runs: nothing reads it.
static void check_act_reuse(void)
{
    static float gathered[TOKENS][W], garbage[TOKENS][W], old_out[3][TOKENS][W], new_out[3][TOKENS][W];
    static float old_hidden[TOKENS][F], old_up[TOKENS][F], new_hidden[TOKENS][F], new_up[TOKENS][F];
    static struct sme_input reference;
    static unsigned list[TOKENS], token[TOKENS];
    static const float sentinel = 7.5f;
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned c = 0; c < W; ++c) garbage[t][c] = sentinel;
    // layer inputs with a spread of magnitudes (and a zero row: scale 1 and zero words)
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned c = 0; c < W; ++c) x[t][c] = t == 9 ? 0 : ((int)random_below(2001) - 1000) / 1000.f * (1 + t % 5 * 3);
    const unsigned g = 4, d = 3;
    unsigned char *p = fill(extent, g, false, F, W);
    p = fill(p, g, false, F, W);
    fill(p, d, false, W, F);
    const struct expert_collection collection = {1, 1, F, 0, NULL, NULL};
    struct moe_c c = {.experts = &collection};
    const struct weight where = at_address(extent, expert_compute_format(expert_projection_v1(g, d)));
    tasks(idle, 1);
    assert(workers);
    const unsigned counts[] = {33, 67, 40};
    for (unsigned capped = 0; capped < 2; ++capped)
        for (unsigned narrow = 0; narrow < 2; ++narrow)
            for (unsigned k = 0; k < sizeof(counts) / sizeof(*counts); ++k) {
                const unsigned n = counts[k];
                sme_int16 = narrow ? 0 : 15;
                c.gate_cap = capped ? 2.5f : 0, c.up_cap = capped ? 3.5f : 0;
                sme_capped_epilogue = capped;
                // n distinct tokens in a scrambled order, the rest of the layer unused by this expert
                unsigned needed = 0;
                for (unsigned t = 0; t < TOKENS; ++t) list[needed++] = t;
                for (unsigned j = 0; j < n; ++j) token[j] = (j * 37 + k * 11) % TOKENS;
                for (unsigned a = 0; a < n; ++a)
                    for (unsigned b = a + 1; b < n; ++b)
                        if (token[a] == token[b]) token[b] = (token[b] + 1) % TOKENS, b = a;
                for (unsigned j = 0; j < n; ++j) memcpy(gathered[j], x[token[j]], sizeof(x[0]));
                // the tiles: sme_prepare on the gathered rows against the prepared rows placed
                const unsigned groups = (n + 31) / 32 * 8;
                sme_shape(&reference, W, n, narrow);
                for (unsigned q = 0; q < groups; ++q) sme_prepare(&reference, gathered[0], 4 * q);
                sme_shape(&fused_input, W, 1, narrow);
                expert_prepare_job.x = x, expert_prepare_job.list = list;
                span_run(expert_prepare_span, NULL, needed, 4);
                sme_shape(&fused_input, W, n, narrow);
                struct expert_place place = {token, n};
                span_run(expert_place_span, &place, groups, 2);
                const unsigned words = narrow ? W / 4 : W / 2;
                for (unsigned tile = 0; tile < (n + 31) / 32; ++tile)
                    for (unsigned q = 0; q < words; ++q)
                        assert(!memcmp(reference.words[tile][q], fused_input.words[tile][q], sizeof(reference.words[0][0])));
                for (unsigned t = 0; t < groups * 4; ++t) {
                    assert(!memcmp(reference.scale[t], fused_input.scale[t], reference.spans * sizeof(float)));
                    assert(reference.sum[t] == fused_input.sum[t] || (t >= n && !fused_input.sum[t]));
                }
                // the expert on both
                moe_sme_expert(&c, where, gathered[0], n, old_hidden[0], old_up[0], old_out[0][0]);
                sme_shape(&fused_input, W, n, narrow);
                span_run(expert_place_span, &place, groups, 2);
                fused_x_ready = garbage[0];
                moe_sme_expert(&c, where, garbage[0], n, new_hidden[0], new_up[0], new_out[0][0]);
                assert(!fused_x_ready);
                assert(!memcmp(old_hidden, new_hidden, (size_t)n * sizeof(old_hidden[0])));
                assert(!memcmp(old_up, new_up, (size_t)n * sizeof(old_up[0])));
                assert(!memcmp(old_out[0], new_out[0], (size_t)n * sizeof(old_out[0][0])));
            }
    sme_int16 = 15, sme_capped_epilogue = false;
    // a ready flag for another x is ignored: the call prepares its own input
    fused_x_ready = garbage[0];
    moe_sme_expert(&c, where, gathered[0], 33, old_hidden[0], old_up[0], old_out[0][0]);
    assert(!fused_x_ready);
}

// MODEL_SME_DELTA4: DeltaNet's four-matrix input projection (INPUT_OTHER) on the fused SME path gives, per matrix, the bytes
// of four separate SME products of the same input at the precision of q/k/v (integer sums are exact and the activations
// are the same); off, or with a matrix that is not whole 32-row panels, or ungated-only, or the panel path: not taken. The flag
// is on by default: with use_sme false (no SME) the NEON phase takes it and the bytes are those of the flag off.
static void check_delta4(void)
{
    const unsigned rows[4] = {96, 64, 32, 32}, bits[4] = {4, 3, 4, 2}, n = 40;
    size_t bytes = 0;
    for (unsigned k = 0; k < 4; ++k) bytes += (size_t)rows[k] * quant_row_bytes(bits[k], W);
    unsigned char *store = aligned_alloc(16, (bytes + 63) / 64 * 64);
    assert(store);
    struct weight weight[4];
    unsigned char *at = store;
    for (unsigned k = 0; k < 4; ++k) weight[k] = at_address(at, bits[k]), at = fill(at, bits[k], false, rows[k], W);
    static float four[4][TOKENS * 96], one[4][TOKENS * 96];
    float *y4[4] = {four[0], four[1], four[2], four[3]};
    tasks(idle, 1);
    assert(workers);
    use_sme = true, sme_tokens = 1, sme_fused = true;
    for (unsigned wide = 0; wide < 2; ++wide) {
        sme_int16 = wide ? 15 : 0;
        sme_delta4 = false;
        assert(!sme_takes(4, rows, false, INPUT_OTHER));
        sme_delta4 = true;
        assert(sme_takes(4, rows, false, INPUT_OTHER) && sme_takes(3, rows, false, INPUT_OTHER));
        assert(!sme_takes(4, rows, true, INPUT_OTHER) && !sme_takes(4, rows, false, INPUT_QKV));
        const unsigned misaligned[4] = {96, 64, 32, 36};
        assert(!sme_takes(4, misaligned, false, INPUT_OTHER));
        sme_fused = false;
        assert(!sme_takes(4, rows, false, INPUT_OTHER));
        sme_fused = true;
        memset(four, 0x55, sizeof(four));
        quant_multiply_many(4, weight, y4, rows, x[0], W, n, false, INPUT_OTHER);
        for (unsigned k = 0; k < 4; ++k) {
            memset(one[k], 0x55, sizeof(one[k]));
            quant_multiply_many(1, weight + k, &(float *){one[k]}, rows + k, x[0], W, n, false, INPUT_QKV);
            assert(!memcmp(four[k], one[k], (size_t)n * rows[k] * sizeof(float)));
            assert(four[k][0] != 0 || four[k][1] != 0);
        }
    }
    {   // no SME, flag on or off: the NEON phase, same bytes
        static float neon_on[4][TOKENS * 96], neon_off[4][TOKENS * 96];
        float *on[4] = {neon_on[0], neon_on[1], neon_on[2], neon_on[3]}, *off[4] = {neon_off[0], neon_off[1], neon_off[2], neon_off[3]};
        use_sme = false;
        sme_delta4 = true;
        quant_multiply_many(4, weight, on, rows, x[0], W, n, false, INPUT_OTHER);
        sme_delta4 = false;
        quant_multiply_many(4, weight, off, rows, x[0], W, n, false, INPUT_OTHER);
        for (unsigned k = 0; k < 4; ++k) assert(!memcmp(neon_on[k], neon_off[k], (size_t)n * rows[k] * sizeof(float)));
        use_sme = true;
    }
    sme_delta4 = false, sme_int16 = 15;
    free(store);
}

int main(void)
{
#if SME_PREFILL
    int hardware = 0;
    size_t size = sizeof(hardware);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &hardware, &size, NULL, 0) || !hardware) {
        puts("test_sme_expert: SME2 unavailable");
        return 0;
    }
    assert(!setenv("MODEL_THREADS", "2", 1));
    use_sme = true, sme_tokens = 1;
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned c = 0; c < W; ++c) x[t][c] = ((int)random_below(2001) - 1000) / 1000.f;
    // gate/up g, down d: 3/4, 4/2, 2/3 mixed affine; 1/3, 3/1 ternary in either position; 3/3 and 1/1 scalar (regression).
    // A full 70-token pass (two tiles and a partial one) and a short one, int16 and int8 operands.
    const unsigned formats[][2] = {{3, 4}, {4, 2}, {2, 3}, {1, 3}, {3, 1}, {3, 3}, {4, 4}, {1, 1}};
    for (unsigned narrow = 0; narrow < 2; ++narrow) {
        sme_int16 = narrow ? 0 : 15;
        for (unsigned i = 0; i < sizeof(formats) / sizeof(*formats); ++i)
            for (unsigned shape = 0; shape < 2; ++shape)
                check_format(formats[i][0], formats[i][1], shape ? 5 : TOKENS, narrow ? 0.03 : 0.003, 0.03);
        // The panels hold int16 operands of 32-row panels whatever the width: both shapes are sized by rows x cols.
        assert(sme_panel_capacity == (size_t)2 * F * W * 2 && sme_panel_capacity >= (size_t)W * F * 2);
    }
    check_expert_rows();
    check_act_reuse();
    check_delta4();
    puts("test_sme_expert: gather and accumulate of an expert's rows in the pool = on main; rows prepared once per layer and placed = prepared per expert; mixed-width and ternary experts on SME match exact weights, fused = panel, panels sized by shape");
#else
    puts("test_sme_expert: SME2 kernels unavailable");
#endif
    return 0;
}
