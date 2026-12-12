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
    // MODEL_SME_BALANCE changes only the timing: the fused phases (checked against the panel path bit for bit) run with it too.
    for (unsigned balance = 0; balance < 2; ++balance)
        for (unsigned narrow = 0; narrow < 2; ++narrow) {
            sme_balance = balance;
            sme_int16 = narrow ? 0 : 15;
            for (unsigned i = 0; i < sizeof(formats) / sizeof(*formats); ++i)
                for (unsigned shape = 0; shape < 2; ++shape)
                    check_format(formats[i][0], formats[i][1], shape ? 5 : TOKENS, narrow ? 0.03 : 0.003, 0.03);
            // The panels hold int16 operands of 32-row panels whatever the width: both shapes are sized by rows x cols.
            assert(sme_panel_capacity == (size_t)2 * F * W * 2 && sme_panel_capacity >= (size_t)W * F * 2);
        }
    check_expert_rows();
    puts("test_sme_expert: gather and accumulate of an expert's rows in the pool = on main; mixed-width and ternary experts on SME match exact weights, fused = panel, panels sized by shape");
#else
    puts("test_sme_expert: SME2 kernels unavailable");
#endif
    return 0;
}
