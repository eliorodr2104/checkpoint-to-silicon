// Check the SME precision paths on an affine Q4 projection without a checkpoint.
#define TEST_SME_OUTLIERS 1
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

#if SME_PREFILL
enum { COLS = MODEL_HIDDEN, ROWS = 32, TOKENS = 67, OUTLIER = 39 };
static const unsigned char section_anchor __attribute__((used, section("__MODEL,__weights"))) = 0;
static float x[TOKENS][COLS], reference[COLS];
static float narrow[TOKENS][ROWS], wide[TOKENS][ROWS], mixed[TOKENS][ROWS];

static unsigned code(unsigned column)
{
    return column == 0 ? 8 : column % 4 ? 10 : 6;
}

static struct weight test_matrix(void)
{
    // Code range [0,15] with group scale .25 and zero point 8. Every row uses the same codes.
    enum { BITS = 4, GROUP = 4 * (2 + 8 * BITS), TILE = 8 + COLS / QUANT_GROUP * GROUP };
    static unsigned char packed[ROWS / 4][TILE];
    for (unsigned tile = 0; tile < ROWS / 4; ++tile) {
        const _Float16 units[] = {.25f, .25f, .25f, .25f};
        memcpy(packed[tile], units, sizeof(units));
        for (unsigned g = 0; g < COLS / QUANT_GROUP; ++g) {
            unsigned char *p = packed[tile] + 8 + g * GROUP;
            memset(p, 1, 4), memset(p + 4, 16, 4);
            for (unsigned j = 0; j < 8; ++j)
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const unsigned col = g * QUANT_GROUP + 4 * j + lane % 4;
                    p[8 + 16 * j + lane] = (uint8_t)(code(col) | (code(col + 32) << 4));
                }
        }
    }
    return (struct weight){(uintptr_t)packed - (uintptr_t)weight_start, BITS, false};
}

static void set_input(void)
{
    for (unsigned t = 0; t < TOKENS; ++t) {
        for (unsigned c = 0; c < COLS; ++c) {
            const float ordinary = .125f * ((int)((c + t) % 7) - 3);
            const float spike = c == 0 ? 256.f : c % 4 ? .348f : -.348f;
            x[t][c] = t == OUTLIER ? spike : ordinary;
        }
        // Generate the input before its rotation. The fixture uses an orthonormal Hadamard with all-positive signs.
        hadamard(x[t], COLS, MODEL_ROTATION_BLOCK_HIDDEN);
        for (unsigned c = 0; c < COLS; ++c) x[t][c] /= sqrtf(MODEL_ROTATION_BLOCK_HIDDEN);
    }
    memcpy(reference, x[OUTLIER], sizeof(reference));
    rotate_input(reference, COLS);
}

static void project(const struct weight *w, float *output, enum input kind, bool promote, unsigned mask)
{
    const unsigned rows = ROWS;
    sme_outliers = promote, sme_int16 = mask;
    quant_multiply_many(1, w, &output, &rows, x[0], COLS, TOKENS, false, kind);
}

static void check_projection(const struct weight *w, bool fused)
{
    sme_fused = fused;
    project(w, narrow[0], INPUT_DOWN, false, 0);
    project(w, wide[0], INPUT_DOWN, false, INPUT_DOWN);
    project(w, mixed[0], INPUT_DOWN, true, 0);
    for (unsigned t = 0; t < TOKENS; ++t)
        assert(!memcmp(mixed[t], t / 32 == OUTLIER / 32 ? wide[t] : narrow[t], sizeof(mixed[t])));
    double expected = 0;
    for (unsigned c = 0; c < COLS; ++c) expected += reference[c] * (.25 * ((int)code(c) - 8));
    assert(fabs(wide[OUTLIER][0] - expected) < fabs(narrow[OUTLIER][0] - expected) / 5);
    project(w, mixed[0], INPUT_DOWN, true, INPUT_DOWN);
    assert(!memcmp(mixed, wide, sizeof(mixed)));
    project(w, mixed[0], INPUT_GATE_UP, true, 0);
    assert(!memcmp(mixed, narrow, sizeof(mixed)));
}

static void check_capped_expert(void)
{
    enum { GROUP = 4 * (2 + 8 * 4), TILE = 8 + MODEL_WIDTH / QUANT_GROUP * GROUP };
    static unsigned char packed[2][COLS / 4][TILE];
    static float input[TOKENS][MODEL_WIDTH], scalar[TOKENS][COLS], reference_up[TOKENS][COLS];
    static float actual[TOKENS][COLS], actual_up[TOKENS][COLS];
    struct weight matrices[2];
    for (unsigned m = 0; m < 2; ++m) {
        matrices[m] = at_address(packed[m][0], 4);
        for (unsigned tile = 0; tile < COLS / 4; ++tile) {
            const _Float16 units[] = {.25f, .375f, .5f, .75f};
            memcpy(packed[m][tile], units, sizeof(units));
            for (unsigned g = 0; g < MODEL_WIDTH / QUANT_GROUP; ++g) {
                unsigned char *p = packed[m][tile] + 8 + g * GROUP;
                memset(p, 1, 4), memset(p + 4, 16, 4);
                for (unsigned i = 0; i < 128; ++i) {
                    const unsigned code = (i * 3 + tile * 7 + g * 5 + m * 11) & 15;
                    p[8 + i] = (uint8_t)(code | (((code + tile + m * 3) & 15) << 4));
                }
            }
        }
    }
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned c = 0; c < MODEL_WIDTH; ++c)
            input[t][c] = t ? (t % 7 ? .25f : 16.f) * ((int)((t * 17 + c * 3) % 29) - 14) : (c & 1 ? -0.0f : 0.0f);

    const struct moe_c expert = {.gate_cap = 2.5f, .up_cap = 3.25f};
    const unsigned rows[] = {COLS, COLS};
    float *expected[] = {scalar[0], reference_up[0]}, *result[] = {actual[0], actual_up[0]};
    const unsigned lengths[] = {33, TOKENS};
    bool positive = false, negative = false, saturated = false;
    for (unsigned wide = 0; wide < 2; ++wide)
        for (unsigned shape = 0; shape < sizeof(lengths) / sizeof(*lengths); ++shape) {
            const unsigned T = lengths[shape];
            sme_int16 = wide ? INPUT_GATE_UP : 0;
            sme_fused = true;
            quant_multiply_many(2, matrices, expected, rows, input[0], MODEL_WIDTH, T, false, INPUT_GATE_UP);
            for (unsigned t = 0; t < T; ++t)
                for (unsigned c = 0; c < COLS; ++c) {
                    const float g = scalar[t][c], u = reference_up[t][c];
                    positive |= g > 0;
                    negative |= g < 0;
                    saturated |= fabsf(g) > 8 * expert.gate_cap && fabsf(u) > 8 * expert.up_cap;
                    scalar[t][c] = tanhf(g / expert.gate_cap) * expert.gate_cap * (1 / (1 + expf(-g)))
                                 * (tanhf(u / expert.up_cap) * expert.up_cap);
                }
            const size_t bytes = T * sizeof(*scalar);
            const uint64_t batches = sme_capped_batches;
            sme_capped_epilogue = false;
            moe_sme_gate_up(&expert, matrices, result, COLS, input[0], T);
            assert(!memcmp(scalar, actual, bytes) && !memcmp(reference_up, actual_up, bytes));
            assert(sme_capped_batches == batches);

            sme_capped_epilogue = true;
            memset(actual_up, 0x5a, bytes);
            moe_sme_gate_up(&expert, matrices, result, COLS, input[0], T);
            assert(!memcmp(scalar, actual, bytes) && sme_capped_batches == batches + 1);
            for (size_t i = 0; i < bytes; ++i) assert(((const unsigned char *)actual_up)[i] == 0x5a);
            assert(!chain_ready);

            sme_fused = false;
            moe_sme_gate_up(&expert, matrices, result, COLS, input[0], T);
            assert(!memcmp(scalar, actual, bytes) && !memcmp(reference_up, actual_up, bytes));
            assert(sme_capped_batches == batches + 1);
        }
    assert(positive && negative && saturated);
    puts("test_sme_outliers: capped worker epilogue matches scalar and panel fallback in int8/int16, including partial tiles");
}
#endif

int main(void)
{
#if SME_PREFILL
    int hardware = 0;
    size_t size = sizeof(hardware);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &hardware, &size, NULL, 0) || !hardware) {
        puts("test_sme_outliers: SME2 unavailable");
        return 0;
    }
    use_sme = true;
    sme_tokens = 32;
    set_input();
    const struct weight w = test_matrix();
    check_projection(&w, true);
    check_projection(&w, false);
    check_capped_expert();
    puts("test_sme_outliers: exact selected tiles on fused and panel paths, lower error on the synthetic outlier");
#else
    puts("test_sme_outliers: SME2 kernels unavailable");
#endif
    return 0;
}
