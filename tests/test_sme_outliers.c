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
    return (struct weight){(uintptr_t)packed - (uintptr_t)weight_start, BITS};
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
    puts("test_sme_outliers: exact selected tiles on fused and panel paths, lower error on the synthetic outlier");
#else
    puts("test_sme_outliers: SME2 kernels unavailable");
#endif
    return 0;
}
