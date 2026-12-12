// The SME BF16 product (bf16_multiply with use_sme) against the arithmetic it replaced, without a checkpoint: scalar widening
// of the weight panel, scalar input transpose, sme_outer's staging tile and a scalar scatter. The transposes and ZA's
// vertical stores only move values, so the outputs must match bit for bit, for matrices with a partial last panel, a
// partial last token tile and the 4-row matrices a hyper inject product is. Against the NEON dot products the sums differ
// only in their order.
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

#if SME_PREFILL
enum { MAX_ROWS = 100, MAX_COLS_TEST = 264, MAX_T = 70 };
static uint16_t payload[2][MAX_ROWS * MAX_COLS_TEST] __attribute__((used, section("__MODEL,__weights")));
static float x[MAX_T * MAX_COLS_TEST], got[2][MAX_T * MAX_ROWS], expected[2][MAX_T * MAX_ROWS], neon[2][MAX_T * MAX_ROWS];

static float value(unsigned i, unsigned seed)
{
    uint32_t bits = (i + 1) * 2654435761u ^ (seed + 7) * 1664525u;
    bits ^= bits >> 13;
    return ((int)(bits >> 24) - 128) * .0078125f;
}

// What bf16_sme_task and bf16_transpose_task did before ZA's vertical stores: values through scalar loops.
static void reference(const uint16_t *w, unsigned rows, unsigned cols, unsigned T, float *y)
{
    static float xt[(MAX_T + 31) / 32 * MAX_COLS_TEST * 32] __attribute__((aligned(128))), panel[MAX_COLS_TEST * 32] __attribute__((aligned(128)));
    for (unsigned tile = 0; tile < (T + 31) / 32; ++tile)
        for (unsigned r = 0; r < 32; ++r)
            for (unsigned c = 0; c < cols; ++c)
                xt[((size_t)tile * cols + c) * 32 + r] = 32 * tile + r < T ? x[(size_t)(32 * tile + r) * cols + c] : 0;
    for (unsigned r0 = 0; r0 < rows; r0 += 32) {
        const unsigned n = rows - r0 < 32 ? rows - r0 : 32;
        for (unsigned i = 0; i < 32; ++i)
            for (unsigned c = 0; c < cols; ++c) panel[(size_t)c * 32 + i] = i < n ? bf16_float(w[(size_t)(r0 + i) * cols + c]) : 0;
        float st[32][32];
        for (unsigned t0 = 0; t0 < T; t0 += 32) {
            sme_outer(panel, 32, xt + (size_t)(t0 / 32) * cols * 32, 32, st, cols);
            for (unsigned r = 0; r < 32 && t0 + r < T; ++r)
                for (unsigned i = 0; i < n; ++i) y[(size_t)(t0 + r) * rows + r0 + i] = st[i][r];
        }
    }
}

static void compare(unsigned rows, unsigned cols, unsigned T)
{
    for (unsigned m = 0; m < 2; ++m)
        for (unsigned i = 0; i < rows * cols; ++i) {
            const float v = value(i, m) * (i % 7 ? 1.f : 4.f);
            uint32_t bits;
            memcpy(&bits, &v, sizeof(bits));
            payload[m][i] = (uint16_t)(bits >> 16);
        }
    for (unsigned i = 0; i < T * cols; ++i) x[i] = value(i, 9) * 3;
    const size_t offset[2] = {(uintptr_t)payload[0] - (uintptr_t)weight_start, (uintptr_t)payload[1] - (uintptr_t)weight_start};
    const unsigned size[2] = {rows, rows < 8 ? rows : rows / 2 + 1};  // the second matrix has its own, shorter rows
    float *const y[2] = {got[0], got[1]};
    memset(got, 0xff, sizeof(got));
    use_sme = true, sme_tokens = 32;
    bf16_multiply(2, offset, size, y, x, cols, T);
    for (unsigned m = 0; m < 2; ++m) {
        reference(payload[m], size[m], cols, T, expected[m]);
        assert(!memcmp(got[m], expected[m], sizeof(float) * T * size[m]));
    }
    use_sme = false;
    float *const z[2] = {neon[0], neon[1]};
    bf16_multiply(2, offset, size, z, x, cols, T);
    for (unsigned m = 0; m < 2; ++m)
        for (unsigned i = 0; i < T * size[m]; ++i) assert(fabsf(got[m][i] - neon[m][i]) <= 1e-4f * (1 + fabsf(neon[m][i])));
}

int main(void)
{
    memory.bounded = true;
    memory.total = 64 * (1u << 20);
    compare(70, 64, 70);    // a partial last panel and a partial last token tile
    compare(4, 96, 33);     // a 4-row matrix, one token past a tile
    compare(1, 96, 40);     // a 1-row matrix: the shared expert's mixing gate
    compare(32, 8, 32);     // exactly one tile, the narrowest depth
    compare(96, 264, 65);   // three panels, a 1-token last tile
    puts("test_bf16_sme: SME BF16 products identical to the scalar-transposed arithmetic, within 1e-4 of NEON");
    return 0;
}
#else
int main(void)
{
    puts("test_bf16_sme: no SME in this build");
    return 0;
}
#endif
