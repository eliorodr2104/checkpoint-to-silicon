// Build with -DEMIT_Q4 to write forward.h; build again with that header, the runtime fixture's
// forward.h renamed fixture_forward.h, and MODEL_HIDDEN=2304 and MODEL_EMITTED_Q4=1 in its schedule.h.
#ifdef EMIT_Q4
#include <assert.h>

#include "../src/lower/quant_emit.h"

int main(void)
{
    assert(!unsetenv("MODELC_EMIT_Q4"));
    assert(plan_q4(64, 128, 2304).count == 0);
    assert(!setenv("MODELC_EMIT_Q4", "1", 1));
    const struct q4_kernel_plan unique = plan_q4(128, 128, 2304);
    assert(unique.count == 2 && unique.tile[0].columns == 128 && unique.tile[1].columns == 2304);
    assert(unique.tile[0].rows == 4 && unique.tile[1].rows == 4);
    assert(plan_q4(0, 65, 128).count == 1);
    assert(!unsetenv("MODELC_EMIT_RMS"));
    const struct driver_kernel_plan driver = plan_driver_kernels(64, 128, 2304, RMS_WEIGHTS_F32);
    assert(driver.q4.count == 3 && !driver.rms.tile.rows);
    assert(!setenv("MODELC_EMIT_RMS", "1", 1));
    assert(!plan_driver_kernels(65, 128, 2304, RMS_WEIGHTS_F16).rms.tile.rows);
    assert(plan_driver_kernels(64, 128, 2304, RMS_WEIGHTS_F16).rms.tile.rows == 1);
    assert(plan_driver_kernels(64, 128, 2304, RMS_WEIGHTS_F32).rms.tile.rows == 2);
    const struct q4_kernel_plan plan = plan_q4(64, 128, 2304);
    emit_q4_forward(stdout, &plan);
    fputs("#include \"fixture_forward.h\"\n#endif\n", stdout);
    assert(!fflush(stdout));
}
#else
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

_Static_assert(USE_EMITTED_Q4 == EXPECT_EMITTED_Q4, "wrong target path for the emitted projection");
__attribute__((used, section("__MODEL,__weights"))) const uint8_t test_weights[] = {0};
static struct activations input;
static uint32_t random_state = 20;

static unsigned random_byte(void)
{
    random_state = 1664525u * random_state + 1013904223u;
    return random_state >> 24;
}

static unsigned char *fixture(unsigned rows, unsigned cols)
{
    const size_t stride = quant_row_bytes(4, cols);
    unsigned char *base = malloc(rows * stride);
    assert(base);
    for (unsigned r = 0; r < rows; r += 4) {
        unsigned char *tile = base + r * stride;
        for (unsigned row = 0; row < 4; ++row) {
            const uint16_t unit = (uint16_t)(0x2c00u + 8 * random_byte());
            memcpy(tile + 2 * row, &unit, sizeof(unit));
        }
        for (unsigned i = 8; i < 4 * stride; ++i) tile[i] = (unsigned char)random_byte();
    }
    input.cols = cols;
    input.tokens = 3;
    for (unsigned t = 0; t < input.tokens; ++t) {
        for (unsigned i = 0; i < cols; ++i) {
            const int value = (int)random_byte() - 128;
            input.q[t][i] = (int8_t)(t ? value : INT8_MIN);
            input.r[t][i] = (int8_t)-127;
        }
        for (unsigned g = 0; g < cols / QUANT_GROUP; ++g) {
            input.scale[t][g] = (float)(random_byte() + 1) * 0x1.09p-17f;
            input.sums[t][g] = (float)((int)random_byte() - 128) * 0x1.01p-10f;
            input.rest[t][g] = (float)((int)random_byte() - 128) * 0x1.24p-13f;
        }
    }
    return base;
}

// The ordinary tile, with the same four-row layout and the same T/precision specialization as quant_rows_at.
__attribute__((noinline)) static void stock_q4(const unsigned char *base, const struct activations *in, unsigned rows,
                                                unsigned first, unsigned tokens, float *y, unsigned begin, unsigned end)
{
    const size_t stride = quant_row_bytes(4, in->cols);
    for (unsigned i = begin; i < end; i += 4) {
        const unsigned char *tile = base + i * stride;
        if (tokens == 1 && !in->residual) quant_tile(tile, 4, in, first, 1, false, y + i, rows);
        else if (tokens == 1) quant_tile(tile, 4, in, first, 1, true, y + i, rows);
        else quant_tile(tile, 4, in, first, 2, false, y + i, rows);
    }
}

static void check_width(unsigned cols)
{
    enum { ROWS = 36 };
    unsigned char *base = fixture(ROWS, cols);
    struct weight w = {(size_t)((uintptr_t)base - (uintptr_t)weight_start), 4, false};
    for (unsigned first = 0; first < 2; ++first)
        for (unsigned mode = 0; mode < 3; ++mode) {
            const unsigned tokens = mode == 2 ? 2 : 1;
            input.residual = mode == 1;
            float expected[2 * ROWS], actual[2 * ROWS];
            memset(expected, 0x5a, sizeof(expected)), memset(actual, 0x5a, sizeof(actual));
            stock_q4(base, &input, ROWS, first, tokens, expected, 4, ROWS - 4);
            quant_rows_at(w, ROWS, &input, first, tokens, actual, 4, ROWS - 4);
            assert(!memcmp(expected, actual, sizeof(actual)));
        }
    free(base);
}

#if USE_EMITTED_Q4
static double time_q4(const unsigned char *base, unsigned rows, unsigned repetitions, bool emitted, float *y)
{
    const struct weight w = {(size_t)((uintptr_t)base - (uintptr_t)weight_start), 4, false};
    const double start = milliseconds();
    for (unsigned n = 0; n < repetitions; ++n) {
        if (emitted) quant_rows_at(w, rows, &input, n & 1, 1, y, 0, rows);
        else stock_q4(base, &input, rows, n & 1, 1, y, 0, rows);
        __asm__ volatile("" : : "r"(y) : "memory");
    }
    return (milliseconds() - start) * 1000 / repetitions;
}

static void bench(unsigned rows, unsigned repetitions)
{
    unsigned char *base = fixture(rows, 2304);
    float *out = malloc(rows * sizeof(*out));
    assert(out);
    input.residual = false;
    (void)time_q4(base, rows, 128, false, out);
    (void)time_q4(base, rows, 128, true, out);
    for (unsigned b = 0; b < 5; ++b) {
        const double a = time_q4(base, rows, repetitions, false, out);
        const double b1 = time_q4(base, rows, repetitions, true, out);
        const double b2 = time_q4(base, rows, repetitions, true, out);
        const double a2 = time_q4(base, rows, repetitions, false, out);
        printf("rows %u, stock/emitted/emitted/stock us: %.3f %.3f %.3f %.3f\n", rows, a, b1, b2, a2);
    }
    free(out), free(base);
}
#endif

int main(int argc, char **argv)
{
    const unsigned cols[] = {64, 128, 192, 2304};  // 192 deliberately has no generated kernel
    for (unsigned i = 0; i < sizeof(cols) / sizeof(*cols); ++i) check_width(cols[i]);
    printf("Packed Q4, emitted %d: bit-identical across four widths, token offsets, residual and multi-token fallbacks\n",
           USE_EMITTED_Q4);
#if USE_EMITTED_Q4
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        bench(88, 2000);
        bench(2304, 192);
    }
#else
    (void)argc, (void)argv;
#endif
}
#endif
