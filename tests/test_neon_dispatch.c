// Compare the runtime dispatchers byte for byte with synthetic affine and table weights.
#ifdef EMIT_NEON_TEST
#include <assert.h>
#include "../src/lower/kernel_plan.h"

int main(void)
{
    assert(!unsetenv("MODELC_EMIT_NEON_WIDTHS"));
    emit_neon_dispatch(stdout, neon_dispatch_tag(2));
    assert(!setenv("MODELC_EMIT_NEON_WIDTHS", "1", 1));
    emit_neon_dispatch(stdout, neon_dispatch_tag(2) | neon_dispatch_tag(32));  // unknown tag disables narrowing
    emit_neon_dispatch(stdout, neon_dispatch_tag(3) | neon_dispatch_tag(NEON_TABLE_FLAG | 3));
    assert(!fflush(stdout));
}
#else
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { COLS = 128, ROWS = 64, MAX_TOKENS = 11, FIRST = 2 };
__attribute__((used, section("__MODEL,__weights"))) const uint8_t test_weights[] = {0};
static struct activations in;

static unsigned random_byte(void)
{
    static uint32_t seed = 391;
    seed = seed * 1664525u + 1013904223u;
    return seed >> 24;
}

static unsigned char *packed_fixture(unsigned bits)
{
    const bool table = (bits & WEIGHT_TABLE) != 0;
    const unsigned prefix = table ? TABLE_PREFIX : 0, tile = table ? TABLE_PANEL : 4;
    const size_t stride = quant_row_bytes(bits, COLS), bytes = prefix + ROWS * stride;
    unsigned char *data = malloc(bytes);
    assert(data);
    for (size_t i = 0; i < bytes; ++i) data[i] = (uint8_t)random_byte();
    for (unsigned i = 0; i < prefix; ++i) data[i] = (uint8_t)(int8_t)(-116 + 15 * (int)i);
    for (unsigned r = 0; r < ROWS; r += tile)
        for (unsigned lane = 0; lane < tile; ++lane) {
            const uint16_t unit = (uint16_t)(0x2c00 + random_byte());
            memcpy(data + prefix + r * stride + 2 * lane, &unit, sizeof(unit));
        }
    return data;
}

int main(void)
{
#ifdef MODEL_NEON_QUANT_TAGS
    _Static_assert(NEON_QUANT_TAGS == ((1u << 3) | (1u << (NEON_TABLE_FLAG | 3))), "unexpected test allowlist");
#else
    _Static_assert(NEON_QUANT_TAGS == NEON_ALL_QUANT_TAGS, "legacy schedules need every width");
#endif
    in.cols = COLS, in.tokens = FIRST + MAX_TOKENS;
    for (unsigned t = 0; t < in.tokens; ++t) {
        for (unsigned c = 0; c < COLS; ++c) {
            in.q[t][c] = (int8_t)((int)random_byte() - 128);
            in.r[t][c] = (int8_t)((int)random_byte() - 128);
        }
        for (unsigned g = 0; g < COLS / QUANT_GROUP; ++g) {
            in.scale[t][g] = (float)(random_byte() + 1) * 0x1.09p-17f;
            in.sums[t][g] = (float)((int)random_byte() - 128) * 0x1.01p-10f;
            in.rest[t][g] = (float)((int)random_byte() - 128) * 0x1.24p-13f;
        }
    }
    const unsigned formats[] = {2, 3, 4, 5, 6, 8, WEIGHT_TABLE | 3, WEIGHT_TABLE | 4};
    for (size_t f = 0; f < sizeof(formats) / sizeof(*formats); ++f) {
        const unsigned bits = formats[f];
        unsigned char *data = packed_fixture(bits);
        const struct weight weight = at_address(data + (bits & WEIGHT_TABLE ? TABLE_PREFIX : 0), bits);
        for (unsigned residual = 0; residual <= 1; ++residual)
            for (unsigned T = 1; T <= MAX_TOKENS; ++T)
                for (unsigned partial = 0; partial <= 1; ++partial) {
                    float y[MAX_TOKENS][ROWS];
                    memset(y, 0x5a, sizeof(y));
                    const unsigned first = partial ? FIRST : 0, begin = partial ? 4 : 0, end = ROWS - begin;
                    in.residual = residual;
                    quant_rows_at(weight, ROWS, &in, first, T, y[0], begin, end);
                    assert(isfinite(y[0][begin]) && y[0][begin] != 0);
                    assert(fwrite(y, sizeof(*y), T, stdout) == T);
                }
        free(data);
    }
    assert(!fflush(stdout));
}
#endif
