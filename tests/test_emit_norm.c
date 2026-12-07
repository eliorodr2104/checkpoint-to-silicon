// Build with -DEMIT_NORM to write a header at a requested width. Then build this same
// file with that header and runtime/ on the include path, MODEL_WIDTH and EXPECT_EMITTED_RMS.
#ifdef EMIT_NORM
#include <assert.h>
#include <limits.h>
#include <stdlib.h>

#include "../src/lower/norm_emit.h"

int main(int argc, char **argv)
{
    assert(argc == 2 || argc == 3);
    char *end;
    const unsigned long width = strtoul(argv[1], &end, 10);
    assert(width && width <= UINT_MAX && width % 16 == 0 && !*end);
    const enum rms_weights weights = argc == 3 ? RMS_WEIGHTS_F16 : RMS_WEIGHTS_F32;
    const struct rms_kernel_plan plan = plan_rms(width, weights);
    assert(plan.tile.columns == width && plan.tile.rows == (argc == 3 ? 1u : 2u));
    emit_rms_norm(stdout, &plan);
    assert(!fflush(stdout));
}
#elif defined(TEST_EMIT_DENSE_NORM)
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

_Static_assert(MODEL_EMITTED_RMS == EXPECT_EMITTED_RMS, "wrong target path for the emitted dense norm");
enum { TEST_ROWS = SPREAD_TOKENS + 3 };

// Two weight offsets and signed zero, normal and subnormal FP16 scales.
#define SCALES 0x3c00, 0xbc00, 0x8000, 0x0000, 0x3555, 0xbaaa, 0x0001, 0x4200
__attribute__((used, section("__MODEL,__weights"))) const uint16_t test_weights[] = {
    SCALES, SCALES, SCALES, SCALES, SCALES, SCALES, SCALES, SCALES,
    SCALES, SCALES, SCALES, SCALES, SCALES, SCALES, SCALES, SCALES, SCALES,
};
#undef SCALES
_Static_assert(sizeof(test_weights) >= (MODEL_WIDTH + 4) * sizeof(test_weights[0]), "insufficient test weights");

int main(void)
{
    assert(!setenv("MODEL_THREADS", "2", 1));
    row_t input[TEST_ROWS], residual[TEST_ROWS], expected[TEST_ROWS], actual[TEST_ROWS];
    row_t expected_x[TEST_ROWS], actual_x[TEST_ROWS];
    step.residual = residual;
    uint32_t random = 17;
    for (unsigned t = 0; t < TEST_ROWS; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i) {
            random = random * 1664525u + 1013904223u;
            input[t][i] = i % 23 ? ldexpf((float)((int)(random >> 16) - 32768), (int)(random % 32) - 24) : -0.0f;
            residual[t][i] = i % 19 ? 0x1.924p-7f * (float)((int)(i % 7) - 3) : -0.0f;
        }
    memset(input[1], 0, sizeof(input[1]));
    const size_t offsets[] = {0, 8, SIZE_MAX};
    for (unsigned T = 0; T <= TEST_ROWS; ++T)
        for (unsigned add = 0; add < 2; ++add)
            for (unsigned w = 0; w < sizeof(offsets) / sizeof(*offsets); ++w) {
                memcpy(expected_x, input, sizeof(input));
                memcpy(actual_x, input, sizeof(input));
                memset(expected, 0x5a, sizeof(expected));
                memset(actual, 0x5a, sizeof(actual));
                step.x = expected_x, step.normalized = expected;
                norm_tokens(T, add, offsets[w]);
                step.x = actual_x, step.normalized = actual;
                emitted_norm_tokens(T, add, offsets[w]);
                assert(!memcmp(expected_x, actual_x, sizeof(expected_x)));
                assert(!memcmp(expected, actual, sizeof(expected)));
            }
    printf("FP16 weighted RMSNorm, emitted %d: bit-identical with and without residuals, including worker dispatch\n",
           MODEL_EMITTED_RMS);
}
#else
#include <arm_neon.h>
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MODEL_HEAD_WIDTH 16
#define MODEL_NORM_EPS 1e-6f
typedef float row_t[MODEL_WIDTH];
static float weight[MODEL_WIDTH];
static const void *operand(size_t offset) { return (const unsigned char *)weight + offset; }
static const float *vector_f32(size_t offset) { return operand(offset); }
static float fp16(uint16_t bits) { _Float16 x; memcpy(&x, &bits, sizeof(x)); return (float)x; }

#include "tech/norm.c"
#include "norm.generated.h"

_Static_assert(MODEL_EMITTED_RMS == EXPECT_EMITTED_RMS, "wrong target path for the emitted norm");

enum { MAX_ROWS = 9 };

int main(void)
{
    row_t input[MAX_ROWS], reference[MAX_ROWS], output[MAX_ROWS];
    uint32_t random = 17;
    for (unsigned i = 0; i < MODEL_WIDTH; ++i) {
        weight[i] = (float)((int)(i % 23) - 11) * 0.125f;
        if (i % 7 == 0) weight[i] = -0.0f;
        for (unsigned t = 0; t < MAX_ROWS; ++t) {
            random = random * 1664525u + 1013904223u;
            input[t][i] = ldexpf((float)((int)(random >> 16) - 32768), (int)(random % 32) - 24);
            if (i % 29 == 0) input[t][i] = -0.0f;
        }
    }
    memset(input[1], 0, sizeof(input[1]));
    const float epsilons[] = {1e-6f, 1e-5f, 0.25f};
    for (unsigned e = 0; e < sizeof(epsilons) / sizeof(*epsilons); ++e)
        for (unsigned T = 0; T <= MAX_ROWS; ++T)
            for (unsigned weighted = 0; weighted < 2; ++weighted) {
                const size_t offset = weighted ? 0 : SIZE_MAX;
                memset(reference, 0x5a, sizeof(reference));
                memset(output, 0x5a, sizeof(output));
                norm_rows(input, offset, epsilons[e], T, reference);
                emitted_norm_rows(input, offset, epsilons[e], T, output);
                assert(!memcmp(reference, output, sizeof(reference)));
                memcpy(output, input, sizeof(input));
                emitted_norm_rows(output, offset, epsilons[e], T, output);
                assert(!memcmp(reference, output, T * sizeof(row_t)));
                assert(!memcmp(input + T, output + T, (MAX_ROWS - T) * sizeof(row_t)));
            }
    printf("RMSNorm width %u, emitted %d: bit-identical out-of-place and in-place\n", (unsigned)MODEL_WIDTH, MODEL_EMITTED_RMS);
}
#endif
