// Build with -DEMIT_NORM to write a header at a requested width. Then build this same
// file with that header and runtime/ on the include path, MODEL_WIDTH and EXPECT_EMITTED_RMS.
#ifdef EMIT_NORM
#include <assert.h>
#include <limits.h>
#include <stdlib.h>

#include "../src/lower/norm_emit.h"

int main(int argc, char **argv)
{
    assert(argc == 2);
    char *end;
    const unsigned long width = strtoul(argv[1], &end, 10);
    assert(width && width <= UINT_MAX && width % 16 == 0 && !*end);
    emit_rms_norm(stdout, (unsigned)width);
    assert(!fflush(stdout));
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
