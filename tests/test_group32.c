// The linker and the one-row and batched runtime must agree on signed nibbles and per-group scales.
#include "../src/common/util.h"
#include "../src/emit/draft_pack.h"
#include <arm_neon.h>
#include <assert.h>
#include <math.h>
#include <stdlib.h>

enum { R = 5, C = 64, T = 11 };
static unsigned char *weight_start;
struct scratch { float data[8 * C]; };
static void *scratch_workspace(struct scratch *s, size_t bytes, size_t limit)
{
    assert(bytes <= sizeof(s->data) && bytes <= limit);
    return s->data;
}
static void span_run(void (*run)(void *, unsigned, unsigned), void *context, unsigned count, unsigned minimum)
{
    (void)minimum;
    run(context, 0, count / 2);
    run(context, count / 2, count);
}
#include "../runtime/tech/group32.h"

#include "../runtime/tech/mapped_matrix.h"
static const uint8_t *address(struct ref r) { return weight_start+r.offset; }

// Constant blocks rotate to a single nonzero column. Each group has a different row unit.
static void check_affine(unsigned bits)
{
    enum { ROWS = 68, COLS = 128, TOKENS = 67 };
    uint8_t tile[ROWS*2*(4+8*3)] = {0};
    float x[TOKENS*COLS], y[TOKENS*ROWS];
    weight_start = tile;
    memset(column_signs, 1, COLS);
    for (unsigned r = 0; r < ROWS; r += 4)
        for (unsigned g = 0; g < 2; ++g) {
            uint8_t *q = tile+(r*2+4*g)*(4+8*bits);
            for (unsigned k = 0; k < 4; ++k) {
                _Float16 unit = (r+k+1)*(g+1);
                memcpy(q+2*k, &unit, 2);
                q[8+k] = 1;
                q[12+k] = 2;
                q[16+4*k] = 2;
                if (bits == 3) q[16+64+4*k] = 1;
            }
        }
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned i = 0; i < COLS; ++i) x[t*COLS+i] = i < 64 ? 1 : (float)(t+1);
    affine_batch((struct matrix){.bits=bits, .rows=ROWS, .cols=COLS}, x, y, TOKENS);
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned r = 0; r < ROWS; ++r) {
            float expected = 8*(bits == 3 ? 5 : 1)*(1+2*(t+1))*(r+1);
            assert(fabsf(y[t*ROWS+r]-expected) <= expected*1e-6f);
        }
}

int main(void)
{
    check_affine(2);
    check_affine(3);
    float w[R * C], x[T * C], y[T * R];
    const unsigned widths[] = {2, 3, 4, 8};
    for (unsigned index = 0; index < sizeof(widths) / sizeof(*widths); ++index) {
        const unsigned bits = widths[index];
        const int peak = (1 << (bits - 1)) - 1;
        for (int i = 0; i < R * C; ++i)
            w[i] = (i % 32 ? i * 19 % (2 * peak + 1) - peak : peak) * (i / 32 + 1) * 0.125f;
        for (int i = 0; i < T * C; ++i)
            x[i] = (i % 32 ? i * 17 % 255 - 127 : -127) * (i / 32 + 1) * 0.25f;
        assert(draft_width(w, R * C, 0) == bits);
        assert(draft_error(w, R * C, bits) == 0);
        if (index) assert(draft_error(w, R * C, widths[index-1]) > 0);
        size_t bytes;
        weight_start = draft_quantize(w, R, C, bits, &bytes);
        assert(bytes == R * C / 32 * (2 + 4 * bits));
        for (int g = 0; g < R * C / 32; ++g) {
            int8x16_t a, b;
            int8_t v[32];
            g32_unpack((const int8_t *)weight_start + R * C / 16 + g * 4 * bits, bits, &a, &b);
            vst1q_s8(v, a);
            vst1q_s8(v + 16, b);
            for (int j = 0; j < 32; ++j) assert(v[j] * (g + 1) * 0.125f == w[g * 32 + j]);
        }
        g32_product(0, bits, R, C, x, y, T);
        g32_specialize = true;
        for (unsigned n = 1; n <= 8; ++n) {
            float specialized[8 * R];
            g32_product(0, bits, R, C, x, specialized, n);
            for (unsigned j = 0; j < n * R; ++j) assert(specialized[j] == y[j]);
        }
        g32_specialize = false;
        // Splitting the input at a tap boundary must give the same projection as a contiguous row.
        int8_t input[8 * C];
        float scales[8 * C / 32], packed[8 * R];
        for (int j = 0; j < 8 * C; j += 32)
            g32_pack(x + j, 1, input + j, scales + j / 32);
        g32_packed_product(0, bits, R, C, input, scales, packed, 8);
        for (int j = 0; j < 8 * R; ++j) assert(packed[j] == y[j]);
        for (int t = 0; t < T; ++t) {
            float row[R];
            g32_product(0, bits, R, C, x + t * C, row, 1);
            for (int r = 0; r < R; ++r) {
                double ref = 0;
                for (int j = 0; j < C; ++j) ref += x[t * C + j] * w[r * C + j];
                assert(row[r] == y[t * R + r] && fabs(row[r] - ref) < 1);
            }
        }
        free(weight_start);
        float tiny[32] = {1e-14f};
        weight_start = draft_quantize(tiny, 1, 32, bits, &bytes);
        assert(*(uint16_t *)weight_start == 1);
        free(weight_start);
    }
}
