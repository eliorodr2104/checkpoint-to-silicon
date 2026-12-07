/* Build: xcrun clang -O3 -mcpu=apple-m4 rowbench.c -o rowbench. Compare TBL and USHL bit-plane decoding. */
// Single thread, 5-bit 4864x896 matrix (2.9 MB, L2-resident): ns per group for the decode kernel.
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static float fp16(uint16_t w) { _Float16 r; memcpy(&r, &w, 2); return (float)r; }
static inline uint8x16_t old_plane(const unsigned char *p, unsigned part) {
    static const uint8_t mask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t bytes = vcombine_u8(vld1_u8(p), vdup_n_u8(0));
    uint8x16_t index = vcombine_u8(vdup_n_u8((uint8_t)(2 * part)), vdup_n_u8((uint8_t)(2 * part + 1)));
    return vshlq_n_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bytes, index), vld1q_u8(mask)), vdupq_n_u8(1)), 4);
}
static inline uint8x16_t new_plane(uint8x16_t bytes, unsigned part) {
    static const int8_t upper[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    return vandq_u8(vshlq_u8(bytes, vsubq_s8(vdupq_n_s8((int8_t)(4 - 2 * (int)part)), vld1q_s8(upper))), vdupq_n_u8(16));
}
#define ROWS 4864
#define COLS 896
#define STRIDE (COLS / 64 * 44)
static int8_t q[COLS], r[COLS]; static float xs[COLS / 64], sums[COLS / 64], y[ROWS];
static void run(const unsigned char *m, int variant, int residual) {
    for (unsigned i = 0; i < ROWS; ++i) {
        const unsigned char *row = m + (size_t)i * STRIDE;
        float32x4_t acc = vdupq_n_f32(0); float offset = 0;
        for (unsigned g = 0; g < COLS / 64; ++g, row += 44) {
            uint16_t h[2]; memcpy(h, row, 4);
            float low = fp16(h[0]), scale = fp16(h[1]);
            uint8x16_t n0 = vld1q_u8(row + 4), n1 = vld1q_u8(row + 20), c[4];
            c[0] = vandq_u8(n0, vdupq_n_u8(15)); c[1] = vandq_u8(n1, vdupq_n_u8(15));
            c[2] = vshrq_n_u8(n0, 4); c[3] = vshrq_n_u8(n1, 4);
            if (variant == 1) for (unsigned k = 0; k < 4; ++k) c[k] = vorrq_u8(c[k], old_plane(row + 36, k));
            if (variant == 2) { uint8x16_t b = vreinterpretq_u8_u64(vld1q_dup_u64((const uint64_t *)(const void *)(row + 36)));
                for (unsigned k = 0; k < 4; ++k) c[k] = vorrq_u8(c[k], new_plane(b, k)); }
            const int8_t *x = q + g * 64;
            int32x4_t s = vusdotq_s32(vdupq_n_s32(0), c[0], vld1q_s8(x));
            s = vusdotq_s32(s, c[1], vld1q_s8(x + 16)); s = vusdotq_s32(s, c[2], vld1q_s8(x + 32)); s = vusdotq_s32(s, c[3], vld1q_s8(x + 48));
            float step = scale * xs[g];
            if (residual) { const int8_t *e = r + g * 64;
                int32x4_t t = vusdotq_s32(vdupq_n_s32(0), c[0], vld1q_s8(e));
                t = vusdotq_s32(t, c[1], vld1q_s8(e + 16)); t = vusdotq_s32(t, c[2], vld1q_s8(e + 32)); t = vusdotq_s32(t, c[3], vld1q_s8(e + 48));
                s = vmlaq_n_s32(t, s, 254); step *= 1.0f / 254; }
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), step);
            offset += low * sums[g];
        }
        y[i] = vaddvq_f32(acc) + offset;
    }
}
int main(void) {
    unsigned char *m = malloc((size_t)ROWS * STRIDE);
    for (size_t i = 0; i < (size_t)ROWS * STRIDE; ++i) m[i] = (unsigned char)(rand() >> 7);
    for (unsigned g = 0; g < ROWS * COLS / 64; ++g) { _Float16 a = 0.01f, b = 0.002f; memcpy(m + g * 44, &a, 2); memcpy(m + g * 44 + 2, &b, 2); }
    for (unsigned j = 0; j < COLS; ++j) { q[j] = (int8_t)(rand() % 255 - 127); r[j] = (int8_t)(rand() % 255 - 127); }
    for (unsigned g = 0; g < COLS / 64; ++g) { xs[g] = 0.01f; sums[g] = 1; }
    const char *name[3] = {"4-bit only (no plane)", "5-bit TBL plane", "5-bit USHL plane"};
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    for (int residual = 0; residual < 2; ++residual)
        for (int v = 0; v < 3; ++v) {
            double best = 1e30;
            for (int rep = 0; rep < 60; ++rep) {
                uint64_t t0 = mach_absolute_time(); run(m, v, residual);
                double ns = (double)(mach_absolute_time() - t0) * tb.numer / tb.denom;
                if (ns < best) best = ns;
            }
            printf("%-22s residual %d: %.2f ns/group  (%.1f GB/s on one core)\n", name[v], residual,
                   best / (ROWS * COLS / 64), (double)ROWS * STRIDE / best);
        }
    return y[7] == 12345;
}
