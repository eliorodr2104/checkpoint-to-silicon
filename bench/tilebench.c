/* Build: xcrun clang -O3 -mcpu=apple-m4 tilebench.c -o tilebench
 * Prefill kernels for a block of 8 tokens, one thread, L2-resident 4864x896 matrix, 4 and 5 bits,
 * with the residual activation plane. Prints ns per row x group x token and the error against A.
 *   A: native.c quant_row, 1 row x 8 tokens, USDOT, row-major groups (today's layout).
 *   M: 4 rows x 8 tokens, USMMLA; weights in 4-row groups interleaved by 8 bytes, activations by token pairs.
 *   L: 4 rows x 8 tokens, USDOT by element; weights in 4-row groups as 4 rows x 4 columns per register,
 *      activations as today.
 *   X: L on today's layout: four rows decoded as in A, then a 4x4 transpose of 32-bit lanes.
 * See kernel-tiling-research.md. */
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 4864
#define COLS 896
#define G (COLS / 64)
#define T 8

static uint8_t code[ROWS][COLS];
static _Float16 low16[ROWS][G], scale16[ROWS][G];
static int8_t xq[T][COLS], xr[T][COLS];          // A, L
static int8_t mq[G][512], mr[G][512];            // M: [s][token pair][8 + 8]
static float xs[T][G], xsum[T][G], sa[G][T], sm[G][T];
static float y[4][T][ROWS];
static unsigned char *packed[3];

static size_t group_bytes(unsigned bits) { return 4 + 8 * bits; }

static void pack(unsigned bits)
{
    const size_t gb = group_bytes(bits);
    for (int v = 0; v < 3; ++v) packed[v] = realloc(packed[v], (size_t)ROWS * G * gb);
    for (unsigned i = 0; i < ROWS; ++i)
        for (unsigned g = 0; g < G; ++g) {  // A: per row and group, [lo][scale][nibbles][plane]
            unsigned char *p = packed[0] + ((size_t)i * G + g) * gb;
            const uint8_t *c = code[i] + 64 * g;
            memcpy(p, &low16[i][g], 2);
            memcpy(p + 2, &scale16[i][g], 2);
            for (unsigned k = 0; k < 32; ++k) p[4 + k] = (c[k] & 15) | (c[k + 32] & 15) << 4;
            if (bits == 5) {
                memset(p + 36, 0, 8);
                for (unsigned k = 0; k < 64; ++k) p[36 + k % 8] |= (c[k] >> 4 & 1) << (k / 8);
            }
        }
    for (unsigned b = 0; b < ROWS / 4; ++b)
        for (unsigned g = 0; g < G; ++g) {
            unsigned char *m = packed[1] + ((size_t)b * G + g) * 4 * gb, *l = packed[2] + ((size_t)b * G + g) * 4 * gb;
            memset(m, 0, 4 * gb);
            memset(l, 0, 4 * gb);
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned row = 4 * b + i;
                const uint8_t *c = code[row] + 64 * g;
                memcpy(m + 2 * i, &low16[row][g], 2);
                memcpy(m + 8 + 2 * i, &scale16[row][g], 2);
                memcpy(l + 2 * i, &low16[row][g], 2);
                memcpy(l + 8 + 2 * i, &scale16[row][g], 2);
                for (unsigned k = 0; k < 32; ++k)  // M: step s & 3, row pair i / 2, row i % 2, byte k % 8
                    m[16 + 32 * (k / 8) + 16 * (i / 2) + 8 * (i % 2) + k % 8] = (c[k] & 15) | (c[k + 32] & 15) << 4;
                for (unsigned k = 0; k < 64; ++k) {
                    unsigned block = k / 4, lane = 4 * i + k % 4;  // L: block of 4 columns, lane = row, column
                    l[16 + 16 * (block % 8) + lane] |= (c[k] & 15) << (block < 8 ? 0 : 4);
                    if (bits == 5) {
                        m[144 + 16 * (i / 2) + 8 * (i % 2) + k % 8] |= (c[k] >> 4 & 1) << (k / 8);
                        l[144 + 16 * (block / 8) + lane] |= (c[k] >> 4 & 1) << (block % 8);
                    }
                }
            }
        }
}

static void activations(void)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned g = 0; g < G; ++g) {
            float x[64], peak = 0, sum = 0;
            for (unsigned k = 0; k < 64; ++k) {
                x[k] = (float)rand() / (float)RAND_MAX * 2 - 1 + (k == 5 ? 3.0f * t : 0);
                peak = fmaxf(peak, fabsf(x[k]));
                sum += x[k];
            }
            float scale = peak / 127;
            for (unsigned k = 0; k < 64; ++k) {
                float a = x[k] / scale, i = rintf(a);
                xq[t][64 * g + k] = (int8_t)i;
                xr[t][64 * g + k] = (int8_t)rintf((a - i) * 254);
            }
            xs[t][g] = scale;
            xsum[t][g] = sum;
            sa[g][t] = scale / 254;
            sm[g][t] = sum;
        }
    for (unsigned g = 0; g < G; ++g)
        for (unsigned s = 0; s < 8; ++s)
            for (unsigned j = 0; j < 4; ++j)
                for (unsigned h = 0; h < 2; ++h) {
                    memcpy(mq[g] + 64 * s + 16 * j + 8 * h, xq[2 * j + h] + 64 * g + 8 * s, 8);
                    memcpy(mr[g] + 64 * s + 16 * j + 8 * h, xr[2 * j + h] + 64 * g + 8 * s, 8);
                }
}

// A: today's kernel (native.c quant_row with T = 8 and the residual).
static void run_a(unsigned bits)
{
    const size_t gb = group_bytes(bits);
    for (unsigned i = 0; i < ROWS; ++i) {
        const unsigned char *p = packed[0] + (size_t)i * G * gb;
        float32x4_t acc[T];
        float offset[T];
        for (unsigned t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0), offset[t] = 0;
        for (unsigned g = 0; g < G; ++g, p += gb) {
            _Float16 h[2];
            memcpy(h, p, 4);
            float low = h[0], scale = h[1];
            uint8x16_t n0 = vld1q_u8(p + 4), n1 = vld1q_u8(p + 20), c[4];
            c[0] = vandq_u8(n0, vdupq_n_u8(15));
            c[1] = vandq_u8(n1, vdupq_n_u8(15));
            c[2] = vshrq_n_u8(n0, 4);
            c[3] = vshrq_n_u8(n1, 4);
            if (bits == 5) {
                static const int8_t upper[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
                uint8x16_t b = vreinterpretq_u8_u64(vld1q_dup_u64((const uint64_t *)(const void *)(p + 36)));
                for (unsigned k = 0; k < 4; ++k)
                    c[k] = vorrq_u8(c[k], vandq_u8(vshlq_u8(b, vsubq_s8(vdupq_n_s8((int8_t)(4 - 2 * (int)k)),
                                                                         vld1q_s8(upper))), vdupq_n_u8(16)));
            }
            for (unsigned t = 0; t < T; ++t) {
                const int8_t *x = xq[t] + 64 * g, *r = xr[t] + 64 * g;
                int32x4_t s = vusdotq_s32(vdupq_n_s32(0), c[0], vld1q_s8(x));
                s = vusdotq_s32(s, c[1], vld1q_s8(x + 16));
                s = vusdotq_s32(s, c[2], vld1q_s8(x + 32));
                s = vusdotq_s32(s, c[3], vld1q_s8(x + 48));
                int32x4_t e = vusdotq_s32(vdupq_n_s32(0), c[0], vld1q_s8(r));
                e = vusdotq_s32(e, c[1], vld1q_s8(r + 16));
                e = vusdotq_s32(e, c[2], vld1q_s8(r + 32));
                e = vusdotq_s32(e, c[3], vld1q_s8(r + 48));
                s = vmlaq_n_s32(e, s, 254);
                acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(s), scale * xs[t][g] * (1.0f / 254));
                offset[t] += low * xsum[t][g];
            }
        }
        for (unsigned t = 0; t < T; ++t) y[0][t][i] = vaddvq_f32(acc[t]) + offset[t];
    }
}

static inline uint8x16_t bit4(uint8x16_t p, unsigned s)  // bit s of every byte -> bit 4
{
    switch (s) {
    case 0: return vshlq_n_u8(p, 4);
    case 1: return vshlq_n_u8(p, 3);
    case 2: return vshlq_n_u8(p, 2);
    case 3: return vshlq_n_u8(p, 1);
    case 4: return p;
    case 5: return vshrq_n_u8(p, 1);
    case 6: return vshrq_n_u8(p, 2);
    default: return vshrq_n_u8(p, 3);
    }
}

static inline void store_rows(float32x4_t acc[4][2], unsigned row, float out[T][ROWS])
{
    for (unsigned k = 0; k < 4; ++k)
        for (unsigned h = 0; h < 2; ++h) {
            float v[4];
            vst1q_f32(v, acc[k][h]);
            for (unsigned i = 0; i < 4; ++i) out[4 * h + i][row + k] = v[i];
        }
}

// M: 4 rows x 8 tokens with USMMLA. acc[r][h]: row r, tokens 4h..4h+3.
static inline __attribute__((always_inline)) void tile_m(unsigned bits)
{
    const size_t gb = 4 * group_bytes(bits);
    for (unsigned b = 0; b < ROWS / 4; ++b) {
        const unsigned char *w = packed[1] + (size_t)b * G * gb;
        float32x4_t acc[4][2];
        for (unsigned k = 0; k < 4; ++k) acc[k][0] = acc[k][1] = vdupq_n_f32(0);
        for (unsigned g = 0; g < G; ++g, w += gb) {
            int32x4_t q[2][4], r[2][4];
            for (unsigned p = 0; p < 2; ++p)
                for (unsigned j = 0; j < 4; ++j) q[p][j] = r[p][j] = vdupq_n_s32(0);
#pragma clang loop unroll(full)
            for (unsigned s = 0; s < 8; ++s) {
                uint8x16_t c[2];
                for (unsigned p = 0; p < 2; ++p) {
                    uint8x16_t n = vld1q_u8(w + 16 + 32 * (s & 3) + 16 * p);
                    c[p] = s < 4 ? vandq_u8(n, vdupq_n_u8(15)) : vshrq_n_u8(n, 4);
                    if (bits == 5) c[p] = vbslq_u8(vdupq_n_u8(16), bit4(vld1q_u8(w + 144 + 16 * p), s), c[p]);
                }
                for (unsigned j = 0; j < 4; ++j) {
                    int8x16_t a = vld1q_s8(mq[g] + 64 * s + 16 * j), e = vld1q_s8(mr[g] + 64 * s + 16 * j);
                    q[0][j] = vusmmlaq_s32(q[0][j], c[0], a);
                    q[1][j] = vusmmlaq_s32(q[1][j], c[1], a);
                    r[0][j] = vusmmlaq_s32(r[0][j], c[0], e);
                    r[1][j] = vusmmlaq_s32(r[1][j], c[1], e);
                }
            }
            float16x8_t h = vreinterpretq_f16_u8(vld1q_u8(w));
            float lo[4], sw[4];
            vst1q_f32(lo, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(sw, vcvt_high_f32_f16(h));
            for (unsigned hh = 0; hh < 2; ++hh) {
                float32x4_t s4 = vld1q_f32(sa[g] + 4 * hh), m4 = vld1q_f32(sm[g] + 4 * hh);
                for (unsigned p = 0; p < 2; ++p) {
                    int64x2_t a0 = vreinterpretq_s64_s32(vmlaq_n_s32(r[p][2 * hh], q[p][2 * hh], 254));
                    int64x2_t a1 = vreinterpretq_s64_s32(vmlaq_n_s32(r[p][2 * hh + 1], q[p][2 * hh + 1], 254));
                    int32x4_t row[2] = {vreinterpretq_s32_s64(vuzp1q_s64(a0, a1)),
                                        vreinterpretq_s32_s64(vuzp2q_s64(a0, a1))};
                    for (unsigned i = 0; i < 2; ++i) {
                        unsigned k = 2 * p + i;
                        acc[k][hh] = vfmaq_f32(acc[k][hh], vcvtq_f32_s32(row[i]), vmulq_n_f32(s4, sw[k]));
                        acc[k][hh] = vfmaq_n_f32(acc[k][hh], m4, lo[k]);
                    }
                }
            }
        }
        store_rows(acc, 4 * b, y[1]);
    }
}

// L: 4 rows x 8 tokens with USDOT by element. Register m holds block m (low nibbles) and block m + 8
// (high), block = 4 columns, lane 4 i + k = row i, column 4 block + k. acc[t]: rows 0..3 of token t.
static inline __attribute__((always_inline)) void tile_l(unsigned bits)
{
    const size_t gb = 4 * group_bytes(bits);
    for (unsigned b = 0; b < ROWS / 4; ++b) {
        const unsigned char *w = packed[2] + (size_t)b * G * gb;
        float32x4_t acc[T];
        for (unsigned t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0);
        for (unsigned g = 0; g < G; ++g, w += gb) {
            int32x4_t q[T], r[T];
            for (unsigned t = 0; t < T; ++t) q[t] = r[t] = vdupq_n_s32(0);
#pragma clang loop unroll(full)
            for (unsigned u = 0; u < 4; ++u) {
                uint8x16_t c[4];
                uint8x16_t plane = bits == 5 ? vld1q_u8(w + 144 + 16 * (u / 2)) : vdupq_n_u8(0);
                for (unsigned l = 0; l < 4; ++l) {
                    uint8x16_t n = vld1q_u8(w + 16 + 16 * (4 * (u % 2) + l));
                    c[l] = u < 2 ? vandq_u8(n, vdupq_n_u8(15)) : vshrq_n_u8(n, 4);
                    if (bits == 5) c[l] = vbslq_u8(vdupq_n_u8(16), bit4(plane, 4 * (u % 2) + l), c[l]);
                }
                for (unsigned t = 0; t < T; ++t) {
                    int8x16_t a = vld1q_s8(xq[t] + 64 * g + 16 * u), e = vld1q_s8(xr[t] + 64 * g + 16 * u);
                    q[t] = vusdotq_laneq_s32(q[t], c[0], a, 0);
                    q[t] = vusdotq_laneq_s32(q[t], c[1], a, 1);
                    q[t] = vusdotq_laneq_s32(q[t], c[2], a, 2);
                    q[t] = vusdotq_laneq_s32(q[t], c[3], a, 3);
                    r[t] = vusdotq_laneq_s32(r[t], c[0], e, 0);
                    r[t] = vusdotq_laneq_s32(r[t], c[1], e, 1);
                    r[t] = vusdotq_laneq_s32(r[t], c[2], e, 2);
                    r[t] = vusdotq_laneq_s32(r[t], c[3], e, 3);
                }
            }
            float16x8_t h = vreinterpretq_f16_u8(vld1q_u8(w));
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(h)), sw = vcvt_high_f32_f16(h);
            for (unsigned t = 0; t < T; ++t) {
                float32x4_t s = vcvtq_f32_s32(vmlaq_n_s32(r[t], q[t], 254));
                acc[t] = vfmaq_f32(acc[t], s, vmulq_n_f32(sw, sa[g][t]));
                acc[t] = vfmaq_n_f32(acc[t], lo, sm[g][t]);
            }
        }
        for (unsigned t = 0; t < T; ++t) vst1q_f32(&y[2][t][4 * b], acc[t]);  // y[t][rows 4b..4b+3]
    }
}

static void run_m(unsigned bits) { if (bits == 4) tile_m(4); else tile_m(5); }
static void run_l(unsigned bits) { if (bits == 4) tile_l(4); else tile_l(5); }

static inline void decode_a(const unsigned char *p, unsigned bits, uint8x16_t c[4])
{
    uint8x16_t n0 = vld1q_u8(p), n1 = vld1q_u8(p + 16);
    c[0] = vandq_u8(n0, vdupq_n_u8(15));
    c[1] = vandq_u8(n1, vdupq_n_u8(15));
    c[2] = vshrq_n_u8(n0, 4);
    c[3] = vshrq_n_u8(n1, 4);
    if (bits == 5) {
        static const int8_t upper[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
        uint8x16_t b = vreinterpretq_u8_u64(vld1q_dup_u64((const uint64_t *)(const void *)(p + 32)));
        for (unsigned k = 0; k < 4; ++k)
            c[k] = vorrq_u8(c[k], vandq_u8(vshlq_u8(b, vsubq_s8(vdupq_n_s8((int8_t)(4 - 2 * (int)k)), vld1q_s8(upper))),
                                           vdupq_n_u8(16)));
    }
}

// X: four rows of today's layout; c[u] of rows 0..3 transposed by 32-bit lanes gives blocks 4u..4u+3 as in L.
static inline __attribute__((always_inline)) void tile_x(unsigned bits)
{
    const size_t gb = group_bytes(bits), stride = G * gb;
    for (unsigned b = 0; b < ROWS / 4; ++b) {
        const unsigned char *w = packed[0] + (size_t)4 * b * stride;
        float32x4_t acc[T];
        for (unsigned t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0);
        for (unsigned g = 0; g < G; ++g, w += gb) {
            uint8x16_t c[4][4];
            float lo[4], sw[4];
            for (unsigned i = 0; i < 4; ++i) {
                _Float16 h[2];
                memcpy(h, w + i * stride, 4);
                lo[i] = h[0], sw[i] = h[1];
                decode_a(w + i * stride + 4, bits, c[i]);
            }
            int32x4_t q[T], r[T];
            for (unsigned t = 0; t < T; ++t) q[t] = r[t] = vdupq_n_s32(0);
#pragma clang loop unroll(full)
            for (unsigned u = 0; u < 4; ++u) {
                uint32x4_t t0 = vtrn1q_u32(vreinterpretq_u32_u8(c[0][u]), vreinterpretq_u32_u8(c[1][u]));
                uint32x4_t t1 = vtrn2q_u32(vreinterpretq_u32_u8(c[0][u]), vreinterpretq_u32_u8(c[1][u]));
                uint32x4_t t2 = vtrn1q_u32(vreinterpretq_u32_u8(c[2][u]), vreinterpretq_u32_u8(c[3][u]));
                uint32x4_t t3 = vtrn2q_u32(vreinterpretq_u32_u8(c[2][u]), vreinterpretq_u32_u8(c[3][u]));
                uint8x16_t k[4] = {
                    vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))),
                    vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))),
                    vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))),
                    vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)))};
                for (unsigned t = 0; t < T; ++t) {
                    int8x16_t a = vld1q_s8(xq[t] + 64 * g + 16 * u), e = vld1q_s8(xr[t] + 64 * g + 16 * u);
                    q[t] = vusdotq_laneq_s32(q[t], k[0], a, 0);
                    q[t] = vusdotq_laneq_s32(q[t], k[1], a, 1);
                    q[t] = vusdotq_laneq_s32(q[t], k[2], a, 2);
                    q[t] = vusdotq_laneq_s32(q[t], k[3], a, 3);
                    r[t] = vusdotq_laneq_s32(r[t], k[0], e, 0);
                    r[t] = vusdotq_laneq_s32(r[t], k[1], e, 1);
                    r[t] = vusdotq_laneq_s32(r[t], k[2], e, 2);
                    r[t] = vusdotq_laneq_s32(r[t], k[3], e, 3);
                }
            }
            float32x4_t low = vld1q_f32(lo), scale = vld1q_f32(sw);
            for (unsigned t = 0; t < T; ++t) {
                float32x4_t s = vcvtq_f32_s32(vmlaq_n_s32(r[t], q[t], 254));
                acc[t] = vfmaq_f32(acc[t], s, vmulq_n_f32(scale, sa[g][t]));
                acc[t] = vfmaq_n_f32(acc[t], low, sm[g][t]);
            }
        }
        for (unsigned t = 0; t < T; ++t) vst1q_f32(&y[3][t][4 * b], acc[t]);
    }
}
static void run_x(unsigned bits) { if (bits == 4) tile_x(4); else tile_x(5); }

int main(void)
{
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    srand(1);
    activations();
    const char *name[4] = {"A 1x8 USDOT", "M 4x8 USMMLA", "L 4x8 USDOT lane", "X L, today's layout"};
    void (*run[4])(unsigned) = {run_a, run_m, run_l, run_x};
    for (unsigned bits = 4; bits <= 5; ++bits) {
        for (unsigned i = 0; i < ROWS; ++i)
            for (unsigned g = 0; g < G; ++g) {
                low16[i][g] = (_Float16)(-0.02f * (float)rand() / (float)RAND_MAX);
                scale16[i][g] = (_Float16)(0.001f + 0.004f * (float)rand() / (float)RAND_MAX);
            }
        for (unsigned i = 0; i < ROWS; ++i)
            for (unsigned k = 0; k < COLS; ++k) code[i][k] = (uint8_t)(rand() & ((1 << bits) - 1));
        pack(bits);
        double best[4] = {1e30, 1e30, 1e30, 1e30};
        for (int rep = 0; rep < 40; ++rep)
            for (int v = 0; v < 4; ++v) {  // alternate variants so load swings hit all of them
                uint64_t t0 = mach_absolute_time();
                run[v](bits);
                double ns = (double)(mach_absolute_time() - t0) * tb.numer / tb.denom;
                if (ns < best[v]) best[v] = ns;
            }
        double peak = 0;
        for (unsigned t = 0; t < T; ++t)
            for (unsigned i = 0; i < ROWS; ++i) peak = fmax(peak, fabs(y[0][t][i]));
        for (int v = 0; v < 4; ++v) {
            double err = 0;
            for (unsigned t = 0; t < T; ++t)
                for (unsigned i = 0; i < ROWS; ++i) err = fmax(err, fabs(y[v][t][i] - y[0][t][i]));
            printf("%u bit  %-18s %.3f ns per row x group x token  (x%.2f vs A)  max error / peak %.1e\n", bits,
                   name[v], best[v] / ((double)ROWS * G * T), best[0] / best[v], err / peak);
        }
    }
    return 0;
}
