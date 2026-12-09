/* Ternary against Q4 expert kernels on Apple M4 (NEON for decode and prefill, SME for prefill).
 *
 * Question: does a ternary weight format run faster per expert than the production Q4 kernel? Workload: one routed expert
 * = gate (inter x hidden) + up (inter x hidden) + down (hidden x inter), defaults 512 x 2048 / 2048 x 512 (Qwen4-35B-A3B).
 * Formats, all in groups of 64 weights ("bytes" counts everything stored: headers, scales, padding):
 *   Q4        qbench layout: FP16 offset, FP16 scale, 32 nibble bytes = 36 B / 64 weights (4.5 bits)
 *   Q3        qbench layout: FP16 offset, FP16 scale, 16 crumb bytes, 8 plane bytes = 28 B (3.5 bits)
 *   T2        FP16 scale + 16 crumb bytes, codes {0,1,2} = value code-1 (offset = -scale) = 18 B (2.25 bits)
 *   T1.6      the runtime's T1: 4-row tiles, per group 4 scale codes (scale = code x row unit) + 48 + 4 trit bytes, five trits
 *             per byte, digits taken in the kernel with the (uint8)(q 3^d) x 3 >> 8 trick, no expanded copy: 56 B per
 *             4 rows x 64 columns + 8 B of units per tile (1.77 bits)
 *   BPT/BPS   bitplanes (positive and negative masks): BPT per group FP16 scale + 8 B + 8 B masks (18 B), expanded with
 *             TBL + TST; BPS a 128-weight pair layout (2 scales, 16 B + 16 B planes, byte l bit b = weight 16 b + l), one TST
 *             per 16 weights and no TBL (18 B / 64). Both give a ternary int8 vector (TST, TST, SUB) and use SDOT.
 *   T2S       T2 + sparse residual: two int8 corrections per group (one per 32 weights, 5-bit index in a 16-bit word) = 22 B
 *             (2.75 bits; 21.25 B if the 13-bit entries were bit-packed); two scalar gathers per token and group
 *   T2-LUTI2  T2 in an SME-native layout (blocks of 16 rows, one byte = the 4 crumbs of a row's column quad, scales
 *             grouped per block) = 18 B / 64; SME prefill only, see sme_gemm_t2l
 * NEON kernels: USDOT (SDOT for the bitplanes) with int8 activations (one scale per group of 64), four rows per pass (the
 * runtime's tile structure; "neon-row1" is the one-row-per-pass structure of qbench, T <= 16). Batched T = 16, 64, 256: "neon"
 * decodes each group once and applies it to all T tokens (accumulators in memory beyond 16); "neon-blk16" works in blocks of 16
 * tokens (register accumulators, each group decoded T/16 times, activations of a block in L1).
 * SME kernels (prefill): "sme" = per 32-row panel the weights are expanded to int8 operands in NEON (one scale per row, SMOPA
 * layout; Q4 through a per-(row, group) 16-entry table, ternary through code x per-(row, group) multiplier), then SMOPA int8 over
 * all tokens (the runtime's SME prefill structure), then the scaling epilogue; T2-LUTI2 expands inside the streaming loop with
 * LUTI2 + one svmul. "sme-expand" / "sme-smopa" are the first / second part alone (one thread). The int8 requantization to one
 * scale per row changes the weights slightly (reported by the check); it is the runtime's own design.
 * Timed: the expert call = gate+up (one pool phase) then down (one phase) on a persistent spinning pool (qbench's), dynamic
 * chunks of 32 rows (SME: 32-row panels); activation quantization is not timed. Regimes: "resident" repeats one expert,
 * "dram" cycles over >= 512 MB of distinct experts (distinct random code bytes, headers of a valid expert) after a warm-up sweep.
 * Each measurement is `reps` reps of several calls, median/min/max of the per-call time; a set with spread > 30% of its median is
 * repeated (<= 2 times); the whole measurement is repeated in `passes` independent pool restarts and the lowest median reported
 * (all pass medians are in the JSON): thread placement on the P and E cores changes between pool restarts.
 *
 * Build:  xcrun clang -O3 -mcpu=apple-m4 ternbench.c -o ternbench          (from bench/, or give the path)
 * Run:    ./ternbench check                       correctness of every kernel against a scalar reference, then exit
 *         ./ternbench bench OUT.json [options]    correctness, then timing; every number goes to OUT.json
 *         ./ternbench luti2                       the SME2 LUTI2 probe alone
 * Options: --threads 1,4,10  --reps 25  --passes 4  --dram-mb 512  --hidden 2048 --inter 512  --formats Q4,T2,...  --quick
 *          --chunk 32 (rows per pool chunk, NEON)  --decode-only
 * Correctness: each NEON kernel is compared with a double reference computed from the unpacked source codes and the same
 * int8-quantized activations (tolerance 2e-5 of sum |w x|, the float accumulation error; observed ~1e-7); each SME kernel with
 * a scalar model of its int8 operands (tolerance 2e-6, observed ~2e-8). Shapes: 36 x 192 (3 groups, odd tile count), 64 x 512 and
 * the expert shapes; weights include zero groups, all-zero rows and zero activation groups; a corrupted byte must be caught. A kernel
 * that fails is not timed. No tails: cols % 64 == 0 is required (the format has no partial group), rows % 4 (T1.6), cols % 128
 * (BPS), rows % 32 (SME panels, T2-LUTI2). */
#include <arm_neon.h>
#include <arm_sme.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G 64
#define MAXG 128
enum { F_Q4, F_Q3, F_T2, F_T16, F_BPT, F_BPS, F_T2S, F_T2L, NFMT };
static const char *const fmt_name[NFMT] = {"Q4", "Q3", "T2", "T1.6", "T2-bitplane-tbl", "T2-bitplane-tst", "T2+sparse", "T2-LUTI2"};
static const unsigned gbytes[NFMT] = {36, 28, 18, 0, 18, 18, 22, 18};  // bytes per 64 weights (T1.6 is tiled)
static const unsigned TOKENS[4] = {1, 16, 64, 256};

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double urand(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
static double now_us(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return (double)mach_absolute_time() * base.numer / base.denom / 1e3;
}
static float half_to_float(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static uint16_t float_to_half(float f) { _Float16 v = (_Float16)f; uint16_t h; memcpy(&h, &v, 2); return h; }
static float roundh(float f) { return half_to_float(float_to_half(f)); }

/* ---------- matrices ---------- */
typedef struct { int fmt; unsigned rows, cols; size_t stride; unsigned char *data; } mat;  // stride: bytes of a row (T1.6: of a 4-row tile)
static size_t mat_stride(int fmt, unsigned cols)
{
    return fmt == F_T16 ? 8 + (size_t)(cols / G) * 56 : (size_t)(cols / G) * gbytes[fmt];
}
static size_t mat_bytes(int fmt, unsigned rows, unsigned cols)
{
    return fmt == F_T16 ? (size_t)rows / 4 * mat_stride(fmt, cols) : (size_t)rows * mat_stride(fmt, cols);
}
static bool shape_ok(int fmt, unsigned rows, unsigned cols)
{
    if (cols % G || (fmt == F_T16 && rows % 4) || (fmt == F_BPS && cols % 128) || (fmt == F_T2L && rows % 32)) return false;
    return true;
}

/* The source of a matrix: what the reference reads, independent of every kernel and packer decode. */
typedef struct {
    int fmt;
    unsigned rows, cols;
    uint8_t *code;            // rows x cols: Q4 0..15, Q3 0..7, ternary 0..2
    float *lo, *scale;        // rows x groups (T1.6: scale = sc x unit; ternary lo unused)
    float *unit;              // T1.6: per row
    uint8_t *sc;              // T1.6: rows x groups scale codes
    int8_t *cv;               // T2S: rows x groups x 2 corrections
    uint8_t *ci;              // T2S: their indices within their 32 weights
} src_t;

static void gen_src(src_t *s, int fmt, unsigned rows, unsigned cols, bool special)
{
    const unsigned groups = cols / G;
    s->fmt = fmt, s->rows = rows, s->cols = cols;
    s->code = malloc((size_t)rows * cols);
    s->lo = malloc(sizeof(float) * rows * groups), s->scale = malloc(sizeof(float) * rows * groups);
    s->unit = malloc(sizeof(float) * rows), s->sc = malloc((size_t)rows * groups);
    s->cv = malloc((size_t)rows * groups * 2), s->ci = malloc((size_t)rows * groups * 2);
    const unsigned levels = fmt == F_Q4 ? 15 : fmt == F_Q3 ? 7 : 2;
    const bool ternary = fmt != F_Q4 && fmt != F_Q3;
    for (unsigned r = 0; r < rows; ++r) {
        const bool zero_row = special && r % 13 == 5;
        s->unit[r] = roundh(0.0004f + 0.0006f * (float)urand());
        for (unsigned g = 0; g < groups; ++g) {
            const size_t k = (size_t)r * groups + g;
            const bool zero_group = zero_row || (special && (r + g) % 11 == 3);
            s->lo[k] = ternary ? 0 : roundh(-0.02f * (float)urand());
            s->scale[k] = roundh(0.001f + 0.004f * (float)urand());
            s->sc[k] = (uint8_t)(1 + rnd() % 255);
            if (fmt == F_T16) s->scale[k] = (float)s->sc[k] * s->unit[r];
            if (zero_group) s->lo[k] = 0, s->scale[k] = 0, s->sc[k] = 0;
            for (unsigned j = 0; j < G; ++j) {
                unsigned c = (unsigned)(rnd() % (levels + 1));
                if (ternary && (rnd() & 3) == 0) c = 1;  // some zeros
                if (zero_row && ternary) c = 1;
                s->code[(size_t)r * cols + g * G + j] = (uint8_t)c;
            }
            for (unsigned h = 0; h < 2; ++h) {
                s->cv[2 * k + h] = zero_row ? 0 : (int8_t)((int)(rnd() % 255) - 127);
                s->ci[2 * k + h] = (uint8_t)(rnd() & 31);
            }
        }
    }
}
static void free_src(src_t *s)
{
    free(s->code), free(s->lo), free(s->scale), free(s->unit), free(s->sc), free(s->cv), free(s->ci);
}

static double ref_w(const src_t *s, unsigned r, unsigned j)
{
    const unsigned groups = s->cols / G, g = j / G;
    const size_t k = (size_t)r * groups + g;
    const int c = s->code[(size_t)r * s->cols + j];
    if (s->fmt == F_Q4 || s->fmt == F_Q3) return (double)s->lo[k] + (double)s->scale[k] * c;
    double w = (double)s->scale[k] * (c - 1);
    if (s->fmt == F_T2S)
        for (unsigned h = 0; h < 2; ++h)
            if (32 * h + s->ci[2 * k + h] == j % G) w += (double)s->scale[k] * s->cv[2 * k + h] / 16;
    return w;
}

/* ---------- packers ---------- */
static uint8_t trit_byte(const uint8_t *t, int digits)
{
    unsigned v = 0;
    for (int d = 0; d < 5; ++d) v = 3 * v + (d < digits ? t[d] : 0);
    return (uint8_t)((v * 256 + 242) / 243);
}

static void pack(const src_t *s, unsigned char *out)
{
    const unsigned groups = s->cols / G, rows = s->rows, cols = s->cols;
    const int fmt = s->fmt;
    memset(out, 0, mat_bytes(fmt, rows, cols));
    if (fmt == F_T16) {
        for (unsigned tile = 0; tile < rows / 4; ++tile) {
            unsigned char *p = out + tile * mat_stride(fmt, cols);
            for (unsigned j = 0; j < 4; ++j) { uint16_t h = float_to_half(s->unit[4 * tile + j]); memcpy(p + 2 * j, &h, 2); }
            p += 8;
            for (unsigned g = 0; g < groups; ++g, p += 56) {
                uint8_t t[16][16];
                for (unsigned q = 0; q < 16; ++q)
                    for (unsigned l = 0; l < 16; ++l) t[q][l] = s->code[(size_t)(4 * tile + q / 4) * cols + g * G + 16 * (q % 4) + l];
                for (unsigned j = 0; j < 4; ++j) p[j] = s->sc[(size_t)(4 * tile + j) * groups + g];
                for (unsigned m = 0; m < 3; ++m)
                    for (unsigned l = 0; l < 16; ++l) {
                        uint8_t d[5];
                        for (unsigned k = 0; k < 5; ++k) d[k] = t[5 * m + k][l];
                        p[4 + 16 * m + l] = trit_byte(d, 5);
                    }
                for (unsigned i = 0; i < 4; ++i) {
                    uint8_t d[4];
                    for (unsigned k = 0; k < 4; ++k) d[k] = t[15][4 * k + i];
                    p[52 + i] = trit_byte(d, 4);
                }
            }
        }
        return;
    }
    if (fmt == F_T2L) {  // blocks of 16 rows; per group 256 B of crumb bytes + 16 FP16 scales (see sme_gemm_t2l)
        for (unsigned rb = 0; rb < rows / 16; ++rb)
            for (unsigned g = 0; g < groups; ++g) {
                unsigned char *p = out + ((size_t)rb * groups + g) * 288;
                for (unsigned v = 0; v < 4; ++v)
                    for (unsigned imm = 0; imm < 4; ++imm)
                        for (unsigned r = 0; r < 16; ++r)
                            for (unsigned j = 0; j < 4; ++j)
                                p[64 * v + 16 * imm + r] |= (uint8_t)(s->code[(size_t)(16 * rb + r) * cols + g * G + 4 * (4 * v + imm) + j] << (2 * j));
                for (unsigned r = 0; r < 16; ++r) {
                    const uint16_t h = float_to_half(s->scale[(size_t)(16 * rb + r) * groups + g]);
                    memcpy(p + 256 + 2 * r, &h, 2);
                }
            }
        return;
    }
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned g = 0; g < groups; ++g) {
            const uint8_t *c = s->code + (size_t)r * cols + g * G;
            const size_t k = (size_t)r * groups + g;
            unsigned char *row = out + (size_t)r * mat_stride(fmt, cols);
            uint16_t lo = float_to_half(s->lo[k]), sc = float_to_half(s->scale[k]);
            if (fmt == F_Q4 || fmt == F_Q3) {
                unsigned char *p = row + g * gbytes[fmt];
                memcpy(p, &lo, 2), memcpy(p + 2, &sc, 2);
                if (fmt == F_Q4) {
                    for (unsigned i = 0; i < 16; ++i) {
                        p[4 + i] = (uint8_t)(c[i] | c[32 + i] << 4);
                        p[20 + i] = (uint8_t)(c[16 + i] | c[48 + i] << 4);
                    }
                } else {
                    for (unsigned i = 0; i < 16; ++i)
                        for (unsigned q = 0; q < 4; ++q) p[4 + i] |= (uint8_t)((c[16 * q + i] & 3) << (2 * q));
                    for (unsigned w = 0; w < 64; ++w) p[20 + w / 8] |= (uint8_t)(((c[w] >> 2) & 1) << (w % 8));
                }
            } else if (fmt == F_T2 || fmt == F_T2S) {
                unsigned char *p = row + g * gbytes[fmt];
                memcpy(p, &sc, 2);
                for (unsigned i = 0; i < 16; ++i)
                    for (unsigned q = 0; q < 4; ++q) p[2 + i] |= (uint8_t)(c[16 * q + i] << (2 * q));
                if (fmt == F_T2S) {
                    p[18] = (uint8_t)s->cv[2 * k], p[19] = (uint8_t)s->cv[2 * k + 1];
                    uint16_t idx = (uint16_t)(s->ci[2 * k] | s->ci[2 * k + 1] << 5);
                    memcpy(p + 20, &idx, 2);
                }
            } else if (fmt == F_BPT) {
                unsigned char *p = row + g * 18;
                memcpy(p, &sc, 2);
                for (unsigned w = 0; w < 64; ++w) {
                    if (c[w] == 2) p[2 + w / 8] |= (uint8_t)(1 << (w % 8));
                    if (c[w] == 0) p[10 + w / 8] |= (uint8_t)(1 << (w % 8));
                }
            } else {  // F_BPS
                unsigned char *p = row + (g / 2) * 36;
                memcpy(p + 2 * (g & 1), &sc, 2);
                for (unsigned w = 0; w < 64; ++w) {
                    const unsigned v = 64 * (g & 1) + w;
                    if (c[w] == 2) p[4 + v % 16] |= (uint8_t)(1 << (v / 16));
                    if (c[w] == 0) p[20 + v % 16] |= (uint8_t)(1 << (v / 16));
                }
            }
        }
}

/* ---------- activations (NEON path): int8 per group of 64, scale and scaled sum per (token, group) ---------- */
typedef struct { unsigned cols, T; int8_t *q; float *sx, *sm; } input;
static input *input_new(unsigned cols, unsigned T)
{
    input *in = calloc(1, sizeof(*in));
    in->cols = cols, in->T = T;
    in->q = aligned_alloc(64, (size_t)T * cols), in->sx = malloc(sizeof(float) * T * cols / G), in->sm = malloc(sizeof(float) * T * cols / G);
    return in;
}
static void prepare(input *in, const float *x)
{
    const unsigned groups = in->cols / G;
    for (unsigned t = 0; t < in->T; ++t)
        for (unsigned g = 0; g < groups; ++g) {
            const float *v = x + (size_t)t * in->cols + g * G;
            float peak = 0;
            for (unsigned j = 0; j < G; ++j) peak = fmaxf(peak, fabsf(v[j]));
            const float s = peak > 0 ? peak / 127 : 1;
            int sum = 0;
            for (unsigned j = 0; j < G; ++j) {
                const int q = (int)lrintf(v[j] / s);
                in->q[(size_t)t * in->cols + g * G + j] = (int8_t)q;
                sum += q;
            }
            in->sx[t * groups + g] = s, in->sm[t * groups + g] = s * (float)sum;
        }
}

/* ---------- decode ---------- */
static inline uint8x16_t bit_plane(const unsigned char *p, unsigned part)
{
    static const uint8_t mask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t bytes = vcombine_u8(vld1_u8(p), vdup_n_u8(0));
    uint8x16_t index = vcombine_u8(vdup_n_u8((uint8_t)(2 * part)), vdup_n_u8((uint8_t)(2 * part + 1)));
    return vandq_u8(vtstq_u8(vqtbl1q_u8(bytes, index), vld1q_u8(mask)), vdupq_n_u8(1));
}
static inline uint8x16_t crumbs(uint8x16_t packed, unsigned part)
{
    switch (part) {
    case 0: return vandq_u8(packed, vdupq_n_u8(3));
    case 1: return vandq_u8(vshrq_n_u8(packed, 2), vdupq_n_u8(3));
    case 2: return vandq_u8(vshrq_n_u8(packed, 4), vdupq_n_u8(3));
    default: return vshrq_n_u8(packed, 6);
    }
}
static inline void decode_group(const unsigned char *p, unsigned bits, uint8x16_t c[4])  // qbench's
{
    if (bits >= 4) {
        uint8x16_t n0 = vld1q_u8(p), n1 = vld1q_u8(p + 16), low = vdupq_n_u8(15);
        c[0] = vandq_u8(n0, low); c[1] = vandq_u8(n1, low); c[2] = vshrq_n_u8(n0, 4); c[3] = vshrq_n_u8(n1, 4);
    } else {
        uint8x16_t packed = vld1q_u8(p);
        for (unsigned i = 0; i < 4; ++i) c[i] = crumbs(packed, i);
        if (bits == 3) for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], vshlq_n_u8(bit_plane(p + 16, i), 2));
    }
}
/* bitplanes -> ternary int8 (+1, 0, -1): TBL replicates the two mask bytes of a 16-weight chunk, TST selects the bit */
static inline void bpt_decode(const unsigned char *p, uint8x16_t t[4])
{
    static const uint8_t bitsk[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    static const uint8_t idxk[4][16] = {{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
                                        {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5}, {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7}};
    const uint8x16_t v = vld1q_u8(p), bits = vld1q_u8(bitsk), eight = vdupq_n_u8(8);
    for (unsigned i = 0; i < 4; ++i) {
        const uint8x16_t idx = vld1q_u8(idxk[i]);
        const uint8x16_t pm = vtstq_u8(vqtbl1q_u8(v, idx), bits), nm = vtstq_u8(vqtbl1q_u8(v, vaddq_u8(idx, eight)), bits);
        t[i] = vreinterpretq_u8_s8(vsubq_s8(vreinterpretq_s8_u8(nm), vreinterpretq_s8_u8(pm)));
    }
}
/* pair layout: byte l of a 16-byte plane, bit b = weight 16 b + l of the 128-weight pair; group h uses bits 4h..4h+3 */
static inline void bps_decode(const uint8x16_t P, const uint8x16_t N, uint8x16_t t[2][4])
{
#define BPS_CHUNK(h, i)                                                                                              \
    do {                                                                                                             \
        const uint8x16_t bit = vdupq_n_u8((uint8_t)(1u << (4 * (h) + (i))));                                         \
        t[h][i] = vreinterpretq_u8_s8(vsubq_s8(vreinterpretq_s8_u8(vtstq_u8(N, bit)), vreinterpretq_s8_u8(vtstq_u8(P, bit)))); \
    } while (0)
    BPS_CHUNK(0, 0); BPS_CHUNK(0, 1); BPS_CHUNK(0, 2); BPS_CHUNK(0, 3);
    BPS_CHUNK(1, 0); BPS_CHUNK(1, 1); BPS_CHUNK(1, 2); BPS_CHUNK(1, 3);
#undef BPS_CHUNK
}
static inline uint8x16_t trit_digits(uint8x16_t q, uint8x16_t power)  // runtime/native.c
{
    const uint8x16_t t = vmulq_u8(q, power), three = vdupq_n_u8(3);
    return vuzp2q_u8(vreinterpretq_u8_u16(vmull_u8(vget_low_u8(t), vget_low_u8(three))), vreinterpretq_u8_u16(vmull_high_u8(t, three)));
}

/* ---------- row kernels (one row per call; the group's codes are decoded once for all T tokens) ---------- */
static inline __attribute__((always_inline)) void tokens_body(const input *in, unsigned g, const unsigned T, const uint8x16_t c[4],
                                                              float scale, const int sgn, const int F, const int8_t *cv,
                                                              unsigned idx, float32x4_t *acc, float *cf)
{
    const unsigned groups = in->cols / G;
    for (unsigned t = 0; t < T; ++t) {
        const int8_t *x = in->q + (size_t)t * in->cols + g * G;
        int32x4_t s = vdupq_n_s32(0);
        if (sgn) {
            s = vdotq_s32(s, vreinterpretq_s8_u8(c[0]), vld1q_s8(x));
            s = vdotq_s32(s, vreinterpretq_s8_u8(c[1]), vld1q_s8(x + 16));
            s = vdotq_s32(s, vreinterpretq_s8_u8(c[2]), vld1q_s8(x + 32));
            s = vdotq_s32(s, vreinterpretq_s8_u8(c[3]), vld1q_s8(x + 48));
        } else {
            s = vusdotq_s32(s, c[0], vld1q_s8(x));
            s = vusdotq_s32(s, c[1], vld1q_s8(x + 16));
            s = vusdotq_s32(s, c[2], vld1q_s8(x + 32));
            s = vusdotq_s32(s, c[3], vld1q_s8(x + 48));
        }
        const float sx = in->sx[t * groups + g];
        acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(s), scale * sx);
        if (F == F_T2S) {  // two scalar gathers per token: int8 correction x activation at the indexed weights
            const int corr = cv[0] * x[idx & 31] + cv[1] * x[32 + (idx >> 5 & 31)];
            cf[t] += (float)corr * (scale * sx * 0.0625f);
        }
    }
}

static inline __attribute__((always_inline)) void row_generic(const unsigned char *row, const input *in, const int F, const unsigned T,
                                                              float32x4_t *acc, float *cf, float *out)
{
    const unsigned groups = in->cols / G;
    const int sgn = F == F_BPT || F == F_BPS;
    float los[MAXG];
    for (unsigned t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0), cf[t] = 0;
    for (unsigned g = 0; g < groups; ++g) {
        uint8x16_t c[4];
        float scale, lo = 0;
        const int8_t *cv = NULL;
        unsigned idx = 0;
        if (F == F_Q4 || F == F_Q3) {
            const unsigned bits = F == F_Q4 ? 4 : 3;
            const unsigned char *p = row + (size_t)g * gbytes[F];
            uint16_t h[2];
            memcpy(h, p, 4);
            lo = half_to_float(h[0]), scale = half_to_float(h[1]);
            decode_group(p + 4, bits, c);
        } else if (F == F_T2 || F == F_T2S) {
            const unsigned char *p = row + (size_t)g * gbytes[F];
            uint16_t h;
            memcpy(&h, p, 2);
            scale = half_to_float(h), lo = -scale;
            const uint8x16_t packed = vld1q_u8(p + 2);
            for (unsigned i = 0; i < 4; ++i) c[i] = crumbs(packed, i);
            if (F == F_T2S) {
                cv = (const int8_t *)(p + 18);
                uint16_t ix;
                memcpy(&ix, p + 20, 2);
                idx = ix;
            }
        } else if (F == F_BPT) {
            const unsigned char *p = row + (size_t)g * 18;
            uint16_t h;
            memcpy(&h, p, 2);
            scale = half_to_float(h);
            bpt_decode(p + 2, c);
        } else {  // F_BPS: a pair of groups per 36 bytes
            const unsigned char *p = row + (size_t)(g / 2) * 36;
            uint16_t h[2];
            memcpy(h, p, 4);
            uint8x16_t t[2][4];
            bps_decode(vld1q_u8(p + 4), vld1q_u8(p + 20), t);
            tokens_body(in, g, T, t[0], half_to_float(h[0]), 1, F, cv, idx, acc, cf);
            tokens_body(in, g + 1, T, t[1], half_to_float(h[1]), 1, F, cv, idx, acc, cf);
            ++g;
            continue;
        }
        los[g] = lo;
        tokens_body(in, g, T, c, scale, sgn, F, cv, idx, acc, cf);
    }
    for (unsigned t = 0; t < T; ++t) {
        float s = vaddvq_f32(acc[t]) + cf[t];
        if (!sgn) {  // the offset term: sum over groups of offset x scaled activation sum
            const float *sm = in->sm + (size_t)t * groups;
            float32x4_t o = vdupq_n_f32(0);
            unsigned k = 0;
            for (; k + 4 <= groups; k += 4) o = vfmaq_f32(o, vld1q_f32(los + k), vld1q_f32(sm + k));
            s += vaddvq_f32(o);
            for (; k < groups; ++k) s += los[k] * sm[k];
        }
        out[t] = s;
    }
}

static unsigned chunk_rows = 32;  // rows per pool chunk for the NEON kernels (--chunk)
typedef void (*rowfn_t)(const mat *, const input *, float *, unsigned, unsigned);
#define DEF_ROWS(F, T)                                                                                               \
    static void rows_##F##_##T(const mat *m, const input *in, float *y, unsigned r0, unsigned r1)                    \
    {                                                                                                                \
        float32x4_t acc[T];                                                                                          \
        float cf[T], out[T];                                                                                         \
        for (unsigned r = r0; r < r1; ++r) {                                                                         \
            row_generic(m->data + (size_t)r * m->stride, in, F, T, acc, cf, out);                                    \
            for (unsigned t = 0; t < T; ++t) y[(size_t)t * m->rows + r] = out[t];                                    \
        }                                                                                                            \
    }
#define DEF_FMT(F) DEF_ROWS(F, 1) DEF_ROWS(F, 16) DEF_ROWS(F, 64) DEF_ROWS(F, 256)
DEF_FMT(F_Q4) DEF_FMT(F_Q3) DEF_FMT(F_T2) DEF_FMT(F_BPT) DEF_FMT(F_BPS) DEF_FMT(F_T2S)

/* ---------- four rows at a time (the runtime's tile structure): each activation load feeds 4 rows ----------
 * The rows keep their layout (T1.6 is a tile already). The group's codes of the 4 rows are decoded once and used by all T tokens. */
static inline __attribute__((always_inline)) void body4(const input *in, unsigned g, const unsigned T, uint8x16_t (*c)[4],
                                                        const float32x4_t scale4, const float32x4_t lo4, const int sgn, const int F,
                                                        const int8_t *const cv[4], const unsigned idx[4], float32x4_t *acc,
                                                        float32x4_t *off, float *cf)
{
    const unsigned groups = in->cols / G;
    for (unsigned t = 0; t < T; ++t) {
        const int8_t *x = in->q + (size_t)t * in->cols + g * G;
        const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
        const float32x4_t sv = vmulq_n_f32(scale4, in->sx[t * groups + g]);
#define DOT4(j, LANE)                                                                                                \
    do {                                                                                                             \
        int32x4_t s = vdupq_n_s32(0);                                                                                \
        if (sgn) {                                                                                                   \
            s = vdotq_s32(s, vreinterpretq_s8_u8(c[j][0]), x0), s = vdotq_s32(s, vreinterpretq_s8_u8(c[j][1]), x1);  \
            s = vdotq_s32(s, vreinterpretq_s8_u8(c[j][2]), x2), s = vdotq_s32(s, vreinterpretq_s8_u8(c[j][3]), x3);  \
        } else {                                                                                                     \
            s = vusdotq_s32(s, c[j][0], x0), s = vusdotq_s32(s, c[j][1], x1);                                        \
            s = vusdotq_s32(s, c[j][2], x2), s = vusdotq_s32(s, c[j][3], x3);                                        \
        }                                                                                                            \
        acc[4 * t + (j)] = vfmaq_laneq_f32(acc[4 * t + (j)], vcvtq_f32_s32(s), sv, LANE);                           \
        if (F == F_T2S) {                                                                                            \
            const int corr = cv[j][0] * x[idx[j] & 31] + cv[j][1] * x[32 + (idx[j] >> 5 & 31)];                       \
            cf[4 * t + (j)] += (float)corr * (vgetq_lane_f32(sv, LANE) * 0.0625f);                                   \
        }                                                                                                            \
    } while (0)
        DOT4(0, 0); DOT4(1, 1); DOT4(2, 2); DOT4(3, 3);
#undef DOT4
        if (!sgn) off[t] = vfmaq_n_f32(off[t], lo4, in->sm[t * groups + g]);
    }
}

static inline float32x4_t f4(float a, float b, float c, float d) { const float v[4] = {a, b, c, d}; return vld1q_f32(v); }

static inline __attribute__((always_inline)) void rows4_generic(const unsigned char *base, const size_t stride, const input *in, const int F,
                                                                const unsigned T, float32x4_t *acc, float32x4_t *off, float *cf, float *out)
{
    const unsigned groups = in->cols / G;
    const int sgn = F == F_BPT || F == F_BPS;
    for (unsigned t = 0; t < T; ++t) {
        acc[4 * t] = acc[4 * t + 1] = acc[4 * t + 2] = acc[4 * t + 3] = vdupq_n_f32(0), off[t] = vdupq_n_f32(0);
        cf[4 * t] = cf[4 * t + 1] = cf[4 * t + 2] = cf[4 * t + 3] = 0;
    }
    const int8_t *const nocv[4] = {0, 0, 0, 0};
    const unsigned noidx[4] = {0, 0, 0, 0};
    if (F == F_T16) {  // base = the tile: 4 FP16 units, then per group 4 scale codes, 48 + 4 trit bytes
        static const uint8_t tail_powers[16] = {1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27};
        const uint8x16_t tails = vld1q_u8(tail_powers);
        const float32x4_t units = vcvt_f32_f16(vld1_f16((const float16_t *)base));
        const unsigned char *p = base + 8;
        for (unsigned g = 0; g < groups; ++g, p += 56) {
            uint32_t sc32, tail;
            memcpy(&sc32, p, 4), memcpy(&tail, p + 52, 4);
            const uint16x8_t w = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(sc32)));
            const float32x4_t scale = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), units);
            const uint8x16_t q[3] = {vld1q_u8(p + 4), vld1q_u8(p + 20), vld1q_u8(p + 36)};
            uint8x16_t v[4][4];  // row j, chunk i = trit vector 4j + i
#pragma clang loop unroll(full)
            for (unsigned m = 0, d = 0; m < 15; ++m, d = (d + 1) % 5) {
                const uint8_t pw = d == 0 ? 1 : d == 1 ? 3 : d == 2 ? 9 : d == 3 ? 27 : 81;
                v[m / 4][m % 4] = trit_digits(q[m / 5], vdupq_n_u8(pw));
            }
            v[3][3] = trit_digits(vreinterpretq_u8_u32(vdupq_n_u32(tail)), tails);
            body4(in, g, T, v, scale, vnegq_f32(scale), 0, F, nocv, noidx, acc, off, cf);
        }
    } else {
        const unsigned char *rp[4] = {base, base + stride, base + 2 * stride, base + 3 * stride};
        for (unsigned g = 0; g < groups; ++g) {
            uint8x16_t c[4][4], c2[4][4];
            float sa[4], la[4], sb[4];
            const int8_t *cv[4] = {0, 0, 0, 0};
            unsigned idx[4] = {0, 0, 0, 0};
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned char *row = rp[j];
                if (F == F_Q4 || F == F_Q3) {
                    const unsigned char *p = row + (size_t)g * gbytes[F];
                    uint16_t h[2];
                    memcpy(h, p, 4);
                    la[j] = half_to_float(h[0]), sa[j] = half_to_float(h[1]);
                    decode_group(p + 4, F == F_Q4 ? 4 : 3, c[j]);
                } else if (F == F_T2 || F == F_T2S) {
                    const unsigned char *p = row + (size_t)g * gbytes[F];
                    uint16_t h;
                    memcpy(&h, p, 2);
                    sa[j] = half_to_float(h), la[j] = -sa[j];
                    const uint8x16_t packed = vld1q_u8(p + 2);
                    for (unsigned i = 0; i < 4; ++i) c[j][i] = crumbs(packed, i);
                    if (F == F_T2S) {
                        cv[j] = (const int8_t *)(p + 18);
                        uint16_t ix;
                        memcpy(&ix, p + 20, 2);
                        idx[j] = ix;
                    }
                } else if (F == F_BPT) {
                    const unsigned char *p = row + (size_t)g * 18;
                    uint16_t h;
                    memcpy(&h, p, 2);
                    sa[j] = half_to_float(h), la[j] = 0;
                    bpt_decode(p + 2, c[j]);
                } else {  // F_BPS: the pair's two groups
                    const unsigned char *p = row + (size_t)(g / 2) * 36;
                    uint16_t h[2];
                    memcpy(h, p, 4);
                    uint8x16_t t[2][4];
                    bps_decode(vld1q_u8(p + 4), vld1q_u8(p + 20), t);
                    sa[j] = half_to_float(h[0]), sb[j] = half_to_float(h[1]), la[j] = 0;
                    for (unsigned i = 0; i < 4; ++i) c[j][i] = t[0][i], c2[j][i] = t[1][i];
                }
            }
            body4(in, g, T, c, f4(sa[0], sa[1], sa[2], sa[3]), f4(la[0], la[1], la[2], la[3]), sgn, F, cv, idx, acc, off, cf);
            if (F == F_BPS) {
                body4(in, g + 1, T, c2, f4(sb[0], sb[1], sb[2], sb[3]), vdupq_n_f32(0), sgn, F, cv, idx, acc, off, cf);
                ++g;
            }
        }
    }
    for (unsigned t = 0; t < T; ++t) {
        const float32x4_t h = vpaddq_f32(vpaddq_f32(acc[4 * t], acc[4 * t + 1]), vpaddq_f32(acc[4 * t + 2], acc[4 * t + 3]));
        vst1q_f32(out + 4 * t, vaddq_f32(vaddq_f32(h, off[t]), vld1q_f32(cf + 4 * t)));
    }
}
#define DEF_ROWS4(F, T)                                                                                              \
    static void rows4_##F##_##T(const mat *m, const input *in, float *y, unsigned r0, unsigned r1)                   \
    {                                                                                                                \
        float32x4_t acc[4 * T], off[T];                                                                              \
        float cf[4 * T], out[4 * T];                                                                                 \
        for (unsigned r = r0; r < r1; r += 4) {                                                                      \
            rows4_generic(m->data + (size_t)(F == F_T16 ? r / 4 : r) * m->stride, m->stride, in, F, T, acc, off, cf, out); \
            for (unsigned t = 0; t < T; ++t)                                                                         \
                for (unsigned j = 0; j < 4; ++j) y[(size_t)t * m->rows + r + j] = out[4 * t + j];                    \
        }                                                                                                            \
    }
#define DEF_FMT4(F) DEF_ROWS4(F, 1) DEF_ROWS4(F, 16) DEF_ROWS4(F, 64) DEF_ROWS4(F, 256)
DEF_FMT4(F_Q4) DEF_FMT4(F_Q3) DEF_FMT4(F_T2) DEF_FMT4(F_T16) DEF_FMT4(F_BPT) DEF_FMT4(F_BPS) DEF_FMT4(F_T2S)

#define ROW(F) {rows_##F##_1, rows_##F##_16, rows_##F##_64, rows_##F##_256}
#define ROW4(F) {rows4_##F##_1, rows4_##F##_16, rows4_##F##_64, rows4_##F##_256}
static const rowfn_t rowfns1[NFMT][4] = {ROW(F_Q4), ROW(F_Q3), ROW(F_T2), {0, 0, 0, 0}, ROW(F_BPT), ROW(F_BPS), ROW(F_T2S), {0, 0, 0, 0}};  // one row at a time (qbench)
static const rowfn_t rowfns[NFMT][4] = {ROW4(F_Q4), ROW4(F_Q3), ROW4(F_T2), ROW4(F_T16), ROW4(F_BPT), ROW4(F_BPS), ROW4(F_T2S), {0, 0, 0, 0}};
/* Token blocks of 16 with register accumulators: each group is decoded once per block (T/16 times in all) and the block's
 * activations (16 x cols int8, 32 KB) stay in L1 across the chunk's rows. The alternative to decoding once for all T. */
static void rows_blocked(const mat *m, const input *in, float *y, unsigned r0, unsigned r1)
{
    const unsigned groups = in->cols / G;
    for (unsigned b = 0; b < in->T / 16; ++b) {
        const input v = {in->cols, 16, in->q + (size_t)b * 16 * in->cols, in->sx + (size_t)b * 16 * groups, in->sm + (size_t)b * 16 * groups};
        rowfns[m->fmt][1](m, &v, y + (size_t)b * 16 * m->rows, r0, r1);
    }
}
static unsigned token_index(unsigned T) { for (unsigned i = 0; i < 4; ++i) if (TOKENS[i] == T) return i; abort(); }

/* ---------- SME prefill: int8 panels (one scale per row, SMOPA operand layout) + SMOPA over all tokens ---------- */
typedef struct { unsigned cols, T; int8_t *b, *xr; float *sx; } sinput;  // b: [T/16][cols/4][16 tokens][4 cols]; xr: [T][cols]
static sinput *sinput_new(unsigned cols, unsigned T)
{
    sinput *s = calloc(1, sizeof(*s));
    s->cols = cols, s->T = T;
    s->b = aligned_alloc(64, (size_t)(T + 15) / 16 * 16 * cols), s->xr = malloc((size_t)T * cols), s->sx = malloc(sizeof(float) * T);
    return s;
}
static void sprepare(sinput *s, const float *x)  // one scale per token over all columns
{
    memset(s->b, 0, (size_t)(s->T + 15) / 16 * 16 * s->cols);  // tokens past T in the last block of 16
    for (unsigned t = 0; t < s->T; ++t) {
        const float *v = x + (size_t)t * s->cols;
        float peak = 0;
        for (unsigned j = 0; j < s->cols; ++j) peak = fmaxf(peak, fabsf(v[j]));
        const float sc = peak > 0 ? peak / 127 : 1;
        s->sx[t] = sc;
        for (unsigned j = 0; j < s->cols; ++j) {
            const int8_t q = (int8_t)lrintf(v[j] / sc);
            s->xr[(size_t)t * s->cols + j] = q;
            s->b[(((size_t)(t / 16) * (s->cols / 4) + j / 4) * 16 + t % 16) * 4 + j % 4] = q;
        }
    }
}

/* Row scale rule: S = the row's largest weight magnitude (ternary: largest group scale), k = 127 / S, rs = S / 127. */
static float q4_row_top(const unsigned char *row, unsigned groups)
{
    float top = 0;
    for (unsigned g = 0; g < groups; ++g) {
        uint16_t h[2];
        memcpy(h, row + (size_t)g * 36, 4);
        const float lo = half_to_float(h[0]), sc = half_to_float(h[1]);
        top = fmaxf(top, fmaxf(fabsf(lo), fabsf(fmaf(15.0f, sc, lo))));
    }
    return top;
}
/* Q4 operand levels in fixed point (reference of q4_table): value = (A + B code) / 256 with A = round(256 lo k), B = round(256 sc k);
 * the int16 arithmetic may wrap in between but the true value is within +-127.5 x 256, so the result is exact. */
static inline int q4_level(float lo, float sc, int code, float k)
{
    const int A = (int)lrintf((lo * k) * 256.0f), B = (int)lrintf((sc * k) * 256.0f), v = (A + B * code + 128) >> 8;
    return v < -128 ? -128 : v > 127 ? 127 : v;
}
static inline int tern_mult(float scale, float k) { long r = lrintf(scale * k); return (int)(r > 127 ? 127 : r); }

/* The per-row top for the ternary formats and the multiplier source: scale of (row, group) as the kernels read it. */
static inline float tern_scale(const mat *m, unsigned r, unsigned g)
{
    const unsigned char *row = m->data + (size_t)r * m->stride;
    uint16_t h;
    switch (m->fmt) {
    case F_T2: case F_BPT: memcpy(&h, row + (size_t)g * 18, 2); return half_to_float(h);
    case F_BPS: memcpy(&h, row + (size_t)(g / 2) * 36 + 2 * (g & 1), 2); return half_to_float(h);
    case F_T2L: memcpy(&h, m->data + ((size_t)(r / 16) * (m->cols / G) + g) * 288 + 256 + 2 * (r % 16), 2); return half_to_float(h);
    default: {  // T1.6
        const unsigned char *tile = m->data + (size_t)(r / 4) * m->stride;
        memcpy(&h, tile + 2 * (r % 4), 2);
        return (float)tile[8 + (size_t)g * 56 + r % 4] * half_to_float(h);
    }
    }
}
static float row_top(const mat *m, unsigned r)
{
    const unsigned groups = m->cols / G;
    if (m->fmt == F_Q4) return q4_row_top(m->data + (size_t)r * m->stride, groups);
    float top = 0;
    for (unsigned g = 0; g < groups; ++g) top = fmaxf(top, tern_scale(m, r, g));
    return top;
}

static __thread int8_t *tl_panel;
static __thread int32_t *tl_c;
static __thread float *tl_rs;
enum { PANEL = 32 };

/* Interleave 4 rows x 16 columns (row vectors R0..R3, 32-bit lane q = columns 4q..4q+3) into 4 operand vectors
 * (lane r = row r) and store them at the panel's column quads qb..qb+3. */
static inline void put4(int8_t *a, unsigned qb, unsigned rq, int8x16_t R0, int8x16_t R1, int8x16_t R2, int8x16_t R3)
{
    const uint32x4_t r0 = vreinterpretq_u32_s8(R0), r1 = vreinterpretq_u32_s8(R1), r2 = vreinterpretq_u32_s8(R2), r3 = vreinterpretq_u32_s8(R3);
    const uint32x4_t t0 = vtrn1q_u32(r0, r1), t1 = vtrn2q_u32(r0, r1), t2 = vtrn1q_u32(r2, r3), t3 = vtrn2q_u32(r2, r3);
    const unsigned s = rq / 4, rb = rq % 4;
    int8_t *o = a + ((size_t)qb * 2 + s) * 64 + rb * 16;
    vst1q_s8(o, vreinterpretq_s8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_s8(o + 128, vreinterpretq_s8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
    vst1q_s8(o + 256, vreinterpretq_s8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_s8(o + 384, vreinterpretq_s8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
}
static inline int8x16_t mult_table(int m)  // codes 0,1,2 -> -m, 0, +m
{
    return vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)(uint8_t)(-m) | (uint32_t)(uint8_t)m << 16));
}
static inline int8x16_t q4_table(float lo, float sc, float k)  // the 16 levels of a (row, group): 2 MLA + 2 rounding narrows
{
    static const int16_t idx[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const int16x8_t A = vdupq_n_s16((int16_t)lrintf((lo * k) * 256.0f)), B = vdupq_n_s16((int16_t)lrintf((sc * k) * 256.0f));
    return vcombine_s8(vqrshrn_n_s16(vmlaq_s16(A, vld1q_s16(idx), B), 8), vqrshrn_n_s16(vmlaq_s16(A, vld1q_s16(idx + 8), B), 8));
}

/* Expand rows [r0, r0 + PANEL) of m into the int8 panel a[q][s][row%16][4]; rs[r] = S / 127 */
static void dequant_panel(const mat *m, unsigned r0, int8_t *a, float *rs)
{
    const unsigned groups = m->cols / G;
    for (unsigned rq = 0; rq < PANEL / 4; ++rq) {
        float k[4];
        for (unsigned j = 0; j < 4; ++j) {
            const float top = row_top(m, r0 + 4 * rq + j);
            k[j] = top > 0 ? 127.0f / top : 0, rs[4 * rq + j] = top / 127.0f;
        }
        if (m->fmt == F_T16) {
            static const uint8_t tail_powers[16] = {1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27};
            const uint8x16_t tails = vld1q_u8(tail_powers);
            const unsigned char *tile = m->data + (size_t)((r0 + 4 * rq) / 4) * m->stride, *p = tile + 8;
            const float32x4_t units = vcvt_f32_f16(vld1_f16((const float16_t *)tile));
            for (unsigned g = 0; g < groups; ++g, p += 56) {
                uint32_t tail;
                memcpy(&tail, p + 52, 4);
                const uint8x16_t q[3] = {vld1q_u8(p + 4), vld1q_u8(p + 20), vld1q_u8(p + 36)};
                int8x16_t tab[4];
                float uf[4];
                vst1q_f32(uf, units);
                for (unsigned j = 0; j < 4; ++j) tab[j] = mult_table(tern_mult((float)p[j] * uf[j], k[j]));
                uint8x16_t v[16];
#pragma clang loop unroll(full)
                for (unsigned mm = 0, d = 0; mm < 15; ++mm, d = (d + 1) % 5) {
                    const uint8_t pw = d == 0 ? 1 : d == 1 ? 3 : d == 2 ? 9 : d == 3 ? 27 : 81;
                    v[mm] = trit_digits(q[mm / 5], vdupq_n_u8(pw));
                }
                v[15] = trit_digits(vreinterpretq_u8_u32(vdupq_n_u32(tail)), tails);
                for (unsigned i = 0; i < 4; ++i)
                    put4(a, 16 * g + 4 * i, rq, vqtbl1q_s8(tab[0], v[i]), vqtbl1q_s8(tab[1], v[4 + i]), vqtbl1q_s8(tab[2], v[8 + i]), vqtbl1q_s8(tab[3], v[12 + i]));
            }
            continue;
        }
        const unsigned char *rows[4];
        for (unsigned j = 0; j < 4; ++j) rows[j] = m->data + (size_t)(r0 + 4 * rq + j) * m->stride;
        if (m->fmt == F_BPS) {  // a pair of groups per decode
            for (unsigned g = 0; g < groups; g += 2) {
                int8x16_t w[2][4][4];
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned char *p = rows[j] + (size_t)(g / 2) * 36;
                    uint16_t h[2];
                    memcpy(h, p, 4);
                    uint8x16_t t[2][4];
                    bps_decode(vld1q_u8(p + 4), vld1q_u8(p + 20), t);
                    for (unsigned hh = 0; hh < 2; ++hh) {
                        const int8x16_t mu = vdupq_n_s8((int8_t)tern_mult(half_to_float(h[hh]), k[j]));
                        for (unsigned i = 0; i < 4; ++i) w[hh][j][i] = vmulq_s8(vreinterpretq_s8_u8(t[hh][i]), mu);
                    }
                }
                for (unsigned hh = 0; hh < 2; ++hh)
                    for (unsigned i = 0; i < 4; ++i) put4(a, 16 * (g + hh) + 4 * i, rq, w[hh][0][i], w[hh][1][i], w[hh][2][i], w[hh][3][i]);
            }
            continue;
        }
        for (unsigned g = 0; g < groups; ++g) {
            int8x16_t w[4][4];
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned char *row = rows[j];
                if (m->fmt == F_Q4) {
                    const unsigned char *p = row + (size_t)g * 36;
                    uint16_t h[2];
                    memcpy(h, p, 4);
                    const int8x16_t tab = q4_table(half_to_float(h[0]), half_to_float(h[1]), k[j]);
                    uint8x16_t c[4];
                    decode_group(p + 4, 4, c);
                    for (unsigned i = 0; i < 4; ++i) w[j][i] = vqtbl1q_s8(tab, c[i]);
                } else if (m->fmt == F_T2) {
                    const unsigned char *p = row + (size_t)g * 18;
                    uint16_t h;
                    memcpy(&h, p, 2);
                    const int8x16_t tab = mult_table(tern_mult(half_to_float(h), k[j]));
                    const uint8x16_t packed = vld1q_u8(p + 2);
                    for (unsigned i = 0; i < 4; ++i) w[j][i] = vqtbl1q_s8(tab, crumbs(packed, i));
                } else {  // F_BPT (BPS took the pair branch above)
                    const unsigned char *p = row + (size_t)g * 18;
                    uint16_t h;
                    memcpy(&h, p, 2);
                    const int8x16_t mu = vdupq_n_s8((int8_t)tern_mult(half_to_float(h), k[j]));
                    uint8x16_t t[4];
                    bpt_decode(p + 2, t);
                    for (unsigned i = 0; i < 4; ++i) w[j][i] = vmulq_s8(vreinterpretq_s8_u8(t[i]), mu);
                }
            }
            for (unsigned i = 0; i < 4; ++i) put4(a, 16 * g + 4 * i, rq, w[0][i], w[1][i], w[2][i], w[3][i]);
        }
    }
}

/* 32 rows x (16 x tblocks) tokens: ZA tiles (A0,B0) (A1,B0) (A0,B1) (A1,B1) over pairs of 16-token blocks, a last odd
 * block with two tiles; c[token][row] int32 */
__arm_new("za") __arm_locally_streaming static void sme_gemm(const int8_t *a, const int8_t *b, unsigned qn, unsigned tblocks, int32_t *c)
{
    const svbool_t p = svptrue_b8(), p32 = svptrue_b32();
    for (unsigned tb = 0; tb < tblocks; tb += 2) {
        svzero_za();
        const int8_t *b0 = b + (size_t)tb * qn * 64, *b1 = b0 + (size_t)qn * 64;
        if (tb + 1 < tblocks) {
            for (unsigned q = 0; q < qn; ++q) {
                const svint8_t a0 = svld1_s8(p, a + (size_t)q * 128), a1 = svld1_s8(p, a + (size_t)q * 128 + 64);
                const svint8_t x0 = svld1_s8(p, b0 + (size_t)q * 64), x1 = svld1_s8(p, b1 + (size_t)q * 64);
                svmopa_za32_s8_m(0, p, p, a0, x0);
                svmopa_za32_s8_m(1, p, p, a1, x0);
                svmopa_za32_s8_m(2, p, p, a0, x1);
                svmopa_za32_s8_m(3, p, p, a1, x1);
            }
        } else {
            for (unsigned q = 0; q < qn; ++q) {
                const svint8_t a0 = svld1_s8(p, a + (size_t)q * 128), a1 = svld1_s8(p, a + (size_t)q * 128 + 64);
                const svint8_t x0 = svld1_s8(p, b0 + (size_t)q * 64);
                svmopa_za32_s8_m(0, p, p, a0, x0);
                svmopa_za32_s8_m(1, p, p, a1, x0);
            }
        }
        for (unsigned j = 0; j < 16; ++j) {
            svst1_ver_za32(0, j, p32, c + (size_t)(16 * tb + j) * PANEL);
            svst1_ver_za32(1, j, p32, c + (size_t)(16 * tb + j) * PANEL + 16);
            if (tb + 1 < tblocks) {
                svst1_ver_za32(2, j, p32, c + (size_t)(16 * tb + 16 + j) * PANEL);
                svst1_ver_za32(3, j, p32, c + (size_t)(16 * tb + 16 + j) * PANEL + 16);
            }
        }
    }
}

/* T2-LUTI2: the SME-native layout of T2. Blocks of 16 rows; per group of 64 columns 256 B of crumb bytes (vector v = quads 4v..4v+3,
 * byte 16 imm + r = the 4 crumbs of row r, quad 4v + imm) and the 16 rows' FP16 scales: 288 B per 16 rows x 64 columns = 2.25 bits.
 * LUTI2 (ZT0 = {-1, 0, +1}) turns a vector of codes into 4 SMOPA operands (16 rows x 4 columns) in the streaming loop; one svmul by the
 * group's per-row int8 multiplier gives the same operand the NEON-expanded T2 panel holds. No NEON expansion, no int8 panel in memory. */
static __thread int8_t *tl_m;
static void t2l_prep(const mat *m, unsigned r0, int8_t *mout, float *rs)  // multipliers m[g][32 rows] and row scales of a 32-row panel
{
    const unsigned groups = m->cols / G;
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned char *blk = m->data + (size_t)(r0 / 16 + half) * groups * 288;
        float32x4_t top[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
        for (unsigned g = 0; g < groups; ++g) {
            const float16_t *h = (const float16_t *)(blk + (size_t)g * 288 + 256);
            const float16x8_t a = vld1q_f16(h), b = vld1q_f16(h + 8);
            top[0] = vmaxq_f32(top[0], vcvt_f32_f16(vget_low_f16(a))), top[1] = vmaxq_f32(top[1], vcvt_high_f32_f16(a));
            top[2] = vmaxq_f32(top[2], vcvt_f32_f16(vget_low_f16(b))), top[3] = vmaxq_f32(top[3], vcvt_high_f32_f16(b));
        }
        float32x4_t k[4];
        for (unsigned q = 0; q < 4; ++q) {
            k[q] = vbslq_f32(vceqzq_f32(top[q]), vdupq_n_f32(0), vdivq_f32(vdupq_n_f32(127.0f), top[q]));
            vst1q_f32(rs + 16 * half + 4 * q, vdivq_f32(top[q], vdupq_n_f32(127.0f)));
        }
        for (unsigned g = 0; g < groups; ++g) {
            const float16_t *h = (const float16_t *)(blk + (size_t)g * 288 + 256);
            const float16x8_t a = vld1q_f16(h), b = vld1q_f16(h + 8);
            const int32x4_t e0 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(a)), k[0])), e1 = vcvtnq_s32_f32(vmulq_f32(vcvt_high_f32_f16(a), k[1]));
            const int32x4_t e2 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(b)), k[2])), e3 = vcvtnq_s32_f32(vmulq_f32(vcvt_high_f32_f16(b), k[3]));
            vst1q_s8(mout + (size_t)g * 32 + 16 * half, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(e0), vqmovn_s32(e1))), vqmovn_s16(vcombine_s16(vqmovn_s32(e2), vqmovn_s32(e3)))));
        }
    }
}
__arm_new("za", "zt0") __arm_locally_streaming static void sme_gemm_t2l(const uint8_t *blk0, const uint8_t *blk1, const int8_t *mm, const int8_t *b,
                                                                      unsigned groups, unsigned tblocks, int32_t *c)
{
    static const uint8_t table[64] = {0xFF, 0, 0, 0, 0, 0, 0, 0, 1};  // entry k = low byte of ZT0 word k
    svldr_zt(0, table);
    const svbool_t p = svptrue_b8(), p32 = svptrue_b32();
    const svuint8_t idx = svlsr_n_u8_x(p, svindex_u8(0, 1), 2);  // lane 4 r + j -> row r
    for (unsigned tb = 0; tb < tblocks; tb += 2) {
        svzero_za();
        const bool two = tb + 1 < tblocks;
        const int8_t *b0 = b + (size_t)tb * groups * 16 * 64, *b1 = b0 + (size_t)groups * 16 * 64;
        for (unsigned g = 0; g < groups; ++g) {
            const svint8_t m0 = svtbl_s8(svld1rq_s8(p, mm + (size_t)g * 32), idx), m1 = svtbl_s8(svld1rq_s8(p, mm + (size_t)g * 32 + 16), idx);
            for (unsigned v = 0; v < 4; ++v) {
                const svuint8_t c0 = svld1_u8(p, blk0 + (size_t)g * 288 + 64 * v), c1 = svld1_u8(p, blk1 + (size_t)g * 288 + 64 * v);
                const size_t q0 = (size_t)(16 * g + 4 * v) * 64;
#define T2L_STEP(IMM)                                                                                                \
    do {                                                                                                             \
        const svint8_t a0 = svmul_s8_x(p, svreinterpret_s8_u8(svluti2_lane_zt_u8(0, c0, IMM)), m0);                  \
        const svint8_t a1 = svmul_s8_x(p, svreinterpret_s8_u8(svluti2_lane_zt_u8(0, c1, IMM)), m1);                  \
        const svint8_t x0 = svld1_s8(p, b0 + q0 + 64 * (IMM));                                                       \
        svmopa_za32_s8_m(0, p, p, a0, x0), svmopa_za32_s8_m(1, p, p, a1, x0);                                        \
        if (two) {                                                                                                   \
            const svint8_t x1 = svld1_s8(p, b1 + q0 + 64 * (IMM));                                                   \
            svmopa_za32_s8_m(2, p, p, a0, x1), svmopa_za32_s8_m(3, p, p, a1, x1);                                    \
        }                                                                                                            \
    } while (0)
                T2L_STEP(0); T2L_STEP(1); T2L_STEP(2); T2L_STEP(3);
#undef T2L_STEP
            }
        }
        for (unsigned j = 0; j < 16; ++j) {
            svst1_ver_za32(0, j, p32, c + (size_t)(16 * tb + j) * PANEL);
            svst1_ver_za32(1, j, p32, c + (size_t)(16 * tb + j) * PANEL + 16);
            if (two) {
                svst1_ver_za32(2, j, p32, c + (size_t)(16 * tb + 16 + j) * PANEL);
                svst1_ver_za32(3, j, p32, c + (size_t)(16 * tb + 16 + j) * PANEL + 16);
            }
        }
    }
}

static int sme_mode;  // 0 full, 1 expand only, 2 SMOPA only (panel from the previous call)
static void sme_rows(const mat *m, const sinput *in, float *y, unsigned r0)
{
    const unsigned cols = m->cols, T = in->T;
    if (!tl_panel) tl_panel = aligned_alloc(64, (size_t)PANEL * 4096), tl_c = aligned_alloc(64, sizeof(int32_t) * 256 * PANEL), tl_rs = malloc(sizeof(float) * PANEL);
    if (m->fmt == F_T2L) {
        if (!tl_m) tl_m = aligned_alloc(64, 64 * 1024);
        if (sme_mode != 2) t2l_prep(m, r0, tl_m, tl_rs);
        if (sme_mode == 1) return;
        const unsigned groups = cols / G;
        sme_gemm_t2l(m->data + (size_t)(r0 / 16) * groups * 288, m->data + (size_t)(r0 / 16 + 1) * groups * 288, tl_m, in->b, groups, T / 16, tl_c);
    } else {
        if (sme_mode != 2) dequant_panel(m, r0, tl_panel, tl_rs);
        if (sme_mode == 1) return;
        sme_gemm(tl_panel, in->b, cols / 4, T / 16, tl_c);
    }
    if (sme_mode == 2) return;
    for (unsigned t = 0; t < T; ++t)
        for (unsigned r = 0; r < PANEL; r += 4) {
            const float32x4_t scale = vmulq_n_f32(vld1q_f32(tl_rs + r), in->sx[t]);
            vst1q_f32(y + (size_t)t * m->rows + r0 + r, vmulq_f32(vcvtq_f32_s32(vld1q_s32(tl_c + (size_t)t * PANEL + r)), scale));
        }
}

/* ---------- persistent spinning pool (qbench's), generalized to phases of up to two matrices ---------- */
typedef struct {
    unsigned n, chunk;  // matrices, rows per chunk (SME: PANEL)
    const mat *m[2];
    float *y[2];
    unsigned first[3];
    const input *in;
    const sinput *sin;
    rowfn_t fn;
    bool sme;
} phase;
static bool use_blocked;  // kernel selection for batched NEON: rows_blocked instead of the decode-once kernel
static bool use_row1;     // one row at a time (qbench structure) instead of four
static phase current;
static _Atomic unsigned next_chunk, finished, generation;
static _Atomic bool quit;
static unsigned workers;
static pthread_t pool_threads[64];

static void run_phase(void)
{
    const unsigned total = current.first[current.n];
    unsigned c;
    while ((c = atomic_fetch_add_explicit(&next_chunk, 1, memory_order_relaxed)) < total) {
        unsigned k = 0;
        while (c >= current.first[k + 1]) ++k;
        const mat *m = current.m[k];
        const unsigned begin = (c - current.first[k]) * current.chunk, end = begin + current.chunk < m->rows ? begin + current.chunk : m->rows;
        if (current.sme) sme_rows(m, current.sin, current.y[k], begin);
        else current.fn(m, current.in, current.y[k], begin, end);
    }
}
static void *worker(void *arg)
{
    unsigned seen = (unsigned)(uintptr_t)arg;
    for (;;) {
        unsigned g;
        while ((g = atomic_load_explicit(&generation, memory_order_acquire)) == seen) __asm__ volatile("yield");
        seen = g;
        if (atomic_load(&quit)) return NULL;
        run_phase();
        atomic_fetch_add_explicit(&finished, 1, memory_order_release);
    }
}
static void pool_start(unsigned count)
{
    workers = count;
    atomic_store(&quit, false);
    for (unsigned i = 0; i < count; ++i) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
        pthread_create(&pool_threads[i], &attr, worker, (void *)(uintptr_t)atomic_load(&generation));
    }
}
static void pool_stop(void)
{
    atomic_store(&quit, true);
    atomic_fetch_add_explicit(&generation, 1, memory_order_release);
    for (unsigned i = 0; i < workers; ++i) pthread_join(pool_threads[i], NULL);
    workers = 0;
}
static void dispatch(const phase *p)
{
    current = *p;
    atomic_store_explicit(&next_chunk, 0, memory_order_relaxed);
    atomic_store_explicit(&finished, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&generation, 1, memory_order_release);
    run_phase();
    while (atomic_load_explicit(&finished, memory_order_acquire) < workers) __asm__ volatile("yield");
}

/* ---------- an expert: gate, up, down in one extent; two phases ---------- */
typedef struct { mat gate, up, down; size_t bytes; } expert;
typedef struct { input *x, *h; sinput *sx, *sh; float *yg, *yu, *yd; } io;

static void run_expert(const expert *e, const io *io, unsigned T, bool sme)
{
    phase a = {0}, b = {0};
    a.n = 2, a.m[0] = &e->gate, a.m[1] = &e->up, a.y[0] = io->yg, a.y[1] = io->yu;
    b.n = 1, b.m[0] = &e->down, b.y[0] = io->yd;
    a.sme = b.sme = sme;
    a.in = io->x, b.in = io->h, a.sin = io->sx, b.sin = io->sh;
    a.fn = b.fn = use_row1 ? rowfns1[e->gate.fmt][token_index(T)] : use_blocked && T > 16 ? rows_blocked : rowfns[e->gate.fmt][token_index(T)];
    a.chunk = b.chunk = sme ? PANEL : chunk_rows;
    for (unsigned k = 0; k < 2; ++k) a.first[k + 1] = a.first[k] + (a.m[k % 2]->rows + a.chunk - 1) / a.chunk;
    b.first[1] = (b.m[0]->rows + b.chunk - 1) / b.chunk;
    dispatch(&a);
    dispatch(&b);
}

/* ---------- correctness ---------- */
static bool check_mat(const char *what, const mat *m, const src_t *s, unsigned T, int kind /*0 neon, 1 sme*/, double *worst)
{
    const unsigned cols = m->cols, rows = m->rows, groups = cols / G;
    float *x = malloc(sizeof(float) * T * cols), *y = malloc(sizeof(float) * T * rows);
    for (size_t i = 0; i < (size_t)T * cols; ++i) x[i] = (float)(urand() * 2 - 1) * (1 + 3 * (float)(rnd() % 16 == 0));
    for (unsigned g = 0; g < groups; g += 5) memset(x + g * G, 0, G * sizeof(float));  // an all-zero activation group (token 0)
    input *in = input_new(cols, T);
    sinput *sin = sinput_new(cols, T);
    prepare(in, x);
    sprepare(sin, x);
    for (size_t i = 0; i < (size_t)T * rows; ++i) y[i] = NAN;
    if (kind == 0) rowfns[m->fmt][token_index(T)](m, in, y, 0, rows);
    else if (kind == 2) rows_blocked(m, in, y, 0, rows);
    else if (kind == 3) rowfns1[m->fmt][token_index(T)](m, in, y, 0, rows);
    else { sme_mode = 0; for (unsigned r = 0; r < rows; r += PANEL) sme_rows(m, sin, y, r); }
    double bad = 0, maxrel = 0;
    double *w = malloc(sizeof(double) * cols);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned j = 0; j < cols; ++j) w[j] = ref_w(s, r, j);
        double rs = 0;
        float k = 0;
        if (kind == 1) { float top = row_top(m, r); k = top > 0 ? 127.0f / top : 0; rs = top / 127.0f; }
        for (unsigned t = 0; t < T; ++t) {
            double ref = 0, mag = 0;
            for (unsigned j = 0; j < cols; ++j) {
                double xv, wv = w[j];
                if (kind != 1) xv = (double)in->q[(size_t)t * cols + j] * in->sx[t * groups + j / G];
                else {
                    xv = (double)sin->xr[(size_t)t * cols + j] * sin->sx[t];
                    const unsigned g = j / G;
                    const size_t kk = (size_t)r * groups + g;
                    const int c = s->code[(size_t)r * cols + j];
                    if (s->fmt == F_Q4) wv = q4_level(s->lo[kk], s->scale[kk], c, k) * rs;  // the int8 operand the panel holds
                    else wv = (c - 1) * tern_mult(s->scale[kk], k) * rs;
                }
                ref += wv * xv, mag += fabs(wv * xv);
            }
            const double got = y[(size_t)t * rows + r], tol = (kind != 1 ? 2e-5 : 2e-6) * mag + 1e-12;
            if (!(fabs(got - ref) <= tol) && ++bad == 1 && strcmp(what, "negative control")) {
                printf("    first mismatch: row %u token %u got %.9g ref %.9g\n", r, t, got, ref);
                for (unsigned gg = 0; gg < groups; ++gg) {
                    double part = 0;
                    for (unsigned j = gg * G; j < gg * G + G; ++j) part += w[j] * (double)in->q[(size_t)t * cols + j] * in->sx[t * groups + gg];
                    printf("      group %u: ref part %.9g  sx %.6g sm %.6g\n", gg, part, in->sx[t * groups + gg], in->sm[t * groups + gg]);
                }
            }
            if (mag > 0) maxrel = fmax(maxrel, fabs(got - ref) / mag);
        }
    }
    if (kind == 1) {  // requantization error of the int8 panel against the exact ternary/Q4 weights (information only)
        double e2 = 0, n2 = 0;
        for (unsigned r = 0; r < rows; r += 3)
            for (unsigned t = 0; t < T && t < 4; ++t) {
                double ref = 0;
                for (unsigned j = 0; j < cols; ++j) ref += ref_w(s, r, j) * ((double)sin->xr[(size_t)t * cols + j] * sin->sx[t]);
                const double got = y[(size_t)t * rows + r];
                e2 += (got - ref) * (got - ref), n2 += ref * ref;
            }
        *worst = n2 > 0 ? sqrt(e2 / n2) : 0;
    } else *worst = maxrel;
    printf("  %-22s %-5s T=%-3u %s rows=%u cols=%u  max|err|/sum|wx| %.2e  %s\n", what, kind == 1 ? "SME" : kind == 2 ? "NEONb" : kind == 3 ? "NEON1r" : "NEON", T, kind == 1 ? "(int8 panel ref)" : "(fp64 ref)      ",
           rows, cols, maxrel, bad ? "FAIL" : "ok");
    free(w), free(x), free(y);
    free(in->q), free(in->sx), free(in->sm), free(in), free(sin->b), free(sin->xr), free(sin->sx), free(sin);
    return bad == 0;
}

/* One format on the odd/tail shapes, a small one, and the expert shapes. neon/sme: the kernels that passed (none if a check failed). */
static void check_format(int f, unsigned hidden, unsigned inter, bool sme_available, bool *neon, bool *sme)
{
    static const unsigned shapes[2][2] = {{36, 192}, {64, 512}};  // an odd row count with 3 groups; a small tile-friendly one
    bool ok = true, sok = true;
    const bool sme_fmt = sme_available && (f == F_Q4 || f == F_T2 || f == F_T16 || f == F_BPT || f == F_BPS || f == F_T2L);
    const bool neon_fmt = f != F_T2L;  // T2-LUTI2 is the SME-native layout: no NEON kernels
    for (int sh = 0; sh < 4 && ok && sok; ++sh) {
        unsigned rows = sh < 2 ? shapes[sh][0] : sh == 2 ? inter : hidden, cols = sh < 2 ? shapes[sh][1] : sh == 2 ? hidden : inter;
        if (!shape_ok(f, rows, cols)) { printf("  %-22s skipped %ux%u (needs rows%%4 / cols%%128 / rows%%32)\n", fmt_name[f], rows, cols); continue; }
        src_t s;
        gen_src(&s, f, rows, cols, true);
        mat m = {f, rows, cols, mat_stride(f, cols), malloc(mat_bytes(f, rows, cols) + 64)};
        pack(&s, m.data);
        for (unsigned ti = 0; ti < 4 && ok && neon_fmt; ++ti) {
            if (sh == 3 && TOKENS[ti] == 256) continue;  // the 2048-row down at 256 tokens: the gate-shaped matrix covers the kernel
            double w;
            ok &= check_mat(fmt_name[f], &m, &s, TOKENS[ti], 0, &w);
            if (TOKENS[ti] > 16 && ok) ok &= check_mat(fmt_name[f], &m, &s, TOKENS[ti], 2, &w);  // the 16-token-block variant
            if (TOKENS[ti] <= 16 && f != F_T16 && ok) ok &= check_mat(fmt_name[f], &m, &s, TOKENS[ti], 3, &w);  // one row at a time
        }
        if (sme_fmt && rows % PANEL == 0 && ok)
            for (unsigned ti = 1; ti < 4 && sok; ++ti) {
                double w;
                sok &= check_mat(fmt_name[f], &m, &s, TOKENS[ti], 1, &w);
                if (sh >= 2 && ti == 1) printf("      SME int8 requantization error vs exact weights: %.3e relative RMS\n", w);
            }
        if (sh == 1 && ok) {  // negative control: one corrupted code byte must be caught by the same check
            m.data[f == F_T16 ? 8 + 2 * 56 + 10 : f == F_T2L ? 2 * 288 + 67 : 3 * mat_stride(f, cols) + 2 * gbytes[f] + 8] ^= 0x5a;
            double w;
            const bool caught = !check_mat("negative control", &m, &s, neon_fmt ? 1 : 16, neon_fmt ? 0 : 1, &w);
            printf("  %-22s corrupted byte %s\n", fmt_name[f], caught ? "detected (as required)" : "NOT DETECTED");
            ok &= caught;
        }
        free(m.data);
        free_src(&s);
    }
    printf("%-22s NEON %s   SME %s\n", fmt_name[f], !neon_fmt ? "n/a" : ok ? "PASS" : "FAIL", !sme_fmt ? "n/a" : sok ? "PASS" : "FAIL");
    *neon = ok, *sme = sme_fmt && ok && sok;
    if (!neon_fmt) *neon = false;
}

/* ---------- LUTI2 probe (SME2): can 2-bit codes be expanded to int8 SMOPA operands inside the streaming loop? ----------
 * LUTI2 takes the table from ZT0 (one for the whole vector), so a per-(row, group) multiplier needs a streaming SVE multiply
 * (svmul) on top. This measures (a) the lane/bit mapping (checked against a scalar model), (b) the time per 64-weight operand
 * vector produced by LUTI2 [+ svmul] feeding two SMOPA, against loading the operand directly. One thread, data in L1. */
static uint8_t probe_codes[4096], probe_m[64] __attribute__((aligned(64))), probe_acts[4096] __attribute__((aligned(64))), probe_out[256];
__arm_new("za", "zt0") __arm_locally_streaming static void luti2_map(uint8_t *out)
{
    static const uint8_t table[64] = {0xFF, 0, 0, 0, 0, 0, 0, 0, 1};  // 8-bit LUTI2: entry k is the low byte of the 32-bit word k (measured)
    svldr_zt(0, table);
    const svbool_t p = svptrue_b8();
    const svuint8_t c = svld1_u8(p, probe_codes);
    svst1_u8(p, out, svluti2_lane_zt_u8(0, c, 0)), svst1_u8(p, out + 64, svluti2_lane_zt_u8(0, c, 1));
    svst1_u8(p, out + 128, svluti2_lane_zt_u8(0, c, 2)), svst1_u8(p, out + 192, svluti2_lane_zt_u8(0, c, 3));
}
__arm_new("za", "zt0") __arm_locally_streaming static void luti2_loop(unsigned long long n, int mode, int64_t *sink)
{
    static const uint8_t table[64] = {0xFF, 0, 0, 0, 0, 0, 0, 0, 1};  // 8-bit LUTI2: entry k is the low byte of the 32-bit word k (measured)
    svldr_zt(0, table);
    const svbool_t p = svptrue_b8();
    const svint8_t m = svld1_s8(p, (const int8_t *)probe_m), x0 = svld1_s8(p, (const int8_t *)probe_acts), x1 = svld1_s8(p, (const int8_t *)probe_acts + 64);
    svzero_za();
    for (unsigned long long k = 0; k < n; ++k) {
        const unsigned at = (unsigned)(k * 64) & 4032;
        if (mode == 0) {  // operands loaded directly: 4 vectors per iteration
            for (unsigned i = 0; i < 4; ++i) {
                const svint8_t a = svld1_s8(p, (const int8_t *)probe_acts + ((at + 64 * i) & 4032));
                svmopa_za32_s8_m(0, p, p, a, x0), svmopa_za32_s8_m(1, p, p, a, x1);
            }
        } else {  // one 64-byte load of codes = 4 operand vectors (256 weights)
            const svuint8_t c = svld1_u8(p, probe_codes + at);
            svint8_t a0 = svreinterpret_s8_u8(svluti2_lane_zt_u8(0, c, 0)), a1 = svreinterpret_s8_u8(svluti2_lane_zt_u8(0, c, 1));
            svint8_t a2 = svreinterpret_s8_u8(svluti2_lane_zt_u8(0, c, 2)), a3 = svreinterpret_s8_u8(svluti2_lane_zt_u8(0, c, 3));
            if (mode == 2) a0 = svmul_s8_x(p, a0, m), a1 = svmul_s8_x(p, a1, m), a2 = svmul_s8_x(p, a2, m), a3 = svmul_s8_x(p, a3, m);
            svmopa_za32_s8_m(0, p, p, a0, x0), svmopa_za32_s8_m(1, p, p, a0, x1);
            svmopa_za32_s8_m(0, p, p, a1, x0), svmopa_za32_s8_m(1, p, p, a1, x1);
            svmopa_za32_s8_m(0, p, p, a2, x0), svmopa_za32_s8_m(1, p, p, a2, x1);
            svmopa_za32_s8_m(0, p, p, a3, x0), svmopa_za32_s8_m(1, p, p, a3, x1);
        }
    }
    svst1_hor_za32(0, 0, svptrue_b32(), (int32_t *)sink);
}
static double probe_ns[3];  // ns per 64-weight operand vector: direct load, LUTI2, LUTI2 + svmul
static bool probe_ok;
static void luti2_probe(void)
{
    /* so one 64-byte vector of codes (byte = the 4 crumbs of one row's column quad) gives 4 SMOPA operands of 16 rows x 4 columns */
    for (unsigned i = 0; i < sizeof probe_codes; ++i) probe_codes[i] = (uint8_t)rnd(), probe_acts[i] = (uint8_t)rnd();
    for (unsigned i = 0; i < 64; ++i) probe_m[i] = (uint8_t)(1 + rnd() % 100);
    luti2_map(probe_out);
    bool ok = true;  // model (measured): output imm, element e = table[2-bit crumb e % 4 of input byte 16 imm + e / 4]
    const int8_t table[4] = {-1, 0, 1, 0};
    for (unsigned imm = 0; imm < 4; ++imm)
        for (unsigned e = 0; e < 64; ++e) ok &= (int8_t)probe_out[64 * imm + e] == table[probe_codes[16 * imm + e / 4] >> (2 * (e % 4)) & 3];
    printf("LUTI2 (SME2) mapping: output vector imm, element e = ZT0 entry [crumb e%%4 of input byte 16 imm + e/4] (entry k = low byte of ZT0 word k): %s\n", ok ? "verified" : "NOT as modelled");
    probe_ok = ok;
    if (!ok) return;
    const char *names[3] = {"operands loaded directly (4 x 64 B per iteration)", "LUTI2 only (1 x 64 B codes -> 4 operand vectors)", "LUTI2 + svmul by a per-row multiplier vector"};
    int64_t sink[16];
    for (int mode = 0; mode < 3; ++mode) {
        double best = 1e30;
        const unsigned long long n = 1 << 20;
        for (int rep = 0; rep < 5; ++rep) {
            const double t0 = now_us();
            luti2_loop(n, mode, sink);
            const double t = now_us() - t0;
            if (t < best) best = t;
        }
        probe_ns[mode] = best * 1e3 / (n * 4);
        printf("  %-52s %.2f ns per 64-weight operand vector (2 SMOPA each: %.0f GOPS int8)\n", names[mode], probe_ns[mode], 2.0 * 2 * 1024 * 2 * n * 4 / (best * 1e-6) / 1e9 / 2);
    }
}

/* ---------- timing ---------- */
typedef struct { double med, min, max; unsigned reps, calls, retries; } stat_t;
typedef struct { int fmt, regime, T, threads, pass; const char *kind; stat_t st; size_t bytes; } record;
static int current_pass;
static record *records;
static unsigned nrecords;

static int cmp_double(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static stat_t measure_once(const expert *set, unsigned nset, const io *io, unsigned T, bool sme, unsigned reps)
{
    stat_t st = {0};
    unsigned cursor = 0;
    double t0 = now_us();
    run_expert(&set[0], io, T, sme);
    double one = now_us() - t0;
    unsigned n = (unsigned)ceil(600.0 / (one > 1 ? one : 1));
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    if (n > nset && nset > 1) n = nset;
    for (unsigned i = 0; i < 4; ++i) run_expert(&set[(cursor++) % nset], io, T, sme);  // warmup
    double *v = malloc(sizeof(double) * reps);
    for (unsigned r = 0; r < reps; ++r) {
        t0 = now_us();
        for (unsigned i = 0; i < n; ++i) run_expert(&set[(cursor++) % nset], io, T, sme);
        v[r] = (now_us() - t0) / n;
    }
    qsort(v, reps, sizeof(double), cmp_double);
    st.med = v[reps / 2], st.min = v[0], st.max = v[reps - 1], st.reps = reps, st.calls = n;
    free(v);
    return st;
}
/* A rep set whose spread is over 30% of its median is repeated (up to twice); the lowest-median set is kept. */
static stat_t measure(const expert *set, unsigned nset, const io *io, unsigned T, bool sme, unsigned reps)
{
    stat_t best = measure_once(set, nset, io, T, sme, reps);
    for (unsigned retry = 0; retry < 2 && (best.max - best.min) > 0.3 * best.med; ++retry) {
        stat_t again = measure_once(set, nset, io, T, sme, reps);
        again.retries = best.retries + 1;
        if (again.med < best.med) best = again; else best.retries = again.retries;
    }
    return best;
}
static void add(int fmt, int regime, unsigned T, unsigned threads, const char *kind, stat_t st, size_t bytes)
{
    records = realloc(records, sizeof(record) * (nrecords + 1));
    records[nrecords++] = (record){fmt, regime, (int)T, (int)threads, current_pass, kind, st, bytes};
    printf("  p%d %-16s %-8s T=%-3u thr=%-2u %-10s median %9.1f us  [%9.1f .. %9.1f]  calls/rep %u%s\n", current_pass, fmt_name[fmt], regime ? "DRAM" : "resident", T, threads,
           kind, st.med, st.min, st.max, st.calls, st.retries ? "  (re-measured: noisy)" : "");
    fflush(stdout);
}

/* An expert at a distinct address with distinct (incompressible) code bytes and the headers of the base expert, so every
 * scale is finite. Codes may be out of range (T2 code 3, T1.6 byte > 242): the kernels have no data-dependent branches. */
static void scramble(int fmt, unsigned char *dst, const unsigned char *base, unsigned rows, unsigned cols, unsigned rows2, unsigned cols2)
{
    const size_t g = mat_bytes(fmt, rows, cols), d = mat_bytes(fmt, rows2, cols2), total = 2 * g + d;
    for (size_t i = 0; i + 8 <= total; i += 8) { uint64_t r = rnd(); memcpy(dst + i, &r, 8); }
    for (int k = 0; k < 3; ++k) {
        const unsigned R = k < 2 ? rows : rows2, C = k < 2 ? cols : cols2, groups = C / G;
        const size_t off = k < 2 ? (size_t)k * g : 2 * g, stride = mat_stride(fmt, C);
        if (fmt == F_T16)
            for (unsigned t = 0; t < R / 4; ++t) memcpy(dst + off + t * stride, base + off + t * stride, 8);
        else if (fmt == F_BPS)
            for (unsigned r = 0; r < R; ++r)
                for (unsigned p = 0; p < groups / 2; ++p) memcpy(dst + off + r * stride + p * 36, base + off + r * stride + p * 36, 4);
        else {
            const unsigned h = fmt == F_Q4 || fmt == F_Q3 ? 4 : 2;
            for (unsigned r = 0; r < R; ++r)
                for (unsigned q = 0; q < groups; ++q) memcpy(dst + off + r * stride + q * gbytes[fmt], base + off + r * stride + q * gbytes[fmt], h);
        }
    }
}
static void warm_sweep(const unsigned char *p, size_t n)  // fault in every page and settle the memory system before timing
{
    uint32x4_t s = vdupq_n_u32(0);
    for (size_t i = 0; i + 64 <= n; i += 64) s = vaddq_u32(s, vld1q_u32((const uint32_t *)(p + i)));
    if (vaddvq_u32(s) == 0x12345) puts("");
}
static void fill_random(float *x, size_t n) { for (size_t i = 0; i < n; ++i) x[i] = (float)(urand() * 2 - 1); }

static void write_json(const char *path, unsigned hidden, unsigned inter, const bool *neon_ok, const bool *sme_ok, const bool *want, unsigned dram_mb, unsigned passes,
                       const unsigned *threads, unsigned nthreads, unsigned reps, double load0, double load1)
{
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return; }
    fprintf(f, "{\n  \"machine\": \"Apple M4 (4 P + 6 E), 16 GB\", \"hidden\": %u, \"inter\": %u, \"reps\": %u, \"passes\": %u, \"dram_set_mb\": %u, \"neon_chunk_rows\": %u,\n", hidden, inter, reps, passes, dram_mb, chunk_rows);
    fprintf(f, "  \"loadavg_start\": %.2f, \"loadavg_end\": %.2f,\n", load0, load1);
    fprintf(f, "  \"timing_notes\": \"median/min/max of per-expert-call microseconds over reps; a rep times several calls; sets with spread > 30%% of median were repeated up to twice and the lowest-median set kept (retries field). Activation quantization is not timed. Experts in the DRAM regime are byte copies of one valid expert at distinct addresses (speed does not depend on values).\",\n");
    fprintf(f, "  \"luti2_probe\": {\"mapping_verified\": %s, \"ns_per_64_weight_operand_vector\": {\"direct_load\": %.3f, \"luti2\": %.3f, \"luti2_plus_svmul\": %.3f}, \"note\": \"streaming loop, one thread, 2 SMOPA per operand vector, data in L1\"},\n", probe_ok ? "true" : "false", probe_ns[0], probe_ns[1], probe_ns[2]);
    fprintf(f, "  \"threads\": [");
    for (unsigned i = 0; i < nthreads; ++i) fprintf(f, "%s%u", i ? ", " : "", threads[i]);
    fprintf(f, "],\n  \"formats\": [\n");
    bool first = true;
    for (int fm = 0; fm < NFMT; ++fm) {
        if (!want[fm]) continue;
        const size_t g = mat_bytes(fm, inter, hidden), d = mat_bytes(fm, hidden, inter), total = 2 * g + d;
        fprintf(f, "%s    {\"name\": \"%s\", \"expert_bytes\": %zu, \"bits_per_weight\": %.4f, \"correct_neon\": %s, \"correct_sme\": %s}", first ? "" : ",\n", fmt_name[fm], total,
                8.0 * total / (3.0 * inter * hidden), neon_ok[fm] ? "true" : "false", sme_ok[fm] ? "true" : "false");
        first = false;
    }
    fprintf(f, "\n  ],\n  \"results\": [\n");
    /* one entry per (format, regime, tokens, threads, kernel): the pass with the lowest median is the reported one, all pass medians are listed */
    bool *done = calloc(nrecords, sizeof(bool));
    bool firstr = true;
    for (unsigned i = 0; i < nrecords; ++i) {
        if (done[i]) continue;
        const record *best = &records[i];
        char passes[256] = "";
        for (unsigned j = i; j < nrecords; ++j)
            if (!done[j] && records[j].fmt == best->fmt && records[j].regime == best->regime && records[j].T == best->T && records[j].threads == best->threads && !strcmp(records[j].kind, best->kind)) {
                done[j] = true;
                if (records[j].st.med < best->st.med) best = &records[j];
                snprintf(passes + strlen(passes), sizeof passes - strlen(passes), "%s%.1f", passes[0] ? ", " : "", records[j].st.med);
            }
        double q4 = 0;
        for (unsigned j = 0; j < nrecords; ++j)
            if (records[j].fmt == F_Q4 && records[j].regime == best->regime && records[j].T == best->T && records[j].threads == best->threads && !strcmp(records[j].kind, best->kind)
                && (q4 == 0 || records[j].st.med < q4))
                q4 = records[j].st.med;
        const double us = best->st.med, weights = 3.0 * inter * hidden;
        char ratio[32] = "null";
        if (q4 > 0) snprintf(ratio, sizeof ratio, "%.4f", q4 / us);
        fprintf(f, "%s    {\"format\": \"%s\", \"regime\": \"%s\", \"tokens\": %d, \"threads\": %d, \"kernel\": \"%s\", \"median_us\": %.3f, \"min_us\": %.3f, \"max_us\": %.3f, "
                   "\"reps\": %u, \"calls_per_rep\": %u, \"retries\": %u, \"pass_medians_us\": [%s], \"tokens_per_s\": %.1f, \"weight_bytes_per_s\": %.4e, \"weights_per_s\": %.4e, \"speed_vs_q4\": %s}",
                firstr ? "" : ",\n", fmt_name[best->fmt], best->regime ? "dram" : "resident", best->T, best->threads, best->kind, us, best->st.min, best->st.max, best->st.reps, best->st.calls,
                best->st.retries, passes, best->T * 1e6 / us, best->bytes / (us * 1e-6), weights / (us * 1e-6), ratio);
        firstr = false;
    }
    free(done);
    fprintf(f, "\n  ]\n}\n");
    fclose(f);
}

int main(int argc, char **argv)
{
    bool decode_only = false;
    unsigned passes = 4;
    unsigned hidden = 2048, inter = 512, reps = 25, dram_mb = 512, threads[8] = {1, 4, 10}, nthreads = 3;
    bool want[NFMT];
    for (int f = 0; f < NFMT; ++f) want[f] = true;
    const char *out = NULL;
    if (argc >= 2 && !strcmp(argv[1], "luti2")) { if (svcntsb() != 64) return 1; luti2_probe(); return 0; }
    bool bench = argc >= 2 && !strcmp(argv[1], "bench");
    if (argc < 2 || (!bench && strcmp(argv[1], "check"))) { fprintf(stderr, "usage: ternbench check | bench OUT.json [options]\n"); return 2; }
    if (bench) {
        if (argc < 3) { fprintf(stderr, "bench needs OUT.json\n"); return 2; }
        out = argv[2];
    }
    for (int i = bench ? 3 : 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--hidden") && i + 1 < argc) hidden = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inter") && i + 1 < argc) inter = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dram-mb") && i + 1 < argc) dram_mb = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quick")) reps = 8;
        else if (!strcmp(argv[i], "--decode-only")) decode_only = true;
        else if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk_rows = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            nthreads = 0;
            for (char *tok = strtok(argv[++i], ","); tok && nthreads < 8; tok = strtok(NULL, ",")) threads[nthreads++] = (unsigned)atoi(tok);
        } else if (!strcmp(argv[i], "--formats") && i + 1 < argc) {
            for (int f = 0; f < NFMT; ++f) want[f] = false;
            for (char *tok = strtok(argv[++i], ","); tok; tok = strtok(NULL, ","))
                for (int f = 0; f < NFMT; ++f) if (!strcmp(tok, fmt_name[f])) want[f] = true;
        } else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    const bool sme_available = svcntsb() == 64;
    bool neon_ok[NFMT] = {0}, sme_ok[NFMT] = {0};
    bool all = true;
    for (int f = 0; f < NFMT; ++f) {
        if (!want[f]) continue;
        check_format(f, hidden, inter, sme_available, &neon_ok[f], &sme_ok[f]);
        all &= neon_ok[f] || f == F_T2L;
    }
    if (!bench) return all ? 0 : 1;
    double load[3] = {0};
    getloadavg(load, 1);
    const double load0 = load[0];
    printf("\nstreaming vector length %u bytes; SME %s\n", (unsigned)svcntsb(), sme_available ? "on" : "off");

    if (sme_available) luti2_probe();
    const unsigned maxT = 256;
    io io;
    io.x = input_new(hidden, 0), io.h = input_new(inter, 0);  // replaced per T below
    float *xr = malloc(sizeof(float) * maxT * hidden), *hr = malloc(sizeof(float) * maxT * inter);
    fill_random(xr, (size_t)maxT * hidden), fill_random(hr, (size_t)maxT * inter);
    io.yg = malloc(sizeof(float) * maxT * inter), io.yu = malloc(sizeof(float) * maxT * inter), io.yd = malloc(sizeof(float) * maxT * hidden);
    input *xin[4], *hin[4];
    sinput *sxin[4], *shin[4];
    for (unsigned ti = 0; ti < 4; ++ti) {
        const unsigned T = TOKENS[ti];
        xin[ti] = input_new(hidden, T), hin[ti] = input_new(inter, T);
        prepare(xin[ti], xr), prepare(hin[ti], hr);
        sxin[ti] = sinput_new(hidden, T), shin[ti] = sinput_new(inter, T);
        sprepare(sxin[ti], xr), sprepare(shin[ti], hr);
    }
    for (int f = 0; f < NFMT; ++f) {
        if (!want[f] || !(neon_ok[f] || sme_ok[f])) continue;
        const size_t g = mat_bytes(f, inter, hidden), d = mat_bytes(f, hidden, inter), total = 2 * g + d;
        const size_t extent = (total + 63) / 64 * 64;
        const unsigned nset = f == F_T2L ? 1 : (unsigned)(((size_t)dram_mb * 1000000 + extent - 1) / extent);  // T2-LUTI2 has no decode kernel
        unsigned char *pool = aligned_alloc(16384, (extent * nset + 16383) / 16384 * 16384);
        if (!pool) { fprintf(stderr, "out of memory\n"); return 1; }
        src_t s;
        gen_src(&s, f, inter, hidden, false); pack(&s, pool); free_src(&s);
        gen_src(&s, f, inter, hidden, false); pack(&s, pool + g); free_src(&s);
        gen_src(&s, f, hidden, inter, false); pack(&s, pool + 2 * g); free_src(&s);
        for (unsigned e = 1; e < nset; ++e) scramble(f, pool + e * extent, pool, inter, hidden, hidden, inter);
        warm_sweep(pool, extent * nset);
        expert *set = malloc(sizeof(expert) * nset);
        for (unsigned e = 0; e < nset; ++e) {
            unsigned char *b = pool + e * extent;
            set[e].gate = (mat){f, inter, hidden, mat_stride(f, hidden), b};
            set[e].up = (mat){f, inter, hidden, mat_stride(f, hidden), b + g};
            set[e].down = (mat){f, hidden, inter, mat_stride(f, inter), b + 2 * g};
            set[e].bytes = total;
        }
        printf("\n== %s: expert %zu bytes (%.3f bits/weight), DRAM set %u experts = %.1f MB\n", fmt_name[f], total, 8.0 * total / (3.0 * inter * hidden), nset, nset * extent / 1e6);
        for (current_pass = 0; current_pass < (int)passes; ++current_pass)
        for (unsigned ti_th = 0; ti_th < nthreads; ++ti_th) {
            const unsigned th = threads[ti_th];
            pool_start(th - 1);
            for (unsigned ti = 0; ti < 4; ++ti) {
                const unsigned T = TOKENS[ti];
                if (decode_only && T > 1) break;
                io.x = xin[ti], io.h = hin[ti], io.sx = sxin[ti], io.sh = shin[ti];
                use_blocked = false;
                if (f == F_T2L) goto sme_only;
                if (T <= 16 && f != F_T16) {  // the qbench structure, one row per pass: reference for the 4-row kernels
                    use_row1 = true;
                    add(f, 0, T, th, "neon-row1", measure(set, 1, &io, T, false, reps), total);
                    if (T == 1) add(f, 1, T, th, "neon-row1", measure(set, nset, &io, T, false, reps), total);
                    use_row1 = false;
                }
                add(f, 0, T, th, "neon", measure(set, 1, &io, T, false, reps), total);
                if (T == 1) {
                    add(f, 1, T, th, "neon", measure(set, nset, &io, T, false, reps), total);

                }
                if (T > 16) {
                    use_blocked = true;
                    add(f, 0, T, th, "neon-blk16", measure(set, 1, &io, T, false, reps), total);
                    use_blocked = false;
                }
            sme_only:
                if (sme_ok[f] && T > 1) {
                    add(f, 0, T, th, "sme", measure(set, 1, &io, T, true, reps), total);
                    if (th == 1) {  // where the SME time goes (one thread)
                        sme_mode = 1;
                        add(f, 0, T, th, "sme-expand", measure(set, 1, &io, T, true, reps), total);
                        sme_mode = 2;
                        add(f, 0, T, th, "sme-smopa", measure(set, 1, &io, T, true, reps), total);
                        sme_mode = 0;
                    }
                }
            }
            pool_stop();
        }
        free(set), free(pool);
    }
    getloadavg(load, 1);
    write_json(out, hidden, inter, neon_ok, sme_ok, want, dram_mb, passes, threads, nthreads, reps, load0, load[0]);
    printf("\nwrote %s\n", out);
    return all ? 0 : 1;
}
