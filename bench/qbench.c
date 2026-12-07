/* Microbenchmark of grouped low-bit matvec kernels in the format of native.c.
 *
 * Layout per row: groups of 64 = FP16 offset, FP16 scale, codes (nibbles, 2-bit crumbs, bit planes).
 * Shapes and widths come from a layout file (rows cols bits per line, in execution order).
 *
 *   A  FMLAL: FP16 activations, codes converted to FP16, FP32 accumulation; dispatch_apply x8 per matrix
 *   B  USDOT: int8 activations per group of 64, u8 codes, int32 group sums; dispatch_apply x8 per matrix
 *   C  B with a persistent spinning pool, dynamic 32-row chunks, q/k/v and gate/up fused per phase
 *   P  C applied to T tokens at once: each group is decoded once and multiplied with T activations
 *
 * Build: xcrun clang -O3 -mcpu=apple-m4 -fblocks qbench.c -o qbench
 * Run from bench/: ./qbench qwen-q70.layout [threads]
 */
#include <arm_neon.h>
#include <dispatch/dispatch.h>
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
#define MAXT 16
#define CHUNK 32

typedef struct { unsigned rows, cols, bits; size_t stride; unsigned char *data; } matrix;

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static uint64_t next_random(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double now_ms(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return (double)mach_absolute_time() * base.numer / base.denom / 1e6;
}
static float half_to_float(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static uint16_t float_to_half(float f) { _Float16 v = (_Float16)f; uint16_t h; memcpy(&h, &v, 2); return h; }

/* ---------- decoding: bit planes in the TBL layout native.c used before the USHL layout ---------- */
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
static inline void decode_group(const unsigned char *p, unsigned bits, uint8x16_t c[4])
{
    if (bits == 8) {
        for (unsigned i = 0; i < 4; ++i) c[i] = vld1q_u8(p + 16 * i);
    } else if (bits >= 4) {
        uint8x16_t n0 = vld1q_u8(p), n1 = vld1q_u8(p + 16), low = vdupq_n_u8(15);
        c[0] = vandq_u8(n0, low); c[1] = vandq_u8(n1, low); c[2] = vshrq_n_u8(n0, 4); c[3] = vshrq_n_u8(n1, 4);
        if (bits == 5) for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], vshlq_n_u8(bit_plane(p + 32, i), 4));
        else if (bits == 6) {
            uint8x16_t high = vld1q_u8(p + 32);
            for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], vshlq_n_u8(crumbs(high, i), 4));
        }
    } else {
        uint8x16_t packed = vld1q_u8(p);
        for (unsigned i = 0; i < 4; ++i) c[i] = crumbs(packed, i);
        if (bits == 3) for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], vshlq_n_u8(bit_plane(p + 16, i), 2));
    }
}

/* ---------- activations ---------- */
typedef struct {
    unsigned cols, tokens;
    float16_t half[MAXT][4864];        /* A */
    int8_t q[MAXT][4864];              /* B, C, P */
    float scale[MAXT][4864 / G], sums[MAXT][4864 / G];
} input;

static void prepare(input *in, const float *x, unsigned cols, unsigned tokens)
{
    in->cols = cols;
    in->tokens = tokens;
    for (unsigned t = 0; t < tokens; ++t)
        for (unsigned g = 0; g < cols / G; ++g) {
            const float *v = x + (size_t)t * cols + g * G;
            float peak = 0, sum = 0;
            for (unsigned j = 0; j < G; ++j) {
                peak = fmaxf(peak, fabsf(v[j]));
                sum += v[j];
                in->half[t][g * G + j] = (float16_t)v[j];
            }
            float s = peak > 0 ? peak / 127 : 1;
            for (unsigned j = 0; j < G; ++j) in->q[t][g * G + j] = (int8_t)lrintf(v[j] / s);
            in->scale[t][g] = s;
            in->sums[t][g] = sum;
        }
}

/* ---------- row kernels ---------- */
static float row_fmlal(const unsigned char *row, unsigned bits, const input *in)
{
    const size_t stride = 4 + 8 * bits;
    float total = 0;
    for (unsigned g = 0; g < in->cols / G; ++g, row += stride) {
        uint16_t h[2];
        memcpy(h, row, 4);
        uint8x16_t c[4];
        decode_group(row + 4, bits, c);
        const float16_t *x = in->half[0] + g * G;
        float32x4_t a = vdupq_n_f32(0), b = a;
        for (unsigned i = 0; i < 4; ++i) {
            float16x8_t f0 = vcvtq_f16_u16(vmovl_u8(vget_low_u8(c[i]))), f1 = vcvtq_f16_u16(vmovl_high_u8(c[i]));
            float16x8_t x0 = vld1q_f16(x + 16 * i), x1 = vld1q_f16(x + 16 * i + 8);
            a = vfmlalq_low_f16(a, f0, x0); b = vfmlalq_high_f16(b, f0, x0);
            a = vfmlalq_low_f16(a, f1, x1); b = vfmlalq_high_f16(b, f1, x1);
        }
        total += half_to_float(h[1]) * vaddvq_f32(vaddq_f32(a, b)) + half_to_float(h[0]) * in->sums[0][g];
    }
    return total;
}

/* T tokens share each decoded group; T = 1 is the decode kernel. */
static inline __attribute__((always_inline)) void row_usdot(const unsigned char *row, unsigned bits,
                                                            const input *in, unsigned T, float *out)
{
    const size_t stride = 4 + 8 * bits;
    float32x4_t acc[MAXT];
    float offset[MAXT];
    for (unsigned t = 0; t < T; ++t) { acc[t] = vdupq_n_f32(0); offset[t] = 0; }
    for (unsigned g = 0; g < in->cols / G; ++g, row += stride) {
        uint16_t h[2];
        memcpy(h, row, 4);
        float lo = half_to_float(h[0]), scale = half_to_float(h[1]);
        uint8x16_t c[4];
        decode_group(row + 4, bits, c);
        for (unsigned t = 0; t < T; ++t) {
            const int8_t *x = in->q[t] + g * G;
            int32x4_t s = vusdotq_s32(vdupq_n_s32(0), c[0], vld1q_s8(x));
            s = vusdotq_s32(s, c[1], vld1q_s8(x + 16));
            s = vusdotq_s32(s, c[2], vld1q_s8(x + 32));
            s = vusdotq_s32(s, c[3], vld1q_s8(x + 48));
            acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(s), scale * in->scale[t][g]);
            offset[t] += lo * in->sums[t][g];
        }
    }
    for (unsigned t = 0; t < T; ++t) out[t] = vaddvq_f32(acc[t]) + offset[t];
}

static void rows_usdot(const matrix *m, const input *in, float *y, unsigned begin, unsigned end)
{
    float out[MAXT];
    for (unsigned i = begin; i < end; ++i) {
        const unsigned char *row = m->data + (size_t)i * m->stride;
        switch (in->tokens) {
        case 1: row_usdot(row, m->bits, in, 1, out); break;
        case 4: row_usdot(row, m->bits, in, 4, out); break;
        case 8: row_usdot(row, m->bits, in, 8, out); break;
        default: row_usdot(row, m->bits, in, 16, out); break;
        }
        for (unsigned t = 0; t < in->tokens; ++t) y[(size_t)t * m->rows + i] = out[t];
    }
}

/* ---------- A and B: dispatch_apply x8 per matrix, as in native.c ---------- */
static void multiply_dispatch(const matrix *m, const input *in, float *y, bool usdot)
{
    unsigned chunk = (m->rows + 7) / 8;
    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t task) {
        unsigned begin = (unsigned)task * chunk, end = begin + chunk < m->rows ? begin + chunk : m->rows;
        if (usdot) rows_usdot(m, in, y, begin, end);
        else for (unsigned i = begin; i < end; ++i) y[i] = row_fmlal(m->data + (size_t)i * m->stride, m->bits, in);
    });
}

/* ---------- C and P: persistent pool, one phase = matrices sharing an input ---------- */
typedef struct { unsigned count; const matrix *m[3]; float *y[3]; unsigned first[4]; const input *in; } phase;
static phase current;
static _Atomic unsigned next_chunk, finished, generation;
static unsigned workers;

static void run_phase(void)
{
    unsigned total = current.first[current.count], c;
    while ((c = atomic_fetch_add_explicit(&next_chunk, 1, memory_order_relaxed)) < total) {
        unsigned k = 0;
        while (c >= current.first[k + 1]) ++k;
        const matrix *m = current.m[k];
        unsigned begin = (c - current.first[k]) * CHUNK, end = begin + CHUNK < m->rows ? begin + CHUNK : m->rows;
        rows_usdot(m, current.in, current.y[k], begin, end);
    }
}

static void *worker(void *arg)
{
    (void)arg;
    unsigned seen = 0;
    for (;;) {
        unsigned g;
        while ((g = atomic_load_explicit(&generation, memory_order_acquire)) == seen) __asm__ volatile("yield");
        seen = g;
        run_phase();
        atomic_fetch_add_explicit(&finished, 1, memory_order_release);
    }
    return NULL;
}

static void start_pool(unsigned count)
{
    workers = count;
    for (unsigned i = 0; i < count; ++i) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
        pthread_t thread;
        pthread_create(&thread, &attr, worker, NULL);
        pthread_detach(thread);
    }
}

static void multiply_pool(unsigned count, const matrix **m, float **y, const input *in)
{
    current.count = count;
    current.in = in;
    current.first[0] = 0;
    for (unsigned k = 0; k < count; ++k) {
        current.m[k] = m[k];
        current.y[k] = y[k];
        current.first[k + 1] = current.first[k] + (m[k]->rows + CHUNK - 1) / CHUNK;
    }
    atomic_store_explicit(&next_chunk, 0, memory_order_relaxed);
    atomic_store_explicit(&finished, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&generation, 1, memory_order_release);
    run_phase();
    while (atomic_load_explicit(&finished, memory_order_acquire) < workers) __asm__ volatile("yield");
}

/* ---------- model ---------- */
static matrix *load_layout(const char *path, unsigned *count, size_t *bytes)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    matrix *m = calloc(256, sizeof(*m));
    *count = 0;
    *bytes = 0;
    while (fscanf(f, "%u %u %u", &m[*count].rows, &m[*count].cols, &m[*count].bits) == 3) {
        matrix *x = &m[(*count)++];
        x->stride = (size_t)(x->cols / G) * (4 + 8 * x->bits);
        size_t size = x->stride * x->rows;
        x->data = malloc(size);
        for (size_t i = 0; i < size; i += 8) { uint64_t r = next_random(); memcpy(x->data + i, &r, size - i < 8 ? size - i : 8); }
        for (unsigned r = 0; r < x->rows; ++r)
            for (unsigned g = 0; g < x->cols / G; ++g) {
                unsigned char *p = x->data + r * x->stride + g * (4 + 8 * x->bits);
                uint16_t h[2] = {float_to_half(-0.02f * (float)(next_random() % 100) / 100),
                                 float_to_half(0.001f + 0.004f * (float)(next_random() % 100) / 100)};
                memcpy(p, h, 4);
            }
        *bytes += size;
    }
    fclose(f);
    return m;
}

static double dequantized(const matrix *m, unsigned row, unsigned col)
{
    const unsigned char *p = m->data + (size_t)row * m->stride + (col / G) * (4 + 8 * m->bits);
    uint16_t h[2];
    memcpy(h, p, 4);
    uint8x16_t c[4];
    decode_group(p + 4, m->bits, c);
    uint8_t codes[64];
    for (unsigned i = 0; i < 4; ++i) vst1q_u8(codes + 16 * i, c[i]);
    return half_to_float(h[0]) + half_to_float(h[1]) * codes[col % G];
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: qbench LAYOUT [THREADS]\n"); return 1; }
    unsigned count;
    size_t bytes;
    matrix *m = load_layout(argv[1], &count, &bytes);
    unsigned threads = argc > 2 ? (unsigned)atoi(argv[2]) : 9;
    unsigned layers = (count - 1) / 7;
    printf("%u matrices, %u layers, %.2f MB of codes\n", count, layers, bytes / 1e6);
    float *x = malloc(sizeof(float) * MAXT * 4864), *y[3];
    for (unsigned i = 0; i < MAXT * 4864; ++i) x[i] = (float)((int)(next_random() % 2001) - 1000) / 1000.0f;
    for (unsigned k = 0; k < 3; ++k) y[k] = malloc(sizeof(float) * MAXT * 151936);
    input *in = malloc(sizeof(input));

    /* correctness: layer 0 gate and down against a double-precision reference */
    for (unsigned which = 4; which <= 6; which += 2) {
        const matrix *t = &m[which];
        prepare(in, x, t->cols, 1);
        double err_a = 0, err_b = 0, norm = 0;
        for (unsigned r = 0; r < t->rows; r += 7) {
            double ref = 0;
            for (unsigned j = 0; j < t->cols; ++j) ref += dequantized(t, r, j) * x[j];
            float b;
            row_usdot(t->data + r * t->stride, t->bits, in, 1, &b);
            float a = row_fmlal(t->data + r * t->stride, t->bits, in);
            err_a += (a - ref) * (a - ref); err_b += (b - ref) * (b - ref); norm += ref * ref;
        }
        printf("relative error %ux%u %u-bit: FMLAL %.2e  USDOT int8 %.2e\n", t->rows, t->cols, t->bits,
               sqrt(err_a / norm), sqrt(err_b / norm));
    }

    const int reps = 20;
    for (int variant = 0; variant < 2; ++variant) {
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {
            double start = now_ms();
            for (unsigned k = 0; k < count; ++k) {
                prepare(in, x, m[k].cols, 1);
                multiply_dispatch(&m[k], in, y[0], variant == 1);
            }
            double t = now_ms() - start;
            if (t < best) best = t;
        }
        printf("%s: %.3f ms/token  %.1f tok/s  %.1f GB/s\n", variant ? "B usdot+dispatch" : "A fmlal+dispatch",
               best, 1000 / best, bytes / best / 1e6);
    }

    start_pool(threads);
    for (unsigned T = 1; T <= MAXT; T = T == 1 ? 4 : T * 2) {
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {
            double start = now_ms();
            for (unsigned l = 0; l < layers; ++l) {
                const matrix *qkv[3] = {&m[7 * l], &m[7 * l + 1], &m[7 * l + 2]};
                const matrix *o[1] = {&m[7 * l + 3]}, *gu[2] = {&m[7 * l + 4], &m[7 * l + 5]}, *d[1] = {&m[7 * l + 6]};
                prepare(in, x, 896, T); multiply_pool(3, qkv, y, in);
                prepare(in, x, 896, T); multiply_pool(1, o, y, in);
                prepare(in, x, 896, T); multiply_pool(2, gu, y, in);
                prepare(in, x, 4864, T); multiply_pool(1, d, y, in);
            }
            const matrix *head[1] = {&m[count - 1]};
            prepare(in, x, m[count - 1].cols, T);
            multiply_pool(1, head, y, in);
            double t = now_ms() - start;
            if (t < best) best = t;
        }
        printf("%s T=%2u (%u+1 threads): %.3f ms per pass  %.1f tok/s  %.1f GB/s\n", T == 1 ? "C pool decode " : "P pool prefill",
               T, threads, best, T * 1000 / best, bytes / best / 1e6);
    }
    return 0;
}
