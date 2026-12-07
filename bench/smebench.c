/* SME on Apple M4: peak outer-product throughput, per thread count.
 * Build: xcrun clang -O3 -mcpu=apple-m4 smebench.c -o smebench
 * Usage: smebench KIND THREADS SECONDS   KIND = f32 | f16 | i8 | sve (streaming FMLA, no ZA)
 *        | luti4 (SMOPA on int8 operands expanded from 4-bit codes by LUTI4) | luti4mopa (same loop, int8 operands
 *          loaded directly: the reference for luti4) | tbl16 (same loop, int8 operands looked up per row: 16 rows x 16
 *          entries in 4 Z registers, index code + 16 x row, the bit-exact route for per-(row, group) affine codes)
 * Each thread keeps 4 independent ZA tiles busy from registers (no memory traffic) and the report is
 * the sum over threads, so it shows whether the cores of a cluster share one SME unit. */
#include <arm_sme.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *kind;
static double seconds;
static _Atomic unsigned long long total;

// LUTI4 as in a GEMM: per step, one 64-byte vector of 4-bit codes from memory (128 weights) becomes two int8
// operands (segments 0 and 1) for 4 SMOPA with two activation vectors; mopa = 0 loads the two int8 operands
// directly instead (the current path). Reported as int8 ops; codes stream through a 64 KB buffer (L1).
static uint8_t codes[1 << 16], acts[1 << 16];
__arm_new("za", "zt0") __arm_locally_streaming static unsigned long long lookups(unsigned long long n, int lut)
{
    static uint8_t rows[256];
    const svuint8_t t0 = svld1_u8(svptrue_b8(), rows), t1 = svld1_u8(svptrue_b8(), rows + 64);
    const svuint8_t t2 = svld1_u8(svptrue_b8(), rows + 128), t3 = svld1_u8(svptrue_b8(), rows + 192);
    const svuint8_t row = svlsl_n_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), svindex_u8(0, 1), 2), 4);
    static const uint8_t table[64] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    svldr_zt(0, table);
    svbool_t p = svptrue_b8();
    const unsigned mask = sizeof(codes) - 128;
    for (unsigned long long k = 0; k < n; ++k) {
        const unsigned at = (unsigned)(k * 128) & mask;
        svint8_t w0, w1;
        if (lut == 1) {
            svuint8_t c = svld1_u8(p, codes + (at & (mask >> 1)));
            w0 = svreinterpret_s8_u8(svluti4_lane_zt_u8(0, c, 0));
            w1 = svreinterpret_s8_u8(svluti4_lane_zt_u8(0, c, 1));
        } else if (lut == 2) {  // out-of-range TBL indices give 0, so the 4 tables OR together
            svuint8_t c = svld1_u8(p, codes + (at & (mask >> 1)));
#define TBL16(i) svorr_u8_x(p, svorr_u8_x(p, svtbl_u8(t0, i), svtbl_u8(t1, svsub_n_u8_x(p, i, 64))), \
                            svorr_u8_x(p, svtbl_u8(t2, svsub_n_u8_x(p, i, 128)), svtbl_u8(t3, svsub_n_u8_x(p, i, 192))))
            svuint8_t i0 = svadd_u8_x(p, svluti4_lane_zt_u8(0, c, 0), row), i1 = svadd_u8_x(p, svluti4_lane_zt_u8(0, c, 1), row);
            svuint8_t v0 = TBL16(i0), v1 = TBL16(i1);
#undef TBL16
            w0 = svreinterpret_s8_u8(v0), w1 = svreinterpret_s8_u8(v1);
        } else {
            w0 = svld1_s8(p, (const int8_t *)codes + at);
            w1 = svld1_s8(p, (const int8_t *)codes + at + 64);
        }
        svint8_t x0 = svld1_s8(p, (const int8_t *)acts + at), x1 = svld1_s8(p, (const int8_t *)acts + at + 64);
        svmopa_za32_s8_m(0, p, p, w0, x0); svmopa_za32_s8_m(1, p, p, w1, x0);
        svmopa_za32_s8_m(2, p, p, w0, x1); svmopa_za32_s8_m(3, p, p, w1, x1);
    }
    return n * 4 * 2 * 4 * svcntw() * svcntw();
}

__arm_new("za") __arm_locally_streaming static unsigned long long burst(unsigned long long n)
{
    svbool_t p = svptrue_b8();
    unsigned long long ops = 0;
    if (!strcmp(kind, "f32")) {
        svfloat32_t a = svdup_f32(1), b = svdup_f32(0.5f);
        for (unsigned long long i = 0; i < n; ++i) {
            svmopa_za32_f32_m(0, p, p, a, b); svmopa_za32_f32_m(1, p, p, b, a);
            svmopa_za32_f32_m(2, p, p, a, a); svmopa_za32_f32_m(3, p, p, b, b);
        }
        ops = n * 4 * 2 * svcntw() * svcntw();
    } else if (!strcmp(kind, "f16")) {  // widening: 2 products per ZA element
        svfloat16_t a = svdup_f16(1), b = svdup_f16(0.5f);
        for (unsigned long long i = 0; i < n; ++i) {
            svmopa_za32_f16_m(0, p, p, a, b); svmopa_za32_f16_m(1, p, p, b, a);
            svmopa_za32_f16_m(2, p, p, a, a); svmopa_za32_f16_m(3, p, p, b, b);
        }
        ops = n * 4 * 2 * 2 * svcntw() * svcntw();
    } else if (!strcmp(kind, "i8")) {  // 4 products per ZA element
        svint8_t a = svdup_s8(1), b = svdup_s8(2);
        for (unsigned long long i = 0; i < n; ++i) {
            svmopa_za32_s8_m(0, p, p, a, b); svmopa_za32_s8_m(1, p, p, b, a);
            svmopa_za32_s8_m(2, p, p, a, a); svmopa_za32_s8_m(3, p, p, b, b);
        }
        ops = n * 4 * 2 * 4 * svcntw() * svcntw();
    } else {  // streaming SVE FMLA on Z registers, 8 independent chains
        svfloat32_t a = svdup_f32(1.0001f), b = svdup_f32(0.9999f);
        svfloat32_t c0 = svdup_f32(0), c1 = svdup_f32(1), c2 = svdup_f32(2), c3 = svdup_f32(3);
        svfloat32_t c4 = svdup_f32(4), c5 = svdup_f32(5), c6 = svdup_f32(6), c7 = svdup_f32(7);
        for (unsigned long long i = 0; i < n; ++i) {
            c0 = svmla_f32_x(p, c0, a, b); c1 = svmla_f32_x(p, c1, a, b); c2 = svmla_f32_x(p, c2, a, b);
            c3 = svmla_f32_x(p, c3, a, b); c4 = svmla_f32_x(p, c4, a, b); c5 = svmla_f32_x(p, c5, a, b);
            c6 = svmla_f32_x(p, c6, a, b); c7 = svmla_f32_x(p, c7, a, b);
        }
        float s = svaddv_f32(p, svadd_f32_x(p, svadd_f32_x(p, svadd_f32_x(p, c0, c1), svadd_f32_x(p, c2, c3)),
                                            svadd_f32_x(p, svadd_f32_x(p, c4, c5), svadd_f32_x(p, c6, c7))));
        if (s == 12345) puts("");
        ops = n * 8 * 2 * svcntw();
    }
    return ops;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void *worker(void *unused)
{
    (void)unused;
    unsigned long long ops = 0;
    double end = now() + seconds;
    int lut = !strncmp(kind, "luti4", 5) || !strcmp(kind, "tbl16");
    while (now() < end) ops += lut ? lookups(1 << 16, !strcmp(kind, "luti4") ? 1 : !strcmp(kind, "tbl16") ? 2 : 0) : burst(1 << 16);
    atomic_fetch_add(&total, ops);
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc != 4) { fprintf(stderr, "usage: smebench f32|f16|i8|sve|luti4|luti4mopa|tbl16 THREADS SECONDS\n"); return 2; }
    kind = argv[1];
    int threads = atoi(argv[2]);
    seconds = atof(argv[3]);
    pthread_t t[64];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    double start = now();
    for (int i = 0; i < threads; ++i) pthread_create(t + i, &attr, worker, NULL);
    for (int i = 0; i < threads; ++i) pthread_join(t[i], NULL);
    double elapsed = now() - start;
    printf("%-4s threads %2d  %8.0f GOPS\n", kind, threads, total / elapsed / 1e9);
    return 0;
}
