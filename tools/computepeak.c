/* Build: xcrun clang -O2 -mcpu=native computepeak.c -o computepeak -pthread
 * CPU compute ceiling, the counterpart of membw.c: computepeak [--seconds S] [--reps R] [--threads N] [--tiny]
 * Everything runs out of cache (a thread's weights are a few panels of at most ~512 KiB), so it measures compute, not
 * the DRAM bandwidth membw measures. GFLOP/s counts 2 per multiply-add of the useful work (tokens that are not
 * padding). Threads run at QOS_CLASS_USER_INTERACTIVE, as the runtime's pool does; each cell is the best of R runs of
 * S seconds, for 1..N threads (N = the logical cores, or --threads).
 *
 * NEON, in registers, 16 independent accumulators, the runtime's instruction forms:
 *   neon_usdot_i8   vusdotq_laneq_s32 (USDOT: the int8 matrix kernels, native.c quant_rows)
 *   neon_sdot_i8    vdotq_laneq_s32 (SDOT: table.c, attention scores)
 *   neon_fma_f16    vfmaq_f16
 *   neon_fma_f32    vfmaq_f32 (the BF16 products widen the weights and use this)
 * SME, if the Mac has SME2 and this was built for it: the loops of native.c sme_claim / sme_fused.c fused_span, one
 * streaming call per pass over P weight panels (32 rows each) x the spans of the columns x tiles of 32 tokens, 4 ZA
 * tiles, 4 MOPA per pair (s16) or quad (s8) of columns, then the vertical-slice stores of the sums. A tile is 32 tokens
 * wide whatever M is, so M = 16 pays for 32 and its GFLOP/s of useful work is half. Kinds:
 *   sme_s8   svmopa_za32_s8_m     (int8 operands, 4 columns per word: the narrow path, the fused expert kernels)
 *   sme_s16  svmopa_za32_s16_m    (int16 operands, 2 columns per word: the default of the panel path)
 *   sme_f32  svmopa_za32_f32_m    (FMOPA: attention and the BF16 products on SME; columns capped at 2048)
 * Shapes (rows x columns of the weights): gate_up 512 x 2048 and down 2048 x 512 (Qwen4's experts), dense 2048 x 8192;
 * M tokens per expert: 16, 32, 64, 512. Spans as the runtime cuts them: columns / 2048, rounded up to whole groups of 64.
 * Output: a table per kind, then greppable lines:
 *   COMPUTE kind=sme_s16 shape=gate_up m=64 threads=2 gflops=1312.4     (every cell)
 *   COMPUTE_SHAPE kind=sme_s16 shape=gate_up m=64 gflops=1850.1 threads=1   (the best thread count of each shape and M)
 *   COMPUTE_PEAK gflops=3410.2 kind=sme_s16 threads=1 shape=dense m=512     (the best cell of each kind)
 * --tiny: small shapes and 20 ms cells, a sanity check of the build and the output (about a second).
 * Other load on the Mac lowers every number; run it on a quiet machine.
 */
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

#if defined(__ARM_FEATURE_SME2) || defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#define HAVE_SME 1
#else
#define HAVE_SME 0
#endif

enum { MAX_THREADS = 64, QUANT_GROUP = 64, SME_WIDE = 2048, PANEL_BUDGET = 256 << 10, MAX_M = 512 };
enum kind { NEON_USDOT, NEON_SDOT, NEON_F16, NEON_F32, SME_S8, SME_S16, SME_F32, KINDS };
static const char *const kind_name[KINDS] = {"neon_usdot_i8", "neon_sdot_i8", "neon_fma_f16", "neon_fma_f32", "sme_s8",
                                             "sme_s16", "sme_f32"};

static double seconds = 0.2;
static int reps = 2;
static mach_timebase_info_data_t timebase;

static double now_s(void)
{
    return (double)mach_absolute_time() * timebase.numer / timebase.denom / 1e9;
}

static void die(const char *message)
{
    fprintf(stderr, "computepeak: %s\n", message);
    exit(1);
}

static uint64_t next_random(uint64_t *x)
{
    *x ^= *x << 13, *x ^= *x >> 7, *x ^= *x << 17;
    return *x;
}

static void fill(void *p, size_t bytes, uint64_t seed)
{
    uint64_t x = seed * 0x9E3779B97F4A7C15ull | 1;
    for (size_t i = 0; i < bytes / 8; ++i) ((uint64_t *)p)[i] = next_random(&x) & 0x0F0F0F0F0F0F0F0Full;  // small, so f16/f32 stay finite
}

static void *buffer(size_t bytes)
{
    void *p = aligned_alloc(128, (bytes + 127) / 128 * 128);
    if (!p) die("out of memory");
    return p;
}

/* ---- NEON: a burst is 4096 instructions per thread call, 16 chains ---- */

#define BURST 256 /* iterations of 16 instructions */

static float neon_burst(enum kind kind)
{
    static uint8_t data[64] = {3, 5, 7, 1, 2, 9, 4, 6, 8, 2, 1, 3, 5, 7, 9, 4, 1, 1, 2, 3, 5, 8, 13, 21, 4, 3, 2, 1, 6, 5, 4, 3,
                               9, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 7, 8, 7, 7, 7, 7, 1, 2, 3, 4, 4, 3, 2, 1, 5, 5, 5, 5};
    float sink = 0;
    switch (kind) {
    case NEON_USDOT: {
        int32x4_t acc[16];
        for (int i = 0; i < 16; ++i) acc[i] = vdupq_n_s32(i);
        const uint8x16_t u = vld1q_u8(data);
        const int8x16_t s = vreinterpretq_s8_u8(vld1q_u8(data + 16));
        for (int n = 0; n < BURST; ++n)
            for (int i = 0; i < 16; i += 4) {
                acc[i] = vusdotq_laneq_s32(acc[i], u, s, 0), acc[i + 1] = vusdotq_laneq_s32(acc[i + 1], u, s, 1);
                acc[i + 2] = vusdotq_laneq_s32(acc[i + 2], u, s, 2), acc[i + 3] = vusdotq_laneq_s32(acc[i + 3], u, s, 3);
            }
        for (int i = 0; i < 16; ++i) sink += (float)vaddvq_s32(acc[i]);
        break;
    }
    case NEON_SDOT: {
        int32x4_t acc[16];
        for (int i = 0; i < 16; ++i) acc[i] = vdupq_n_s32(i);
        const int8x16_t a = vreinterpretq_s8_u8(vld1q_u8(data)), b = vreinterpretq_s8_u8(vld1q_u8(data + 16));
        for (int n = 0; n < BURST; ++n)
            for (int i = 0; i < 16; i += 4) {
                acc[i] = vdotq_laneq_s32(acc[i], a, b, 0), acc[i + 1] = vdotq_laneq_s32(acc[i + 1], a, b, 1);
                acc[i + 2] = vdotq_laneq_s32(acc[i + 2], a, b, 2), acc[i + 3] = vdotq_laneq_s32(acc[i + 3], a, b, 3);
            }
        for (int i = 0; i < 16; ++i) sink += (float)vaddvq_s32(acc[i]);
        break;
    }
    case NEON_F16: {
        float16x8_t acc[16];
        for (int i = 0; i < 16; ++i) acc[i] = vdupq_n_f16((float16_t)0);
        const float16x8_t a = vcvtq_f16_s16(vmovl_s8(vld1_s8((const int8_t *)data))), b = vdupq_n_f16((float16_t)0.0001f);
        for (int n = 0; n < BURST; ++n)
            for (int i = 0; i < 16; ++i) acc[i] = vfmaq_f16(acc[i], a, b);
        for (int i = 0; i < 16; ++i) sink += (float)vgetq_lane_f16(acc[i], 0);
        break;
    }
    default: {
        float32x4_t acc[16];
        for (int i = 0; i < 16; ++i) acc[i] = vdupq_n_f32(0);
        const float32x4_t a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8((const int8_t *)data))))), b = vdupq_n_f32(0.0001f);
        for (int n = 0; n < BURST; ++n)
            for (int i = 0; i < 16; ++i) acc[i] = vfmaq_f32(acc[i], a, b);
        for (int i = 0; i < 16; ++i) sink += vaddvq_f32(acc[i]);
        break;
    }
    }
    return sink;
}

static double neon_flops_per_burst(enum kind kind)
{
    const double instructions = 16.0 * BURST;
    switch (kind) {
    case NEON_USDOT:
    case NEON_SDOT: return instructions * 16 * 2;  /* 4 lanes x 4 products */
    case NEON_F16: return instructions * 8 * 2;
    default: return instructions * 4 * 2;
    }
}

/* ---- SME: one streaming call per pass ---- */

#if HAVE_SME
/* Columns come in words of `per` columns: q = columns / per word-columns; a weight panel is q x 32 words (32 rows), a
 * token tile q x 32 words (32 tokens), as sme_claim and fused_span read them. sums: M padded to 32 rows of 32 int32. */
__arm_locally_streaming __arm_new("za") static void sme_int_pass(const uint32_t *w, const uint32_t *x, unsigned q, unsigned tiles,
                                                                 unsigned m, unsigned panels, unsigned spans, bool narrow,
                                                                 int32_t (*sums)[32])
{
    const svbool_t bytes = svptrue_b8(), halves = svptrue_b16(), words = svptrue_b32();
    const unsigned width = q / spans;
    for (unsigned p = 0; p < panels; ++p) {
        const uint32_t *panel = w + (size_t)p * q * 32;
        for (unsigned s = 0; s < spans; ++s)
            for (unsigned tile = 0; tile < tiles; ++tile) {
                const uint32_t(*xt)[32] = (const uint32_t(*)[32])(x + (size_t)tile * q * 32);
                svzero_za();
                if (narrow)
                    for (unsigned k = s * width; k < (s + 1) * width; ++k) {
                        const uint32_t *v = panel + 32 * k;
                        svint8_t w0 = svreinterpret_s8_u32(svld1_u32(words, v)), w1 = svreinterpret_s8_u32(svld1_u32(words, v + 16));
                        svint8_t x0 = svreinterpret_s8_u32(svld1_u32(words, xt[k])), x1 = svreinterpret_s8_u32(svld1_u32(words, xt[k] + 16));
                        svmopa_za32_s8_m(0, bytes, bytes, w0, x0);
                        svmopa_za32_s8_m(1, bytes, bytes, w1, x0);
                        svmopa_za32_s8_m(2, bytes, bytes, w0, x1);
                        svmopa_za32_s8_m(3, bytes, bytes, w1, x1);
                    }
                else
                    for (unsigned k = s * width; k < (s + 1) * width; ++k) {
                        const uint32_t *v = panel + 32 * k;
                        svint16_t w0 = svreinterpret_s16_u32(svld1_u32(words, v)), w1 = svreinterpret_s16_u32(svld1_u32(words, v + 16));
                        svint16_t x0 = svreinterpret_s16_u32(svld1_u32(words, xt[k])), x1 = svreinterpret_s16_u32(svld1_u32(words, xt[k] + 16));
                        svmopa_za32_s16_m(0, halves, halves, w0, x0);
                        svmopa_za32_s16_m(1, halves, halves, w1, x0);
                        svmopa_za32_s16_m(2, halves, halves, w0, x1);
                        svmopa_za32_s16_m(3, halves, halves, w1, x1);
                    }
                const unsigned left = m - 32 * tile < 32 ? m - 32 * tile : 32;
                for (unsigned j = 0; j < 16 && j < left; ++j) {
                    svst1_ver_za32(0, j, words, sums[32 * tile + j]);
                    svst1_ver_za32(1, j, words, sums[32 * tile + j] + 16);
                }
                for (unsigned j = 0; j < 16 && 16 + j < left; ++j) {
                    svst1_ver_za32(2, j, words, sums[32 * tile + 16 + j]);
                    svst1_ver_za32(3, j, words, sums[32 * tile + 16 + j] + 16);
                }
            }
    }
}

/* FMOPA in FP32 as bf16.c sme_outer and attention.c do: one column (k) per step, 32 rows x 32 tokens in 4 tiles. */
__arm_locally_streaming __arm_new("za") static void sme_f32_pass(const float *w, const float *x, unsigned k, unsigned tiles,
                                                                 unsigned m, unsigned panels, float (*sums)[32])
{
    const svbool_t all = svptrue_b32();
    for (unsigned p = 0; p < panels; ++p) {
        const float *panel = w + (size_t)p * k * 32;
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const float *xt = x + (size_t)tile * k * 32;
            svzero_za();
            for (unsigned i = 0; i < k; ++i) {
                svfloat32_t k0 = svld1_f32(all, panel + 32 * i), k1 = svld1_f32(all, panel + 32 * i + 16);
                svfloat32_t q0 = svld1_f32(all, xt + 32 * i), q1 = svld1_f32(all, xt + 32 * i + 16);
                svmopa_za32_f32_m(0, all, all, k0, q0);
                svmopa_za32_f32_m(1, all, all, k1, q0);
                svmopa_za32_f32_m(2, all, all, k0, q1);
                svmopa_za32_f32_m(3, all, all, k1, q1);
            }
            const unsigned left = m - 32 * tile < 32 ? m - 32 * tile : 32;
            for (unsigned j = 0; j < 16 && j < left; ++j) {
                svst1_ver_za32(0, j, all, (int32_t *)sums[32 * tile + j]);
                svst1_ver_za32(1, j, all, (int32_t *)sums[32 * tile + j] + 16);
            }
            for (unsigned j = 0; j < 16 && 16 + j < left; ++j) {
                svst1_ver_za32(2, j, all, (int32_t *)sums[32 * tile + 16 + j]);
                svst1_ver_za32(3, j, all, (int32_t *)sums[32 * tile + 16 + j] + 16);
            }
        }
    }
}
#endif

/* A case: the shared inputs and what a thread needs to run a pass. */
struct shape {
    const char *name;
    unsigned rows, cols;
};
struct job {
    enum kind kind;
    unsigned m, tiles, q, spans, panels;
    const void *x;
    const void *w;
    double flops;
};

static unsigned spans_of(unsigned cols)
{
    unsigned spans = (cols + SME_WIDE - 1) / SME_WIDE;
    while (cols % (spans * QUANT_GROUP)) ++spans;
    return spans;
}

struct worker {
    pthread_t thread;
    const struct job *job;
    uint64_t passes;
    double elapsed;
    float sink;
};
static _Atomic int ready, go, stop;

static void *run(void *arg)
{
    struct worker *w = arg;
    const struct job *job = w->job;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    void *own = NULL, *sums = NULL;
    if (job->kind >= SME_S8) {
        const size_t panel_bytes = (size_t)job->q * 32 * 1 * job->panels;
        own = buffer(panel_bytes);  /* this thread's panels: its own copy, so no two threads share a written line */
        memcpy(own, job->w, panel_bytes);
        sums = buffer((size_t)(job->tiles * 32) * 32 * 4);
        memset(sums, 0, (size_t)(job->tiles * 32) * 32 * 4);
    }
    uint64_t passes = 0;
    float sink = 0;
    atomic_fetch_add(&ready, 1);
    while (!atomic_load_explicit(&go, memory_order_acquire)) __asm__ volatile("yield");
    const double start = now_s();
    while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
        if (job->kind < SME_S8) sink += neon_burst(job->kind);
#if HAVE_SME
        else if (job->kind == SME_F32)
            sme_f32_pass(own, job->x, job->q, job->tiles, job->m, job->panels, sums);
        else
            sme_int_pass(own, job->x, job->q, job->tiles, job->m, job->panels, job->spans, job->kind == SME_S8, sums);
#endif
        ++passes;
    }
    w->elapsed = now_s() - start, w->passes = passes;
    if (sums) sink += (float)((int32_t *)sums)[0];
    w->sink = sink;
    free(own), free(sums);
    return NULL;
}

/* GFLOP/s of `threads` threads running the job for `seconds`. */
static double measure(const struct job *job, int threads, float *sink)
{
    struct worker w[MAX_THREADS] = {0};
    atomic_store(&ready, 0), atomic_store(&go, 0), atomic_store(&stop, 0);
    for (int i = 0; i < threads; ++i) {
        w[i].job = job;
        if (pthread_create(&w[i].thread, NULL, run, &w[i])) die("cannot start a thread");
    }
    while (atomic_load(&ready) < threads) usleep(100);
    atomic_store_explicit(&go, 1, memory_order_release);
    usleep((useconds_t)(seconds * 1e6));
    atomic_store(&stop, 1);
    double flops = 0, longest = 0;
    for (int i = 0; i < threads; ++i) {
        pthread_join(w[i].thread, NULL);
        flops += (double)w[i].passes * job->flops, *sink += w[i].sink;
        if (w[i].elapsed > longest) longest = w[i].elapsed;
    }
    return longest > 0 ? flops / longest / 1e9 : 0;
}

static double best_of(const struct job *job, int threads, float *sink)
{
    double best = 0;
    for (int r = 0; r < reps; ++r) {
        const double g = measure(job, threads, sink);
        if (g > best) best = g;
    }
    return best;
}

static int cpu_count(void)
{
    int n = 0;
    size_t size = sizeof(n);
    if (sysctlbyname("hw.logicalcpu_max", &n, &size, NULL, 0) || n < 1) n = 1;
    return n < MAX_THREADS ? n : MAX_THREADS;
}

static bool sme_available(void)
{
#if HAVE_SME
    int v = 0;
    size_t size = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &size, NULL, 0) || !v) return false;
    return svcntsw() == 16;  /* the runtime's tiles are 16 words wide: a 512-bit streaming vector */
#else
    return false;
#endif
}

/* Every cell, kept to be printed after the tables: the greppable lines are not interleaved with them. */
struct cell {
    enum kind kind;
    const char *shape;
    unsigned m;
    int threads;
    double gflops;
    bool best;  /* COMPUTE_SHAPE: the best thread count of the shape and M */
};
static struct cell *cells;
static size_t cell_count, cell_capacity;

static void note(enum kind kind, const char *shape, unsigned m, int threads, double gflops, bool best)
{
    if (cell_count == cell_capacity) {
        cell_capacity = cell_capacity ? 2 * cell_capacity : 256;
        cells = realloc(cells, cell_capacity * sizeof(*cells));
        if (!cells) die("out of memory");
    }
    cells[cell_count++] = (struct cell){kind, shape, m, threads, gflops, best};
}

struct peak {
    double gflops;
    int threads;
    const char *shape;
    unsigned m;
    bool seen;
};

int main(int argc, char **argv)
{
    int max_threads = cpu_count();
    bool tiny = false;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--tiny")) tiny = true, seconds = 0.02, reps = 1;
        else if (!v) die("usage: computepeak [--seconds S] [--reps R] [--threads N] [--tiny]");
        else if (!strcmp(a, "--seconds")) seconds = atof(v), ++i;
        else if (!strcmp(a, "--reps")) reps = atoi(v), ++i;
        else if (!strcmp(a, "--threads")) max_threads = atoi(v), ++i;
        else die("usage: computepeak [--seconds S] [--reps R] [--threads N] [--tiny]");
    }
    if (max_threads < 1 || max_threads > MAX_THREADS || reps < 1 || seconds <= 0) die("invalid option");
    if (tiny && max_threads > 2) max_threads = 2;
    mach_timebase_info(&timebase);
    const bool sme = sme_available();
    static const struct shape big[] = {{"gate_up", 512, 2048}, {"down", 2048, 512}, {"dense", 2048, 8192}};
    static const struct shape small[] = {{"gate_up", 64, 256}, {"down", 256, 64}, {"dense", 128, 512}};
    const struct shape *shapes = tiny ? small : big;
    static const unsigned ms_big[] = {16, 32, 64, 512}, ms_small[] = {16, 32};
    const unsigned *ms = tiny ? ms_small : ms_big, nm = tiny ? 2 : 4;
    printf("computepeak: up to %d threads, %.2f s x %d reps per cell (best of the reps), SME %s%s\n", max_threads, seconds, reps,
           sme ? "yes" : "no", tiny ? ", tiny shapes" : "");
    struct peak peak[KINDS] = {0};
    float sink = 0;
    printf("\n%-14s", "kind \\ threads");
    for (int t = 1; t <= max_threads; ++t) printf(" %8d", t);
    printf("   (GFLOP/s)\n");
    for (enum kind kind = NEON_USDOT; kind <= NEON_F32; ++kind) {
        const struct job job = {.kind = kind, .flops = neon_flops_per_burst(kind)};
        printf("%-14s", kind_name[kind]);
        for (int t = 1; t <= max_threads; ++t) {
            const double g = best_of(&job, t, &sink);
            printf(" %8.0f", g), fflush(stdout);
            note(kind, "registers", 0, t, g, false);
            if (g > peak[kind].gflops) peak[kind] = (struct peak){g, t, "registers", 0, true};
        }
        printf("\n");
    }
    if (sme)
        for (enum kind kind = SME_S8; kind <= SME_F32; ++kind) {
            printf("\n%s: rows x columns, M tokens\n%-22s", kind_name[kind], "shape M \\ threads");
            for (int t = 1; t <= max_threads; ++t) printf(" %8d", t);
            printf("\n");
            for (unsigned s = 0; s < 3; ++s)
                for (unsigned mi = 0; mi < nm; ++mi) {
                    const unsigned rows = shapes[s].rows, cols = kind == SME_F32 && shapes[s].cols > 2048 ? 2048 : shapes[s].cols;
                    const unsigned m = ms[mi], tiles = (m + 31) / 32;
                    const unsigned per = kind == SME_S8 ? 4 : kind == SME_S16 ? 2 : 1, q = cols / per;
                    const size_t panel_bytes = (size_t)q * 32 * 4;
                    unsigned panels = (unsigned)(PANEL_BUDGET / panel_bytes);
                    if (panels < 1) panels = 1;
                    if (panels > rows / 32) panels = rows / 32;
                    struct job job = {.kind = kind, .m = m, .tiles = tiles, .q = q, .panels = panels,
                                      .spans = kind == SME_F32 ? 1 : spans_of(cols), .flops = 2.0 * 32 * panels * cols * m};
                    job.w = buffer(panel_bytes * panels), job.x = buffer(panel_bytes * tiles);
                    fill((void *)job.w, panel_bytes * panels, 11 + s), fill((void *)job.x, panel_bytes * tiles, 7 + mi);
                    char label[48];
                    snprintf(label, sizeof(label), "%s %ux%u M=%u", shapes[s].name, rows, cols, m);
                    printf("%-22s", label);
                    double best = 0;
                    int best_t = 0;
                    for (int t = 1; t <= max_threads; ++t) {
                        const double g = best_of(&job, t, &sink);
                        printf(" %8.0f", g), fflush(stdout);
                        note(kind, shapes[s].name, m, t, g, false);
                        if (g > best) best = g, best_t = t;
                    }
                    printf("\n");
                    note(kind, shapes[s].name, m, best_t, best, true);
                    if (best > peak[kind].gflops) peak[kind] = (struct peak){best, best_t, shapes[s].name, m, true};
                    free((void *)job.w), free((void *)job.x);
                }
        }
    else printf("\nno SME2 on this Mac (or not built for it): the SME kinds are skipped\n");
    printf("\n");
    for (size_t i = 0; i < cell_count; ++i) {
        const struct cell *c = cells + i;
        if (c->best) printf("COMPUTE_SHAPE kind=%s shape=%s m=%u gflops=%.2f threads=%d\n", kind_name[c->kind], c->shape, c->m, c->gflops, c->threads);
        else printf("COMPUTE kind=%s shape=%s m=%u threads=%d gflops=%.2f\n", kind_name[c->kind], c->shape, c->m, c->threads, c->gflops);
    }
    for (enum kind kind = NEON_USDOT; kind < KINDS; ++kind)
        if (peak[kind].seen)
            printf("COMPUTE_PEAK gflops=%.2f kind=%s threads=%d shape=%s m=%u\n", peak[kind].gflops, kind_name[kind], peak[kind].threads,
                   peak[kind].shape, peak[kind].m);
    printf("sink %g\n", sink);
    return 0;
}
