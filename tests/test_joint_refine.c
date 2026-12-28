// MODELC_JOINT_REFINE: off, the bytes are GPTQ's and the repair's; on, no row's output error rises, the payload keeps its
// layout and gives its values back bit for bit, and the result does not depend on the threads.
// Usage: test_joint_refine                             the checks, on synthetic correlated inputs
//        test_joint_refine --digest                    SHA-256 of default payloads, to compare two builds of quant.c
//        test_joint_refine --bench                     error and time per width and number of rounds, synthetic
//        test_joint_refine --bench MODEL CORPORA L,..  the same on the matrices of these layers of a dense or MoE
//                                                      (attention only) model, calibration and held-out inputs
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/common/util.h"
#include "../src/compile.h"
#include "../src/quant/quant.h"
#include "../src/reference/reference.h"

// splitmix64, not rand(): something else in the process draws from rand(), and the problems changed from run to run.
static double uniform(void)
{
    static uint64_t state;
    uint64_t z = (state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return (double)((z ^ (z >> 31)) >> 11) * 0x1p-53;
}

static double gaussian(void)
{
    const double radius = sqrt(-2 * log(1 - uniform()));
    return radius * cos(2 * M_PI * uniform());
}

static void set_rounds(unsigned rounds)
{
    const char text[2] = {(char)('0' + rounds), 0};
    assert(!setenv("MODELC_JOINT_REFINE", text, 1));
}

// A matrix and the second moments of its inputs: calibration (h) and held-out.
struct problem { size_t rows, n; float *w; double *h, *held; };

// Inputs mixed from a decaying spectrum around a mean, one of them always zero: samples for h, as many again held out.
static struct problem synthetic(size_t rows, size_t n, size_t samples)
{
    struct problem p = {rows, n, checked_malloc(rows * n * sizeof(float)), NULL, NULL};
    float *mix = checked_malloc(n * n * sizeof(float)), *z = checked_malloc(2 * samples * n * sizeof(float));
    float *x = checked_malloc(2 * samples * n * sizeof(float));
    for (size_t i = 0; i < n * n; ++i) mix[i] = (float)(gaussian() / sqrt(n));
    for (size_t s = 0; s < 2 * samples; ++s)
        for (size_t i = 0; i < n; ++i) z[s * n + i] = (float)((gaussian() + (i < 2)) * pow(1 + (double)i, -0.6));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)(2 * samples), (int)n, (int)n, 1, z, (int)n, mix, (int)n, 0, x, (int)n);
    for (size_t s = 0; s < 2 * samples; ++s) x[s * n + 3] = 0;
    for (size_t i = 0; i < rows * n; ++i) p.w[i] = (float)(0.02 * gaussian());
    p.h = second_moment(x, samples, n), p.held = second_moment(x + samples * n, samples, n);
    free(mix), free(z), free(x);
    return p;
}

static void problem_free(struct problem *p) { free(p->w), free(p->h), free(p->held); }

static struct prepared prepare(const double *h, size_t n, const struct rotation *rotation)
{
    struct prepared p;
    double *work = checked_malloc(n * n * sizeof(double));
    memcpy(work, h, n * n * sizeof(double));
    quant_prepare(work, n, rotation, &p);
    free(work);
    return p;
}

// Per row (w - v) h (w - v)^T in double; v the exact code x scale + offset the runtime multiplies (packed), or 0 (NULL).
// w and h rotated. Returns the sum.
static double row_errors(const float *w, const uint8_t *packed, size_t rows, size_t n, unsigned bits, const double *h, double *errors)
{
    const size_t G = n / QUANT_GROUP;
    uint8_t *codes = checked_malloc(rows * n);
    float *units = checked_malloc(rows * sizeof(float)), *offsets = checked_malloc(rows * G * sizeof(float));
    float *scales = checked_malloc(rows * G * sizeof(float));
    double *e = checked_malloc(rows * n * sizeof(double)), *eh = checked_malloc(rows * n * sizeof(double)), total = 0;
    if (packed) unpack_headers(packed, rows, n, bits, codes, units, offsets, scales);
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < n; ++i) {
            const size_t g = r * G + i / QUANT_GROUP;
            if (packed) assert(codes[r * n + i] <= (bits == WIDTH_TERNARY ? 2 : (1u << bits) - 1));
            e[r * n + i] = w[r * n + i] - (packed ? (double)codes[r * n + i] * scales[g] + offsets[g] : 0);
        }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows, (int)n, (int)n, 1, e, (int)n, h, (int)n, 0, eh, (int)n);
    for (size_t r = 0; r < rows; ++r) {
        double f = 0;
        for (size_t i = 0; i < n; ++i) f += e[r * n + i] * eh[r * n + i];
        total += f;
        if (errors) errors[r] = f;
    }
    free(codes), free(units), free(offsets), free(scales), free(e), free(eh);
    return total;
}

static double quantize_ms(const struct problem *q, const struct prepared *p, unsigned bits, float *values, uint8_t *packed)
{
    const size_t bytes = q->rows * q->n * sizeof(float);
    float *work = checked_malloc(bytes);
    memcpy(work, q->w, bytes);
    const double start = seconds();
    quantize_prepared(work, q->rows, p, bits, values, packed);
    const double ms = (seconds() - start) * 1e3;
    free(work);
    return ms;
}

static void check_problem(const char *name, struct problem q, const double *h)
{
    static const unsigned widths[] = {WIDTH_TERNARY, 2, 3, 4, 5, 6, 8};
    const size_t rows = q.rows, n = q.n, bytes = rows * n * sizeof(float);
    struct rotation rotation = rotation_make(n);
    const struct prepared p = prepare(h, n, &rotation);
    float *w = checked_malloc(bytes), *values = checked_malloc(bytes), *back = checked_malloc(bytes);
    double *hr = checked_malloc(n * n * sizeof(double)), *before = checked_malloc(2 * rows * sizeof(double)), *after = before + rows;
    memcpy(w, q.w, bytes), memcpy(hr, h, n * n * sizeof(double));
    rotate_rows(&rotation, w, rows), rotate_hessian(&rotation, hr);
    for (size_t k = 0; k < sizeof(widths) / sizeof(*widths); ++k) {
        const unsigned bits = widths[k];
        const size_t size = pack_bytes(rows, n, bits);
        uint8_t *base = checked_malloc(size), *joint = checked_malloc(size), *again = checked_malloc(size);
        assert(!unsetenv("MODELC_JOINT_REFINE"));
        quantize_ms(&q, &p, bits, values, base);
        set_rounds(0);
        quantize_ms(&q, &p, bits, values, again);
        assert(!memcmp(base, again, size));
        for (unsigned rounds = 1; rounds <= 3; ++rounds) {
            set_rounds(rounds);
            quantize_ms(&q, &p, bits, values, joint);
            unpack_matrix(joint, rows, n, bits, &rotation, back);
            assert(!memcmp(values, back, bytes));
            if (bits > 4) {
                assert(!memcmp(base, joint, size));
                continue;
            }
            serial_apply = true;
            quantize_ms(&q, &p, bits, values, again);
            serial_apply = false;
            assert(!memcmp(joint, again, size));
            const double e0 = row_errors(w, base, rows, n, bits, hr, before), e1 = row_errors(w, joint, rows, n, bits, hr, after);
            for (size_t r = 0; r < rows; ++r) assert(after[r] <= before[r]);
            assert(e1 < e0);
            printf("test_joint_refine: %s, %u bits, %u rounds: %.4f of the error\n", name, bits, rounds, sqrt(e1 / e0));
        }
        free(base), free(joint), free(again);
    }
    struct prepared done = p;
    quant_prepared_free(&done), rotation_free(&rotation);
    free(w), free(values), free(back), free(hr), free(before);
}

// The variant versions the saved sensitivity tables and layer caches: off it is unchanged, and no two settings share one.
static void check_variants(void)
{
    char seen[40][64];
    unsigned count = 0;
    for (unsigned setting = 0; setting < 4; ++setting)
        for (unsigned rounds = 0; rounds < 10; ++rounds, ++count) {
            const bool tiled = setting & 1, compensated = setting & 2;
            assert(!setenv("MODELC_TILED_CHOLESKY", tiled ? "1" : "0", 1));
            assert(!setenv("MODELC_COMPENSATE", compensated ? "1" : "0", 1));
            set_rounds(rounds);
            const char *name = quant_factor_variant();
            if (!rounds && !compensated) assert(tiled ? !strcmp(name, "tile-cholesky-256-v1") : !name);
            snprintf(seen[count], sizeof(*seen), "%s", name ? name : "");
            for (unsigned i = 0; i < count; ++i) assert(strcmp(seen[i], seen[count]));
        }
    assert(!unsetenv("MODELC_TILED_CHOLESKY") && !unsetenv("MODELC_COMPENSATE"));
    set_rounds(0);
    const size_t off = quantize_prepared_bytes(64, 256);
    set_rounds(1);
    assert(quantize_prepared_bytes(64, 256) > off);
}

static void digest(void)
{
    struct problem q = synthetic(132, 640, 1280);
    struct rotation rotation = rotation_make(q.n);
    struct prepared p = prepare(q.h, q.n, &rotation);
    float *values = checked_malloc(q.rows * q.n * sizeof(float));
    for (unsigned bits = 1; bits <= 8; ++bits) {
        if (bits == 7) continue;
        const size_t size = pack_bytes(q.rows, q.n, bits);
        uint8_t *packed = checked_malloc(size);
        char hex[2][65];
        quantize_ms(&q, &p, bits, values, packed);
        sha256_bytes(packed, size, hex[0]), sha256_bytes((const uint8_t *)values, q.rows * q.n * sizeof(float), hex[1]);
        printf("%u bits: payload %s values %s\n", bits, hex[0], hex[1]);
        free(packed);
    }
    free(values), quant_prepared_free(&p), rotation_free(&rotation), problem_free(&q);
}

// ---- The benchmark ----

enum { BENCH_BITS = 3, BENCH_ROUNDS = 5, BENCH_MATRICES = 512 };
static const unsigned bench_rounds[BENCH_ROUNDS] = {0, 1, 2, 3, 9};
static struct { double error, held, ms; } results[BENCH_MATRICES][BENCH_BITS][BENCH_ROUNDS];
static size_t bench_count, rows_checked, rows_above;
static double row_worst;

static void bench(const char *name, const struct problem *q, const struct prepared *p, const struct rotation *rotation)
{
    const size_t rows = q->rows, n = q->n, square = n * n * sizeof(double);
    check(bench_count < BENCH_MATRICES, "too many matrices");
    float *w = checked_malloc(rows * n * sizeof(float)), *values = checked_malloc(rows * n * sizeof(float));
    double *h = checked_malloc(square), *held = checked_malloc(square), *before = checked_malloc(2 * rows * sizeof(double));
    uint8_t *packed = checked_malloc(pack_bytes(rows, n, 4));
    memcpy(w, q->w, rows * n * sizeof(float)), memcpy(h, q->h, square), memcpy(held, q->held, square);
    rotate_rows(rotation, w, rows), rotate_hessian(rotation, h), rotate_hessian(rotation, held);
    const double norm = row_errors(w, NULL, rows, n, 0, h, NULL), held_norm = row_errors(w, NULL, rows, n, 0, held, NULL);
    for (unsigned b = 0; b < BENCH_BITS; ++b)
        for (unsigned k = 0; k < BENCH_ROUNDS; ++k) {
            set_rounds(bench_rounds[k]);
            double ms = INFINITY, *errors = k ? before + rows : before;
            for (int repeat = 0; repeat < 3; ++repeat) ms = fmin(ms, quantize_ms(q, p, b + 2, values, packed));
            const double error = sqrt(row_errors(w, packed, rows, n, b + 2, h, errors) / norm);
            const double outside = sqrt(row_errors(w, packed, rows, n, b + 2, held, NULL) / held_norm);
            results[bench_count][b][k].error = error, results[bench_count][b][k].held = outside, results[bench_count][b][k].ms = ms;
            for (size_t r = 0; k && r < rows; ++r) {
                const double ratio = errors[r] / before[r];
                ++rows_checked, rows_above += ratio > 1, row_worst = fmax(row_worst, ratio);
            }
            printf("%-14s %5zu x %-5zu %u bits %u rounds: error %.5f held-out %.5f %8.1f ms\n", name, rows, n, b + 2,
                   bench_rounds[k], error, outside, ms);
        }
    ++bench_count;
    free(w), free(values), free(h), free(held), free(before), free(packed);
}

static void bench_summary(void)
{
    printf("\n%zu matrices. Relative output error |(W - Wq) X| / |W X|: geometric mean; the ratios to 0 rounds, and the worst\n", bench_count);
    for (unsigned b = 0; b < BENCH_BITS; ++b)
        for (unsigned k = 0; k < BENCH_ROUNDS; ++k) {
            double error = 0, held = 0, base = 0, base_held = 0, worst = 0, worst_held = 0, ms = 0, base_ms = 0;
            for (size_t i = 0; i < bench_count; ++i) {
                error += log(results[i][b][k].error), held += log(results[i][b][k].held), ms += results[i][b][k].ms;
                base += log(results[i][b][0].error), base_held += log(results[i][b][0].held), base_ms += results[i][b][0].ms;
                worst = fmax(worst, results[i][b][k].error / results[i][b][0].error);
                worst_held = fmax(worst_held, results[i][b][k].held / results[i][b][0].held);
            }
            const double m = (double)bench_count;
            printf("%u bits %u rounds: %.5f (%.4fx, worst %.4fx)  held-out %.5f (%.4fx, worst %.4fx)  %.1f ms per matrix (%+.1f, %.2fx)\n",
                   b + 2, bench_rounds[k], exp(error / m), exp((error - base) / m), worst, exp(held / m),
                   exp((held - base_held) / m), worst_held, ms / m, (ms - base_ms) / m, ms / base_ms);
        }
    printf("rows above their 0-round error (in double): %zu of %zu, worst %.9fx\n\n", rows_above, rows_checked, row_worst);
    bench_count = 0;
}

// samples: calibration rows per input, in quarters (1: h has a quarter of its full rank, as a rarely used expert's own).
static void bench_synthetic(size_t samples)
{
    static const size_t sizes[][2] = {{512, 512}, {1024, 1024}, {2048, 1024}, {1024, 2048}};
    printf("%zu/4 samples per input\n", samples);
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        struct problem q = synthetic(sizes[i][0], sizes[i][1], samples * sizes[i][1] / 4);
        struct rotation rotation = rotation_make(q.n);
        struct prepared p = prepare(q.h, q.n, &rotation);
        bench("synthetic", &q, &p, &rotation);
        quant_prepared_free(&p), rotation_free(&rotation), problem_free(&q);
    }
}

static void bench_model(const char *directory, const char *corpora, const char *layers)
{
    static const struct { const char *name; enum role role; int input; } slots[] = {
        {"q", ROLE_Q, 0}, {"k", ROLE_K, 0}, {"v", ROLE_V, 0}, {"o", ROLE_O, 1}, {"gate", ROLE_GATE, 2}, {"up", ROLE_UP, 2}, {"down", ROLE_DOWN, 3}};
    struct model m;
    model_open(&m, directory);
    struct rows sets[3] = {{0}};
    sets[0] = calibration_rows(&m, corpora, sets + 1, sets + 2);
    struct reference r;
    reference_open(&r, &m);
    const int inputs = m.experts ? 2 : 4;
    const size_t W = m.width, L = sets[0].length, widths[4] = {W, (size_t)m.heads * m.head_dim, W, m.hidden};
    const size_t count = sets[0].count + sets[1].count + sets[2].count, tokens = count * L, fit = sets[0].count * L;
    float *x = checked_malloc(tokens * W * sizeof(float)), *tap[4] = {NULL};
    for (int k = 0; k < inputs; ++k) tap[k] = checked_malloc(tokens * widths[k] * sizeof(float));
    for (size_t s = 0, row = 0; s < 3; ++s)
        for (size_t c = 0; c < sets[s].count; ++c, ++row) reference_embed(&r, NULL, sets[s].ids + c * L, L, x + row * L * W);
    for (unsigned l = 0; *layers; ++l) {
        char *end;
        const bool wanted = strtoul(layers, &end, 10) == l;
        check(l < m.layers && end != layers, "layers: ascending indices below %u", m.layers);
        for (size_t c = 0; c < count; ++c) {
            const struct block_inputs at = {tap[0] + c * L * widths[0], tap[1] + c * L * widths[1], tap[2] ? tap[2] + c * L * widths[2] : NULL,
                                            tap[3] ? tap[3] + c * L * widths[3] : NULL, NULL, false};
            reference_block(&m, r.layers + l, x + c * L * W, L, wanted ? &at : NULL);
        }
        if (!wanted) continue;
        layers = *end ? end + 1 : end;
        double *h[4], *held[4];
        struct prepared p[4];
        struct rotation rotation[4];
        for (int k = 0; k < inputs; ++k) {
            h[k] = second_moment(tap[k], fit, widths[k]), held[k] = second_moment(tap[k] + fit * widths[k], tokens - fit, widths[k]);
            rotation[k] = rotation_make(widths[k]), p[k] = prepare(h[k], widths[k], rotation + k);
        }
        for (size_t s = 0; s < sizeof(slots) / sizeof(*slots); ++s) {
            const int k = slots[s].input;
            if (k >= inputs) continue;
            const struct matrix *w = reference_slot(r.layers + l, slots[s].role);
            char name[32];
            snprintf(name, sizeof(name), "%u.%s", l, slots[s].name);
            bench(name, &(struct problem){w->rows, w->columns, w->data, h[k], held[k]}, p + k, rotation + k);
        }
        for (int k = 0; k < inputs; ++k) free(h[k]), free(held[k]), quant_prepared_free(p + k), rotation_free(rotation + k);
    }
    for (int k = 0; k < 4; ++k) free(tap[k]);
    for (int s = 0; s < 3; ++s) free((uint32_t *)sets[s].ids);
    free(x), reference_close(&r), model_close(&m);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--digest")) return digest(), 0;
    if (argc >= 2 && !strcmp(argv[1], "--bench")) {
        if (argc == 5) return bench_model(argv[2], argv[3], argv[4]), bench_summary(), 0;
        if (argc != 2) return fputs("usage: test_joint_refine [--digest | --bench [MODEL CORPORA LAYERS]]\n", stderr), 2;
        for (size_t samples = 16; samples; samples /= 4) bench_synthetic(samples), bench_summary();
        return 0;
    }
    assert(argc == 1);
    struct problem q = synthetic(68, 640, 1280);  // one full chunk of rows of every loop and a tail
    check_problem("correlated", q, q.h);
    struct problem few = synthetic(68, 256, 64);  // fewer samples than inputs: h is singular
    check_problem("rank-deficient", few, few.h);
    double *identity = identity_moment(256);
    check_problem("identity", few, identity);
    free(identity), problem_free(&q), problem_free(&few);
    check_variants();
    puts("test_joint_refine: ok");
    return 0;
}
