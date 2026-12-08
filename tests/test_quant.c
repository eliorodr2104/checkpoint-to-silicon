// Quantization without a model: the rotation is orthogonal and matches its Hessian form, GPTQ with an uncorrelated
// input is round-to-nearest and with a correlated one beats it, the allocation respects the budget.
#include <assert.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/common/util.h"
#include "../src/quant/quant.h"

static double uniform(void) { return rand() / (double)RAND_MAX - 0.5; }

struct ordered_fixture {
    pthread_mutex_t lock;
    pthread_cond_t ready;
    size_t release, committed;
    bool released;
    unsigned owner[3];
};

static void ordered_fixture_work(void *context, unsigned worker, size_t item)
{
    struct ordered_fixture *f = context;
    f->owner[item] = worker + 1;
    if (item && item != f->release) return;
    pthread_mutex_lock(&f->lock);
    if (!item) {
        struct timespec deadline;
        timespec_get(&deadline, TIME_UTC);
        deadline.tv_sec += 5;
        while (!f->released) {
            const int error = pthread_cond_timedwait(&f->ready, &f->lock, &deadline);
            assert(error == 0 && "the available worker did not take the next job");
        }
    } else {
        f->released = true;
        pthread_cond_signal(&f->ready);
    }
    pthread_mutex_unlock(&f->lock);
}

static void ordered_fixture_commit(void *context, unsigned worker, size_t item)
{
    struct ordered_fixture *f = context;
    assert(f->owner[item] == worker + 1 && item == f->committed);
    ++f->committed;
}

static void test_ordered_worker_availability(void)
{
    // With no commit callback, item 0 can wait for item 2: the second worker completes item 1 and takes item 2.
    // With a callback, item 1's work finishes first but its commit must follow item 0's.
    for (unsigned commit = 0; commit < 2; ++commit) {
        struct ordered_fixture f = {.lock = PTHREAD_MUTEX_INITIALIZER, .ready = PTHREAD_COND_INITIALIZER,
                                    .release = commit ? 1 : 2};
        ordered_for(3, 2, &f, ordered_fixture_work, commit ? ordered_fixture_commit : NULL);
        for (size_t item = 0; item < 3; ++item) assert(f.owner[item] > 0 && f.owner[item] <= 2);
        assert(f.owner[0] != f.owner[f.release] && f.committed == (commit ? 3 : 0));
        pthread_cond_destroy(&f.ready);
        pthread_mutex_destroy(&f.lock);
    }
}

static void test_rotation(void)
{
    const size_t n = 192;  // block 64: three blocks
    struct rotation r = rotation_make(n);
    assert(r.block == 64);
    float *m = calloc(n * n, sizeof(float)), *x = malloc(n * sizeof(float)), *y = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) m[i * n + i] = 1;
    rotate_rows(&r, m, n);  // rows of I R: m = R
    double *h = malloc(n * n * sizeof(double)), *e = calloc(n * n, sizeof(double));
    for (size_t i = 0; i < n; ++i) x[i] = (float)uniform();
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) h[i * n + j] = x[i] * x[j] + (i == j);
    for (size_t i = 0; i < n; ++i)  // e = R^T h R
        for (size_t j = 0; j < n; ++j)
            for (size_t a = 0; a < n; ++a)
                for (size_t b = 0; b < n; ++b) e[i * n + j] += m[a * n + i] * h[a * n + b] * m[b * n + j];
    rotate_hessian(&r, h);
    for (size_t i = 0; i < n * n; ++i) assert(fabs(h[i] - e[i]) < 1e-5);
    memcpy(y, x, n * sizeof(float));
    rotate_rows(&r, y, 1);
    double norm = 0, rotated = 0;
    for (size_t i = 0; i < n; ++i) norm += x[i] * x[i], rotated += y[i] * y[i];
    assert(fabs(norm - rotated) < 1e-4);
    unrotate_rows(&r, y, 1);
    for (size_t i = 0; i < n; ++i) assert(fabsf(x[i] - y[i]) < 1e-5f);
    rotation_free(&r);
    free(m), free(x), free(y), free(h), free(e);
}

// The rotation of h without transposes against the form with them (rows of h R, transpose, again): the same bits.
static void test_hessian_bits(void)
{
    const size_t n = 384;  // block 128: three blocks
    struct rotation r = rotation_make(n);
    double *h = malloc(n * n * sizeof(double)), *e = malloc(n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) h[i * n + j] = h[j * n + i] = uniform() + (i == j) * n;
    memcpy(e, h, n * n * sizeof(double));
    const double norm = 1 / sqrt((double)r.block);
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t t = 0; t < n; ++t) {
            double *v = e + t * n;
            for (size_t b = 0; b < n; b += r.block) {
                for (size_t s = 1; s < r.block; s *= 2)
                    for (size_t i = b; i < b + r.block; i += 2 * s)
                        for (size_t j = i; j < i + s; ++j) {
                            const double a = v[j], c = v[j + s];
                            v[j] = a + c, v[j + s] = a - c;
                        }
                for (size_t i = b; i < b + r.block; ++i) v[i] *= norm;
            }
            for (size_t i = 0; i < n; ++i) v[i] *= r.signs[i];
        }
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j) {
                const double a = e[i * n + j];
                e[i * n + j] = e[j * n + i], e[j * n + i] = a;
            }
    }
    rotate_hessian(&r, h);
    assert(!memcmp(h, e, n * n * sizeof(double)));
    rotation_free(&r);
    free(h), free(e);
}

// One preparation serves several matrices and widths: each gives the values and codes of its own quantize_matrix.
static void test_prepared(void)
{
    const size_t rows = 64, n = 256, samples = 512;
    struct rotation r = rotation_make(n);
    float *x = malloc(samples * n * sizeof(float)), *w = malloc(2 * rows * n * sizeof(float)), *copy = malloc(rows * n * sizeof(float));
    float *v = malloc(rows * n * sizeof(float)), *expected = malloc(rows * n * sizeof(float));
    double *h = malloc(n * n * sizeof(double)), *work = malloc(n * n * sizeof(double));
    uint8_t *packed = malloc(pack_bytes(rows, n, 5)), *expected_packed = malloc(pack_bytes(rows, n, 5));
    for (size_t i = 0; i < samples * n; ++i) x[i] = (float)uniform() + (i % n == 7 ? 4 : 0);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            double sum = 0;
            for (size_t s = 0; s < samples; ++s) sum += x[s * n + i] * x[s * n + j];
            h[i * n + j] = j == 3 || i == 3 ? 0 : sum / samples;  // input 3 is dead
        }
    for (size_t i = 0; i < 2 * rows * n; ++i) w[i] = (float)uniform();
    struct prepared p;
    memcpy(work, h, n * n * sizeof(double));
    quant_prepare(work, n, &r, &p);
    {   // U^T U is the inverse of the damped rotated h (dead inputs with a unit diagonal)
        double *hd = malloc(n * n * sizeof(double)), *uu = malloc(n * n * sizeof(double)), mean = 0, worst = 0;
        for (size_t i = 0; i < n * n; ++i) hd[i] = p.hf[i];
        for (size_t i = 0; i < n; ++i) hd[i * n + i] = p.dead[i] ? 1 : hd[i * n + i], mean += hd[i * n + i];
        for (size_t i = 0; i < n; ++i) hd[i * n + i] += 0.01 * mean / n;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
                double sum = 0;
                for (size_t k = 0; k <= (i < j ? i : j); ++k) sum += (double)p.u[k * n + i] * p.u[k * n + j];
                uu[i * n + j] = sum;
            }
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
                double sum = 0;
                for (size_t k = 0; k < n; ++k) sum += uu[i * n + k] * hd[k * n + j];
                worst = fmax(worst, fabs(sum - (i == j)));
            }
        printf("test_quant: |U^T U h - I| at most %.2g\n", worst);
        assert(worst < 1e-3);
        free(hd), free(uu);
    }
    const unsigned widths[3] = {5, 3, 5};
    for (int k = 0; k < 3; ++k) {
        const float *matrix = w + (k == 1) * rows * n;
        memcpy(copy, matrix, rows * n * sizeof(float));
        quantize_prepared(copy, rows, &p, widths[k], v, widths[k] == 5 ? packed : NULL);
        memcpy(copy, matrix, rows * n * sizeof(float));
        memcpy(work, h, n * n * sizeof(double));
        quantize_matrix(copy, rows, n, work, widths[k], &r, expected, widths[k] == 5 ? expected_packed : NULL);
        assert(!memcmp(v, expected, rows * n * sizeof(float)));
        if (widths[k] == 5) assert(!memcmp(packed, expected_packed, pack_bytes(rows, n, 5)));
    }
    // unpack_matrix gives the values back from the packed codes at every width, bit for bit
    uint8_t *codes = malloc(pack_bytes(rows, n, 8));
    for (unsigned bits = 2; bits <= 8; ++bits) {
        if (bits == 7) continue;
        memcpy(copy, w, rows * n * sizeof(float));
        quantize_prepared(copy, rows, &p, bits, v, codes);
        unpack_matrix(codes, rows, n, bits, &r, expected);
        assert(!memcmp(v, expected, rows * n * sizeof(float)));
    }
    free(codes);
    quant_prepared_free(&p);
    rotation_free(&r);
    free(x), free(w), free(copy), free(v), free(expected), free(h), free(work), free(packed), free(expected_packed);
}

// Output error of values against w for inputs with second moment h: trace((w - v) h (w - v)^T).
static double output_error(const float *w, const float *v, const double *h, size_t rows, size_t n)
{
    double total = 0;
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) total += (w[r * n + i] - v[r * n + i]) * h[i * n + j] * (w[r * n + j] - v[r * n + j]);
    return total;
}

static void test_gptq(void)
{
    const size_t rows = 40, n = 256, samples = 1024;
    float *w = malloc(rows * n * sizeof(float)), *copy = malloc(rows * n * sizeof(float));
    float *v = malloc(rows * n * sizeof(float)), *x = malloc(samples * n * sizeof(float));
    double *h = malloc(n * n * sizeof(double)), *work = malloc(n * n * sizeof(double));
    for (size_t i = 0; i < rows * n; ++i) w[i] = (float)uniform();
    // Uncorrelated input: GPTQ has no other column to push errors to, so it is round-to-nearest per group on the
    // min/max grid (rounded to a header); the repair then refits each group's grid by least squares, so no row is
    // worse than that.
    memset(h, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) h[i * n + i] = 1;
    memcpy(copy, w, rows * n * sizeof(float));
    quantize_matrix(copy, rows, n, h, 4, NULL, v, NULL);
    double repaired_total = 0, nearest_total = 0;
    float *units = header_units(w, rows, n, 4);
    for (size_t r = 0; r < rows; ++r) {
        double repaired = 0, nearest = 0;
        for (size_t g = 0; g < n; g += QUANT_GROUP) {
            const float *row = w + r * n + g;
            float lo = row[0], hi = row[0];
            for (int j = 1; j < QUANT_GROUP; ++j) lo = fminf(lo, row[j]), hi = fmaxf(hi, row[j]);
            float scale = (hi - lo) / 15;
            header_round(units[r], &lo, &scale, true);
            for (int j = 0; j < QUANT_GROUP; ++j) {
                const float code = fminf(fmaxf(rintf((row[j] - lo) / scale), 0), 15);
                const double e = row[j] - (float)(_Float16)(code * scale + lo), f = row[j] - v[r * n + g + j];
                nearest += e * e, repaired += f * f;
            }
        }
        assert(repaired <= nearest * (1 + 1e-3));
        repaired_total += repaired, nearest_total += nearest;
    }
    free(units);
    printf("test_quant: repair %.4g against the min/max grid %.4g\n", repaired_total, nearest_total);
    assert(repaired_total < nearest_total);
    // Correlated input (each sample is a smooth walk): GPTQ must beat round-to-nearest on the output error.
    for (size_t s = 0; s < samples; ++s) {
        float walk = 0;
        for (size_t i = 0; i < n; ++i) x[s * n + i] = walk += (float)uniform();
    }
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            double sum = 0;
            for (size_t s = 0; s < samples; ++s) sum += x[s * n + i] * x[s * n + j];
            h[i * n + j] = sum / samples;
        }
    memset(work, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) work[i * n + i] = 1;
    float *nearest = malloc(rows * n * sizeof(float));
    memcpy(copy, w, rows * n * sizeof(float));
    quantize_matrix(copy, rows, n, work, 4, NULL, nearest, NULL);
    memcpy(copy, w, rows * n * sizeof(float));
    memcpy(work, h, n * n * sizeof(double));
    quantize_matrix(copy, rows, n, work, 4, NULL, v, NULL);
    const double gptq_error = output_error(w, v, h, rows, n), nearest_error = output_error(w, nearest, h, rows, n);
    printf("test_quant: GPTQ output error %.4g, round-to-nearest %.4g\n", gptq_error, nearest_error);
    assert(gptq_error < 0.5 * nearest_error);
    free(w), free(copy), free(v), free(x), free(h), free(work), free(nearest);
}

static void test_allocate(void)
{
    // Three matrices of 1,000 elements; the second is very sensitive and must get the most bits.
    double cost[3 * QUANT_WIDTHS], bytes[3 * QUANT_WIDTHS];
    const double scale[3] = {1, 100, 2};
    for (int i = 0; i < 3; ++i)
        for (unsigned b = QUANT_MIN_BITS; b <= QUANT_MAX_BITS; ++b) {
            cost[i * QUANT_WIDTHS + b - QUANT_MIN_BITS] = scale[i] * pow(4, -(double)b);
            bytes[i * QUANT_WIDTHS + b - QUANT_MIN_BITS] = quant_bytes(1000, b);
        }
    unsigned bits[3];
    const double budget = quant_bytes(1000, 4) * 3;  // 4 bits on average
    allocate_bits(cost, bytes, 3, budget, bits);
    double used = 0;
    for (int i = 0; i < 3; ++i) used += quant_bytes(1000, bits[i]);
    assert(used <= budget);
    assert(bits[0] == 3 && bits[1] == 6 && bits[2] == 3);  // the optimum: 0.071 against 0.121 for 3, 5, 4
}

// The tile layout on a known pattern: the units, the scale codes and zeros, then the fields (byte for byte against the
// earlier encoder for 2–8 bits, before compact headers).
static void test_pack(void)
{
    uint8_t codes[4 * 64], out[4 * (2 + 2 + 8 * 5)];
    const float units[4] = {0.5f, 0.25f, 1, 2}, scales[4] = {5, 6, 7, 8}, offsets[4] = {-10, 12, -21, 0};
    for (int r = 0; r < 4; ++r)
        for (int j = 0; j < 64; ++j) codes[r * 64 + j] = (uint8_t)((r * 7 + j) % 32);
    assert(pack_bytes(4, 64, 5) == sizeof(out));
    pack_matrix(codes, units, offsets, scales, 4, 64, 5, out);
    for (int r = 0; r < 4; ++r) {  // the 4 units, the 4 scale codes, the 4 zeros
        _Float16 u;
        memcpy(&u, out + 2 * r, 2);
        assert(u == (_Float16)units[r]);
        assert(out[8 + r] == (uint8_t)(scales[r] / units[r]) && (int8_t)out[12 + r] == (int8_t)(-2 * offsets[r] / scales[r]));
    }
    for (int r = 0; r < 4; ++r) {
        const uint8_t *v = codes + r * 64, *chunk0 = out + 16 + 4 * r, *plane = out + 16 + 4 * 32 + 4 * r;
        for (int j = 0; j < 4; ++j) assert(chunk0[j] == ((v[j] & 15) | (v[32 + j] & 15) << 4));  // nibbles
        uint8_t byte0 = 0;  // plane byte 0, bit 2i + h: code 16i + 8h, high bit
        for (int i = 0; i < 4; ++i)
            for (int h = 0; h < 2; ++h) byte0 |= (uint8_t)(((v[16 * i + 8 * h] >> 4) & 1) << (2 * i + h));
        assert(plane[0] == byte0);
    }
    for (unsigned bits = 2; bits <= 8; ++bits) {  // unpack_headers inverts pack_matrix at every width
        if (bits == 7) continue;
        uint8_t c[4 * 128], back[4 * 128], packed[4 * (2 + 2 * (2 + 8 * 8))];
        const float s2[8] = {5, 6, 7, 8, 9, 10, 12, 14}, zeros[8] = {4, -4, 6, 0, -3, 127, -127, 15};
        float o2[8], u2[4], uo[8], so[8];
        for (int i = 0; i < 8; ++i) o2[i] = -(zeros[i] * 0.5f) * s2[i];
        for (int i = 0; i < 4 * 128; ++i) c[i] = (uint8_t)((i * 37 + i / 7) % (1u << bits));
        pack_matrix(c, units, o2, s2, 4, 128, bits, packed);
        unpack_headers(packed, 4, 128, bits, back, u2, uo, so);
        assert(!memcmp(c, back, sizeof(c)));
        for (int i = 0; i < 8; ++i) assert(so[i] == s2[i] && uo[i] == o2[i]);
        for (int r = 0; r < 4; ++r) assert(u2[r] == units[r]);
    }
    // header_round: an exact pair stays, a free one lands on the grid and covers the range when asked.
    float o = -21, sc = 7;
    header_round(1, &o, &sc, false);
    assert(o == -21 && sc == 7);
    o = -1.03f, sc = 0.0333f;
    header_round(0.01f, &o, &sc, true);
    assert(sc == 0.04f * 1 || fabsf(sc - 0.04f) < 1e-7f);
    assert(fabsf(o / sc - rintf(o / sc)) < 1e-4f && sc * 15 + o >= -1.03f + 0.0333f * 15 - sc / 2);
}

// The table format: more levels, less error, and every value is a row unit times one of the 2^bits levels.
static void test_table(void)
{
    const size_t rows = 16, n = 256;
    float *w = malloc(rows * n * sizeof(float)), *work = malloc(rows * n * sizeof(float)), *v = malloc(rows * n * sizeof(float));
    for (size_t i = 0; i < rows * n; ++i) w[i] = (float)uniform() * (1 + (float)(i / n));
    double *h = identity_moment(n), error[2];
    struct prepared p;
    quant_prepare(h, n, NULL, &p);
    for (unsigned b = 3; b <= 4; ++b) {
        memcpy(work, w, rows * n * sizeof(float));
        error[b - 3] = quantize_table(work, rows, &p, b, v, NULL);
        for (size_t r = 0; r < rows; ++r) {  // at most 2^b distinct values per row
            float seen[16];
            unsigned count = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned k = 0;
                while (k < count && seen[k] != v[r * n + i]) ++k;
                if (k == count) assert(count < (1u << b)), seen[count++] = v[r * n + i];
            }
        }
    }
    printf("test_quant: table format error %.4g at 3 bits, %.4g at 4\n", error[0], error[1]);
    assert(error[1] < 0.5 * error[0]);
    quant_prepared_free(&p);
    free(w), free(work), free(v), free(h);
}

// Table widths through quantize_prepared: the packed matrix gives back its values bit for bit (unpack_matrix, and any
// rows through unpack_rows), with the levels int8 and the layout the runtime reads.
static void test_table_payload(void)
{
    const size_t rows = 64, n = 192;
    float *w = malloc(rows * n * sizeof(float)), *work = malloc(rows * n * sizeof(float)), *v = malloc(rows * n * sizeof(float));
    float *back = malloc(rows * n * sizeof(float));
    for (size_t i = 0; i < rows * n; ++i) w[i] = (float)uniform() * (1 + (float)(i % 7));
    double *h = malloc(n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) h[i * n + j] = h[j * n + i] = uniform() + (i == j) * n;
    struct rotation r = rotation_make(n);
    struct prepared p;
    quant_prepare(h, n, &r, &p);
    for (unsigned b = 3; b <= 4; ++b) {
        const unsigned width = QUANT_TABLE | b;
        uint8_t *packed = malloc(pack_bytes(rows, n, width));
        assert(pack_bytes(rows, n, width) == TABLE_PREFIX + rows * (2 + n * b / 8));
        memcpy(work, w, rows * n * sizeof(float));
        quantize_prepared(work, rows, &p, width, v, packed);
        for (unsigned k = 0; k < 16; ++k) assert(k < (1u << b) ? (!k || (int8_t)packed[k] > (int8_t)packed[k - 1]) : !packed[k]);
        unpack_matrix(packed, rows, n, width, &r, back);
        assert(!memcmp(back, v, rows * n * sizeof(float)));
        unpack_rows(packed, 37, 5, n, width, &r, back);
        assert(!memcmp(back, v + 37 * n, 5 * n * sizeof(float)));
        free(packed);
    }
    uint8_t *packed = malloc(pack_bytes(rows, n, 4));  // and unpack_rows on compact codes
    memcpy(work, w, rows * n * sizeof(float));
    quantize_prepared(work, rows, &p, 4, v, packed);
    unpack_rows(packed, 6, 3, n, 4, &r, back);
    assert(!memcmp(back, v + 6 * n, 3 * n * sizeof(float)));
    printf("test_quant: table payload round trip ok\n");
    free(packed), quant_prepared_free(&p), rotation_free(&r);
    free(w), free(work), free(v), free(back), free(h);
}

// refit_headers: with the codes of a known row and its headers perturbed, the refit against that row's outputs gets
// back below the perturbed objective, and the continuous refit is the exact solution (objective -b^T A^-1 b).
static void test_refit(void)
{
    const size_t rows = 8, n = 128, samples = 1024, G = n / QUANT_GROUP;
    uint8_t *codes = malloc(rows * n);
    float units[8], offsets[8 * 2], scales[8 * 2], *x = malloc(samples * n * sizeof(float)), *v = malloc(rows * n * sizeof(float));
    double *h = calloc(n * n, sizeof(double)), objective[8 * 3];
    float *cross = calloc(rows * n, sizeof(float));
    for (size_t i = 0; i < rows * n; ++i) codes[i] = (uint8_t)(rand() % 16);
    for (size_t r = 0; r < rows; ++r) {
        units[r] = 0.01f;
        for (size_t g = 0; g < G; ++g) scales[r * G + g] = (float)(20 + r + g) * units[r], offsets[r * G + g] = -7.5f * scales[r * G + g];
    }
    dequantize(codes, offsets, scales, rows, n, NULL, v);
    for (size_t i = 0; i < samples * n; ++i) x[i] = (float)uniform() + (i % n == 5 ? 2 : 0);
    for (size_t s = 0; s < samples; ++s)
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) h[i * n + j] += (double)x[s * n + i] * x[s * n + j] / samples;
            for (size_t r = 0; r < rows; ++r) {
                double y = 0;
                for (size_t j = 0; j < n; ++j) y += (double)v[r * n + j] * x[s * n + j];
                cross[r * n + i] += (float)(y * x[s * n + i] / samples);
            }
        }
    for (size_t i = 0; i < rows * G; ++i) scales[i] *= 1.1f, offsets[i] *= 0.9f;  // off the grid's best
    for (size_t r = 0; r < rows; ++r) units[r] = 0.011f;
    refit_headers(h, cross, n, rows, codes, units, offsets, scales, objective);
    for (size_t r = 0; r < rows; ++r) {
        assert(objective[3 * r + 2] < objective[3 * r]);
        assert(objective[3 * r + 1] <= objective[3 * r + 2] + 1e-9);
        assert(objective[3 * r + 2] - objective[3 * r + 1] < 0.01 * (objective[3 * r] - objective[3 * r + 1]));
    }
    float *back = malloc(rows * n * sizeof(float));
    dequantize(codes, offsets, scales, rows, n, NULL, back);
    double error = 0, norm = 0;
    for (size_t i = 0; i < rows * n; ++i) error += (back[i] - v[i]) * (back[i] - v[i]), norm += v[i] * v[i];
    printf("test_quant: refit headers, relative error %.2g\n", sqrt(error / norm));
    assert(error < 1e-4 * norm);
    free(codes), free(x), free(v), free(h), free(cross), free(back);
}

// Ternary (WIDTH_TERNARY): codes 0..2 with the zero at the middle in the 2-bit layout, error between 2-bit's and
// pruning's; T1 base-3 packing round-trips the 2-bit bytes, and every trit byte decodes to its digits.
static void test_ternary(void)
{
    for (unsigned v = 0; v < 243; ++v) {  // the digit extraction t1_unpack uses, on t1_pack's byte for v
        const uint8_t q = (uint8_t)((v * 256 + 242) / 243);
        unsigned back = 0;
        for (int d = 0, p = 1; d < 5; ++d, p *= 3) back = 3 * back + (((unsigned)(uint8_t)(q * p) * 3) >> 8);
        assert(back == v);
    }
    const size_t rows = 8, n = 128, samples = 512;
    float *w = malloc(rows * n * sizeof(float)), *copy = malloc(rows * n * sizeof(float)), *v = malloc(rows * n * sizeof(float));
    float *x = malloc(samples * n * sizeof(float)), *units = malloc(rows * sizeof(float));
    float *offsets = malloc(rows * 2 * sizeof(float)), *scales = malloc(rows * 2 * sizeof(float));
    double *h = calloc(n * n, sizeof(double)), *work = malloc(n * n * sizeof(double));
    uint8_t *packed = malloc(pack_bytes(rows, n, WIDTH_TERNARY)), *t1 = malloc(t1_bytes(rows, n));
    uint8_t *back = malloc(pack_bytes(rows, n, 2)), *codes = malloc(rows * n);
    for (size_t i = 0; i < rows * n; ++i) w[i] = (float)uniform();
    for (size_t s = 0; s < samples; ++s)
        for (size_t i = 0; i < n; ++i) x[s * n + i] = (float)uniform() + (i ? 0.5f * x[s * n + i - 1] : 0);
    for (size_t s = 0; s < samples; ++s)
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) h[i * n + j] += x[s * n + i] * x[s * n + j] / samples;
    assert(pack_bytes(rows, n, WIDTH_PRUNED) == 0 && pack_bytes(rows, n, WIDTH_TERNARY) == pack_bytes(rows, n, 2));
    double error[3];
    const unsigned widths[3] = {WIDTH_TERNARY, 2, 3};
    for (int k = 0; k < 3; ++k) {
        memcpy(copy, w, rows * n * sizeof(float)), memcpy(work, h, n * n * sizeof(double));
        quantize_matrix(copy, rows, n, work, widths[k], NULL, v, k ? NULL : packed);
        error[k] = output_error(w, v, h, rows, n);
    }
    memset(v, 0, rows * n * sizeof(float));
    const double pruned = output_error(w, v, h, rows, n);
    printf("test_quant: output error ternary %.4g, 2 bits %.4g, 3 bits %.4g, pruned %.4g\n", error[0], error[1], error[2], pruned);
    assert(error[2] < error[1] && error[1] < error[0] && error[0] < 0.5 * pruned);
    unpack_headers(packed, rows, n, WIDTH_TERNARY, codes, units, offsets, scales);
    for (size_t i = 0; i < rows * n; ++i) assert(codes[i] <= 2);
    for (size_t g = 0; g < rows * 2; ++g) assert(offsets[g] == -scales[g]);
    t1_pack(packed, rows, n, t1);
    t1_unpack(t1, rows, n, back);
    assert(!memcmp(back, packed, pack_bytes(rows, n, 2)) && t1_bytes(rows, n) == 2 * (8 + 2 * 56));
    free(w), free(copy), free(v), free(x), free(units), free(offsets), free(scales), free(h), free(work), free(packed);
    free(t1), free(back), free(codes);
}

// A damped, correlated Hessian with varied channel scales. Width 640 exercises two full tiles and an edge tile.
static double *cholesky_moment(size_t n)
{
    double *h = checked_malloc(n * n * sizeof(double));
    double *correlation = checked_malloc(n * sizeof(double));
    correlation[0] = 1;
    for (size_t i = 1; i < n; ++i) correlation[i] = 0.975 * correlation[i - 1];
    for (size_t i = 0; i < n; ++i) {
        const double a = 1 + (double)(i % 23) / 8;
        for (size_t j = 0; j <= i; ++j) {
            const double b = 1 + (double)(j % 23) / 8;
            h[i * n + j] = h[j * n + i] = a * b * correlation[i - j] + (i == j ? 0.001 : 0);
        }
    }
    free(correlation);
    return h;
}

static void test_tiled_cholesky(void)
{
    const size_t n = 640, rows = 8, bytes = n * n * sizeof(double), packed_bytes = pack_bytes(rows, n, 4);
    double *h = cholesky_moment(n), *work = checked_malloc(bytes);
    float *weights = checked_malloc(rows * n * sizeof(float)), *copy = checked_malloc(rows * n * sizeof(float));
    float *values = checked_malloc(rows * n * sizeof(float));
    uint8_t *packed = checked_malloc(packed_bytes), *repeat = checked_malloc(packed_bytes);
    for (size_t i = 0; i < rows * n; ++i) weights[i] = (float)uniform();
    const char *mode = getenv("MODELC_TILED_CHOLESKY");
    char *original = mode ? checked_strdup(mode) : NULL;
    struct prepared baseline, tiled, serial;
    assert(setenv("MODELC_TILED_CHOLESKY", "0", 1) == 0);
    memcpy(work, h, bytes);
    quant_prepare(work, n, NULL, &baseline);
    memcpy(copy, weights, rows * n * sizeof(float));
    quantize_prepared(copy, rows, &baseline, 4, values, NULL);
    const double baseline_error = output_error(weights, values, h, rows, n);

    assert(setenv("MODELC_TILED_CHOLESKY", "1", 1) == 0);
    memcpy(work, h, bytes);
    quant_prepare(work, n, NULL, &tiled);
    double delta = 0, scale = 0;
    for (size_t i = 0; i < n * n; ++i) {
        delta = fmax(delta, fabs((double)tiled.u[i] - baseline.u[i]));
        scale = fmax(scale, fabs(baseline.u[i]));
    }
    assert(scale > 0 && delta / scale < 1e-6);
    memcpy(copy, weights, rows * n * sizeof(float));
    quantize_prepared(copy, rows, &tiled, 4, values, packed);
    const double tiled_error = output_error(weights, values, h, rows, n);
    assert(tiled_error <= baseline_error * 1.001);
    const bool was_serial = serial_apply;
    serial_apply = true;
    memcpy(work, h, bytes);
    quant_prepare(work, n, NULL, &serial);
    memcpy(copy, weights, rows * n * sizeof(float));
    quantize_prepared(copy, rows, &serial, 4, values, repeat);
    serial_apply = was_serial;
    assert(!memcmp(tiled.u, serial.u, n * n * sizeof(float)));
    assert(!memcmp(packed, repeat, packed_bytes));
    printf("test_quant: tiled Cholesky relative factor difference %.3g, quantization error %.7g vs %.7g, repeated bytes match\n",
           delta / scale, tiled_error, baseline_error);
    quant_prepared_free(&baseline), quant_prepared_free(&tiled), quant_prepared_free(&serial);
    if (original) assert(setenv("MODELC_TILED_CHOLESKY", original, 1) == 0);
    else assert(unsetenv("MODELC_TILED_CHOLESKY") == 0);
    free(original), free(h), free(work), free(weights), free(copy), free(values), free(packed), free(repeat);
}

static void bench_cholesky(size_t n)
{
    double *h = cholesky_moment(n), *work = checked_malloc(n * n * sizeof(double));
    for (int i = 0; i < 4; ++i) {
        const bool tiled = i == 1 || i == 2;
        assert(setenv("MODELC_TILED_CHOLESKY", tiled ? "1" : "0", 1) == 0);
        memcpy(work, h, n * n * sizeof(double));
        const double factor = timers[TIME_FACTOR], start = seconds();
        struct prepared p;
        quant_prepare(work, n, NULL, &p);
        printf("test_quant: n=%zu %s factor %.3f s, prepare %.3f s\n",
               n, tiled ? "tiled" : "LAPACK", timers[TIME_FACTOR] - factor, seconds() - start);
        quant_prepared_free(&p);
    }
    free(work), free(h);
}

static void test_identity_repair(void)
{
    const unsigned widths[] = {WIDTH_TERNARY, 2, 3, 4, 6, 8};
    const size_t rows = 68;  // one full repair chunk and the smallest packed-row tail
    for (size_t n = 2 * QUANT_GROUP; n <= 3 * QUANT_GROUP; n += QUANT_GROUP) {
        struct rotation rotation = rotation_make(n);
        double *h = identity_moment(n);
        struct prepared identity;
        // The applied expert down path prepares a rotated identity, including block 128's nonexact normalization.
        quant_prepare(h, n, &rotation, &identity);
        free(h);
        assert(identity.repair_identity);
        struct prepared dense = identity;
        dense.repair_identity = false;
        const size_t bytes = rows * n * sizeof(float), max_packed = pack_bytes(rows, n, 8);
        float *w = malloc(bytes), *a = malloc(bytes), *b = malloc(bytes), *va = malloc(bytes), *vb = malloc(bytes);
        uint8_t *pa = malloc(max_packed), *pb = malloc(max_packed);
        for (size_t i = 0; i < rows * n; ++i)
            w[i] = (float)((i * 73 + i / n * 79) % 991) / 991.0f - 0.5f;
        w[0] = -0.0f;
        w[1] = FLT_TRUE_MIN;
        w[2] = -FLT_TRUE_MIN;
        for (size_t i = 0; i < sizeof(widths) / sizeof(*widths); ++i) {
            const unsigned width = widths[i];
            memcpy(a, w, bytes);
            memcpy(b, w, bytes);
            quantize_prepared(a, rows, &identity, width, va, pa);
            quantize_prepared(b, rows, &dense, width, vb, pb);
            assert(!memcmp(va, vb, bytes));
            assert(!memcmp(pa, pb, pack_bytes(rows, n, width)));
        }
        quant_prepared_free(&identity);

        h = identity_moment(n);
        h[QUANT_GROUP] = h[QUANT_GROUP * n] = 0x1p-12;
        quant_prepare(h, n, &rotation, &dense);
        assert(!dense.repair_identity);
        quant_prepared_free(&dense);
        free(h);
        rotation_free(&rotation);
        free(w), free(a), free(b), free(va), free(vb), free(pa), free(pb);
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--repair-identity")) {
        test_identity_repair();
        puts("test_quant: identity repair matches the dense path");
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--bench-cholesky")) {
        char *end;
        const size_t n = strtoul(argv[2], &end, 10);
        assert(!*end && n >= 512 && n <= 4864 && n % QUANT_GROUP == 0);
        bench_cholesky(n);
        return 0;
    }
    assert(argc == 1);
    test_ordered_worker_availability();
    test_ternary();
    test_refit();
    test_table();
    test_table_payload();
    test_pack();
    test_rotation();
    test_gptq();
    test_allocate();
    test_hessian_bits();
    test_prepared();
    test_identity_repair();
    test_tiled_cholesky();
    puts("test_quant: ok");
    return 0;
}
