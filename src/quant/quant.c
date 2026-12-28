#include "quant.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/minifloat.h"
#include "../common/util.h"

// splitmix64: the signs only need to be fixed and balanced, not to match any other generator.
static uint64_t next_random(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

struct rotation rotation_make(size_t n)
{
    struct rotation r = {n, 1, checked_malloc(n * sizeof(float))};
    while (r.block < 128 && n % (2 * r.block) == 0) r.block *= 2;
    uint64_t state = n;
    for (size_t i = 0; i < n; ++i) r.signs[i] = next_random(&state) >> 63 ? -1.0f : 1.0f;
    return r;
}

void rotation_free(struct rotation *r)
{
    free(r->signs);
    memset(r, 0, sizeof(*r));
}

// Unnormalized Walsh-Hadamard transform of each block of the row, then scaled by 1/sqrt(block).
#define DEFINE_FWHT(name, type)                                                                                        \
    static void name(type *x, size_t n, size_t block)                                                                  \
    {                                                                                                                  \
        const type norm = (type)(1 / sqrt((double)block));                                                             \
        for (size_t b = 0; b < n; b += block) {                                                                        \
            type *v = x + b;                                                                                           \
            for (size_t h = 1; h < block; h *= 2)                                                                      \
                for (size_t i = 0; i < block; i += 2 * h)                                                              \
                    for (size_t j = i; j < i + h; ++j) {                                                               \
                        type a = v[j], c = v[j + h];                                                                   \
                        v[j] = a + c, v[j + h] = a - c;                                                                \
                    }                                                                                                  \
            for (size_t i = 0; i < block; ++i) v[i] *= norm;                                                           \
        }                                                                                                              \
    }
DEFINE_FWHT(fwht_float, float)
DEFINE_FWHT(fwht_double, double)

// Row loops run in parallel: each row is transformed on its own.
struct rows_job { const struct rotation *r; float *x; };

static void rotate_range(const void *context, size_t begin, size_t end)
{
    const struct rows_job *j = context;
    for (size_t t = begin; t < end; ++t) {
        float *row = j->x + t * j->r->n;
        fwht_float(row, j->r->n, j->r->block);
        for (size_t i = 0; i < j->r->n; ++i) row[i] *= j->r->signs[i];
    }
}

static void unrotate_range(const void *context, size_t begin, size_t end)
{
    const struct rows_job *j = context;
    for (size_t t = begin; t < end; ++t) {
        float *row = j->x + t * j->r->n;
        for (size_t i = 0; i < j->r->n; ++i) row[i] *= j->r->signs[i];
        fwht_float(row, j->r->n, j->r->block);
    }
}

void rotate_rows(const struct rotation *r, float *x, size_t count)
{
    parallel_for(count, 64, &(struct rows_job){r, x}, rotate_range);
}

void unrotate_rows(const struct rotation *r, float *x, size_t count)
{
    parallel_for(count, 64, &(struct rows_job){r, x}, unrotate_range);
}

// h becomes h R by rows, then R^T (h R) by running the same butterflies, scaling and signs down the columns: each
// element goes through the operations of a row transform of the transpose, in the same order, without transposing.
struct hessian_job { const struct rotation *r; double *h; };

static void hessian_rows(const void *context, size_t begin, size_t end)
{
    const struct hessian_job *j = context;
    const size_t n = j->r->n;
    for (size_t t = begin; t < end; ++t) {
        double *row = j->h + t * n;
        fwht_double(row, n, j->r->block);
        for (size_t i = 0; i < n; ++i) row[i] *= j->r->signs[i];
    }
}

static void hessian_columns(const void *context, size_t begin, size_t end)
{
    const struct hessian_job *j = context;
    const size_t n = j->r->n, block = j->r->block;
    double *h = j->h;
    const double norm = 1 / sqrt((double)block);
    for (size_t b = 0; b < n; b += block) {
        double *v = h + b * n;
        for (size_t s = 1; s < block; s *= 2)
            for (size_t i = 0; i < block; i += 2 * s)
                for (size_t k = i; k < i + s; ++k)
                    for (size_t c = begin; c < end; ++c) {
                        double a = v[k * n + c], d = v[(k + s) * n + c];
                        v[k * n + c] = a + d, v[(k + s) * n + c] = a - d;
                    }
        for (size_t i = 0; i < block; ++i)
            for (size_t c = begin; c < end; ++c) v[i * n + c] *= norm;
    }
    for (size_t k = 0; k < n; ++k)
        for (size_t c = begin; c < end; ++c) h[k * n + c] *= j->r->signs[k];
}

void rotate_hessian(const struct rotation *r, double *h)
{
    const struct hessian_job job = {r, h};
    parallel_for(r->n, 16, &job, hessian_rows);
    parallel_for(r->n, 64, &job, hessian_columns);
}

enum { CHOLESKY_TILE = 256, CHOLESKY_LANES = 4 };

// The tiled factorization (from n = 512), off unless MODELC_TILED_CHOLESKY=1. Its factors are within
// 1.3e-10 of LAPACK's (of the largest entry; Qwen2.5-0.5B at 4 bits: the same payload to the byte). Faster from n = 3072,
// slower alone at 1536, no faster on that model. Off because a variant also has its own saved sensitivity tables
// (*.tilechol: those measured with LAPACK would be measured again), keeps the head from running beside the layers and
// makes the expert loops serial: those come apart first.
static bool tiled_cholesky(void)
{
    const char *mode = getenv("MODELC_TILED_CHOLESKY");
    check(!mode || !strcmp(mode, "0") || !strcmp(mode, "1"), "MODELC_TILED_CHOLESKY: expected 0 or 1");
    return mode && mode[0] == '1';
}

static unsigned joint_rounds(void)
{
    const char *mode = getenv("MODELC_JOINT_REFINE");
    check(!mode || (mode[0] >= '0' && mode[0] <= '9' && !mode[1]), "MODELC_JOINT_REFINE: expected 0 to 9 rounds");
    return mode ? (unsigned)(mode[0] - '0') : 0;
}

bool quant_compensate(void)
{
    const char *mode = getenv("MODELC_COMPENSATE");
    check(!mode || !strcmp(mode, "0") || !strcmp(mode, "1"), "MODELC_COMPENSATE: expected 0 or 1");
    return mode && mode[0] == '1';
}

const char *quant_factor_variant(void)
{
    static _Thread_local char name[64];
    const unsigned rounds = joint_rounds();
    int at = snprintf(name, sizeof(name), "%s", tiled_cholesky() ? "tile-cholesky-256-v1" : "");
    if (rounds) at += snprintf(name + at, sizeof(name) - at, "+joint-refine-v2-%u", rounds);
    if (quant_compensate()) snprintf(name + at, sizeof(name) - at, "+compensate-v2");
    return *name ? name : NULL;
}

struct cholesky_panel { double *matrix, *column; int n, first, width; };

static int tile_width(const struct cholesky_panel *p, int start)
{
    return p->n - start < CHOLESKY_TILE ? p->n - start : CHOLESKY_TILE;
}

static double *cholesky_at(const struct cholesky_panel *p, int row, int column)
{
    return p->matrix + (size_t)column * p->n + row;
}

static void cholesky_column(const void *context, size_t begin, size_t end)
{
    const struct cholesky_panel *p = context;
    const enum BLAS_THREADING previous = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    for (size_t i = begin; i < end; ++i) {
        const int row = p->first + p->width + (int)i * CHOLESKY_TILE;
        cblas_dtrsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, tile_width(p, row), p->width, 1,
                    cholesky_at(p, p->first, p->first), p->n, cholesky_at(p, row, p->first), p->n);
    }
    BLASSetThreading(previous);
}

static void cholesky_update(const void *context, size_t begin, size_t end)
{
    const struct cholesky_panel *p = context;
    const enum BLAS_THREADING previous = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    for (size_t i = begin; i < end; ++i) {
        size_t r = 0, c = i;
        while (c > r) c -= ++r;  // lower triangle in tile-row order
        const int row = p->first + p->width + (int)r * CHOLESKY_TILE, col = p->first + p->width + (int)c * CHOLESKY_TILE;
        const double *a = cholesky_at(p, row, p->first);
        double *out = cholesky_at(p, row, col);
        if (r == c)
            cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, tile_width(p, row), p->width, -1, a, p->n, 1, out, p->n);
        else
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, tile_width(p, row), tile_width(p, col), p->width,
                        -1, a, p->n, cholesky_at(p, col, p->first), p->n, 1, out, p->n);
    }
    BLASSetThreading(previous);
}

static void cholesky_inverse_column(const void *context, size_t begin, size_t end)
{
    const struct cholesky_panel *p = context;
    const enum BLAS_THREADING previous = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    const int first = p->first + p->width;
    for (size_t i = begin; i < end; ++i) {
        const int row = first + (int)i * CHOLESKY_TILE, height = tile_width(p, row);
        double *out = cholesky_at(p, row, p->first);
        // X21 = -L22^-1 L21 L11^-1. Read the untouched panel copy outside the current output tile.
        cblas_dtrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, height, p->width, 1,
                    cholesky_at(p, row, row), p->n, out, p->n);
        for (int col = first; col < row; col += CHOLESKY_TILE)
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, height, p->width, CHOLESKY_TILE, 1,
                        cholesky_at(p, row, col), p->n, p->column + col, p->n, 1, out, p->n);
        cblas_dtrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, CblasNonUnit, height, p->width, -1,
                    cholesky_at(p, p->first, p->first), p->n, out, p->n);
    }
    BLASSetThreading(previous);
}

static void cholesky_tiles(double *b, int n)
{
    struct cholesky_panel p = {.matrix = b, .n = n};
    __LAPACK_int lda = n, info;
    for (p.first = 0; p.first < n; p.first += CHOLESKY_TILE) {
        __LAPACK_int width = p.width = tile_width(&p, p.first);
        dpotrf_("L", &width, cholesky_at(&p, p.first, p.first), &lda, &info);
        check(!info, "gptq: tiled Hessian is not positive definite (column %d, info %d)", p.first, (int)info);
        const size_t rows = (n - p.first - p.width + CHOLESKY_TILE - 1) / CHOLESKY_TILE;
        if (!rows) continue;
        parallel_for(rows, (rows + CHOLESKY_LANES - 1) / CHOLESKY_LANES, &p, cholesky_column);
        const size_t tiles = rows * (rows + 1) / 2;
        parallel_for(tiles, (tiles + CHOLESKY_LANES - 1) / CHOLESKY_LANES, &p, cholesky_update);
    }
    p.column = checked_malloc((size_t)n * CHOLESKY_TILE * sizeof(double));
    for (p.first = (n - 1) / CHOLESKY_TILE * CHOLESKY_TILE; p.first >= 0; p.first -= CHOLESKY_TILE) {
        __LAPACK_int width = p.width = tile_width(&p, p.first);
        const int first = p.first + p.width, height = n - first;
        if (height) {
            for (int j = 0; j < p.width; ++j)
                memcpy(p.column + (size_t)j * n + first, cholesky_at(&p, first, p.first + j), (size_t)height * sizeof(double));
            const size_t rows = (height + CHOLESKY_TILE - 1) / CHOLESKY_TILE;
            parallel_for(rows, (rows + CHOLESKY_LANES - 1) / CHOLESKY_LANES, &p, cholesky_inverse_column);
        }
        dtrtri_("L", "N", &width, cholesky_at(&p, p.first, p.first), &lda, &info);
        check(!info, "gptq: tiled Hessian is singular (column %d, info %d)", p.first, (int)info);
    }
    free(p.column);
}

// The upper Cholesky factor U of h^-1 (h^-1 = U^T U), row-major, after GPTQ's dampening of h. With J the order
// reversal, J h J = L L^T gives h = R R^T for the upper R = J L J, so h^-1 = R^-T R^-1 and U = R^-1 = J L^-1 J: one
// factorization and one triangular inverse, instead of factor, invert, factor the inverse (half the flops, and no
// explicit inverse to factor). The factor with a positive diagonal is unique: the same U up to rounding.
static float *inverse_cholesky(double *h, size_t n)
{
    double mean = 0;
    for (size_t i = 0; i < n; ++i) mean += h[i * n + i];
    mean /= n;
    double *b = checked_malloc(n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i)  // b = J (h + damping) J, symmetric: the same in either order
        for (size_t j = 0; j < n; ++j) b[i * n + j] = h[(n - 1 - i) * n + n - 1 - j] + (i == j ? 0.01 * mean : 0);
    if (n >= 2 * CHOLESKY_TILE && tiled_cholesky()) {
        cholesky_tiles(b, (int)n);
    } else {
        __LAPACK_int size = (__LAPACK_int)n, info;
        dpotrf_("L", &size, b, &size, &info);
        check(!info, "gptq: Hessian is not positive definite (%d)", (int)info);
        dtrtri_("L", "N", &size, b, &size, &info);
        check(!info, "gptq: Hessian is singular (%d)", (int)info);
    }
    float *u = checked_malloc(n * n * sizeof(float));
    for (size_t i = 0; i < n; ++i)  // U(i, j) = L^-1(n-1-i, n-1-j), column-major (p, q) at b[p + q n]
        for (size_t j = 0; j < n; ++j) u[i * n + j] = j >= i ? (float)b[(n - 1 - i) + (n - 1 - j) * n] : 0;
    free(b);
    return u;
}

enum { GPTQ_BLOCK = 128, GPTQ_ROWS = 32 };

struct gptq_job {
    float *w, *errors;
    const float *u;
    size_t rows, n, i1, width;
    unsigned levels;
    const float *units;
    uint8_t *codes;
    float *offsets, *scales;
    const float *table;  // the table format's levels (levels + 1, ascending), or NULL for the group grids
    bool ternary;        // WIDTH_TERNARY: symmetric grids, offset = -scale (levels 2)
};

void header_round(float unit, float *offset, float *scale, bool cover)
{
    float code = cover ? ceilf(*scale / unit) : rintf(*scale / unit);
    code = fminf(fmaxf(code, 1), 255);
    float zero = rintf(-2 * *offset / (code * unit));  // in half steps
    while (fabsf(zero) > 127 && code < 255) zero = rintf(-2 * *offset / (++code * unit));
    zero = fminf(fmaxf(zero, -127), 127);
    *scale = code * unit;
    *offset = -(zero * 0.5f) * *scale;
}

struct units_job { const float *w; size_t n; unsigned bits; float *units; };

static void units_range(const void *context, size_t begin, size_t end)
{
    const struct units_job *j = context;
    const float *w = j->w;
    const size_t n = j->n;
    const unsigned bits = j->bits;
    float *units = j->units;
    for (size_t r = begin; r < end; ++r) {
        float top = 0;
        if (bits == WIDTH_TERNARY) {  // the largest magnitude at code 255 (scale ~ max |w|), plus 10%
            for (size_t c = 0; c < n; ++c) top = fmaxf(top, fabsf(w[r * n + c]));
            units[r] = (float)(_Float16)(1.1f * top / 255);
            if (!(units[r] > 0)) units[r] = 0x1p-24f;
            continue;
        }
        const unsigned levels = (1u << bits) - 1;
        for (size_t g = 0; g < n; g += QUANT_GROUP) {
            float lo = w[r * n + g], hi = lo;
            for (size_t j = 1; j < QUANT_GROUP; ++j) lo = fminf(lo, w[r * n + g + j]), hi = fmaxf(hi, w[r * n + g + j]);
            const float span = levels > 63 ? fmaxf(hi - lo, fabsf(lo) * levels / 63.5f) : hi - lo;
            top = fmaxf(top, span);
        }
        // the widest group's step at code 255, with room for the error GPTQ feeds forward; FP16, as stored
        const float need = 1.1f * top / levels / 255;
        float unit = (float)(_Float16)need;
        if (levels > 63 && need > 0 && unit < need) {
            const _Float16 h = (_Float16)unit;
            uint16_t bits16;
            memcpy(&bits16, &h, sizeof(bits16));
            if (bits16 < 0x7bffu) {  // step to the next finite positive FP16 value (handles subnormals and +0.0)
                ++bits16;
                _Float16 up;
                memcpy(&up, &bits16, sizeof(up));
                unit = (float)up;
            }
        }
        units[r] = unit > 0 ? unit : 0x1p-24f;
    }
}

float *header_units(const float *w, size_t rows, size_t n, unsigned bits)
{
    float *units = checked_malloc(rows * sizeof(float));
    parallel_for(rows, 64, &(struct units_job){w, n, bits, units}, units_range);
    return units;
}

// The grid of the group v (QUANT_GROUP values, GPTQ's current ones) with the least rounding error weighted by GPTQ's
// cost of each column (1 / U_cc^2): the min-max range shrunk about its middle by each clip factor, headers rounded as
// stored. Clipping the extremes gives the other values finer steps; the offline check of the audit (round to nearest)
// measured -18% error at 3 bits and -7% at 4.
static void clip_grid(const float *v, const float *cost, unsigned levels, float unit, float *lo, float *scale)
{
    static const float clips[] = {1, 0.95f, 0.9f, 0.85f, 0.8f, 0.75f, 0.7f, 0.65f};
    float low = v[0], high = v[0];
    for (size_t j = 1; j < QUANT_GROUP; ++j) low = fminf(low, v[j]), high = fmaxf(high, v[j]);
    enum { CLIPS = sizeof(clips) / sizeof(*clips) };
    float l[CLIPS], s[CLIPS];
    double error[CLIPS] = {0};
    for (size_t k = 0; k < CLIPS; ++k) {
        const float half = (high - low) / 2 * clips[k];
        l[k] = (low + high) / 2 - half, s[k] = 2 * half / levels;
        header_round(unit, l + k, s + k, true);
    }
    for (size_t j = 0; j < QUANT_GROUP; ++j)  // the candidates' sums side by side, each in its own order
        for (size_t k = 0; k < CLIPS; ++k) {
            const float d = v[j] - (fminf(fmaxf(rintf((v[j] - l[k]) / s[k]), 0), levels) * s[k] + l[k]);
            error[k] += (double)d * d * cost[j];
        }
    double best = INFINITY;
    for (size_t k = 0; k < CLIPS; ++k)
        if (error[k] < best) best = error[k], *lo = l[k], *scale = s[k];
}

// The ternary grid of the group v: values {-s, 0, s} (codes 0..2, zero at the middle), s a share of the largest
// magnitude rounded to the header grid, the one with the least cost-weighted rounding error. Ternary's best s lies
// lower than a min-max grid's (the threshold is s/2), hence the wider set of shares.
static void ternary_grid(const float *v, const float *cost, float unit, float *lo, float *scale)
{
    // Sixteen shares, a superset of the earlier eight (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.42, 0.35): the group's error never rises.
    static const float shares[] = {1, 0.95f, 0.9f, 0.85f, 0.8f, 0.75f, 0.7f, 0.65f, 0.6f, 0.55f, 0.5f, 0.46f, 0.42f, 0.385f, 0.35f, 0.3f};
    enum { SHARES = sizeof(shares) / sizeof(*shares) };
    float top = 0, s[SHARES];
    for (size_t j = 0; j < QUANT_GROUP; ++j) top = fmaxf(top, fabsf(v[j]));
    double error[SHARES] = {0};
    for (size_t k = 0; k < SHARES; ++k) s[k] = fminf(fmaxf(rintf(top * shares[k] / unit), 1), 255) * unit;
    for (size_t j = 0; j < QUANT_GROUP; ++j)
        for (size_t k = 0; k < SHARES; ++k) {
            const float d = v[j] - (fminf(fmaxf(rintf(v[j] / s[k] + 1), 0), 2) - 1) * s[k];
            error[k] += (double)d * d * cost[j];
        }
    double best = INFINITY;
    for (size_t k = 0; k < SHARES; ++k)
        if (error[k] < best) best = error[k], *scale = s[k], *lo = -s[k];
}

// One block of columns [i1, i1 + width) for GPTQ_ROWS rows: each row only depends on itself and U.
static void gptq_rows(void *context, size_t chunk)
{
    const struct gptq_job *job = context;
    const size_t n = job->n, groups = n / QUANT_GROUP;
    float part[GPTQ_BLOCK], cost[GPTQ_BLOCK];
    for (size_t i = 0; i < job->width; ++i) {
        const float d = job->u[(job->i1 + i) * (n + 1)];
        cost[i] = 1 / (d * d);
    }
    for (size_t r = chunk * GPTQ_ROWS; r < job->rows && r < (chunk + 1) * GPTQ_ROWS; ++r) {
        memcpy(part, job->w + r * n + job->i1, job->width * sizeof(float));
        float lo = 0, scale = 1;
        for (size_t i = 0; i < job->width; ++i) {
            const size_t c = job->i1 + i;
            if (job->table) {  // the nearest level: count the midpoints below the value
                const float *t = job->table, x = part[i] / job->units[r];
                unsigned code = 0;
                while (code < job->levels && x > 0.5f * (t[code] + t[code + 1])) ++code;
                job->codes[r * n + c] = (uint8_t)code;
                const float *u = job->u + c * n + job->i1, error = (part[i] - job->units[r] * t[code]) / u[i];
                for (size_t j = i; j < job->width; ++j) part[j] -= error * u[j];
                job->errors[r * GPTQ_BLOCK + i] = error;
                continue;
            }
            if (c % QUANT_GROUP == 0) {
                if (job->ternary) ternary_grid(part + i, cost + i, job->units[r], &lo, &scale);
                else clip_grid(part + i, cost + i, job->levels, job->units[r], &lo, &scale);
                job->offsets[r * groups + c / QUANT_GROUP] = lo;
                job->scales[r * groups + c / QUANT_GROUP] = scale;
            }
            const float value = part[i], code = fminf(fmaxf(rintf((value - lo) / scale), 0), job->levels);
            job->codes[r * n + c] = (uint8_t)code;
            const float *u = job->u + c * n + job->i1, error = (value - (code * scale + lo)) / u[i];
            for (size_t j = i; j < job->width; ++j) part[j] -= error * u[j];
            job->errors[r * GPTQ_BLOCK + i] = error;
        }
    }
}

// The block update of GPTQ_UPDATE_ROWS rows: one single-threaded product per row range, each output row owned by one.
enum { GPTQ_UPDATE_ROWS = 256 };
static void gptq_update(void *context, size_t chunk)
{
    const struct gptq_job *job = context;
    const size_t n = job->n, rest = job->i1 + job->width, r0 = chunk * GPTQ_UPDATE_ROWS;
    const size_t R = job->rows - r0 < GPTQ_UPDATE_ROWS ? job->rows - r0 : GPTQ_UPDATE_ROWS;
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)(n - rest), (int)job->width, -1,
                job->errors + r0 * GPTQ_BLOCK, GPTQ_BLOCK, job->u + job->i1 * n + rest, (int)n, 1, job->w + r0 * n + rest, (int)n);
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
}

// GPTQ of w (rows x columns, rotated, dead inputs zeroed) with the factor U: columns are quantized in order and each
// rounding error is pushed onto the columns not yet quantized. table NULL: group grids (offsets, scales out); else the
// table format, value = unit x table[code].
static void gptq(float *w, size_t rows, size_t n, const float *u, unsigned bits, const float *units, uint8_t *codes,
                 float *offsets, float *scales, const float *table)
{
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: see the note above repair()
    const double start = seconds();
    const bool ternary = bits == WIDTH_TERNARY && !table;
    struct gptq_job job = {w, checked_malloc(rows * GPTQ_BLOCK * sizeof(float)), u, rows, n, 0, 0,
                           ternary ? 2 : (1u << bits) - 1, units, codes, offsets, scales, table, ternary};
    for (job.i1 = 0; job.i1 < n; job.i1 += GPTQ_BLOCK) {
        job.width = n - job.i1 < GPTQ_BLOCK ? n - job.i1 : GPTQ_BLOCK;
        apply((rows + GPTQ_ROWS - 1) / GPTQ_ROWS, &job, gptq_rows);
        if (job.i1 + job.width < n)  // w[:, rest:] -= errors U[i1:rest, rest:], row ranges in parallel
            apply((rows + GPTQ_UPDATE_ROWS - 1) / GPTQ_UPDATE_ROWS, &job, gptq_update);
    }
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    free(job.errors);
    timers[TIME_GPTQ] += seconds() - start;
}

enum { REPAIR_ROWS = 64 };

struct repair_job {
    const double *oo;        // G x G, the offset-offset block of M^T H M (the same for every row)
    const double *ss, *so;   // this chunk: the scale-scale and scale-offset blocks, [group a][group b][row] (NULL: identity)
    const float *g;          // this chunk: H W^T (n x R)
    size_t n, r0, R;
    const uint8_t *codes;
    float *units, *offsets, *scales;
    bool search;             // try other row units (refit_headers)
    double *objective;       // rows x 3 or NULL (refit_headers)
    bool ternary;            // WIDTH_TERNARY: offset = -scale, the scales alone refit (G x G)
};

enum { UNIT_CANDIDATES = 8 };  // the old unit and 7 from the refit

// a (p x p, symmetric positive definite, row-major) x = b, in place: a gets its Cholesky factor, b the solution.
static bool cholesky_solve(double *a, double *b, size_t p)
{
    for (size_t j = 0; j < p; ++j) {
        double d = a[j * p + j];
        for (size_t k = 0; k < j; ++k) d -= a[j * p + k] * a[j * p + k];
        if (!(d > 0)) return false;
        a[j * p + j] = d = sqrt(d);
        size_t i = j + 1;
        for (; i + 4 <= p; i += 4) {  // four rows' sums side by side, each still over k in order
            const double *x = a + j * p, *r0 = a + i * p, *r1 = r0 + p, *r2 = r1 + p, *r3 = r2 + p;
            double v0 = r0[j], v1 = r1[j], v2 = r2[j], v3 = r3[j];
            for (size_t k = 0; k < j; ++k) v0 -= r0[k] * x[k], v1 -= r1[k] * x[k], v2 -= r2[k] * x[k], v3 -= r3[k] * x[k];
            a[i * p + j] = v0 / d, a[(i + 1) * p + j] = v1 / d, a[(i + 2) * p + j] = v2 / d, a[(i + 3) * p + j] = v3 / d;
        }
        for (; i < p; ++i) {
            double v = a[i * p + j];
            for (size_t k = 0; k < j; ++k) v -= a[i * p + k] * a[j * p + k];
            a[i * p + j] = v / d;
        }
    }
    for (size_t i = 0; i < p; ++i) {
        for (size_t k = 0; k < i; ++k) b[i] -= a[i * p + k] * b[k];
        b[i] /= a[i * p + i];
    }
    for (size_t i = p; i-- > 0;) {
        for (size_t k = i + 1; k < p; ++k) b[i] -= a[k * p + i] * b[k];
        b[i] /= a[i * p + i];
    }
    return true;
}

// theta^T a theta - 2 theta^T b (a: p x p).
static double objective(const double *a, const double *b, const double *theta, size_t p)
{
    double f = 0;
    for (size_t i = 0; i < p; ++i) {
        double row = 0;
        for (size_t j = 0; j < p; ++j) row += a[i * p + j] * theta[j];
        f += theta[i] * (row - 2 * b[i]);
    }
    return f;
}

// Coordinate descent on the header grid from theta (rounded headers of unit u): per group, the scale code and the zero
// (half steps) move by one while that lowers f = theta^T a theta - 2 theta^T b (incrementally, through the gradient
// a theta - b). Rounding the continuous refit alone keeps only 20-45% of its gain on the 0.5B: the zero's half step is
// coarse against the moves the refit asks for. Returns f.
static double descend(const double *a, const double *b, float u, double *theta, size_t G, double f)
{
    const size_t P = 2 * G;
    double r[2 * QUANT_MAX_GROUPS];
    for (size_t i = 0; i < P; ++i) {
        r[i] = -b[i];
        for (size_t j = 0; j < P; ++j) r[i] += a[i * P + j] * theta[j];
    }
    for (int pass = 0; pass < 16; ++pass) {
        bool moved = false;
        for (size_t g = 0; g < G; ++g) {
            const double code = rint(theta[g] / u), zero = rint(-2 * theta[G + g] / theta[g]);
            double best = 0, ds = 0, dz = 0;
            for (int c = -1; c <= 1; ++c)
                for (int z = -1; z <= 1; ++z) {
                    if ((!c && !z) || code + c < 1 || code + c > 255 || fabs(zero + z) > 127) continue;
                    const double s = (double)((float)(code + c) * u), o = (double)(-((float)(zero + z) * 0.5f) * (float)s);
                    const double es = s - theta[g], eo = o - theta[G + g];
                    const double change = 2 * (es * r[g] + eo * r[G + g]) + es * es * a[g * P + g] +
                                          2 * es * eo * a[g * P + G + g] + eo * eo * a[(G + g) * P + G + g];
                    if (change < best) best = change, ds = es, dz = eo;
                }
            if (best < 0) {
                for (size_t i = 0; i < P; ++i) r[i] += ds * a[i * P + g] + dz * a[i * P + G + g];
                theta[g] += ds, theta[G + g] += dz, f += best, moved = true;
            }
        }
        if (!moved) break;
    }
    return f;
}

// For exact identity tables, H Q returns the integer codes unchanged. Only the matching scale-scale and scale-offset
// groups have nonzero terms. Keep the separately accumulated FP64 offset block from the prepared Hessian.
static void repair_identity_matrix(const struct repair_job *job, const uint8_t *code, double *a)
{
    const size_t G = job->n / QUANT_GROUP, P = 2 * G;
    memset(a, 0, P * P * sizeof(double));
    for (size_t g = 0; g < G; ++g) {
        double ss = 0, so = 0;
        for (size_t i = g * QUANT_GROUP; i < (g + 1) * QUANT_GROUP; ++i) {
            const double c = code[i];
            ss += c * c;
            so += c;
        }
        a[g * P + g] = ss;
        a[g * P + G + g] = a[(G + g) * P + g] = so;
        memcpy(a + (G + g) * P + G, job->oo + g * G, G * sizeof(double));
    }
}

// The matrices of REPAIR_BATCH rows from k (count of them) at once, a + b P^2 for row k + b.
enum { REPAIR_BATCH = 16 };
static void repair_dense_matrices(const struct repair_job *job, size_t k, size_t count, double *a)
{
    const size_t G = job->n / QUANT_GROUP, P = 2 * G, R = job->R;
    for (size_t ga = 0; ga < G; ++ga)
        for (size_t gb = 0; gb < G; ++gb) {
            const double *ss = job->ss + (ga * G + gb) * R + k, *so = job->so + (ga * G + gb) * R + k;
            for (size_t b = 0; b < count; ++b) {
                double *ab = a + b * P * P;
                ab[ga * P + gb] = ss[b];
                ab[ga * P + G + gb] = so[b];
                ab[(G + gb) * P + ga] = so[b];
                ab[(G + ga) * P + G + gb] = job->oo[ga * G + gb];
            }
        }
}

// Row r0 + k of the chunk with its matrix a (solved: P^2 of room). Plain C in a fixed order, so the result does not
// depend on the thread.
static void repair_row(const struct repair_job *job, size_t k, const double *a, double *solved)
{
    const size_t n = job->n, G = n / QUANT_GROUP, P = 2 * G, R = job->R;
    const uint8_t *code = job->codes + (job->r0 + k) * n;
    double b[2 * QUANT_MAX_GROUPS], theta[2 * QUANT_MAX_GROUPS], old[2 * QUANT_MAX_GROUPS];
    for (size_t ga = 0; ga < G; ++ga) {
        b[ga] = b[G + ga] = 0;
        for (size_t i = ga * QUANT_GROUP; i < (ga + 1) * QUANT_GROUP; ++i) {
            b[ga] += code[i] * (double)job->g[i * R + k];
            b[G + ga] += job->g[i * R + k];
        }
    }
    double trace = 0;
    for (size_t i = 0; i < P; ++i) trace += a[i * P + i];
    memcpy(solved, a, P * P * sizeof(double));
    for (size_t i = 0; i < P; ++i) solved[i * P + i] += 1e-9 * trace / P, theta[i] = b[i];
    float *scale = job->scales + (job->r0 + k) * G, *offset = job->offsets + (job->r0 + k) * G;
    float *unit = job->units + job->r0 + k;
    if (job->ternary) {  // theta = (s, -s): the reduced system T^T A T s = T^T b with T = [I; -I], at the row's unit
        double *reduced = solved, s[QUANT_MAX_GROUPS];
        for (size_t g = 0; g < G; ++g) {
            for (size_t h = 0; h < G; ++h)
                reduced[g * G + h] = a[g * P + h] - a[g * P + G + h] - a[(G + g) * P + h] + a[(G + g) * P + G + h];
            s[g] = b[g] - b[G + g];
        }
        double t = 0;
        for (size_t g = 0; g < G; ++g) t += reduced[g * G + g];
        for (size_t g = 0; g < G; ++g) reduced[g * G + g] += 1e-9 * t / G;
        for (size_t i = 0; i < G; ++i) old[i] = scale[i], old[G + i] = offset[i];
        if (cholesky_solve(reduced, s, G)) {
            for (size_t g = 0; g < G; ++g) {
                const float sc = fminf(fmaxf(rintf((float)s[g] / *unit), 1), 255) * *unit;
                theta[g] = sc, theta[G + g] = -sc;
            }
            if (objective(a, b, theta, P) < objective(a, b, old, P))
                for (size_t g = 0; g < G; ++g) scale[g] = (float)theta[g], offset[g] = (float)theta[G + g];
        }
        return;
    }
    if (cholesky_solve(solved, theta, P)) {
        // f(theta) = theta^T A theta - 2 theta^T b, for the rounded refit and for GPTQ's values. With search, the row
        // unit too (the widest refit scale at code 255, and coarser steps of 1/16), each rounding followed by descend.
        // Measured on the 0.5B: candidates around the old unit in steps of 1/512, or descending from the old codes, keep
        // a little more of the continuous gain (32% -> 35%) and leave the block errors and the C model unchanged.
        for (size_t i = 0; i < G; ++i) old[i] = scale[i], old[G + i] = offset[i];
        const double f_old = objective(a, b, old, P), f_continuous = objective(a, b, theta, P);
        double top = 0, f_best = INFINITY, best[2 * QUANT_MAX_GROUPS], rounded[2 * QUANT_MAX_GROUPS];
        for (size_t i = 0; i < G; ++i) top = fmax(top, theta[i]);
        float best_unit = *unit;
        for (int c = 0; c < (job->search ? UNIT_CANDIDATES : 1); ++c) {
            const float u = c ? (float)(_Float16)(top / 255 * (1 + (c - 1) / 16.0)) : *unit;
            if (!(u > 0)) continue;
            for (size_t i = 0; i < G; ++i) {
                float o = (float)theta[G + i], sc = (float)theta[i];
                header_round(u, &o, &sc, false);
                rounded[i] = sc, rounded[G + i] = o;
            }
            double f = objective(a, b, rounded, P);
            if (job->search) f = descend(a, b, u, rounded, G, f);
            if (f < f_best) f_best = f, best_unit = u, memcpy(best, rounded, P * sizeof(double));
        }
        if (f_best < f_old) {
            for (size_t i = 0; i < G; ++i) scale[i] = (float)best[i], offset[i] = (float)best[G + i];
            *unit = best_unit;
        }
        if (job->objective) {
            double *f = job->objective + 3 * (job->r0 + k);
            f[0] = f_old, f[1] = f_continuous, f[2] = fmin(f_best, f_old);
        }
    }
}

// The rows of batch `batch` of the chunk: their matrices, then each row's refit.
static void repair_batch(void *context, size_t batch)
{
    const struct repair_job *job = context;
    const size_t P = 2 * job->n / QUANT_GROUP, k = batch * REPAIR_BATCH;
    const size_t count = job->R - k < REPAIR_BATCH ? job->R - k : REPAIR_BATCH;
    double *a = checked_malloc((count + 1) * P * P * sizeof(double)), *solved = a + count * P * P;
    if (job->ss) repair_dense_matrices(job, k, count, a);
    for (size_t b = 0; b < count; ++b) {
        if (!job->ss) repair_identity_matrix(job, job->codes + (job->r0 + k + b) * job->n, a + b * P * P);
        repair_row(job, k + b, a + b * P * P, solved);
    }
    free(a);
}

// The products of one chunk of rows: group gb's blocks of the rows' matrices (gb < G) or g (gb == G, or the only product
// when ss is NULL). Each single-threaded call writes its own slice.
struct products_job { const float *w, *hf, *u, *cross; size_t n, r0, R; const float *q; double *ss, *so; float *g; };

static void repair_products(void *context, size_t gb)
{
    const struct products_job *j = context;
    const size_t n = j->n, R = j->R, G = n / QUANT_GROUP;
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    if (j->ss && gb < G) {
        // t = H[:, group gb] Q[group gb, rows], reduced against the codes of every group while it is in cache (n x R, 1 MB
        // at n = 4096; all groups' would be 64 MB). Every sum runs over the inputs i in order.
        float *t = checked_malloc(n * R * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)R, QUANT_GROUP, 1, j->hf + gb * QUANT_GROUP,
                    (int)n, j->q + gb * QUANT_GROUP * R, (int)R, 0, t, (int)R);
        for (size_t ga = 0; ga < G; ++ga) {
            double *restrict ss = j->ss + (ga * G + gb) * R, *restrict so = j->so + (ga * G + gb) * R;
            memset(ss, 0, R * sizeof(double)), memset(so, 0, R * sizeof(double));
            for (size_t i = ga * QUANT_GROUP; i < (ga + 1) * QUANT_GROUP; ++i) {
                const float *c = j->q + i * R, *ti = t + i * R, ui = j->u[i * G + gb];
                for (size_t k = 0; k < R; ++k) ss[k] += (double)c[k] * (double)ti[k], so[k] += (double)c[k] * (double)ui;
            }
        }
        free(t);
    } else if (j->cross) {
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < R; ++k) j->g[i * R + k] = j->cross[(j->r0 + k) * n + i];
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)R, (int)n, 1, j->hf, (int)n, j->w + j->r0 * n,
                    (int)n, 0, j->g, (int)R);
    }
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
}

// Repair: with the codes fixed, the FP16 offsets and scales of a row that minimize (w - v)^T H (w - v), v the
// dequantized row. v = M theta with theta = (scales, offsets) of the row's G groups, so theta solves the 2G x 2G
// system (M^T H M) theta = M^T H w. GPTQ picked each group's grid from min and max before its error feedback; the
// refit moves the grids to where the fed-back weights ended up. A row keeps its GPTQ values unless the rounded refit
// is better. The products with H are single-threaded calls side by side, the per-row solves in parallel in plain C.
//
// Reproducible BLAS: Accelerate splits a long sum over as many threads as the machine offers at that moment, so a
// multi-threaded product with a large inner dimension can differ in its last bits from run to run, and sequential
// GPTQ amplifies that into different payloads. Products with a large inner dimension run single-threaded, and so does
// GPTQ's block update (inner dimension 128): where the split moved, a few edge rows came out different (one 4-row tile
// of the 1.5B's layer-0 down), and the 1.5B's IT perplexity went from +3.46% to +5.00% with the same widths.
// Multi-threaded LAPACK dpotri is not reproducible either at n = 8960 (the down matrices), even on an idle machine;
// single-threaded it is, and no slower: inverse_cholesky runs single-threaded too.
// refit_headers passes cross (rows x n: the target's cross moment, in place of w H) and search, and gets objective.
static void repair(const float *w, const struct prepared *p, size_t rows, const uint8_t *codes, float *units,
                   float *offsets, float *scales, const float *cross, bool search, double *objective, bool ternary)
{
    const size_t n = p->n, G = n / QUANT_GROUP;
    const float *hf = p->hf, *u = p->sums;
    const double *oo = p->oo;
    double products = seconds(), rows_seconds = 0;
    float *g = checked_malloc(n * REPAIR_ROWS * sizeof(float));
    double *ss = p->repair_identity ? NULL : checked_malloc(2 * G * G * REPAIR_ROWS * sizeof(double));
    double *so = ss ? ss + G * G * REPAIR_ROWS : NULL;
    float *q = ss ? checked_malloc(n * REPAIR_ROWS * sizeof(float)) : NULL;  // the chunk's codes, input-major (n x R)
    for (size_t r0 = 0; r0 < rows; r0 += REPAIR_ROWS) {
        const size_t R = rows - r0 < REPAIR_ROWS ? rows - r0 : REPAIR_ROWS;
        for (size_t k = 0; q && k < R; ++k)
            for (size_t i = 0; i < n; ++i) q[i * R + k] = codes[(r0 + k) * n + i];
        struct products_job products_job = {w, hf, u, cross, n, r0, R, q, ss, so, g};
        apply(ss ? G + 1 : 1, &products_job, repair_products);
        struct repair_job job = {oo, ss, so, g, n, r0, R, codes, units, offsets, scales, search, objective, ternary};
        const double t0 = seconds();
        apply((R + REPAIR_BATCH - 1) / REPAIR_BATCH, &job, repair_batch);
        rows_seconds += seconds() - t0;
    }
    free(ss), free(g), free(q);
    timers[TIME_REPAIR_PRODUCTS] += seconds() - products - rows_seconds, timers[TIME_REPAIR_ROWS] += rows_seconds;
}

struct values_job { const uint8_t *codes; const float *offsets, *scales; size_t n; float *values; };

static void values_range(const void *context, size_t begin, size_t end)
{
    const struct values_job *j = context;
    const size_t n = j->n, groups = n / QUANT_GROUP;
    for (size_t r = begin; r < end; ++r)
        for (size_t c = 0; c < n; ++c) {
            const size_t g = r * groups + c / QUANT_GROUP;
            j->values[r * n + c] = j->codes[r * n + c] * j->scales[g] + j->offsets[g];
        }
}

static void half_range(const void *context, size_t begin, size_t end)
{
    float *values = (float *)context;
    for (size_t i = begin; i < end; ++i) values[i] = (float)(_Float16)values[i];
}

// The repair's tables, from the rotated h.
static bool repair_tables_identity(const struct prepared *p, size_t n, size_t groups)
{
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j)
            if (p->hf[i * n + j] != (float)(i == j)) return false;
        for (size_t g = 0; g < groups; ++g)
            if (p->sums[i * groups + g] != (float)(g == i / QUANT_GROUP)) return false;
    }
    return true;
}

static void repair_tables(const double *h, size_t n, struct prepared *p)
{
    const size_t G = n / QUANT_GROUP;
    p->hf = checked_malloc(n * n * sizeof(float)), p->sums = checked_malloc(n * G * sizeof(float));
    p->oo = calloc(G * G, sizeof(double));
    check(p->oo != NULL, "out of memory");
    for (size_t i = 0; i < n; ++i)
        for (size_t gb = 0; gb < G; ++gb) {
            double sum = 0;
            for (size_t j = gb * QUANT_GROUP; j < (gb + 1) * QUANT_GROUP; ++j) sum += h[i * n + j];
            p->sums[i * G + gb] = (float)sum;
            p->oo[i / QUANT_GROUP * G + gb] += sum;
        }
    for (size_t i = 0; i < n * n; ++i) p->hf[i] = (float)h[i];
    p->repair_identity = repair_tables_identity(p, n, G);
}

void refit_headers(const double *h, const float *cross, size_t n, size_t rows, const uint8_t *codes, float *units,
                   float *offsets, float *scales, double *objective)
{
    check(n % QUANT_GROUP == 0 && n / QUANT_GROUP <= QUANT_MAX_GROUPS, "refit: %zu columns", n);
    struct prepared p = {.n = n};
    repair_tables(h, n, &p);
    repair(NULL, &p, rows, codes, units, offsets, scales, cross, true, objective, false);
    quant_prepared_free(&p);
}

void dequantize(const uint8_t *codes, const float *offsets, const float *scales, size_t rows, size_t n,
                const struct rotation *rotation, float *values)
{
    parallel_for(rows, 64, &(struct values_job){codes, offsets, scales, n, values}, values_range);
    if (rotation) {
        const double t0 = seconds();
        unrotate_rows(rotation, values, rows);
        timers[TIME_ROTATION] += seconds() - t0;
    }
    parallel_for(rows * n, 1 << 16, values, half_range);
}

void quant_prepare(double *h, size_t n, const struct rotation *rotation, struct prepared *p)
{
    const double start = seconds();
    check(n % QUANT_GROUP == 0, "gptq: %zu columns is not a multiple of the group (%d)", n, QUANT_GROUP);
    const size_t G = n / QUANT_GROUP;
    check(G <= QUANT_MAX_GROUPS, "repair: %zu groups", G);
    memset(p, 0, sizeof(*p));
    p->n = n;
    if (rotation) {
        check(rotation->n == n, "quantize: rotation of %zu for %zu columns", rotation->n, n);
        p->rotation = *rotation;
        p->rotation.signs = checked_malloc(n * sizeof(float));
        memcpy(p->rotation.signs, rotation->signs, n * sizeof(float));
        rotate_hessian(rotation, h);
        timers[TIME_ROTATION] += seconds() - start;
    }
    repair_tables(h, n, p);
    // GPTQ's factor; inputs that are always zero get a unit diagonal (their weights do not matter: zeroed in the run).
    p->dead = checked_malloc(n * sizeof(bool));
    for (size_t j = 0; j < n; ++j)
        if ((p->dead[j] = h[j * n + j] == 0)) h[j * n + j] = 1;
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: see the note above repair()
    const double factor = seconds();
    p->u = inverse_cholesky(h, n);
    timers[TIME_FACTOR] += seconds() - factor;
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    timers[TIME_PREPARE] += seconds() - start;
}

size_t quant_prepare_bytes(size_t n)
{
    const size_t panel = n >= 2 * CHOLESKY_TILE && tiled_cholesky() ? n * CHOLESKY_TILE * sizeof(double) : 0;
    return n * n * (2 * sizeof(float) + sizeof(double)) + n * (n / QUANT_GROUP) * sizeof(float) + n * sizeof(float) + panel;
}

enum { REFINE_ROWS = 32, REFINE_SWEEPS = 8 };

size_t quantize_prepared_bytes(size_t rows, size_t n)
{
    const size_t blocks = (n / QUANT_GROUP) * (n / QUANT_GROUP) * sizeof(double);
    const size_t refine = joint_rounds() ? rows * (n + 2 * n / QUANT_GROUP * sizeof(float) + 2 * sizeof(double))
                                           + 16 * 2 * REFINE_ROWS * n * sizeof(float) : 0;
    return rows * n * (1 + sizeof(float)) + rows * (2 * n / QUANT_GROUP + 1 + GPTQ_BLOCK) * sizeof(float)
           + (2 + 16) * n * REPAIR_ROWS * sizeof(float) + 2 * REPAIR_ROWS * blocks  // 16 repair products or batches at once
           + 16 * (REPAIR_BATCH + 1) * 4 * blocks + refine;
}

void quant_prepared_free(struct prepared *p)
{
    free(p->rotation.signs), free(p->hf), free(p->sums), free(p->oo), free(p->dead), free(p->u);
    memset(p, 0, sizeof(*p));
}

// ---- Joint refinement of codes and headers (MODELC_JOINT_REFINE=K rounds; the stored format does not change) ----

struct refine_job {
    const float *w, *hf;
    size_t rows, n;
    unsigned levels, sweeps;  // sweeps 0: only the errors
    float ridge;
    uint8_t *codes;
    const float *offsets, *scales;
    double *errors;           // per row, e H e^T before the sweeps, e = w - v
};

// Coordinate descent on the codes of REFINE_ROWS rows, headers fixed. Moving code i by k steps changes e_i by -k scale,
// so the best k is the rounded minimum of a parabola read from the gradient g = e H; a move adds one row of H to g.
static void refine_rows(void *context, size_t chunk)
{
    const struct refine_job *j = context;
    const size_t n = j->n, G = n / QUANT_GROUP, r0 = chunk * REFINE_ROWS;
    const size_t R = j->rows - r0 < REFINE_ROWS ? j->rows - r0 : REFINE_ROWS;
    float *errors = checked_malloc(2 * R * n * sizeof(float)), *gradients = errors + R * n;
    for (size_t r = 0; r < R; ++r)
        for (size_t i = 0; i < n; ++i) {
            const size_t at = (r0 + r) * n + i, group = (r0 + r) * G + i / QUANT_GROUP;
            errors[r * n + i] = j->w[at] - (j->codes[at] * j->scales[group] + j->offsets[group]);
        }
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: see the note above repair()
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)n, (int)n, 1, errors, (int)n, j->hf, (int)n, 0,
                gradients, (int)n);
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    for (size_t r = 0; r < R; ++r) {
        float *restrict e = errors + r * n, *restrict g = gradients + r * n;
        const float *scales = j->scales + (r0 + r) * G;
        uint8_t *code = j->codes + (r0 + r) * n;
        double f = 0;
        for (size_t i = 0; i < n; ++i) f += (double)e[i] * g[i];
        j->errors[r0 + r] = f;
        bool moved = true;
        for (unsigned sweep = 0; moved && sweep < j->sweeps; ++sweep) {
            moved = false;
            for (size_t i = 0; i < n; ++i) {
                const float *restrict h = j->hf + i * n;
                if (!(h[i] > 0)) continue;  // a dead input
                const float scale = scales[i / QUANT_GROUP], curve = h[i] + j->ridge, slope = g[i] + j->ridge * e[i];
                const float next = fminf(fmaxf(code[i] + rintf(slope / (scale * curve)), 0), j->levels);
                const float d = (next - code[i]) * scale;
                if (!(d * (d * curve - 2 * slope) < 0)) continue;
                for (size_t k = 0; k < n; ++k) g[k] -= d * h[k];
                e[i] -= d, code[i] = (uint8_t)next, moved = true;
            }
        }
    }
    free(errors);
}

// GPTQ fixes each code once, before the later columns are rounded and the repair moves the grids. A round moves the codes
// under the grids as they are now (refine_rows), then repairs the headers for the new codes. The code moves minimize e H e^T
// plus GPTQ's dampening (1% of the mean diagonal) times |e|^2, which generalizes better: on the 0.5B at 2-4 bits it costs
// about 0.5% of e H e^T on the calibration inputs and saves about 0.5% on held-out ones. A round can therefore raise
// e H e^T itself: a row whose final error is not below its error after the first repair gets those codes and headers back.
static void refine(const float *w, const struct prepared *p, size_t rows, unsigned bits, unsigned rounds, uint8_t *codes,
                   float *units, float *offsets, float *scales)
{
    const size_t n = p->n, G = n / QUANT_GROUP, chunks = (rows + REFINE_ROWS - 1) / REFINE_ROWS;
    uint8_t *old_codes = checked_malloc(rows * n);
    float *old_offsets = checked_malloc(2 * rows * G * sizeof(float)), *old_scales = old_offsets + rows * G;
    double *before = checked_malloc(2 * rows * sizeof(double)), *after = before + rows, trace = 0;
    memcpy(old_codes, codes, rows * n);
    memcpy(old_offsets, offsets, rows * G * sizeof(float)), memcpy(old_scales, scales, rows * G * sizeof(float));
    for (size_t i = 0; i < n; ++i) trace += p->hf[i * n + i];
    const bool ternary = bits == WIDTH_TERNARY;
    struct refine_job job = {w, p->hf, rows, n, ternary ? 2 : (1u << bits) - 1, REFINE_SWEEPS, (float)(0.01 * trace / n), codes,
                             offsets, scales, before};
    for (unsigned round = 0; round <= rounds; ++round) {  // the last pass only measures
        if (round == rounds) job.sweeps = 0;
        const double start = seconds();
        apply(chunks, &job, refine_rows);
        timers[TIME_GPTQ] += seconds() - start;
        job.errors = after;
        if (round < rounds) repair(w, p, rows, codes, units, offsets, scales, NULL, false, NULL, ternary);
    }
    for (size_t r = 0; r < rows; ++r)
        if (!(after[r] < before[r])) {  // the units did not change: the repair does not search them here
            memcpy(codes + r * n, old_codes + r * n, n);
            memcpy(offsets + r * G, old_offsets + r * G, G * sizeof(float));
            memcpy(scales + r * G, old_scales + r * G, G * sizeof(float));
        }
    free(old_codes), free(old_offsets), free(before);
}

void quantize_prepared(float *w, size_t rows, const struct prepared *p, unsigned bits, float *values, uint8_t *packed)
{
    if (bits & QUANT_TABLE) {
        quantize_table(w, rows, p, bits & ~QUANT_TABLE, values, packed);
        return;
    }
    check(bits >= 1 && bits <= 8, "gptq: %u bits", bits);  // 1: WIDTH_TERNARY
    const double start = seconds();
    const size_t n = p->n, groups = n / QUANT_GROUP;
    const struct rotation *rotation = p->rotation.signs ? &p->rotation : NULL;
    if (rotation) {
        rotate_rows(rotation, w, rows);
        timers[TIME_ROTATION] += seconds() - start;
    }
    uint8_t *codes = checked_malloc(rows * n);
    float *offsets = checked_malloc(rows * groups * sizeof(float)), *scales = checked_malloc(rows * groups * sizeof(float));
    float *units = header_units(w, rows, n, bits), *original = checked_malloc(rows * n * sizeof(float));
    memcpy(original, w, rows * n * sizeof(float));
    for (size_t j = 0; j < n; ++j)
        if (p->dead[j])
            for (size_t r = 0; r < rows; ++r) w[r * n + j] = 0;
    gptq(w, rows, n, p->u, bits, units, codes, offsets, scales, NULL);
    repair(original, p, rows, codes, units, offsets, scales, NULL, false, NULL, bits == WIDTH_TERNARY);
    const unsigned rounds = bits <= 4 ? joint_rounds() : 0;
    if (rounds) refine(original, p, rows, bits, rounds, codes, units, offsets, scales);
    free(original);
    if (packed) pack_matrix(codes, units, offsets, scales, rows, n, bits, packed);
    dequantize(codes, offsets, scales, rows, n, rotation, values);
    free(codes), free(offsets), free(scales), free(units);
    timers[TIME_QUANTIZE] += seconds() - start;
}

// ---- The table format: per row an FP16 unit, per matrix one FP16 table of 2^bits levels, value = unit x level. ----

enum { TABLE_ROWS = 4096, TABLE_SAMPLES = 1 << 20, TABLE_FIT_ROWS = 256 };

size_t quantize_table_bytes(size_t rows, size_t columns)
{
    const size_t elements = rows * columns;
    const size_t stride = elements > TABLE_SAMPLES ? elements / TABLE_SAMPLES : 1;
    const size_t samples = (rows + stride - 1) / stride * columns;
    return elements * (sizeof(float) + 2) + rows * (2 + GPTQ_BLOCK) * sizeof(float)
           + samples * (2 * sizeof(float) + 2 * sizeof(double))
           + 2 * TABLE_ROWS * columns * sizeof(float)
           + (2 * TABLE_FIT_ROWS * 16 * 16 + 2) * sizeof(double) + 16 * columns * sizeof(float);
}

struct level { float value, weight; };

static int by_level(const void *a, const void *b)
{
    const float x = ((const struct level *)a)->value, y = ((const struct level *)b)->value;
    return (x > y) - (x < y);
}

// Weighted Lloyd-Max levels t (K, ascending) of the values p (sorted here): weighted quantiles, then 200 steps, each
// reading the centroids from prefix sums.
static void lloyd(struct level *p, size_t count, unsigned K, float *t)
{
    qsort(p, count, sizeof(*p), by_level);
    double *sw = checked_malloc((count + 1) * sizeof(double)), *sv = checked_malloc((count + 1) * sizeof(double));
    sw[0] = sv[0] = 0;
    for (size_t i = 0; i < count; ++i) sw[i + 1] = sw[i] + p[i].weight, sv[i + 1] = sv[i] + (double)p[i].weight * p[i].value;
    for (unsigned k = 0; k < K; ++k) {
        const double target = sw[count] * (k + 0.5) / K;
        size_t lo = 0, hi = count;
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (sw[mid + 1] < target) lo = mid + 1;
            else hi = mid;
        }
        t[k] = p[lo < count ? lo : count - 1].value;
    }
    for (int step = 0; step < 200; ++step)
        for (size_t k = 0, start = 0; k < K; ++k) {
            size_t end = count;
            if (k + 1 < K) {  // the first value above the midpoint
                const float mid = 0.5f * (t[k] + t[k + 1]);
                size_t lo = start, hi = count;
                while (lo < hi) {
                    const size_t m = (lo + hi) / 2;
                    if (p[m].value <= mid) lo = m + 1;
                    else hi = m;
                }
                end = lo;
            }
            if (sw[end] - sw[start] > 0) t[k] = (float)((sv[end] - sv[start]) / (sw[end] - sw[start]));
            start = end;
        }
    free(sw), free(sv);
}

static void table_values(const uint8_t *codes, const float *table, const float *units, size_t rows, size_t n, float *v)
{
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < n; ++i) v[r * n + i] = units[r] * table[codes[r * n + i]];
}

// sum over rows of (w - v) h (w - v)^T, a chunk of rows at a time on this thread (single-threaded BLAS).
static double table_error(const float *w, const float *v, const float *hf, size_t rows, size_t n)
{
    float *d = checked_malloc(TABLE_ROWS * n * sizeof(float)), *dh = checked_malloc(TABLE_ROWS * n * sizeof(float));
    double sum = 0;
    for (size_t r0 = 0; r0 < rows; r0 += TABLE_ROWS) {
        const size_t R = rows - r0 < TABLE_ROWS ? rows - r0 : TABLE_ROWS;
        for (size_t i = 0; i < R * n; ++i) d[i] = w[r0 * n + i] - v[r0 * n + i];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)n, (int)n, 1, d, (int)n, hf, (int)n, 0, dh, (int)n);
        for (size_t i = 0; i < R * n; ++i) sum += (double)d[i] * dh[i];
    }
    free(d), free(dh);
    return sum;
}

// a[x][y] of the table refit for row r: unit^2 times the sum of h[i][j] over the columns i with code x and j with y.
struct gram_job { const uint8_t *codes; const float *hf, *units; size_t n, stride, rows; unsigned K; double *a; };

static void gram_rows(void *context, size_t chunk)
{
    const struct gram_job *j = context;
    const size_t n = j->n, K = j->K, r = chunk * j->stride;
    double *a = j->a + chunk * K * K;
    memset(a, 0, K * K * sizeof(double));
    if (r >= j->rows) return;
    float *hm = checked_malloc(n * K * sizeof(float));  // hm[i][y]: h[i][j] summed over the columns j with code y
    const uint8_t *c = j->codes + r * n;
    memset(hm, 0, n * K * sizeof(float));
    for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < n; ++k) hm[i * K + c[k]] += j->hf[i * n + k];
    const double s2 = (double)j->units[r] * j->units[r];
    for (size_t i = 0; i < n; ++i)
        for (size_t y = 0; y < K; ++y) a[c[i] * K + y] += s2 * hm[i * K + y];
    free(hm);
}

// The levels as integers in [-127, 127], which the runtime multiplies as int8 exactly: scaled so the largest magnitude is
// 127 and rounded, the units taking the scale back (FP16). false, and nothing changed, when rounding would merge or
// reorder two levels (GPTQ's nearest-level search needs them strictly ascending).
static bool table_integers(float *table, unsigned K, float *units, size_t rows)
{
    float peak = 0, next[16];
    for (unsigned k = 0; k < K; ++k) peak = fmaxf(peak, fabsf(table[k]));
    if (!(peak > 0) || !isfinite(peak)) return false;
    for (unsigned k = 0; k < K; ++k)
        if ((next[k] = rintf(table[k] * 127 / peak)), k && next[k] <= next[k - 1]) return false;
    memcpy(table, next, K * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        units[r] = (float)(_Float16)(units[r] * (peak / 127));
        if (!(units[r] > 0)) units[r] = 0x1p-24f;
    }
    return true;
}

// With the codes fixed, the least-squares units (every row, rounded to FP16), then the table (fitted on a stride of
// TABLE_FIT_ROWS rows: K unknowns), made integers (table_integers; a table that would not stay sorted is not taken).
static void table_refit(const float *w, const float *hf, size_t rows, size_t n, const uint8_t *codes, float *table, unsigned K,
                        float *units)
{
    float *tm = checked_malloc(TABLE_ROWS * n * sizeof(float)), *p = checked_malloc(TABLE_ROWS * n * sizeof(float));
    for (size_t r0 = 0; r0 < rows; r0 += TABLE_ROWS) {
        const size_t R = rows - r0 < TABLE_ROWS ? rows - r0 : TABLE_ROWS;
        for (size_t i = 0; i < R * n; ++i) tm[i] = table[codes[r0 * n + i]];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)n, (int)n, 1, tm, (int)n, hf, (int)n, 0, p, (int)n);
        for (size_t r = 0; r < R; ++r) {
            double a = 0, b = 0;
            for (size_t i = 0; i < n; ++i) a += (double)p[r * n + i] * w[(r0 + r) * n + i], b += (double)p[r * n + i] * tm[r * n + i];
            const float unit = (float)(_Float16)(a / b);
            if (a > 0 && b > 0 && unit > 0) units[r0 + r] = unit;
        }
    }
    free(tm), free(p);
    const size_t stride = rows > TABLE_FIT_ROWS ? rows / TABLE_FIT_ROWS : 1, fit = (rows + stride - 1) / stride;
    double c[16] = {0}, a[16 * 16] = {0}, *parts = checked_malloc(fit * K * K * sizeof(double));
    float *wh = checked_malloc(n * sizeof(float));
    for (size_t r = 0; r < rows; r += stride) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)n, 1, hf, (int)n, w + r * n, 1, 0, wh, 1);
        for (size_t i = 0; i < n; ++i) c[codes[r * n + i]] += (double)units[r] * wh[i];
    }
    free(wh);
    struct gram_job job = {codes, hf, units, n, stride, rows, K, parts};
    apply(fit, &job, gram_rows);
    for (size_t f = 0; f < fit; ++f)  // summed in order: the result does not depend on the threads
        for (size_t i = 0; i < K * K; ++i) a[i] += parts[f * K * K + i];
    free(parts);
    double trace = 0;
    for (unsigned k = 0; k < K; ++k) trace += a[k * K + k];
    for (unsigned k = 0; k < K; ++k) a[k * K + k] += 1e-9 * trace / K + 1e-30;
    __LAPACK_int size = (__LAPACK_int)K, one = 1, info;
    dposv_("L", &size, &one, a, &size, c, &size, &info);
    if (info) return;
    float next[16];
    for (unsigned k = 0; k < K; ++k) next[k] = (float)c[k];
    if (table_integers(next, K, units, rows)) memcpy(table, next, K * sizeof(float));
}

static void pack_table(const uint8_t *codes, const float *units, const float *table, size_t rows, size_t n, unsigned bits,
                       uint8_t *out);

double quantize_table(float *w, size_t rows, const struct prepared *p, unsigned bits, float *values, uint8_t *packed)
{
    check(bits >= 2 && bits <= 4, "table: %u bits", bits);
    const double start = seconds();
    const size_t n = p->n;
    const unsigned K = 1u << bits;
    // w, rotated, is the original the errors and refits read; the dead inputs are zeroed in each round's copy instead
    // (no second copy of the matrix: the word matrix's peak in the sensitivity). Every sum below reads a dead input as
    // the zero it was before: x + 0.0 == x.
    if (p->rotation.signs) rotate_rows(&p->rotation, w, rows);
    const float *original = w;
    float *work = checked_malloc(rows * n * sizeof(float));
    float *units = checked_malloc(rows * sizeof(float)), table[16];
    for (size_t r = 0; r < rows; ++r) {  // the row's RMS as its unit
        double sum = 0;
        for (size_t i = 0; i < n; ++i) sum += p->dead[i] ? 0.0 : (double)w[r * n + i] * w[r * n + i];
        units[r] = (float)(_Float16)sqrt(sum / n);
        if (!(units[r] > 0)) units[r] = 0x1p-24f;
    }
    // Levels: Lloyd-Max on the rows over their units, weighted by h's diagonal, on a stride of rows.
    const size_t stride = rows * n > TABLE_SAMPLES ? rows * n / TABLE_SAMPLES : 1;
    size_t count = 0;
    struct level *samples = checked_malloc(((rows + stride - 1) / stride) * n * sizeof(*samples));
    for (size_t r = 0; r < rows; r += stride)
        for (size_t i = 0; i < n; ++i) samples[count++] = (struct level){p->dead[i] ? 0.0f / units[r] : w[r * n + i] / units[r], p->hf[i * n + i] + 1e-30f};
    lloyd(samples, count, K, table);
    free(samples);
    if (!table_integers(table, K, units, rows)) {  // Lloyd's levels too close for 255 steps: evenly spaced ones
        for (unsigned k = 0; k < K; ++k) table[k] = -2 + 4.0f * k / (K - 1);
        table_integers(table, K, units, rows);
    }
    // Two rounds of GPTQ against the table, each followed by two refits of units and table; the best values are kept,
    // with their codes, units and table for the payload.
    uint8_t *codes = checked_malloc(rows * n), *best_codes = packed ? checked_malloc(rows * n) : NULL;
    float *best_units = packed ? checked_malloc(rows * sizeof(float)) : NULL, best_table[16];
    double best = INFINITY;
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: see the note above repair()
    for (int round = 0; round < 2; ++round) {
        memcpy(work, w, rows * n * sizeof(float));
        for (size_t j = 0; j < n; ++j)
            if (p->dead[j])
                for (size_t r = 0; r < rows; ++r) work[r * n + j] = 0;
        BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
        gptq(work, rows, n, p->u, bits, units, codes, NULL, NULL, table);
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        for (int fit = 0; fit <= 2; ++fit) {
            table_values(codes, table, units, rows, n, work);
            const double error = table_error(original, work, p->hf, rows, n);
            if (error < best) {
                best = error, memcpy(values, work, rows * n * sizeof(float));
                if (packed)
                    memcpy(best_codes, codes, rows * n), memcpy(best_units, units, rows * sizeof(float)),
                        memcpy(best_table, table, sizeof(table));
            }
            if (fit < 2) table_refit(original, p->hf, rows, n, codes, table, K, units);
        }
    }
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    if (packed) pack_table(best_codes, best_units, best_table, rows, n, bits, packed);
    if (p->rotation.signs) unrotate_rows(&p->rotation, values, rows);
    parallel_for(rows * n, 1 << 16, values, half_range);
    free(work), free(units), free(codes), free(best_codes), free(best_units);
    timers[TIME_QUANTIZE] += seconds() - start;
    return best;
}

void quantize_matrix(float *w, size_t rows, size_t n, double *h, unsigned bits, const struct rotation *rotation,
                     float *values, uint8_t *packed)
{
    struct prepared p;
    quant_prepare(h, n, rotation, &p);
    quantize_prepared(w, rows, &p, bits, values, packed);
    quant_prepared_free(&p);
}

void moment_product(const float *x, size_t count, size_t n, float *g)
{
    enum { TILE = 16 };  // the mirror, in tiles of cache lines
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: see the note above repair()
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)n, (int)count, 1, x, (int)n, 0, g, (int)n);
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    for (size_t top = 0; top < n; top += TILE)
        for (size_t left = top; left < n; left += TILE)
            for (size_t i = top; i < top + TILE && i < n; ++i)
                for (size_t j = left > i ? left : i + 1; j < left + TILE && j < n; ++j) g[j * n + i] = g[i * n + j];
}

void moment_sum(double *h, const float *g, size_t n)
{
    for (size_t i = 0; i < n * n; ++i) h[i] += g[i];
}

void moment_add(double *h, const float *x, size_t count, size_t n)
{
    const double start = seconds();
    float *g = checked_malloc(n * n * sizeof(float));
    moment_product(x, count, n, g);
    moment_sum(h, g, n);
    free(g);
    timers[TIME_MOMENTS] += seconds() - start;
}

double *moment_new(size_t n)
{
    double *h = calloc(n * n, sizeof(double));
    check(h != NULL, "out of memory");
    return h;
}

void moment_cross(double *c, const float *y, const float *x, size_t count, size_t rows, size_t n, float scale)
{
    float *g = checked_malloc(rows * n * sizeof(float));
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: a long inner dimension (repair)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)rows, (int)n, (int)count, scale, y, (int)rows, x, (int)n, 0, g, (int)n);
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    for (size_t i = 0; i < rows * n; ++i) c[i] += g[i];
    free(g);
}

void moment_scale(double *h, size_t n, size_t count)
{
    for (size_t i = 0; i < n * n; ++i) h[i] /= (double)count;
}

double *second_moment(const float *x, size_t count, size_t n)
{
    double *h = moment_new(n);
    moment_add(h, x, count, n);
    moment_scale(h, n, count);
    return h;
}

float *ridge_solve(double *h, double *c, size_t n, size_t rows, double samples)
{
    float *move = calloc(rows * n, sizeof(float));
    check(move != NULL, "out of memory");
    double trace = 0;
    for (size_t i = 0; i < n; ++i) trace += h[i * n + i];
    if (!(samples > 0) || !(trace > 0)) return move;  // no inputs: nothing to learn from
    const double ridge = COMPENSATE_RIDGE * (1 + (double)n / samples) * trace / (double)n;
    if (!isfinite(trace) || !isfinite(ridge)) return move;
    for (size_t i = 0; i < n; ++i) h[i * n + i] += ridge;
    __LAPACK_int order = (__LAPACK_int)n, count = (__LAPACK_int)rows, info;
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: see the note above repair()
    dposv_("U", &order, &count, h, &order, c, &order, &info);  // h is symmetric; c's rows are LAPACK's columns
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    check(info == 0, "compensation: dposv failed (%d)", (int)info);
    for (size_t i = 0; i < rows * n; ++i) {
        check(isfinite(c[i]), "compensation: non-finite solution");
        move[i] = (float)c[i];
    }
    return move;
}

void compensate_read(float *w, size_t rows, size_t n, const float *a)
{
    float *move = checked_malloc(rows * n * sizeof(float));
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows, (int)n, (int)n, 1, w, (int)n, a, (int)n, 0, move, (int)n);
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    for (size_t i = 0; i < rows * n; ++i) w[i] += move[i];
    free(move);
}

// The layout a width is stored in: WIDTH_TERNARY in the 2-bit one.
static unsigned layout(unsigned bits) { return bits == WIDTH_TERNARY ? 2 : bits; }

size_t pack_bytes(size_t rows, size_t columns, unsigned bits)
{
    if (bits & QUANT_TABLE) return TABLE_PREFIX + rows * (2 + columns * (bits & ~QUANT_TABLE) / 8);
    if (bits == WIDTH_PRUNED) return 0;
    if (bits == WIDTH_MX4) return rows * columns / 2 + rows * columns / 32;
    bits = layout(bits);
    return rows * (2 + (columns / QUANT_GROUP) * (2 + 8 * (size_t)bits));
}

static void nibbles(const uint8_t *v, int shift, uint8_t *out)
{
    for (int j = 0; j < 32; ++j) out[j] = (uint8_t)(((v[j] >> shift) & 15) | ((v[32 + j] >> shift) & 15) << 4);
}

static void crumbs(const uint8_t *v, int shift, uint8_t *out)
{
    for (int j = 0; j < 16; ++j)
        out[j] = (uint8_t)(((v[j] >> shift) & 3) | ((v[16 + j] >> shift) & 3) << 2 | ((v[32 + j] >> shift) & 3) << 4 |
                           ((v[48 + j] >> shift) & 3) << 6);
}

static void plane(const uint8_t *v, int shift, uint8_t *out)
{
    for (int j = 0; j < 8; ++j) {
        out[j] = 0;
        for (int i = 0; i < 4; ++i)
            for (int h = 0; h < 2; ++h) out[j] |= (uint8_t)(((v[16 * i + 8 * h + j] >> shift) & 1) << (2 * i + h));
    }
}

void pack_matrix(const uint8_t *codes, const float *units, const float *offsets, const float *scales, size_t rows,
                 size_t columns, unsigned bits, uint8_t *out)
{
    check(rows % 4 == 0, "pack: %zu rows is not a multiple of 4", rows);
    bits = layout(bits);
    check(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8, "pack: %u bits", bits);
    const size_t groups = columns / QUANT_GROUP, fields = 8 * (size_t)bits;
    uint8_t field[4][64];
    for (size_t tile = 0; tile < rows / 4; ++tile) {
        for (int r = 0; r < 4; ++r, out += 2) {
            const _Float16 unit = (_Float16)units[4 * tile + r];
            memcpy(out, &unit, 2);
        }
        for (size_t g = 0; g < groups; ++g) {
            for (int r = 0; r < 4; ++r) {  // the fields of each row of the tile
                const size_t row = 4 * tile + r, at = row * groups + g;
                const uint8_t *v = codes + row * columns + g * QUANT_GROUP;
                uint8_t *f = field[r];
                switch (bits) {
                case 8: memcpy(f, v, 64); break;
                case 6: nibbles(v, 0, f), crumbs(v, 4, f + 32); break;
                case 5: nibbles(v, 0, f), plane(v, 4, f + 32); break;
                case 4: nibbles(v, 0, f); break;
                case 3: crumbs(v, 0, f), plane(v, 2, f + 16); break;
                case 2: crumbs(v, 0, f); break;
                }
                const float scale = rintf(scales[at] / units[row]), zero = rintf(-2 * offsets[at] / scales[at]);
                check(scale >= 1 && scale <= 255 && fabsf(zero) <= 127, "pack: header out of range");
                out[r] = (uint8_t)scale;
                out[4 + r] = (uint8_t)(int8_t)zero;
            }
            out += 8;
            for (size_t c = 0; c < fields; c += 4)
                for (int r = 0; r < 4; ++r, out += 4) memcpy(out, field[r] + c, 4);
        }
    }
}

// values, or any of codes, units, offsets, scales (NULL: not wanted).
struct unpack_job { const uint8_t *packed; size_t columns; unsigned bits; float *values; uint8_t *codes; float *units, *offsets, *scales; };

static void unpack_tiles(const void *context, size_t begin, size_t end)
{
    const struct unpack_job *job = context;
    const unsigned bits = job->bits;
    const size_t columns = job->columns, groups = columns / QUANT_GROUP, fields = 8 * (size_t)bits;
    const uint8_t *packed = job->packed + begin * (8 + groups * (8 + 4 * fields));
    for (size_t tile = begin; tile < end; ++tile) {
        float units[4];
        for (int r = 0; r < 4; ++r, packed += 2) {
            _Float16 unit;
            memcpy(&unit, packed, 2);
            units[r] = (float)unit;
        }
        for (size_t g = 0; g < groups; ++g, packed += 8 + 4 * fields) {
            for (int r = 0; r < 4; ++r) {
                uint8_t f[64], v[64];
                for (size_t c = 0; c < fields; c += 4) memcpy(f + c, packed + 8 + 4 * c + 4 * r, 4);
                // nibbles(j) of the first field, crumbs(p, j) and plane(p, j) of the field at p (pack_matrix's layout)
#define NIBBLE(j) ((j) < 32 ? f[j] & 15 : f[(j) - 32] >> 4)
#define CRUMB(p, j) ((p)[(j) % 16] >> (2 * ((j) / 16)) & 3)
#define PLANE(p, j) ((p)[(j) % 8] >> (2 * ((j) / 16) + (j) / 8 % 2) & 1)
                for (int j = 0; j < 64; ++j)
                    switch (bits) {
                    case 8: v[j] = f[j]; break;
                    case 6: v[j] = (uint8_t)(NIBBLE(j) | CRUMB(f + 32, j) << 4); break;
                    case 5: v[j] = (uint8_t)(NIBBLE(j) | PLANE(f + 32, j) << 4); break;
                    case 4: v[j] = (uint8_t)NIBBLE(j); break;
                    case 3: v[j] = (uint8_t)(CRUMB(f, j) | PLANE(f + 16, j) << 2); break;
                    default: v[j] = (uint8_t)CRUMB(f, j); break;
                    }
#undef NIBBLE
#undef CRUMB
#undef PLANE
                // header_round's products: scale = code x unit, offset = -(zero / 2) x scale
                const float scale = (float)packed[r] * units[r], offset = -((float)(int8_t)packed[4 + r] * 0.5f) * scale;
                const size_t row = 4 * tile + r;
                if (job->codes) memcpy(job->codes + row * columns + g * QUANT_GROUP, v, 64);
                if (job->scales) job->scales[row * groups + g] = scale, job->offsets[row * groups + g] = offset;
                if (job->units && !g) job->units[row] = units[r];
                if (!job->values) continue;
                float *out = job->values + row * columns + g * QUANT_GROUP;
                for (int k = 0; k < 64; ++k) out[k] = v[k] * scale + offset;
            }
        }
    }
}

void unpack_matrix(const uint8_t *packed, size_t rows, size_t columns, unsigned bits, const struct rotation *rotation,
                   float *values)
{
    if (bits & QUANT_TABLE) {
        unpack_rows(packed, 0, rows, columns, bits, rotation, values);
        return;
    }
    if (bits == WIDTH_MX4) {  // the source's values exactly: no rotation, no FP16 rounding
        const uint8_t *scales = packed + rows * columns / 2;
        for (size_t i = 0; i < rows * columns; i += 2) {
            const float scale = ldexpf(1, (int)scales[i / 32] - 127);
            values[i] = E2M1[packed[i / 2] & 15] * scale, values[i + 1] = E2M1[packed[i / 2] >> 4] * scale;
        }
        return;
    }
    parallel_for(rows / 4, 16, &(struct unpack_job){packed, columns, layout(bits), values, NULL, NULL, NULL, NULL}, unpack_tiles);
    if (rotation) unrotate_rows(rotation, values, rows);
    parallel_for(rows * columns, 1 << 16, values, half_range);
}

void unpack_headers(const uint8_t *packed, size_t rows, size_t columns, unsigned bits, uint8_t *codes, float *units,
                    float *offsets, float *scales)
{
    check(!(bits & QUANT_TABLE), "unpack_headers: a table-format matrix has no group headers");
    parallel_for(rows / 4, 16, &(struct unpack_job){packed, columns, layout(bits), NULL, codes, units, offsets, scales}, unpack_tiles);
}

// T1: per tile the 4 units, then per group the 4 scale codes and the 256 codes (4 rows x 64, all 0..2) as 52 bytes of
// trits: bytes 16m + l (m < 3) hold trit vectors p = 5m + d (digit d < 5), the 4 tail bytes i trit vector 15 at lanes
// 4d + i (d < 4); trit vector p lane l is the code at crumb byte 16 (p / 4) + l, crumb p % 4, of the 2-bit group. A
// byte of digits t0..t4 (t0 the most significant) stores ceil(256 v / 243), v = sum t_d 3^(4 - d), so digit d is
// (uint8_t)(q 3^d) x 3 >> 8: two multiplies per 16 lanes in NEON (llama.cpp's TQ1_0 does the same).
enum { T1_GROUP = 4 + 52 };
static const uint8_t pow3[5] = {1, 3, 9, 27, 81};

size_t t1_bytes(size_t rows, size_t columns)
{
    return rows / 4 * (8 + columns / QUANT_GROUP * T1_GROUP);
}

static uint8_t trit_byte(const uint8_t *t, int digits)
{
    unsigned v = 0;
    for (int d = 0; d < 5; ++d) v = 3 * v + (d < digits ? t[d] : 0);
    return (uint8_t)((v * 256 + 242) / 243);
}

static uint8_t trit(uint8_t q, int d) { return (uint8_t)(((unsigned)(uint8_t)(q * pow3[d]) * 3) >> 8); }

void t1_pack(const uint8_t *packed, size_t rows, size_t columns, uint8_t *out)
{
    const size_t groups = columns / QUANT_GROUP;
    for (size_t tile = 0; tile < rows / 4; ++tile) {
        memcpy(out, packed, 8), out += 8, packed += 8;
        for (size_t g = 0; g < groups; ++g, packed += 72, out += T1_GROUP) {
            uint8_t t[16][16];  // trit vector p, lane l
            for (int p = 0; p < 16; ++p)
                for (int l = 0; l < 16; ++l) {
                    t[p][l] = packed[8 + 16 * (p / 4) + l] >> (2 * (p % 4)) & 3;
                    check(t[p][l] < 3, "t1: code 3 in a ternary matrix");
                }
            for (int r = 0; r < 4; ++r) check(packed[4 + r] == 2, "t1: zero %d in a ternary matrix", (int8_t)packed[4 + r]);
            memcpy(out, packed, 4);
            for (int m = 0; m < 3; ++m)
                for (int l = 0; l < 16; ++l) {
                    uint8_t d[5];
                    for (int k = 0; k < 5; ++k) d[k] = t[5 * m + k][l];
                    out[4 + 16 * m + l] = trit_byte(d, 5);
                }
            for (int i = 0; i < 4; ++i) {
                uint8_t d[4];
                for (int k = 0; k < 4; ++k) d[k] = t[15][4 * k + i];
                out[4 + 48 + i] = trit_byte(d, 4);
            }
        }
    }
}

void t1_unpack(const uint8_t *in, size_t rows, size_t columns, uint8_t *packed)
{
    const size_t groups = columns / QUANT_GROUP;
    for (size_t tile = 0; tile < rows / 4; ++tile) {
        memcpy(packed, in, 8), packed += 8, in += 8;
        for (size_t g = 0; g < groups; ++g, packed += 72, in += T1_GROUP) {
            memcpy(packed, in, 4);
            memset(packed + 4, 2, 4);
            memset(packed + 8, 0, 64);
            for (int p = 0; p < 16; ++p)
                for (int l = 0; l < 16; ++l) {
                    const uint8_t v = p < 15 ? trit(in[4 + 16 * (p / 5) + l], p % 5) : trit(in[4 + 48 + l % 4], l / 4);
                    packed[8 + 16 * (p / 4) + l] |= (uint8_t)(v << (2 * (p % 4)));
                }
        }
    }
}

// ---- The table format's payload (quant.h: QUANT_TABLE) ----

// Code of row r (of its panel), column c of a table-format panel's codes (after the 64 bytes of units).
static unsigned table_code(const uint8_t *codes, size_t n, unsigned bits, size_t r, size_t c)
{
    const size_t g = c / QUANT_GROUP, j = c % QUANT_GROUP;
    if (bits == 4) {
        const size_t e = 4 * r + j % 4;  // nibble e of block j / 4
        return codes[(g * 16 + j / 4) * 64 + e / 2] >> 4 * (e % 2) & 15;
    }
    const uint8_t *t = codes + (r / 4 * (n / QUANT_GROUP) + g) * 96;  // the tile's group: 6 chunks of 4 rows x 4 bytes
    const size_t row = r % 4;
#define FIELD(k) t[16 * ((k) / 4) + 4 * row + (k) % 4]  // byte k of the row's 24-byte field
    // crumbs(p, j) and plane(p, j) as unpack_tiles reads them, the plane at field byte 16
    return (FIELD(j % 16) >> (2 * (j / 16)) & 3) | (FIELD(16 + j % 8) >> (2 * (j / 16) + j / 8 % 2) & 1) << 2;
#undef FIELD
}

static void pack_table(const uint8_t *codes, const float *units, const float *table, size_t rows, size_t n, unsigned bits,
                       uint8_t *out)
{
    check(bits == 3 || bits == 4, "pack: table format at %u bits (3 or 4)", bits);
    check(rows % TABLE_PANEL == 0, "pack: the table format needs rows in multiples of %d (%zu)", TABLE_PANEL, rows);
    memset(out, 0, TABLE_PREFIX);
    for (unsigned k = 0; k < 1u << bits; ++k) {
        check(table[k] == rintf(table[k]) && fabsf(table[k]) <= 127, "pack: table level %g is not an int8", table[k]);
        out[k] = (uint8_t)(int8_t)table[k];
    }
    out += TABLE_PREFIX;
    const size_t groups = n / QUANT_GROUP, panel_bytes = TABLE_PANEL * (2 + n * bits / 8);
    for (size_t p = 0; p < rows / TABLE_PANEL; ++p, out += panel_bytes) {
        const uint8_t *v = codes + p * TABLE_PANEL * n;
        for (int r = 0; r < TABLE_PANEL; ++r) {
            const _Float16 unit = (_Float16)units[p * TABLE_PANEL + r];
            memcpy(out + 2 * r, &unit, 2);
        }
        uint8_t *c = out + 2 * TABLE_PANEL;
        memset(c, 0, panel_bytes - 2 * TABLE_PANEL);
        if (bits == 4) {
            for (size_t g = 0; g < groups; ++g)
                for (size_t b = 0; b < 16; ++b, c += 64)
                    for (unsigned e = 0; e < 128; ++e) c[e / 2] |= (uint8_t)(v[(e / 4) * n + g * QUANT_GROUP + 4 * b + e % 4] << 4 * (e % 2));
            continue;
        }
        for (int tile = 0; tile < TABLE_PANEL / 4; ++tile)
            for (size_t g = 0; g < groups; ++g) {
                uint8_t field[4][24];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t *row = v + (size_t)(4 * tile + r) * n + g * QUANT_GROUP;
                    crumbs(row, 0, field[r]), plane(row, 2, field[r] + 16);
                }
                for (int k = 0; k < 24; k += 4)
                    for (int r = 0; r < 4; ++r, c += 4) memcpy(c, field[r] + k, 4);
            }
    }
    // The codes read back as they were: the layout and table_code agree.
    for (size_t r = 0; r < rows; r += 7)
        for (size_t i = 0; i < n; i += 5)
            check(table_code(out - panel_bytes * (rows / TABLE_PANEL - r / TABLE_PANEL) + 2 * TABLE_PANEL, n, bits, r % TABLE_PANEL, i)
                      == codes[r * n + i], "pack: table layout mismatch");
}

// Rows [first, first + count) of a table-format matrix: unit x level, in the rotated basis.
struct table_job { const uint8_t *packed; size_t n, first; unsigned bits; float *values; };

static void table_rows(const void *context, size_t begin, size_t end)
{
    const struct table_job *j = context;
    const size_t n = j->n, panel_bytes = TABLE_PANEL * (2 + n * j->bits / 8);
    float level[16];
    for (unsigned k = 0; k < 16; ++k) level[k] = (float)(int8_t)j->packed[k];
    for (size_t i = begin; i < end; ++i) {
        const size_t row = j->first + i, r = row % TABLE_PANEL;
        const uint8_t *panel = j->packed + TABLE_PREFIX + row / TABLE_PANEL * panel_bytes;
        _Float16 h;
        memcpy(&h, panel + 2 * r, 2);
        const float unit = (float)h;
        for (size_t c = 0; c < n; ++c) j->values[i * n + c] = unit * level[table_code(panel + 2 * TABLE_PANEL, n, j->bits, r, c)];
    }
}

void unpack_rows(const uint8_t *packed, size_t first, size_t count, size_t columns, unsigned bits,
                 const struct rotation *rotation, float *values)
{
    if (bits & QUANT_TABLE) {
        parallel_for(count, 64, &(struct table_job){packed, columns, first, bits & ~QUANT_TABLE, values}, table_rows);
    } else {  // the whole tiles holding the rows, unpacked independently
        const size_t t0 = first / 4, t1 = (first + count + 3) / 4;
        float *tiles = checked_malloc((t1 - t0) * 4 * columns * sizeof(float));
        parallel_for(t1 - t0, 16, &(struct unpack_job){packed + t0 * (pack_bytes(4, columns, bits)), columns, layout(bits), tiles, NULL, NULL, NULL, NULL},
                     unpack_tiles);
        memcpy(values, tiles + (first - 4 * t0) * columns, count * columns * sizeof(float));
        free(tiles);
    }
    if (rotation) unrotate_rows(rotation, values, count);
    parallel_for(count * columns, 1 << 16, values, half_range);
}

bool table_offered(void)
{
    const char *v = getenv("MODELC_TABLE");
    return v && *v && strcmp(v, "0");
}

double quant_bytes(uint64_t elements, unsigned bits)
{
    if (bits & QUANT_TABLE) return elements * (double)(bits & ~QUANT_TABLE) / 8;  // no headers; the table: 16 bytes
    return elements * (double)bits / 8 + elements / (double)QUANT_GROUP * 2;  // the row units: weight_budget
}

double table_bytes(uint64_t rows, uint64_t columns, unsigned bits)
{
    return rows * (2 + columns * (double)bits / 8) + 2.0 * (1u << bits);
}

static double total_bytes(const double *bytes, size_t count, size_t options, const unsigned *choice)
{
    double sum = 0;
    for (size_t i = 0; i < count; ++i) sum += bytes[i * options + choice[i]];
    return sum;
}

static void pick(const double *cost, const double *bytes, size_t count, size_t options, double lambda, unsigned *choice)
{
    for (size_t i = 0; i < count; ++i) {
        unsigned best = 0;
        for (unsigned o = 1; o < options; ++o)
            if (cost[i * options + o] + lambda * bytes[i * options + o] < cost[i * options + best] + lambda * bytes[i * options + best])
                best = o;
        choice[i] = best;
    }
}

void allocate(const double *cost, const double *bytes, size_t count, size_t options, double budget, unsigned *choice)
{
    for (size_t i = 0; i < count; ++i) {  // the smallest option of each matrix
        choice[i] = 0;
        for (unsigned o = 1; o < options; ++o)
            if (bytes[i * options + o] < bytes[i * options + choice[i]]) choice[i] = o;
    }
    check(total_bytes(bytes, count, options, choice) <= budget, "allocate: %.0f bytes do not fit even at the smallest options",
          budget);
    double lo = 0, hi = 1e-3;
    for (pick(cost, bytes, count, options, hi, choice); total_bytes(bytes, count, options, choice) > budget;
         pick(cost, bytes, count, options, hi, choice))
        hi *= 2;
    for (int i = 0; i < 60; ++i) {
        const double mid = (lo + hi) / 2;
        pick(cost, bytes, count, options, mid, choice);
        if (total_bytes(bytes, count, options, choice) <= budget) hi = mid;
        else lo = mid;
    }
    pick(cost, bytes, count, options, hi, choice);
    for (;;) {  // spend the leftover bytes on the upgrades that save the most cost per byte
        const double spare = budget - total_bytes(bytes, count, options, choice);
        double best = -1;
        size_t which = 0;
        unsigned to = 0;
        for (size_t i = 0; i < count; ++i)
            for (unsigned o = 0; o < options; ++o) {
                const double *c = cost + i * options, *s = bytes + i * options;
                const double extra = s[o] - s[choice[i]], saving = c[choice[i]] - c[o];
                if (extra > 0 && extra <= spare && saving > 0 && saving / extra > best) best = saving / extra, which = i, to = o + 1;
            }
        if (!to) return;
        choice[which] = to - 1;
    }
}

void allocate_bits(const double *cost, const double *bytes, size_t count, double budget, unsigned *bits)
{
    allocate(cost, bytes, count, QUANT_WIDTHS, budget, bits);
    for (size_t i = 0; i < count; ++i) bits[i] += QUANT_MIN_BITS;
}

double *identity_moment(size_t n)
{
    double *h = calloc(n * n, sizeof(double));
    check(h != NULL, "out of memory");
    for (size_t i = 0; i < n; ++i) h[i * n + i] = 1;
    return h;
}
