#include "block.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../eval/eval.h"
#include "../frontend/corpus.h"
#include "../ir/composition.h"
#include "quant.h"

// Rows go in chunks of 16: the first FIT are fitted, the last is held out. Rows are read MARGIN tokens or more away from
// the gate rows (the Italian gate panel comes from the train split).
enum { CHUNK = 16, FIT = CHUNK - 1, MARGIN = 1024 };

// RECON_ROWS / 2 rows per language from its train split, evenly over the tiles of RECON_LENGTH tokens that keep clear of
// the gate rows.
static struct rows recon_rows(const struct model *m, const char *corpora)
{
    struct tokenizer *t = tokenizer_open_model(m);
    const size_t want = RECON_ROWS / LANGUAGES_PROSE;
    uint32_t *ids = checked_malloc((size_t)RECON_ROWS * RECON_LENGTH * sizeof(uint32_t));
    for (int lang = 0; lang < LANGUAGES_PROSE; ++lang) {
        size_t count, free_tiles = 0;
        uint32_t *tokens = corpus_tokens(t, corpora, language_names[lang], "train", &count);
        size_t *tiles = checked_malloc((count / RECON_LENGTH + 1) * sizeof(size_t));
        for (size_t first = 0; first + RECON_LENGTH <= count; first += RECON_LENGTH)
            if (!gate_near(lang, "train", count, first, RECON_LENGTH, MARGIN)) tiles[free_tiles++] = first;
        check(free_tiles >= want, "reconstruct: the %s train split has %zu free rows, %zu wanted", language_names[lang],
              free_tiles, want);
        for (size_t i = 0; i < want; ++i)
            memcpy(ids + (lang * want + i) * RECON_LENGTH, tokens + tiles[i * free_tiles / want], RECON_LENGTH * sizeof(uint32_t));
        free(tiles), free(tokens);
    }
    tokenizer_close(t);
    return (struct rows){ids, RECON_ROWS, RECON_LENGTH};
}

// RMS norm without a gain.
static void unit_norm(const float *x, size_t count, size_t width, float eps, float *y)
{
    for (size_t t = 0; t < count; ++t) {
        double sum = 0;
        for (size_t i = 0; i < width; ++i) sum += (double)x[t * width + i] * x[t * width + i];
        const float scale = (float)(1 / sqrt(sum / width + eps));
        for (size_t i = 0; i < width; ++i) y[t * width + i] = x[t * width + i] * scale;
    }
}

// k (n x p) += x^T y, x count x n and y count x p (y NULL: x^T x): one float product on this thread, summed in double.
static void accumulate(double *k, const float *x, const float *y, size_t count, size_t n, size_t p)
{
    const double start = seconds();
    float *g = checked_malloc(n * p * sizeof(float));
    if (y) {
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)p, (int)count, 1, x, (int)n, y, (int)p, 0, g, (int)p);
        for (size_t i = 0; i < n * p; ++i) k[i] += g[i];
    } else {
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)n, (int)count, 1, x, (int)n, 0, g, (int)n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i; j < n; ++j) k[i * n + j] += g[i * n + j], k[j * n + i] = k[i * n + j];
    }
    free(g);
    timers[TIME_MOMENTS] += seconds() - start;
}

static double *zeros(size_t count)
{
    double *v = calloc(count, sizeof(double));
    check(v != NULL, "out of memory");
    return v;
}

static void halves(const float *x, size_t count, _Float16 *out)
{
    for (size_t i = 0; i < count; ++i) out[i] = (_Float16)x[i];
}

static void widen_halves(const _Float16 *x, size_t count, float *out)
{
    for (size_t i = 0; i < count; ++i) out[i] = (float)x[i];
}

// Matrix k of layer l refit against h (n x n, unrotated, over the fitted tokens; overwritten) and cross (rows x n,
// unrotated; overwritten): packed and values updated. gain[0] += the continuous refit's objective gain, gain[1] += the
// kept headers'.
static void refit(struct quantized_model *q, unsigned l, int k, double *h, float *cross, double gain[2])
{
    const size_t i = 1 + (size_t)l * LAYER_MATRICES + k;
    struct matrix *w = reference_slot(q->values.layers + l, layer_roles[k]);
    const size_t rows = w->rows, n = w->columns, G = n / QUANT_GROUP;
    struct rotation r = rotation_make(n);
    rotate_hessian(&r, h);
    rotate_rows(&r, cross, rows);
    uint8_t *codes = checked_malloc(rows * n);
    float *units = checked_malloc(rows * sizeof(float)), *offsets = checked_malloc(rows * G * sizeof(float));
    float *scales = checked_malloc(rows * G * sizeof(float));
    double *objective = zeros(3 * rows);
    unpack_headers(q->packed[i], rows, n, q->bits[i], codes, units, offsets, scales);
    refit_headers(h, cross, n, rows, codes, units, offsets, scales, objective);
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // the repair hands the thread back multi-threaded
    for (size_t row = 0; row < rows; ++row)
        gain[0] += objective[3 * row] - objective[3 * row + 1], gain[1] += objective[3 * row] - objective[3 * row + 2];
    pack_matrix(codes, units, offsets, scales, rows, n, q->bits[i], q->packed[i]);
    dequantize(codes, offsets, scales, rows, n, &r, w->data);
    rotation_free(&r);
    free(codes), free(units), free(offsets), free(scales), free(objective);
}

static double quadratic(const double *a, const double *b, const double *g, size_t n)
{
    double f = 0;
    for (size_t i = 0; i < n; ++i) {
        double row = 0;
        for (size_t j = 0; j < n; ++j) row += a[i * n + j] * g[j];
        f += g[i] * (row - 2 * b[i]);
    }
    return f;
}

// The matrices of members (q, k, v or gate, up) take x^ o gain, x^ the unit-normed input, and their FP32 versions take u:
// hx = x^T x^ and kx = x^T u (n x n, over the fitted tokens). Each matrix is refit against W_fp u, then the gain against
// all of them, kept in FP16 if it lowers their summed error. Returns whether the gain changed.
static bool refit_members(struct quantized_model *q, unsigned l, const struct reference_layer *fp, const int *members,
                          int count, const double *hx, const double *kx, float *gain, double objective[2])
{
    struct reference_layer *y = q->values.layers + l;
    const size_t n = q->values.model->width;
    double *h = checked_malloc(n * n * sizeof(double));
    float *kt = checked_malloc(n * n * sizeof(float));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) kt[j * n + i] = (float)(kx[i * n + j] * gain[i]);  // sum of u_j (x^ o gain)_i
    for (int k = 0; k < count; ++k) {
        const struct matrix *w = reference_slot((struct reference_layer *)fp, layer_roles[members[k]]);
        float *cross = checked_malloc(w->rows * n * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)w->rows, (int)n, (int)n, 1, w->data, (int)n, kt, (int)n, 0,
                    cross, (int)n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) h[i * n + j] = hx[i * n + j] * gain[i] * gain[j];
        refit(q, l, members[k], h, cross, objective);
        free(cross);
    }
    // The gain: a = sum (W^T W) o hx, b_i = sum_j (W^T W_fp)_ij kx_ij.
    double *a = zeros(n * n), *b = zeros(n), *solved = checked_malloc(n * n * sizeof(double));
    float *s = checked_malloc(n * n * sizeof(float)), *p = checked_malloc(n * n * sizeof(float));
    for (int k = 0; k < count; ++k) {
        const struct matrix *w = reference_slot(y, layer_roles[members[k]]);
        const struct matrix *f = reference_slot((struct reference_layer *)fp, layer_roles[members[k]]);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)w->rows, 1, w->data, (int)n, w->data, (int)n,
                    0, s, (int)n);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)w->rows, 1, w->data, (int)n, f->data, (int)n,
                    0, p, (int)n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) a[i * n + j] += s[i * n + j] * hx[i * n + j], b[i] += p[i * n + j] * kx[i * n + j];
    }
    double trace = 0, *g = checked_malloc(n * sizeof(double)), *old = checked_malloc(n * sizeof(double));
    for (size_t i = 0; i < n; ++i) trace += a[i * n + i], old[i] = gain[i], g[i] = b[i];
    memcpy(solved, a, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) solved[i * n + i] += 1e-9 * trace / n;
    __LAPACK_int size = (__LAPACK_int)n, one = 1, info;
    dposv_("L", &size, &one, solved, &size, g, &size, &info);
    bool changed = false;
    if (!info) {
        for (size_t i = 0; i < n; ++i) g[i] = (double)(_Float16)g[i];
        if ((changed = quadratic(a, b, g, n) < quadratic(a, b, old, n)))
            for (size_t i = 0; i < n; ++i) gain[i] = (float)g[i];
    }
    free(h), free(kt), free(a), free(b), free(solved), free(s), free(p), free(g), free(old);
    return changed;
}

// The fit reads a dense decoder layer's matrices (layer_roles: q, k, v, gate, up) once per layer: experts, a loop's
// repeated applications and block residuals are not fitted, so they are refused rather than half fitted.
void reconstruct_check(const struct model *m)
{
    check(!m->experts && !m->composition->loop.passes && m->composition->residual.kind == RESIDUAL_SUM,
          "--reconstruct: dense decoder layers only (this model has experts, a loop or block residuals)");
    check(!quant_compensate(), "--reconstruct: fits each block to its own output and undoes MODELC_COMPENSATE=1");
}

void reconstruct_blocks(struct quantized_model *q, const char *corpora)
{
    const double start = seconds();
    const struct model *m = q->values.model;
    check(!q->values.mapped, "reconstruct: needs every layer of the quantized model in memory (open_reference whole)");
    reconstruct_check(m);
    const size_t W = m->width, Q = (size_t)m->heads * m->head_dim, F = m->hidden, L = RECON_LENGTH;
    const size_t T = (size_t)RECON_ROWS * L, R = FIT * L, N = RECON_ROWS / CHUNK * R;  // R: fitted tokens per chunk
    struct rows rows = recon_rows(m, corpora);
    // The stream entering the block, and the FP32 block's output, attention mix and FFN input on it.
    float *x = checked_malloc(T * W * sizeof(float)), *target = checked_malloc(T * W * sizeof(float));
    _Float16 *mixed_fp = checked_malloc(T * Q * sizeof(_Float16)), *ffn_fp = checked_malloc(T * W * sizeof(_Float16));
    float *row = checked_malloc(L * W * sizeof(float)), *tap_q = checked_malloc(R * Q * sizeof(float));
    float *tap_w = checked_malloc(R * W * sizeof(float)), *hat = checked_malloc(R * W * sizeof(float));
    float *wide = checked_malloc(R * (Q > W ? Q : W) * sizeof(float)), *tap_f = checked_malloc(R * F * sizeof(float));
    for (size_t c = 0; c < RECON_ROWS; ++c) reference_embed(&q->values, NULL, rows.ids + c * L, L, x + c * L * W);
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // reproducible: every product on this thread
    double total[4] = {0};  // block errors summed over layers: calibration before, after; held-out before, after
    static const int attention[3] = {0, 1, 2}, ffn[2] = {4, 5};
    for (unsigned l = 0; l < m->layers; ++l) {
        struct reference_layer fp, *y = q->values.layers + l;
        reference_layer_open(&fp, m, l);
        double error[4] = {0}, energy[2] = {0}, objective[2] = {0};

        // The FP32 block on the stream; the quantized block as it is, on the measured rows; the attention input moment.
        double *hx = zeros(W * W), *kx = zeros(W * W);
        for (size_t c0 = 0; c0 < RECON_ROWS; c0 += CHUNK) {
            for (size_t k = 0; k < CHUNK; ++k) {
                const size_t o = (c0 + k) * L;
                memcpy(row, x + o * W, L * W * sizeof(float));
                const struct block_inputs taps = {NULL, wide, tap_w, NULL, NULL, false};
                reference_block(m, &fp, row, L, &taps);
                memcpy(target + o * W, row, L * W * sizeof(float));
                halves(wide, L * Q, mixed_fp + o * Q), halves(tap_w, L * W, ffn_fp + o * W);
                if (k && k != FIT) continue;
                memcpy(row, x + o * W, L * W * sizeof(float));
                reference_block(m, y, row, L, NULL);
                for (size_t i = 0; i < L * W; ++i) {
                    const double d = row[i] - target[o * W + i], e = target[o * W + i] - x[o * W + i];
                    error[k ? 2 : 0] += d * d, energy[k ? 1 : 0] += e * e;
                }
            }
            unit_norm(x + c0 * L * W, R, W, m->norm_eps, hat);
            accumulate(hx, hat, NULL, R, W, W);
        }
        for (size_t i = 0; i < W * W; ++i) hx[i] /= N;
        for (size_t i = 0; i < W; ++i)
            for (size_t j = 0; j < W; ++j) kx[i * W + j] = hx[i * W + j] * fp.attention_norm[j];
        const bool attention_gain = refit_members(q, l, &fp, attention, 3, hx, kx, y->attention_norm, objective);

        // o, on the attention mix of the refit q, k, v, against the FP32 attention output.
        double *hm = zeros(Q * Q), *km = zeros(Q * Q);
        for (size_t c0 = 0; c0 < RECON_ROWS; c0 += CHUNK) {
            for (size_t k = 0; k < FIT; ++k) {
                memcpy(row, x + (c0 + k) * L * W, L * W * sizeof(float));
                reference_block(m, y, row, L, &(struct block_inputs){NULL, tap_q + k * L * Q, NULL, NULL, NULL, true});
            }
            widen_halves(mixed_fp + c0 * L * Q, R * Q, wide);
            accumulate(hm, tap_q, NULL, R, Q, Q);
            accumulate(km, tap_q, wide, R, Q, Q);
        }
        float *cross = checked_malloc(W * (F > Q ? F : Q) * sizeof(float)), *kf = checked_malloc(Q * Q * sizeof(float));
        for (size_t i = 0; i < Q * Q; ++i) hm[i] /= N, kf[i] = (float)(km[i] / N);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)W, (int)Q, (int)Q, 1, fp.o.data, (int)Q, kf, (int)Q, 0, cross,
                    (int)Q);
        refit(q, l, 3, hm, cross, objective);
        free(hm), free(km), free(kf);

        // gate and up, on the FFN input after the refit attention, against the FP32 gate and up on the FP32 FFN input.
        memset(hx, 0, W * W * sizeof(double)), memset(kx, 0, W * W * sizeof(double));
        for (size_t c0 = 0; c0 < RECON_ROWS; c0 += CHUNK) {
            for (size_t k = 0; k < FIT; ++k) {
                memcpy(tap_w + k * L * W, x + (c0 + k) * L * W, L * W * sizeof(float));
                reference_block(m, y, tap_w + k * L * W, L, &(struct block_inputs){.attention_only = true});
            }
            unit_norm(tap_w, R, W, m->norm_eps, hat);
            widen_halves(ffn_fp + c0 * L * W, R * W, wide);
            accumulate(hx, hat, NULL, R, W, W);
            accumulate(kx, hat, wide, R, W, W);
        }
        for (size_t i = 0; i < W * W; ++i) hx[i] /= N, kx[i] /= N;
        const bool ffn_gain = refit_members(q, l, &fp, ffn, 2, hx, kx, y->ffn_norm, objective);
        free(hx), free(kx);

        // down, on SiLU(gate) up of the refit gate and up, against the FP32 block output less the stream after attention.
        double *hd = zeros(F * F), *kd = zeros(F * W);
        for (size_t c0 = 0; c0 < RECON_ROWS; c0 += CHUNK) {
            for (size_t k = 0; k < FIT; ++k) {
                const size_t o = (c0 + k) * L;
                memcpy(row, x + o * W, L * W * sizeof(float));
                reference_block(m, y, row, L, &(struct block_inputs){NULL, NULL, NULL, tap_f + k * L * F, tap_w + k * L * W, false});
            }
            for (size_t i = 0; i < R * W; ++i) tap_w[i] = target[c0 * L * W + i] - tap_w[i];
            accumulate(hd, tap_f, NULL, R, F, F);
            accumulate(kd, tap_f, tap_w, R, F, W);
        }
        for (size_t i = 0; i < F * F; ++i) hd[i] /= N;
        for (size_t i = 0; i < F; ++i)
            for (size_t j = 0; j < W; ++j) cross[j * F + i] = (float)(kd[i * W + j] / N);
        refit(q, l, 6, hd, cross, objective);
        free(hd), free(kd), free(cross);

        // The next block's stream, and the errors after.
        for (size_t c = 0; c < RECON_ROWS; ++c) {
            reference_block(m, y, x + c * L * W, L, NULL);
            if (c % CHUNK && c % CHUNK != FIT) continue;
            for (size_t i = 0; i < L * W; ++i) {
                const double d = x[c * L * W + i] - target[c * L * W + i];
                error[c % CHUNK ? 3 : 1] += d * d;
            }
        }
        reference_layer_close(&fp, m);
        for (int i = 0; i < 4; ++i) total[i] += error[i] / energy[i / 2];
        fprintf(stderr, "reconstruct: layer %u: block error, over its change: calibration %.5f -> %.5f, held-out %.5f -> %.5f; "
                        "headers keep %.1f%% of the continuous refit's gain; gains refit: attention %s, FFN %s\n",
                l, error[0] / energy[0], error[1] / energy[0], error[2] / energy[1], error[3] / energy[1],
                100 * objective[1] / objective[0], attention_gain ? "yes" : "no", ffn_gain ? "yes" : "no");
    }
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    fprintf(stderr, "reconstruct: %zu rows of %d tokens (%zu fitted); mean block error over its change: calibration %.5f -> "
                    "%.5f, held-out %.5f -> %.5f; %.0f s\n", (size_t)RECON_ROWS, RECON_LENGTH, N / L, total[0] / m->layers,
            total[1] / m->layers, total[2] / m->layers, total[3] / m->layers, seconds() - start);
    free(x), free(target), free(mixed_fp), free(ffn_fp), free(row), free(tap_q), free(tap_w), free(hat), free(wide), free(tap_f);
    free((uint32_t *)rows.ids);
    timers_report("reconstruct");
}
