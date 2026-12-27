#include "sensitivity.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../quant/sequential.h"
#include "../reference/interpret.h"

// The held-out rows with the reference's input to every layer, its logits and their log normalizers.
struct teacher {
    const struct reference *r;
    size_t rows, positions, english;  // rows [0, english) are English; positions = row length - 1 (inputs)
    const uint32_t **ids;
    float *x;                         // layers x rows x positions x width
    float *logits, *normalizer;       // rows x positions x vocab, rows x positions
    float *work, **p, **q;            // positions x vocab; vocab floats per chunk of KL_POSITIONS positions
    double *kl;                       // positions
};
enum { KL_POSITIONS = 16 };  // positions per worker in the KL and the normalizers

static float *layer_input(const struct teacher *t, unsigned layer, size_t row)
{
    return t->x + ((size_t)layer * t->rows + row) * t->positions * t->r->model->width;
}

struct normalizer_job { const float *logits; size_t V; float *normalizer; };

static void normalizer_rows(const void *context, size_t begin, size_t end)
{
    const struct normalizer_job *j = context;
    for (size_t s = begin; s < end; ++s) {
        const float *row = j->logits + s * j->V;
        float peak = row[0];
        for (size_t k = 1; k < j->V; ++k) peak = fmaxf(peak, row[k]);
        double total = 0;
        for (size_t k = 0; k < j->V; ++k) total += exp((double)row[k] - peak);
        j->normalizer[s] = (float)(peak + log(total));
    }
}

static void teacher_open(struct teacher *t, const struct reference *r, struct rows english, struct rows italian)
{
    check(english.length == italian.length && english.length >= 2, "sensitivity: held-out rows of different lengths");
    const struct model *m = r->model;
    const size_t V = r->head.rows, W = m->width;
    memset(t, 0, sizeof(*t));
    t->r = r;
    t->rows = english.count + italian.count, t->english = english.count, t->positions = english.length - 1;
    t->ids = checked_malloc(t->rows * sizeof(*t->ids));
    for (size_t i = 0; i < t->rows; ++i)
        t->ids[i] = i < english.count ? english.ids + i * english.length : italian.ids + (i - english.count) * italian.length;
    t->x = checked_malloc((size_t)m->layers * t->rows * t->positions * W * sizeof(float));
    t->logits = checked_malloc(t->rows * t->positions * V * sizeof(float));
    t->normalizer = checked_malloc(t->rows * t->positions * sizeof(float));
    t->work = checked_malloc(t->positions * V * sizeof(float));
    const size_t chunks = (t->positions + KL_POSITIONS - 1) / KL_POSITIONS;
    t->p = checked_malloc(chunks * sizeof(float *)), t->q = checked_malloc(chunks * sizeof(float *));
    for (size_t c = 0; c < chunks; ++c)  // one allocation each, as a single buffer would be: vvexpf sees the same alignment
        t->p[c] = checked_malloc(V * sizeof(float)), t->q[c] = checked_malloc(V * sizeof(float));
    t->kl = checked_malloc(t->positions * sizeof(double));
    float *x = checked_malloc(t->positions * W * sizeof(float));
    for (size_t i = 0; i < t->rows; ++i) {
        reference_embed(r, NULL, t->ids[i], t->positions, x);
        for (unsigned l = 0; l < m->layers; ++l) {
            memcpy(layer_input(t, l, i), x, t->positions * W * sizeof(float));
            reference_block(m, r->layers + l, x, t->positions, NULL);
        }
        reference_final_norm(r, x, t->positions);
        float *logits = t->logits + i * t->positions * V;
        double start = seconds();
        reference_linear(x, t->positions, &r->head, logits);
        timers[TIME_LOGITS] += seconds() - start, start = seconds();
        parallel_for(t->positions, KL_POSITIONS, &(struct normalizer_job){logits, V, t->normalizer + i * t->positions},
                     normalizer_rows);
        timers[TIME_NORMALIZER] += seconds() - start;
    }
    free(x);
}

static void teacher_close(struct teacher *t)
{
    for (size_t c = 0; c < (t->positions + KL_POSITIONS - 1) / KL_POSITIONS; ++c) free(t->p[c]), free(t->q[c]);
    free(t->ids), free(t->x), free(t->logits), free(t->normalizer), free(t->work), free(t->p), free(t->q), free(t->kl);
    memset(t, 0, sizeof(*t));
}

// KL(teacher || student) at one position, from teacher logits lt with log normalizer n and student logits ls. With
// p = exp(lt - n), q = exp(ls - n) and d = lt - ls, KL = E_p[d] + log E_p[exp(-d)] = sum p d / z + log(sum q / z), z =
// sum p: both terms come from small differences, so it stays accurate when the divergence is tiny, and dividing by z
// cancels the float rounding of p. The teacher's probabilities are recomputed here instead of stored (vocab floats per
// held-out token: 1.2 GB on the 1.5B).
static double position_kl(int V, const float *lt, float n, const float *ls, float *p, float *q)
{
    const float shift = -n;
    vDSP_vsadd(lt, 1, &shift, p, 1, V);
    vDSP_vsadd(ls, 1, &shift, q, 1, V);
    vvexpf(p, p, &V);
    vvexpf(q, q, &V);
    double z = 0, a = 0, b = 0;
    for (int j = 0; j < V; ++j) z += p[j], a += (double)p[j] * (lt[j] - ls[j]), b += q[j];
    return a / z + log(b / z);
}

// The KL of positions [begin, end) of one row into t->kl, each chunk with its own buffers.
struct kl_job { const struct teacher *t; const float *lt, *n; };

static void kl_rows(const void *context, size_t begin, size_t end)
{
    const struct kl_job *j = context;
    const struct teacher *t = j->t;
    const size_t V = t->r->head.rows;
    for (size_t s = begin; s < end; ++s)
        t->kl[s] = position_kl((int)V, j->lt + s * V, j->n[s], t->work + s * V, t->p[begin / KL_POSITIONS], t->q[begin / KL_POSITIONS]);
}

// Mean KL per token (mean of the two languages) with layer `from` replaced by `layer`, or with the embedding and/or the
// head replaced (then from is 0 and layer NULL; NULL keeps the model's own). first: on the first row of each language
// only, for the structural candidates (their KL is 0.1-8 nat, 4-1,000x a width's per byte on the 0.5B; one row per
// language read it at least 0.5x the full value).
static double divergence(const struct teacher *t, unsigned from, const struct reference_layer *layer,
                         const float *embedding, const struct matrix *head, bool first)
{
    const struct model *m = t->r->model;
    const size_t V = t->r->head.rows, W = m->width;
    float *x = checked_malloc(t->positions * W * sizeof(float));
    double sum[2] = {0, 0};
    for (size_t i = 0; i < t->rows; ++i) {
        if (first && i != 0 && i != t->english) continue;
        if (embedding) reference_embed(t->r, embedding, t->ids[i], t->positions, x);
        else memcpy(x, layer_input(t, from, i), t->positions * W * sizeof(float));
        for (unsigned l = from; l < m->layers; ++l) reference_block(m, l == from && layer ? layer : t->r->layers + l, x, t->positions, NULL);
        reference_final_norm(t->r, x, t->positions);
        double start = seconds();
        reference_linear(x, t->positions, head ? head : &t->r->head, t->work);
        timers[TIME_LOGITS] += seconds() - start, start = seconds();
        const float *lt = t->logits + i * t->positions * V, *n = t->normalizer + i * t->positions;
        parallel_for(t->positions, KL_POSITIONS, &(struct kl_job){t, lt, n}, kl_rows);
        for (size_t s = 0; s < t->positions; ++s) sum[i >= t->english] += t->kl[s];  // added in order
        timers[TIME_KL] += seconds() - start;
    }
    free(x);
    const size_t rows[2] = {first ? 1 : t->english, first ? 1 : t->rows - t->english};
    return (sum[0] / (rows[0] * t->positions) + sum[1] / (rows[1] * t->positions)) / 2;
}

// The output error of values against w on inputs with second moment h: the sum over rows of d h d^T, d = w - values.
static double output_error(const struct matrix *w, const float *values, const double *h)
{
    enum { CHUNK = 2048 };
    const size_t n = w->columns;
    const double start = seconds();
    float *hf = checked_malloc(n * n * sizeof(float)), *d = checked_malloc(CHUNK * n * sizeof(float));
    float *dh = checked_malloc(CHUNK * n * sizeof(float));
    for (size_t i = 0; i < n * n; ++i) hf[i] = (float)h[i];
    double sum = 0;
    for (size_t r0 = 0; r0 < w->rows; r0 += CHUNK) {
        const size_t R = w->rows - r0 < CHUNK ? w->rows - r0 : CHUNK;
        vDSP_vsub(values + r0 * n, 1, w->data + r0 * n, 1, d, 1, R * n);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)n, (int)n, 1, d, (int)n, hf, (int)n, 0, dh, (int)n);
        for (size_t i = 0; i < R * n; ++i) sum += (double)d[i] * dh[i];
    }
    free(hf), free(d), free(dh);
    timers[TIME_OUTPUT_ERROR] += seconds() - start;
    return sum;
}

// Sharing, a candidate that replaces a matrix instead of narrowing it: the output error (as output_error, on inputs
// with second moment h) of w replaced by v, the same role in the layer before (no new bytes: the payload points both
// layers at one copy).
static double shared_error(const struct matrix *w, const struct matrix *v, const double *h)
{
    float *d = checked_malloc(w->rows * w->columns * sizeof(float));
    memcpy(d, v->data, w->rows * w->columns * sizeof(float));
    const double error = output_error(w, d, h);
    free(d);
    return error;
}

// The delta code at equal width: w coded as a * v + Q(w - a * v), v the previous layer's matrix of the same role as
// quantized at SENSITIVITY_ANCHOR bits, a an FP16 scale per row (least squares in h; 2 bytes per row, not counted).
// Returns its output error over that of w itself at the anchor (error). Measured, not estimated: the H-weighted energy
// of w - a v, which the table held before, said "2.25 bits saved" on the 0.5B's layer-2 down because one FFN neuron
// holds 99.2% of tr(H) there, while the real residual quantizes 1.2-2.6x worse than w.
static double delta_ratio(const struct matrix *w, const float *v, const double *h, const struct prepared *p, double error)
{
    const size_t R = w->rows, n = w->columns;
    float *hf = checked_malloc(n * n * sizeof(float)), *vh = checked_malloc(R * n * sizeof(float));
    float *work = checked_malloc(R * n * sizeof(float)), *values = checked_malloc(R * n * sizeof(float));
    for (size_t i = 0; i < n * n; ++i) hf[i] = (float)h[i];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)n, (int)n, 1, v, (int)n, hf, (int)n, 0, vh, (int)n);
    float *scale = checked_malloc(R * sizeof(float));
    for (size_t r = 0; r < R; ++r) {
        double a = 0, c = 0;
        for (size_t j = 0; j < n; ++j) a += (double)w->data[r * n + j] * vh[r * n + j], c += (double)v[r * n + j] * vh[r * n + j];
        scale[r] = c > 0 ? (float)(_Float16)(a / c) : 0;
        for (size_t j = 0; j < n; ++j) work[r * n + j] = w->data[r * n + j] - scale[r] * v[r * n + j];
    }
    quantize_prepared(work, R, p, SENSITIVITY_ANCHOR, values, NULL);
    for (size_t r = 0; r < R; ++r)
        for (size_t j = 0; j < n; ++j) values[r * n + j] += scale[r] * v[r * n + j];
    const double ratio = output_error(w, values, h) / error;
    free(hf), free(vh), free(work), free(values), free(scale);
    return ratio;
}

// The lower Cholesky factor L of h + damping (h = L L^T), as floats: |(w - u) L|^2 is the output error of u. Damping
// starts at GPTQ's (1% of the mean diagonal) and grows until h is positive definite in double.
static float *cholesky_factor(const double *h, size_t n)
{
    double *a = checked_malloc(n * n * sizeof(double)), mean = 0;
    for (size_t i = 0; i < n; ++i) mean += h[i * n + i];
    mean = mean / n + 1e-30;
    __LAPACK_int size = (__LAPACK_int)n, info = 1;
    for (double damping = 0.01; info && damping < 1e3; damping *= 10) {
        memcpy(a, h, n * n * sizeof(double));
        for (size_t i = 0; i < n; ++i) a[i * n + i] += damping * mean;
        dpotrf_("U", &size, a, &size, &info);  // column-major upper = row-major lower
    }
    check(info == 0, "candidates: Cholesky failed (%d)", (int)info);
    float *l = checked_malloc(n * n * sizeof(float));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) l[i * n + j] = j <= i ? (float)a[i * n + j] : 0;
    free(a);
    return l;
}

// Low rank plus a quantized residual at equal bytes: w quantized one width below the anchor (values: lower), and its
// error e = w - lower corrected by the H-optimal rank-r pair in FP16, r filling the bytes the narrower width freed.
// The error left is the energy of the singular values of e L past r (h = L L^T). Returns it over w's own error at the
// anchor (error). This is the quantize-first order (LQER); the factor-first order can do better on a few matrices (0.5B,
// layer 0's q: 0.75 against 0.85-1.0), so a ratio here is an upper bound. The half-size FP16-free factorization the
// table held before ignored the factors' bytes and said 0.30x of bits on that matrix.
static double low_rank_ratio(const struct matrix *w, const float *lower, const float *l, double error)
{
    const size_t n = w->columns, R = w->rows, k = R < n ? R : n;
    const double spare = quant_bytes(R * n, SENSITIVITY_ANCHOR) - quant_bytes(R * n, SENSITIVITY_ANCHOR - 1);
    const size_t rank = (size_t)(spare / (2.0 * (R + n)));
    float *e = checked_malloc(R * n * sizeof(float)), *el = checked_malloc(R * n * sizeof(float)), *sigma = checked_malloc(k * sizeof(float));
    vDSP_vsub(lower, 1, w->data, 1, e, 1, R * n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)R, (int)n, (int)n, 1, e, (int)n, l, (int)n, 0, el, (int)n);
    __LAPACK_int rows = (__LAPACK_int)n, columns = (__LAPACK_int)R, lwork = -1, info, *iwork = checked_malloc(8 * k * sizeof(__LAPACK_int));
    float query, unused;
    __LAPACK_int one = 1;
    sgesdd_("N", &rows, &columns, el, &rows, sigma, &unused, &one, &unused, &one, &query, &lwork, iwork, &info);
    lwork = (__LAPACK_int)query;
    float *work = checked_malloc((size_t)lwork * sizeof(float));
    sgesdd_("N", &rows, &columns, el, &rows, sigma, &unused, &one, &unused, &one, work, &lwork, iwork, &info);
    check(info == 0, "candidates: SVD failed (%d)", (int)info);
    double tail = 0;
    for (size_t i = rank; i < k; ++i) tail += (double)sigma[i] * sigma[i];
    free(e), free(el), free(sigma), free(iwork), free(work);
    return tail / error;
}

static double candidate_seconds;  // time spent on the replacement candidates

// The norm fold of w: its output error at SENSITIVITY_ANCHOR bits once the norm weights g of its input are folded into
// its columns (w diag(g) quantized against diag(g)^-1 h diag(g)^-1), over its own error unfolded (error).
static double fold_ratio(const struct matrix *w, const double *h, const struct prepared *p, const float *g, double error)
{
    const size_t n = w->columns, elements = w->rows * n;
    float *folded = checked_malloc(elements * sizeof(float)), *values = checked_malloc(elements * sizeof(float));
    for (size_t r = 0; r < w->rows; ++r)
        for (size_t c = 0; c < n; ++c) folded[r * n + c] = w->data[r * n + c] * g[c];
    const struct matrix original = {folded, w->rows, n, false};
    float *work = checked_malloc(elements * sizeof(float));
    memcpy(work, folded, elements * sizeof(float));
    quantize_prepared(work, w->rows, p, SENSITIVITY_ANCHOR, values, NULL);
    const double ratio = output_error(&original, values, h) / error;
    free(folded), free(work), free(values);
    return ratio;
}

// The second moment of the folded input, diag(g)^-1 h diag(g)^-1.
static double *folded_moment(const double *h, const float *g, size_t n)
{
    double *f = checked_malloc(n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) f[i * n + j] = h[i * n + j] / ((double)g[i] * g[j]);
    return f;
}

// h prepared for quantization with the input's rotation; h itself is kept for the output errors.
static void prepare(const double *h, size_t n, struct prepared *p)
{
    struct rotation rotation = rotation_make(n);
    double *work = checked_malloc(n * n * sizeof(double));
    memcpy(work, h, n * n * sizeof(double));
    quant_prepare(work, n, &rotation, p);
    free(work);
    rotation_free(&rotation);
}

// KL of matrix w quantized at every width, given the inputs' second moment h (p: prepared). The divergence (a forward
// pass of the rest of the model) is measured at SENSITIVITY_ANCHOR bits only; the other widths scale it by their output
// error, which GPTQ's result gives for free. Checked against all four widths measured on the 0.5B: the scaled KL is
// unbiased at every width (median ratio 1.00), the allocation at q70 keeps 161 of 169 widths and its true KL is 0.2%
// higher; a quarter of the divergences, 24 -> ~10 minutes. replace puts the quantized values in place and returns the
// divergence. ratio gets each width's output error and the table format's over the anchor's (QUANT_WIDTHS then
// TABLE_WIDTHS). all false: the anchor width only (kl, table and ratio hold NAN elsewhere, filled by the caller).
static void measure(const struct matrix *w, const double *h, const struct prepared *p, double *kl,
                    double (*replace)(const void *, const struct matrix *), const void *context, double *gain,
                    const double *held, double *heldout, float *lower, float *anchored, double *table, bool all,
                    double *ratio)
{
    const size_t n = w->columns, elements = w->rows * n;
    float *values = checked_malloc(elements * sizeof(float)), *work = NULL;
    double error[QUANT_WIDTHS], anchor = 0;
    for (unsigned b = QUANT_MIN_BITS; b <= QUANT_MAX_BITS; ++b) {
        error[b - QUANT_MIN_BITS] = NAN;
        if (!all && b != SENSITIVITY_ANCHOR) continue;
        // Split into row blocks: GPTQ and repair treat rows alone and QUANT_ROWS is a multiple
        // of every row chunk inside (GPTQ's 32 and 256, repair's 64), so the values are the whole matrix's, and the word
        // matrix needs no copy of itself and no whole-matrix scratch (on the 0.5B 1.2 GB less at its peak).
        quantize_rows(w->data, NULL, w->rows, n, p, b, values, NULL, 0);
        error[b - QUANT_MIN_BITS] = output_error(w, values, h);
        if (lower && b == SENSITIVITY_ANCHOR - 1) memcpy(lower, values, elements * sizeof(float));
        if (anchored && b == SENSITIVITY_ANCHOR) memcpy(anchored, values, elements * sizeof(float));
        if (b == SENSITIVITY_ANCHOR) {
            anchor = replace(context, &(struct matrix){values, w->rows, n, false});
            if (held) *heldout = output_error(w, values, held);
        }
    }
    const double e = error[SENSITIVITY_ANCHOR - QUANT_MIN_BITS];
    for (unsigned b = QUANT_MIN_BITS; b <= QUANT_MAX_BITS; ++b)
        ratio[b - QUANT_MIN_BITS] = error[b - QUANT_MIN_BITS] / e, kl[b - QUANT_MIN_BITS] = anchor * ratio[b - QUANT_MIN_BITS];
    for (unsigned b = TABLE_MIN_BITS; b <= TABLE_MAX_BITS; ++b) {  // the table format, scaled the same way
        double *r = ratio + QUANT_WIDTHS + b - TABLE_MIN_BITS;
        *r = NAN;
        if (all && table_offered() && w->rows % TABLE_PANEL) *r = INFINITY;  // the layout needs whole 32-row panels
        else if (all && table_offered()) {
            if (!work) work = checked_malloc(elements * sizeof(float));
            memcpy(work, w->data, elements * sizeof(float));
            quantize_table(work, w->rows, p, b, values, NULL);
            *r = output_error(w, values, h) / e;
        }
        table[b - TABLE_MIN_BITS] = anchor * *r;
    }
    if (gain) *gain = anchor / e;  // KL per unit of output error, for the candidates
    if (held) *heldout /= e;
    free(work), free(values);
}

struct replacement { const struct teacher *t; unsigned layer; enum role role; };

static double replace_word(const void *context, const struct matrix *values)
{
    const struct teacher *t = ((const struct replacement *)context)->t;
    return divergence(t, 0, NULL, t->r->model->tied_embeddings ? values->data : NULL, values, false);
}

static double replace_embedding(const void *context, const struct matrix *values)
{
    return divergence(((const struct replacement *)context)->t, 0, NULL, values->data, NULL, false);
}

static double replace_matrix(const void *context, const struct matrix *values)
{
    const struct replacement *c = context;
    struct reference_layer y = c->t->r->layers[c->layer];
    *reference_slot(&y, c->role) = *values;
    return divergence(c->t, c->layer, &y, NULL, NULL, false);
}

static int by_value(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int by_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// The structural candidates of layer l; down: the second moment of its down matrix's calibration inputs.
static void structure_measure(const struct teacher *t, unsigned l, const double *down, double *kl)
{
    const struct model *m = t->r->model;
    const size_t W = m->width, Q = (size_t)m->heads * m->head_dim, F = m->hidden;
    struct reference_layer y = t->r->layers[l];
    float *zero = calloc(W * (Q > F ? Q : F), sizeof(float));
    check(zero != NULL, "out of memory");
    y.o.data = zero, y.down.data = zero;
    kl[STRUCTURE_LAYER] = divergence(t, l, &y, NULL, NULL, true);
    free(zero);

    // A neuron's output: the RMS of its activation times the norm of its down column.
    y = t->r->layers[l];
    float *weight = checked_malloc(F * sizeof(float)), *sorted = checked_malloc(F * sizeof(float));
    for (size_t j = 0; j < F; ++j) {
        double d = 0;
        for (size_t r = 0; r < W; ++r) d += (double)y.down.data[r * F + j] * y.down.data[r * F + j];
        weight[j] = sorted[j] = (float)sqrt(down[j * F + j] * d);
    }
    qsort(sorted, F, sizeof(float), by_value);
    const float cut = sorted[F / 8];
    struct matrix gate = y.gate, up = y.up, out = y.down;
    gate.data = checked_malloc(F * W * sizeof(float)), up.data = checked_malloc(F * W * sizeof(float));
    out.data = checked_malloc(W * F * sizeof(float));
    memcpy(gate.data, y.gate.data, F * W * sizeof(float));
    memcpy(up.data, y.up.data, F * W * sizeof(float));
    memcpy(out.data, y.down.data, W * F * sizeof(float));
    for (size_t j = 0; j < F; ++j) {
        if (weight[j] >= cut) continue;
        memset(gate.data + j * W, 0, W * sizeof(float));
        memset(up.data + j * W, 0, W * sizeof(float));
        for (size_t r = 0; r < W; ++r) out.data[r * F + j] = 0;
    }
    y.gate = gate, y.up = up, y.down = out;
    kl[STRUCTURE_FFN] = divergence(t, l, &y, NULL, NULL, true);
    free(gate.data), free(up.data), free(out.data), free(weight), free(sorted);
}

static void sensitivity_allocate(const struct model *m, struct sensitivity *out)
{
    out->count = matrix_count(m);
    out->labels = checked_malloc(out->count * sizeof(*out->labels));
    out->elements = checked_malloc(out->count * sizeof(*out->elements));
    out->kl = checked_malloc(out->count * QUANT_WIDTHS * sizeof(double));
    out->structure = checked_malloc((size_t)m->layers * STRUCTURE_CANDIDATES * sizeof(double));
    out->shared = checked_malloc(out->count * sizeof(double));
    out->delta = checked_malloc(out->count * sizeof(double));
    out->low_rank = checked_malloc(out->count * sizeof(double));
    out->fold = checked_malloc(out->count * sizeof(double));
    out->heldout = checked_malloc(out->count * sizeof(double));
    out->table = checked_malloc(out->count * TABLE_WIDTHS * sizeof(double));
    for (size_t i = 0; i < out->count; ++i) out->shared[i] = out->delta[i] = out->low_rank[i] = out->fold[i] = out->heldout[i] = NAN;
}

// MODELC_SENSITIVITY_REPORT=1 includes the structural and replacement diagnostics. Folds always affect allocation.
static bool report_requested(void)
{
    const char *value = getenv("MODELC_SENSITIVITY_REPORT");
    check(!value || !strcmp(value, "0") || !strcmp(value, "1"), "MODELC_SENSITIVITY_REPORT: expected 0 or 1");
    return value && *value == '1';
}

void sensitivity_measure(const struct reference *r, struct rows calibration, struct rows english, struct rows italian,
                         struct sensitivity *out)
{
    const struct model *m = r->model;
    sensitivity_allocate(m, out);
    const bool report = report_requested();
    if (!report) fprintf(stderr, "sensitivity: skipping diagnostic candidates (MODELC_SENSITIVITY_REPORT=1 to measure)\n");
    // The layer matrices as the composition lists them (its widths order), each with its role in this store and the
    // input it reads: 0 the attention's, 1 the mixed heads (o), 2 the FFN's, 3 down's.
    const size_t per_layer = (out->count - 1 - !m->tied_embeddings) / m->layers;
    check(per_layer <= 8, "sensitivity: %zu matrices per layer", per_layer);
    enum role roles[8];
    int input_of[8];
    for (size_t k = 0; k < per_layer; ++k) {
        static const enum role role_of[SLOT_COUNT] = {[SLOT_Q] = ROLE_Q, [SLOT_K] = ROLE_K, [SLOT_V] = ROLE_V, [SLOT_O] = ROLE_O,
                                                      [SLOT_FFN_GATE] = ROLE_GATE, [SLOT_FFN_UP] = ROLE_UP, [SLOT_FFN_DOWN] = ROLE_DOWN};
        enum slot slot;
        const int tap = matrix_input(m, 1 + k, &slot);
        check(tap == TAP_Q || tap == TAP_O || tap == TAP_MLP || tap == TAP_DOWN, "sensitivity: %s is not a dense matrix",
              m->composition->matrices[1 + k].label);
        roles[k] = role_of[slot], input_of[k] = tap == TAP_Q ? 0 : tap == TAP_O ? 1 : tap == TAP_MLP ? 2 : 3;
    }
    const size_t W = m->width, Q = (size_t)m->heads * m->head_dim, F = m->hidden;
    const size_t N = calibration.count * calibration.length;
    double start = seconds();
    struct teacher t;
    teacher_open(&t, r, english, italian);
    fprintf(stderr, "sensitivity: reference on %zu held-out tokens, %.1f s\n", t.rows * t.positions, seconds() - start);

    float *x = checked_malloc(N * W * sizeof(float)), *final = checked_malloc(N * W * sizeof(float));
    for (size_t c = 0; c < calibration.count; ++c)
        reference_embed(r, NULL, calibration.ids + c * calibration.length, calibration.length, x + c * calibration.length * W);
    memcpy(final, x, N * W * sizeof(float));
    for (size_t c = 0; c < calibration.count; ++c) {
        float *row = final + c * calibration.length * W;
        for (unsigned l = 0; l < m->layers; ++l) reference_block(m, r->layers + l, row, calibration.length, NULL);
        reference_final_norm(r, row, calibration.length);
    }
    double *h = second_moment(final, N, W);
    free(final);
    struct replacement context = {&t, 0, ROLE_EMBEDDING};
    matrix_label(m, 0, out->labels[0]);
    out->elements[0] = (uint64_t)r->head.rows * W;
    struct prepared p;
    prepare(h, W, &p);
    enum { RATIOS = QUANT_WIDTHS + TABLE_WIDTHS };
    double *ratios = checked_malloc(out->count * RATIOS * sizeof(double));  // per matrix, from measure
    measure(&r->head, h, &p, out->kl, replace_word, &context, NULL, NULL, NULL, NULL, NULL, out->table, true, ratios);
    quant_prepared_free(&p);
    free(h);
    fprintf(stderr, "sensitivity: %s %.6f %.6f %.6f %.6f, %.0f s\n", out->labels[0], out->kl[0], out->kl[1], out->kl[2],
            out->kl[3], seconds() - start);
    if (!m->tied_embeddings) {  // the embedding's inputs are one-hot: round to nearest
        const size_t last = out->count - 1;
        matrix_label(m, last, out->labels[last]);
        out->elements[last] = (uint64_t)m->vocab * W;
        h = identity_moment(W);
        prepare(h, W, &p);
        measure(&(struct matrix){r->embedding, m->vocab, W, false}, h, &p, out->kl + last * QUANT_WIDTHS, replace_embedding, &context, NULL, NULL, NULL, NULL, NULL,
                out->table + last * TABLE_WIDTHS, true, ratios + last * RATIOS);
        quant_prepared_free(&p);
        free(h);
        fprintf(stderr, "sensitivity: embedding %.6f at 4 bits\n", out->kl[last * QUANT_WIDTHS + 4 - QUANT_MIN_BITS]);
    }

    // The matrix inputs, a chunk of calibration rows at a time (summed into their second moments), and on the held-out
    // rows for the diagnostic: the output error on held-out inputs over the calibration error, per matrix.
    const size_t L = calibration.length, chunk = calibration.count < CALIBRATION_CHUNK ? calibration.count : CALIBRATION_CHUNK;
    const size_t C = chunk * L > t.rows * t.positions ? chunk * L : t.rows * t.positions;
    struct block_inputs taps = {checked_malloc(C * W * sizeof(float)), checked_malloc(C * Q * sizeof(float)),
                                checked_malloc(C * W * sizeof(float)), checked_malloc(C * F * sizeof(float)), NULL, false};
    float *held_x = checked_malloc(t.rows * t.positions * W * sizeof(float));
    float *previous[8] = {NULL};  // the last layer's matrices at the anchor width, for the delta codes
    for (unsigned l = 0; l < m->layers; ++l) {
        const size_t widths[4] = {W, Q, W, F};
        double *moments[4], *held[4];
        for (int k = 0; k < 4; ++k) moments[k] = moment_new(widths[k]), held[k] = moment_new(widths[k]);
        const float *tap[4] = {taps.attention, taps.output, taps.ffn, taps.down};
        for (size_t c0 = 0; c0 < calibration.count; c0 += chunk) {  // also moves x to the next layer's input
            const size_t rows = calibration.count - c0 < chunk ? calibration.count - c0 : chunk;
            for (size_t c = 0; c < rows; ++c) {
                const size_t o = c * L;
                const struct block_inputs row = {taps.attention + o * W, taps.output + o * Q, taps.ffn + o * W, taps.down + o * F, NULL, false};
                reference_block(m, r->layers + l, x + (c0 + c) * L * W, L, &row);
            }
            for (int k = 0; k < 4; ++k) moment_add(moments[k], tap[k], rows * L, widths[k]);
        }
        for (size_t i = 0; i < t.rows; ++i) {
            const size_t o = i * t.positions;
            const struct block_inputs row = {taps.attention + o * W, taps.output + o * Q, taps.ffn + o * W, taps.down + o * F, NULL, false};
            memcpy(held_x + o * W, layer_input(&t, l, i), t.positions * W * sizeof(float));
            reference_block(m, r->layers + l, held_x + o * W, t.positions, &row);
        }
        for (int k = 0; k < 4; ++k) {
            moment_add(held[k], tap[k], t.rows * t.positions, widths[k]);
            moment_scale(moments[k], widths[k], N), moment_scale(held[k], widths[k], t.rows * t.positions);
        }
        // Anchor-only (compile-time C8): the other widths and the table format of most layers come from the median
        // ratios of 4 layers measured at every width; so does the low-rank candidate (it needs the narrower width).
        const bool sampled = l == 0 || l == m->layers / 3 || l == 2 * m->layers / 3 || l == m->layers - 1;
        float *factors[4] = {NULL, NULL, NULL, NULL};
        // One preparation per input, and per folded input (attention and FFN norms), for every matrix and width.
        struct prepared prepared[4], folded[4];
        double *folded_h[4] = {NULL, NULL, NULL, NULL};
        for (int k = 0; k < 4; ++k) prepare(moments[k], widths[k], prepared + k);
        double c0 = seconds();
        for (int k = 0; k < 4; k += 2) {
            const float *norm = k == 0 ? r->layers[l].attention_norm : r->layers[l].ffn_norm;
            bool foldable = norm != NULL;
            for (size_t c = 0; foldable && c < W; ++c) foldable = fabsf(norm[c]) > 1e-6f;
            if (!foldable) continue;
            folded_h[k] = folded_moment(moments[k], norm, W);
            prepare(folded_h[k], W, folded + k);
        }
        candidate_seconds += seconds() - c0;
        fprintf(stderr, "sensitivity: layer %u at 4 bits:", l);
        for (size_t k = 0; k < per_layer; ++k) {
            const size_t i = 1 + (size_t)l * per_layer + k;
            struct reference_layer y = r->layers[l];
            const struct matrix *w = reference_slot(&y, roles[k]);
            matrix_label(m, i, out->labels[i]);
            out->elements[i] = (uint64_t)w->rows * w->columns;
            context = (struct replacement){&t, l, roles[k]};
            double gain;
            const size_t elements = w->rows * w->columns;
            float *lower = report && sampled ? checked_malloc(elements * sizeof(float)) : NULL;
            float *anchored = report && l + 1 < m->layers ? checked_malloc(elements * sizeof(float)) : NULL;
            measure(w, moments[input_of[k]], prepared + input_of[k], out->kl + i * QUANT_WIDTHS, replace_matrix, &context, &gain,
                    held[input_of[k]], out->heldout + i, lower, anchored, out->table + i * TABLE_WIDTHS, sampled, ratios + i * RATIOS);
            const double error = out->kl[i * QUANT_WIDTHS + SENSITIVITY_ANCHOR - QUANT_MIN_BITS] / gain;
            c0 = seconds();
            const float *norm = input_of[k] == 0 ? r->layers[l].attention_norm : input_of[k] == 2 ? r->layers[l].ffn_norm : NULL;
            if (folded_h[input_of[k]])
                out->fold[i] = fold_ratio(w, folded_h[input_of[k]], folded + input_of[k], norm, error);
            if (lower) {
                if (!factors[input_of[k]]) factors[input_of[k]] = cholesky_factor(moments[input_of[k]], w->columns);
                out->low_rank[i] = low_rank_ratio(w, lower, factors[input_of[k]], error);
            }
            if (previous[k]) {
                out->shared[i] = gain * shared_error(w, reference_slot(&r->layers[l - 1], roles[k]), moments[input_of[k]]);
                out->delta[i] = delta_ratio(w, previous[k], moments[input_of[k]], prepared + input_of[k], error);
            }
            free(lower), free(previous[k]);
            previous[k] = anchored;
            candidate_seconds += seconds() - c0;
            fprintf(stderr, " %s=%.6f (held-out %.2fx)", strchr(out->labels[i], '.') + 1, out->kl[i * QUANT_WIDTHS + 4 - QUANT_MIN_BITS], out->heldout[i]);
        }
        double *structure = out->structure + (size_t)l * STRUCTURE_CANDIDATES;
        if (report) {
            structure_measure(&t, l, moments[3], structure);
            fprintf(stderr, ", removed %.4f, FFN/8 %.4f", structure[STRUCTURE_LAYER], structure[STRUCTURE_FFN]);
        } else for (int k = 0; k < STRUCTURE_CANDIDATES; ++k) structure[k] = NAN;
        fprintf(stderr, ", %.0f s\n", seconds() - start);
        for (int k = 0; k < 4; ++k) {
            free(moments[k]), free(held[k]), free(factors[k]), quant_prepared_free(prepared + k);
            if (folded_h[k]) free(folded_h[k]), quant_prepared_free(folded + k);
        }
    }
    // The layer matrices measured at the anchor only: their other widths from the sampled layers' median ratios.
    double *column = checked_malloc(out->count * sizeof(double));
    for (int j = 0; j < (table_offered() ? RATIOS : QUANT_WIDTHS); ++j) {
        size_t count = 0;
        for (size_t i = 1; i < 1 + (size_t)m->layers * per_layer; ++i)
            if (!isnan(ratios[i * RATIOS + j])) column[count++] = ratios[i * RATIOS + j];
        qsort(column, count, sizeof(double), by_double);
        const double median = count % 2 ? column[count / 2] : (column[count / 2 - 1] + column[count / 2]) / 2;
        for (size_t i = 1; i < 1 + (size_t)m->layers * per_layer; ++i) {
            if (!isnan(ratios[i * RATIOS + j])) continue;
            const double anchor = out->kl[i * QUANT_WIDTHS + SENSITIVITY_ANCHOR - QUANT_MIN_BITS];
            if (j < QUANT_WIDTHS) out->kl[i * QUANT_WIDTHS + j] = anchor * median;
            else out->table[i * TABLE_WIDTHS + j - QUANT_WIDTHS] = anchor * median;
        }
        fprintf(stderr, "%s%s %u bits %.3f", j ? ", " : "sensitivity: median error ratios to the anchor: ",
                j < QUANT_WIDTHS ? "compact" : "table", j < QUANT_WIDTHS ? QUANT_MIN_BITS + j : TABLE_MIN_BITS + j - QUANT_WIDTHS, median);
    }
    fputc('\n', stderr);
    free(column), free(ratios);
    free(taps.attention), free(taps.output), free(taps.ffn), free(taps.down);
    free(x), free(held_x);
    for (size_t k = 0; k < per_layer; ++k) free(previous[k]);
    teacher_close(&t);
    fprintf(stderr, "sensitivity: %.0f s, %.0f of them for the replacement candidates\n", seconds() - start, candidate_seconds);
    timers_report("sensitivity");
}

// A double as JSON that strtod reads back to the same bits: 17 digits; NAN as null, infinities as overflowing numbers.
static void put_number(FILE *out, double x)
{
    if (isnan(x)) fputs("null", out);
    else if (isinf(x)) fputs(x > 0 ? "1e999" : "-1e999", out);
    else fprintf(out, "%.17g", x);
}

static double get_number(const struct json *value)
{
    check(value && (value->type == JSON_NUMBER || value->type == JSON_NULL), "sensitivity file: expected a number");
    return value->type == JSON_NULL ? NAN : value->number;
}

static void sensitivity_key(const struct model *m, const char (*checkpoint)[65], const struct rows *sets, char key[65])
{
    size_t size, used = 0;
    char *config_path = path_join(m->directory, "config.json"), *config = read_text(config_path, &size);
    const char *factor = quant_factor_variant();
    const size_t factor_bytes = factor ? strlen(factor) + 1 : 0;
    size += m->file_count * 64 + sizeof(int) + factor_bytes;
    for (int k = 0; k < 3; ++k) size += 2 * sizeof(size_t) + sets[k].count * sets[k].length * sizeof(uint32_t);
    uint8_t *bytes = checked_malloc(size);
    const int version = sensitivity_version();
    memcpy(bytes, &version, sizeof(version)), used += sizeof(version);
    if (factor) memcpy(bytes + used, factor, factor_bytes), used += factor_bytes;
    for (size_t i = 0; i < m->file_count; ++i) {
        char hash[65];
        if (checkpoint) memcpy(hash, checkpoint[i], 65);
        else sha256_bytes(m->files[i].data, m->files[i].size, hash);
        memcpy(bytes + used, hash, 64), used += 64;
    }
    memcpy(bytes + used, config, strlen(config)), used += strlen(config);
    for (int k = 0; k < 3; ++k) {
        memcpy(bytes + used, &sets[k].count, sizeof(size_t)), used += sizeof(size_t);
        memcpy(bytes + used, &sets[k].length, sizeof(size_t)), used += sizeof(size_t);
        memcpy(bytes + used, sets[k].ids, sets[k].count * sets[k].length * sizeof(uint32_t));
        used += sets[k].count * sets[k].length * sizeof(uint32_t);
    }
    sha256_bytes(bytes, used, key);
    free(bytes), free(config), free(config_path);
}

int sensitivity_version(void) { return table_offered() ? SENSITIVITY_VERSION_TABLE : SENSITIVITY_VERSION; }

static bool sensitivity_load(const char *file, const char *key, const char *full_key, const struct model *m, struct sensitivity *s)
{
    if (!file_exists(file)) return false;
    char *text = read_text(file, NULL);
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root, "%s: %s", file, error);
    const struct json *matrices = json_get(root, "matrices"), *structure = json_get(root, "structure");
    const char *saved = json_string(root, "key", "");
    const bool fresh = json_number(root, "version", 0) == sensitivity_version() && (!strcmp(saved, key) || !strcmp(saved, full_key));
    if (fresh) {
        sensitivity_allocate(m, s);
        check(matrices && matrices->type == JSON_ARRAY && matrices->count == s->count && structure &&
                  structure->type == JSON_ARRAY && structure->count == m->layers, "%s: not a table of this model", file);
        for (size_t i = 0; i < s->count; ++i) {
            const struct json *e = matrices->items + i, *kl = json_get(e, "kl");
            matrix_label(m, i, s->labels[i]);
            check(!strcmp(json_string(e, "label", ""), s->labels[i]) && kl && kl->type == JSON_ARRAY && kl->count == QUANT_WIDTHS,
                  "%s: matrix %zu is not %s", file, i, s->labels[i]);
            s->elements[i] = (uint64_t)json_number(e, "elements", 0);
            for (unsigned b = 0; b < QUANT_WIDTHS; ++b) s->kl[i * QUANT_WIDTHS + b] = get_number(kl->items + b);
            const struct json *table = json_get(e, "table_kl");
            check(table && table->type == JSON_ARRAY && table->count == TABLE_WIDTHS, "%s: matrix %zu has no table_kl", file, i);
            for (unsigned b = 0; b < TABLE_WIDTHS; ++b) s->table[i * TABLE_WIDTHS + b] = get_number(table->items + b);
            s->shared[i] = get_number(json_get(e, "shared")), s->delta[i] = get_number(json_get(e, "delta"));
            s->low_rank[i] = get_number(json_get(e, "low_rank")), s->fold[i] = get_number(json_get(e, "fold"));
            s->heldout[i] = get_number(json_get(e, "heldout"));
        }
        for (unsigned l = 0; l < m->layers; ++l) {
            const struct json *c = structure->items + l;
            check(c->type == JSON_ARRAY && c->count == STRUCTURE_CANDIDATES, "%s: structure of layer %u", file, l);
            for (int k = 0; k < STRUCTURE_CANDIDATES; ++k) s->structure[l * STRUCTURE_CANDIDATES + k] = get_number(c->items + k);
        }
        fprintf(stderr, "sensitivity: read from %s\n", file);
    } else {
        fprintf(stderr, "sensitivity: %s does not match the checkpoint, rows, version or report mode: measuring again\n", file);
    }
    json_free(root);
    free(text);
    return fresh;
}

static void sensitivity_save(const char *file, const char *key, unsigned layers, const struct sensitivity *s)
{
    char *temp = checked_malloc(strlen(file) + sizeof(".XXXXXX"));
    sprintf(temp, "%s.XXXXXX", file);
    const int fd = mkstemp(temp);
    FILE *out = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!out) {
        if (fd >= 0) close(fd), unlink(temp);
        free(temp);
        fail("cannot write %s", file);
    }
    fprintf(out, "{\"version\": %d, \"key\": \"%s\",\n \"matrices\": [", sensitivity_version(), key);
    for (size_t i = 0; i < s->count; ++i) {
        fprintf(out, "%s\n  {\"label\": \"%s\", \"elements\": %llu, \"kl\": [", i ? "," : "", s->labels[i],
                (unsigned long long)s->elements[i]);
        for (unsigned b = 0; b < QUANT_WIDTHS; ++b) fputs(b ? ", " : "", out), put_number(out, s->kl[i * QUANT_WIDTHS + b]);
        fputs("], \"table_kl\": [", out);
        for (unsigned b = 0; b < TABLE_WIDTHS; ++b) fputs(b ? ", " : "", out), put_number(out, s->table[i * TABLE_WIDTHS + b]);
        const double extra[5] = {s->shared[i], s->delta[i], s->low_rank[i], s->fold[i], s->heldout[i]};
        static const char *const names[5] = {"shared", "delta", "low_rank", "fold", "heldout"};
        fputc(']', out);
        for (int k = 0; k < 5; ++k) fprintf(out, ", \"%s\": ", names[k]), put_number(out, extra[k]);
        fputc('}', out);
    }
    fputs("],\n \"structure\": [", out);
    for (unsigned l = 0; l < layers; ++l) {
        fputs(l ? ", [" : "[", out);
        for (int k = 0; k < STRUCTURE_CANDIDATES; ++k) fputs(k ? ", " : "", out), put_number(out, s->structure[l * STRUCTURE_CANDIDATES + k]);
        fputc(']', out);
    }
    fputs("]}\n", out);
    bool ok = !ferror(out) && fflush(out) == 0 && fsync(fd) == 0;
    if (fclose(out)) ok = false;
    if (ok) ok = rename(temp, file) == 0;
    if (!ok) unlink(temp);
    free(temp);
    check(ok, "cannot write %s", file);
}

void sensitivity_cached(const char *file, const char (*checkpoint)[65], const struct reference *r, struct rows calibration,
                        struct rows english, struct rows italian, struct sensitivity *s)
{
    check(!r->model->experts, "dense sensitivity requires dense layers; use c2si bits for MoE allocation or c2si lower MODEL BITS.json for fixed widths");
    char *experimental = NULL;
    if (file && quant_factor_variant()) {
        experimental = checked_malloc(strlen(file) + sizeof(".tilechol"));
        sprintf(experimental, "%s.tilechol", file);
        file = experimental;
    }
    // Old full tables serve both modes. Keep reduced tables out of older readers and full-report runs.
    char full[65], reduced[65];
    const char *key = full;
    if (file) {
        sensitivity_key(r->model, checkpoint, (struct rows[]){calibration, english, italian}, full);
        if (!report_requested()) {
            sha256_bytes((const uint8_t *)full, 64, reduced);
            key = reduced;
        }
    }
    if (file && sensitivity_load(file, key, full, r->model, s)) {
        free(experimental);
        return;
    }
    if (r->mapped) {  // Dense sensitivity needs the FP32 model in memory for these probes.
        struct reference whole;
        reference_open(&whole, r->model);
        model_drop_pages(r->model);
        sensitivity_measure(&whole, calibration, english, italian, s);
        reference_close(&whole);
    } else {
        sensitivity_measure(r, calibration, english, italian, s);
    }
    if (file) sensitivity_save(file, key, r->model->layers, s);
    free(experimental);
}

void sensitivity_free(struct sensitivity *s)
{
    if (s->moe) {
        struct moe_sensitivity *t = s->moe;
        free(t->domains), free(t->without_experts);
        free(t->errors), free(t->pairs), free(t->uses), free(t->residual), free(t->kappa), free(t);
    }
    free(s->labels), free(s->elements), free(s->kl), free(s->structure), free(s->shared), free(s->delta), free(s->low_rank),
        free(s->fold), free(s->heldout), free(s->table);
    memset(s, 0, sizeof(*s));
}
