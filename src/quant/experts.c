// MoE weights: the plain router uses FP16. Gate | up | down share one contiguous extent per expert.
// quantize_routed_experts fits each expert by GPTQ on its routed tokens. measure_routed_experts estimates width costs.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "../common/minifloat.h"
#include "../common/util.h"
#include "../frontend/corpus.h"
#include "../reference/bound_text.h"
#include "../reference/inkling.h"
#include "../reference/interpret.h"
#include "sequential.h"

// Gate (when there is one) and up over the experts' width, then down; a gate-free expert has no gate.
size_t expert_bytes(const struct model *m, unsigned bits)
{
    const size_t F = (m->expert_hidden + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP;  // whole groups, as quantized
    const size_t W = model_expert_width(m);
    return (model_expert_matrices(m) - 1) * pack_bytes(F, W, expert_gate_width(bits)) + pack_bytes(W, F, expert_down_width(bits));
}

// A matrix in the expert file: ternary base-3 (T1), the others as pack_bytes.
size_t matrix_file_bytes(size_t rows, size_t columns, unsigned bits)
{
    return bits == WIDTH_TERNARY ? t1_bytes(rows, columns) : pack_bytes(rows, columns, bits);
}

size_t expert_file_bytes(const struct model *m, unsigned bits)
{
    if (bits == WIDTH_PRUNED) return 0;
    const size_t hidden = (m->expert_hidden + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP, W = model_expert_width(m);
    return (model_expert_matrices(m) - 1) * matrix_file_bytes(hidden, W, expert_gate_width(bits))
           + matrix_file_bytes(W, hidden, expert_down_width(bits));
}

size_t layer_expert_bytes(const struct model *m, const unsigned *bits, unsigned uniform)
{
    size_t total = 0;
    for (unsigned e = 0; e < m->experts; ++e) total += expert_bytes(m, bits ? bits[e] : uniform);
    return total;
}

// ---- Per-expert GPTQ on routed tokens ----

// The FFN inputs of a layer for all calibration tokens (N x width into x), after the layer's attention as y has it;
// the stream's rows become the residual between attention and FFN.
static void ffn_inputs(const struct model *m, const struct reference_layer *y, const struct stream *stream, struct rows c,
                       float *x)
{
    const size_t W = m->width, L = c.length;
    float *row = checked_malloc(L * W * sizeof(float));
    for (size_t r = 0; r < c.count; ++r) {
        stream_read(stream, r, 1, row);
        reference_block_routed(m, y, row, L, &(struct block_inputs){.ffn = x + r * L * W, .attention_only = true}, NULL);
        stream_write(stream, r, 1, row);
    }
    free(row);
}

// y (n x rows) = x (n x columns) w^T (w: rows x columns).
static void product(const float *x, size_t n, const float *w, size_t rows, size_t columns, float *y)
{
    if (n) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)rows, (int)columns, 1, x, (int)columns, w,
                       (int)columns, 0, y, (int)rows);
}

// The tokens routed to expert e: their indices and gate weights; returns how many.
static size_t routed(const uint32_t *chosen, const float *weight, size_t N, size_t K, unsigned e, size_t *index, float *gate)
{
    size_t n = 0;
    for (size_t i = 0; i < N * K; ++i)
        if (chosen[i] == e) index[n] = i / K, gate[n] = weight[i], ++n;
    return n;
}

// h = sum_t w_t x_t x_t^T / sum_t w_t over n rows of x, w_t = gate_t^weighting (scratch: n x dim floats); returns the
// effective sample count (sum w)^2 / sum w^2, n when the weights are equal.
// The samples a moment over n rows weighted gate^weighting is worth (weighted_moment's return, without the moment).
static double sample_weight(const float *gate, size_t n, unsigned weighting)
{
    double sum = 0, squares = 0;
    for (size_t t = 0; t < n; ++t) {
        const double w = weighting ? pow(gate[t], weighting) : 1;
        sum += w, squares += w * w;
    }
    return n ? sum * sum / squares : 0;
}

static double weighted_moment(const float *x, const float *gate, size_t n, size_t dim, unsigned weighting, float *scratch,
                              double *h)
{
    memset(h, 0, dim * dim * sizeof(double));
    if (!n) return 0;
    double sum = 0, squares = 0;
    for (size_t t = 0; t < n; ++t) {
        const double w = weighting ? pow(gate[t], weighting) : 1;
        sum += w, squares += w * w;
        const float s = (float)sqrt(w);
        for (size_t k = 0; k < dim; ++k) scratch[t * dim + k] = x[t * dim + k] * s;
    }
    for (size_t t = 0; t < n; t += 4096) moment_add(h, scratch + t * dim, n - t < 4096 ? n - t : 4096, dim);
    for (size_t i = 0; i < dim * dim; ++i) h[i] /= sum;
    return sum * sum / squares;
}

// The expert's moment shrunk toward the pooled one, the pool worth `prior` samples; returns the weight of its own.
// pool NULL (compensation): the pool of down's inputs mixes the experts' own hidden units, and unit i of one is not unit
// i of another, so the expert's covariances shrink to zero instead and its powers to their mean, worth DIAGONAL_PRIOR
// samples: units it never saw stay finite, and an expert without tokens is rounded to nearest. The covariances shrink at
// least as much as the powers, which keeps the moment positive definite.
enum { DIAGONAL_PRIOR = 64 };
static double shrink(double *h, const double *pool, size_t dim, double samples, double prior)
{
    if (!pool && prior < DIAGONAL_PRIOR) prior = DIAGONAL_PRIOR;
    const double a = samples + prior > 0 ? samples / (samples + prior) : 0;
    if (pool) {
        for (size_t i = 0; i < dim * dim; ++i) h[i] = a * h[i] + (1 - a) * pool[i];
        return a;
    }
    double mean = 0;
    for (size_t i = 0; i < dim; ++i) mean += h[i * dim + i] / (double)dim;
    if (!(mean > 0)) mean = 1;
    for (size_t i = 0; i < dim * dim; ++i)
        h[i] = i % (dim + 1) ? a * h[i] : (samples * h[i] + DIAGONAL_PRIOR * mean) / (samples + DIAGONAL_PRIOR);
    return a;
}

static void prepare_moment(double *h, size_t n, struct prepared *p)
{
    struct rotation rotation = rotation_make(n);
    const bool old_serial = serial_apply;
    serial_apply |= quant_factor_variant() != NULL;  // the streamed expert loops already allocate outer workers
    quant_prepare(h, n, &rotation, p);
    serial_apply = old_serial;
    rotation_free(&rotation);
}

// d = SiLU(x G^T) * (x U^T) for n rows of x (d: n x F; scratch n x F), or relu2(x U^T) with the clamp of a gate-free
// expert (clamp > 0; gate unused), rounded to E4M3 blocks when down reads it so (round).
static void down_inputs(const float *x, size_t n, const float *gate, const float *up, size_t F, size_t W, float *scratch,
                        float *d, float clamp, bool round)
{
    if (clamp > 0) {
        product(x, n, up, F, W, d);
        tech_relu2_tanh(d, n * F, clamp);
        if (round) e4m3_blocks_round(d, n * F);
        return;
    }
    product(x, n, gate, F, W, d);
    product(x, n, up, F, W, scratch);
    for (size_t i = 0; i < n * F; ++i) d[i] = d[i] / (1 + expf(-d[i])) * scratch[i];
}

// The layer's FFN input moment over all N tokens, every token alike.
static double *pooled_moment(const float *x, size_t N, size_t W)
{
    double *h = moment_new(W);
    for (size_t t = 0; t < N; t += 4096) moment_add(h, x + t * W, N - t < 4096 ? N - t : 4096, W);
    moment_scale(h, W, N);
    return h;
}

// Ridge regression toward the original router, from mean x x^T and mean z x^T.
static void solve_router(float *router, double *a, double *rhs, size_t W, size_t E, bool bf16)
{
    double trace = 0;
    for (size_t i = 0; i < W; ++i) trace += a[i * W + i];
    if (bf16 && trace == 0) return;  // no input signal: keep the original BF16 router
    // A shared router's deviations feed later visits of the same block, so keep a stronger prior on looped fits.
    const double mu = (bf16 ? 1e-1 : 1e-3) * trace / W;
    for (size_t i = 0; i < W; ++i) a[i * W + i] += mu;
    for (size_t i = 0; i < E * W; ++i) rhs[i] += mu * router[i];
    __LAPACK_int n = (__LAPACK_int)W, nrhs = (__LAPACK_int)E, info;
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    dposv_("U", &n, &nrhs, a, &n, rhs, &n, &info);  // the symmetric matrix has identical row/column-major layouts
    BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
    check(info == 0, "router refit: dposv failed (%d)", (int)info);
    for (size_t i = 0; i < E * W; ++i) {
        if (bf16) {
            const uint32_t bits = (uint32_t)bfloat16_bits((float)rhs[i]) << 16;
            memcpy(router + i, &bits, sizeof(bits));
        } else router[i] = (float)(_Float16)rhs[i];
    }
}

static void refit_router(float *router, const float *x, const float *z, size_t N, size_t W, size_t E, const double *pool)
{
    double *stats = checked_malloc((W + E) * W * sizeof(double)), *rhs = stats + W * W;
    memcpy(stats, pool, W * W * sizeof(double));
    memset(rhs, 0, W * E * sizeof(double));
    moment_cross(rhs, z, x, N, E, W, 1.0f / (float)N);
    solve_router(router, stats, rhs, W, E, false);
    free(stats);
}

void router_moments(double *stats, const float *x, const float *targets, size_t tokens, size_t width, size_t experts)
{
    moment_add(stats, x, tokens, width);
    moment_cross(stats + width * width, targets, x, tokens, experts, width, 1.0f);
}

void fit_applied_router(float *router, double *stats, size_t tokens, size_t width, size_t experts)
{
    for (size_t i = 0; i < (width + experts) * width; ++i) stats[i] /= tokens;
    solve_router(router, stats, stats + width * width, width, experts, true);
}

// Per-worker buffers of the two functions below, sized for the most tokens one expert gets. n: the current expert's
// tokens; g: the moment products of its down inputs, chunk by chunk, until its turn adds them to the layer's pool.
struct expert_work {
    size_t *index, n, chunks, capacity;  // capacity: the rows the buffers hold
    float *gate, *xe, *scratch, *d, *ye, *yf, *wg, *wu, *wd, *vg, *vu, *vd, *g;
    float *aim;  // compensation: the original gate and up's down inputs, weighted as a moment's rows (NULL: off)
    double *h, *hd;
    float *pq[EXPERT_PAIR_WIDTHS], *pv[EXPERT_PAIR_WIDTHS];  // measure with pairs: per width 1 to 4 the down inputs and the quantized down matrix
};
enum { MOMENT_ROWS = 4096 };  // rows per moment product

// The most tokens routed to one expert (at least 1).
static size_t most_routed(const uint32_t *chosen, size_t N, size_t K, size_t E)
{
    size_t *count = calloc(E, sizeof(size_t)), most = 1;
    check(count != NULL, "out of memory");
    for (size_t i = 0; i < N * K; ++i) ++count[chosen[i]];
    for (size_t e = 0; e < E; ++e) most = count[e] > most ? count[e] : most;
    free(count);
    return most;
}

// Bytes of one worker: its buffers and what GPTQ allocates on the way. measure: yf, and two prepared inputs at once.
// pairs: the down inputs and down matrices kept for widths 1 (ternary), 2, 3 and 4.
static size_t work_bytes(size_t most, size_t W, size_t F, bool measure, bool pairs)
{
    const size_t chunks = (most + MOMENT_ROWS - 1) / MOMENT_ROWS, a = quantize_prepared_bytes(F, W), b = quantize_prepared_bytes(W, F);
    return most * (sizeof(size_t) + sizeof(float) + (2 * W + (W > F ? W : F) + F + (measure ? W : 0)) * sizeof(float))
           + 6 * F * W * sizeof(float) + (W * W + F * F) * sizeof(double) + chunks * F * F * sizeof(float)
           + quant_prepare_bytes(W) + (measure ? quant_prepare_bytes(F) : 0) + (a > b ? a : b)
           + (quant_compensate() ? (most * F + W * F + F * F) * sizeof(float) + 2 * F * F * sizeof(double) : 0)
           + (pairs ? EXPERT_PAIR_WIDTHS * (most * F + W * F) * sizeof(float) : 0);
}

static void work_open(struct expert_work *w, size_t most, size_t W, size_t F, bool measure, bool pairs)
{
    w->index = checked_malloc(most * sizeof(size_t)), w->gate = checked_malloc(most * sizeof(float));
    w->xe = checked_malloc(most * W * sizeof(float)), w->scratch = checked_malloc(most * (W > F ? W : F) * sizeof(float));
    w->d = checked_malloc(most * F * sizeof(float)), w->ye = checked_malloc(most * W * sizeof(float));
    w->yf = measure ? checked_malloc(most * W * sizeof(float)) : NULL;
    w->wg = checked_malloc(F * W * sizeof(float)), w->wu = checked_malloc(F * W * sizeof(float)), w->wd = checked_malloc(W * F * sizeof(float));
    w->vg = checked_malloc(F * W * sizeof(float)), w->vu = checked_malloc(F * W * sizeof(float)), w->vd = checked_malloc(W * F * sizeof(float));
    w->g = checked_malloc((most + MOMENT_ROWS - 1) / MOMENT_ROWS * F * F * sizeof(float));
    w->h = moment_new(W), w->hd = moment_new(F);
    w->aim = quant_compensate() ? checked_malloc(most * F * sizeof(float)) : NULL;
    for (int i = 0; i < EXPERT_PAIR_WIDTHS; ++i) {
        w->pq[i] = pairs ? checked_malloc(most * F * sizeof(float)) : NULL;
        w->pv[i] = pairs ? checked_malloc(W * F * sizeof(float)) : NULL;
    }
    w->n = w->chunks = 0, w->capacity = most;
}

static void work_close(struct expert_work *w)
{
    free(w->index), free(w->gate), free(w->xe), free(w->scratch), free(w->d), free(w->ye), free(w->yf), free(w->wg);
    free(w->wu), free(w->wd), free(w->vg), free(w->vu), free(w->vd), free(w->g), free(w->h), free(w->hd), free(w->aim);
    for (int i = 0; i < EXPERT_PAIR_WIDTHS; ++i) free(w->pq[i]), free(w->pv[i]);
}

// Expert e's tokens gathered into w->xe; returns how many.
static size_t gather(struct expert_work *w, const float *x, const uint32_t *chosen, const float *weight, size_t N, size_t K,
                     size_t W, unsigned e)
{
    const size_t n = routed(chosen, weight, N, K, e, w->index, w->gate);
    for (size_t t = 0; t < n; ++t) memcpy(w->xe + t * W, x + w->index[t] * W, W * sizeof(float));
    return n;
}

// The routing of N tokens by a router (E x W) on their FFN inputs x (widths: the layer's, pruned experts never chosen).
static void route(const struct model *m, const float *router, const float *x, size_t N, const unsigned *widths,
                  uint32_t *chosen, float *weight, float *logits)
{
    product(x, N, router, m->experts, m->width, logits);
    reference_route(m, logits, N, widths, chosen, weight);
}

// One layer's expert loops (ordered_for): what every expert reads, and the sums the commits add in expert order.
struct experts_job {
    const struct model *m;
    const struct reference_layer *y;
    const struct stacked_expert_source *stacked;
    const struct expert_options *o;
    const float *x, *weight;
    const uint32_t *chosen;
    size_t N, pairs;
    struct expert_work *work;  // per worker
    size_t row_length;         // measure: tokens per calibration row (by_language)
    const uint8_t *language;
    const double *pool;
    const float *reads;        // compensation: the layer's correction of gate and up for the inputs x (W x W), or NULL
    double *down_pool, *samples;
    float *out;
    const unsigned *bits;      // quantize: the experts' widths, their codes and offsets, the unpacking rotation
    uint8_t *codes;
    const size_t *offset;
    const struct rotation *rotation;
    double *errors;            // measure: per expert and width, and the codes kept per width (or NULL)
    uint8_t *const *kept;
    const bool *estimated;     // measure, single width: per expert, outside the sample (NULL: all measured)
    unsigned estimate;         // the widths those leave to estimate_widths
    unsigned layer, measured;  // measured: the widths measured at this layer (bit b: width b)
    const float *logits;       // measure: the FP router's logits (N x experts), the pruned width's fall-through: per
    const uint32_t *fall;      // token the expert that replaces any one of its experts, and its output (N x width)
    _Float16 *fall_out;
    double *by_language;       // measure: errors by the rows' languages (or NULL)
    double *pair_errors;       // measure: the pair table, and its languages (or NULL)
    double *pair_language;
    double *merges;            // measure: the merge analysis (or NULL), the experts' sketches, the random signs of the
    float *sketch;             // sketch (width x MERGE_SKETCH) and the most similar expert of each
    const float *signs;
    const uint32_t *partner;
    float clamp;               // gate-free experts (up, relu2, down) with this clamp, 0: SwiGLU
    bool round;                // gate-free experts' inputs rounded to E4M3 blocks (binding round_input): x is, d is made so
    const struct moe_p *route; // measure: the router's score (NULL: reference_route) and its selection bias (sigmoid)
    const float *bias;
};

// The routing of n tokens from their router logits (overwritten), as the layer routes: route NULL reference_route, else
// its score (sigmoid: top-k of score + bias); widths: pruned experts never chosen.
static void layer_route(const struct model *m, const struct moe_p *route, const float *bias, float *logits, size_t n,
                        const unsigned *widths, uint32_t *chosen, float *weight)
{
    if (route && route->score == SCORE_SIGMOID)
        moe_route_sigmoid(logits, n, m->experts, m->experts_per_token, bias, route->scale, widths, chosen, weight);
    else if (route) moe_route_softmax(logits, n, m->experts, m->experts_per_token, route->renormalize, widths, chosen, weight);
    else reference_route(m, logits, n, widths, chosen, weight);
}

// The products of the down inputs' moment over w->n rows of w->d, chunk by chunk (moment_add's, summed at the turn).
static void down_products(struct expert_work *w, size_t F)
{
    const double start = seconds();
    w->chunks = 0;
    for (size_t t = 0; t < w->n; t += MOMENT_ROWS, ++w->chunks)
        moment_product(w->d + t * F, w->n - t < MOMENT_ROWS ? w->n - t : MOMENT_ROWS, F, w->g + w->chunks * F * F);
    timers[TIME_MOMENTS] += seconds() - start;
}

// The expert's own down moment over its n rows of d into w->hd, rounded through float. Pass 2 computes it again rather
// than keeping every expert's from pass 1: 512 experts of hidden 4096 would hold 34 GB.
static void down_moment(const struct experts_job *j, struct expert_work *w, const float *d, size_t n)
{
    const size_t F = j->m->expert_hidden;
    weighted_moment(d, w->gate, n, F, j->o->weighting, w->scratch, w->hd);
    for (size_t i = 0; i < F * F; ++i) w->hd[i] = (float)w->hd[i];
}

// In expert order: the expert's down moment products into the pool.
static void commit_down(void *context, unsigned worker, size_t e)
{
    (void)e;
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const size_t F = j->m->expert_hidden;
    for (size_t k = 0; k < w->chunks; ++k) moment_sum(j->down_pool, w->g + k * F * F, F);
    j->pairs += w->n;
}

// In expert order, as the reference adds them: the expert's outputs times their gate weights into out.
static void commit_out(void *context, unsigned worker, size_t e)
{
    (void)e;
    struct experts_job *j = context;
    const struct expert_work *w = j->work + worker;
    const size_t W = model_expert_width(j->m);
    for (size_t t = 0; t < w->n; ++t)
        for (size_t k = 0; k < W; ++k) j->out[w->index[t] * W + k] += w->ye[t * W + k] * w->gate[t];
}

static void fitting_weight(const struct experts_job *j, unsigned e, int which, float *into)
{
    if (j->stacked) reference_stacked_expert(j->stacked, e, which, into);
    else reference_expert(j->m, j->y, e, which, into);
}

// An expert matrix at WIDTH_MX4: the source's MXFP4 bytes as they are (values, then E8M0 scales), and its values.
static void mx4_matrix(const struct experts_job *j, unsigned e, int which, uint8_t *codes, float *values)
{
    const struct binding *b = !j->stacked ? NULL : which == 2 ? j->stacked->down_each : which == 1 ? j->stacked->up_each : NULL;
    const struct tensor *t = b ? b->experts[e] : NULL, *s = b && b->expert_scales ? b->expert_scales[e] : NULL;
    check(t && s && b->source == SRC_MXFP4 && s->dtype == DTYPE_U8 && t->rank == 2,
          "experts: width mx4 keeps MXFP4 experts with E8M0 scales, one tensor per expert");
    const size_t rows = t->shape[0], columns = 2 * t->shape[1];
    check(tensor_elements(s) == rows * columns / 32, "experts: %s: unexpected MXFP4 scales", t->name);
    memcpy(codes, t->data, rows * columns / 2), memcpy(codes + rows * columns / 2, s->data, rows * columns / 32);
    unpack_matrix(codes, rows, columns, WIDTH_MX4, NULL, values);
    for (size_t i = 0; i < rows * columns; ++i) check(isfinite(values[i]), "experts: %s: invalid E8M0 scale", t->name);
}

// The expert's gate or up as it is fitted: moved for the quantized layers' inputs when the layer has a correction.
static void fitting_read(const struct experts_job *j, unsigned e, int which, float *into)
{
    fitting_weight(j, e, which, into);
    if (j->reads) compensate_read(into, j->m->expert_hidden, model_expert_width(j->m), j->reads);
}

// Compensation (quant.h): down (W x F) moved to answer on the inputs its quantized gate and up give as it did on the
// original ones' (w->aim), over the expert's own n tokens weighted as its moment and shrunk as it: right after
// down_moment, which leaves that in w->hd and its rows in w->scratch.
static void compensate_down(const struct experts_job *j, struct expert_work *w, size_t n, float *down)
{
    const size_t F = j->m->expert_hidden;
    double sum = 0;
    for (size_t t = 0; t < n; ++t) sum += j->o->weighting ? pow(w->gate[t], j->o->weighting) : 1;
    if (!(sum > 0) || !isfinite(sum)) return;  // zero or non-finite routing mass: leave down unchanged
    double *h = checked_malloc(2 * F * F * sizeof(double)), *c = h + F * F;
    memcpy(h, w->hd, F * F * sizeof(double));
    memset(c, 0, F * F * sizeof(double));
    moment_cross(c, w->aim, w->scratch, n, F, F, 1.0f);
    for (size_t i = 0; i < F * F; ++i) c[i] = c[i] / sum - h[i];  // normalize in double to avoid FP32 inf
    const double samples = sample_weight(w->gate, n, j->o->weighting), own = shrink(h, NULL, F, samples, j->o->prior);
    for (size_t i = 0; i < F * F; ++i) c[i] *= own;
    float *a = ridge_solve(h, c, F, F, samples);
    compensate_read(down, model_expert_width(j->m), F, a);
    free(h), free(a);
}

// Quantize, pass 1: gate and up against the expert's input moment shrunk toward the pool, then the moment of down's
// inputs through them.
static void quantize_gate_up(void *context, unsigned worker, size_t item)
{
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const struct model *m = j->m;
    const struct expert_options *o = j->o;
    const size_t W = model_expert_width(m), F = m->expert_hidden, K = m->experts_per_token;
    const unsigned e = (unsigned)item, bits = j->bits[e];
    if (bits == WIDTH_PRUNED) {  // no codes; the router never chooses it
        w->n = w->chunks = 0, j->samples[e] = 0;
        return;
    }
    const size_t n = w->n = gather(w, j->x, j->chosen, j->weight, j->N, K, W, e);
    uint8_t *codes = j->codes + j->offset[e];
    const unsigned gate = expert_gate_width(bits);
    if (bits == WIDTH_MX4) {
        if (!j->clamp) mx4_matrix(j, e, 0, codes, w->vg), codes += pack_bytes(F, W, gate);
        mx4_matrix(j, e, 1, codes, w->vu);
    } else {
        shrink(w->h, j->pool, W, weighted_moment(w->xe, w->gate, n, W, o->weighting, w->scratch, w->h), o->prior);
        struct prepared p;
        prepare_moment(w->h, W, &p);
        if (!j->clamp) {
            fitting_read(j, e, 0, w->wg);
            quantize_prepared(w->wg, F, &p, gate, w->vg, codes);
            codes += pack_bytes(F, W, gate);
        }
        fitting_read(j, e, 1, w->wu);
        quantize_prepared(w->wu, F, &p, gate, w->vu, codes);
        quant_prepared_free(&p);
    }
    j->samples[e] = sample_weight(w->gate, n, o->weighting);
    if (!j->down_pool) return;
    down_inputs(w->xe, n, w->vg, w->vu, F, W, w->scratch, w->d, j->clamp, j->round);
    down_products(w, F);
}

// Quantize, pass 2: down against its shrunk moment, then the expert's output from its codes.
static void quantize_down(void *context, unsigned worker, size_t item)
{
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const struct model *m = j->m;
    const size_t W = model_expert_width(m), F = m->expert_hidden, K = m->experts_per_token;
    const unsigned e = (unsigned)item, bits = j->bits[e];
    w->n = 0;
    if (bits == WIDTH_PRUNED) return;
    uint8_t *codes = j->codes + j->offset[e];
    const unsigned gate = expert_gate_width(bits), down = expert_down_width(bits);
    const size_t gate_bytes = pack_bytes(F, W, gate);
    if (bits == WIDTH_MX4) mx4_matrix(j, e, 2, codes + (model_expert_matrices(m) - 1) * gate_bytes, w->vd);
    else {  // down's inputs again through gate and up from their codes (pass 1's values, bit for bit)
        const size_t n = gather(w, j->x, j->chosen, j->weight, j->N, K, W, e);
        if (!j->clamp) unpack_matrix(codes, F, W, gate, j->rotation, w->vg);
        unpack_matrix(codes + (j->clamp ? 0 : gate_bytes), F, W, gate, j->rotation, w->vu);
        down_inputs(w->xe, n, w->vg, w->vu, F, W, w->scratch, w->d, j->clamp, j->round);
        if (w->aim) {
            if (!j->clamp) fitting_read(j, e, 0, w->wg);
            fitting_read(j, e, 1, w->wu);
            down_inputs(w->xe, n, w->wg, w->wu, F, W, w->scratch, w->aim, j->clamp, j->round);
            for (size_t t = 0; t < n; ++t) {
                const float s = (float)sqrt(j->o->weighting ? pow(w->gate[t], j->o->weighting) : 1);
                for (size_t k = 0; k < F; ++k) w->aim[t * F + k] *= s;
            }
        }
        down_moment(j, w, w->d, n);
        fitting_weight(j, e, 2, w->wd);
        if (w->aim && n) compensate_down(j, w, n, w->wd);
        shrink(w->hd, j->down_pool, F, j->samples[e], j->o->prior);
        struct prepared p;
        prepare_moment(w->hd, F, &p);
        quantize_prepared(w->wd, W, &p, down, w->vd, codes + (model_expert_matrices(m) - 1) * gate_bytes);
        quant_prepared_free(&p);
    }
    if (!j->out) return;  // the bound decoder advances with its own complete block, including shared experts
    const size_t n = w->n = gather(w, j->x, j->chosen, j->weight, j->N, K, W, e);
    if (!n) return;
    unpack_matrix(codes, F, W, gate, j->rotation, w->vg);  // quantize_prepared's values, bit for bit
    unpack_matrix(codes + gate_bytes, F, W, gate, j->rotation, w->vu);
    down_inputs(w->xe, n, w->vg, w->vu, F, W, w->scratch, w->d, 0, false);
    product(w->d, n, w->vd, W, F, w->ye);
}

// x: the experts' inputs (N x their width); z: the router's (N x width), NULL: x. bias: a sigmoid router's selection bias.
// reads: the correction of gate and up for x (struct experts_job), or NULL.
static void fit_experts(struct quantized_model *q, unsigned l, const struct stream *stream, struct rows c,
                        const struct expert_options *o, const struct op *moe, size_t slot, const struct reference_layer *y,
                        const struct stacked_expert_source *stacked, const float *router, const float *x, const double *pool,
                        const float *z, const float *bias, const float *reads)
{
    const struct model *m = q->values.model;
    const size_t W = model_expert_width(m), F = m->expert_hidden, E = m->experts, K = m->experts_per_token, N = c.count * c.length;
    const unsigned *bits = q->expert_bits + (size_t)l * E;
    float *logits = checked_malloc(N * E * sizeof(float)), *weight = checked_malloc(N * K * sizeof(float));
    uint32_t *chosen = checked_malloc(N * K * sizeof(uint32_t));
    if (stream) route(m, router, x, N, bits, chosen, weight, logits);
    else {
        product(z ? z : x, N, router, E, m->width, logits);
        if (moe->p.moe.score == SCORE_SIGMOID)
            moe_route_sigmoid(logits, N, E, K, bias, moe->p.moe.scale, bits, chosen, weight);
        else moe_route_softmax(logits, N, E, K, moe->p.moe.renormalize, bits, chosen, weight);
    }
    free(logits);
    const size_t most = most_routed(chosen, N, K, E);
    const size_t fixed = N * W * sizeof(float), each = work_bytes(most, W, F, false, false);
    const unsigned workers = stream ? memory_workers(fixed, each, (unsigned)E)
                                    : resident_memory_workers(fixed, each, (unsigned)E);
    struct expert_work *work = checked_malloc(workers * sizeof(*work));
    for (unsigned i = 0; i < workers; ++i) work_open(work + i, most, W, F, false, false);

    // Pass 1, expert by expert: gate and up, then the moments of down's inputs through them. Pass 2: down against its
    // moment shrunk toward their pool (compensation: its own diagonal), and the expert's output. Several experts at once
    // within the memory budget, the sums in expert order.
    if (q->codes) q->packed[slot] = q->codes + q->codes_offset[slot];
    q->packed_bytes[slot] = layer_expert_bytes(m, bits, 0);
    if (!q->packed[slot]) q->packed[slot] = checked_malloc(q->packed_bytes[slot]);
    size_t *offset = checked_malloc(E * sizeof(size_t));
    for (size_t e = 0, at = 0; e < E; at += expert_bytes(m, bits[e]), ++e) offset[e] = at;
    struct rotation rotation = rotation_make(W);
    struct experts_job job = {.m = m, .y = y, .stacked = stacked, .o = o, .x = x, .weight = weight, .chosen = chosen, .N = N, .work = work,
                              .pool = pool, .reads = reads, .down_pool = quant_compensate() ? NULL : moment_new(F),
                              .samples = checked_malloc(E * sizeof(double)), .bits = bits,
                              .codes = q->packed[slot], .offset = offset, .rotation = &rotation,
                              .clamp = moe->p.moe.activation == ACT_SWIGLU ? 0 : moe->p.moe.clamp,
                              .round = stacked && stacked->up_each && stacked->up_each->round_input};
    ordered_for(E, workers, &job, quantize_gate_up, commit_down);
    if (job.down_pool && job.pairs) moment_scale(job.down_pool, F, job.pairs);
    if (stream) {
        job.out = calloc(N * W, sizeof(float));
        check(job.out != NULL, "out of memory");
    }
    ordered_for(E, workers, &job, quantize_down, stream ? commit_out : NULL);
    rotation_free(&rotation);
    // The layer's output, and the routing counts of the quantized model (the hot-first order of the expert file).
    float *row = stream ? checked_malloc(c.length * W * sizeof(float)) : NULL;
    for (size_t r = 0; r < c.count; ++r) {
        if (stream) {
            stream_read(stream, r, 1, row);
            for (size_t i = 0; i < c.length * W; ++i) row[i] += job.out[r * c.length * W + i];
            stream_write(stream, r, 1, row);
        }
        if (o->focus >= 0 && o->language && o->language[r] != o->focus) continue;
        for (size_t i = r * c.length * K; i < (r + 1) * c.length * K; ++i) ++q->expert_uses[(size_t)l * E + chosen[i]];
    }
    for (unsigned i = 0; i < workers; ++i) work_close(work + i);
    free(work), free(row), free(job.out), free(offset), free(job.samples), free(job.down_pool);
    free(chosen), free(weight);
    model_drop_pages(m);
}

// The regression (W x W) of what the original model's FFN inputs differ by on this one's (x, their moment pool): original
// holds its rows between attention and FFN.
static float *read_correction(const struct model *m, const float *norm, const struct stream *original, struct rows c,
                              const float *x, const double *pool)
{
    const size_t W = m->width, L = c.length, N = c.count * L;
    float *row = checked_malloc(L * W * sizeof(float));
    double *h = checked_malloc(W * W * sizeof(double)), *cross = calloc(W * W, sizeof(double));
    check(cross != NULL, "out of memory");
    for (size_t r = 0; r < c.count; ++r) {
        const float *own = x + r * L * W;
        stream_read(original, r, 1, row);
        tech_rms(row, L, W, m->norm_eps, norm, row);
        for (size_t i = 0; i < L * W; ++i) row[i] -= own[i];
        moment_cross(cross, row, own, L, W, W, 1.0f / (float)N);
    }
    memcpy(h, pool, W * W * sizeof(double));
    float *a = ridge_solve(h, cross, W, W, (double)N);
    free(row), free(h), free(cross);
    return a;
}

void quantize_routed_experts(struct quantized_model *q, unsigned l, const struct stream *stream, const struct stream *original,
                             struct rows c, const struct expert_options *o)
{
    struct reference_layer *y = reference_layer(&q->values, l);
    const struct model *m = q->values.model;
    const size_t W = m->width, E = m->experts, N = c.count * c.length;
    const struct op *moe;
    const size_t slot = calibrate_collection(m->composition, l, &moe);
    check(slot != SIZE_MAX, "quantize: missing expert collection for layer %u", l);
    const unsigned *bits = q->expert_bits + (size_t)l * E;
    float *x = checked_malloc(N * W * sizeof(float));
    ffn_inputs(m, y, stream, c, x);
    double *pool = pooled_moment(x, N, W);

    // The router (refit to the FP model's logits, or the checkpoint's), in FP16; then every token's routing.
    if (o->targets) {
        if (!q->routers) {
            q->routers = calloc(m->layers, sizeof(float *));
            check(q->routers != NULL, "out of memory");
        }
        q->routers[l] = checked_malloc(E * W * sizeof(float));
        memcpy(q->routers[l], y->router.data, E * W * sizeof(float));
        refit_router(q->routers[l], x, o->targets + (size_t)l * N * E, N, W, E, pool);
        memcpy(y->router.data, q->routers[l], E * W * sizeof(float));
    } else {
        for (size_t i = 0; i < E * W; ++i) y->router.data[i] = (float)(_Float16)y->router.data[i];
    }
    float *reads = original ? read_correction(m, y->ffn_norm, original, c, x, pool) : NULL;
    fit_experts(q, l, stream, c, o, moe, slot, y, NULL, y->router.data, x, pool, NULL, NULL, reads);
    y->packed = q->packed[slot], y->bits = bits[0], y->expert_bits = bits;
    free(x), free(pool), free(reads);
}

void quantize_bound_experts(struct quantized_model *q, unsigned l, struct rows c, const struct expert_options *o,
                             const float *x, const float *routed)
{
    const struct model *m = q->values.model;
    const struct composition *com = m->composition;
    const struct op *moe;
    const size_t slot = calibrate_collection(com, l, &moe), W = m->width;
    // A sigmoid router keeps the checkpoint's weights and selection bias: router targets are softmax-logit fits.
    check(slot != SIZE_MAX && !o->targets && m->expert_hidden % QUANT_GROUP == 0
          && (moe->p.moe.score == SCORE_SOFTMAX || (moe->p.moe.renormalize && op_binding(com, moe, (int)l, SLOT_ROUTER_BIAS)->tensor)),
          "calibrate: unsupported bound expert geometry, score or router targets");
    const unsigned *width = q->expert_bits + (size_t)l * m->experts;
    unsigned active = 0;
    for (unsigned e = 0; e < m->experts; ++e) {
        const unsigned k = width[e];
        const unsigned gate = expert_gate_width(k), down = expert_down_width(k);
        const bool projected = gate >= 1 && gate <= 4 && down >= 1 && down <= 4 && k == expert_projection_v1(gate, down);
        check(k <= 6 || k == 8 || k == WIDTH_MX4 || projected, "calibrate: unsupported bound expert width %u", k);
        active += k != WIDTH_PRUNED;
    }
    check(active >= moe->p.moe.top_k, "calibrate: insufficient active experts in bound layer %u", l);
    const struct binding *gate = op_binding(com, moe, (int)l, SLOT_EXPERT_GATE_UP);
    const struct binding *up = op_binding(com, moe, (int)l, SLOT_EXPERT_UP);
    const struct binding *down = op_binding(com, moe, (int)l, SLOT_EXPERT_DOWN);
    const struct tensor *router = op_binding(com, moe, (int)l, SLOT_ROUTER)->tensor;
    struct stacked_expert_source stacked = {.gate_up = gate->tensor, .down = down->tensor, .model = m};
    if (up->experts && down->experts) stacked = (struct stacked_expert_source){.model = m, .up_each = up, .down_each = down};
    else check(gate->tensor && down->tensor && gate->source == SRC_PLAIN && down->source == SRC_PLAIN,
               "calibrate: bound experts require plain stacked gate/up and down tensors, or one tensor per expert");
    float *raw = checked_malloc((size_t)m->experts * W * sizeof(float)), *bias = NULL;
    reference_widen(router, 0, (size_t)m->experts * W, raw);
    if (moe->p.moe.score == SCORE_SIGMOID) {
        bias = checked_malloc(m->experts * sizeof(float));
        reference_widen(op_binding(com, moe, (int)l, SLOT_ROUTER_BIAS)->tensor, 0, m->experts, bias);
    }
    const size_t D = model_expert_width(m);
    check(D == W || routed, "calibrate: latent experts need their router's input");
    double *pool = pooled_moment(x, c.count * c.length, D);
    fit_experts(q, l, NULL, c, o, moe, slot, NULL, &stacked, raw, x, pool, routed, bias, NULL);
    free(raw), free(pool), free(bias);
}

// The expert that replaces another of token i's experts when that one is pruned (the router's next choice; the same
// whichever of its experts goes), from the layer's FP logits: the one chosen with the first pruned but not before.
static uint32_t fall_through(const struct model *m, const struct moe_p *route, const float *bias, const float *logits,
                             const uint32_t *chosen, unsigned *mask, float *row, uint32_t *again, float *weight)
{
    const size_t E = m->experts, K = m->experts_per_token;
    memcpy(row, logits, E * sizeof(float));
    mask[chosen[0]] = WIDTH_PRUNED;
    layer_route(m, route, bias, row, 1, mask, again, weight);
    mask[chosen[0]] = 1;
    for (size_t k = 0; k < K; ++k) {
        bool known = false;
        for (size_t i = 0; i < K; ++i) known |= again[k] == chosen[i];
        if (!known) return again[k];
    }
    fail("experts: no fall-through expert");
}

// Measure, pass 1: the FP expert's outputs and the moment of its down inputs; then its outputs on the tokens it takes
// over when one of theirs is pruned (fall_out; rows of its own, so workers write them side by side).
static void measure_outputs(void *context, unsigned worker, size_t item)
{
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const struct model *m = j->m;
    const size_t W = model_expert_width(m), F = m->expert_hidden, K = m->experts_per_token;
    const unsigned e = (unsigned)item;
    const size_t n = w->n = gather(w, j->x, j->chosen, j->weight, j->N, K, W, e);
    if (j->samples) j->samples[e] = 0;
    w->chunks = 0;
    bool falls = false;
    for (size_t i = 0; j->fall && i < j->N && !falls; ++i) falls = j->fall[i] == e;
    if (!n && !falls) return;
    if (!j->clamp) fitting_weight(j, e, 0, w->wg);
    fitting_weight(j, e, 1, w->wu), fitting_weight(j, e, 2, w->wd);
    if (n) {
        down_inputs(w->xe, n, w->wg, w->wu, F, W, w->scratch, w->d, j->clamp, j->round);
        product(w->d, n, w->wd, W, F, w->ye);
        if (j->samples) {
            j->samples[e] = sample_weight(w->gate, n, j->o->weighting);
            if (j->down_pool) down_products(w, F);
        }
    }
    if (!falls) return;
    const size_t most = w->capacity;
    size_t *rows = checked_malloc(most * sizeof(size_t));
    for (size_t i = 0, c = 0; i <= j->N; ++i) {  // in chunks of most rows: xe, d and scratch are free once commit has them
        if (i < j->N && j->fall[i] == e) memcpy(w->xe + c * W, j->x + i * W, W * sizeof(float)), rows[c++] = i;
        if (c == most || (i == j->N && c)) {
            down_inputs(w->xe, c, w->wg, w->wu, F, W, w->scratch, w->d, j->clamp, j->round);
            product(w->d, c, w->wd, W, F, w->yf);
            for (size_t t = 0; t < c; ++t)
                for (size_t k = 0; k < W; ++k) j->fall_out[rows[t] * W + k] = (_Float16)w->yf[t * W + k];
            c = 0;
        }
    }
    free(rows);
}

static void commit_outputs(void *context, unsigned worker, size_t e)
{
    commit_out(context, worker, e);
    commit_down(context, worker, e);
}

// The pruned width: per token of expert e the change of the layer's output when e is pruned, summed in squares. The
// router (reference_route with e masked) gives the new set, e's other experts with their weights times a common c and
// the fall-through f; so the new output is c (out - g_e y_e) + w_f y_f.
static void pruned_errors(const struct experts_job *j, const struct expert_work *w, size_t n, unsigned e, double *error,
                          double *language)
{
    const struct model *m = j->m;
    const size_t W = model_expert_width(m), E = m->experts, K = m->experts_per_token;
    unsigned *mask = checked_malloc(E * sizeof(unsigned));
    float *row = checked_malloc(E * sizeof(float)), *weight = checked_malloc(K * sizeof(float));
    uint32_t *again = checked_malloc(K * sizeof(uint32_t));
    for (size_t k = 0; k < E; ++k) mask[k] = 1;
    mask[e] = WIDTH_PRUNED;
    for (size_t t = 0; t < n; ++t) {
        const size_t i = w->index[t];
        memcpy(row, j->logits + i * E, E * sizeof(float));
        layer_route(m, j->route, j->bias, row, 1, mask, again, weight);
        double kept = 0, now = 0, wf = 0;
        for (size_t k = 0; k < K; ++k) {
            if (again[k] == j->fall[i]) { wf = weight[k]; continue; }
            now += weight[k];
            for (size_t q = 0; q < K; ++q) if (j->chosen[i * K + q] == again[k]) kept += j->weight[i * K + q];
        }
        const double c = kept > 0 ? now / kept : 0, g = w->gate[t];
        const float *out = j->out + i * W, *ye = w->yf + t * W;
        const _Float16 *yf = j->fall_out + i * W;
        double s = 0;
        for (size_t k = 0; k < W; ++k) {
            const double d = c * (out[k] - g * ye[k]) + wf * yf[k] - out[k];
            s += d * d;
        }
        *error += s;
        if (language) language[j->language[i / j->row_length]] += s;
    }
    free(mask), free(row), free(weight), free(again);
}

// The squared change of the expert's output on its n tokens (ye against yf) times their squared gate weights, also
// split by the rows' languages into language when given.
static double replay_error(const struct experts_job *j, const struct expert_work *w, size_t n, double *language)
{
    const size_t W = model_expert_width(j->m);
    double error = 0;
    for (size_t t = 0; t < n; ++t) {
        double s = 0;
        for (size_t k = 0; k < W; ++k) {
            const double dk = (double)w->ye[t * W + k] - w->yf[t * W + k];
            s += dk * dk;
        }
        error += s * w->gate[t] * w->gate[t];
        if (language) language[j->language[w->index[t] / j->row_length]] += s * w->gate[t] * w->gate[t];
    }
    return error;
}

// Measure, pass 2: the expert at each width, its output error on its tokens, squared gate weights (its share of the
// layer's output error). With pair_errors also the mixed pairs (ternary ones where width 1 is measured), from kept inputs.
static void measure_widths(void *context, unsigned worker, size_t item)
{
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const struct model *m = j->m;
    const struct expert_options *o = j->o;
    const size_t W = model_expert_width(m), F = m->expert_hidden, E = m->experts, K = m->experts_per_token;
    const unsigned e = (unsigned)item, gated = !j->clamp;  // 1: a gate before up (SwiGLU)
    const size_t n = gather(w, j->x, j->chosen, j->weight, j->N, K, W, e);
    const unsigned measured = j->estimated && j->estimated[e] ? j->measured & ~j->estimate : j->measured;
    // No routed tokens means zero replay error, but held-out probes still need their codes.
    unsigned fit = measured & ~(1u << WIDTH_PRUNED);
    if (!n)
        for (unsigned i = 0; i < EXPERT_WIDTHS; ++i)
            if (!j->kept[i]) fit &= ~(1u << (EXPERT_MIN_BITS + i));
    if (n || fit) {
        if (gated) fitting_weight(j, e, 0, w->wg);
        fitting_weight(j, e, 1, w->wu), fitting_weight(j, e, 2, w->wd);
        down_inputs(w->xe, n, w->wg, w->wu, F, W, w->scratch, w->d, j->clamp, j->round);
        product(w->d, n, w->wd, W, F, w->yf);
    }
    struct prepared p = {0}, pd = {0};
    if (fit) {
        shrink(w->h, j->pool, W, weighted_moment(w->xe, w->gate, n, W, o->weighting, w->scratch, w->h), o->prior);
        down_moment(j, w, w->d, n);
        if (w->aim) memcpy(w->aim, w->scratch, n * F * sizeof(float));
        shrink(w->hd, j->down_pool, F, j->samples[e], o->prior);
        prepare_moment(w->h, W, &p);
        prepare_moment(w->hd, F, &pd);
    }
    const unsigned affine = (1u << EXPERT_PAIR_MIN | 1u << 3 | 1u << EXPERT_PAIR_MAX);
    const bool pairs = j->pair_errors && (measured & affine) == affine;
    const bool ternary_pairs = pairs && (measured >> EXPERT_PAIR_TERNARY & 1);
    for (unsigned b = EXPERT_MIN_BITS; b < EXPERT_MIN_BITS + EXPERT_WIDTHS; ++b) {
        const size_t at_error = ((size_t)j->layer * E + e) * EXPERT_WIDTHS + b - EXPERT_MIN_BITS;
        double *language = j->by_language ? j->by_language + at_error * CORPUS_LANGUAGES : NULL;
        if (!(measured >> b & 1)) {
            j->errors[at_error] = NAN;
            for (int k = 0; language && k < CORPUS_LANGUAGES; ++k) language[k] = NAN;
            continue;
        }
        for (int k = 0; language && k < CORPUS_LANGUAGES; ++k) language[k] = 0;
        double error = 0;
        if (b == WIDTH_PRUNED && n) {
            pruned_errors(j, w, n, e, &error, language);
        } else if (fit >> b & 1) {
            uint8_t *at = j->kept[b - EXPERT_MIN_BITS] ? j->kept[b - EXPERT_MIN_BITS] + e * expert_bytes(m, b) : NULL;
            // GPTQ overwrites its input. The final width can consume the original matrices directly.
            const bool last = !(fit >> (b + 1));
            const size_t bytes = F * W * sizeof(float);
            const bool pair = b == EXPERT_PAIR_TERNARY ? ternary_pairs : pairs && b >= EXPERT_PAIR_MIN && b <= EXPERT_PAIR_MAX;
            float *d = pair ? w->pq[b - EXPERT_PAIR_TERNARY] : w->d;
            float *vd = pair && !w->aim ? w->pv[b - EXPERT_PAIR_TERNARY] : w->vd;
            if (!last) {
                if (gated) memcpy(w->vg, w->wg, bytes);
                memcpy(w->vu, w->wu, bytes);
                memcpy(vd, w->wd, bytes);
            }
            if (gated) quantize_prepared(last ? w->wg : w->vg, F, &p, b, w->vg, at);
            quantize_prepared(last ? w->wu : w->vu, F, &p, b, w->vu,
                              at ? at + gated * pack_bytes(F, W, b) : NULL);
            if (n) down_inputs(w->xe, n, w->vg, w->vu, F, W, w->scratch, d, j->clamp, j->round);
            struct prepared pd_q = {0};
            if (w->aim && n) {
                down_moment(j, w, d, n), compensate_down(j, w, n, last ? w->wd : vd);
                if (pair) memcpy(w->pv[b - EXPERT_PAIR_TERNARY], last ? w->wd : vd, bytes);  // for this gate width's pairs
                shrink(w->hd, j->down_pool, F, j->samples[e], j->o->prior);
                prepare_moment(w->hd, F, &pd_q);
            }
            quantize_prepared(last ? w->wd : vd, W, w->aim && n ? &pd_q : &pd, b, vd,
                              at ? at + (gated + 1) * pack_bytes(F, W, b) : NULL);
            if (w->aim && n) quant_prepared_free(&pd_q);
            if (n) {
                product(d, n, vd, W, F, w->ye);
                error = replay_error(j, w, n, language);
            }
        }
        j->errors[at_error] = error / j->N;
        for (int k = 0; language && k < CORPUS_LANGUAGES; ++k) language[k] /= j->N;
    }
    for (unsigned i = 0; j->pair_errors && i < EXPERT_PAIRS; ++i) {
        const size_t at_error = ((size_t)j->layer * E + e) * EXPERT_PAIRS + i;
        double *language = j->pair_language ? j->pair_language + at_error * CORPUS_LANGUAGES : NULL;
        const bool measured = expert_pair_ternary(i) ? ternary_pairs : pairs;
        for (int k = 0; language && k < CORPUS_LANGUAGES; ++k) language[k] = measured ? 0 : NAN;
        double error = measured ? 0 : NAN;
        if (measured && n) {
            const unsigned gate = expert_pair_gate(i), down = expert_pair_down(i);
            const float *vd = w->pv[down - EXPERT_PAIR_TERNARY];
            if (w->aim) {  // down fitted to this gate width's inputs and moment (matches quantize_down)
                struct prepared pd_q;
                vd = memcpy(w->vd, w->pv[gate - EXPERT_PAIR_TERNARY], F * W * sizeof(float));
                down_moment(j, w, w->pq[gate - EXPERT_PAIR_TERNARY], n);
                shrink(w->hd, j->down_pool, F, j->samples[e], j->o->prior);
                prepare_moment(w->hd, F, &pd_q);
                quantize_prepared(w->vd, W, &pd_q, down, w->vd, NULL);
                quant_prepared_free(&pd_q);
            }
            product(w->pq[gate - EXPERT_PAIR_TERNARY], n, vd, W, F, w->ye);
            error = replay_error(j, w, n, language);
        }
        j->pair_errors[at_error] = measured ? error / j->N : NAN;
        for (int k = 0; measured && language && k < CORPUS_LANGUAGES; ++k) language[k] /= j->N;
    }
    quant_prepared_free(&p), quant_prepared_free(&pd);
}

// ---- Single width (MODELC_MOE_SINGLE_WIDTH=1) ----
// Every expert at 3 bits; 2 and 4 bits (and the pairs, which need them) on a sample, the rest estimated as their 3-bit
// error times the sample's median ratio. Qwen4, 10,240 experts: 2 bits 3.88x (p10-p90 3.76-4.08), 4 bits 0.247x.

struct routed_count { size_t tokens; uint32_t expert; };
static int by_tokens(const void *a, const void *b)
{
    const struct routed_count *x = a, *y = b;
    if (x->tokens != y->tokens) return x->tokens < y->tokens ? -1 : 1;
    return x->expert < y->expert ? -1 : 1;
}

// The experts to estimate (out, per expert): all but max(ceil(fraction E), least) of them, evenly spaced in the order of
// their routed tokens (the rarest and the hottest among them). Experts under QUANT_GROUP tokens are always measured (their
// ratios differ, and unused ones cost little). Returns how many are estimated: 0 when the sample would be all the others.
static size_t estimated_experts(const uint32_t *chosen, size_t routes, size_t E, double fraction, size_t least, bool *out)
{
    struct routed_count *order = checked_malloc(E * sizeof(*order));
    for (size_t e = 0; e < E; ++e) order[e] = (struct routed_count){0, (uint32_t)e}, out[e] = false;
    for (size_t i = 0; i < routes; ++i) ++order[chosen[i]].tokens;
    qsort(order, E, sizeof(*order), by_tokens);
    size_t first = 0, sample = (size_t)ceil(fraction * (double)E);
    while (first < E && order[first].tokens < QUANT_GROUP) ++first;
    const size_t live = E - first;
    if (sample < least) sample = least;
    if (sample < 2) sample = 2;
    const size_t estimated = live > sample ? live - sample : 0;
    for (size_t i = first; estimated && i < E; ++i) out[order[i].expert] = true;
    for (size_t i = 0; estimated && i < sample; ++i) out[order[first + i * (live - 1) / (sample - 1)].expert] = false;
    free(order);
    return estimated;
}

static int by_value(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Fills the estimated experts' skipped widths and pairs, also by language, and reports the sample's ratios.
static void estimate_widths(const struct experts_job *j, size_t count)
{
    const size_t E = j->m->experts, first = (size_t)j->layer * E;
    double *ratio = checked_malloc(E * sizeof(double));
    fprintf(stderr, "experts: layer %u single width: %zu of %zu experts at 3 bits only; sample ratios to 3 bits", j->layer, count, E);
    for (unsigned column = 0; column < EXPERT_WIDTHS + EXPERT_PAIRS; ++column) {
        const bool pair = column >= EXPERT_WIDTHS;
        if (pair ? !j->pair_errors : !(j->estimate >> (column + EXPERT_MIN_BITS) & 1)) continue;
        const size_t stride = pair ? EXPERT_PAIRS : EXPERT_WIDTHS, at = pair ? column - EXPERT_WIDTHS : column;
        double *errors = pair ? j->pair_errors : j->errors, *language = pair ? j->pair_language : j->by_language;
        size_t n = 0;
        for (size_t e = 0; e < E; ++e) {
            const double base = j->errors[(first + e) * EXPERT_WIDTHS + 3 - EXPERT_MIN_BITS];
            const double value = errors[(first + e) * stride + at];
            if (!j->estimated[e] && base > 0 && isfinite(value)) ratio[n++] = value / base;
        }
        if (!n) {  // a pair the sample does not measure either (ternary not offered) stays unmeasured
            check(pair, "experts: layer %u: no sample ratio at %u bits", j->layer, column + EXPERT_MIN_BITS);
            continue;
        }
        qsort(ratio, n, sizeof(double), by_value);
        const double median = (ratio[(n - 1) / 2] + ratio[n / 2]) / 2;
        if (!pair) fprintf(stderr, ", %u bits %.3f (p10 %.3f, p90 %.3f, %zu experts)", column + EXPERT_MIN_BITS, median,
                           ratio[n / 10], ratio[n - 1 - n / 10], n);
        for (size_t e = 0; e < E; ++e) {
            if (!j->estimated[e]) continue;
            const size_t base = (first + e) * EXPERT_WIDTHS + 3 - EXPERT_MIN_BITS, to = (first + e) * stride + at;
            errors[to] = median * j->errors[base];
            for (int g = 0; language && g < CORPUS_LANGUAGES; ++g)
                language[to * CORPUS_LANGUAGES + g] = median * j->by_language[base * CORPUS_LANGUAGES + g];
        }
    }
    fputc('\n', stderr);
    free(ratio);
}

// ---- Expert merge analysis ----

// The outputs of every expert on the sample tokens (every N / MERGE_SAMPLE-th), projected to MERGE_SKETCH dimensions by
// fixed random signs (a Johnson-Lindenstrauss sketch: inner products and norms kept within a few percent).
enum { MERGE_SKETCH = 256 };
static void sketch_expert(void *context, unsigned worker, size_t item)
{
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const struct model *m = j->m;
    const size_t W = m->width, F = m->expert_hidden, S = j->N < MERGE_SAMPLE ? j->N : MERGE_SAMPLE;
    const unsigned e = (unsigned)item;
    reference_expert(m, j->y, e, 0, w->wg), reference_expert(m, j->y, e, 1, w->wu), reference_expert(m, j->y, e, 2, w->wd);
    for (size_t t = 0; t < S; ++t) memcpy(w->xe + t * W, j->x + t * (j->N / S) * W, W * sizeof(float));
    down_inputs(w->xe, S, w->wg, w->wu, F, W, w->scratch, w->d, 0, false);
    product(w->d, S, w->wd, W, F, w->ye);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)S, MERGE_SKETCH, (int)W, 1, w->ye, (int)W, j->signs,
                MERGE_SKETCH, 0, j->sketch + e * S * MERGE_SKETCH, MERGE_SKETCH);
}

static int by_similarity(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

// Expert e served by its partner c: the output error on e's tokens, and the weight residual after matching c's hidden
// units to e's. The greedy matching can only overstate the residual against the optimal one, so a candidate it rejects
// by a wide margin stays rejected.
static void merge_expert(void *context, unsigned worker, size_t item)
{
    struct experts_job *j = context;
    struct expert_work *w = j->work + worker;
    const struct model *m = j->m;
    const size_t W = m->width, F = m->expert_hidden, E = m->experts, K = m->experts_per_token;
    const unsigned e = (unsigned)item, c = j->partner[e];
    double *field = j->merges + ((size_t)j->layer * E + e) * MERGE_FIELDS;
    const size_t n = gather(w, j->x, j->chosen, j->weight, j->N, K, W, e);
    reference_expert(m, j->y, e, 0, w->wg), reference_expert(m, j->y, e, 1, w->wu), reference_expert(m, j->y, e, 2, w->wd);
    reference_expert(m, j->y, c, 0, w->vg), reference_expert(m, j->y, c, 1, w->vu), reference_expert(m, j->y, c, 2, w->vd);
    double error = 0;
    if (n) {
        down_inputs(w->xe, n, w->wg, w->wu, F, W, w->scratch, w->d, 0, false);
        product(w->d, n, w->wd, W, F, w->yf);
        down_inputs(w->xe, n, w->vg, w->vu, F, W, w->scratch, w->d, 0, false);
        product(w->d, n, w->vd, W, F, w->ye);
        for (size_t t = 0; t < n; ++t)
            for (size_t k = 0; k < W; ++k) {
                const double d = (double)w->ye[t * W + k] - w->yf[t * W + k];
                error += d * d * w->gate[t] * w->gate[t];
            }
    }
    field[2] = error / j->N;
    // Hidden unit f of an expert: its gate row, up row and down column (3W values). Cosines of e's units against c's.
    float *a = checked_malloc(F * 3 * W * sizeof(float)), *b = checked_malloc(F * 3 * W * sizeof(float));
    float *cosine = checked_malloc(F * F * sizeof(float));
    for (size_t f = 0; f < F; ++f) {
        memcpy(a + f * 3 * W, w->wg + f * W, W * sizeof(float)), memcpy(a + f * 3 * W + W, w->wu + f * W, W * sizeof(float));
        memcpy(b + f * 3 * W, w->vg + f * W, W * sizeof(float)), memcpy(b + f * 3 * W + W, w->vu + f * W, W * sizeof(float));
        for (size_t k = 0; k < W; ++k) a[f * 3 * W + 2 * W + k] = w->wd[k * F + f], b[f * 3 * W + 2 * W + k] = w->vd[k * F + f];
    }
    double total = 0;
    for (size_t i = 0; i < F * 3 * W; ++i) total += (double)a[i] * a[i];
    product(a, F, b, F, 3 * W, cosine);  // inner products first; the residual reads them
    double *na = checked_malloc(F * sizeof(double)), *nb = checked_malloc(F * sizeof(double));
    for (size_t f = 0; f < F; ++f) {
        na[f] = nb[f] = 0;
        for (size_t k = 0; k < 3 * W; ++k) na[f] += (double)a[f * 3 * W + k] * a[f * 3 * W + k], nb[f] += (double)b[f * 3 * W + k] * b[f * 3 * W + k];
    }
    // Greedy matching visits the most similar available pair first after a single sort.
    struct pair { float s; uint32_t f, g; } *pairs = checked_malloc(F * F * sizeof(*pairs));
    for (size_t f = 0; f < F; ++f)
        for (size_t g = 0; g < F; ++g) pairs[f * F + g] = (struct pair){(float)(cosine[f * F + g] / sqrt(na[f] * nb[g] + 1e-30)), (uint32_t)f, (uint32_t)g};
    qsort(pairs, F * F, sizeof(*pairs), by_similarity);
    bool *used_a = calloc(F, 1), *used_b = calloc(F, 1);
    check(used_a && used_b, "out of memory");
    double residual = 0;  // |a_f - b_g|^2 = |a_f|^2 + |b_g|^2 - 2 a_f.b_g over the matched pairs
    for (size_t i = 0; i < F * F; ++i) {
        const uint32_t f = pairs[i].f, g = pairs[i].g;
        if (used_a[f] || used_b[g]) continue;
        used_a[f] = used_b[g] = true;
        residual += na[f] + nb[g] - 2 * cosine[f * F + g];
    }
    free(pairs);
    field[3] = residual / total;
    free(a), free(b), free(cosine), free(na), free(nb), free(used_a), free(used_b);
}

// The merge analysis of one layer: sketches, each expert's most similar one, then merge_expert.
static void measure_merges(struct experts_job *j, unsigned workers)
{
    const size_t E = j->m->experts, W = j->m->width, S = j->N < MERGE_SAMPLE ? j->N : MERGE_SAMPLE, D = S * MERGE_SKETCH;
    float *signs = checked_malloc(W * MERGE_SKETCH * sizeof(float));
    uint64_t state = 0x2545f4914f6cdd1du;
    for (size_t i = 0; i < W * MERGE_SKETCH; ++i) {
        state ^= state << 13, state ^= state >> 7, state ^= state << 17;
        signs[i] = (float)((state & 1 ? 1 : -1) / sqrt(MERGE_SKETCH));
    }
    j->signs = signs, j->sketch = checked_malloc(E * D * sizeof(float));
    ordered_for(E, workers, j, sketch_expert, NULL);
    uint32_t *partner = checked_malloc(E * sizeof(uint32_t));
    float *gram = checked_malloc(E * E * sizeof(float));
    product(j->sketch, E, j->sketch, E, D, gram);
    for (size_t e = 0; e < E; ++e) {
        double best = -1;
        for (size_t c = 0; c < E; ++c) {
            if (c == e) continue;
            const double dot = gram[e * E + c], r2 = dot * dot / ((double)gram[e * E + e] * gram[c * E + c] + 1e-30);
            if (r2 > best) best = r2, partner[e] = (uint32_t)c;
        }
        double *field = j->merges + ((size_t)j->layer * E + e) * MERGE_FIELDS;
        field[0] = partner[e], field[1] = best;
    }
    free(j->sketch), free(signs), free(gram);
    j->partner = partner;
    ordered_for(E, workers, j, merge_expert, NULL);
    free(partner);
    j->partner = NULL, j->sketch = NULL, j->signs = NULL;
}

static void count_measured_routes(const struct model *m, struct rows c, size_t N, unsigned layer, const uint32_t *chosen,
                                  uint32_t *uses, const struct expert_domains *domains)
{
    const size_t E = m->experts, K = m->experts_per_token, stride = (size_t)m->layers * E;
    uses += (size_t)layer * E;
    if (!domains || !domains->counts) {
        for (size_t i = 0; i < N * K; ++i) ++uses[chosen[i]];
        return;
    }
    for (size_t t = 0; t < N; ++t) {
        const unsigned g = domains->language[t / c.length % c.count];
        uint64_t *counts = domains->counts + g * stride + (size_t)layer * E;
        for (size_t k = 0; k < K; ++k) {
            const uint32_t e = chosen[t * K + k];
            ++uses[e], ++counts[e];
        }
    }
}

static void measure_bound_inputs(const struct bound_text_layer *layer, const struct stream *stream, struct rows c,
                                  float *carry, float *x, size_t width)
{
    const size_t L = c.length;
    for (size_t k = 0; k < c.count; ++k) {
        stream_read(stream, k, 1, carry);
        bound_text_moe_input(layer, c.ids + k * L, (unsigned)L, carry, x + k * L * width);
    }
}

void measure_routed_experts(const struct reference *r, struct rows c, const struct expert_options *o, double *errors,
                            double *pair_errors, float *targets, uint32_t *uses, const unsigned *keep, uint8_t **kept, double *residual,
                            double *head, const struct expert_domains *domains, double *merges)
{
    const struct model *m = r->model;
    const size_t W = m->width, F = m->expert_hidden, E = m->experts, K = m->experts_per_token, N = c.count * c.length;
    const size_t L = c.length, D = model_expert_width(m);  // D: the experts' input width (a latent MoE's latent)
    const struct expert_measure_resume *resume = domains ? domains->resume : NULL;
    const bool whole = resume && resume->load;  // the whole measurement resumes, so the last layers replay too
    check(!resume || (!merges && (whole || (!targets && !kept && !head))), "experts: resuming local errors only");
    unsigned end = m->layers;
    while (resume && !whole && end && resume->restored[end - 1]) --end;
    if (!end) return;
    const struct composition *com = m->composition;
    const bool bound = com->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1;
    const size_t carry_width = W * (bound ? com->residual.streams : 1);
    const bool spill = bound && memory_budget;
    const size_t input_bytes = N * W * sizeof(float);
    const size_t fall_bytes = N * W * sizeof(_Float16);
    check(!bound || (!r->packed && !targets && !merges && !com->loop.passes && com->run_count == m->layers
                    && L && L <= com->context && K < E && F % QUANT_GROUP == 0),
          "experts: incompatible bound sensitivity geometry or options");
    check(bound || (model_expert_matrices(m) == 3 && D == W), "experts: gate-free or latent experts are measured on bound decoders");
    float *routed = NULL;  // a second-input MoE's router inputs (N x width)
    struct stream stream = stream_open(L * carry_width * sizeof(float));
    float *row = checked_malloc(stream.row_bytes);
    float *x = spill ? scratch_map_reclaimable(input_bytes) : checked_malloc(input_bytes);
    for (size_t k = 0; k < c.count; ++k) {
        if (bound) bound_text_embed(r, c.ids + k * L, (unsigned)L, row, x);
        else reference_embed(r, NULL, c.ids + k * L, L, row);
        stream_write(&stream, k, 1, row);
    }
    float *weight = checked_malloc(N * K * sizeof(float));
    uint32_t *chosen = checked_malloc(N * K * sizeof(uint32_t));
    double *samples = checked_malloc(E * sizeof(double));
    float *out = spill ? scratch_map_reclaimable(input_bytes) : checked_malloc(input_bytes);
    const unsigned all = (1u << (EXPERT_MIN_BITS + EXPERT_WIDTHS)) - (1u << EXPERT_MIN_BITS);
    const unsigned wanted = o->widths ? o->widths & all : all;
    const char *single = getenv("MODELC_MOE_SINGLE_WIDTH"), *share = getenv("MODELC_MOE_SINGLE_SAMPLE");
    const char *fewest = getenv("MODELC_MOE_SINGLE_MIN");
    const bool single_width = single && atoi(single);
    const double sample = share && *share ? atof(share) : 0.1;
    const size_t least = fewest && *fewest ? (size_t)atoi(fewest) : 8;
    check(!single_width || (sample > 0 && sample <= 1), "MODELC_MOE_SINGLE_SAMPLE: expected a fraction in (0, 1]");
    check(!domains || domains->language || !(domains->counts || domains->errors || domains->pair_errors),
          "experts: errors by domain need the rows' domains");
    unsigned pending = 0, finished = 0;  // layers left to measure and measured here, for the progress line
    double spent = 0;
    for (unsigned l = 0; l < end; ++l) pending += !(resume && resume->restored[l]);
    const double begin = seconds();
    for (unsigned l = 0; l < end; ++l) {
        const double start = seconds();
        const bool restored = resume && resume->restored[l];
        struct bound_text_layer *layer = NULL;
        struct stacked_expert_source source = {.model = m};
        struct reference_layer bound_weights = {0};
        const struct reference_layer *y;
        const struct moe_p *route = NULL;
        float *bias = NULL;
        bool advanced = false;  // the stream already holds the layer's output (the whole application ran for the inputs)
        double square = 0;
        if (bound) {
            const struct op *moe;
            check(com->run[l].layer == l, "experts: unsupported bound run at layer %u", l);
            layer = bound_text_layer_open(r, com->run + l);
            if (calibrate_collection(com, l, &moe) == SIZE_MAX) {  // no experts: the layer runs, nothing to measure
                for (size_t k = 0; k < c.count; ++k) {
                    stream_read(&stream, k, 1, row);
                    bound_text_apply(layer, c.ids + k * L, (unsigned)L, row, NULL, false);
                    for (size_t i = 0; i < L * carry_width; ++i) square += (double)row[i] * row[i];
                    stream_write(&stream, k, 1, row);
                }
                for (size_t i = (size_t)l * E * EXPERT_WIDTHS; i < (size_t)(l + 1) * E * EXPERT_WIDTHS; ++i) errors[i] = 0;
                residual[l] = square / N;
                bound_text_layer_close(layer);
                model_drop_pages(m);
                if (!restored) ++finished, --pending, spent += seconds() - start;
                fprintf(stderr, "experts: layer %u has no experts\n", l);
                continue;
            }
            const struct moe_p *p = &moe->p.moe;
            const bool sigmoid = p->score == SCORE_SIGMOID && op_binding(com, moe, (int)l, SLOT_ROUTER_BIAS)->tensor;
            check(sigmoid || (p->score == SCORE_SOFTMAX && p->renormalize == m->norm_topk_prob),
                  "experts: unsupported bound router at layer %u", l);
            route = p;
            if (sigmoid) {
                bias = checked_malloc(E * sizeof(float));
                reference_widen(op_binding(com, moe, (int)l, SLOT_ROUTER_BIAS)->tensor, 0, E, bias);
            }
            source.gate_up = op_binding(com, moe, (int)l, SLOT_EXPERT_GATE_UP)->tensor;
            source.down = op_binding(com, moe, (int)l, SLOT_EXPERT_DOWN)->tensor;
            const struct binding *up = op_binding(com, moe, (int)l, SLOT_EXPERT_UP), *down = op_binding(com, moe, (int)l, SLOT_EXPERT_DOWN);
            if (up->experts && down->experts) source.up_each = up, source.down_each = down;
            const struct tensor *router = op_binding(com, moe, (int)l, SLOT_ROUTER)->tensor;
            float *data = checked_malloc(E * W * sizeof(float));
            reference_widen(router, 0, E * W, data);
            bound_weights.router = (struct matrix){data, E, W, false}, y = &bound_weights;
            if (moe->in[1]) {  // inputs and router inputs in one run of the whole layer, which advances the stream
                if (!routed) routed = checked_malloc(N * W * sizeof(float));
                for (size_t k = 0; k < c.count; ++k) {
                    stream_read(&stream, k, 1, row);
                    bound_text_routed_inputs(layer, c.ids + k * L, (unsigned)L, row, x + k * L * D, routed + k * L * W);
                    for (size_t i = 0; i < L * carry_width; ++i) square += (double)row[i] * row[i];
                    stream_write(&stream, k, 1, row);
                }
                advanced = true;
            } else measure_bound_inputs(layer, &stream, c, row, x, W);
            // The experts' inputs as their products read them (the router reads its own, unrounded).
            check(!up->round_input || moe->in[1], "experts: rounded expert inputs need the router's own input");
            if (up->round_input) e4m3_blocks_round(x, N * D);
        } else {
            y = reference_layer(r, l);
            check(y->router.data != NULL, "experts: layer %u is dense", l);
            ffn_inputs(m, y, &stream, c, x);
        }
        double *pool = restored ? NULL : pooled_moment(x, N, D), *down_pool = restored || quant_compensate() ? NULL : moment_new(F);
        float *logits = targets ? targets + (size_t)l * N * E : checked_malloc(N * E * sizeof(float));
        product(advanced ? routed : x, N, y->router.data, E, W, logits);
        float *p = checked_malloc(N * E * sizeof(float));
        memcpy(p, logits, N * E * sizeof(float));  // the targets keep the logits; routing overwrites its copy
        layer_route(m, route, bias, p, N, NULL, chosen, weight);
        free(p);
        if (!restored) count_measured_routes(m, c, N, l, chosen, uses, domains);
        const unsigned measured = restored ? 0 : wanted | (keep ? keep[l] & all : 0);
        // The pruned width's fall-through experts: per token, and their outputs (pass 1).
        uint32_t *fall = NULL;
        _Float16 *fall_out = NULL;  // FP16: it enters only the pruned width's error (half the 30B's 671 MB)
        if (measured & 1u << WIDTH_PRUNED) {
            fall = checked_malloc(N * sizeof(uint32_t));
            fall_out = spill ? scratch_map_reclaimable(fall_bytes) : checked_malloc(fall_bytes);
            unsigned *mask = checked_malloc(E * sizeof(unsigned));
            float *buffer = checked_malloc(E * sizeof(float)), *w2 = checked_malloc(K * sizeof(float));
            uint32_t *again = checked_malloc(K * sizeof(uint32_t));
            for (size_t k = 0; k < E; ++k) mask[k] = 1;
            for (size_t i = 0; i < N; ++i) fall[i] = fall_through(m, route, bias, logits + i * E, chosen + i * K, mask, buffer, again, w2);
            free(mask), free(buffer), free(w2), free(again);
        }
        // Pass 1: the FP experts' outputs (the stream) and their down inputs' moments. Pass 2: each expert at each
        // width. Several experts at once within the memory budget (the kept codes counted), the sums in expert order.
        uint8_t *codes[EXPERT_WIDTHS] = {NULL};
        size_t kept_bytes = 0;
        for (unsigned b = EXPERT_MIN_BITS; keep && kept && b < EXPERT_MIN_BITS + EXPERT_WIDTHS; ++b)
            if (keep[l] >> b & 1 && b != WIDTH_PRUNED) {
                const size_t bytes = layer_expert_bytes(m, NULL, b);
                kept_bytes += bytes;
                codes[b - EXPERT_MIN_BITS] = kept[l * EXPERT_WIDTHS + b - EXPERT_MIN_BITS]
                                            = spill ? scratch_map_reclaimable(bytes) : scratch_map(bytes);
            }
        if (restored && whole) resume->load(resume->context, l, codes);
        size_t most = most_routed(chosen, N, K, E);
        if (keep && keep[l] & MERGE_ANALYSIS && most < MERGE_SAMPLE) most = MERGE_SAMPLE;
        const size_t each = work_bytes(most, D, F, true, pair_errors != NULL);
        const size_t upcoming = kept_bytes + input_bytes + (fall_out ? fall_bytes : 0);
        const unsigned workers = spill ? resident_memory_workers(upcoming, each, (unsigned)E)
                                       : memory_workers(kept_bytes, each, (unsigned)E);
        struct expert_work *work = checked_malloc(workers * sizeof(*work));
        for (unsigned i = 0; i < workers; ++i) work_open(work + i, most, D, F, true, pair_errors != NULL);
        memset(out, 0, N * W * sizeof(float));
        struct experts_job job = {.m = m, .y = y, .stacked = bound ? &source : NULL, .o = o, .x = x,
                                  .weight = weight, .chosen = chosen, .N = N, .work = work,
                                  .pool = pool, .down_pool = down_pool, .samples = restored ? NULL : samples,
                                  .out = out, .errors = errors, .kept = codes, .layer = l, .measured = measured,
                                  .logits = logits, .fall = fall, .fall_out = fall_out, .by_language = domains ? domains->errors : NULL,
                                  .pair_errors = pair_errors, .pair_language = domains ? domains->pair_errors : NULL,
                                  .row_length = L, .language = domains ? domains->language : NULL, .route = route, .bias = bias,
                                  .clamp = route && route->activation != ACT_SWIGLU ? route->clamp : 0,
                                  .round = source.up_each && source.up_each->round_input};
        // The FP contribution and its expert-order accumulation still advance the carry.
        ordered_for(E, workers, &job, measure_outputs, restored ? commit_out : commit_outputs);
        if (!restored) {
            if (down_pool && job.pairs) moment_scale(down_pool, F, job.pairs);
            if (spill) {
                scratch_drop(out);
                scratch_drop(fall_out);
            }
            // Widths whose codes are kept (the probes') are measured on every expert.
            const unsigned estimate = single_width && measured >> 3 & 1
                                          ? measured & (1u << 2 | 1u << 4) & ~(keep ? keep[l] : 0) : 0;
            bool *estimated = estimate ? checked_malloc(E * sizeof(bool)) : NULL;
            const size_t skipped = estimate ? estimated_experts(chosen, N * K, E, sample, least, estimated) : 0;
            if (skipped) job.estimated = estimated, job.estimate = estimate;
            ordered_for(E, workers, &job, measure_widths, NULL);
            if (skipped) estimate_widths(&job, skipped);
            else if (estimate) fprintf(stderr, "experts: layer %u single width: too few experts to sample, all measured\n", l);
            free(estimated);
            if (resume) resume->save(resume->context, l, codes);
        }
        if (merges && keep && keep[l] & MERGE_ANALYSIS) job.merges = merges, measure_merges(&job, workers);
        for (unsigned i = 0; i < workers; ++i) work_close(work + i);
        free(work), free(pool), free(down_pool), free(fall);
        if (!targets) free(logits);
        if (spill) {
            for (size_t i = 0; i < EXPERT_WIDTHS; ++i) scratch_drop(codes[i]);
            scratch_drop(x);
            scratch_drop(out);
            scratch_unmap_reclaimable(fall_out);
        } else free(fall_out);
        // The layer's output into the stream; its mean square per token. Bound: the MoE of every row first from the
        // inputs in x, a batch of rows at a time, into out (free again).
        for (size_t k = 0; bound && !advanced && k < c.count; k += bound_moe_rows(L)) {
            const size_t n = c.count - k < bound_moe_rows(L) ? c.count - k : bound_moe_rows(L);
            bound_text_moe(layer, x + k * L * W, n * L, (unsigned)L, out + k * L * W, NULL);
        }
        for (size_t k = 0; !advanced && k < c.count; ++k) {
            stream_read(&stream, k, 1, row);
            if (bound) {
                bound_text_apply_moe(layer, c.ids + k * L, (unsigned)L, row, out + k * L * W);
                for (size_t i = 0; i < L * carry_width; ++i) square += (double)row[i] * row[i];
            } else for (size_t i = 0; i < L * W; ++i) row[i] += out[k * L * W + i], square += (double)row[i] * row[i];
            stream_write(&stream, k, 1, row);
        }
        residual[l] = square / N;
        if (bound) {
            bound_text_layer_close(layer);
            free(bound_weights.router.data), free(bias);
            model_drop_pages(m);
        } else reference_release(r, l);
        const double now = seconds();
        if (!restored) ++finished, --pending, spent += now - start;
        fprintf(stderr, "experts: layer %u %s (%.0f s", l, restored ? "replayed" : "measured", now - start);
        fprintf(stderr, workers > 1 ? ", %u workers)" : ")", workers);
        fprintf(stderr, ", %u/%u layers, elapsed %.0f s, ETA ", l + 1, end, now - begin);
        if (finished) fprintf(stderr, "%.0f s\n", spent / finished * pending);
        else fputs("unknown\n", stderr);
    }
    if (head) {  // the head's input moment: the final norm of the last layer's output
        memset(head, 0, W * W * sizeof(double));
        for (size_t k = 0; k < c.count; ++k) {
            stream_read(&stream, k, 1, row);
            if (bound) bound_text_merge(m, (unsigned)L, row, x);
            else reference_final_norm(r, row, L);
            moment_add(head, bound ? x : row, L, W);
        }
        moment_scale(head, W, N);
    }
    if (spill) scratch_unmap_reclaimable(x), scratch_unmap_reclaimable(out);
    else free(x), free(out);
    free(row), free(weight), free(chosen), free(samples), free(routed);
    stream_close(&stream);
}

// ---- The same measurement on the in-memory reference (a looped composition, inkling.h) ----

// One layer's tokens over all its applications (N of them): MoE inputs x, the routing, and for the pruned width the FP
// output of the layer (out), each token's fall-through expert and its output.
struct applied_job {
    const struct inkling *k;
    const struct moe_p *p;
    unsigned layer, measured;
    size_t N, T, Fp, row_length;
    const float *x, *weight, *score;  // score: N x E sigmoid scores
    const uint32_t *chosen, *fall;
    float *out, *fall_out;
    const struct prepared *input, *identity;
    double *errors, *pair_errors;
    const struct expert_domains *domains;
    uint8_t **kept;
    struct applied_work *work;
};
struct applied_work {
    size_t *index, n;
    float *gate, *xe, *hidden, *act, *yf, *ye, *gu, *down, *work, *values, *qgu, *qd;
    float *pgu[EXPERT_PAIR_WIDTHS], *pdn[EXPERT_PAIR_WIDTHS];  // with pairs: the quantized gate | up and down matrices of widths 1 to 4
};

static size_t applied_bytes(size_t most, size_t W, size_t F, size_t Fp, bool pairs)
{
    return most * (2 * sizeof(size_t) + sizeof(float) + (3 * W + 3 * F) * sizeof(float)) + (6 * F * W + 2 * Fp * W) * sizeof(float)
           + quantize_prepared_bytes(Fp, W) + (pairs ? 3 * EXPERT_PAIR_WIDTHS * F * W * sizeof(float) : 0);
}

static void applied_open(struct applied_work *w, size_t most, size_t W, size_t F, size_t Fp, bool pairs)
{
    w->index = checked_malloc(2 * most * sizeof(size_t)), w->gate = checked_malloc(most * sizeof(float));
    w->xe = checked_malloc(most * W * sizeof(float)), w->hidden = checked_malloc(most * 2 * F * sizeof(float));
    w->act = checked_malloc(most * F * sizeof(float)), w->yf = checked_malloc(most * W * sizeof(float));
    w->ye = checked_malloc(most * W * sizeof(float)), w->gu = checked_malloc(2 * F * W * sizeof(float));
    w->down = checked_malloc(W * F * sizeof(float)), w->work = checked_malloc(Fp * W * sizeof(float));
    w->values = checked_malloc(Fp * W * sizeof(float)), w->qgu = checked_malloc(2 * F * W * sizeof(float));
    w->qd = checked_malloc(W * F * sizeof(float));
    for (int i = 0; i < EXPERT_PAIR_WIDTHS; ++i) {
        w->pgu[i] = pairs ? checked_malloc(2 * F * W * sizeof(float)) : NULL;
        w->pdn[i] = pairs ? checked_malloc(W * F * sizeof(float)) : NULL;
    }
}

static void applied_close(struct applied_work *w)
{
    free(w->index), free(w->gate), free(w->xe), free(w->hidden), free(w->act), free(w->yf), free(w->ye), free(w->gu);
    free(w->down), free(w->work), free(w->values), free(w->qgu), free(w->qd);
    for (int i = 0; i < EXPERT_PAIR_WIDTHS; ++i) free(w->pgu[i]), free(w->pdn[i]);
}

static void applied_expert(const struct applied_job *j, struct applied_work *w, const float *gu, const float *down, size_t n,
                           float *y)
{
    const size_t W = j->k->model->width, F = j->p->hidden;
    moe_expert_capped(j->p, &(struct matrix){(float *)gu, 2 * F, W, false}, &(struct matrix){(float *)down, W, F, false}, w->xe, n,
                      w->hidden, w->act, y, false, false);
}

static void applied_widen(const struct applied_job *j, unsigned e, const struct applied_work *work)
{
    if (memory_budget) inkling_expert_weights_reclaim(j->k, j->layer, e, work->gu, work->down);
    else inkling_expert_weights(j->k, j->layer, e, work->gu, work->down);
}

// Pass 1 (the pruned width only): each expert's FP outputs, weighted into out in expert order (commit), and on the tokens
// it would take over (fall_out).
static void applied_outputs(void *context, unsigned worker, size_t item)
{
    const struct applied_job *j = context;
    struct applied_work *w = j->work + worker;
    const size_t W = j->k->model->width, K = j->p->top_k;
    const unsigned e = (unsigned)item;
    applied_widen(j, e, w);
    w->n = routed(j->chosen, j->weight, j->N, K, e, w->index, w->gate);
    for (size_t t = 0; t < w->n; ++t) memcpy(w->xe + t * W, j->x + w->index[t] * W, W * sizeof(float));
    if (w->n) applied_expert(j, w, w->gu, w->down, w->n, w->yf);
    size_t n = 0, *rows = w->index + w->n;  // the fall-through tokens (the buffers hold the most of either kind)
    for (size_t i = 0; i < j->N; ++i)
        if (j->fall[i] == e) memcpy(w->xe + n * W, j->x + i * W, W * sizeof(float)), rows[n++] = i;
    if (!n) return;
    applied_expert(j, w, w->gu, w->down, n, w->ye);
    for (size_t t = 0; t < n; ++t)
        for (size_t c = 0; c < W; ++c) j->fall_out[rows[t] * W + c] = w->ye[t * W + c];
}

static void applied_commit(void *context, unsigned worker, size_t item)
{
    const struct applied_job *j = context;
    const struct applied_work *w = j->work + worker;
    const size_t W = j->k->model->width;
    (void)item;
    for (size_t t = 0; t < w->n; ++t)
        for (size_t c = 0; c < W; ++c) j->out[w->index[t] * W + c] += w->yf[t * W + c] * w->gate[t];
}

// The squared change of the expert's output on its n tokens (ye against yf) times their squared gate weights, also
// split by the rows' domains into language when given.
static double applied_error(const struct applied_job *j, const struct applied_work *w, size_t n, double *language)
{
    const size_t W = j->k->model->width;
    double sum = 0;
    for (size_t t = 0; t < n; ++t) {
        double d2 = 0;
        for (size_t k = 0; k < W; ++k) {
            const double d = (double)w->ye[t * W + k] - w->yf[t * W + k];
            d2 += d * d;
        }
        sum += d2 * w->gate[t] * w->gate[t];
        if (language) language[j->domains->language[w->index[t] % j->T / j->row_length]] += d2 * w->gate[t] * w->gate[t];
    }
    return sum;
}

// Pass 2: the expert at each measured width, quantized as quantize_collection does, its output error on its tokens times
// their squared gate weights; the pruned width from the layer's FP output and the fall-through.
static void applied_widths(void *context, unsigned worker, size_t item)
{
    const struct applied_job *j = context;
    struct applied_work *w = j->work + worker;
    const struct model *m = j->k->model;
    const size_t W = m->width, F = j->p->hidden, Fp = j->Fp, E = j->p->experts, K = j->p->top_k;
    const unsigned e = (unsigned)item;
    applied_widen(j, e, w);
    const size_t n = routed(j->chosen, j->weight, j->N, K, e, w->index, w->gate);
    for (size_t t = 0; t < n; ++t) memcpy(w->xe + t * W, j->x + w->index[t] * W, W * sizeof(float));
    if (n) applied_expert(j, w, w->gu, w->down, n, w->yf);
    bool pairs = j->pair_errors != NULL;  // widths 2, 3 and 4 all measured, as the scalar rule below reads it
    for (unsigned b = EXPERT_PAIR_MIN; b <= EXPERT_PAIR_MAX; ++b) pairs &= (j->measured >> b & 1) || n < QUANT_GROUP;
    const bool ternary_pairs = pairs && ((j->measured >> EXPERT_PAIR_TERNARY & 1) || n < QUANT_GROUP);
    for (unsigned b = EXPERT_MIN_BITS; b < EXPERT_MIN_BITS + EXPERT_WIDTHS; ++b) {
        const size_t at_error = ((size_t)j->layer * E + e) * EXPERT_WIDTHS + b - EXPERT_MIN_BITS;
        double *language = j->domains && j->domains->errors ? j->domains->errors + at_error * CORPUS_LANGUAGES : NULL;
        const bool measured = (j->measured >> b & 1) || (n < QUANT_GROUP && b != WIDTH_PRUNED);
        j->errors[at_error] = NAN;
        for (unsigned g = 0; language && g < CORPUS_LANGUAGES; ++g) language[g] = measured ? 0 : NAN;
        if (!measured) continue;
        double sum = 0;
        if (b == WIDTH_PRUNED) {  // new set: e's partners times c = old sum / new sum, and f at its score over the new sum
            for (size_t t = 0; t < n; ++t) {
                const size_t i = w->index[t];
                const float *s = j->score + i * E;
                double old = 0;
                for (size_t q = 0; q < K; ++q) old += s[j->chosen[i * K + q]];
                const double now = old - s[e] + s[j->fall[i]], c = old / now, wf = s[j->fall[i]] / now * j->p->scale;
                const float *out = j->out + i * W, *ye = w->yf + t * W, *yf = j->fall_out + i * W;
                double d2 = 0;
                for (size_t k = 0; k < W; ++k) {
                    const double d = c * (out[k] - w->gate[t] * ye[k]) + wf * yf[k] - out[k];
                    d2 += d * d;
                }
                sum += d2;
                if (language) language[j->domains->language[i % j->T / j->row_length]] += d2;
            }
        } else {
            uint8_t *at = j->kept[b - EXPERT_MIN_BITS] ? j->kept[b - EXPERT_MIN_BITS] + e * expert_bytes(m, b) : NULL;
            for (int which = 0; which < 2; ++which) {
                memset(w->work, 0, Fp * W * sizeof(float));
                memcpy(w->work, w->gu + which * F * W, F * W * sizeof(float));
                quantize_prepared(w->work, Fp, j->input, b, w->values, at ? at + which * pack_bytes(Fp, W, b) : NULL);
                memcpy(w->qgu + which * F * W, w->values, F * W * sizeof(float));
            }
            memset(w->work, 0, Fp * W * sizeof(float));
            for (size_t r = 0; r < W; ++r) memcpy(w->work + r * Fp, w->down + r * F, F * sizeof(float));
            quantize_prepared(w->work, W, j->identity, b, w->values, at ? at + 2 * pack_bytes(Fp, W, b) : NULL);
            for (size_t r = 0; r < W; ++r) memcpy(w->qd + r * F, w->values + r * Fp, F * sizeof(float));
            if (n) applied_expert(j, w, w->qgu, w->qd, n, w->ye);
            sum = applied_error(j, w, n, language);
            if ((b == EXPERT_PAIR_TERNARY ? ternary_pairs : pairs && b >= EXPERT_PAIR_MIN && b <= EXPERT_PAIR_MAX)) {
                memcpy(w->pgu[b - EXPERT_PAIR_TERNARY], w->qgu, 2 * F * W * sizeof(float));
                memcpy(w->pdn[b - EXPERT_PAIR_TERNARY], w->qd, W * F * sizeof(float));
            }
        }
        j->errors[at_error] = sum / j->T;
        for (unsigned g = 0; language && g < CORPUS_LANGUAGES; ++g) language[g] /= j->T;
    }
    for (unsigned i = 0; j->pair_errors && i < EXPERT_PAIRS; ++i) {
        const size_t at_error = ((size_t)j->layer * E + e) * EXPERT_PAIRS + i;
        double *language = j->domains && j->domains->pair_errors ? j->domains->pair_errors + at_error * CORPUS_LANGUAGES : NULL;
        const bool measured = expert_pair_ternary(i) ? ternary_pairs : pairs;
        for (unsigned g = 0; language && g < CORPUS_LANGUAGES; ++g) language[g] = measured ? 0 : NAN;
        double sum = measured ? 0 : NAN;
        if (measured && n) {
            applied_expert(j, w, w->pgu[expert_pair_gate(i) - EXPERT_PAIR_TERNARY], w->pdn[expert_pair_down(i) - EXPERT_PAIR_TERNARY], n,
                           w->ye);
            sum = applied_error(j, w, n, language);
        }
        j->pair_errors[at_error] = measured ? sum / j->T : NAN;
        for (unsigned g = 0; measured && language && g < CORPUS_LANGUAGES; ++g) language[g] /= j->T;
    }
}

struct applied_input { struct stream file; float *values; };
struct applied_tap { float *x; const struct stream *file; size_t visit, columns; };
static void applied_tap(void *context, int slot, const float *x, size_t T, size_t columns)
{
    struct applied_tap *a = context;
    if (slot != TAP_MLP) return;
    const size_t bytes = T * columns * sizeof(float);
    if (a->file) {
        check(bytes == a->file->row_bytes, "experts: recurring tap size changed");
        stream_write(a->file, a->visit, 1, x);
    } else memcpy(a->x, x, bytes);
    a->columns = columns;
}

static const float *applied_input_view(struct applied_input *input, size_t bytes)
{
    if (!input->values) {
        input->values = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, input->file.fd, 0);
        check(input->values != MAP_FAILED, "experts: cannot map %zu bytes of recurring taps", bytes);
        stream_close(&input->file);
    }
    return input->values;
}

struct router_target { const struct matrix *router; float *out; };
static void router_target_tap(void *context, int slot, const float *x, size_t T, size_t columns)
{
    const struct router_target *target = context;
    if (slot != TAP_MLP) return;
    check(target->router->columns == columns, "experts: router target width differs from the MoE input");
    tech_linear(x, T, target->router, NULL, target->out);
}

void applied_router_targets(const struct reference *r, struct rows c, float *targets)
{
    const struct inkling *k = r->inkling;
    const struct model *m = r->model;
    const size_t stride = c.count * c.length * m->experts;
    struct inkling_state state;
    inkling_begin(k, &state, c.ids, c.count, c.length);
    for (unsigned a = 0; a < m->composition->run_count; ++a) {
        const unsigned l = m->composition->run[a].layer;
        struct inkling_layer y;
        inkling_layer_open(k, l, &y);
        struct router_target target = {&y.router, targets + (size_t)a * stride};
        inkling_apply(k, &state, m->composition->run + a, &y, &(struct inkling_taps){router_target_tap, NULL, &target});
        inkling_layer_close(&y);
        model_drop_pages(m);
    }
    carry_free(&state.carry);
}

void measure_applied_experts(const struct reference *r, struct rows c, const unsigned *wanted, double *errors,
                             double *pair_errors, uint32_t *uses,
                             const unsigned *keep, uint8_t **kept, double *residual, double *head, float *targets,
                             const struct expert_domains *domains)
{
    const struct inkling *k = r->inkling;
    const struct model *m = r->model;
    const struct composition *comp = m->composition;
    const size_t W = m->width, E = m->experts, K = m->experts_per_token, T = c.count * c.length, L = m->layers;
    const size_t tap_bytes = T * W * sizeof(float);
    const struct expert_measure_resume *resume = domains ? domains->resume : NULL;
    check(!resume || (!targets && !keep && !kept && !head), "experts: resuming local errors only");
    unsigned end = comp->run_count;
    while (resume && end && resume->restored[comp->run[end - 1].layer]) --end;
    if (!end) return;
    const unsigned all = (1u << (EXPERT_MIN_BITS + EXPERT_WIDTHS)) - (1u << EXPERT_MIN_BITS);
    check(!domains || domains->language, "experts: errors by domain need the rows' domains");
    unsigned *count = calloc(L, sizeof(unsigned)), *seen = calloc(L, sizeof(unsigned));
    struct applied_input *inputs = calloc(L, sizeof(*inputs));
    check(count && seen && inputs, "out of memory");
    for (unsigned a = 0; a < comp->run_count; ++a) ++count[comp->run[a].layer];
    struct inkling_state state;
    inkling_begin(k, &state, c.ids, c.count, c.length);
    for (unsigned a = 0; a < end; ++a) {
        const double start = seconds();
        const unsigned l = comp->run[a].layer;
        if (resume && resume->restored[l]) {
            struct inkling_layer y;
            inkling_layer_open(k, l, &y);
            inkling_apply(k, &state, comp->run + a, &y, NULL);
            inkling_layer_close(&y);
            model_drop_pages(m);
            continue;
        }
        const unsigned visit = seen[l]++;
        struct applied_input *input = inputs + l;
        // A shared mapping keeps dirty tap pages in RSS while the next pass visits the other layers.
        // Write recurring taps without mapping them. Only the layer being scored needs a contiguous view.
        const bool spill = memory_budget && count[l] > 1;
        if (!visit) {
            if (spill) input->file = stream_open(tap_bytes);
            else input->values = scratch_map(count[l] * tap_bytes);
        }
        struct applied_tap tap = {.x = spill ? NULL : input->values + (size_t)visit * T * W,
                                  .file = spill ? &input->file : NULL, .visit = visit};
        struct inkling_layer y;
        inkling_layer_open(k, l, &y);
        inkling_apply(k, &state, comp->run + a, &y, &(struct inkling_taps){applied_tap, NULL, &tap});
        model_drop_pages(m);
        double square = 0;
        for (size_t i = 0; i < T * W; ++i) square += (double)state.carry.h[i] * state.carry.h[i];
        residual[l] = square / T;
        if (seen[l] < count[l]) {
            inkling_layer_close(&y);
            continue;
        }
        // The layer's last application: its tokens over all of them.
        const struct op *op;
        check(calibrate_collection(comp, l, &op) != SIZE_MAX && tap.columns == W, "experts: layer %u has no experts", l);
        const struct moe_p *p = &op->p.moe;
        check(p->score == SCORE_SIGMOID && p->gate_cap, "experts: the in-memory measurement takes capped sigmoid experts");
        carry_park(&state.carry);
        const size_t N = count[l] * T, F = p->hidden, Fp = (F + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP;
        const size_t output_bytes = N * W * sizeof(float);
        const float *x = applied_input_view(input, count[l] * tap_bytes);
        float *score = checked_malloc(N * E * sizeof(float)), *weight = checked_malloc(N * K * sizeof(float));
        uint32_t *chosen = checked_malloc(N * K * sizeof(uint32_t));
        tech_linear(x, N, &y.router, NULL, score);
        if (targets) {
            const size_t stride = T * E;
            size_t visit = 0;
            for (unsigned b = 0; b < comp->run_count; ++b)
                if (comp->run[b].layer == l)
                    tech_linear(x + visit++ * T * W, T, &y.router, NULL, targets + (size_t)b * stride);
        }
        moe_route_sigmoid(score, N, E, K, y.router_bias, p->scale, NULL, chosen, weight);
        count_measured_routes(m, c, N, l, chosen, uses, domains);
        const unsigned measured = (wanted ? wanted[l] & all : all) | (keep ? keep[l] & all : 0);
        uint32_t *fall = NULL;
        float *out = NULL, *fall_out = NULL;
        size_t most = most_routed(chosen, N, K, E);
        if (measured & 1u << WIDTH_PRUNED) {  // the next expert by biased score past the chosen ones
            fall = checked_malloc(N * sizeof(uint32_t));
            size_t *falls = calloc(E, sizeof(size_t));
            check(falls != NULL, "out of memory");
            for (size_t i = 0; i < N; ++i) {
                float best = -INFINITY;
                for (size_t e = 0; e < E; ++e) {
                    bool taken = false;
                    for (size_t q = 0; q < K; ++q) taken |= chosen[i * K + q] == e;
                    const float b = score[i * E + e] + y.router_bias[e];
                    if (!taken && b > best) best = b, fall[i] = (uint32_t)e;
                }
                ++falls[fall[i]];
            }
            for (size_t e = 0; e < E; ++e) most = falls[e] > most ? falls[e] : most;
            free(falls);
            out = memory_budget ? scratch_map_reclaimable(output_bytes) : scratch_map(output_bytes);
            fall_out = memory_budget ? scratch_map_reclaimable(output_bytes) : scratch_map(output_bytes);
        }
        double *h = moment_new(W);
        moment_add(h, x, N, W);
        struct rotation rotation = rotation_make(W);
        struct prepared moment, identity;
        quant_prepare(h, W, &rotation, &moment);
        rotation_free(&rotation), free(h);
        h = identity_moment(Fp), rotation = rotation_make(Fp);
        quant_prepare(h, Fp, &rotation, &identity);
        rotation_free(&rotation), free(h);
        uint8_t *codes[EXPERT_WIDTHS] = {NULL};
        size_t kept_bytes = 0;
        for (unsigned b = EXPERT_MIN_BITS; keep && kept && b < EXPERT_MIN_BITS + EXPERT_WIDTHS; ++b)
            if (keep[l] >> b & 1 && b != WIDTH_PRUNED) {
                kept_bytes += layer_expert_bytes(m, NULL, b);
                codes[b - EXPERT_MIN_BITS] = kept[l * EXPERT_WIDTHS + b - EXPERT_MIN_BITS] = scratch_map(layer_expert_bytes(m, NULL, b));
            }
        // Both pruning outputs may become resident during the ordered pass. Account for the source expert
        // slabs and leave room for BLAS and allocator overhead beyond the explicit worker buffers.
        const size_t fixed = kept_bytes + (fall ? 2 * output_bytes : 0) + memory_budget / 32;
        const size_t each = applied_bytes(most, W, F, Fp, pair_errors != NULL) + inkling_expert_widening_bytes(k) / 2;
        const unsigned workers = resident_memory_workers(fixed, each, (unsigned)E);
        struct applied_work *work = checked_malloc(workers * sizeof(*work));
        for (unsigned i = 0; i < workers; ++i) applied_open(work + i, most, W, F, Fp, pair_errors != NULL);
        struct applied_job job = {k, p, l, measured, N, T, Fp, c.length, x, weight, score, chosen, fall, out, fall_out,
                                  &moment, &identity, errors, pair_errors, domains, codes, work};
        if (fall) {
            ordered_for(E, workers, &job, applied_outputs, applied_commit);
            if (memory_budget) scratch_drop(out), scratch_drop(fall_out);
        }
        ordered_for(E, workers, &job, applied_widths, NULL);
        if (resume) resume->save(resume->context, l, NULL);
        for (unsigned i = 0; i < workers; ++i) applied_close(work + i);
        free(work), free(score), free(weight), free(chosen), free(fall);
        if (out) {
            if (memory_budget) scratch_unmap_reclaimable(out), scratch_unmap_reclaimable(fall_out);
            else scratch_unmap(out, output_bytes), scratch_unmap(fall_out, output_bytes);
        }
        quant_prepared_free(&moment), quant_prepared_free(&identity);
        scratch_unmap(input->values, count[l] * tap_bytes), input->values = NULL;
        inkling_layer_close(&y);
        if (memory_budget) model_drop_pages(m);  // the measured widths widened the checkpoint experts again
        fprintf(stderr, "experts: layer %u measured over %u applications (%.0f s, %u workers)\n", l, count[l], seconds() - start, workers);
    }
    if (head) {
        float *final = inkling_finish(k, &state);
        memset(head, 0, W * W * sizeof(double));
        moment_add(head, final, T, W);
        moment_scale(head, W, T);
        free(final);
    } else inkling_state_free(k, &state);
    free(count), free(seen), free(inputs);
}
