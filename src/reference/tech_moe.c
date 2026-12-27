#include "../common/minifloat.h"
// Mixture of experts in FP32: the router (softmax over all logits, or sigmoid scores with a selection bias), the top-k
// (ties: the lower id), then expert by expert in id order, as transformers adds them, each expert a SwiGLU (softcapped
// when the op has caps) of its tokens times their weight. Gate and up can use two products or one over the combined gate | up rows,
// depending on the weight layout.
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "interpret.h"
#include "../quant/quant.h"
#include "../../runtime/tech/expf.h"

#define M(s) (w + (SLOT_##s - SLOT_ROUTER))

struct matrix reference_stacked_expert(const void *context, unsigned expert, int which, float *into)
{
    const struct stacked_expert_source *source = context;
    const struct binding *each = which == 2 ? source->down_each : which == 1 ? source->up_each : NULL;
    if (each) {
        const struct tensor *t = each->experts[expert];
        const size_t rows = t->shape[0], columns = t->shape[1] * (each->source == SRC_MXFP4 ? 2 : 1);
        reference_widen_binding(each, expert, 0, rows * columns, into);
        return (struct matrix){into, rows, columns, each->round_input};
    }
    const struct tensor *t = which == 2 ? source->down : source->gate_up;
    check(which >= 0 && which <= 2 && t && t->rank == 3 && expert < t->shape[0],
          "reference: invalid stacked expert access");
    const size_t rows = which == 2 ? t->shape[1] : t->shape[1] / 2, columns = t->shape[2];
    const size_t first = (which == 2 ? expert : 2 * (size_t)expert + (unsigned)which) * rows * columns;
    reference_widen(t, first, rows * columns, into);
    if (source->model && memory_budget && t->dtype == DTYPE_BF16)
        model_drop_range(source->model, t->data + first * sizeof(uint16_t), rows * columns * sizeof(uint16_t));
    return (struct matrix){into, rows, columns, false};
}

void moe_route_softmax(float *score, size_t T, size_t E, size_t K, bool renormalize, const unsigned *widths,
                       uint32_t *chosen, float *weight)
{
    for (size_t t = 0; t < T; ++t) {
        float *s = score + t * E, peak = -INFINITY, sum = 0;
        for (size_t e = 0; e < E; ++e) peak = fmaxf(peak, s[e]);
        double total = 0;
        expf_rows(s, E, peak);
        for (size_t e = 0; e < E; ++e) total += s[e];
        for (size_t e = 0; e < E; ++e) s[e] = (float)(s[e] / total);
        for (size_t e = 0; widths && e < E; ++e) if (widths[e] == WIDTH_PRUNED) s[e] = -1;
        for (size_t k = 0; k < K; ++k) {  // the largest not yet taken (taken ones are set to -1)
            size_t best = 0;
            for (size_t e = 1; e < E; ++e) if (s[e] > s[best]) best = e;
            chosen[t * K + k] = (uint32_t)best, sum += weight[t * K + k] = s[best], s[best] = -1;
        }
        for (size_t k = 0; renormalize && k < K; ++k) weight[t * K + k] /= sum;
    }
}

// One expert per worker (ordered_for): its tokens gathered, its SwiGLU on them; the outputs added in id order.
struct moe_work { float *in, *gate, *up, *down, *matrices; };
struct moe_job {
    const struct layer_weights *weights;
    const float *h, *weight;
    const size_t *first, *routes;
    size_t W, K, F, L;
    float *out;
    struct moe_work *work;
    const struct interpret_taps *taps;
};

// The expert's tokens row by row (L tokens each): every row's products start at the buffers' heads as in a call of
// its own, only the down rows go on after the previous row's.
static void moe_expert(void *context, unsigned worker, size_t item)
{
    const struct moe_job *j = context;
    struct moe_work *w = j->work + worker;
    const size_t W = j->W, K = j->K, F = j->F;
    const uint32_t e = (uint32_t)item;
    const size_t first = j->first[e], n = j->first[e + 1] - first;
    if (!n) return;
    const struct matrix gate_w = j->weights->expert(j->weights->context, e, 0, w->matrices);
    const struct matrix up_w = j->weights->expert(j->weights->context, e, 1, w->matrices + F * W);
    const struct matrix down_w = j->weights->expert(j->weights->context, e, 2, w->matrices + 2 * F * W);
    for (size_t a = 0, b; a < n; a = b) {
        const size_t row = j->routes[first + a] / K / j->L;
        for (b = a; b < n && j->routes[first + b] / K / j->L == row; ++b) {
            const size_t token = j->routes[first + b] / K;
            memcpy(w->in + (b - a) * W, j->h + token * W, W * sizeof(float));
        }
        tech_linear(w->in, b - a, &gate_w, NULL, w->gate);
        tech_linear(w->in, b - a, &up_w, NULL, w->up);
        tech_silu(w->gate, w->up, (b - a) * F);
        tech_linear(w->gate, b - a, &down_w, NULL, w->down + a * W);
    }
}

static void moe_add(void *context, unsigned worker, size_t item)
{
    const struct moe_job *j = context;
    const struct moe_work *w = j->work + worker;
    const size_t first = j->first[item], end = j->first[item + 1];
    for (size_t i = first; i < end; ++i) {
        const size_t route = j->routes[i], token = route / j->K;
        const float weight = j->weight[route];
        for (size_t c = 0; c < j->W; ++c) j->out[token * j->W + c] += w->down[(i - first) * j->W + c] * weight;
    }
}

static void moe_add_observed(void *context, unsigned worker, size_t item)
{
    const struct moe_job *j = context;
    const struct moe_work *w = j->work + worker;
    moe_add(context, worker, item);
    const size_t first = j->first[item], end = j->first[item + 1];
    for (size_t i = first; i < end; ++i)
        j->taps->routed_term(j->taps->context, (unsigned)item, j->weight[j->routes[i]], w->down + (i - first) * j->W, j->W);
}

// Softmax router: the top-k weights renormalized to sum 1 if renormalize. Within the memory budget (--memory) several
// experts run at once, their sums still in id order; one at a time in the block scratch otherwise.
static void moe_softmax(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights, const float *h,
                        size_t T, size_t L, float *out, uint32_t *chosen, const struct interpret_taps *taps)
{
    const size_t W = M(ROUTER)->columns, E = p->experts, K = p->top_k, F = p->hidden;
    float *score = tech_scratch(SCRATCH_ROUTER, T * E), *weight = checked_malloc(T * K * sizeof(float));
    for (size_t r = 0; r < T; r += L) tech_linear(h + r * W, L, M(ROUTER), NULL, score + r * E);
    moe_route_softmax(score, T, E, K, p->renormalize, weights->widths, chosen, weight);
    memset(out, 0, T * W * sizeof(float));
    size_t *first = calloc(E + 1, sizeof(*first)), *routes = checked_malloc(T * K * sizeof(*routes));
    check(first, "out of memory");
    for (size_t i = 0; i < T * K; ++i) ++first[chosen[i]];
    size_t end = 0, most = 0;
    for (size_t e = 0; e < E; ++e) {
        if (first[e] > most) most = first[e];
        end += first[e];
        first[e] = end;
    }
    first[E] = end;
    // Fill each expert's range backwards so its tokens keep their original order.
    for (size_t i = end; i > 0; --i) routes[--first[chosen[i - 1]]] = i - 1;
    unsigned workers = 1;
    if (memory_budget)
        workers = memory_workers(0, (most * (2 * W + 2 * F) + 3 * F * W) * sizeof(float), (unsigned)E);
    struct moe_work *work = checked_malloc(workers * sizeof(*work));
    if (workers == 1) {
        work[0] = (struct moe_work){tech_scratch(SCRATCH_GATHER, most * W), tech_scratch(SCRATCH_GATE, most * F),
                                    tech_scratch(SCRATCH_UP, most * F), tech_scratch(SCRATCH_EXPERT, most * W),
                                    tech_scratch(SCRATCH_WEIGHTS, 3 * F * W)};
    } else {
        for (unsigned i = 0; i < workers; ++i)
            work[i] = (struct moe_work){checked_malloc(most * W * sizeof(float)), checked_malloc(most * F * sizeof(float)),
                                        checked_malloc(most * F * sizeof(float)), checked_malloc(most * W * sizeof(float)),
                                        checked_malloc(3 * F * W * sizeof(float))};
    }
    struct moe_job job = {weights, h, weight, first, routes, W, K, F, L, out, work, taps};
    ordered_for(E, workers, &job, moe_expert, taps && taps->routed_term ? moe_add_observed : moe_add);
    if (workers > 1)
        for (unsigned i = 0; i < workers; ++i)
            free(work[i].in), free(work[i].gate), free(work[i].up), free(work[i].down), free(work[i].matrices);
    free(work), free(routes), free(first), free(weight);
}

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// The nearest E2M1 value of v (|v| <= 6 expected), rounded as the vendor's equation: half steps below 2, whole below 4,
// steps of 2 above, each to nearest even.
static float e2m1_round(float v)
{
    const float a = fabsf(v), r = a < 2 ? rintf(2 * a) / 2 : a < 4 ? rintf(a) : fminf(2 * rintf(a / 2), 6);
    return copysignf(r, v);
}

void moe_quantize_input(float *x, size_t rows, size_t columns, bool nvfp4)
{
    const size_t block = nvfp4 ? 16 : 32;
    check(columns % block == 0, "reference: %zu columns are not whole blocks of %zu", columns, block);
    if (!nvfp4) {
        e4m3_blocks_round(x, rows * columns);
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        float *row = x + r * columns, amax = 0;
        for (size_t c = 0; c < columns; ++c) amax = fmaxf(amax, fabsf(row[c]));
        const float alpha = amax / (6 * 256);
        for (size_t b = 0; b < columns; b += block) {
            float *v = row + b, top = 0;
            for (size_t i = 0; i < block; ++i) top = fmaxf(top, fabsf(v[i]));
            if (top == 0) continue;
            float best[16], error[2] = {0, 0}, candidate[2][16];
            for (int k = 0; k < 2; ++k) {  // map the block's maximum to 6 (k 0) or to 4 (k 1)
                const float scale = alpha * e4m3_round(top / (alpha * (k ? 4 : 6)));
                for (size_t i = 0; i < block; ++i) {
                    candidate[k][i] = scale > 0 ? e2m1_round(fminf(fmaxf(v[i] / scale, -6), 6)) * scale : 0;
                    error[k] += fabsf(candidate[k][i] - v[i]);
                }
            }
            memcpy(best, candidate[error[1] < error[0]], sizeof(best));
            memcpy(v, best, block * sizeof(float));
        }
    }
}

void moe_route_sigmoid(float *score, size_t T, size_t E, size_t K, const float *bias, float scale, const unsigned *widths,
                       uint32_t *chosen, float *weight)
{
    for (size_t t = 0; t < T; ++t) {
        float *s = score + t * E, biased[1024], sum = 0;
        check(E <= 1024, "reference: %zu experts", E);
        for (size_t e = 0; e < E; ++e) s[e] = sigmoid(s[e]), biased[e] = s[e] + bias[e];
        for (size_t e = 0; widths && e < E; ++e) if (widths[e] == WIDTH_PRUNED) biased[e] = -INFINITY;
        for (size_t j = 0; j < K; ++j) {
            size_t best = 0;
            for (size_t e = 1; e < E; ++e) if (biased[e] > biased[best]) best = e;
            chosen[t * K + j] = (uint32_t)best, biased[best] = -INFINITY;
            sum += weight[t * K + j] = s[best];
        }
        for (size_t j = 0; j < K; ++j) weight[t * K + j] = weight[t * K + j] / (sum + 1e-20f) * scale;
    }
}

void moe_expert_capped(const struct moe_p *p, const struct matrix *gate_up, const struct matrix *down_w, const float *in,
                       size_t n, float *hidden, float *act, float *down, bool vendor, bool nvfp4)
{
    const size_t F = p->hidden;
    tech_linear(in, n, gate_up, NULL, hidden);
    for (size_t i = 0; i < n; ++i)
        for (size_t f = 0; f < F; ++f) {
            const float g = hidden[i * 2 * F + f], u = hidden[i * 2 * F + F + f];
            act[i * F + f] = tanhf(g / p->gate_cap) * p->gate_cap * sigmoid(g) * (tanhf(u / p->up_cap) * p->up_cap);
        }
    if (vendor) moe_quantize_input(act, n, F, nvfp4);
    tech_linear(act, n, down_w, NULL, down);
}

// One expert per worker (ordered_for), sigmoid routed: its tokens gathered (rows[]: their token numbers, increasing),
// the products on them; the outputs added in id order, so the sums are the serial loop's whatever the workers.
struct two_work { float *in, *hidden, *down, *expert, *row_weight; size_t *rows, n; };
struct two_job {
    const struct moe_p *p;
    const struct layer_weights *weights;
    const float *latent, *weight;  // latent: the experts' input, T x D
    const uint32_t *chosen;
    size_t T, L, K, D;
    float *sum;  // T x D
    struct two_work *work;
    bool vendor, nvfp4, nested;  // nested: several experts at once, each expert's own loops serial
};

static bool gather(const struct two_job *j, struct two_work *w, uint32_t e)
{
    w->n = 0;
    for (size_t i = 0; i < j->T * j->K; ++i)
        if (j->chosen[i] == e)
            w->rows[w->n] = i / j->K, w->row_weight[w->n] = j->weight[i], ++w->n;
    return w->n;
}

// Gated, softcapped experts from one gate | up product over all the gathered tokens. hidden: n x 3F (gate | up, act).
static void capped_expert(void *context, unsigned worker, size_t item)
{
    const struct two_job *j = context;
    struct two_work *w = j->work + worker;
    const size_t W = j->D, F = j->p->hidden;
    const uint32_t e = (uint32_t)item;
    if (!gather(j, w, e)) return;
    for (size_t a = 0; a < w->n; ++a) memcpy(w->in + a * W, j->latent + w->rows[a] * W, W * sizeof(float));
    const bool serial = serial_apply;
    serial_apply |= j->nested;
    const struct matrix gu = j->weights->expert(j->weights->context, e, 3, w->expert);
    const struct matrix dw = {gu.data + 2 * F * W, W, F, false};
    moe_expert_capped(j->p, &gu, &dw, w->in, w->n, w->hidden, w->hidden + w->n * 2 * F, w->down, j->vendor, j->nvfp4);
    serial_apply = serial;
}

// Gate-free experts: the tokens row by row (L tokens each), every row's products as in a call of its own.
static void two_expert(void *context, unsigned worker, size_t item)
{
    const struct two_job *j = context;
    struct two_work *w = j->work + worker;
    const size_t D = j->D, F = j->p->hidden, L = j->L;
    const uint32_t e = (uint32_t)item;
    if (!gather(j, w, e)) return;
    const struct matrix up = j->weights->expert(j->weights->context, e, 1, w->expert);
    const struct matrix dw = j->weights->expert(j->weights->context, e, 2, w->expert + F * D);
    check(up.rows == F && up.columns == D && dw.rows == D && dw.columns == F, "reference: invalid expert shapes");
    for (size_t a = 0, b; a < w->n; a = b) {
        const size_t row = w->rows[a] / L;
        for (b = a; b < w->n && w->rows[b] / L == row; ++b)
            memcpy(w->in + (b - a) * D, j->latent + w->rows[b] * D, D * sizeof(float));
        tech_linear(w->in, b - a, &up, NULL, w->hidden);
        tech_relu2_tanh(w->hidden, (b - a) * F, j->p->clamp);
        tech_linear(w->hidden, b - a, &dw, NULL, w->down + a * D);
    }
}

static void two_add(void *context, unsigned worker, size_t item)
{
    (void)item;
    const struct two_job *j = context;
    const struct two_work *w = j->work + worker;
    for (size_t i = 0; i < w->n; ++i)
        for (size_t c = 0; c < j->D; ++c) j->sum[w->rows[i] * j->D + c] += w->down[i * j->D + c] * w->row_weight[i];
}

// The most tokens one of E experts takes.
static size_t most_chosen(const uint32_t *chosen, size_t count, size_t E)
{
    size_t *tokens = calloc(E, sizeof(size_t)), most = 0;
    check(tokens, "out of memory");
    for (size_t i = 0; i < count; ++i) if (++tokens[chosen[i]] > most) most = tokens[chosen[i]];
    free(tokens);
    return most;
}

// The experts of job on `workers` threads: per worker in (most x D), hidden (most x hidden), down (most x D) and the
// expert's matrices (matrices floats).
static void run_experts(struct two_job *j, size_t E, unsigned workers, size_t most, size_t hidden, size_t matrices,
                        void (*expert)(void *context, unsigned worker, size_t item))
{
    struct two_work *work = checked_malloc(workers * sizeof(*work));
    for (unsigned i = 0; i < workers; ++i)
        work[i] = (struct two_work){checked_malloc(most * j->D * sizeof(float)), checked_malloc(most * hidden * sizeof(float)),
                                    checked_malloc(most * j->D * sizeof(float)), checked_malloc(matrices * sizeof(float)),
                                    checked_malloc(most * sizeof(float)), checked_malloc(most * sizeof(size_t)), 0};
    j->work = work, j->nested = workers > 1;
    ordered_for(E, workers, j, expert, two_add);
    for (unsigned i = 0; i < workers; ++i)
        free(work[i].in), free(work[i].hidden), free(work[i].down), free(work[i].expert), free(work[i].row_weight), free(work[i].rows);
    free(work);
}

// Sigmoid scores, top-k of scores + bias, the chosen scores renormalized (always) and times scale; experts from one
// gate | up product, SwiGLU softcapped by the op's caps. vendor: the experts read their inputs quantized (the router
// reads them in FP32), as the checkpoint's NVFP4 (nvfp4) or MXFP8 semantics say. Within the memory budget (--memory)
// several experts run at once, except inside a caller's own workers (the calibration's rows): those are busy already.
static void moe_sigmoid(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights, bool vendor,
                        bool nvfp4, const float *x, size_t T, float *out, uint32_t *chosen)
{
    const size_t W = M(ROUTER)->columns, E = p->experts, K = p->top_k, F = p->hidden;
    float *score = checked_malloc(T * E * sizeof(float)), *weight = checked_malloc(T * K * sizeof(float)), *quantized = NULL;
    tech_linear(x, T, M(ROUTER), NULL, score);
    moe_route_sigmoid(score, T, E, K, M(ROUTER_BIAS)->data, p->scale, weights->widths, chosen, weight);
    if (vendor) {
        quantized = checked_malloc(T * W * sizeof(float));
        memcpy(quantized, x, T * W * sizeof(float));
        moe_quantize_input(quantized, T, W, nvfp4);
        x = quantized;
    }
    memset(out, 0, T * W * sizeof(float));
    const size_t most = most_chosen(chosen, T * K, E), matrices = 2 * F * W + W * F;
    const size_t each = (most * (2 * W + 3 * F + 1) + matrices) * sizeof(float) + most * sizeof(size_t);
    const unsigned workers = memory_budget && !serial_apply && pthread_main_np() ? memory_workers(0, each, (unsigned)E) : 1;
    struct two_job job = {p, weights, x, weight, chosen, T, T, K, W, out, NULL, vendor, nvfp4, false};
    run_experts(&job, E, workers, most, 3 * F, matrices, capped_expert);
    free(score), free(weight), free(quantized);
}

// Sigmoid scores of the routed input z, top-k of scores + bias, the chosen scores renormalized and times scale; each
// expert two products (up, down) around the op's activation, on z, or on its latent reduction (SLOT_LATENT_DOWN) whose
// weighted sum is RMSNorm'ed and expanded back (SLOT_LATENT_NORM, SLOT_LATENT_UP). Rows of L tokens, each row's
// products as in a call of its own, every expert fetched once for all rows. Within the memory budget (--memory)
// several experts run at once.
static void moe_two_matrix(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights,
                           const float *z, size_t T, size_t L, float *out, uint32_t *chosen, const struct interpret_taps *taps)
{
    const size_t W = M(ROUTER)->columns, E = p->experts, K = p->top_k, F = p->hidden, D = p->latent ? p->latent : W;
    float *score = checked_malloc(T * E * sizeof(float)), *weight = checked_malloc(T * K * sizeof(float));
    float *latent = checked_malloc(T * D * sizeof(float)), *sum = checked_malloc(T * D * sizeof(float));
    for (size_t r = 0; r < T; r += L) tech_linear(z + r * W, L, M(ROUTER), NULL, score + r * E);
    moe_route_sigmoid(score, T, E, K, M(ROUTER_BIAS)->data, p->scale, weights->widths, chosen, weight);
    if (p->latent) for (size_t r = 0; r < T; r += L) tech_linear(z + r * W, L, M(LATENT_DOWN), NULL, latent + r * D);
    else memcpy(latent, z, T * W * sizeof(float));
    if (taps && taps->tap) taps->tap(taps->context, TAP_EXPERT, latent, T, D);
    if (taps && taps->skip_routed) {
        memset(out, 0, T * W * sizeof(float));
        free(score), free(weight), free(latent), free(sum);
        return;
    }
    memset(sum, 0, T * D * sizeof(float));
    const size_t most = most_chosen(chosen, T * K, E);
    const size_t each = (most * (2 * D + F + 1) + 2 * F * D) * sizeof(float) + most * sizeof(size_t);
    const unsigned workers = memory_budget ? memory_workers(0, each, (unsigned)E) : 1;
    struct two_job job = {p, weights, latent, weight, chosen, T, L, K, D, sum, NULL, false, false, false};
    run_experts(&job, E, workers, most, F, 2 * F * D, two_expert);
    if (p->latent) {
        for (size_t t = 0; t < T; ++t) tech_rms_row(sum + t * D, M(LATENT_NORM)->data, D, p->eps, sum + t * D);
        if (taps && taps->tap) taps->tap(taps->context, TAP_LATENT, sum, T, D);
        for (size_t r = 0; r < T; r += L) tech_linear(sum + r * D, L, M(LATENT_UP), NULL, out + r * W);
    } else memcpy(out, sum, T * W * sizeof(float));
    free(score), free(weight), free(latent), free(sum);
}

// A gate-free shared expert's matrices are quantized ones (the matrix list): its down input is tapped (TAP_DOWN).
static void moe_add_shared(const struct moe_p *p, const struct matrix *w, const float *x, size_t T, size_t L, float *out,
                           const struct interpret_taps *taps)
{
    const size_t W = M(ROUTER)->columns;
    const struct matrix shared[] = {*M(SHARED_GATE), *M(SHARED_UP), *M(SHARED_DOWN)};
    const struct ffn_p ffn = {p->shared_hidden, p->activation, p->clamp};
    float *result = tech_scratch(SCRATCH_EXPERT, T * W);
    for (size_t r = 0; r < T; r += L) tech_ffn(&ffn, shared, x + r * W, L, result + r * W, p->activation == ACT_SWIGLU ? NULL : taps);
    float *scale = NULL;
    if (M(SHARED_EXPERT_GATE)->data) {
        scale = tech_scratch(SCRATCH_ROUTER, T);
        for (size_t r = 0; r < T; r += L) tech_linear(x + r * W, L, M(SHARED_EXPERT_GATE), NULL, scale + r);
    }
    for (size_t t = 0; t < T; ++t) {
        const float factor = scale ? sigmoid(scale[t]) : 1;
        for (size_t j = 0; j < W; ++j) out[t * W + j] += factor * result[t * W + j];
    }
}

void tech_moe(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights, bool vendor,
              bool nvfp4, const float *x, size_t T, float *out, const struct interpret_taps *taps)
{
    tech_moe_rows(p, w, weights, vendor, nvfp4, x, T, T, out, taps);
}

void tech_moe_rows(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights, bool vendor,
                   bool nvfp4, const float *x, size_t T, size_t L, float *out, const struct interpret_taps *taps)
{
    check(!T || (L && T % L == 0 && (L == T || !(taps && taps->routed_term))), "reference: invalid MoE rows");
    const size_t W = M(ROUTER)->columns, F = p->shared_hidden;
    const struct matrix *sg = M(SHARED_GATE), *su = M(SHARED_UP), *sd = M(SHARED_DOWN), *mix = M(SHARED_EXPERT_GATE);
    if (F) {
        const bool gated = p->activation == ACT_SWIGLU;
        check((p->score == SCORE_SOFTMAX || !gated) && !sg->data == !gated && su->data && sd->data
              && (!gated || (sg->rows == F && sg->columns == W)) && su->rows == F && su->columns == W
              && sd->rows == W && sd->columns == F && (!p->shared_gate_required || mix->data)
              && (!mix->data || (mix->rows == 1 && mix->columns == W)),
              "reference: invalid shared expert shapes");
    } else {
        check(!sg->data && !su->data && !sd->data && !mix->data, "reference: shared weights need a declared shared expert");
    }
    uint32_t *chosen = checked_malloc(T * p->top_k * sizeof(uint32_t));
    if (p->activation != ACT_SWIGLU) {
        check(p->score == SCORE_SIGMOID && p->renormalize && M(ROUTER_BIAS)->data && (L == T || !(taps && taps->tap)),
              "reference: experts without a gate are implemented with sigmoid routing and a selection bias");
        moe_two_matrix(p, w, weights, weights->routed_input ? weights->routed_input : x, T, L, out, chosen, taps);
    } else if (p->score == SCORE_SIGMOID) {
        check(p->renormalize && p->gate_cap && p->up_cap && M(ROUTER_BIAS)->data,
              "reference: sigmoid routing is implemented with renormalized weights, a selection bias and softcaps");
        for (size_t r = 0; r < T; r += L)
            moe_sigmoid(p, w, weights, vendor, nvfp4, x + r * W, L, out + r * W, chosen + r * p->top_k);
    } else {
        check(!p->gate_cap && !M(ROUTER_BIAS)->data && p->scale == 1, "reference: softmax routing with caps or bias");
        moe_softmax(p, w, weights, x, T, L, out, chosen, taps);
    }
    // The vendor adds the shared output after the ordered sum of routed experts.
    if (F) moe_add_shared(p, w, x, T, L, out, taps);
    if (taps && taps->route) taps->route(taps->context, chosen, T);
    free(chosen);
}
