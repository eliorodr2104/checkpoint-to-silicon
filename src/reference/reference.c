#include "reference.h"

#include <arm_neon.h>
#include <mach/mach.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include "../common/minifloat.h"
#include "../common/util.h"
#include "../quant/quant.h"
#include "../quant/sequential.h"
#include "inkling.h"
#include "interpret.h"
#include "bound_text.h"

struct widen_job { const struct tensor *t; float *out; size_t first; };

// Elements [begin, end) of t into out[0, end - begin).
static void widen_elements(const struct tensor *t, size_t begin, size_t end, float *out)
{
    if (t->dtype == DTYPE_F32) {
        memcpy(out, (const float *)t->data + begin, (end - begin) * sizeof(float));
    } else if (t->dtype == DTYPE_BF16) {
        const uint16_t *in = (const uint16_t *)t->data;
        for (size_t i = begin; i < end; ++i) {
            uint32_t bits = (uint32_t)in[i] << 16;
            memcpy(out + i - begin, &bits, sizeof(bits));
        }
    } else {
        const __fp16 *in = (const __fp16 *)t->data;
        for (size_t i = begin; i < end; ++i) out[i - begin] = (float)in[i];
    }
}

static void widen_range(const void *context, size_t begin, size_t end)
{
    const struct widen_job *j = context;
    widen_elements(j->t, j->first + begin, j->first + end, j->out + begin);
}

static void widen_check(const struct tensor *t)
{
    check(t->dtype == DTYPE_F32 || t->dtype == DTYPE_BF16 || t->dtype == DTYPE_F16,
          "tensor %s: dtype %s not supported by the reference", t->name, dtype_name(t->dtype));
}

void reference_widen(const struct tensor *t, size_t first, size_t count, float *out)
{
    widen_check(t);
    parallel_for(count, 1 << 18, &(struct widen_job){t, out, first}, widen_range);
}

struct scaled_job { const struct tensor *t, *scale; enum source source; size_t first; float *out; };

// One MXFP4 block (16 bytes of E2M1 pairs, the even value in the low nibble) times its scale: the bits of
// E2M1[code] * scale, signed zero included. Twice the magnitude is an integer, so (2|v|) (scale / 2) is exact as theirs.
static void mx4_widen(const uint8_t *pairs, float scale, float *out)
{
    static const uint8_t twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
    const uint8x16_t table = vld1q_u8(twice), bytes = vld1q_u8(pairs);
    const uint8x16_t low = vandq_u8(bytes, vdupq_n_u8(15)), high = vshrq_n_u8(bytes, 4);
    const uint8x16_t codes[2] = {vzip1q_u8(low, high), vzip2q_u8(low, high)};
    const float half = scale * 0.5f;
    for (unsigned h = 0; h < 2; ++h) {
        const uint8x16_t magnitude = vqtbl1q_u8(table, codes[h]), sign = vshlq_n_u8(vandq_u8(codes[h], vdupq_n_u8(8)), 4);
        const uint16x8_t m16[2] = {vmovl_u8(vget_low_u8(magnitude)), vmovl_high_u8(magnitude)};
        const uint16x8_t s16[2] = {vmovl_u8(vget_low_u8(sign)), vmovl_high_u8(sign)};
        for (unsigned k = 0; k < 4; ++k) {
            const uint32x4_t m = k & 1 ? vmovl_high_u16(m16[k / 2]) : vmovl_u16(vget_low_u16(m16[k / 2]));
            const uint32x4_t s = k & 1 ? vmovl_high_u16(s16[k / 2]) : vmovl_u16(vget_low_u16(s16[k / 2]));
            const float32x4_t v = vmulq_n_f32(vcvtq_f32_u32(m), half);
            vst1q_f32(out + 16 * h + 4 * k, vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(v), vshlq_n_u32(s, 24))));
        }
    }
}

// Blocks [begin, end) of 32 elements after first.
static void widen_blocks(const void *context, size_t begin, size_t end)
{
    const struct scaled_job *j = context;
    for (size_t b = begin; b < end; ++b) {
        const size_t at = j->first + 32 * b, block = at / 32;
        float scale;
        if (j->scale->dtype == DTYPE_U8) {
            check(j->scale->data[block] != 255, "tensor %s: invalid E8M0 scale", j->scale->name);
            scale = ldexpf(1, (int)j->scale->data[block] - 127);
        } else {
            memcpy(&scale, j->scale->data + 4 * block, sizeof(scale));
            check(isfinite(scale) && scale > 0, "tensor %s: invalid block scale", j->scale->name);
        }
        float *out = j->out + 32 * b;
        if (j->source == SRC_MXFP4) {
            mx4_widen(j->t->data + at / 2, scale, out);
        } else if (j->source == SRC_MXFP8) {
            for (size_t i = 0; i < 32; ++i) out[i] = fp8_e4m3(j->t->data[at + i]) * scale;
        } else {
            widen_elements(j->t, at, at + 32, out);
            for (size_t i = 0; i < 32; ++i) {
                check(isfinite(out[i]), "tensor %s: nonfinite weight", j->t->name);
                out[i] = e4m3_round(out[i] / scale) * scale;
            }
        }
    }
}

void reference_widen_binding(const struct binding *b, unsigned expert, size_t first, size_t count, float *out)
{
    const struct tensor *t = b->experts ? b->experts[expert] : b->tensor;
    const struct tensor *scale = b->expert_scales ? b->expert_scales[expert] : b->scale;
    if (!scale) {
        check(b->source == SRC_PLAIN, "tensor %s: its source format needs its scales", t->name);
        reference_widen(t, first, count, out);
        return;
    }
    check((b->source == SRC_MXFP4 || b->source == SRC_MXFP8 || b->source == SRC_E4M3_BLOCKS) && first % 32 == 0
          && count % 32 == 0 && (scale->dtype == DTYPE_U8 || scale->dtype == DTYPE_F32),
          "tensor %s: unsupported block-scaled widening", t->name);
    if (b->source == SRC_E4M3_BLOCKS) widen_check(t);
    parallel_for(count / 32, 1 << 13, &(struct scaled_job){t, scale, b->source, first, out}, widen_blocks);
}

static void widen_into(const struct tensor *t, float *out)
{
    reference_widen(t, 0, tensor_elements(t), out);
}

static float *widen(const struct tensor *t)
{
    if (!t) return NULL;
    float *out = checked_malloc(tensor_elements(t) * sizeof(float));
    widen_into(t, out);
    return out;
}

static struct matrix widen_matrix(const struct tensor *t)
{
    return t ? (struct matrix){widen(t), (size_t)t->shape[0], (size_t)t->shape[1], false} : (struct matrix){NULL, 0, 0, false};
}

static void reference_init(struct reference *r, const struct model *m, bool mapped)
{
    const struct composition *c = m->composition;
    check(c, "reference: missing composition");
    memset(r, 0, sizeof(*r));
    r->model = m;
    if (c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        const struct tensor *head = bound_text_head(m);
        r->mapped = mapped;
        r->head = mapped ? (struct matrix){NULL, head->shape[0], head->shape[1], false} : widen_matrix(head);
        return;
    }
    if (c->checkpoint_layout == CHECKPOINT_LOOPED_TEXT_V1) {
        r->mapped = true, r->inkling = checked_malloc(sizeof(*r->inkling));
        inkling_open(r->inkling, m);
        return;
    }
    check(c->checkpoint_layout == CHECKPOINT_ROLE_TAGGED && !m->roles_absent,
          "reference: unsupported checkpoint weight layout");
    check(!m->shared_expert_hidden, "reference: shared experts are not supported yet");
    check(!m->sliding_window, "reference: sliding-window attention is not supported yet");
    check(c->block_count == 1 && c->residual.kind == RESIDUAL_SUM && !c->loop.passes,
          "reference: %s is not a one-block running-sum model", m->model_type);
    r->mapped = mapped;
    r->final_norm = widen(model_find(m, ROLE_FINAL_NORM, -1, -1));
    if (mapped) {
        r->head = (struct matrix){NULL, m->vocab, m->width, false};
        r->layers = calloc(m->layers, sizeof(*r->layers));
        check(r->layers, "out of memory");
        return;
    }
    r->embedding = widen(model_find(m, ROLE_EMBEDDING, -1, -1));
    const struct tensor *head = model_find(m, ROLE_HEAD, -1, -1);
    r->head = head ? widen_matrix(head) : (struct matrix){r->embedding, m->vocab, m->width, false};
    r->layers = checked_malloc(m->layers * sizeof(*r->layers));
    for (unsigned l = 0; l < m->layers; ++l) reference_layer_open(r->layers + l, m, l);
}

void reference_open(struct reference *r, const struct model *m)
{
    reference_init(r, m, false);
}

void reference_map(struct reference *r, const struct model *m)
{
    reference_init(r, m, true);
}

// Layer weights widened from the checkpoint, the dense matrices too unless matrices is false (they come from codes).
static void layer_widen(struct reference_layer *y, const struct model *m, unsigned layer, bool matrices)
{
    const int l = (int)layer;
    memset(y, 0, sizeof(*y));
    y->open = true;
    y->attention_norm = widen(model_find(m, ROLE_ATTENTION_NORM, l, -1));
    y->ffn_norm = widen(model_find(m, ROLE_FFN_NORM, l, -1));
    y->q_bias = widen(model_find(m, ROLE_Q_BIAS, l, -1));
    y->k_bias = widen(model_find(m, ROLE_K_BIAS, l, -1));
    y->v_bias = widen(model_find(m, ROLE_V_BIAS, l, -1));
    y->o_bias = widen(model_find(m, ROLE_O_BIAS, l, -1));
    y->q_norm = widen(model_find(m, ROLE_Q_NORM, l, -1));
    y->k_norm = widen(model_find(m, ROLE_K_NORM, l, -1));
    if (matrices) {
        y->q = widen_matrix(model_find(m, ROLE_Q, l, -1));
        y->k = widen_matrix(model_find(m, ROLE_K, l, -1));
        y->v = widen_matrix(model_find(m, ROLE_V, l, -1));
        y->o = widen_matrix(model_find(m, ROLE_O, l, -1));
        y->gate = widen_matrix(model_find(m, ROLE_GATE, l, -1));
        y->up = widen_matrix(model_find(m, ROLE_UP, l, -1));
        y->down = widen_matrix(model_find(m, ROLE_DOWN, l, -1));
    }
    const struct tensor *router = model_find(m, ROLE_ROUTER, l, -1);
    if (!router) return;
    y->router = widen_matrix(router);
    y->expert_gate = checked_malloc(3 * m->experts * sizeof(struct matrix));
    y->expert_up = y->expert_gate + m->experts, y->expert_down = y->expert_up + m->experts;
    y->source = checked_malloc(3 * m->experts * sizeof(*y->source));
    static const enum role roles[3] = {ROLE_EXPERT_GATE, ROLE_EXPERT_UP, ROLE_EXPERT_DOWN};
    for (unsigned i = 0; i < 3 * m->experts; ++i) {
        const struct tensor *t = y->source[i] = model_find(m, roles[i / m->experts], l, (int)(i % m->experts));
        y->expert_gate[i] = (struct matrix){NULL, (size_t)t->shape[0], (size_t)t->shape[1], false};
    }
}

void reference_layer_open(struct reference_layer *y, const struct model *m, unsigned layer)
{
    layer_widen(y, m, layer, true);
}

void reference_layer_close(struct reference_layer *y, const struct model *m)
{
    float *vectors[] = {y->attention_norm, y->ffn_norm, y->q_bias, y->k_bias, y->v_bias, y->o_bias, y->q_norm, y->k_norm,
                        y->q.data, y->k.data, y->v.data, y->o.data, y->gate.data, y->up.data, y->down.data};
    for (size_t i = 0; i < sizeof(vectors) / sizeof(*vectors); ++i) free(vectors[i]);
    free(y->router.data);
    for (unsigned e = 0; y->expert_gate && e < 3 * m->experts; ++e) free(y->expert_gate[e].data);
    free(y->expert_gate), free(y->source);
    memset(y, 0, sizeof(*y));
}

static void scale_columns(struct matrix *w, const float *g)
{
    for (size_t i = 0; i < w->rows; ++i)
        for (size_t c = 0; c < w->columns; ++c) w->data[i * w->columns + c] *= g[c];
}

// matrices false: the matrices come from codes, already folded; only the norm becomes 1.
static void fold(const struct model *m, struct reference_layer *y, bool ffn, bool matrices)
{
    float *g = ffn ? y->ffn_norm : y->attention_norm;
    check(!ffn || !y->router.data, "reference: no norm fold on MoE layers (experts are widened per use)");
    if (matrices && !ffn) scale_columns(&y->q, g), scale_columns(&y->k, g), scale_columns(&y->v, g);
    else if (matrices) scale_columns(&y->gate, g), scale_columns(&y->up, g);
    for (size_t c = 0; c < m->width; ++c) g[c] = 1;
}

void reference_fold(struct reference *r, unsigned layer, bool ffn)
{
    fold(r->model, r->layers + layer, ffn, true);
}

struct reference_layer *reference_layer(const struct reference *r, unsigned l)
{
    struct reference_layer *y = r->layers + l;
    if (y->open) return y;
    const struct model *m = r->model;
    const size_t base = 1 + (size_t)l * LAYER_MATRICES;
    const bool coded = r->packed && r->packed[base];  // quantized: q is the first matrix of the layer to get codes
    layer_widen(y, m, l, !coded);
    for (int ffn = 0; ffn < 2; ++ffn)
        if (r->folds && r->folds[2 * l + ffn]) fold(m, y, ffn, !coded);
    if (y->router.data && r->routers && r->routers[l]) memcpy(y->router.data, r->routers[l], m->experts * m->width * sizeof(float));
    if (y->router.data && r->packed && r->packed[base + 4])
        y->packed = r->packed[base + 4], y->bits = r->bits[base + 4], y->expert_bits = r->expert_bits ? r->expert_bits + (size_t)l * m->experts : NULL;
    if (!coded) return y;
    for (int k = 0; k < LAYER_MATRICES; ++k) {
        if (y->router.data && k >= 4) continue;  // the experts stay compact, read from their codes per use
        const size_t i = base + (size_t)k;
        const struct tensor *t = model_find(m, layer_roles[k], (int)l, -1);
        struct matrix *w = reference_slot(y, layer_roles[k]);
        *w = (struct matrix){checked_malloc(tensor_elements(t) * sizeof(float)), (size_t)t->shape[0], (size_t)t->shape[1], false};
        struct rotation rotation = rotation_make(w->columns);
        unpack_matrix(r->packed[i], w->rows, w->columns, r->bits[i], &rotation, w->data);  // quantize_prepared's values
        rotation_free(&rotation);
    }
    if (y->router.data)  // as the calibration loop left it
        for (size_t i = 0; i < m->experts * m->width; ++i) y->router.data[i] = (float)(_Float16)y->router.data[i];
    return y;
}

void reference_release(const struct reference *r, unsigned l)
{
    if (!r->mapped) return;
    reference_layer_close(r->layers + l, r->model);
    model_drop_pages(r->model);
}

static void release_codes(const struct reference *r, size_t first, size_t count)
{
    const struct quantized_model *q = r->code_owner;
    // Copies of a reference and sensitivity probes can share codes without owning the scoring sweep.
    if (!q || r != &q->values || r->packed != q->packed || !q->codes) return;
    for (size_t i = first; i < first + count; ++i)
        if (q->packed_bytes[i] && r->packed[i] == q->codes + q->codes_offset[i]) quantized_release(q, i);
}

struct matrix *reference_slot(struct reference_layer *y, enum role role)
{
    switch (role) {
    case ROLE_Q: return &y->q;
    case ROLE_K: return &y->k;
    case ROLE_V: return &y->v;
    case ROLE_O: return &y->o;
    case ROLE_GATE: return &y->gate;
    case ROLE_UP: return &y->up;
    case ROLE_DOWN: return &y->down;
    default: fail("reference: no matrix slot for %s", role_name(role));
    }
}

void reference_close(struct reference *r)
{
    if (!r->model) return;
    if (r->inkling) {
        inkling_close(r->inkling), free(r->inkling);
        memset(r, 0, sizeof(*r));
        return;
    }
    for (unsigned l = 0; r->layers && l < r->model->layers; ++l) reference_layer_close(r->layers + l, r->model);
    if (r->head.data != r->embedding) free(r->head.data);
    free(r->embedding);
    free(r->final_norm);
    free(r->layers);
    memset(r, 0, sizeof(*r));
}

struct matrix reference_expert(const struct model *m, const struct reference_layer *y, unsigned e, int which, float *into)
{
    const struct matrix *own = y->expert_gate + which * m->experts + e;
    if (own->data) return *own;
    if (!y->packed) {
        widen_into(y->source[which * m->experts + e], into);
        return (struct matrix){into, own->rows, own->columns, false};
    }
    const size_t F = m->expert_hidden, W = m->width;
    const unsigned format = y->expert_bits ? y->expert_bits[e] : y->bits;
    const unsigned gate = expert_gate_width(format), bits = which == 2 ? expert_down_width(format) : gate;
    size_t before = 0;
    for (unsigned k = 0; k < e; ++k) before += expert_bytes(m, y->expert_bits ? y->expert_bits[k] : y->bits);
    const uint8_t *at = y->packed + before + (size_t)which * pack_bytes(F, W, gate);
    struct rotation rotation = rotation_make(own->columns);
    unpack_matrix(at, own->rows, own->columns, bits, &rotation, into);
    rotation_free(&rotation);
    return (struct matrix){into, own->rows, own->columns, false};
}

void reference_route(const struct model *m, float *p, size_t T, const unsigned *widths, uint32_t *chosen, float *weight)
{
    moe_route_softmax(p, T, m->experts, m->experts_per_token, m->norm_topk_prob, widths, chosen, weight);
}

// reference_layer as an application's weights: the Llama-shaped store (its first norm feeds the attention, the second
// the FFN) seen through the block's binding offsets.
static struct matrix vector(float *data, size_t rows) { return (struct matrix){data, rows, 1, false}; }

static void dense_slots(const struct block *b, const struct reference_layer *y, size_t W, struct matrix *slot)
{
    unsigned norms = 0;
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        struct matrix *x = slot + o->first - slot_first[o->tech];  // indexed by enum slot
        const size_t D = o->p.attention.head_dim;
        switch (o->tech) {
        case TECH_NORM: x[SLOT_NORM_WEIGHT] = vector(norms++ ? y->ffn_norm : y->attention_norm, W); break;
        case TECH_ATTENTION:
            x[SLOT_Q] = y->q, x[SLOT_K] = y->k, x[SLOT_V] = y->v, x[SLOT_O] = y->o;
            x[SLOT_Q_BIAS] = vector(y->q_bias, y->q.rows), x[SLOT_K_BIAS] = vector(y->k_bias, y->k.rows);
            x[SLOT_V_BIAS] = vector(y->v_bias, y->v.rows), x[SLOT_O_BIAS] = vector(y->o_bias, W);
            x[SLOT_Q_NORM] = vector(y->q_norm, D), x[SLOT_K_NORM] = vector(y->k_norm, D);
            break;
        case TECH_FFN: x[SLOT_FFN_GATE] = y->gate, x[SLOT_FFN_UP] = y->up, x[SLOT_FFN_DOWN] = y->down; break;
        case TECH_MOE: x[SLOT_ROUTER] = y->router; break;
        case TECH_WRITE: break;
        default: fail("reference: %s in a dense layer", tech_name(o->tech));
        }
    }
}

struct dense { const struct model *m; const struct reference_layer *y; const struct block_inputs *inputs; uint32_t *experts; };

static struct matrix dense_expert(const void *context, unsigned e, int which, float *into)
{
    const struct dense *d = context;
    return reference_expert(d->m, d->y, e, which, into);
}

static void dense_tap(void *context, int slot, const float *x, size_t T, size_t columns)
{
    const struct block_inputs *in = ((const struct dense *)context)->inputs;
    float *to = !in ? NULL : slot == TAP_Q ? in->attention : slot == TAP_O ? in->output : slot == TAP_MLP ? in->ffn
              : slot == TAP_DOWN ? in->down : slot == TAP_CARRY ? in->middle : NULL;
    if (to) memcpy(to, x, T * columns * sizeof(float));
}

static void dense_route(void *context, const uint32_t *chosen, size_t T)
{
    const struct dense *d = context;
    if (d->experts) memcpy(d->experts, chosen, T * d->m->experts_per_token * sizeof(uint32_t));
}

void reference_block(const struct model *m, const struct reference_layer *y, float *x, size_t T,
                     const struct block_inputs *inputs)
{
    reference_block_routed(m, y, x, T, inputs, NULL);
}

void reference_apply(const struct model *m, const struct reference_layer *y, float *x, size_t T,
                     const struct interpret_taps *taps)
{
    const struct composition *c = m->composition;
    check(c->block_count == 1 && c->residual.kind == RESIDUAL_SUM && !c->loop.passes,
          "reference: %s is not a one-block running-sum model", m->model_type);
    const double start = seconds();
    struct matrix *slot = calloc(c->blocks[0].bindings, sizeof(*slot));
    check(slot, "out of memory");
    dense_slots(c->blocks, y, m->width, slot);
    struct dense d = {m, y, NULL, NULL};
    struct carry carry = {.T = T, .L = T, .h = x};
    interpret_application(c, &(struct application){0, 0, 0, 0}, &(struct layer_weights){.slot = slot, .expert = dense_expert, .context = &d, .widths = y->expert_bits}, &carry,
                          taps, false);
    free(slot);
    if (y->router.data && !y->packed && !(taps && taps->attention_only)) model_drop_pages(m);  // the widened experts' pages
    timers[TIME_BLOCK] += seconds() - start;
}

// One application of the dense block (interpret.c) on the weights of reference_layer, its taps into block_inputs.
void reference_block_routed(const struct model *m, const struct reference_layer *y, float *x, size_t T,
                            const struct block_inputs *inputs, uint32_t *experts)
{
    check(!inputs || !inputs->down || !y->router.data, "reference: no single down input on a MoE layer");
    struct dense d = {m, y, inputs, experts};
    const struct interpret_taps taps = {.tap = dense_tap, .route = dense_route, .context = &d,
                                        .attention_only = inputs && inputs->attention_only};
    reference_apply(m, y, x, T, &taps);
    // attention_only: the FFN's input too (the norm the router and experts read), for quantize_routed_experts.
    if (taps.attention_only && inputs->ffn) tech_rms(x, T, m->width, m->norm_eps, y->ffn_norm, inputs->ffn);
}

static size_t embedding_slot(const struct model *m)
{
    return m->tied_embeddings ? 0 : matrix_count(m) - 1;
}

// A quantized model's embedding codes (the word's when tied), or NULL.
static const uint8_t *embedding_codes(const struct reference *r, unsigned *bits)
{
    const size_t i = embedding_slot(r->model);
    if (!r->packed || !r->packed[i]) return NULL;
    *bits = r->bits[i];
    return r->packed[i];
}

void reference_embed(const struct reference *r, const float *embedding, const uint32_t *ids, size_t T, float *x)
{
    const size_t W = r->model->width;
    unsigned bits = 0;
    const uint8_t *codes = embedding || r->embedding ? NULL : embedding_codes(r, &bits);
    const struct tensor *rows = embedding || r->embedding || codes ? NULL : model_find(r->model, ROLE_EMBEDDING, -1, -1);
    if (rows) widen_check(rows);
    struct rotation rotation = codes ? rotation_make(W) : (struct rotation){0};
    for (size_t t = 0; t < T; ++t) {
        check(ids[t] < r->model->vocab, "reference: token %u outside the vocabulary", ids[t]);
        if (codes) {  // rows are unpacked independently: the same values
            unpack_rows(codes, ids[t], 1, W, bits, &rotation, x + t * W);
        } else if (rows) {
            widen_elements(rows, (size_t)ids[t] * W, (size_t)(ids[t] + 1) * W, x + t * W);
        } else {
            memcpy(x + t * W, (embedding ? embedding : r->embedding) + (size_t)ids[t] * W, W * sizeof(float));
        }
    }
    if (codes) rotation_free(&rotation);
}

void reference_final_norm(const struct reference *r, float *x, size_t T)
{
    const size_t W = r->model->width;
    tech_rms(x, T, W, r->model->norm_eps, r->final_norm, x);
}

void reference_linear(const float *x, size_t count, const struct matrix *w, float *y)
{
    tech_linear(x, count, w, NULL, y);
}

void reference_blocks(const struct model *m, const struct reference_layer *y, float *x, size_t rows, size_t T,
                      uint32_t *experts)
{
    const size_t W = m->width;
    if (!y->router.data) {
        for (size_t row = 0; row < rows; ++row) reference_block_routed(m, y, x + row * T * W, T, NULL, NULL);
        return;
    }
    for (size_t row = 0; row < rows; ++row)
        reference_block_routed(m, y, x + row * T * W, T, &(struct block_inputs){.attention_only = true}, NULL);
    const double start = seconds();
    const size_t N = rows * T;
    float *h = checked_malloc(N * W * sizeof(float)), *out = checked_malloc(N * W * sizeof(float));
    uint32_t *chosen = experts ? experts : checked_malloc(N * m->experts_per_token * sizeof(uint32_t));
    tech_rms(x, N, W, m->norm_eps, y->ffn_norm, h);
    const struct block *b = m->composition->blocks;  // its MoE op over all N tokens: each expert widened once
    struct matrix *slot = calloc(b->bindings, sizeof(*slot));
    check(slot, "out of memory");
    dense_slots(b, y, W, slot);
    struct dense d = {m, y, NULL, chosen};
    const struct interpret_taps taps = {.tap = dense_tap, .route = dense_route, .context = &d};
    for (unsigned i = 0; i < b->count; ++i)
        if (b->ops[i].tech == TECH_MOE)
            tech_moe(&b->ops[i].p.moe, slot + b->ops[i].first, &(struct layer_weights){.slot = slot, .expert = dense_expert, .context = &d, .widths = y->expert_bits}, false, false, h, N,
                     out, &taps);
    free(slot);
    if (!y->packed) model_drop_pages(m);
    for (size_t i = 0; i < N * W; ++i) x[i] += out[i];
    if (chosen != experts) free(chosen);
    free(h), free(out);
    timers[TIME_BLOCK] += seconds() - start;
}

size_t reference_score_batch(const struct reference *r, size_t T)
{
    if (r->inkling) return 8;
    return r->model->experts ? sweep_batch_rows(T) : 1;
}

// reference_sweep from layer `from` on: the stream holds every row's residual at that layer's input.
static void sweep_from(const struct reference *r, const struct stream *s, size_t rows, size_t T, unsigned from,
                       uint64_t *counts, const unsigned *group, uint8_t *trace)
{
    const struct model *m = r->model;
    const size_t K = m->experts_per_token, E = m->experts, batch = reference_score_batch(r, T);
    float *x = checked_malloc(batch * T * m->width * sizeof(float));
    uint32_t *chosen = counts || trace ? checked_malloc(batch * T * K * sizeof(uint32_t)) : NULL;
    struct layer_sweep sweep = {.layers=m->layers, .rows=rows, .batch=batch, .layer=from};
    const struct reference_layer *y = NULL;
    while (sweep_next(&sweep)) {
        const unsigned l = (unsigned)sweep.layer;
        const size_t row0 = sweep.first, n = sweep.count;
        if (!row0) y = reference_layer(r, l);
        stream_read(s, row0, n, x);
        reference_blocks(m, y, x, n, T, chosen && y->router.data ? chosen : NULL);
        stream_write(s, row0, n, x);
        for (size_t row = row0; row < row0 + n; ++row) {
            const uint32_t *own = chosen ? chosen + (row - row0) * T * K : NULL;
            uint64_t *c = counts ? counts + ((group ? group[row] : 0) * m->layers + l) * E : NULL;
            for (size_t i = 0; c && y->router.data && i < T * K; ++i) ++c[own[i]];
            for (size_t i = 0; trace && y->router.data && i < T * K; ++i) trace[(row * m->layers + l) * T * K + i] = (uint8_t)own[i];
        }
        if (row0+n == rows) {
            reference_release(r, l);
            release_codes(r, 1 + (size_t)l * LAYER_MATRICES, LAYER_MATRICES);
        }
    }
    free(x), free(chosen);
}

void reference_sweep(const struct reference *r, const struct stream *s, size_t rows, size_t T, uint64_t *counts,
                     const unsigned *group, uint8_t *trace)
{
    sweep_from(r, s, rows, T, 0, counts, group, trace);
}

static struct score score_hidden(const struct matrix *head, int head_file, const float *hidden, const uint32_t *ids, size_t count,
                                 uint32_t *top, float *logp, const uint32_t *ref_top, const float *ref_logp, float cap, const bool *keep);
// SCORE_HELD: the logits a tiled readout holds at once, in chunk-rows of SCORE_CHUNK floats (256 MiB).
enum { SCORE_CHUNK = 64, SCORE_HELD = (256 << 20) / (SCORE_CHUNK * sizeof(float)) };
// prefix (or NULL): the rows' carries at layer `from`'s input, in place of the embeddings and the layers before.
static void score_all(const struct reference *r, const uint32_t *ids, size_t rows, size_t count, unsigned from,
                      const struct stream *prefix, struct score *scores, uint32_t *top, float *logp,
                      const uint32_t *ref_top, const float *ref_logp, const bool *keep);

struct score reference_score(const struct reference *r, const uint32_t *ids, size_t count)
{
    return reference_score_top(r, ids, count, NULL, NULL);
}

struct score reference_score_top(const struct reference *r, const uint32_t *ids, size_t count, uint32_t *top, float *logp)
{
    struct score score = {0, 0, 0, 0};
    if (count >= 2) reference_score_rows(r, ids, 1, count, &score, top, logp);
    return score;
}

void reference_score_rows(const struct reference *r, const uint32_t *ids, size_t rows, size_t count, struct score *scores,
                          uint32_t *top, float *logp)
{
    score_all(r, ids, rows, count, 0, NULL, scores, top, logp, NULL, NULL, NULL);
}

void reference_score_kl(const struct reference *r, const uint32_t *ids, size_t rows, size_t count, struct score *scores,
                        const uint32_t *top, const float *logp)
{
    reference_score_kept(r, ids, rows, count, scores, top, logp, NULL);
}

void reference_score_kept(const struct reference *r, const uint32_t *ids, size_t rows, size_t count, struct score *scores,
                          const uint32_t *top, const float *logp, const bool *keep)
{
    score_all(r, ids, rows, count, 0, NULL, scores, NULL, NULL, top, logp, keep);
}

void reference_score_kl_from(const struct reference *r, struct rows held, unsigned from, const struct stream *prefix,
                             struct score *scores, const uint32_t *top, const float *logp)
{
    const struct composition *c = r->model->composition;
    const bool bound = c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1;
    check(!r->inkling && prefix && held.length >= 2 && from <= (bound ? c->run_count : r->model->layers)
          && prefix->row_bytes == (held.length - 1) * r->model->width * (bound ? c->residual.streams : 1) * sizeof(float),
          "reference: invalid scoring prefix");
    score_all(r, held.ids, held.count, held.length, from, prefix, scores, NULL, NULL, top, logp, NULL);
}

static bool map_full_readout(size_t bytes, size_t vocab)
{
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) != KERN_SUCCESS) return false;
    // Include the logits and leave a margin for transient pages when a single mapping can make the whole head resident.
    const size_t reserve = memory_budget / 32 + SCORE_CHUNK * (vocab + INKLING_HEAD_BLOCK) * sizeof(float);
    return vm.phys_footprint < memory_budget && bytes < (memory_budget - vm.phys_footprint) / 2 &&
           vm.resident_size < memory_budget && bytes < memory_budget - vm.resident_size &&
           reserve <= memory_budget - vm.resident_size - bytes;
}

static size_t paired_batch_bytes(const struct inkling *k, size_t rows, size_t T)
{
    const size_t W = k->model->width, page = (size_t)getpagesize();
    // At a visit boundary the inactive batch retains h, pre_h, completed residual blocks, and one pass's messages.
    // After forwarding, its hidden output is one matrix. Count mapped carry pages as resident for this admission.
    const size_t completed = (k->model->layers - 1) / k->block + 1;
    const size_t previous = (k->loop_end - k->loop_start) / k->block;
    const size_t matrices = 2 + completed + previous;
    if (T > (SIZE_MAX - page) / rows / W / sizeof(float)) return SIZE_MAX;
    const size_t matrix = rows * T * W * sizeof(float) + page;
    const size_t fixed = ((size_t)k->model->layers + 2) * sizeof(float *) + 2 * page;
    const size_t ids = rows * T * sizeof(uint32_t);
    if (ids > SIZE_MAX - fixed || matrix > (SIZE_MAX - fixed - ids) / matrices) return SIZE_MAX;
    return matrix * matrices + fixed + ids;
}

static size_t paired_batch_room(bool serial_sample)
{
    if (!memory_budget) return SIZE_MAX;
    struct rusage usage;
    if (!serial_sample || getrusage(RUSAGE_SELF, &usage) || usage.ru_maxrss <= 0) return 0;
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) != KERN_SUCCESS) return 0;
    size_t used = (size_t)usage.ru_maxrss; // macOS bytes, including any new high water from previous pairs
    if (vm.resident_size > used) used = vm.resident_size;
    if (vm.phys_footprint > used) used = vm.phys_footprint;
    // Leave room beyond the observed one-batch high water for route-dependent checkpoint pages and BLAS scratch.
    const size_t reserve = memory_budget / 4;
    return used < memory_budget - reserve ? memory_budget - reserve - used : 0;
}

static struct stream bound_head(const struct reference *r, struct matrix *head)
{
    *head = r->head;
    const size_t W = head->columns;
    const bool packed = r->packed && r->packed[0];
    const struct tensor *source = packed ? NULL : bound_text_head(r->model);
    struct stream file = {.fd = -1};
    if (!packed && head->data) return file;
    if (head->rows <= INKLING_HEAD_BLOCK) {
        head->data = checked_malloc(head->rows * W * sizeof(float));
    } else {
        file = stream_open(W * sizeof(float));
        head->data = NULL;
    }
    float *tile = head->data ? head->data : checked_malloc(INKLING_HEAD_BLOCK * W * sizeof(float));
    struct rotation rotation;
    if (packed) rotation = rotation_make(W);
    for (size_t first = 0; first < head->rows; first += INKLING_HEAD_BLOCK) {
        const size_t n = head->rows - first < INKLING_HEAD_BLOCK ? head->rows - first : INKLING_HEAD_BLOCK;
        if (packed) unpack_rows(r->packed[0], first, n, W, r->bits[0], &rotation, tile);
        else reference_widen(source, first * W, n * W, tile);
        if (file.fd >= 0) stream_write(&file, first, n, tile);
        if (source && memory_budget) {
            const size_t row_bytes = W * dtype_bytes(source->dtype);
            model_drop_range(r->model, source->data + first * row_bytes, n * row_bytes);
        }
    }
    if (!head->data) free(tile);
    if (packed) rotation_free(&rotation);
    if (memory_budget) {
        model_drop_pages(r->model);
        if (packed && r->code_owner) quantized_release(r->code_owner, 0);
    }
    return file;
}

static void read_carry_stream(void *context, size_t row, float *carry)
{
    stream_read(context, row, 1, carry);
}

static void score_bound(const struct reference *r, struct rows ids,
                        void (*read_carry)(void *, size_t, float *), void *context,
                        struct score *scores, uint32_t *top, float *logp,
                        const uint32_t *ref_top, const float *ref_logp, const bool *keep)
{
    const struct composition *c = r->model->composition;
    const size_t T = ids.length - 1, W = c->width;
    float *hidden = checked_malloc(T * W * sizeof(float));
    float *carry = read_carry ? checked_malloc(T * W * c->residual.streams * sizeof(float)) : NULL;
    struct matrix head;
    struct stream weights = bound_head(r, &head);
    for (size_t j = 0; j < ids.count; ++j) {
        const uint32_t *row = ids.ids + j * ids.length;
        const size_t at = j * T * REFERENCE_TOP;
        if (read_carry) {
            read_carry(context, j, carry);
            bound_text_merge(r->model, (unsigned)T, carry, hidden);
        } else bound_text_reference_forward(r, row, (unsigned)T, hidden, NULL);
        scores[j] = score_hidden(&head, weights.fd, hidden, row, ids.length, top ? top + at : NULL, logp ? logp + at : NULL,
                                 ref_top ? ref_top + at : NULL, ref_logp ? ref_logp + at : NULL, 0, keep);
    }
    if (head.data != r->head.data) free(head.data);
    if (weights.fd >= 0) stream_close(&weights);
    free(carry), free(hidden);
}

void reference_score_bound_carry(const struct reference *r, struct rows ids,
                                 void (*read_carry)(void *, size_t, float *), void *context,
                                 struct score *scores, uint32_t *top, float *logp, const bool *keep)
{
    const struct composition *c = r->model->composition;
    check(read_carry && ids.length >= 2 && ids.length <= c->context &&
          c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && c->residual.streams,
          "reference: invalid bound carry scoring geometry");
    score_bound(r, ids, read_carry, context, scores, top, logp, NULL, NULL, keep);
}

static void score_all(const struct reference *r, const uint32_t *ids, size_t rows, size_t count, unsigned from,
                      const struct stream *prefix, struct score *scores, uint32_t *top, float *logp,
                      const uint32_t *ref_top, const float *ref_logp, const bool *keep)
{
    check(count >= 2, "reference: nothing to score in rows of %zu tokens", count);
    if (r->model->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        const struct composition *c = r->model->composition;
        check(count <= c->context, "reference: row exceeds the %u-position scope", c->context);
        const bool swept = rows > 1 || prefix;
        struct stream carries = swept ? bound_text_sweep_from(r, (struct rows){ids, rows, count - 1}, count, from, prefix)
                                      : (struct stream){.fd = -1};
        score_bound(r, (struct rows){ids, rows, count}, swept ? read_carry_stream : NULL, &carries,
                    scores, top, logp, ref_top, ref_logp, keep);
        if (swept) stream_close(&carries);
        return;
    }
    if (r->inkling) {  // layer-major over chunks of rows, then the head as the dense path reads it, softcapped
        struct inkling *k = r->inkling;
        if (r->packed) k->packed = r->packed, k->bits = r->bits, k->expert_bits = r->expert_bits;
        // Keep the forward GEMM shape at every budget. inkling_begin can spill its carry into scratch files.
        const size_t W = r->model->width, T = count - 1, chunk = reference_score_batch(r, T);
        const size_t head_bytes = (size_t)k->unpadded * W * sizeof(float);
        const bool tiled = memory_budget && k->unpadded > INKLING_HEAD_BLOCK;
        const bool progress = head_bytes >= (128u << 20) && rows > chunk;
        // Two batches per walk of the checkpoint while the second fits (bit for bit the single batches');
        // MODELC_REFERENCE_PAIRED=0 turns it off.
        const char *pair_flag = getenv("MODELC_REFERENCE_PAIRED");
        const bool pair_requested = !pair_flag || strcmp(pair_flag, "0");
        const size_t pair_bytes = pair_requested ? paired_batch_bytes(k, chunk, T) : 0;
        const size_t expert_bytes = pair_requested ? inkling_expert_widening_bytes(k) : 0, page = (size_t)getpagesize();
        size_t paired = 0, opens = 0, serial_opens = 0;
        size_t expert_widens = 0, expert_hits = 0;
        const double started = seconds();
        double last = started;
        struct matrix head = {NULL, k->unpadded, W, false};
        struct stream weights = {.fd = -1};
        if (progress)
            fprintf(stderr, "reference: scoring %zu rows of %zu tokens, forward batch %zu, %s readout\n",
                    rows, count, chunk, tiled ? "tiled" : "full");
        if (tiled) {
            // Widen each vocabulary tile once per job, including for heads read from quantized codes.
            weights = stream_open(W * sizeof(float));
            float *tile = checked_malloc(INKLING_HEAD_BLOCK * W * sizeof(float));
            for (size_t first = 0; first < head.rows; first += INKLING_HEAD_BLOCK) {
                const size_t n = head.rows - first < INKLING_HEAD_BLOCK ? head.rows - first : INKLING_HEAD_BLOCK;
                inkling_head_rows(k, first, n, tile);
                stream_write(&weights, first, n, tile);
            }
            inkling_release_head(k);
            free(tile);
            model_drop_pages(r->model);
        } else {
            head.data = checked_malloc(head_bytes);
            inkling_head(k, head.data);
        }
        uint32_t *window[2] = {checked_malloc(chunk * T * sizeof(uint32_t)), NULL};
        for (size_t first = 0; first < rows;) {
            const size_t n = rows - first < chunk ? rows - first : chunk;
            // A capped run scores its first batch alone so the admission check has a measured high water.
            const size_t room = pair_requested && (rows - first) / chunk >= 2 ? paired_batch_room(first != 0) : 0;
            const bool pair = pair_bytes != SIZE_MAX && room >= pair_bytes && room;
            const size_t slots = pair && expert_bytes <= SIZE_MAX - page ? (room - pair_bytes) / (expert_bytes + page) : 0;
            const unsigned retain = slots > INKLING_RETAINED_EXPERTS ? INKLING_RETAINED_EXPERTS : (unsigned)slots;
            const unsigned batches = pair ? 2 : 1;
            if (pair && !window[1]) window[1] = checked_malloc(chunk * T * sizeof(uint32_t));
            for (unsigned b = 0; b < batches; ++b)
                for (size_t row = 0; row < n; ++row)
                    memcpy(window[b] + row * T, ids + (first + b * n + row) * count, T * sizeof(uint32_t));
            float *hidden[2];
            const struct inkling_batch_stats forward =
                inkling_rows_batches(k, (const uint32_t *const[2]){window[0], pair ? window[1] : NULL}, n, T, retain, hidden);
            opens += forward.layer_opens;
            expert_widens += forward.expert_widens, expert_hits += forward.expert_hits;
            serial_opens += (size_t)batches * inkling_applications(k);
            paired += pair;
            if (progress && !first)
                fprintf(stderr, "reference: forward %zu/%zu rows (%.1f s)\n", n * batches, rows, seconds() - started);
            for (unsigned b = 0; b < batches; ++b) {
                // A whole read-only mapping saves faults between token slabs when it fits. Otherwise map one tile.
                if (tiled && map_full_readout(head_bytes, head.rows)) {
                    head.data = mmap(NULL, head_bytes, PROT_READ, MAP_SHARED, weights.fd, 0);
                    check(head.data != MAP_FAILED, "reference: could not map widened readout");
                }
                for (size_t row = first; row < first + n; ++row) {
                    const size_t at = row * T * REFERENCE_TOP;
                    scores[row] = score_hidden(&head, weights.fd, hidden[b] + (row - first) * T * W, ids + row * count, count,
                                               top ? top + at : NULL, logp ? logp + at : NULL, ref_top ? ref_top + at : NULL,
                                               ref_logp ? ref_logp + at : NULL, k->logit_cap, keep);
                }
                if (tiled && head.data) {
                    check(!munmap(head.data, head_bytes), "reference: could not unmap widened readout");
                    head.data = NULL;
                }
                free(hidden[b]);
                const double now = seconds();
                if (progress && (!first || first + n == rows || now - last >= 30)) {
                    fprintf(stderr, "reference: scored %zu/%zu rows (%.1f s)\n", first + n, rows, now - started);
                    last = now;
                }
                first += n;
            }
        }
        if (pair_requested && (pair_flag || progress))
            fprintf(stderr, "reference: paired %zu batch pairs, opened %zu layers (%zu serial), added carry bound %.1f MiB, "
                            "widened %zu experts, reused %zu\n",
                    paired, opens, serial_opens, (double)pair_bytes / (1 << 20), expert_widens, expert_hits);
        if (tiled) stream_close(&weights);
        free(window[1]), free(window[0]), free(head.data);
        return;
    }
    const size_t W = r->model->width, T = count - 1;
    struct stream s = stream_open(T * W * sizeof(float));
    float *hidden = checked_malloc(T * W * sizeof(float));
    for (size_t row = 0; row < rows; ++row) {
        if (prefix) stream_read(prefix, row, 1, hidden);
        else reference_embed(r, NULL, ids + row * count, T, hidden);
        stream_write(&s, row, 1, hidden);
    }
    if (!prefix) release_codes(r, embedding_slot(r->model), 1);
    sweep_from(r, &s, rows, T, from, NULL, NULL, NULL);
    struct matrix head = r->head;  // a mapped reference widens its head for this call, from its codes once quantized
    if (!head.data && r->packed && r->packed[0]) {
        head.data = checked_malloc(head.rows * head.columns * sizeof(float));
        struct rotation rotation = rotation_make(head.columns);
        unpack_matrix(r->packed[0], head.rows, head.columns, r->bits[0], &rotation, head.data);
        rotation_free(&rotation);
        release_codes(r, 0, 1);
    } else if (!head.data) {
        const struct tensor *t = model_find(r->model, ROLE_HEAD, -1, -1);
        if (!t) t = model_find(r->model, ROLE_EMBEDDING, -1, -1);
        head.data = checked_malloc(tensor_elements(t) * sizeof(float));
        widen_into(t, head.data);
        model_drop_pages(r->model);
    }
    for (size_t row = 0; row < rows; ++row) {
        stream_read(&s, row, 1, hidden);
        reference_final_norm(r, hidden, T);
        scores[row] = score_hidden(&head, -1, hidden, ids + row * count, count, top ? top + row * T * REFERENCE_TOP : NULL,
                                   logp ? logp + row * T * REFERENCE_TOP : NULL, ref_top ? ref_top + row * T * REFERENCE_TOP : NULL,
                                   ref_logp ? ref_logp + row * T * REFERENCE_TOP : NULL, 0, keep);
    }
    if (head.data != r->head.data) free(head.data);
    free(hidden);
    stream_close(&s);
}

// The scores of one sequence from its hidden states after the final norm (count - 1 positions).
static struct score score_hidden(const struct matrix *head, int head_file, const float *hidden, const uint32_t *ids, size_t count,
                                 uint32_t *top, float *logp, const uint32_t *ref_top, const float *ref_logp, float cap, const bool *keep)
{
    struct score score = {0, 0, 0, 0};
    const size_t W = head->columns, V = head->rows;
    check(V > 0, "reference: empty vocabulary");
    for (size_t t = 1; t < count; ++t)
        if (ids[t] >= V) check(false, "reference: target token %u outside the readout vocabulary of %zu tokens", ids[t], V);
    // A tiled head is read once for several chunks of SCORE_CHUNK tokens (their logits held side by side), each chunk's
    // products the same calls as alone: the tiles' reads, not the products, bounded the scoring.
    const size_t chunks = (count - 1 + SCORE_CHUNK - 1) / SCORE_CHUNK, held = head_file >= 0 ? SCORE_HELD / V : 1;
    const size_t group = held < 1 ? 1 : held < chunks ? held : chunks;
    float *logits = checked_malloc(group * SCORE_CHUNK * V * sizeof(float));
    float *tile = head_file >= 0 ? checked_malloc(SCORE_CHUNK * INKLING_HEAD_BLOCK * sizeof(float)) : NULL;
    const size_t page = tile && !head->data ? (size_t)getpagesize() : 1;
    double nll[SCORE_CHUNK], kl[SCORE_CHUNK];
    size_t best[SCORE_CHUNK];
    for (size_t g0 = 0; g0 + 1 < count; g0 += group * SCORE_CHUNK) {
        double start = seconds();
        const size_t end = g0 + group * SCORE_CHUNK < count - 1 ? g0 + group * SCORE_CHUNK : count - 1;
        if (!tile)
            for (size_t t0 = g0; t0 < end; t0 += SCORE_CHUNK)
                tech_linear(hidden + t0 * W, end - t0 < SCORE_CHUNK ? end - t0 : SCORE_CHUNK, head, NULL, logits + (t0 - g0) * V);
        else for (size_t first = 0, cols; first < V; first += cols) {
            cols = inkling_head_tile_rows(V - first);
            const size_t offset = first * W * sizeof(float), prefix = offset % page;
            const size_t bytes = prefix + cols * W * sizeof(float);
            void *view = head->data ? NULL : mmap(NULL, bytes, PROT_READ, MAP_SHARED, head_file, (off_t)(offset - prefix));
            check(view != MAP_FAILED, "reference: could not map readout tile");
            float *weights = view ? (float *)((char *)view + prefix) : head->data + first * W;
            for (size_t t0 = g0; t0 < end; t0 += SCORE_CHUNK) {
                const size_t n = end - t0 < SCORE_CHUNK ? end - t0 : SCORE_CHUNK;
                tech_linear(hidden + t0 * W, n, &(struct matrix){weights, cols, W, false}, NULL, tile);
                for (size_t t = 0; t < n; ++t) memcpy(logits + (t0 - g0 + t) * V + first, tile + t * cols, cols * sizeof(float));
            }
            if (view) check(!munmap(view, bytes), "reference: could not unmap readout tile");
        }
        for (size_t i = 0; cap && i < (end - g0) * V; ++i) logits[i] = tanhf(logits[i] / cap) * cap;  // a softcapped readout
        timers[TIME_LOGITS] += seconds() - start, start = seconds();
        for (size_t t0 = g0; t0 < end; t0 += SCORE_CHUNK) {
            const size_t n = end - t0 < SCORE_CHUNK ? end - t0 : SCORE_CHUNK;
            parallel_for(n, 1, &(struct score_job){logits + (t0 - g0) * V, V, ids + t0 + 1, nll, best,
                                                    top ? top + t0 * REFERENCE_TOP : NULL, logp ? logp + t0 * REFERENCE_TOP : NULL,
                                                    ref_top ? ref_top + t0 * REFERENCE_TOP : NULL,
                                                    ref_logp ? ref_logp + t0 * REFERENCE_TOP : NULL, kl, keep}, score_distributions);
            for (size_t i = 0; i < n; ++i) {  // added in order
                score.nll += nll[i];
                if (ref_top) score.kl += kl[i];
                score.hits += best[i] == ids[t0 + i + 1];
                ++score.tokens;
            }
        }
        timers[TIME_NORMALIZER] += seconds() - start;
    }
    free(tile), free(logits);
    return score;
}
