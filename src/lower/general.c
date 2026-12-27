// General driver lowering: compositions with block attention
// residuals or a loop. Read from the composition only, never a model_type. The payload holds every binding the ops
// read: the quantized matrices of the matrix list (pack_matrix layout, in list order of the layer), the product matrices
// that are not in it as the checkpoint stores them (STORE_BF16: sinks, relative bias, dynamic convolutions, routers,
// message gates), every other tensor widened to F32 (STORE_F32: norms, queries, scales, convolution weights); experts
// go to the expert file (write_experts). schedule.h gets the dimensions, the state classes' sizes, per block kind a
// struct of its ops' rows and a table of one row per distinct stored layer of that kind, the prefetch plan; forward.h the op constants, one
// function per block kind (the ops as calls, buffers by the composition's ids), the run list and block_step.
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../frontend/dspark.h"
#include "../frontend/ple.h"
#include "../../runtime/tech/ngram_hash.h"
#include "../quant/quant.h"
#include "lower.h"
#include "moe_visit.h"
#include "expert_schedule.h"
#include "norm_emit.h"
#include "quant_emit.h"
#include "row_plan.h"

enum { CONV_RESTART = 17, LEGACY_CONV_RING = 16 };  // keep a prompt boundary through a 16-step decode
enum { RING_MARGIN = 32 };  // runtime/tech/attention.c: a window ring's rows past the window

struct placed { const struct binding *binding; size_t offset; unsigned bits; };
static struct placed *place;
static size_t places;

static const struct placed *placed_of(const struct binding *b)
{
    for (size_t i = 0; b && b->tensor && i < places; ++i)
        if (place[i].binding == b) return place + i;
    return NULL;
}

static size_t offset_of(const struct binding *b)
{
    const struct placed *p = placed_of(b);
    return p ? p->offset : SIZE_MAX;
}

// The slots read as matrix products outside the matrix list: stored as the checkpoint has them, BF16.
static bool product_slot(enum slot s)
{
    return s == SLOT_QSA_QK || s == SLOT_QSA_K || s == SLOT_QSA_WEIGHTS || s == SLOT_SINK || s == SLOT_RELATIVE || s == SLOT_K_DYNAMIC || s == SLOT_V_DYNAMIC || s == SLOT_ROUTER
           || s == SLOT_MESSAGE_DOWN || s == SLOT_MESSAGE_FORGET || s == SLOT_MESSAGE_GAIN
           || s == SLOT_SHARED_GATE || s == SLOT_SHARED_UP || s == SLOT_SHARED_DOWN || s == SLOT_SHARED_EXPERT_GATE
           || s == SLOT_NGRAM_KEY || s == SLOT_NGRAM_VALUE
           || s == SLOT_DELTA_QKV || s == SLOT_DELTA_Z || s == SLOT_DELTA_A || s == SLOT_DELTA_B || s == SLOT_DELTA_OUT
           || s == SLOT_DELTA_Q || s == SLOT_DELTA_K || s == SLOT_DELTA_V
           || s == SLOT_HYPER_DOWN || s == SLOT_HYPER_UP || s == SLOT_HYPER_INJECT;
}

static float element(const struct tensor *t, uint64_t i)
{
    if (t->dtype == DTYPE_F32) {
        float f;
        memcpy(&f, t->data + 4 * i, 4);
        return f;
    }
    uint16_t h;
    memcpy(&h, t->data + 2 * i, 2);
    if (t->dtype == DTYPE_F16) {
        _Float16 x;
        memcpy(&x, &h, 2);
        return (float)x;
    }
    check(t->dtype == DTYPE_BF16, "lower: %s: a vector of type %s", t->name, dtype_name(t->dtype));
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// A MoE op of gate-free experts (runtime/tech/ffn.c moe_latent): its latent projections and shared expert are matrices.
static bool gate_free(const struct op *o) { return o->tech == TECH_MOE && o->p.moe.activation != ACT_SWIGLU; }

static bool expert_slot(enum slot slot)
{
    return slot == SLOT_EXPERT_GATE || slot == SLOT_EXPERT_UP || slot == SLOT_EXPERT_DOWN || slot == SLOT_EXPERT_GATE_UP;
}

static size_t packed_matrix(const struct composition *c, const struct binding *b)
{
    for (size_t i = 0; i < c->matrix_count; ++i)
        if (c->matrices[i].binding == b) return i;
    return SIZE_MAX;
}

bool general_source_binding(const struct composition *c, const struct binding *b, enum slot slot)
{
    return b && b->tensor && !expert_slot(slot) && (!c->tied || slot != SLOT_EMBED_WEIGHT) && packed_matrix(c, b) == SIZE_MAX;
}

static const struct binding *bound(const struct composition *c, const struct op *o, int layer, enum slot s)
{
    const struct binding *b = op_binding(c, o, layer, s);
    return b && b->tensor ? b : NULL;
}

// One binding into the payload, once.
static void put(struct payload *p, const struct quantized_model *q, const struct composition *c, const struct binding *b,
                enum slot slot, int layer, const struct readout_order *words, bool norm_offset)
{
    if (!b || !b->tensor || placed_of(b) || expert_slot(slot)) return;
    struct placed x = {b, 0, 0};
    if (slot == SLOT_UNEMBED_WEIGHT && c->tied) {
        const struct placed *embed = placed_of(op_binding(c, c->prologue, -1, SLOT_EMBED_WEIGHT));
        check(embed && embed->bits, "lower: missing tied embedding");
        x.offset = embed->offset, x.bits = embed->bits;
    }
    if (!x.bits) {
        const size_t i = c->tied && slot == SLOT_EMBED_WEIGHT ? 0 : packed_matrix(c, b);
        if (i < c->matrix_count) {
            check(q->packed[i] && q->bits[i], "lower: missing packed matrix %s", c->matrices[i].label);
            x.offset = i ? append(p, q->packed[i], q->packed_bytes[i]) + pack_prefix(q->bits[i]) : append_readout(p, q, words);
            x.bits = q->bits[i];
            quantized_release(q, i);
        }
    }
    if (!x.bits) {
        const struct tensor *t = b->tensor;
        check(t->data, "lower: missing original operand %s", t->name);
        check(b->stride <= 1 && b->source == SRC_PLAIN && (b->row0 == 0 || !product_slot(slot)),
              "lower: %s: rows of a tensor outside the matrix list", t->name);
        if (product_slot(slot)) {
            check(t->dtype == DTYPE_BF16, "lower: %s: a product matrix stored as %s, not BF16", t->name, dtype_name(t->dtype));
            const float *router = slot == SLOT_ROUTER && q->routers && layer >= 0 ? q->routers[layer] : NULL;
            if (router) {
                const size_t count = (size_t)q->values.model->experts * c->width;
                check(t->rank == 2 && t->shape[0] == q->values.model->experts && t->shape[1] == c->width
                          && t->bytes == count * sizeof(uint16_t), "lower: %s: invalid refit router shape", t->name);
                uint16_t *stored = checked_malloc(t->bytes);
                for (size_t i = 0; i < count; ++i) stored[i] = bfloat16_bits(router[i]);
                x.offset = append(p, stored, t->bytes);
                free(stored);
            } else x.offset = append(p, t->data, t->bytes);
        } else {
            // A row of a model-level tensor (a loop layer's row, row0 > 0): that row; else the whole tensor (row 0 first).
            const uint64_t row = t->rank > 1 ? tensor_elements(t) / t->shape[0] : 1;
            const uint64_t n = b->row0 ? row : tensor_elements(t), first = (uint64_t)b->row0 * row;
            float *v = checked_malloc(n * sizeof(float));
            if (slot == SLOT_DELTA_CONV || slot == SLOT_NGRAM_CONV) {
                check(!b->row0 && t->rank == 3 && t->shape[1] == 1, "lower: %s: expected convolution [channel, 1, tap]", t->name);
                for (uint64_t ch = 0; ch < t->shape[0]; ++ch)
                    for (uint64_t tap = 0; tap < t->shape[2]; ++tap)
                        v[tap * t->shape[0] + ch] = element(t, ch * t->shape[2] + tap);
            } else {
                for (uint64_t i = 0; i < n; ++i) v[i] = element(t, first + i);
            }
            if (norm_offset)
                for (uint64_t i = 0; i < n; ++i) v[i] = 1.f + v[i];
            x.offset = append(p, v, n * sizeof(float));
            free(v);
        }
    }
    place = realloc(place, (places + 1) * sizeof(*place));
    check(place != NULL, "out of memory");
    place[places++] = x;
}

// Separate q, k and v convolutions ([channel][tap] each) as the runtime's one [tap][q | k | v channels], placed as q's.
static void put_delta_convs(struct payload *p, const struct composition *c, const struct op *o, int layer)
{
    const struct binding *b[3] = {bound(c, o, layer, SLOT_DELTA_Q_CONV), bound(c, o, layer, SLOT_DELTA_K_CONV),
                                  bound(c, o, layer, SLOT_DELTA_V_CONV)};
    if (!b[0] || placed_of(b[0])) return;
    const unsigned taps = o->p.delta.taps;
    size_t channels = 0;
    for (int i = 0; i < 3; ++i) {
        check(b[i] && b[i]->source == SRC_PLAIN && !b[i]->scale && tensor_elements(b[i]->tensor) % taps == 0,
              "lower: DeltaNet %s: separate convolutions need q, k and v [channel][tap]", o->label);
        channels += tensor_elements(b[i]->tensor) / taps;
    }
    float *v = checked_malloc(channels * taps * sizeof(float));
    for (int i = 0, at = 0; i < 3; at += (int)(tensor_elements(b[i]->tensor) / taps), ++i)
        for (uint64_t ch = 0; ch < tensor_elements(b[i]->tensor) / taps; ++ch)
            for (unsigned tap = 0; tap < taps; ++tap) v[tap * channels + at + ch] = element(b[i]->tensor, ch * taps + tap);
    const struct placed x = {b[0], append(p, v, channels * taps * sizeof(float)), 0};
    free(v);
    place = realloc(place, (places + 1) * sizeof(*place));
    check(place != NULL, "out of memory");
    place[places++] = x;
}

static void put_op(struct payload *p, const struct quantized_model *q, const struct composition *c, const struct op *o, int layer,
                   const struct readout_order *words)
{
    if (o->tech == TECH_DELTANET) put_delta_convs(p, c, o, layer);
    for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
        if (s == SLOT_DELTA_K_CONV || s == SLOT_DELTA_V_CONV) continue;  // in q's (put_delta_convs)
        const bool weighted = o->tech == TECH_ATTENTION && o->p.attention.index_layer_norm;  // LayerNorm weights as stored
        const bool norm_offset = s == SLOT_HYPER_NORM || (!weighted && (s == SLOT_QSA_Q_NORM || s == SLOT_QSA_K_NORM))
                                 || (s >= SLOT_NGRAM_KEY_NORM && s <= SLOT_NGRAM_CONV_NORM)
                                 || (o->tech == TECH_ATTENTION && o->p.attention.qk_norm_offset && (s == SLOT_Q_NORM || s == SLOT_K_NORM));
        put(p, q, c, op_binding(c, o, layer, s), s, layer, words, norm_offset);
    }
}

static void weight_of(FILE *f, const struct composition *c, const struct op *o, int layer, enum slot s)
{
    const struct placed *x = placed_of(bound(c, o, layer, s));
    fprintf(f, "{%zu, %u%s}", x ? x->offset : 0, x ? x->bits : 0, x && x->bits && x->binding->round_input ? ", true" : "");
}

static void vector_of(FILE *f, const struct composition *c, const struct op *o, int layer, enum slot s)
{
    const size_t at = offset_of(bound(c, o, layer, s));
    at == SIZE_MAX ? fputs("SIZE_MAX", f) : fprintf(f, "%zu", at);
}

static void hyper_weights(FILE *f, const struct composition *c, const struct op *o, int layer)
{
    const enum slot slots[] = {SLOT_HYPER_NORM, SLOT_HYPER_DOWN, SLOT_HYPER_UP, SLOT_HYPER_INJECT};
    for (unsigned j = 0; j < sizeof(slots) / sizeof(*slots); ++j) {
        const struct placed *w = placed_of(bound(c, o, layer, slots[j]));
        check(j == 3 && layer < 0 ? !w : w && !w->bits,
              "lower: hyper read %s: missing BF16 projection, quantized parameter or final injection", o->label);
        fputs(j ? ", " : "{", f), vector_of(f, c, o, layer, slots[j]);
    }
    fputs("}", f);
}

// Attention's q, k/v and o, DeltaNet's input and output projections, and a barrier for unknown expert matrices.
unsigned general_plan_entries(const struct op *o)
{
    return o->tech == TECH_ATTENTION ? 3 : o->tech == TECH_DELTANET || o->tech == TECH_FFN ? 2 : o->tech == TECH_MOE;
}

static bool has_state(const struct op *o) { return o->tech == TECH_ATTENTION; }

// The convolved channels: q | k | v, k and v once per update.
static size_t delta_channels(const struct delta_p *d)
{
    const size_t u = d->updates > 1 ? d->updates : 1;
    return (1 + u) * d->qk_heads * d->key_width + u * d->v_heads * d->value_width;
}

// runtime/tech/deltanet_driver.c's delta_row_floats.
static size_t delta_row_floats(const struct delta_p *d)
{
    const size_t K = (size_t)d->qk_heads * d->key_width, V = (size_t)d->v_heads * d->value_width, H = d->v_heads;
    const size_t U = d->updates > 1 ? d->updates : 1, C = 2 * K + V;
    return 2 * (delta_channels(d) + V) + H + H * U + (U > 1 ? U * (C + 2 * H + V) : 0);
}

static const enum slot delta_projection[] = {SLOT_DELTA_QKV, SLOT_DELTA_Z, SLOT_DELTA_A, SLOT_DELTA_B, SLOT_DELTA_OUT};

static void delta_ahead(FILE *out, const struct composition *c, const struct op *o, int layer,
                        const enum slot *slots, const unsigned *rows, unsigned count, unsigned columns)
{
    unsigned packed[4], n = 0;
    for (unsigned i = 0; i < count; ++i) {
        const struct placed *w = placed_of(bound(c, o, layer, slots[i]));
        if (w->bits) packed[n++] = i;
    }
    if (!n) {
        fputs("    {0},\n", out);
        return;
    }
    fprintf(out, "    {%u, {", n);
    for (unsigned j = 0; j < n; ++j) fprintf(out, "%s%u", j ? ", " : "", rows[packed[j]]);
    fprintf(out, "}, %u, {", columns);
    for (unsigned j = 0; j < n; ++j) {
        if (j) fputs(", ", out);
        weight_of(out, c, o, layer, slots[packed[j]]);
    }
    fputs("}, false},\n", out);
}

// Describe only the call shapes whose outputs have block-local ownership. Pool phases and hybrid
// kernels complete before these calls return; ring, carry and expert I/O state keep separate storage.
static bool row_operands(const struct op *o, struct row_step *step)
{
    unsigned inputs = 1, outputs = 1;
    switch (o->tech) {
    case TECH_READ:
        outputs = o->p.read.queries;
        if (!outputs || outputs > 3) return false;
        break;
    case TECH_ATTENTION:
        inputs = o->p.attention.inputs;
        if (inputs != 1 && inputs != 3) return false;
        break;
    case TECH_WRITE:
        inputs = 2;
        if (!o->out[0] && o->p.write.partial) return false;
        break;
    case TECH_CONV:
    case TECH_NORM:
    case TECH_MESSAGE:
    case TECH_MOE:
        break;
    default: return false;
    }
    unsigned reads = 0, writes = 0;
    for (unsigned j = 0; j < 3; ++j) {
        const unsigned in = o->in[j], out = o->out[j];
        if (in >= BUFFERS || out >= BUFFERS) return false;
        if (j >= inputs && in) return false;
        if (j >= outputs && out) return false;
        if (j < outputs && !out && o->tech != TECH_WRITE) return false;
        if (j < inputs && in) reads |= 1u << in;
        if (j < outputs && out) {
            const unsigned id = 1u << out;
            if (writes & id) return false;
            writes |= id;
        }
    }
    if (reads & writes) {
        if (o->tech == TECH_NORM) step->inplace |= reads & writes;
        else if (o->tech != TECH_CONV) return false;
    }
    step->reads |= reads, step->writes |= writes;
    return true;
}

static bool block_multi_reads_bound(const struct composition *c, unsigned kind, const struct block *block)
{
    // A missing query binding copies only the first output. Its sibling ids cannot be planned as definitions.
    for (unsigned i = 0; i < block->count; ++i) {
        const struct op *o = block->ops + i;
        if (o->tech == TECH_READ && o->p.read.queries > 1)
            for (unsigned a = 0; a < c->run_count; ++a)
                if (c->run[a].block == kind && !bound(c, o, c->run[a].layer, SLOT_READ_QUERIES)) return false;
    }
    return true;
}

static unsigned block_row_slots(const struct block *block, bool bound_multi_reads,
                                const uint8_t *calls, struct row_step *steps, unsigned *baseline)
{
    if (!bound_multi_reads) return 0;
    unsigned held = 0;
    for (unsigned i = 0; i < block->count;) {
        const struct op *o = block->ops + i;
        const unsigned count = calls[i];
        for (unsigned j = 0; j < count; ++j)
            if (!row_operands(o + j, steps + i)) return 0;
        if (count == 1) steps[i].reuse_input = lower_mixer_reuses_norm(block, i);
        held |= steps[i].writes;
        const bool conv_swap = o->tech == TECH_CONV && o->in[0] == o->out[0];
        const unsigned peak = (unsigned)__builtin_popcount(held) + conv_swap;
        if (peak > *baseline) *baseline = peak;
        i += count;
    }
    const unsigned slots = plan_row_slots(steps, block->count);
    return slots < *baseline ? slots : 0;
}

static void emit_block_rows(FILE *f, const struct op *ops, unsigned count, const struct row_step *step)
{
    const struct op *first = ops;
    if (first->tech == TECH_CONV && first->in[0] == first->out[0]) return;  // swap after convolution
    if (step) {
        for (unsigned b = 1; b < BUFFERS; ++b)
            if (step->slot[b]) fprintf(f, "    b[%u] = scratch[%u];\n", b, step->slot[b] - 1);
        return;
    }
    if (first->tech == TECH_WRITE) return;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j < 3; ++j)
            if (ops[i].out[j] && (!j || ops[i].tech == TECH_READ))
                fprintf(f, "    if (!b[%u]) b[%u] = take();\n", ops[i].out[j], ops[i].out[j]);
}

// Conv ring channels an op keeps per application: an attention's k and v (narrow), a conv's channels.
static unsigned ring_channels(const struct op *o)
{
    if (o->tech == TECH_ATTENTION) return o->p.attention.taps ? 2 * o->p.attention.kv_heads * o->p.attention.head_dim : 0;
    return o->tech == TECH_CONV ? o->p.conv.channels : 0;
}

enum hyper_buffer { HYPER_UNUSED, HYPER_ROW, HYPER_INJECTION };

static void check_hyper_shape(const struct composition *c, const struct op *o)
{
    const struct hyper_connection_p *h = &o->p.hyper;
    check(h->streams && h->streams == c->residual.streams && (uint64_t)h->streams * c->width <= UINT_MAX
              && !(c->width % 16) && h->rank && !(h->rank % 8) && isfinite(h->eps) && h->eps > 0,
          "lower: hyper %s: invalid stream geometry, norm epsilon or BF16 projection rank", o->label);
}

static void hyper_buffer_kinds(const struct composition *c, const struct block *k, enum hyper_buffer buffers[BUFFERS])
{
    for (unsigned i = 0; i < k->count; ++i) {
        const struct op *o = k->ops + i;
        const unsigned in = o->in[0], in1 = o->in[1], out = o->out[0], out1 = o->out[1];
        check(in < BUFFERS && in1 < BUFFERS && out < BUFFERS && out1 < BUFFERS && !o->in[2] && !o->out[2],
              "lower: hyper block %s: invalid buffer indexing at %s", k->name, o->label);
        switch (o->tech) {
        case TECH_NGRAM:
            check(!in && !in1 && !out && !out1, "lower: PLE %s must read and update only the hyper carry", o->label);
            break;
        case TECH_HYPER_READ:
            check_hyper_shape(c, o);
            check(!in && !in1 && out && out1 && out != out1
                      && buffers[out] != HYPER_INJECTION && buffers[out1] != HYPER_ROW,
                  "lower: hyper read %s: expected carry input, row output and separate injection output", o->label);
            buffers[out] = HYPER_ROW, buffers[out1] = HYPER_INJECTION;
            break;
        case TECH_HYPER_WRITE:
            check_hyper_shape(c, o);
            check(!out && !out1 && buffers[in] == HYPER_ROW && buffers[in1] == HYPER_INJECTION,
                  "lower: hyper write %s: expected a row and initialized injection with carry output", o->label);
            break;
        case TECH_NORM: case TECH_MOE: case TECH_DELTANET: case TECH_ATTENTION:
            check(buffers[in] == HYPER_ROW && !in1 && !out1 && out && buffers[out] != HYPER_INJECTION
                      && (o->tech != TECH_ATTENTION || o->p.attention.inputs == 1),
                  "lower: hyper mixer %s: expected initialized row input and row output", o->label);
            buffers[out] = HYPER_ROW;
            break;
        default:
            check(false, "lower: technology %s (op %s) is not in the hyper driver yet", tech_name(o->tech), o->label);
        }
    }
}

// A block kind no application runs is not lowered (a recipe's kinds absent from the layer pattern).
static bool block_runs(const struct composition *c, unsigned b)
{
    for (unsigned a = 0; a < c->run_count; ++a)
        if (c->run[a].block == b) return true;
    return false;
}

static void check_general(const struct composition *c)
{
    check(c->prologue_count >= 1 && c->prologue[0].tech == TECH_EMBED && (c->prologue_count == 1 || c->prologue[1].tech == TECH_NORM),
          "lower: the general driver takes an embedding and an optional norm before the first layer");
    const unsigned e = c->epilogue_count;
    const bool hyper = c->residual.kind == RESIDUAL_HYPER, streams = c->residual.kind == RESIDUAL_STREAMS;
    if (streams) {
        const struct op *read = c->epilogue;
        check(c->prologue_count == 1 && e == 2 && read->tech == TECH_STREAM_READ && read[1].tech == TECH_UNEMBED
                  && !read->in[0] && read->out[0] && read[1].in[0] == read->out[0]
                  && read->p.stream.streams == c->residual.streams && c->width % 4 == 0,
              "lower: the streams driver requires embedding, final streams read and readout");
    } else if (hyper) {
        const struct op *merge = c->epilogue, *head = merge + 1;
        check(c->prologue_count == 1 && e == 2 && merge->tech == TECH_HYPER_READ && head->tech == TECH_UNEMBED
                  && !merge->in[0] && !merge->in[1] && !merge->in[2] && merge->out[0] && merge->out[0] < BUFFERS
                  && !merge->out[1] && !merge->out[2] && head->in[0] == merge->out[0],
              "lower: the hyper driver requires embedding, final hyper merge and readout");
        check_hyper_shape(c, merge);
        for (unsigned a = 0; a < c->run_count; ++a)
            check(!c->run[a].control && !c->run[a].pass, "lower: the hyper carry has no loop controller");
    } else {
        check(e >= 2 && c->epilogue[e - 1].tech == TECH_UNEMBED && c->epilogue[e - 2].tech == TECH_NORM
                  && (e == 2 || (e == 3 && c->epilogue[0].tech == TECH_READ)),
              "lower: the general driver takes an optional read, a norm and the readout after the last layer");
    }
    unsigned window = 0;
    for (unsigned b = 0; b < c->block_count; ++b) {
        if (!block_runs(c, b)) continue;
        if (hyper) hyper_buffer_kinds(c, c->blocks + b, (enum hyper_buffer[BUFFERS]){0});
        unsigned mixers = 0;
        for (unsigned i = 0; i < c->blocks[b].count; ++i) {
            const struct op *o = c->blocks[b].ops + i;
            check(o->tech == TECH_READ || o->tech == TECH_NORM || o->tech == TECH_MESSAGE || o->tech == TECH_ATTENTION
                      || o->tech == TECH_CONV || o->tech == TECH_WRITE || o->tech == TECH_MOE || o->tech == TECH_DELTANET
                      || (hyper && (o->tech == TECH_HYPER_READ || o->tech == TECH_HYPER_WRITE || o->tech == TECH_NGRAM))
                      || (streams && (o->tech == TECH_STREAM_READ || o->tech == TECH_STREAM_WRITE || o->tech == TECH_FFN)),
                  "lower: technology %s (op %s) is not in the general driver yet", tech_name(o->tech), o->label);
            check(o->tech != TECH_CONV || o->p.conv.channels == c->width, "lower: conv %s: not over the width", o->label);
            check(o->tech != TECH_STREAM_READ || (!o->in[0] && o->out[0] && o->p.stream.streams == c->residual.streams),
                  "lower: stream read %s: expected the carry in and a row out", o->label);
            check(o->tech != TECH_STREAM_WRITE || (o->in[0] && o->out[0] == BUFFER_CARRY && o->p.stream.streams == c->residual.streams),
                  "lower: stream write %s: expected a row in and the carry out", o->label);
            check(o->tech != TECH_ATTENTION || !o->p.attention.index_heads
                      || (!o->p.attention.taps && (o->p.attention.index_layer_norm ? o->p.attention.index_group == 1 : hyper)),
                  "lower: sparse indexing requires independent text attention states: a LayerNorm'ed index of groups of 1, "
                  "or the hyper carry's rotated index");
            check(o->tech != TECH_FFN || (o->in[0] && o->out[0] && o->p.ffn.hidden % 4 == 0),
                  "lower: FFN %s: expected row buffers and whole tiles", o->label);
            check(o->tech != TECH_WRITE || c->residual.kind == RESIDUAL_BLOCK_ATTENTION, "lower: the general driver's writes are "
                  "block attention residuals");
            if (o->tech == TECH_MOE && !gate_free(o)) {
                check(!o->p.moe.latent && !o->in[1], "lower: MoE %s: a latent or a second input needs gate-free experts", o->label);
                check(!o->p.moe.shared_hidden || (o->p.moe.score == SCORE_SOFTMAX && !o->p.moe.gate_cap && !(o->p.moe.shared_hidden % 8)
                                                  && o->in[0] != o->out[0]),
                      "lower: shared expert %s needs plain softmax MoE, BF16-aligned width and separate output", o->label);
            }
            check(!gate_free(o) || (!(o->p.moe.latent % QUANT_GROUP) && !(o->p.moe.shared_hidden % 4) && o->p.moe.clamp > 0),
                  "lower: MoE %s: gate-free experts need a whole-group latent, whole-tile shared width and a clamp", o->label);
            if (o->tech == TECH_DELTANET) {
                const struct delta_p *d = &o->p.delta;
                const size_t v = (size_t)d->v_heads * d->value_width, channels = delta_channels(d), ring = d->taps > 1 ? d->taps - 1 : 1;
                check(d->qk_heads && d->v_heads && d->taps && d->v_heads % d->qk_heads == 0
                          && d->key_width && !(d->key_width % 32) && d->value_width && !(d->value_width % 32)
                          && d->value_width <= UINT_MAX - d->key_width && channels <= UINT_MAX && isfinite(d->eps) && d->eps > 0,
                      "lower: DeltaNet %s: the tiled state requires key and value widths divisible by 32", o->label);
                check(ring <= SIZE_MAX / 4 / channels && d->key_width <= (SIZE_MAX / 4 - ring * channels) / v,
                      "lower: DeltaNet %s: state byte count overflows", o->label);
                ++mixers;
            }
            if (o->tech != TECH_ATTENTION) continue;
            const struct attention_p *a = &o->p.attention;
            ++mixers;
            if (a->rope != ROPE_NONE) {
                const unsigned rotary = rotary_dimensions(a);
                check(a->rope == ROPE_PLAIN && !a->yarn_original && !a->window && a->inputs == 1 && c->context
                          && !a->taps && !a->d_rel && !a->qk_clip && !a->relative_clip && !a->log_floor && !a->value_norm
                          && isfinite(a->theta) && a->theta > 0 && rotary && !(rotary % 2) && rotary <= a->head_dim,
                      "lower: attention %s: the general driver requires fixed plain RoPE on a positional state", o->label);
            }
            check(!a->q_gate_packed || (a->rope != ROPE_NONE && a->heads && a->head_dim && a->heads <= UINT_MAX / 2 / a->head_dim),
                  "lower: attention %s: packed query/gate requires positional RoPE and a valid row count", o->label);
            check(!a->window || !window || a->window == window, "lower: attention windows of two sizes");
            if (a->window) window = a->window;
        }
        check(mixers <= 1, "lower: block %s: more than one stateful mixer per application", c->blocks[b].name);
    }
}

void lower_general_check(const struct composition *c)
{
    if (lower_general_kind(c)) check_general(c);
}

// put()'s sizes without writing: what a binding outside the matrix list and the experts adds to the payload, once.
static double fixed_op(const struct composition *c, const struct op *o, int layer, const struct binding ***seen, size_t *count)
{
    double bytes = 0;
    for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
        const struct binding *b = op_binding(c, o, layer, s);
        if (!b || !b->tensor) continue;
        bool known = false;
        for (size_t i = 0; i < *count && !known; ++i) known = (*seen)[i] == b;
        if (known || !general_source_binding(c, b, s)) continue;
        *seen = realloc(*seen, (*count + 1) * sizeof(**seen));
        check(*seen != NULL, "out of memory");
        (*seen)[(*count)++] = b;
        const struct tensor *t = b->tensor;
        const uint64_t row = t->rank > 1 ? tensor_elements(t) / t->shape[0] : 1;
        bytes += 3 + (product_slot(s) ? (double)t->bytes : 4.0 * (b->row0 ? row : tensor_elements(t)));
    }
    return bytes;
}

double general_fixed_bytes(const struct model *m)
{
    const struct composition *c = m->composition;
    const struct binding **seen = NULL;
    size_t count = 0;
    double bytes = (double)ple_bundle_bytes(m->ple);
    for (unsigned i = 0; i < c->prologue_count; ++i) bytes += fixed_op(c, c->prologue + i, -1, &seen, &count);
    for (unsigned i = 0; i < c->epilogue_count; ++i) bytes += fixed_op(c, c->epilogue + i, -1, &seen, &count);
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *k = c->blocks + c->run[a].block;
        for (unsigned i = 0; i < k->count; ++i) bytes += fixed_op(c, k->ops + i, (int)c->run[a].layer, &seen, &count);
    }
    free(seen);
    return bytes;
}

// Sign tables for the input widths of quantized matrices other than the width, the hidden and the query widths
// (runtime rotation_of looks them up in rotation_extra).
static void emit_rotations(FILE *out, const struct quantized_model *q, unsigned width, unsigned hidden, unsigned query)
{
    const struct composition *c = q->values.model->composition;
    unsigned seen[64], count = 0;
    for (size_t i = 0; i < c->matrix_count; ++i) {
        const struct tensor *t = c->matrices[i].binding->tensor;
        if (!q->bits[i] || !t || t->rank != 2) continue;
        const unsigned n = (unsigned)(t->shape[1] * (c->matrices[i].binding->source == SRC_MXFP4 ? 2 : 1));
        bool known = n == width || n == hidden || n == query;
        for (unsigned j = 0; j < count && !known; ++j) known = seen[j] == n;
        if (known) continue;
        check(count < sizeof(seen) / sizeof(*seen), "lower: too many matrix input widths");
        char upper[16], lower[16];
        snprintf(upper, sizeof(upper), "E%u", n), snprintf(lower, sizeof(lower), "e%u", n);
        signs(out, upper, lower, n);
        seen[count++] = n;
    }
    if (!count) return;
    fprintf(out, "#define MODEL_ROTATIONS %u\nstatic const struct { unsigned n, block; const signed char *signs; } rotation_extra[] = {", count);
    for (unsigned j = 0; j < count; ++j)
        fprintf(out, "%s{%u, MODEL_ROTATION_BLOCK_E%u, rotation_e%u}", j ? ", " : "", seen[j], seen[j], seen[j]);
    fputs("};\n", out);
}

static void emit_dspark(FILE *out, const struct model *m)
{
    struct dspark_checkpoint d;
    if (!dspark_config_open(&d, m->directory)) return;
    const struct composition *c = m->composition;
    const struct binding *head = bound(c, c->epilogue + c->epilogue_count - 1, -1, SLOT_UNEMBED_WEIGHT);
    if (head && head->tensor->dtype == DTYPE_BF16 && d.width == c->width && d.vocab == c->readout && d.padded_vocab == m->vocab
        && d.visit[d.taps - 1] == c->run_count && d.cap == c->logit_cap) {
        const char *name = head->tensor->name;
        check(strlen(name) == strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"),
              "lower: invalid DSpark readout binding name");
        fprintf(out, "#define MODEL_DSPARK 1\n#define MODEL_DSPARK_HEAD \"%s\"\n#define MODEL_DSPARK_TAPS %u\n"
                     "#define MODEL_DSPARK_PADDED %u\n#define MODEL_DSPARK_CAP %.9ef\n"
                     "#define MODEL_DSPARK_CONTEXT %u\n#define MODEL_DSPARK_BLOCK %u\n"
                     "static const unsigned model_dspark_visits[MODEL_DSPARK_TAPS] = {",
                name, d.taps, d.padded_vocab, d.cap, d.context, d.block);
        for (unsigned tap = 0; tap < d.taps; ++tap) fprintf(out, "%s%u", tap ? ", " : "", d.visit[tap]);
        fputs("};\n", out);
    }
    dspark_checkpoint_close(&d);
}

static void emit_block_program(FILE *f, const struct composition *c, const struct block *k, const uint8_t *calls,
                               const struct row_step *steps, unsigned slots)
{
    char name[96];
    c_name(name, sizeof(name), k->name, NULL);
    fprintf(f, "static const struct block_op program_%s[] = {\n", name);
    unsigned plan = 0;
    size_t ring = 0;
    for (unsigned i = 0; i < k->count; i += calls[i]) {
        const struct op *o = k->ops + i;
        const bool triplet = calls[i] == 3;
        const char *code = NULL;
        unsigned arg = 0;
        float eps = 0;
        switch (o->tech) {
        case TECH_READ: code = "READ"; arg = o->p.read.queries; break;
        case TECH_NORM: code = "NORM"; eps = o->p.norm.eps; break;
        case TECH_CONV: code = "CONV"; arg = o->p.conv.taps; break;
        case TECH_MESSAGE: code = triplet ? "TRIPLET" : "MESSAGE"; arg = o->p.message.rank; eps = o->p.message.eps; break;
        case TECH_ATTENTION: code = "ATTENTION"; break;
        case TECH_WRITE: code = "WRITE"; arg = c->residual.block; break;
        case TECH_MOE: code = "MOE"; break;
        default: check(false, "unsupported block instruction: %s", tech_name(o->tech));
        }
        unsigned in[3], out[3];
        for (unsigned j = 0; j < 3; ++j) {
            in[j] = triplet ? o[j].in[0] : o->in[j];
            out[j] = triplet ? o[j].out[0] : o->out[j];
            if (o->tech == TECH_ATTENTION && o->p.attention.inputs == 1) in[j] = o->in[0];
        }
        fprintf(f, "    {.code=BC_%s,.in={%u,%u,%u},.out={%u,%u,%u},.arg=%u,.eps=%.9ef,.ring=%zu,.plan=%u",
                code, in[0], in[1], in[2], out[0], out[1], out[2], arg, eps, ring, plan);
        if (slots) {
            const struct row_step *step = steps + i;
            fprintf(f, ",.slot={%u,%u,%u}", step->slot[out[0]], step->slot[out[1]], step->slot[out[2]]);
            if (!i) fprintf(f, ",.scratch=%u", slots);
        }
        if (o->tech == TECH_WRITE) fprintf(f, ",.partial=%u", (unsigned)o->p.write.partial);
        else {
            fputs(",.field={", f);
            for (unsigned j = 0; j < calls[i]; ++j) {
                char field[96];
                snprintf(field, sizeof(field), "o%u_%s", i + j, o[j].label);
                c_name(field, sizeof(field), field, NULL);
                fprintf(f, "%soffsetof(struct block_%s,%s)", j ? "," : "", name, field);
            }
            fputs("}", f);
        }
        if (o->tech == TECH_ATTENTION || o->tech == TECH_MOE) {
            char constant[96];
            snprintf(constant, sizeof(constant), "%s_o%u", k->name, i);
            c_name(constant, sizeof(constant), constant, NULL);
            fprintf(f, ",.params=&%s", constant);
        }
        fputs("},\n", f);
        ring += ring_channels(o);
        plan += general_plan_entries(o);
    }
    fputs("};\n", f);
}

// The op from which a block's last visit needs only the rows that are read (last_rows): a carry read past its last op
// with a state, before a feed-forward op. -1: none. live: the row buffers of earlier ops that it still reads (bits).
// ponytail: carries of streams only. A block residual's sources have no row offset, and Inkling's block ends in a
// convolution, whose state needs the MoE's rows.
static int last_visit_tail(const struct composition *c, const struct block *k, bool *moe, unsigned *live)
{
    const enum tech read = c->residual.kind == RESIDUAL_HYPER ? TECH_HYPER_READ : TECH_STREAM_READ;
    if (c->residual.kind != RESIDUAL_HYPER && c->residual.kind != RESIDUAL_STREAMS) return -1;
    unsigned at = 0, made = 1;
    for (unsigned i = 0; i < k->count; ++i) {
        const enum tech t = k->ops[i].tech;
        if (t == TECH_ATTENTION || t == TECH_DELTANET || t == TECH_CONV || t == TECH_NGRAM) at = i + 1;
    }
    while (at < k->count && k->ops[at].tech != read) ++at;
    bool feed = *moe = false;
    *live = 0;
    for (unsigned i = at; i < k->count; ++i) {
        const struct op *o = k->ops + i;
        for (unsigned j = 0; j < 3; ++j) *live |= 1u << o->in[j] & ~made;
        for (unsigned j = 0; j < 3; ++j) made |= 1u << o->out[j];
        *moe |= o->tech == TECH_MOE, feed |= o->tech == TECH_MOE || o->tech == TECH_FFN;
    }
    return feed && (!*live || read == TECH_STREAM_READ) ? (int)at : -1;
}

static void emit_block(FILE *f, const struct composition *c, const struct block *k, const char *norm,
                       const uint8_t *calls, const struct row_step *steps, unsigned slots, unsigned baseline)
{
    char name[96], field[96];
    const bool hyper = c->residual.kind == RESIDUAL_HYPER;
    c_name(name, sizeof(name), k->name, NULL);
    fprintf(f, "\nstatic void %sblock_%s(struct carry *s, const struct run_entry *r, struct compiled_model *model, unsigned T,\n"
               "                     unsigned position)\n{\n    const struct block_%s *w = blocks_%s + r->row;\n",
            slots ? "planned_" : "", name, name, name);
    if (hyper) {
        enum hyper_buffer buffers[BUFFERS] = {0};
        hyper_buffer_kinds(c, k, buffers);
        unsigned rows = 0, injects = 0;
        for (unsigned i = 1; i < BUFFERS; ++i) {
            rows += buffers[i] == HYPER_ROW;
            injects += buffers[i] == HYPER_INJECTION;
        }
        fprintf(f, "    row_t *b[%d] = {0};\n    float *inject[%d] = {0};\n"
                   "    float *storage = hyper_rows_storage(%u, %u, T);\n    (void)position;\n",
                BUFFERS, BUFFERS, rows, injects);
        unsigned row = 0, injection = 0;
        for (unsigned i = 1; i < BUFFERS; ++i) {
            if (buffers[i] == HYPER_ROW)
                fprintf(f, "    b[%u] = (row_t *)storage + (size_t)%u * T;\n", i, row++);
            else if (buffers[i] == HYPER_INJECTION)
                fprintf(f, "    inject[%u] = storage + ((size_t)%u * MODEL_WIDTH + (size_t)%u * MODEL_HYPER_STREAMS) * T;\n",
                        i, rows, injection++);
        }
    } else fprintf(f, "    row_t *b[%d] = {s->h};\n", BUFFERS);
    fputs("    float *conv = conv_state + r->conv * CONV_RING;\n    (void)conv, (void)model, (void)position;\n", f);
    if (slots)
        fprintf(f, "    // Compiler-assigned row slots for this visit (%u before reuse, excluding kernel-private scratch).\n"
                   "    row_t *scratch[%u];\n"
                   "    for (unsigned j = 0; j < %u; ++j) scratch[j] = take();\n", baseline, slots, slots);
    unsigned plan_in = 0;
    size_t ring = 0;
    bool moe;
    unsigned live;
    const int tail = c->blocks[c->run[c->run_count - 1].block].name == k->name ? last_visit_tail(c, k, &moe, &live) : -1;
    for (unsigned i = 0; i < k->count; i += calls[i]) {
        if ((int)i == tail) {
            fprintf(f, "    if (last_visit.here && last_visit.rows < T) {  // every state is written\n"
                       "        if (!last_visit.rows) %s;\n"
                       "        last_visit.cut = T - last_visit.rows, T = last_visit.rows;\n"
                       "        s->%s += (size_t)last_visit.cut * %u * MODEL_WIDTH;\n",
                    hyper ? "return" : "goto done", hyper ? "hyper" : "streams", c->residual.streams);
            for (unsigned j = 1; j < BUFFERS; ++j)
                if (live >> j & 1) fprintf(f, "        memmove(b[%u], b[%u] + last_visit.cut, T * sizeof(row_t));\n", j, j);
            fputs("    }\n", f);
        }
        const struct op *o = k->ops + i;
        const struct row_step *step = slots ? steps + i : NULL;
        const bool triplet = calls[i] == 3;
        snprintf(field, sizeof(field), "o%u_%s", i, o->label), c_name(field, sizeof(field), field, NULL);
        char constant[96];
        snprintf(constant, sizeof(constant), "%s_o%u", k->name, i), c_name(constant, sizeof(constant), constant, NULL);
        if (!hyper) emit_block_rows(f, o, calls[i], step);
        switch (o->tech) {
        case TECH_NGRAM:
            fprintf(f, "#if MODEL_PLE_FORMAT\n    ple_inject(&%s, &w->%s, r->layer, s->ids, T, position, s->hyper);\n#endif\n",
                    constant, field);
            break;
        case TECH_HYPER_READ:
            fprintf(f, "    hyper_read_rows(&%s, &w->%s, s->hyper, 0, T, b[%u], inject[%u]);\n",
                    constant, field, o->out[0], o->out[1]);
            break;
        case TECH_HYPER_WRITE:
            fprintf(f, "    hyper_write(&%s, s->hyper, b[%u][0], inject[%u], T);\n", constant, o->in[0], o->in[1]);
            break;
        case TECH_STREAM_READ:
            fprintf(f, "    stream_read(&%s, &w->%s, s->streams, 0, T, b[%u]);\n", constant, field, o->out[0]);
            break;
        case TECH_STREAM_WRITE:
            fprintf(f, "    stream_write(&%s, &w->%s, s->streams, b[%u], T);\n", constant, field, o->in[0]);
            break;
        case TECH_FFN:
            fprintf(f, "    ffn_op(&%s, &w->%s, b[%u], T, b[%u], r->plan + %u);\n", constant, field, o->in[0], o->out[0], plan_in);
            break;
        case TECH_READ:
            fprintf(f, "    residual_read(s, b[%u], w->%s, %u, 0, T, (row_t *const[]){b[%u], b[%u], b[%u]});  // %s\n", o->in[0],
                    field, o->p.read.queries, o->out[0], o->out[1], o->out[2], o->label);
            break;
        case TECH_NORM:
            fprintf(f, "    %s(b[%u], w->%s, %.9ef, T, b[%u]);\n", norm, o->in[0], field, o->p.norm.eps, o->out[0]);
            break;
        case TECH_MESSAGE:
            if (triplet) {
                char fields[3][96];
                for (unsigned j = 0; j < 3; ++j) {
                    snprintf(field, sizeof(field), "o%u_%s", i + j, o[j].label);
                    c_name(fields[j], sizeof(fields[j]), field, NULL);
                }
                fprintf(f, "    message_gate_triplet(s, (const struct message_w *const[]){&w->%s, &w->%s, &w->%s}, %u, %.9ef,\n"
                           "                         (row_t *const[]){b[%u], b[%u], b[%u]}, T, (row_t *const[]){b[%u], b[%u], b[%u]});\n",
                        fields[0], fields[1], fields[2], o->p.message.rank, o->p.message.eps,
                        o[0].in[0], o[1].in[0], o[2].in[0], o[0].out[0], o[1].out[0], o[2].out[0]);
            } else
                fprintf(f, "    message_gate(s, &w->%s, %u, %.9ef, b[%u], T, b[%u]);\n", field, o->p.message.rank, o->p.message.eps,
                        o->in[0], o->out[0]);
            break;
        case TECH_CONV:  // in place: into a new buffer that takes the id
            if (o->in[0] == o->out[0]) {
                if (step) {
                    const unsigned out = step->slot[o->out[0]] - 1;
                    fprintf(f, "    conv_rows(b[%u], conv + %zu * CONV_RING, w->%s, %u, T, position, scratch[%u]);\n"
                               "    b[%u] = scratch[%u];\n", o->in[0], ring, field, o->p.conv.taps, out, o->out[0], out);
                } else fprintf(f, "    {\n        row_t *y = take();\n        conv_rows(b[%u], conv + %zu * CONV_RING, w->%s, %u, T, position, y);\n"
                           "        give(b[%u]), b[%u] = y;\n    }\n", o->in[0], ring, field, o->p.conv.taps, o->in[0], o->in[0]);
            } else fprintf(f, "    conv_rows(b[%u], conv + %zu * CONV_RING, w->%s, %u, T, position, b[%u]);\n", o->in[0], ring, field,
                         o->p.conv.taps, o->out[0]);
            break;
        case TECH_ATTENTION: {
            const bool three = o->p.attention.inputs == 3;
            const bool indexed = o->p.attention.index_heads != 0;
            const size_t C = (size_t)o->p.attention.kv_heads * o->p.attention.head_dim;
            if (o->p.attention.taps)
                fprintf(f, "    attention_block(&%s, &w->%s, model, r->state, conv + %zu * CONV_RING, conv + %zu * CONV_RING, ",
                        constant, field, ring, ring + C);
            else if (indexed)
                fprintf(f, "    attention_block_indexed(&%s, &w->%s, &w->%s_index, model, r->state, NULL, NULL, ",
                        constant, field, field);
            else fprintf(f, "    attention_block(&%s, &w->%s, model, r->state, NULL, NULL, ", constant, field);
            fprintf(f, "b[%u], b[%u], b[%u], T, position, b[%u], r->plan + %u);\n", o->in[0], o->in[three], o->in[2 * three],
                    o->out[0], plan_in);
            break;
        }
        case TECH_DELTANET:
            fprintf(f, "    delta_block(&%s, &w->%s, r->state, b[%u], T, position, b[%u], r->plan + %u);\n",
                    constant, field, o->in[0], o->out[0], plan_in);
            break;
        case TECH_WRITE:
            fprintf(f, "    residual_write(s, b, %u, %u, %u, %s, r->layer %% %u == 0, T);\n", o->in[0], o->in[1], o->out[0],
                    o->p.write.partial ? "true" : "false", c->residual.block);
            break;
        case TECH_MOE:
            if (gate_free(o))
                fprintf(f, "    moe_latent(&%s, &w->%s, &w->%s_latent, r->next, r->next_layer, r->layer, b[%u], b[%u], T, b[%u], "
                           "moe_hidden, moe_up, r->plan + %u);\n",
                        constant, field, field, o->in[0], o->in[1] ? o->in[1] : o->in[0], o->out[0], plan_in);
            else emit_moe_visit(f, constant, field, o->in[0], o->out[0], plan_in, o->p.moe.shared_hidden != 0);
            break;
        default: break;
        }
        ring += ring_channels(o), plan_in += general_plan_entries(o);
    }
    if (!hyper) {
        if (tail >= 0) fputs("done:\n", f);
        fputs("    s->h = b[0];\n", f);
        if (slots)
            fprintf(f, "    for (unsigned j = 0; j < %u; ++j) give(scratch[j]);\n", slots);
        else fprintf(f, "    for (int i = 1; i < %d; ++i) give(b[i]);\n", BUFFERS);
    }
    fputs("}\n", f);
}

static void check_ple(const struct model *m)
{
    const struct composition *c = m->composition;
    const struct ple_manifest *manifest = m->ple;
    if (!manifest) {
        for (unsigned l = 0; c->ngram_layer && l < c->layers; ++l)
            check(!c->ngram_layer[l], "lower: layer %u is missing its PLE table", l);
        return;
    }
    check(c->ngram_layer && c->residual.kind == RESIDUAL_HYPER && c->residual.streams && c->width % 4 == 0,
          "lower: PLE requires a compatible hyper carry");
    const unsigned heads = (manifest->order - 1) * manifest->heads_per;
    const size_t embed = (size_t)heads * (manifest->row_bytes / sizeof(uint16_t));
    unsigned layers = 0;
    bool *seen = calloc(c->layers, sizeof(*seen));
    check(seen, "out of memory");
    for (unsigned a = 0; a < c->run_count; ++a) {
        const unsigned layer = c->run[a].layer;
        if (!c->ngram_layer[layer]) continue;
        check(!seen[layer], "lower: PLE layer %u cannot be visited twice at one position", layer);
        seen[layer] = true, ++layers;
        const struct block *k = c->blocks + c->run[a].block;
        unsigned active = 0;
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            if (o->tech != TECH_NGRAM) continue;
            const struct ngram_injection_p *p = &o->p.ngram;
            const uint64_t ring = 1 + (uint64_t)(p->taps - 1) * p->dilation;
            const size_t carry = (size_t)c->width * c->residual.streams;
            check(p->taps && p->dilation && p->embed == embed && embed % 8 == 0 && isfinite(p->eps) && p->eps > 0 &&
                  ring <= UINT_MAX && ring <= SIZE_MAX / sizeof(float) / carry,
                  "lower: unsupported PLE geometry in %s", o->label);
            ++active;
        }
        check(active == 1, "lower: layer %u needs a single PLE injection", layer);
    }
    check(layers == manifest->layer_count, "lower: selected layers must contain the PLE table layout");
    free(seen);
}

static void emit_ple(FILE *out, const struct model *m, const char *weights_path, struct file_hash **ple_hash,
                     const struct ple_bundle *published)
{
    struct ple_bundle bundle;
    if (published) bundle = *published;
    else {
        char *path = checked_malloc(strlen(weights_path) + sizeof(".ple"));
        sprintf(path, "%s.ple", weights_path);
        bundle = export_ple_bundle(m, path, ple_hash);
        free(path);
    }
    fprintf(out, "#define MODEL_PLE_FORMAT %u\n#define MODEL_PLE_LAYERS %u\n#define MODEL_PLE_ROW_BYTES %u\n"
                 "#define MODEL_PLE_PAYLOAD_BYTES %llu\n#define MODEL_PLE_FILE_BYTES %zu\n#define MODEL_PLE_INDEX_SHA256 \"",
            bundle.format, bundle.layer_count, bundle.row_bytes, (unsigned long long)bundle.payload, bundle.bytes);
    for (unsigned i = 0; i < sizeof(bundle.digest); ++i) fprintf(out, "%02x", bundle.digest[i]);
    fputs("\"\nstatic const struct ple_layer_desc model_ple_layers[] = {\n", out);
    for (unsigned l = 0; l < bundle.layer_count; ++l) {
        const struct ple_bundle_layer *layer = bundle.layers + l;
        struct ngram_hash_p hash;
        load_mapped_ple_hash(m, layer->layer, &hash);
        fprintf(out, "    {%u, %lluULL, %lluULL, {%u, %u, %u, {", layer->layer, (unsigned long long)layer->offset,
                (unsigned long long)layer->rows, hash.order, hash.heads_per, hash.eos);
        for (unsigned j = 0; j < hash.order; ++j) fprintf(out, "%s%lluULL", j ? ", " : "", (unsigned long long)hash.multiplier[j]);
        const unsigned heads = (hash.order - 1) * hash.heads_per;
        fputs("}, {", out);
        for (unsigned j = 0; j < heads; ++j) fprintf(out, "%s%lluULL", j ? ", " : "", (unsigned long long)hash.size[j]);
        fputs("}, {", out);
        for (unsigned j = 0; j < heads; ++j) fprintf(out, "%s%lluULL", j ? ", " : "", (unsigned long long)hash.offset[j]);
        fputs("}}},\n", out);
    }
    fputs("};\n", out);
    if (!published) free(bundle.layers);
}

size_t lower_general(const struct quantized_model *q, const char *schedule_path, const char *weights_path,
                     const struct readout_order *words, bool reuse, struct file_hash **ple_hash, const struct ple_bundle *published)
{
    const struct model *m = q->values.model;
    const struct composition *c = m->composition;
    const bool hyper = c->residual.kind == RESIDUAL_HYPER, streams = c->residual.kind == RESIDUAL_STREAMS;
    check_general(c);
    check_ple(m);
    if (hyper) reuse = false;  // the width-only row planner does not model the injection buffers
    check(m->stop_count, "lower: no end-of-sequence token in the model's configuration");
    // The shapes: one query shape for every attention, KV heads dividing the largest (stored repeated up to it).
    unsigned heads = 0, head = 0, kv_heads = 0, relative = 1, dynamic = 1, window = 0, taps = 0, hidden = 0, rank = 0;
    const struct attention_p *rope = NULL;
    bool indexed = false, weighted_index = false;
    unsigned delta_dk = 0, delta_dv = 0;
    size_t delta_workspace = 0;
    unsigned hyper_rank = hyper ? c->epilogue[0].p.hyper.rank : 0, shared_hidden = 0, ffn_hidden = 0;
    bool latent_moe = false;
    for (unsigned b = 0; b < c->block_count; ++b)
        for (unsigned i = 0; block_runs(c, b) && i < c->blocks[b].count; ++i) {
            const struct op *o = c->blocks[b].ops + i;
            if (o->tech == TECH_CONV) taps = o->p.conv.taps > taps ? o->p.conv.taps : taps;
            if (o->tech == TECH_MOE) {
                hidden = (o->p.moe.hidden + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP;
                unsigned *shared = gate_free(o) ? &ffn_hidden : &shared_hidden;  // gate-free: ffn_op runs it
                if (o->p.moe.shared_hidden > *shared) *shared = o->p.moe.shared_hidden;
                latent_moe |= gate_free(o);
            }
            if (o->tech == TECH_MESSAGE) rank = o->p.message.rank;
            if (o->tech == TECH_FFN && o->p.ffn.hidden > ffn_hidden) ffn_hidden = o->p.ffn.hidden;
            if (o->tech == TECH_HYPER_READ && o->p.hyper.rank > hyper_rank) hyper_rank = o->p.hyper.rank;
            if (o->tech == TECH_DELTANET) {
                const struct delta_p *d = &o->p.delta;
                const size_t rows = delta_row_floats(d);
                if (rows > delta_workspace) delta_workspace = rows;
                if (d->key_width > delta_dk) delta_dk = d->key_width;
                if (d->value_width > delta_dv) delta_dv = d->value_width;
            }
            if (o->tech != TECH_ATTENTION) continue;
            const struct attention_p *a = &o->p.attention;
            indexed |= a->index_heads != 0;
            weighted_index |= a->index_heads && a->index_layer_norm;
            check(!heads || (a->heads == heads && a->head_dim == head), "lower: attentions of two query shapes");
            if (a->rope != ROPE_NONE) {
                check(!rope || (a->theta == rope->theta && rotary_dimensions(a) == rotary_dimensions(rope)),
                      "lower: general attentions must share fixed RoPE frequencies");
                rope = a;
            }
            heads = a->heads, head = a->head_dim, window = a->window ? a->window : window;
            kv_heads = a->kv_heads > kv_heads ? a->kv_heads : kv_heads;
            relative = a->heads * a->d_rel > relative ? a->heads * a->d_rel : relative;
            dynamic = a->kv_heads * a->taps > dynamic ? a->kv_heads * a->taps : dynamic;
            taps = a->taps > taps ? a->taps : taps;
        }
    if (!hidden) hidden = ffn_hidden;
    check(hidden, "lower: the general driver needs a MoE or FFN op");
    if (!heads) heads = kv_heads = 1, head = 64;  // no attention: a minimal KV shape the runtime keeps unused
    check(head % 64 == 0 || (head < 64 && head % 16 == 0), "lower: a head of %u dimensions (64k, or 16, 32, 48)", head);
    check(rank % 8 == 0, "lower: message gate rank %u (a multiple of 8)", rank);
    for (unsigned b = 0; b < c->block_count; ++b)
        for (unsigned i = 0; i < c->blocks[b].count; ++i)
            if (c->blocks[b].ops[i].tech == TECH_ATTENTION)
                check(kv_heads % c->blocks[b].ops[i].p.attention.kv_heads == 0 && heads % kv_heads == 0, "lower: KV heads that do not divide");

    // Bindings depend on the block and its stored layer. KV, loop control and prefetch positions belong to each visit.
    unsigned *binding_row = checked_malloc(c->run_count * sizeof(*binding_row));
    bool *first_visit = checked_malloc(c->run_count * sizeof(*first_visit));
    unsigned *row_count = calloc(c->block_count, sizeof(*row_count));
    unsigned *layer_row = checked_malloc(c->layers * sizeof(*layer_row));
    check(row_count, "out of memory");
    for (unsigned b = 0; b < c->block_count; ++b) {
        for (unsigned l = 0; l < c->layers; ++l) layer_row[l] = UINT_MAX;
        for (unsigned a = 0; a < c->run_count; ++a) {
            if (c->run[a].block != b) continue;
            const unsigned l = c->run[a].layer;
            first_visit[a] = layer_row[l] == UINT_MAX;
            if (first_visit[a]) layer_row[l] = row_count[b]++;
            binding_row[a] = layer_row[l];
        }
    }
    free(layer_row);

    // The payload: model-level bindings, then each stored layer's (every block it runs in).
    struct payload p = {fopen(weights_path, "wb"), 0};
    check(p.file, "lower: cannot write %s", weights_path);
    places = 0, place = NULL;
    for (unsigned i = 0; i < c->prologue_count; ++i) put_op(&p, q, c, c->prologue + i, -1, words);
    for (unsigned i = 0; i < c->epilogue_count; ++i) put_op(&p, q, c, c->epilogue + i, -1, words);
    for (unsigned l = 0; l < c->layers; ++l) {
        for (unsigned a = 0; a < c->run_count; ++a) {
            if (c->run[a].layer != l || !first_visit[a]) continue;
            const struct block *k = c->blocks + c->run[a].block;
            for (unsigned i = 0; i < k->count; ++i) put_op(&p, q, c, k->ops + i, (int)l, words);
        }
        model_drop_pages(m);
    }
    check(fclose(p.file) == 0, "lower: cannot write %s", weights_path);

    // State classes per application: its attention's positional or ring state, its convolution rings.
    unsigned positional = 0, rings = 0, recurrent = 0, *state = checked_malloc(c->run_count * sizeof(unsigned));
    size_t conv = 0, *conv_at = checked_malloc(c->run_count * sizeof(size_t));
    unsigned plan = 1, *plan_at = checked_malloc(c->run_count * sizeof(unsigned));
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *k = c->blocks + c->run[a].block;
        state[a] = 0, conv_at[a] = conv, plan_at[a] = plan - 1;
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            if (has_state(o)) state[a] = o->p.attention.window ? rings++ : positional++;
            if (o->tech == TECH_DELTANET) state[a] = recurrent++;
            conv += ring_channels(o), plan += general_plan_entries(o);
        }
    }
    const unsigned slots = window ? (window + RING_MARGIN + 15) / 16 * 16 : 0;
    const unsigned conv_slots = taps ? (taps - 1 + CONV_RESTART + 15) / 16 * 16 : LEGACY_CONV_RING;
    unsigned margin = slots ? slots - window : UINT_MAX, prefix_margin = margin;
    if (taps) {
        const unsigned prior = taps - 1;
        const unsigned legacy = prior < LEGACY_CONV_RING ? LEGACY_CONV_RING - prior : 0;
        if (conv_slots - prior < margin) margin = conv_slots - prior;
        if (legacy < prefix_margin) prefix_margin = legacy;
    }
    if (recurrent || m->ple) margin = prefix_margin = 0;

    FILE *out = fopen(schedule_path, "w");
    check(out, "lower: cannot write %s", schedule_path);
    const char *setting = getenv("MODELC_BLOCK_PROGRAM");
    const bool program = setting && !strcmp(setting, "1");
    check(!program || (!recurrent && !hyper && !shared_hidden && !latent_moe),
          "lower: MODELC_BLOCK_PROGRAM does not support DeltaNet, hyper carry, shared or gate-free experts");
    if (program) fprintf(out, "#define MODEL_HAS_BLOCK_PROGRAM 1\n#define PROGRAM_BUFFERS %u\n", BUFFERS);
    const struct driver_kernel_plan kernels = plan_driver_kernels(c->width, (size_t)heads * head, hidden, RMS_WEIGHTS_F32);
    if (kernels.q4.count) fputs("#define MODEL_EMITTED_Q4 1\n", out);
    unsigned context = indexed ? c->context : m->context && m->context < 32768 ? m->context : 32768;
    // KV capacity follows the emitted context limit.
    if (rope && c->context < context) context = c->context;
    const struct op *final_norm = hyper || streams ? NULL : c->epilogue + c->epilogue_count - 2;
    const float norm_eps = hyper ? c->epilogue[0].p.hyper.eps : streams ? c->epilogue[0].p.stream.eps : final_norm->p.norm.eps;
    fprintf(out, "#define MODEL_WIDTH %u\n#define MODEL_HIDDEN %u\n#define MODEL_HEADS %u\n#define MODEL_KV_HEADS %u\n"
                 "#define MODEL_HEAD_WIDTH %u\n#define MODEL_Q %u\n#define MODEL_KV %u\n#define MODEL_LAYERS %u\n"
                 "#define MODEL_VOCAB %u\n#define MODEL_CONTEXT %u\n#define MODEL_NORM_EPS %.9ef\n#define MODEL_ATTENTION_SCALE %.9ef\n"
                 "#define OPERAND_BYTES %zu\n",
            c->width, hidden, heads, kv_heads, head, heads * head, kv_heads * head, c->layers, c->readout, context,
            norm_eps, 1 / sqrt((double)head), p.position);
    fprintf(out, "#define MODEL_KV_LAYERS %u\n#define MODEL_POSITIONAL_KV_STATES %u\n#define MODEL_RING_STATES %u\n#define MODEL_RING_SLOTS %u\n"
                 "#define MODEL_CONV_RING_SLOTS %u\n#define MODEL_CONV_FLOATS %zu\n"
                 "#define MODEL_RELATIVE_MAX %u\n#define MODEL_DYNAMIC_MAX %u\n",
            positional ? positional : 1, positional, rings, slots, conv_slots, conv * conv_slots + 1, relative, dynamic);
    if (recurrent)
        fprintf(out, "#define MODEL_DELTANET_STATES %u\n#define MODEL_DELTANET_ROW_FLOATS %zu\n"
                     "#define MODEL_DELTANET_MAX_DK %u\n#define MODEL_DELTANET_MAX_DV %u\n",
                recurrent, delta_workspace, delta_dk, delta_dv);
    if (hyper)
        fprintf(out, "#define MODEL_HYPER_STREAMS %u\n#define MODEL_HYPER_RANK_MAX %u\n#define MODEL_HYPER_BUFFERS %u\n",
                c->residual.streams, hyper_rank, BUFFERS);
    else if (streams) fprintf(out, "#define MODEL_STREAMS %u\n", c->residual.streams);
    else emit_dspark(out, m);
    if (ffn_hidden) fprintf(out, "#define MODEL_FFN_HIDDEN %u\n", ffn_hidden);
    if (indexed) fputs("#define MODEL_QSA 1\n", out);
    if (weighted_index) fputs("#define MODEL_QSA_WEIGHTED 1\n", out);
    if (shared_hidden) fprintf(out, "#define MODEL_MOE_SHARED_HIDDEN %u\n", shared_hidden);
    if (latent_moe) fputs("#define MODEL_MOE_LATENT 1\n", out);
    if (m->ple) emit_ple(out, m, weights_path, ple_hash, published);
    if (margin != UINT_MAX) fprintf(out, "#define MODEL_RESTART_MARGIN %u\n", margin);
    if (prefix_margin < margin) fprintf(out, "#define MODEL_PREFIX_RESTART_MARGIN %u\n", prefix_margin);
    signs(out, "WIDTH", "width", c->width);
    signs(out, "HIDDEN", "hidden", hidden);
    if (heads * head != c->width && heads * head != hidden) signs(out, "Q", "q", heads * head);
    emit_rotations(out, q, c->width, hidden, heads * head);
    if (rope) {
        const unsigned pairs = rotary_dimensions(rope) / 2;
        fprintf(out, "#define MODEL_GENERAL_ROTARY_PAIRS %u\nstatic const float model_frequency[MODEL_HEAD_WIDTH / 2] = {", pairs);
        for (unsigned j = 0; j < pairs; ++j) fprintf(out, "%s%.9ef", j ? ", " : "", rope_frequency(rope, j));
        fputs("};\n", out);
    } else fputs("static const float model_frequency[MODEL_HEAD_WIDTH / 2] = {0};\n", out);
    fputs("static const unsigned model_stop_ids[] = {", out);
    for (unsigned i = 0; i < m->stop_count; ++i) fprintf(out, "%s%u", i ? ", " : "", m->stop_ids[i]);
    fputs("};\n", out);
    emit_readout(out, words, c->tied);
    const struct placed *head_at = placed_of(op_binding(c, c->epilogue + c->epilogue_count - 1, -1, SLOT_UNEMBED_WEIGHT));
    const struct placed *embed_at = placed_of(op_binding(c, c->prologue, -1, SLOT_EMBED_WEIGHT));
    check(head_at && head_at->bits && embed_at && embed_at->bits, "lower: the head and the embedding are quantized matrices");
    fprintf(out, "static const struct weight embedding = {%zu, %u}, head = {%zu, %u};\nstatic const size_t output_norm = SIZE_MAX;\n",
            embed_at->offset, embed_at->bits, head_at->offset, head_at->bits);
    if (hyper) {
        fputs("static const struct hyper_w final_merge = ", out);
        hyper_weights(out, c, c->epilogue, -1);
        fputs(";\n", out);
    }
    if (streams) {
        fputs("static const struct stream_read_w final_read = {", out), vector_of(out, c, c->epilogue, -1, SLOT_STREAM_READ_LOGIT);
        fputs(", ", out), vector_of(out, c, c->epilogue, -1, SLOT_STREAM_NORM), fputs("};\n", out);
    }

    // Per block kind its struct (field o<i>_<label> per op that reads weights) and one row per stored layer of that kind.
    char name[96], field[96];
    for (unsigned b = 0; b < c->block_count; ++b) {
        const struct block *k = c->blocks + b;
        const unsigned rows = row_count[b];
        if (!rows) continue;
        c_name(name, sizeof(name), k->name, NULL);
        fprintf(out, "struct block_%s {", name);
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            snprintf(field, sizeof(field), "o%u_%s", i, o->label), c_name(field, sizeof(field), field, NULL);
            if (o->tech == TECH_READ || o->tech == TECH_NORM || o->tech == TECH_CONV) fprintf(out, " size_t %s;", field);
            else if (o->tech == TECH_ATTENTION) {
                fprintf(out, " struct attention_w %s;", field);
                if (o->p.attention.index_heads) fprintf(out, " struct qsa_c %s_index;", field);
            }
            else if (o->tech == TECH_DELTANET) fprintf(out, " struct delta_w %s;", field);
            else if (o->tech == TECH_HYPER_READ) fprintf(out, " struct hyper_w %s;", field);
            else if (o->tech == TECH_STREAM_READ) fprintf(out, " struct stream_read_w %s;", field);
            else if (o->tech == TECH_STREAM_WRITE) fprintf(out, " struct stream_write_w %s;", field);
            else if (o->tech == TECH_FFN) fprintf(out, " struct ffn_w %s;", field);
            else if (o->tech == TECH_NGRAM) fprintf(out, " struct ple_w %s;", field);
            else if (o->tech == TECH_MESSAGE) fprintf(out, " struct message_w %s;", field);
            else if (o->tech == TECH_MOE) {
                fprintf(out, " struct moe_w %s;", field);
                if (gate_free(o)) fprintf(out, " struct latent_moe_w %s_latent;", field);
                else if (o->p.moe.shared_hidden) fprintf(out, " struct shared_moe_w %s_shared;", field);
            }
        }
        fprintf(out, " };\nstatic const struct block_%s blocks_%s[%u] = {\n", name, name, rows);
        for (unsigned a = 0; a < c->run_count; ++a) {
            if (c->run[a].block != b || !first_visit[a]) continue;
            const int l = c->run[a].layer;
            fputs("    {", out);
            const char *comma = "";
            for (unsigned i = 0; i < k->count; ++i) {
                const struct op *o = k->ops + i;
                if (o->tech == TECH_WRITE || o->tech == TECH_HYPER_WRITE) continue;
                fputs(comma, out), comma = ", ";
                switch (o->tech) {
                case TECH_READ: vector_of(out, c, o, l, SLOT_READ_QUERIES); break;
                case TECH_NORM: vector_of(out, c, o, l, SLOT_NORM_WEIGHT); break;
                case TECH_CONV: vector_of(out, c, o, l, SLOT_CONV_WEIGHT); break;
                case TECH_HYPER_READ: hyper_weights(out, c, o, l); break;
                case TECH_STREAM_READ: case TECH_STREAM_WRITE: {
                    const enum slot first = o->tech == TECH_STREAM_READ ? SLOT_STREAM_READ_LOGIT : SLOT_STREAM_WRITE_LOGIT;
                    for (enum slot j = first; j < first + 2; ++j) {
                        check(bound(c, o, l, j) && !placed_of(bound(c, o, l, j))->bits, "lower: %s: missing F32 vector", o->label);
                        fputs(j == first ? "{" : ", ", out), vector_of(out, c, o, l, j);
                    }
                    fputs("}", out);
                    break;
                }
                case TECH_FFN:
                    check(o->p.ffn.activation == ACT_RELU2_TANH ? !bound(c, o, l, SLOT_FFN_GATE) : placed_of(bound(c, o, l, SLOT_FFN_GATE))->bits,
                          "lower: FFN %s: expected a quantized gate exactly with SwiGLU", o->label);
                    for (enum slot j = SLOT_FFN_GATE; j <= SLOT_FFN_DOWN; ++j) {
                        check(j == SLOT_FFN_GATE || (bound(c, o, l, j) && placed_of(bound(c, o, l, j))->bits),
                              "lower: FFN %s: up and down must be quantized matrices", o->label);
                        fputs(j == SLOT_FFN_GATE ? "{" : ", ", out), weight_of(out, c, o, l, j);
                    }
                    fputs("}", out);
                    break;
                case TECH_NGRAM:
                    for (enum slot s = SLOT_NGRAM_KEY; s <= SLOT_NGRAM_CONV; ++s) {
                        const struct placed *w = placed_of(bound(c, o, l, s));
                        check(!w || !w->bits, "lower: PLE projections require the stored BF16 matrices");
                        fputs(s == SLOT_NGRAM_KEY ? "{" : ", ", out);
                        vector_of(out, c, o, l, s);
                    }
                    fputs("}", out);
                    break;
                case TECH_MESSAGE: {
                    static const enum slot s[] = {SLOT_MESSAGE_DOWN, SLOT_MESSAGE_FORGET, SLOT_MESSAGE_GAIN, SLOT_MESSAGE_QUERY};
                    for (int j = 0; j < 4; ++j) fputs(j ? ", " : "{", out), vector_of(out, c, o, l, s[j]);
                    fputs("}", out);
                    break;
                }
                case TECH_MOE: {
                    fputs("{", out), vector_of(out, c, o, l, SLOT_ROUTER), fputs(", ", out), vector_of(out, c, o, l, SLOT_ROUTER_BIAS);
                    fputs("}", out);
                    if (gate_free(o)) {  // latent_moe_w: down, up, norm, then the shared expert's ffn_w {gate, up, down}
                        const bool latent = o->p.moe.latent != 0, shared = o->p.moe.shared_hidden != 0;
                        static const enum slot matrices[] = {SLOT_LATENT_DOWN, SLOT_LATENT_UP, SLOT_SHARED_UP, SLOT_SHARED_DOWN};
                        for (unsigned j = 0; j < 4; ++j) {
                            const struct placed *w = placed_of(bound(c, o, l, matrices[j]));
                            check((j < 2 ? latent : shared) ? w && w->bits : !w, "lower: MoE %s: %s must be a quantized matrix "
                                  "exactly when the op has it", o->label, slot_label(matrices[j]));
                        }
                        check(!bound(c, o, l, SLOT_SHARED_GATE) && !bound(c, o, l, SLOT_SHARED_EXPERT_GATE),
                              "lower: MoE %s: a gate-free shared expert has no gate", o->label);
                        fputs(", {", out), weight_of(out, c, o, l, SLOT_LATENT_DOWN), fputs(", ", out);
                        weight_of(out, c, o, l, SLOT_LATENT_UP), fputs(", ", out), vector_of(out, c, o, l, SLOT_LATENT_NORM);
                        fputs(", {{0, 0}, ", out), weight_of(out, c, o, l, SLOT_SHARED_UP), fputs(", ", out);
                        weight_of(out, c, o, l, SLOT_SHARED_DOWN), fputs("}}", out);
                        break;
                    }
                    static const enum slot shared_slots[] = {SLOT_SHARED_GATE, SLOT_SHARED_UP, SLOT_SHARED_DOWN, SLOT_SHARED_EXPERT_GATE};
                    const bool shared = o->p.moe.shared_hidden != 0;
                    for (unsigned j = 0; j < sizeof(shared_slots) / sizeof(*shared_slots); ++j) {
                        const struct placed *w = placed_of(bound(c, o, l, shared_slots[j]));
                        const bool optional = j == 3 && !o->p.moe.shared_gate_required;
                        check(shared ? (w ? !w->bits : optional) : !w, "lower: MoE %s: unexpected shared expert layout", o->label);
                        if (shared) fputs(j ? ", " : ", {", out), vector_of(out, c, o, l, shared_slots[j]);
                    }
                    if (shared) fputs("}", out);
                    break;
                }
                case TECH_DELTANET: {
                    // delta_w: qkv, z, a, b, out, the vectors, then q, k and v when split (qkv {0, 0}); a split op's
                    // convolutions are one vector placed as q's (put_delta_convs).
                    const bool split = bound(c, o, l, SLOT_DELTA_Q) != NULL;
                    const enum slot vectors[] = {split ? SLOT_DELTA_Q_CONV : SLOT_DELTA_CONV, SLOT_DELTA_A_LOG, SLOT_DELTA_DT_BIAS,
                                                 SLOT_DELTA_NORM};
                    static const enum slot weights[] = {SLOT_DELTA_QKV, SLOT_DELTA_Z, SLOT_DELTA_A, SLOT_DELTA_B, SLOT_DELTA_OUT,
                                                        SLOT_DELTA_Q, SLOT_DELTA_K, SLOT_DELTA_V};
                    fputs("{", out);
                    for (unsigned j = 0; j < sizeof(weights) / sizeof(*weights); ++j) {
                        for (unsigned k = 0; j == 5 && k < sizeof(vectors) / sizeof(*vectors); ++k)
                            fputs(", ", out), vector_of(out, c, o, l, vectors[k]);
                        if (j == 5 && !split) break;
                        const enum slot slot = weights[j];
                        if (j) fputs(", ", out);
                        if (split && slot == SLOT_DELTA_QKV) {
                            fputs("{0, 0}", out);
                            continue;
                        }
                        const struct binding *binding = bound(c, o, l, slot);
                        const struct placed *w = placed_of(binding);
                        check(w, "lower: DeltaNet %s: missing projection %s", o->label, slot_label(slot));
                        if (w->bits) {
                            const struct tensor *t = binding->tensor;
                            const unsigned tile = w->bits & QUANT_TABLE ? TABLE_PANEL : 4;
                            check(t->rank == 2 && t->shape[0] % tile == 0 && t->shape[1] % QUANT_GROUP == 0,
                                  "lower: DeltaNet %s: projection %s must have complete packed tiles and input groups", o->label, slot_label(slot));
                        }
                        weight_of(out, c, o, l, slot);
                    }
                    fputs("}", out);
                    break;
                }
                case TECH_ATTENTION: {
                    const struct attention_p *a = &o->p.attention;
                    const struct placed *query = placed_of(bound(c, o, l, SLOT_Q));
                    static const enum slot w[] = {SLOT_Q, SLOT_K, SLOT_V, SLOT_O};
                    static const enum slot v[] = {SLOT_SINK, SLOT_RELATIVE, SLOT_Q_SCALE, SLOT_RELATIVE_SCALE, SLOT_RELATIVE_PROJ,
                                                  SLOT_K_CONV, SLOT_V_CONV, SLOT_K_DYNAMIC, SLOT_V_DYNAMIC};
                    check(!bound(c, o, l, SLOT_Q_BIAS) && !bound(c, o, l, SLOT_K_BIAS) && !bound(c, o, l, SLOT_V_BIAS)
                              && !bound(c, o, l, SLOT_O_BIAS),
                          "lower: attention %s: biases are in the dense driver only yet", o->label);
                    check(a->rope != ROPE_NONE || (!bound(c, o, l, SLOT_Q_NORM) && !bound(c, o, l, SLOT_K_NORM)),
                          "lower: attention %s: q/k norms require the plain rotary path", o->label);
                    check(a->rope == ROPE_NONE || !bound(c, o, l, SLOT_SINK), "lower: attention %s: fixed RoPE with sinks", o->label);
                    check(!a->q_gate_packed || (!bound(c, o, l, SLOT_GATE) && query && query->bits),
                          "lower: attention %s: the packed query/gate must be one quantized matrix", o->label);
                    fputs("{", out);
                    for (int j = 0; j < 4; ++j) fputs(j ? ", " : "", out), weight_of(out, c, o, l, w[j]);
                    fputs(", SIZE_MAX, SIZE_MAX, SIZE_MAX, ", out);
                    vector_of(out, c, o, l, SLOT_Q_NORM);
                    fputs(", ", out), vector_of(out, c, o, l, SLOT_K_NORM), fputs(", ", out);
                    weight_of(out, c, o, l, SLOT_GATE);
                    for (int j = 0; j < 9; ++j) fputs(", ", out), vector_of(out, c, o, l, v[j]);
                    fputs("}", out);
                    if (a->index_heads) {  // qsa_c: weighted, the key's BF16 rows as qk and the quantized query
                        const bool weighted = a->index_layer_norm;
                        const struct placed *query = placed_of(bound(c, o, l, SLOT_QSA_Q));
                        static const enum slot bf16[] = {SLOT_QSA_K, SLOT_QSA_WEIGHTS};
                        static const enum slot f32[] = {SLOT_QSA_Q_NORM, SLOT_QSA_K_NORM, SLOT_QSA_Q_NORM_BIAS, SLOT_QSA_K_NORM_BIAS};
                        bool valid = weighted ? query && query->bits : !query;
                        for (unsigned j = 0; weighted && j < 2; ++j) valid &= placed_of(bound(c, o, l, bf16[j])) && !placed_of(bound(c, o, l, bf16[j]))->bits;
                        for (unsigned j = 0; weighted && j < 4; ++j) valid &= placed_of(bound(c, o, l, f32[j])) && !placed_of(bound(c, o, l, f32[j]))->bits;
                        check(valid, "lower: attention %s: a weighted index needs its quantized query, BF16 key and head weight "
                              "projections and its LayerNorms; a rotated one its packed BF16 q | k", o->label);
                        fprintf(out, ", {%u, %u, %u, %u, ", a->index_heads, a->index_dim, a->index_group, a->index_budget);
                        vector_of(out, c, o, l, weighted ? SLOT_QSA_K : SLOT_QSA_QK), fputs(", ", out);
                        vector_of(out, c, o, l, SLOT_QSA_Q_NORM), fputs(", ", out);
                        vector_of(out, c, o, l, SLOT_QSA_K_NORM), fputs(", ", out);
                        weight_of(out, c, o, l, SLOT_QSA_Q);
                        for (unsigned j = 2; j < 4; ++j) fputs(", ", out), vector_of(out, c, o, l, f32[j]);
                        fputs(", ", out), vector_of(out, c, o, l, SLOT_QSA_WEIGHTS);
                        fprintf(out, ", %.9ef}", weighted ? a->index_eps : 0);
                    }
                    break;
                }
                default: break;
                }
            }
            fputs("},\n", out);
        }
        fputs("};\n", out);
    }
    // The prefetch plan: per application its ops' matrix phases, then the readout.
    fprintf(out, "#define MODEL_PLAN %u\nstatic const struct ahead model_plan[MODEL_PLAN] = {\n", plan);
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *k = c->blocks + c->run[a].block;
        const int l = c->run[a].layer;
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            if (o->tech == TECH_MOE) fputs("    {0},\n", out);
            if (o->tech == TECH_DELTANET) {
                const struct delta_p *d = &o->p.delta;
                const unsigned V = d->v_heads * d->value_width, rows[] = {(unsigned)delta_channels(d), V, d->v_heads, d->v_heads};
                const unsigned K = d->qk_heads * d->key_width, U = d->updates > 1 ? d->updates : 1;
                static const enum slot split[] = {SLOT_DELTA_Q, SLOT_DELTA_K, SLOT_DELTA_V, SLOT_DELTA_Z};
                if (bound(c, o, l, SLOT_DELTA_Q))
                    delta_ahead(out, c, o, l, split, (const unsigned[]){K, U * K, U * V, V}, 4, c->width);
                else delta_ahead(out, c, o, l, delta_projection, rows, 4, c->width);
                delta_ahead(out, c, o, l, delta_projection + 4, &c->width, 1, V);
            }
            if (o->tech == TECH_FFN) {  // up (and gate), then down
                const unsigned F = o->p.ffn.hidden, gate = bound(c, o, l, SLOT_FFN_GATE) != NULL;
                fprintf(out, "    {%u, {%u, %u}, %u, {", 1 + gate, F, gate ? F : 0, c->width);
                weight_of(out, c, o, l, SLOT_FFN_UP);
                if (gate) fputs(", ", out), weight_of(out, c, o, l, SLOT_FFN_GATE);
                fprintf(out, "}, false},\n    {1, {%u}, %u, {", c->width, F);
                weight_of(out, c, o, l, SLOT_FFN_DOWN);
                fputs("}, false},\n", out);
            }
            if (o->tech != TECH_ATTENTION) continue;
            const unsigned Q = heads * head, C = o->p.attention.kv_heads * head, gate = bound(c, o, l, SLOT_GATE) != NULL;
            fprintf(out, "    {%u, {%u, %u}, %u, {", 1 + gate, o->p.attention.q_gate_packed ? 2 * Q : Q, gate ? Q : 0, c->width);
            weight_of(out, c, o, l, SLOT_Q);
            if (gate) fputs(", ", out), weight_of(out, c, o, l, SLOT_GATE);
            fprintf(out, "}, false},\n    {2, {%u, %u}, %u, {", C, C, c->width);
            weight_of(out, c, o, l, SLOT_K), fputs(", ", out), weight_of(out, c, o, l, SLOT_V);
            fprintf(out, "}, false},\n    {1, {%u}, %u, {", c->width, Q);
            weight_of(out, c, o, l, SLOT_O);
            fputs("}, false},\n", out);
        }
    }
    fprintf(out, "    {1, {%u}, %u, {{%zu, %u}}, false},\n};\n", words->padded, c->width, head_at->offset, head_at->bits);
    if (indexed) emit_indexed_gpu_rule(out, c);
    else emit_gpu_rule(out, c, q->bits, q->count);
    char *experts_path = checked_malloc(strlen(weights_path) + sizeof(".experts"));
    strcat(strcpy(experts_path, weights_path), ".experts");
    unsigned tags = write_experts(q, out, experts_path);
    emit_expert_schedule(out, c, general_plan_entries);
    for (size_t i = 0; i < places; ++i)
        if (place[i].bits) tags |= neon_dispatch_tag(place[i].bits);
    emit_neon_dispatch(out, tags);
    free(experts_path);
    check(fclose(out) == 0, "lower: cannot write %s", schedule_path);

    // forward.h: op constants, block functions, the run list, block_step.
    char *forward = path_sibling(schedule_path, "forward.h");
    FILE *f = fopen(forward, "w");
    check(f, "lower: cannot write %s", forward);
    if (kernels.q4.count) emit_q4_forward(f, &kernels.q4);
    const char *coalesce = getenv("MODELC_COALESCE_READ_NORM");
    const bool coalesce_norm = !hyper && coalesce && !strcmp(coalesce, "1");
    const bool emitted_rms = kernels.rms.tile.rows != 0;
    const char *norm = emitted_rms ? "emitted_norm_rows" : "norm_rows";
    if (reuse) fputs("#define MODEL_REUSE_WORKSPACE 1\n", f);
    fputs("// forward.h, written by modelc lower from the model's composition (src/lower/general.c): the general driver. Op\n"
          "// constants, one function per block kind (its ops as calls into runtime/tech, buffers by the composition's ids),\n"
          "// the run list (block, table row, stored layer, loop control, state, convolution rings, plan entry, next MoE\n", f);
    fputs(emitted_rms ? "// application), block_step and experimental RMSNorm.\n" : "// application) and block_step; no arithmetic.\n", f);
    if (program) fprintf(f, "#define PROGRAM_NORM %s\n", norm);
    if (emitted_rms) emit_rms_norm(f, &kernels.rms);
    for (unsigned b = 0; b < c->block_count; ++b) {
        if (!row_count[b]) continue;
        for (unsigned i = 0; i < c->blocks[b].count; ++i) {
            const struct op *o = c->blocks[b].ops + i;
            snprintf(field, sizeof(field), "%s_o%u", c->blocks[b].name, i), c_name(name, sizeof(name), field, NULL);
            int l = -1;  // a layer the block runs (for which optional bindings it has)
            for (unsigned a = 0; a < c->run_count && l < 0; ++a)
                if (c->run[a].block == b) l = c->run[a].layer;
            if (o->tech == TECH_ATTENTION) {
                const struct attention_p *a = &o->p.attention;
                fprintf(f, "static const struct attention_c %s = {%u, %u, %u, %u, %u, %u, %u, %.9ef, %.9ef, %.9ef, %.9ef, %.9ef, %s, %s, %s, %s%s%s};\n",
                        name, a->heads, a->kv_heads, a->head_dim, a->window, a->d_rel, a->extent, a->taps, a->qk_clip,
                        a->relative_clip, a->log_floor, a->log_alpha, a->eps, a->value_norm ? "true" : "false",
                        bound(c, o, l, SLOT_GATE) ? "true" : "false", bound(c, o, l, SLOT_SINK) ? "true" : "false",
                        bound(c, o, l, SLOT_K_DYNAMIC) ? "true" : "false", a->q_gate_packed ? " | ATTENTION_PACKED_Q_GATE" : "",
                        a->rope != ROPE_NONE ? " | ATTENTION_FIXED_ROPE" : "");
            } else if (o->tech == TECH_HYPER_READ || o->tech == TECH_HYPER_WRITE) {
                fprintf(f, "static const struct hyper_p %s = {%u, MODEL_WIDTH, %u, %.9ef};\n",
                        name, o->p.hyper.streams, o->p.hyper.rank, o->p.hyper.eps);
            } else if (o->tech == TECH_NGRAM) {
                const struct ngram_injection_p *p = &o->p.ngram;
                if (m->ple)
                    fprintf(f, "static const struct ngram_p %s = {MODEL_HYPER_STREAMS, MODEL_WIDTH, %u, %u, %u, %.9ef};\n",
                            name, p->taps, p->dilation, 1 + (p->taps - 1) * p->dilation, p->eps);
            } else if (o->tech == TECH_DELTANET) {
                const struct delta_p *d = &o->p.delta;
                const struct binding *norm = bound(c, o, l, SLOT_DELTA_NORM);
                const bool head_norm = norm && tensor_elements(norm->tensor) == (uint64_t)d->v_heads * d->value_width;
                fprintf(f, "static const struct deltanet_p %s = {%u, %u, %u, %u, %u, %u, %.9ef, %s, %u, %s, %s, %s};\n",
                        name, d->qk_heads, d->v_heads, d->key_width, d->value_width, d->taps, d->taps > 1 ? d->taps - 1 : 1,
                        d->eps, d->sigmoid_gate ? "true" : "false", d->updates > 1 ? d->updates : 1, d->gate_first ? "true" : "false",
                        head_norm ? "true" : "false", bound(c, o, l, SLOT_DELTA_Q) ? "true" : "false");
            } else if (o->tech == TECH_STREAM_READ || o->tech == TECH_STREAM_WRITE) {
                fprintf(f, "static const struct stream_c %s = {%u, %.9ef, %.9ef};\n", name, o->p.stream.streams, o->p.stream.eps,
                        o->p.stream.max_forget);
            } else if (o->tech == TECH_FFN) {
                fprintf(f, "static const struct ffn_op_c %s = {%u, %s, %.9ef};\n", name, o->p.ffn.hidden,
                        o->p.ffn.activation == ACT_RELU2_TANH ? "true" : "false", o->p.ffn.clamp);
            } else if (o->tech == TECH_MOE) {
                const struct binding *router = bound(c, o, l, SLOT_ROUTER), *up = bound(c, o, l, SLOT_EXPERT_UP);
                const struct binding *down = bound(c, o, l, SLOT_EXPERT_DOWN);
                const bool round = up && up->round_input;
                check(!up || !down || (round == down->round_input && (!round || gate_free(o))),
                      "lower: MoE %s: expert inputs rounded to E4M3 blocks need gate-free experts that round both", o->label);
                emit_moe(f, name, &o->p.moe, router && router->tensor->dtype == DTYPE_BF16 && !placed_of(router)->bits, round);
                fprintf(f, "_Static_assert(%u <= MODEL_EXPERTS_PER_TOKEN, \"%s: the routes' bound\");\n", o->p.moe.top_k, name);
            }
        }
    }
    if (hyper)
        fprintf(f, "static const struct hyper_p final_merge_shape = {%u, MODEL_WIDTH, %u, %.9ef};\n",
                c->residual.streams, c->epilogue[0].p.hyper.rank, c->epilogue[0].p.hyper.eps);
    if (streams)
        fprintf(f, "static const struct stream_c final_read_shape = {%u, %.9ef, 0};\n", c->residual.streams, c->epilogue[0].p.stream.eps);
    fputs("struct run_entry { unsigned block, row, layer, control, state, plan; size_t conv; const struct moe_w *next; unsigned next_layer; };\n"
          "static float conv_state[MODEL_CONV_FLOATS], moe_hidden[BLOCK][MODEL_HIDDEN], moe_up[BLOCK][MODEL_HIDDEN];\n", f);
    bool *planned_blocks = checked_malloc(c->block_count * sizeof(*planned_blocks));
    bool any_planned = false;
    for (unsigned b = 0; b < c->block_count; ++b) {
        if (!row_count[b]) continue;
        const struct block *original = c->blocks + b;
        struct op *rewritten = coalesce_norm && original->count ? checked_malloc(original->count * sizeof(*rewritten)) : NULL;
        uint8_t *calls = original->count ? checked_malloc(original->count) : NULL;
        const bool bound_multi_reads = (rewritten || reuse) && block_multi_reads_bound(c, b, original);
        const struct block emitted = lower_plan_block(original, rewritten, calls, bound_multi_reads);
        const struct block *k = &emitted;
        struct row_step *steps = reuse && k->count ? calloc(k->count, sizeof(*steps)) : NULL;
        check(steps || !reuse || !k->count, "lower: out of memory planning row buffers");
        unsigned baseline = 0;
        const unsigned slots = steps ? block_row_slots(k, bound_multi_reads, calls, steps, &baseline) : 0;
        if (program) emit_block_program(f, c, k, calls, steps, slots);
        emit_block(f, c, k, norm, calls, NULL, 0, 0);
        planned_blocks[b] = slots != 0;
        if (slots) {
            any_planned = true;
            fputs("#if MODEL_REUSE_WORKSPACE\n", f);
            emit_block(f, c, k, norm, calls, steps, slots, baseline);
            fputs("#endif\n", f);
        }
        free(calls), free(rewritten);
        free(steps);
    }
    if (any_planned) fputs("#define MODEL_HAS_WORKSPACE_PLAN MODEL_REUSE_WORKSPACE\n", f);
    fprintf(f, "\n#define MODEL_RUN %u\nstatic const struct run_entry model_run[MODEL_RUN] = {\n", c->run_count);
    for (unsigned a = 0; a < c->run_count; ++a) {
        unsigned next = a + 1;
        const struct op *moe = NULL;
        for (; next < c->run_count && !moe; ++next)
            for (unsigned i = 0; i < c->blocks[c->run[next].block].count; ++i)
                if (c->blocks[c->run[next].block].ops[i].tech == TECH_MOE) moe = c->blocks[c->run[next].block].ops + i;
        char after[192] = "NULL";
        unsigned next_layer = 0;
        if (moe) {
            const unsigned n = next - 1, b = c->run[n].block;
            c_name(name, sizeof(name), c->blocks[b].name, NULL);
            snprintf(field, sizeof(field), "o%u_%s", (unsigned)(moe - c->blocks[b].ops), moe->label), c_name(field, sizeof(field), field, NULL);
            snprintf(after, sizeof(after), "&blocks_%s[%u].%s", name, binding_row[n], field);
            next_layer = c->run[n].layer;
        }
        fprintf(f, "    {%u, %u, %u, %u, %u, %u, %zu, %s, %u},\n", c->run[a].block, binding_row[a], c->run[a].layer, c->run[a].control, state[a],
                plan_at[a], conv_at[a], after, next_layer);
    }
    fputs("};\n\n#if MODEL_DSPARK\nstatic void dspark_anchor(unsigned id, row_t *x)\n{\n    embed(id, *x);\n", f);
    if (c->prologue_count == 2) {
        fprintf(f, "    %s(x, ", norm), vector_of(f, c, c->prologue + 1, -1, SLOT_NORM_WEIGHT);
        fprintf(f, ", %.9ef, 1, x);\n", c->prologue[1].p.norm.eps);
    }
    fputs("}\n#endif\n\n#define MODEL_SCORE_READOUT 1\n"
          "// T <= BLOCK consecutive tokens. Emit the requested logits or hand them to the scorer in readout chunks.\n"
          "static void block_run(struct compiled_model *model, const unsigned *ids, unsigned T, unsigned position,\n"
          "                      float *logits, bool all, struct score_pass *score)\n{\n"
          "    check(T && T <= BLOCK, \"invalid block\");\n    kv_grow(model, position + T);\n    state_wrote(position, T);\n"
          "    struct carry s = {0};\n", f);
    if (hyper)
        fputs("    row_t *embedded = (row_t *)hyper_rows_storage(1, 0, T);\n"
              "    for (unsigned t = 0; t < T; ++t) embed(ids[t], embedded[t]);\n"
              "    s.hyper = hyper_begin(embedded, T);\n#if MODEL_PLE_FORMAT\n    s.ids = ids;\n#endif\n", f);
    else fputs("    s.h = take();\n    for (unsigned t = 0; t < T; ++t) embed(ids[t], s.h[t]);\n", f);
    if (streams) fputs("    s.streams = streams_begin(s.h, T);\n", f);
    if (c->prologue_count == 2) {
        fprintf(f, "    %s(s.h, ", norm), vector_of(f, c, c->prologue + 1, -1, SLOT_NORM_WEIGHT);
        fprintf(f, ", %.9ef, T, s.h);\n", c->prologue[1].p.norm.eps);
    }
    fputs(hyper || streams ? "    const bool capture = false;\n" : "    const bool capture = mtp_capture_active();\n", f);
    bool moe;
    unsigned live;
    const bool tail = last_visit_tail(c, c->blocks + c->run[c->run_count - 1].block, &moe, &live) >= 0;
    if (tail)
        fprintf(f, "    last_visit = (typeof(last_visit)){.rows = last_rows(T, logits || score, all, %s)};\n", moe ? "true" : "false");
    fputs("    for (unsigned a = 0; a < MODEL_RUN; ++a) {\n        const struct run_entry *r = model_run + a;\n", f);
    if (tail) fputs("        last_visit.here = a + 1 == MODEL_RUN;\n", f);
    if (!hyper && !streams)
        fputs("        carry_control(&s, r->control, T);\n"
              "#if MODEL_DSPARK\n        if (capture) mtp_capture_visit(a, s.h, T);\n#endif\n", f);
    fputs("        switch (r->block) {\n", f);
    for (unsigned b = 0; b < c->block_count; ++b) {
        if (!row_count[b]) continue;
        c_name(name, sizeof(name), c->blocks[b].name, NULL);
        fprintf(f, "        case %u:\n", b);
        if (program)
            fprintf(f, "            if (use_block_program) {\n"
                       "                interpret_block(&s, r, model, T, position, program_%s,"
                       " sizeof(program_%s) / sizeof(*program_%s), (const unsigned char *)(blocks_%s + r->row));\n"
                       "                break;\n"
                       "            }\n", name, name, name, name);
        if (planned_blocks[b]) {
            fprintf(f, "#if MODEL_REUSE_WORKSPACE\n"
                       "            if (workspace_plan_selected()) { planned_block_%s(&s, r, model, T, position); break; }\n"
                       "#endif\n", name);
        }
        fprintf(f, "            block_%s(&s, r, model, T, position); break;\n", name);
    }
    free(planned_blocks);
    fputs("        }\n    }\n", f);
    if (tail) fputs("    T -= last_visit.cut;\n", f);
    fputs("    if (logits || capture || score) {\n        const unsigned read_first = all ? 0 : T - 1;\n"
          "        const unsigned first = capture ? 0 : read_first;\n", f);
    if (hyper) {
        fputs("        row_t *x = (row_t *)hyper_rows_storage(1, 0, T - first);\n"
              "        hyper_read_rows(&final_merge_shape, &final_merge, s.hyper, first, T - first, x, NULL);\n", f);
    } else if (streams) {
        fputs("        row_t *x = take();\n"
              "        stream_read(&final_read_shape, &final_read, s.streams, first, T - first, x);\n", f);
    } else {
        fputs("        row_t *x = take();\n", f);
        if (c->epilogue_count == 3) {
            fputs("        residual_read(&s, s.h, ", f), vector_of(f, c, c->epilogue, -1, SLOT_READ_QUERIES);
            fputs(", 1, first, T - first, &x);\n", f);
        } else fputs("        memcpy(x, s.h + first, (T - first) * sizeof(row_t));\n", f);
        fprintf(f, "        %s(x, ", norm), vector_of(f, c, final_norm, -1, SLOT_NORM_WEIGHT);
        fprintf(f, ", %.9ef, T - first, x);\n"
                   "#if MODEL_DSPARK\n        if (capture) mtp_capture_visit(MODEL_RUN, x, T);\n#endif\n", final_norm->p.norm.eps);
    }
    fprintf(f, "        if (logits || score) {\n            upcoming = pool_after(MODEL_PLAN - 1, 1);\n"
               "            if (score) score_readout(x + read_first - first, T - read_first, %.9ef, score);\n"
               "            else readout_capped(x + read_first - first, T - read_first, logits, %.9ef);\n        }\n",
            c->logit_cap, c->logit_cap);
    if (!hyper) fputs("        give(x);\n#if MODEL_DSPARK\n        if (capture) mtp_capture_finish(position, T);\n#endif\n", f);
    fputs("    }\n", f);
    if (!hyper) fputs("    carry_free(&s);\n", f);
    fputs("}\n\n"
          "static void block_step(struct compiled_model *model, const unsigned *ids, unsigned T, unsigned position,\n"
          "                       float *logits, bool all)\n{\n"
          "    block_run(model, ids, T, position, logits, all, NULL);\n}\n", f);
    if (kernels.q4.count) fputs("#endif\n", f);
    check(fclose(f) == 0, "lower: cannot write %s", forward);
    free(binding_row), free(first_visit), free(row_count);
    free(forward), free(state), free(conv_at), free(plan_at), free(place);
    place = NULL, places = 0;
    return p.position;
}
