#include "bound_text.h"

#include <stdlib.h>
#include <string.h>

#include "../frontend/ple.h"
#include "../../runtime/tech/ngram_hash.h"
#include "interpret.h"
#include "ple_bundle.h"
#include "tech_hyper.h"
#include "tech_ngram.h"
#include "../quant/sequential.h"
#include "../common/util.h"

const struct tensor *bound_text_head(const struct model *m)
{
    const struct composition *c = m->composition;
    return op_binding(c, c->epilogue + c->epilogue_count - 1, -1, SLOT_UNEMBED_WEIGHT)->tensor;
}

struct matrix bound_text_read_weight(const struct binding *b, float **owned)
{
    const struct tensor *t = b->tensor;
    if (!t) return (struct matrix){0};
    check(!b->row0 && !b->stride && !b->experts, "reference: unsupported bound tensor layout %s", t->name);
    float *view;
    size_t columns = 1;
    for (unsigned d = 1; d < t->rank; ++d) {
        check(t->shape[d] > 0 && columns <= SIZE_MAX / t->shape[d], "reference: bound tensor shape overflow %s", t->name);
        columns *= t->shape[d];
    }
    if (t->dtype == DTYPE_F32 && b->source == SRC_PLAIN) {
        view = (float *)t->data;
    } else {
        if (b->source == SRC_MXFP4) {
            check(columns <= SIZE_MAX / 2, "reference: bound tensor shape overflow %s", t->name);
            columns *= 2;
        }
        check(!t->shape[0] || columns <= SIZE_MAX / t->shape[0], "reference: bound tensor shape overflow %s", t->name);
        const size_t n = t->shape[0] * columns;
        view = *owned = checked_malloc(n * sizeof(float));
        reference_widen_binding(b, 0, 0, n, view);
    }
    return (struct matrix){view, t->shape[0], columns, b->round_input};
}

struct gather_job {
    const uint16_t *const *source;
    const size_t *order;
    size_t columns;
    float *out;
};

static int by_address(void *context, const void *a, const void *b)
{
    const uint16_t *const *source = context;
    const size_t i = *(const size_t *)a, j = *(const size_t *)b;
    return source[i] < source[j] ? -1 : source[i] > source[j] ? 1 : i < j ? -1 : i > j;
}

static void gather_range(const void *context, size_t begin, size_t end)
{
    const struct gather_job *j = context;
    for (size_t i = begin; i < end; ++i) {
        const size_t r = j->order[i];
        float *out = j->out + r * j->columns;
        for (size_t c = 0; c < j->columns; ++c) {
            const uint32_t bits = (uint32_t)j->source[r][c] << 16;
            memcpy(out + c, &bits, sizeof(bits));
        }
    }
}

// Row rows[i] of the concatenated BF16 table parts, widened to out + i * columns. The rows are read in address order
// from every thread, so the page faults of the mapping overlap; each output row is written once, whatever the repeats.
void bound_text_gather_rows(const struct tensor *const *table, unsigned parts, const uint64_t *rows, size_t count, float *out)
{
    check(parts && table[0]->dtype == DTYPE_BF16 && table[0]->rank == 2, "reference: PLE table is not a BF16 matrix");
    const size_t columns = table[0]->shape[1];
    const uint16_t **source = checked_malloc(count * sizeof(*source));
    size_t *order = checked_malloc(count * sizeof(*order));
    for (size_t i = 0; i < count; ++i) {
        uint64_t at = rows[i];
        unsigned piece = 0;
        while (piece < parts && at >= table[piece]->shape[0]) at -= table[piece++]->shape[0];
        check(piece < parts, "reference: PLE row %llu is outside its table", (unsigned long long)rows[i]);
        source[i] = (const uint16_t *)table[piece]->data + at * columns, order[i] = i;
    }
    qsort_r(order, count, sizeof(*order), source, by_address);
    parallel_for(count, 32, &(struct gather_job){source, order, columns, out}, gather_range);
    free(order), free(source);
}

float *bound_text_ple_inputs(const struct model *m, unsigned layer, const uint32_t *ids, unsigned tokens)
{
    const struct ple_manifest *manifest = m->ple;
    check(manifest && manifest->parts_per_layer, "reference: missing PLE table");
    size_t first = 0;
    while (first < manifest->count && manifest->parts[first].layer < layer) ++first;
    const unsigned parts = manifest->parts_per_layer;
    check(first < manifest->count && manifest->parts[first].layer == layer && manifest->count - first >= parts,
          "reference: missing PLE table at layer %u", layer + 1);
    const struct tensor **table = checked_malloc(parts * sizeof(*table));
    for (unsigned j = 0; j < parts; ++j) table[j] = ple_mapped_part(m, manifest->parts + first + j);
    struct ngram_hash_p persisted;
    load_mapped_ple_hash(m, layer, &persisted);
    struct ngram_hash hash = {.order = persisted.order, .heads_per = persisted.heads_per, .eos = persisted.eos};
    memcpy(hash.multiplier, persisted.multiplier, sizeof(hash.multiplier));
    memcpy(hash.size, persisted.size, sizeof(hash.size));
    memcpy(hash.offset, persisted.offset, sizeof(hash.offset));
    const unsigned heads = (hash.order - 1) * hash.heads_per, columns = manifest->row_bytes / 2;
    float *features = checked_malloc((size_t)tokens * heads * columns * sizeof(float));
    uint64_t *rows = checked_malloc((size_t)tokens * heads * sizeof(*rows));
    uint32_t context[NGRAM_MAX_ORDER - 1];
    ngram_context_start(&hash, context);
    for (unsigned t = 0; t < tokens; ++t) {
        uint64_t row[NGRAM_MAX_HEADS];
        ngram_rows(&hash, context, ids[t], row);
        memcpy(rows + (size_t)t * heads, row, heads * sizeof(*rows));
    }
    bound_text_gather_rows(table, parts, rows, (size_t)tokens * heads, features);
    free(rows), free(table);
    return features;
}

struct bound_text_layer {
    const struct reference *reference;
    const struct application *application;
    struct matrix *slot;
    float **owned;
    struct stacked_expert_source source;
    const uint8_t *codes;
    const unsigned *widths;
    unsigned uniform;
    struct rotation gate_rotation, down_rotation;
    struct ple_bundle_reader *ple_bundle;
};

static struct matrix bound_weight(const struct reference *r, const struct binding *binding, size_t i, float **owned)
{
    const struct tensor *t = binding->tensor;
    if (!r->packed || !r->packed[i]) return bound_text_read_weight(binding, owned);
    check(t && t->rank == 2, "reference: expected a bound matrix");
    const size_t rows = t->shape[0], columns = t->shape[1];
    struct rotation rotation = rotation_make(columns);
    *owned = checked_malloc(rows * columns * sizeof(float));
    unpack_matrix(r->packed[i], rows, columns, r->bits[i], &rotation, *owned);
    rotation_free(&rotation);
    return (struct matrix){*owned, rows, columns, binding->round_input};
}

static struct matrix bound_expert(const void *context, unsigned expert, int which, float *out)
{
    const struct bound_text_layer *layer = context;
    if (!layer->codes) return reference_stacked_expert(&layer->source, expert, which, out);
    const struct model *m = layer->reference->model;
    const size_t W = model_expert_width(m), F = m->expert_hidden;
    const unsigned format = layer->widths ? layer->widths[expert] : layer->uniform, gate = expert_gate_width(format);
    const int first = 3 - (int)model_expert_matrices(m);  // a gate-free expert stores up, then down
    check(format != WIDTH_PRUNED && which >= first && which < 3, "reference: invalid bound packed expert request");
    const uint8_t *at = layer->codes;
    if (layer->widths) {
        for (unsigned e = 0; e < expert; ++e) at += expert_bytes(m, layer->widths[e]);
    } else at += (size_t)expert * expert_bytes(m, format);
    at += (size_t)(which - first) * pack_bytes(F, W, gate);
    const size_t rows = which == 2 ? W : F, columns = which == 2 ? F : W;
    unpack_matrix(at, rows, columns, which == 2 ? expert_down_width(format) : gate,
                  which == 2 ? &layer->down_rotation : &layer->gate_rotation, out);
    const struct binding *each = which == 2 ? layer->source.down_each : layer->source.up_each;
    return (struct matrix){out, rows, columns, each && each->round_input};
}

struct bound_text_layer *bound_text_layer_open(const struct reference *r, const struct application *a)
{
    const struct composition *c = r->model->composition;
    const struct block *b = c->blocks + a->block;
    struct bound_text_layer *layer = checked_malloc(sizeof(*layer));
    *layer = (struct bound_text_layer){.reference = r, .application = a, .source.model = r->model,
        .slot = calloc(b->bindings, sizeof(*layer->slot)), .owned = calloc(b->bindings, sizeof(*layer->owned))};
    check(layer->slot && layer->owned, "reference: cannot allocate layer bindings");
    const size_t first = composition_matrix_begin(c, a->layer), end = composition_matrix_begin(c, a->layer + 1);
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
            const unsigned at = o->first + s - slot_first[o->tech];
            const struct binding *binding = c->bindings[a->layer] + at;
            if (s == SLOT_EXPERT_GATE_UP) layer->source.gate_up = binding->tensor;
            else if (s == SLOT_EXPERT_UP && binding->experts) layer->source.up_each = binding;
            else if (s == SLOT_EXPERT_DOWN && binding->experts) layer->source.down_each = binding;
            else if (s == SLOT_EXPERT_DOWN) layer->source.down = binding->tensor;
            else if (binding->tensor && !layer->slot[at].data) {
                size_t k = first;
                while (k < end && c->matrices[k].binding != binding) ++k;
                layer->slot[at] = k < end ? bound_weight(r, binding, k, layer->owned + at)
                                         : bound_text_read_weight(binding, layer->owned + at);
            }
        }
    }
    const struct op *moe;
    const size_t i = r->packed ? calibrate_collection(c, a->layer, &moe) : SIZE_MAX;
    if (i != SIZE_MAX && r->packed[i]) {
        layer->codes = r->packed[i], layer->uniform = r->bits[i];
        if (r->expert_bits) layer->widths = r->expert_bits + (size_t)a->layer * r->model->experts;
        layer->gate_rotation = rotation_make(model_expert_width(r->model));
        layer->down_rotation = rotation_make(r->model->expert_hidden);
    }
    return layer;
}

void bound_text_layer_set_ple(struct bound_text_layer *layer, struct ple_bundle_reader *reader)
{
    layer->ple_bundle = reader;
}

static void apply_row(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row,
                      const struct interpret_taps *taps, bool inputs_only, const float *moe_out)
{
    const struct model *m = layer->reference->model;
    const struct composition *c = m->composition;
    const unsigned l = layer->application->layer;
    float *embedding = NULL;
    if (c->ngram_layer && l < c->layers && c->ngram_layer[l]) {
        struct ple_bundle_reader *bundle = layer->ple_bundle;
        embedding = bundle ? ple_bundle_features(bundle, m, l, ids, tokens) : bound_text_ple_inputs(m, l, ids, tokens);
    }
    const struct layer_weights weights = {.slot = layer->slot, .expert = bound_expert, .context = layer,
                                          .widths = layer->widths, .ngram_embeddings = embedding, .moe_out = moe_out};
    struct carry carry = {.T = tokens, .L = tokens, .h = row};
    if (inputs_only) interpret_moe_inputs(c, layer->application, &weights, &carry, taps);
    else interpret_application(c, layer->application, &weights, &carry, taps, false);
    free(embedding);
}

void bound_text_apply(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row,
                      const struct interpret_taps *taps, bool inputs_only)
{
    apply_row(layer, ids, tokens, row, taps, inputs_only, NULL);
}

void bound_text_apply_moe(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row,
                          const float *moe_out)
{
    apply_row(layer, ids, tokens, row, NULL, false, moe_out);
}

const struct op *bound_text_moe_op(const struct bound_text_layer *layer)
{
    const struct block *b = layer->reference->model->composition->blocks + layer->application->block;
    for (unsigned i = 0; i < b->count; ++i)
        if (b->ops[i].tech == TECH_MOE) return b->ops + i;
    return NULL;
}

// z: the MoE's second input (rows as x), NULL when it has none.
static void moe_rows(const struct bound_text_layer *layer, const float *x, const float *z, size_t tokens, unsigned length,
                     float *out, const struct interpret_taps *taps)
{
    const struct composition *c = layer->reference->model->composition;
    const struct op *o = bound_text_moe_op(layer);
    check(o, "reference: layer %u has no MoE", layer->application->layer + 1);
    const struct layer_weights weights = {.slot = layer->slot, .expert = bound_expert, .context = layer,
                                          .widths = layer->widths, .routed_input = z};
    const bool nvfp4 = op_binding(c, o, layer->application->layer, SLOT_EXPERT_GATE_UP)->source == SRC_NVFP4;
    tech_moe_rows(&o->p.moe, layer->slot + o->first, &weights, false, nvfp4, x, tokens, length, out, taps);
}

void bound_text_moe(const struct bound_text_layer *layer, const float *x, size_t tokens, unsigned length, float *out,
                    const struct interpret_taps *taps)
{
    moe_rows(layer, x, NULL, tokens, length, out, taps);
}

struct moe_input { float *out, *routed; size_t length, width; bool seen; };

static void moe_input_tap(void *context, int slot, const float *x, size_t tokens, size_t columns)
{
    struct moe_input *tap = context;
    if (slot == TAP_ROUTED && tap->routed) {
        check(tokens == tap->length && columns == tap->width, "reference: bad bound MoE input shape");
        memcpy(tap->routed, x, tokens * columns * sizeof(float));
    }
    if (slot != TAP_MLP) return;
    check(!tap->seen && tokens == tap->length && columns == tap->width, "reference: bad bound MoE input shape");
    memcpy(tap->out, x, tokens * columns * sizeof(float));
    tap->seen = true;
}

static void moe_inputs(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row, float *x,
                       float *z)
{
    struct moe_input tap = {x, z, tokens, layer->reference->model->composition->width, false};
    apply_row(layer, ids, tokens, row, &(struct interpret_taps){.tap = moe_input_tap, .context = &tap}, true, NULL);
    check(tap.seen, "reference: missing bound MoE input");
}

void bound_text_moe_input(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row, float *x)
{
    moe_inputs(layer, ids, tokens, row, x, NULL);
}

struct routed_inputs { float *x, *z; size_t length, width, latent; unsigned seen; };

static void routed_inputs_tap(void *context, int slot, const float *x, size_t tokens, size_t columns)
{
    struct routed_inputs *tap = context;
    if (slot != TAP_EXPERT && slot != TAP_ROUTED) return;
    const bool expert = slot == TAP_EXPERT;
    check(!(tap->seen >> expert & 1) && tokens == tap->length && columns == (expert ? tap->latent : tap->width),
          "reference: bad bound routed input shape");
    memcpy(expert ? tap->x : tap->z, x, tokens * columns * sizeof(float));
    tap->seen |= 1u << expert;
}

void bound_text_routed_inputs(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row, float *x,
                              float *z)
{
    const struct model *m = layer->reference->model;
    struct routed_inputs tap = {x, z, tokens, m->composition->width, model_expert_width(m), 0};
    apply_row(layer, ids, tokens, row, &(struct interpret_taps){.tap = routed_inputs_tap, .context = &tap}, false, NULL);
    check(tap.seen == 3, "reference: missing bound routed inputs");
}

void bound_text_layer_close(struct bound_text_layer *layer)
{
    const struct block *b = layer->reference->model->composition->blocks + layer->application->block;
    if (layer->codes) rotation_free(&layer->gate_rotation), rotation_free(&layer->down_rotation);
    for (unsigned i = 0; i < b->bindings; ++i) free(layer->owned[i]);
    free(layer->owned), free(layer->slot), free(layer);
}

void bound_text_embed(const struct reference *r, const uint32_t *ids, unsigned tokens, float *carry, float *row)
{
    const struct composition *c = r->model->composition;
    const struct op *embed = c->prologue;
    const size_t index = c->tied ? 0 : c->matrix_count - 1;
    const struct tensor *embedding = op_binding(c, embed, -1, SLOT_EMBED_WEIGHT)->tensor;
    const bool packed = r->packed && r->packed[index];
    struct rotation rotation;
    if (packed) rotation = rotation_make(c->width);
    for (unsigned t = 0; t < tokens; ++t)
        check(ids[t] < c->vocab, "reference: invalid token ID %u at position %u", ids[t], t);
    for (unsigned t = 0; t < tokens; ++t) {
        float *out = row + (size_t)t * c->width;
        if (packed) unpack_rows(r->packed[index], ids[t], 1, c->width, r->bits[index], &rotation, out);
        else reference_widen(embedding, (size_t)ids[t] * c->width, c->width, out);
    }
    if (packed) rotation_free(&rotation);
    const struct hyper_shape shape = {c->residual.streams, c->width, 0, 0};  // every stream starts as the embedding
    reference_hyper_expand(&shape, row, tokens, carry);
}

void bound_text_merge(const struct model *m, unsigned tokens, const float *carry, float *merged)
{
    const struct composition *c = m->composition;
    const struct op *merge = c->epilogue;
    check(merge->tech == TECH_HYPER_READ || merge->tech == TECH_STREAM_READ, "reference: missing final streams read");
    const bool hyper = merge->tech == TECH_HYPER_READ;
    const enum slot first = hyper ? SLOT_HYPER_NORM : SLOT_STREAM_READ_LOGIT, end = hyper ? SLOT_HYPER_INJECT : SLOT_STREAM_WRITE_LOGIT;
    struct matrix weights[4] = {0};
    float *owned[4] = {0};
    for (enum slot slot = first; slot < end; ++slot)
        weights[slot - first] = bound_text_read_weight(op_binding(c, merge, -1, slot), owned + (slot - first));
    if (hyper) interpret_hyper_read(&merge->p.hyper, weights, carry, c->width, tokens, merged, NULL);
    else interpret_stream_read(&merge->p.stream, weights, carry, c->width, tokens, merged);
    for (unsigned i = 0; i < 4; ++i) free(owned[i]);
}

void bound_text_reference_forward(const struct reference *r, const uint32_t *ids, unsigned tokens, float *merged, FILE *trace)
{
    const struct composition *c = r->model->composition;
    float *carry = checked_malloc((size_t)tokens * c->width * c->residual.streams * sizeof(float));
    bound_text_reference_carry(r, ids, tokens, carry, merged, trace);
    free(carry);
}

void bound_text_reference_carry(const struct reference *r, const uint32_t *ids, unsigned tokens, float *carry, float *merged,
                                FILE *trace)
{
    const struct composition *c = r->model->composition;
    check(c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && c->residual.streams && !c->loop.passes,
          "reference: unsupported bound decoder");
    check(tokens && tokens <= c->context, "reference: %u positions exceed the %u-position scope", tokens, c->context);
    const size_t floats = (size_t)tokens * c->width * c->residual.streams;
    bound_text_embed(r, ids, tokens, carry, merged);
    for (unsigned j = 0; j < c->run_count; ++j) {
        struct bound_text_layer *layer = bound_text_layer_open(r, c->run + j);
        bound_text_apply(layer, ids, tokens, carry, NULL, false);
        bound_text_layer_close(layer);
        if (memory_budget) {
            model_drop_pages(r->model);
            for (size_t i = composition_matrix_begin(c, c->run[j].layer);
                 r->code_owner && i < composition_matrix_begin(c, c->run[j].layer + 1); ++i)
                quantized_release(r->code_owner, i);
        }
        check(!trace || fwrite(carry, sizeof(float), floats, trace) == floats, "reference: cannot write hyper carry");
    }
    bound_text_merge(r->model, tokens, carry, merged);
}

// Route counts of rows of `length` tokens, the first one rows[0]: row j's into counts + (groups[j] layers + layer) E.
struct bound_route { uint64_t *counts; const uint8_t *groups; size_t first, length; unsigned layers, layer, experts, experts_per_token; };

static void count_bound_route(void *context, const uint32_t *chosen, size_t tokens)
{
    const struct bound_route *r = context;
    for (size_t t = 0; t < tokens; ++t) {
        uint64_t *counts = r->counts + ((size_t)r->groups[r->first + t / r->length] * r->layers + r->layer) * r->experts;
        for (unsigned k = 0; k < r->experts_per_token; ++k) ++counts[chosen[t * r->experts_per_token + k]];
    }
}

static struct stream sweep(const struct reference *r, struct rows rows, size_t stride, unsigned from,
                           const struct stream *prefix, const uint8_t *groups, uint64_t *counts)
{
    const struct composition *c = r->model->composition;
    check(rows.count && rows.length && rows.length <= c->context && stride >= rows.length && !!groups == !!counts,
          "reference: invalid bound sweep geometry");
    const unsigned T = (unsigned)rows.length, W = c->width, E = r->model->experts;
    struct stream stream = stream_open((size_t)T * W * c->residual.streams * sizeof(float));
    float *carry = checked_malloc(stream.row_bytes), *hidden = checked_malloc((size_t)T * W * sizeof(float));
    for (size_t j = 0; j < rows.count; ++j) {
        if (prefix) stream_read(prefix, j, 1, carry);
        else bound_text_embed(r, rows.ids + j * stride, T, carry, hidden);
        stream_write(&stream, j, 1, carry);
    }
    free(hidden);
    struct bound_route route = {.counts = counts, .groups = groups, .length = T, .layers = c->layers, .experts = E,
                                .experts_per_token = r->model->experts_per_token};
    struct interpret_taps taps = {.route = count_bound_route, .context = &route};
    // Rows of a layer with a MoE go in batches: their MoE inputs, then the MoE of all at once, then the rows again.
    const size_t batch = rows.count < bound_moe_rows(T) ? rows.count : bound_moe_rows(T);
    float *x = NULL, *y = NULL, *z = NULL;  // z: the second input of a MoE that reads one
    struct layer_sweep sweep = {.layers=c->run_count, .rows=rows.count, .batch=batch, .layer=from};
    struct bound_text_layer *layer = NULL;
    bool rows_moe = false, routed = false;
    while (sweep_next(&sweep)) {
        const size_t a = sweep.layer, j = sweep.first, n = sweep.count;
        if (!j) {
            layer = bound_text_layer_open(r, c->run + a);
            route.layer = c->run[a].layer;
            const struct op *moe = bound_text_moe_op(layer);
            rows_moe = batch > 1 && moe;
            routed = rows_moe && moe->in[1];
            if (rows_moe && !x) x = checked_malloc(batch * T * W * sizeof(float)), y = checked_malloc(batch * T * W * sizeof(float));
            if (routed && !z) z = checked_malloc(batch * T * W * sizeof(float));
        }
        if (rows_moe) {
            route.first = j;
            for (size_t i = 0; i < n; ++i) {
                stream_read(&stream, j + i, 1, carry);
                moe_inputs(layer, rows.ids + (j + i) * stride, T, carry, x + i * T * W, routed ? z + i * T * W : NULL);
            }
            moe_rows(layer, x, routed ? z : NULL, n * T, T, y, counts ? &taps : NULL);
        }
        for (size_t i = 0; i < n; ++i) {
            route.first = j + i;
            stream_read(&stream, j + i, 1, carry);
            if (rows_moe) bound_text_apply_moe(layer, rows.ids + (j + i) * stride, T, carry, y + i * T * W);
            else bound_text_apply(layer, rows.ids + (j + i) * stride, T, carry, counts ? &taps : NULL, false);
            stream_write(&stream, j + i, 1, carry);
        }
        if (j+n < rows.count) continue;
        bound_text_layer_close(layer);
        if (memory_budget) {
            model_drop_pages(r->model);
            for (size_t i = composition_matrix_begin(c, c->run[a].layer);
                 r->code_owner && i < composition_matrix_begin(c, c->run[a].layer + 1); ++i)
                quantized_release(r->code_owner, i);
        }
    }
    free(carry), free(x), free(y), free(z);
    return stream;
}

struct stream bound_text_sweep(const struct reference *r, struct rows rows, size_t stride,
                                const uint8_t *groups, uint64_t *counts)
{
    return sweep(r, rows, stride, 0, NULL, groups, counts);
}

struct stream bound_text_sweep_from(const struct reference *r, struct rows rows, size_t stride, unsigned from,
                                    const struct stream *prefix)
{
    return sweep(r, rows, stride, from, prefix, NULL, NULL);
}

void bound_text_forward(const struct model *m, const uint32_t *ids, unsigned tokens, float *merged, FILE *trace)
{
    const struct reference source = {.model = m};
    bound_text_reference_forward(&source, ids, tokens, merged, trace);
}
