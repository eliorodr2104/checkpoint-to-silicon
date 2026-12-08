#include "bound_text.h"

#include <stdlib.h>
#include <string.h>

#include "../frontend/ple.h"
#include "../../runtime/tech/ngram_hash.h"
#include "interpret.h"
#include "tech_hyper.h"
#include "tech_ngram.h"

const struct tensor *bound_text_head(const struct model *m)
{
    const struct composition *c = m->composition;
    return op_binding(c, c->epilogue + c->epilogue_count - 1, -1, SLOT_UNEMBED_WEIGHT)->tensor;
}

static struct matrix read_weight(const struct tensor *t, float **owned)
{
    if (!t) return (struct matrix){0};
    float *view;
    if (t->dtype == DTYPE_F32) {
        view = (float *)t->data;
    } else {
        const size_t n = tensor_elements(t);
        view = *owned = checked_malloc(n * sizeof(float));
        reference_widen(t, 0, n, view);
    }
    return (struct matrix){view, t->shape[0], t->rank > 1 ? t->shape[1] : 1};
}

static float *ple_embeddings(const struct model *m, unsigned layer, const uint32_t *ids, unsigned tokens)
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
    uint32_t context[NGRAM_MAX_ORDER - 1];
    ngram_context_start(&hash, context);
    for (unsigned t = 0; t < tokens; ++t) {
        uint64_t row[NGRAM_MAX_HEADS];
        ngram_rows(&hash, context, ids[t], row);
        for (unsigned h = 0; h < heads; ++h) {
            uint64_t at = row[h];
            unsigned piece = 0;
            while (piece < parts && at >= table[piece]->shape[0]) at -= table[piece++]->shape[0];
            check(piece < parts, "reference: PLE row %llu is outside its table", (unsigned long long)row[h]);
            reference_widen(table[piece], at * columns, columns, features + ((size_t)t * heads + h) * columns);
        }
    }
    free(table);
    return features;
}

static void bound_application(const struct model *m, const struct application *a, const uint32_t *ids, struct carry *carry)
{
    const struct composition *c = m->composition;
    const struct block *b = c->blocks + a->block;
    struct matrix *slot = calloc(b->bindings, sizeof(*slot));
    float **owned = calloc(b->bindings, sizeof(*owned));
    check(slot && owned, "reference: cannot allocate layer bindings");
    struct stacked_expert_source expert = {0};
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
            const unsigned at = o->first + s - slot_first[o->tech];
            const struct binding *binding = c->bindings[a->layer] + at;
            if (s == SLOT_EXPERT_GATE_UP) expert.gate_up = binding->tensor;
            else if (s == SLOT_EXPERT_DOWN) expert.down = binding->tensor;
            else if (binding->tensor && !slot[at].data) {
                check(!binding->row0 && !binding->stride && !binding->experts && binding->source == SRC_PLAIN,
                      "reference: unsupported bound tensor layout %s", binding->tensor->name);
                slot[at] = read_weight(binding->tensor, owned + at);
            }
        }
    }
    float *embedding = c->ngram_layer && c->ngram_layer[a->layer]
                      ? ple_embeddings(m, a->layer, ids, (unsigned)carry->T) : NULL;
    const struct layer_weights weights = {.slot = slot, .expert = reference_stacked_expert, .context = &expert,
                                          .ngram_embeddings = embedding};
    interpret_application(c, a, &weights, carry, NULL, false);
    free(embedding);
    for (unsigned i = 0; i < b->bindings; ++i) free(owned[i]);
    free(owned), free(slot);
}

void bound_text_forward(const struct model *m, const uint32_t *ids, unsigned tokens, float *merged, FILE *trace)
{
    const struct composition *c = m->composition;
    check(c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && c->residual.kind == RESIDUAL_HYPER && !c->loop.passes,
          "reference: unsupported bound decoder");
    check(tokens && tokens <= c->context, "reference: %u positions exceed the %u-position dense scope", tokens, c->context);
    const struct tensor *embedding = op_binding(c, c->prologue, -1, SLOT_EMBED_WEIGHT)->tensor;
    for (unsigned t = 0; t < tokens; ++t) {
        check(ids[t] < c->vocab, "reference: invalid token ID %u at position %u", ids[t], t);
        reference_widen(embedding, (size_t)ids[t] * c->width, c->width, merged + (size_t)t * c->width);
    }
    const struct op *merge = c->epilogue;
    check(merge->tech == TECH_HYPER_READ, "reference: missing final hyper read");
    const struct hyper_shape shape = {c->residual.streams, c->width, merge->p.hyper.rank, merge->p.hyper.eps};
    const size_t floats = (size_t)tokens * shape.width * shape.streams;
    struct carry s = {.T = tokens, .L = tokens, .h = checked_malloc(floats * sizeof(float))};
    reference_hyper_expand(&shape, merged, tokens, s.h);
    for (unsigned j = 0; j < c->run_count; ++j) {
        bound_application(m, c->run + j, ids, &s);
        check(!trace || fwrite(s.h, sizeof(float), floats, trace) == floats, "reference: cannot write hyper carry");
    }
    struct matrix weights[4] = {0};
    float *owned[4] = {0};
    for (enum slot slot = SLOT_HYPER_NORM; slot < SLOT_HYPER_INJECT; ++slot) {
        const unsigned at = slot - SLOT_HYPER_NORM;
        weights[at] = read_weight(op_binding(c, merge, -1, slot)->tensor, owned + at);
    }
    interpret_hyper_read(&merge->p.hyper, weights, s.h, c->width, tokens, merged, NULL);
    for (unsigned i = 0; i < 4; ++i) free(owned[i]);
    free(s.h);
}
