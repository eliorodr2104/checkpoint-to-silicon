// The calibration loop: one loop for every model, driven by
// the composition, never by a model_type. The interpreter taps every op input that feeds quantizable matrices; a
// matrix's Hessian is the sum over every application of it of its input's second moment, so loops, shared inputs and
// repeated layers need no special case.
//
// The run list is cut into segments: the shortest runs of applications after which none of their stored layers is
// applied again (one application per segment for a plain decoder; a loop's passes form one segment). Per segment the
// passes below run in order on the calibration rows' state, each declaring the per-layer resources it reads and writes:
// taps (moments measured on a copy of the state with the segment's current layers), prepare and quantize (each
// matrix waits for its prepared input), expert quantization on routed inputs when enabled, and forward (the state
// through the quantized layers,
// with routing counts). A segment's outputs (codes, refit routers, routing counts, the state after it) are what the
// per-layer cache stores under a chain key (calibrate_cache), so a hit skips every pass. MODELC_COMPENSATE=1 replaces taps,
// prepare and quantize by one pass that takes a layer's inputs in order and corrects its matrices (compensated_pass).
//
// The weights come from a store: the dense reference (reference.h, a running-sum model's carry streamed row by row) or
// the Inkling reference (inkling.h, the carry of all rows in memory). Each store keeps its batching and reduction
// order. The dense store taps CALIBRATION_CHUNK rows at a time, one row per application call; the other taps all rows
// in one call.
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <unistd.h>

#include "../common/util.h"
#include "../frontend/nvfp4.h"
#include "../frontend/ple.h"
#include "../reference/bound_text.h"
#include "../reference/inkling.h"
#include "sequential.h"

const char *calibrate_cache;
bool calibrate_cache_only;

enum { TAPS = TAP_CARRY };  // tap slots that feed matrices (interpret.h's TAP_Q .. TAP_DOWN)

// Per-layer resources the passes read and write: the calibration rows' state, the layer's FP32 weights, its inputs'
// moments and prepared factors, its codes, refit routers and routing counts.
enum resource { R_STATE = 1, R_WEIGHTS = 2, R_MOMENTS = 4, R_PREPARED = 8, R_CODES = 16, R_ROUTERS = 32, R_USES = 64 };
enum { R_CACHED = R_CODES | R_ROUTERS | R_USES | R_STATE };  // what outlives a segment: a cache entry

struct calibration;
struct segment;
struct pass {
    const char *name;
    unsigned in, out;
    bool (*applies)(const struct calibration *x, const struct segment *g);
    void (*run)(struct calibration *x, struct segment *g);
};

// One stored layer while its segment runs.
struct layer_work {
    double *h[TAPS];
    size_t n[TAPS], tokens;
    struct prepared p[TAPS];
    bool prepared[TAPS];
    bool alias;          // every application's attention reads one input: k and v take q's moment
    long place;          // byte offset of its moments in the park file (-1: none yet)
    bool parked;         // they are there now, not in h
};

struct segment {
    unsigned a0, a1, index, *layers, count;
    unsigned ready;      // resources produced so far (the passes' declarations, checked)
    double start;
};

enum carry_field { STATE_BLOCKS, STATE_PRE_BLOCKS, STATE_PREVIOUS, STATE_PASS, STATE_HAS_PRE, STATE_FIELDS };

// A store defines how calibration reads and runs the reference weights.
struct store {
    bool streamed;       // the carry is the stream alone: rows on disk, row by row
    bool layer_values;   // quantized layer matrices go back into the store as values (else read from their codes)
    void (*apply)(struct calibration *x, const struct application *a, struct carry *carry, const struct interpret_taps *taps);
    void (*open)(struct calibration *x, unsigned layer);       // its matrices widened, as they were (quantize)
    struct matrix *(*matrix)(struct calibration *x, unsigned layer, enum slot slot);
    void (*quantized)(struct calibration *x, unsigned layer, enum slot slot, float *values);
    void (*expert)(struct calibration *x, unsigned layer, unsigned e, float *gate_up, float *down);
    void (*experts_done)(struct calibration *x, unsigned layer, size_t i);
    void (*release)(struct calibration *x, unsigned layer);    // after its quantization
    void (*close)(struct calibration *x, unsigned layer);      // after its segment
    float *(*final)(struct calibration *x);                    // the FP model's final normed hidden states, all rows
    void (*begin)(struct calibration *x, struct carry *carry); // in memory: all rows embedded (the quantized embedding)
    float *(*model_matrix)(struct calibration *x, size_t i);   // head or embedding as FP32 (NULL: widen its tensor)
    void (*head_done)(struct calibration *x, float *word);
    void (*embedding_done)(struct calibration *x, float *embedding);
};

struct calibration {
    const struct model *m;
    const struct composition *c;
    struct quantized_model *q;
    struct rows rows;
    const struct expert_options *options;
    const struct store *store;
    const struct reference *fp;       // the FP reference the head's input comes from: q->values, or the head thread's own
    struct ple_bundle_reader *ple_bundle;
    bool model_values;                // the head's and embedding's values kept (an open, not mapped, dense reference)
    struct inkling_layer open;        // Inkling: the layer being quantized
    struct prepared expert_identity;  // nearest-rounding down input for the most recent padded hidden size
    struct stream stream;             // streamed state: each row's carry
    struct carry carry;               // in-memory state: all rows
    struct layer_work *work;          // per stored layer
    struct stream park;
    long park_end;
    // Error compensation (compensated_pass): the original model on the same rows. teacher (fd 0: off) holds its state
    // before layer `taught`, middle its stream between that layer's predecessor's attention and FFN.
    struct reference original;
    struct stream teacher, middle;
    unsigned taught;
    // The cache (calibrate_cache): the chain key, whether the chain still hits, the base keys' parts.
    unsigned char key[CC_SHA256_DIGEST_LENGTH];
    bool hits;
    double cached_seconds;
    size_t cached_carry_bytes;
    unsigned cached_carry[STATE_FIELDS];
    unsigned char rows_hash[CC_SHA256_DIGEST_LENGTH];
    unsigned char bound_hash[CC_SHA256_DIGEST_LENGTH];
    // MODELC_CACHE_CARRY=last (streamed stores): only the newest record keeps its carry. carry_record and carry_codes:
    // that record and where its carry starts; carryless: the last record read had none.
    char carry_record[1024];
    off_t carry_codes;
    bool carryless;
};

// Whether a streamed store's records keep the carry only in the newest one (MODELC_CACHE_CARRY=last): a stored layer
// holds its codes, and one carry of rows x width x streams floats (3 GB at 160 rows of 512 tokens of the hybrid
// checkpoint) is on disk, not one per layer. A resume reads the codes of every record and the carry of the newest.
static bool carry_last(const struct calibration *x)
{
    const char *v = getenv("MODELC_CACHE_CARRY");
    check(!v || !*v || !strcmp(v, "last") || !strcmp(v, "all"), "MODELC_CACHE_CARRY: expected last or all");
    return x->store->streamed && v && !strcmp(v, "last");
}

// ---- The composition's view: an entry's op and slot, a slot's input ----

static const struct op *entry_op(const struct composition *c, size_t i, enum slot *slot)
{
    const struct matrix_entry *e = c->matrices + i;
    const unsigned l = (unsigned)e->layer;
    const size_t at = (size_t)(e->binding - c->bindings[l]);
    const struct block *b = c->blocks + c->block_of[l];
    for (unsigned k = 0; k < b->count; ++k) {
        const struct op *o = b->ops + k;
        if (at >= o->first && at < o->first + (size_t)(slot_first[o->tech + 1] - slot_first[o->tech])) {
            *slot = (enum slot)(slot_first[o->tech] + (at - o->first));
            return o;
        }
    }
    fail("calibrate: matrix %s has no op", e->label);
}

static bool expert_slot(enum slot s)
{
    return s == SLOT_EXPERT_GATE || s == SLOT_EXPERT_UP || s == SLOT_EXPERT_DOWN || s == SLOT_EXPERT_GATE_UP;
}

// The tap whose moment a matrix in this slot is quantized against; -1: none (the MoE technology's own quantizer).
static int input_of(enum slot slot, bool alias)
{
    switch (slot) {
    case SLOT_Q: case SLOT_GATE: return TAP_Q;
    case SLOT_K: return alias ? TAP_Q : TAP_K;
    case SLOT_V: return alias ? TAP_Q : TAP_V;
    case SLOT_DELTA_QKV: case SLOT_DELTA_Q: case SLOT_DELTA_K: case SLOT_DELTA_V:
    case SLOT_DELTA_Z: case SLOT_DELTA_A: case SLOT_DELTA_B: return TAP_Q;
    case SLOT_O: case SLOT_DELTA_OUT: return TAP_O;
    case SLOT_FFN_GATE: case SLOT_FFN_UP: case SLOT_SHARED_UP: return TAP_MLP;
    case SLOT_FFN_DOWN: case SLOT_SHARED_DOWN: return TAP_DOWN;
    case SLOT_LATENT_DOWN: return TAP_ROUTED;
    case SLOT_LATENT_UP: return TAP_LATENT;
    case SLOT_QSA_Q: return TAP_INDEX;
    default: return -1;
    }
}

int matrix_input(const struct model *m, size_t i, enum slot *slot)
{
    const struct composition *c = m->composition;
    const struct op *o = entry_op(c, i, slot);
    if (o->tech == TECH_MOE && expert_slot(*slot)) return -1;
    const struct block *b = c->blocks + c->block_of[c->matrices[i].layer];
    bool alias = true;
    for (unsigned k = 0; k < b->count; ++k)
        if (b->ops[k].tech == TECH_ATTENTION && b->ops[k].p.attention.inputs == 3) alias = false;
    return input_of(*slot, alias);
}

// Matrix entries of stored layer l: [first, end).
static void layer_entries(const struct composition *c, unsigned l, size_t *first, size_t *end)
{
    *first = composition_matrix_begin(c, l), *end = composition_matrix_begin(c, l + 1);
}

// The MoE op of layer l, or NULL.
static const struct op *moe_of(const struct composition *c, unsigned l)
{
    const struct block *b = c->blocks + c->block_of[l];
    for (unsigned k = 0; k < b->count; ++k)
        if (b->ops[k].tech == TECH_MOE) return b->ops + k;
    return NULL;
}

// Entry i holds its MoE op's whole expert collection (the op's first entry), or nothing (its later ones).
// The entry holding its MoE op's experts: the op's first expert entry (its other entries, a shared expert or latent
// projections, are ordinary matrices).
static bool collection_first(const struct composition *c, size_t i)
{
    enum slot s, t;
    const struct op *o = entry_op(c, i, &s);
    size_t first, end;
    layer_entries(c, (unsigned)c->matrices[i].layer, &first, &end);
    return expert_slot(s) && (i == first || entry_op(c, i - 1, &t) != o || !expert_slot(t));
}

size_t calibrate_collection(const struct composition *c, unsigned l, const struct op **op)
{
    size_t first, end;
    layer_entries(c, l, &first, &end);
    for (size_t i = first; i < end; ++i) {
        enum slot s;
        if ((*op = entry_op(c, i, &s))->tech == TECH_MOE && collection_first(c, i)) return i;
    }
    return SIZE_MAX;
}

static bool routed(const struct calibration *x, unsigned l) { return x->store->streamed && x->options && moe_of(x->c, l); }

static unsigned target_visit(const struct expert_options *o, const struct application *a)
{
    for (unsigned i = 0; i < o->target_applications; ++i)
        if (o->target_run[i].layer == a->layer && o->target_run[i].pass == a->pass) return i;
    return o->target_applications;
}

static unsigned expert_width(const struct quantized_model *q, unsigned l, unsigned e, size_t i, unsigned E)
{
    return q->expert_bits ? q->expert_bits[(size_t)l * E + e] : q->bits[i];
}

// The expert's inner width as quantized: a whole number of groups (zero rows and columns pad it).
static size_t padded(size_t F) { return (F + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP; }
// W: the experts' input width; matrices 3 (gate, up, down) or 2 (up, down).
static size_t one_expert_bytes(size_t W, size_t F, unsigned matrices, unsigned bits)
{
    return (matrices - 1) * pack_bytes(padded(F), W, expert_gate_width(bits)) + pack_bytes(W, padded(F), expert_down_width(bits));
}

size_t calibrate_codes_bytes(const struct model *m, const struct quantized_model *q, size_t i)
{
    const struct composition *c = m->composition;
    const struct matrix_entry *e = c->matrices + i;
    const struct tensor *t = e->binding ? e->binding->tensor : NULL;
    if (e->layer >= 0) {
        enum slot s;
        const struct op *o = entry_op(c, i, &s);
        if (o->tech == TECH_MOE && expert_slot(s)) {
            if (!collection_first(c, i)) return 0;
            const struct moe_p *p = &o->p.moe;
            size_t total = 0;
            for (unsigned k = 0; k < p->experts; ++k)
                total += one_expert_bytes(p->latent ? p->latent : c->width, p->hidden, p->activation == ACT_SWIGLU ? 3 : 2,
                                          expert_width(q, (unsigned)e->layer, k, i, p->experts));
            return total;
        }
    }
    if (!t) return 0;
    const size_t columns = (size_t)t->shape[t->rank - 1];
    return pack_bytes(tensor_elements(t) / columns, columns, q->bits[i]);
}

// h (overwritten, freed) prepared with the rotation of its width.
static void prepare(double *h, size_t n, struct prepared *p)
{
    struct rotation rotation = rotation_make(n);
    quant_prepare(h, n, &rotation, p);
    free(h);
    rotation_free(&rotation);
}

// ---- The dense store (reference.h): a running sum, a row per call ----

static void dense_apply(struct calibration *x, const struct application *a, struct carry *carry, const struct interpret_taps *taps)
{
    reference_apply(x->m, reference_layer(&x->q->values, a->layer), carry->h, carry->T, taps);
}

static void dense_open(struct calibration *x, unsigned l) { reference_layer(&x->q->values, l); }

static struct matrix *dense_matrix(struct calibration *x, unsigned l, enum slot slot)
{
    static const enum role roles[SLOT_COUNT] = {[SLOT_Q] = ROLE_Q, [SLOT_K] = ROLE_K, [SLOT_V] = ROLE_V, [SLOT_O] = ROLE_O,
                                                [SLOT_FFN_GATE] = ROLE_GATE, [SLOT_FFN_UP] = ROLE_UP, [SLOT_FFN_DOWN] = ROLE_DOWN};
    return reference_slot(reference_layer(&x->q->values, l), roles[slot]);
}

static void dense_quantized(struct calibration *x, unsigned l, enum slot slot, float *values)
{
    struct matrix *w = dense_matrix(x, l, slot);
    free(w->data);
    w->data = values;
}

static void dense_expert(struct calibration *x, unsigned l, unsigned e, float *gate_up, float *down)
{
    const struct reference_layer *y = reference_layer(&x->q->values, l);
    const size_t F = x->m->expert_hidden, W = x->m->width;
    float *into[3] = {gate_up, gate_up + F * W, down};
    for (int which = 0; which < 3; ++which) {
        const struct matrix w = reference_expert(x->m, y, e, which, into[which]);
        if (w.data != into[which]) memcpy(into[which], w.data, w.rows * w.columns * sizeof(float));
    }
}

// The router rounded to FP16 as the runtime stores it; the C model reads the experts' codes from now on.
static void dense_experts_done(struct calibration *x, unsigned l, size_t i)
{
    struct reference_layer *y = reference_layer(&x->q->values, l);
    for (size_t k = 0; k < x->m->experts * x->m->width; ++k) y->router.data[k] = (float)(_Float16)y->router.data[k];
    y->packed = x->q->packed[i], y->bits = x->q->bits[i];
    model_drop_pages(x->m);
}

static void dense_close(struct calibration *x, unsigned l) { reference_release(&x->q->values, l); }

// The FP32 bytes of one widened layer (its experts stay compact): a sweep's window.
static size_t layer_bytes(const struct model *m)
{
    size_t bytes = 0;
    for (size_t i = 0; i < m->tensor_count; ++i)
        if (m->tagged[i].layer == 0 && m->tagged[i].expert < 0) bytes += tensor_elements(m->tensors + i) * sizeof(float);
    return bytes;
}

// The final hidden states of rows [first, first + count) into h (their place in all rows'), a sweep of their own:
// the same batches of rows as one sweep over all rows when first is a multiple of the sweep's batch.
struct final_job { const struct calibration *x; float *h; size_t part; bool own; };

static void final_part(void *context, unsigned worker, size_t k)
{
    (void)worker;
    const struct final_job *j = context;
    const struct calibration *x = j->x;
    const size_t W = x->m->width, L = x->rows.length, first = k * j->part;
    const size_t count = x->rows.count - first < j->part ? x->rows.count - first : j->part;
    struct reference own = *x->fp;  // its own layer slots (reference_layer widens into them): no other part's
    if (j->own) {
        own.layers = calloc(x->m->layers, sizeof(*own.layers));
        check(own.layers, "out of memory");
    }
    const struct reference *r = j->own ? &own : x->fp;
    float *h = j->h + first * L * W;
    struct stream s = stream_open(L * W * sizeof(float));
    for (size_t c = 0; c < count; ++c) reference_embed(r, NULL, x->rows.ids + (first + c) * L, L, h), stream_write(&s, c, 1, h);
    reference_sweep(r, &s, count, L, NULL, NULL, NULL);
    stream_read(&s, 0, count, h);
    for (size_t c = 0; c < count; ++c) reference_final_norm(r, h + c * L * W, L);
    stream_close(&s);
    if (j->own) free(own.layers);
}

// Under --memory (a mapped reference, not beside the loop already) the rows in parts side by side, each a whole number
// of the sweep's batches: every row's arithmetic is the one sweep's (a dense block runs row by row; a MoE layer's experts
// by batch). This is the tied model's head: the loop starts from its codes, so it cannot run beside the loop.
static float *dense_final(struct calibration *x)
{
    const struct model *m = x->m;
    const size_t W = m->width, L = x->rows.length, N = x->rows.count * L;
    const size_t batch = m->experts ? sweep_batch_rows(L) : 1;  // reference_sweep's
    float *h = checked_malloc(N * W * sizeof(float));  // one sgemm over all rows (the moment as before)
    const size_t batches = (x->rows.count + batch - 1) / batch;
    unsigned workers = 1;
    if (x->fp == &x->q->values && x->fp->mapped)  // an open reference's layers are widened (and folded) in place
        workers = memory_workers(0, layer_bytes(m) + batch * L * W * sizeof(float), batches < 4 ? (unsigned)batches : 4);
    const size_t part = (batches + workers - 1) / workers * batch;
    struct final_job job = {x, h, part, workers > 1};
    const double start = seconds();
    ordered_for((x->rows.count + part - 1) / part, workers, &job, final_part, NULL);
    fprintf(stderr, "quantize: final hidden states of %zu rows, %u at once, %.0f s\n", x->rows.count, workers, seconds() - start);
    return h;
}

static float *dense_model_matrix(struct calibration *x, size_t i)
{
    return i ? x->q->values.embedding : x->q->values.head.data;
}

static void dense_head_done(struct calibration *x, float *word)
{
    struct reference *r = &x->q->values;
    if (x->m->tied_embeddings) free(r->embedding), r->embedding = word;
    else free(r->head.data);
    r->head = (struct matrix){word, r->head.rows, x->m->width, false};
    quantized_release(x->q, 0);
    if (r->mapped) {  // the word (and a separate embedding) are read from their codes when used: rows, or per scoring
        if (x->m->tied_embeddings) r->embedding = NULL;
        free(word);
        r->head.data = NULL;
    }
}

static void dense_embedding_done(struct calibration *x, float *embedding)
{
    struct reference *r = &x->q->values;
    free(r->embedding);
    r->embedding = r->mapped ? (free(embedding), NULL) : embedding;
}

static const struct store dense_store = {true, true, dense_apply, dense_open, dense_matrix, dense_quantized,
                                         dense_expert, dense_experts_done, NULL, dense_close, dense_final, NULL,
                                         dense_model_matrix, dense_head_done, dense_embedding_done};

// ---- The Inkling store (inkling.h): the carry of all rows, a layer widened per application ----

static struct inkling *inkling_of(struct calibration *x) { return x->q->values.inkling; }

static void inkling_store_apply(struct calibration *x, const struct application *a, struct carry *carry,
                                const struct interpret_taps *taps)
{
    struct inkling *k = inkling_of(x);
    struct inkling_layer y;
    inkling_layer_open(k, a->layer, &y);  // its weights as they are now: codes where quantized
    const struct inkling_taps t = {taps ? taps->tap : NULL, taps ? taps->route : NULL, taps ? taps->context : NULL};
    inkling_apply(k, (struct inkling_state *)carry, a, &y, taps ? &t : NULL);
    inkling_layer_close(&y);
    model_drop_pages(x->m);
}

static void inkling_store_open(struct calibration *x, unsigned l) { inkling_layer_open(inkling_of(x), l, &x->open); }

static struct matrix *inkling_store_matrix(struct calibration *x, unsigned l, enum slot slot)
{
    (void)l;
    struct inkling_layer *y = &x->open;
    switch (slot) {
    case SLOT_Q: return &y->q;
    case SLOT_K: return &y->k;
    case SLOT_V: return &y->v;
    case SLOT_GATE: return &y->gate;
    case SLOT_O: return &y->o;
    default: fail("calibrate: no Inkling matrix in slot %s", slot_label(slot));
    }
}

static void inkling_store_quantized(struct calibration *x, unsigned l, enum slot slot, float *values)
{
    (void)x, (void)l, (void)slot;
    free(values);  // read from the codes
}

static void inkling_store_expert(struct calibration *x, unsigned l, unsigned e, float *gate_up, float *down)
{
    stacked_expert(x->m, l, e, gate_up, down);
}

static void inkling_store_release(struct calibration *x, unsigned l)
{
    (void)l;
    inkling_layer_close(&x->open);
    model_drop_pages(x->m);
}

static void inkling_store_begin(struct calibration *x, struct carry *carry)
{
    struct inkling_state s;
    inkling_begin(inkling_of(x), &s, x->rows.ids, x->rows.count, x->rows.length);
    *carry = s.carry;
}

static float *inkling_store_final(struct calibration *x)
{
    struct inkling_state s;
    inkling_store_begin(x, &s.carry);
    for (unsigned a = 0; a < x->c->run_count; ++a) inkling_store_apply(x, x->c->run + a, &s.carry, NULL);
    return inkling_finish(inkling_of(x), &s);
}

static const struct store inkling_store = {false, false, inkling_store_apply, inkling_store_open,
                                           inkling_store_matrix, inkling_store_quantized, inkling_store_expert, NULL,
                                           inkling_store_release, NULL, inkling_store_final, inkling_store_begin, NULL,
                                           NULL, NULL};

// ---- The codes file ----

// Every matrix at a page boundary, in an unlinked file in $TMPDIR, mapped shared.
static void codes_open(struct quantized_model *q, const struct model *m, size_t first, size_t end, int fd)
{
    const size_t page = (size_t)getpagesize();
    q->codes_offset = checked_malloc(q->count * sizeof(size_t));
    q->codes_bytes = 0;
    for (size_t i = first; i < end; ++i) {
        const size_t bytes = calibrate_codes_bytes(m, q, i);
        check(bytes <= SIZE_MAX - page + 1, "quantize: codes size overflows");
        q->codes_offset[i] = q->codes_bytes;
        const size_t aligned = (bytes + page - 1) / page * page;
        check(aligned <= (size_t)INT64_MAX - q->codes_bytes, "quantize: codes file is too large");
        q->codes_bytes += aligned;
    }
    q->codes_fd = fd;
    check(ftruncate(q->codes_fd, (off_t)q->codes_bytes) == 0, "quantize: cannot size the codes file");
    q->codes = mmap(NULL, q->codes_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, q->codes_fd, 0);
    check(q->codes != MAP_FAILED, "quantize: cannot map the codes file");
}

// Matrix i's place for its codes (the codes file's, or allocated).
static uint8_t *codes_place(struct quantized_model *q, size_t i, size_t bytes)
{
    q->packed_bytes[i] = bytes;
    q->packed[i] = q->codes ? q->codes + q->codes_offset[i] : checked_malloc(bytes);
    return q->packed[i];
}

// GPTQ of w (data, or widened from source) against p into matrix i's codes; the FP16 values, or NULL when !keep.
static float *quantize_one(const struct matrix *w, const struct tensor *source, const struct prepared *p,
                           struct quantized_model *q, size_t i, bool keep, unsigned workers)
{
    const size_t R = w->rows, W = w->columns;
    uint8_t *codes = codes_place(q, i, pack_bytes(R, W, q->bits[i]));
    float *values = keep ? checked_malloc(R * W * sizeof(float)) : NULL;
    quantize_rows(w->data, source, R, W, p, q->bits[i], values, codes, workers);
    return values;
}

// ---- The cache (calibrate_cache): chain keys and entries ----

static const char quantizer_version[] = "modelc calibration 3";  // change it when any quantizer's arithmetic changes

static void hash_bytes(CC_SHA256_CTX *h, const void *data, size_t size)
{
    for (const uint8_t *p = data; size;) {
        const size_t part = size < (1u << 28) ? size : 1u << 28;  // CC_LONG is 32 bits
        CC_SHA256_Update(h, p, (CC_LONG)part);
        p += part, size -= part;
    }
}

static void hash_tensor(CC_SHA256_CTX *h, const struct model *m, const struct tensor *t)
{
    hash_bytes(h, t->name, strlen(t->name) + 1);
    // A cold cache scans the whole checkpoint for the head key. Retire file pages as they enter the digest.
    for (size_t f = 0; memory_budget && f < m->file_count; ++f) {
        const struct mapped file = m->files[f];
        const uintptr_t offset = (uintptr_t)t->data - (uintptr_t)file.data;
        if (file.fd < 0 || file.size <= memory_budget || offset > file.size || t->bytes > file.size - offset) continue;
        const size_t window = 32u << 20;
        for (size_t at = 0; at < t->bytes; at += window) {
            const size_t n = t->bytes - at < window ? t->bytes - at : window;
            hash_bytes(h, t->data + at, n);
            drop_range(file, offset + at, n);
        }
        return;
    }
    hash_bytes(h, t->data, t->bytes);
}

// A binding's tensors and block scales; for an encoded one without bound scales (NVFP4, MXFP8) every tensor named
// after it (its scales and factors).
static void hash_binding(CC_SHA256_CTX *h, const struct model *m, const struct binding *b)
{
    if (!b->tensor) return;
    const struct tensor *const *each = b->experts ? b->experts : &b->tensor;
    const size_t count = b->experts ? m->experts : 1;
    for (size_t e = 0; e < count; ++e) {
        if (each[e]) hash_tensor(h, m, each[e]);
        const struct tensor *scale = b->expert_scales ? b->expert_scales[e] : e ? NULL : b->scale;
        if (scale) hash_tensor(h, m, scale);
    }
    hash_bytes(h, &b->row0, sizeof(b->row0)), hash_bytes(h, &b->stride, sizeof(b->stride));
    if (b->source == SRC_PLAIN || b->scale || b->expert_scales) return;
    const size_t n = strlen(b->tensor->name);
    for (size_t i = 0; i < m->tensor_count; ++i)
        if (m->tensors + i != b->tensor && !strncmp(m->tensors[i].name, b->tensor->name, n)) hash_tensor(h, m, m->tensors + i);
}

static void hash_layer(CC_SHA256_CTX *h, const struct calibration *x, unsigned l)
{
    for (unsigned i = 0; i < x->c->blocks[0].bindings; ++i) hash_binding(h, x->m, x->c->bindings[l] + i);
    const bool *folds = x->q->values.folds;
    const bool fold[2] = {folds && folds[2 * l], folds && folds[2 * l + 1]};
    hash_bytes(h, fold, sizeof(fold));
}

static void key_hex(const unsigned char key[CC_SHA256_DIGEST_LENGTH], char *path, size_t size, const char *kind)
{
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(hex + 2 * i, 3, "%02x", key[i]);
    snprintf(path, size, "%s/%s.%s", calibrate_cache, hex, kind);
}

// An entry is a file of records: codes, then in a segment's the state after it (part 1). It is written to a temporary
// name, synced and renamed, so a reader sees it whole or not at all. Each part's checksum is in an extended attribute of
// the file: renames keep it, and the carry can be cut off (MODELC_CACHE_CARRY=last) without touching it. A copy without
// it (rsync -a, cp -X, Python's shutil) is a miss.
struct entry_sums { uint64_t bytes[2]; unsigned char hash[2][CC_SHA256_DIGEST_LENGTH]; };
struct entry {
    FILE *file;
    char path[1024], temporary[1040];
    struct entry_sums sums;
    unsigned part;         // written: the part being put, its hash so far
    CC_SHA256_CTX sum;
    const char *damage;    // read: why its bytes are not the ones written, or NULL
    bool carryless;        // read: cut after its codes
};
static const char entry_attribute[] = "modelc.sha256";

// Before anything is read into the model or the carry. codes_only: the carry's size, not its bytes.
static void entry_verify(struct entry *e, bool codes_only)
{
    const int fd = fileno(e->file);
    struct stat st;
    struct entry_sums *s = &e->sums;
    e->damage = NULL, e->carryless = false;
    if (fstat(fd, &st) || fgetxattr(fd, entry_attribute, s, sizeof(*s), 0, 0) != sizeof(*s)) {
        e->damage = "has no checksum";
        return;
    }
    e->carryless = s->bytes[1] && (uint64_t)st.st_size == s->bytes[0];
    if (!e->carryless && (uint64_t)st.st_size != s->bytes[0] + s->bytes[1]) {
        e->damage = "is not as long as it was written";
        return;
    }
    const size_t block = 1u << 20;
    uint8_t *data = checked_malloc(block);
    for (int part = 0; !e->damage && part < (e->carryless || codes_only ? 1 : 2); ++part) {
        CC_SHA256_CTX h;
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Init(&h);
        for (uint64_t left = s->bytes[part], n; left; left -= n) {
            n = left < block ? left : block;
            if (fread(data, 1, n, e->file) != n) break;  // the hash will not match
            hash_bytes(&h, data, n);
        }
        CC_SHA256_Final(hash, &h);
        if (s->bytes[part] && memcmp(hash, s->hash[part], sizeof(hash))) e->damage = "does not match its checksum";
    }
    free(data);
    rewind(e->file);
}

static bool entry_read(struct entry *e, const unsigned char key[CC_SHA256_DIGEST_LENGTH], const char *kind)
{
    key_hex(key, e->path, sizeof(e->path), kind);
    if (calibrate_cache_only) {
        const int fd = open(e->path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        check(fd >= 0, "cache-only: %s miss at %s: %s", kind, e->path, strerror(errno));
        struct stat st;
        check(!fstat(fd, &st) && S_ISREG(st.st_mode), "cache-only: %s is not a regular cache file", e->path);
        e->file = fdopen(fd, "rb");
        check(e->file, "cache-only: cannot open %s: %s", e->path, strerror(errno));
    } else e->file = fopen(e->path, "rb");
    if (!e->file) return false;
    entry_verify(e, calibrate_cache_only);
    if (!e->damage || calibrate_cache_only) return true;  // cache-only: what is wrong with its structure is said first
    fprintf(stderr, "cache: %s %s; calibrating again\n", e->path, e->damage);
    fclose(e->file);
    return false;
}

static void entry_finish_read(struct entry *e)
{
    if (calibrate_cache_only) {
        const off_t at = ftello(e->file);
        struct stat st;
        check(at >= 0 && fgetc(e->file) == EOF && !ferror(e->file) && !fstat(fileno(e->file), &st) && st.st_size == at,
              "cache-only: %s has trailing bytes or a read error", e->path);
        check(!e->damage, "cache-only: %s %s", e->path, e->damage);
    }
    fclose(e->file);
}

static void entry_write(struct entry *e, const unsigned char key[CC_SHA256_DIGEST_LENGTH], const char *kind)
{
    key_hex(key, e->path, sizeof(e->path), kind);
    snprintf(e->temporary, sizeof(e->temporary), "%s.%d", e->path, (int)getpid());
    e->file = fopen(e->temporary, "wb");
    check(e->file, "cache: cannot write %s: %s", e->temporary, strerror(errno));
    e->sums = (struct entry_sums){0}, e->part = 0;
    CC_SHA256_Init(&e->sum);
}

static void entry_end_part(struct entry *e)
{
    CC_SHA256_Final(e->sums.hash[e->part++], &e->sum);
    CC_SHA256_Init(&e->sum);
}

static void entry_commit(struct entry *e)
{
    entry_end_part(e);
    const int fd = fileno(e->file);
    check(!fflush(e->file) && !fsetxattr(fd, entry_attribute, &e->sums, sizeof(e->sums), 0, 0) && !fsync(fd)
          && !fclose(e->file) && !rename(e->temporary, e->path), "cache: cannot write %s: %s", e->path, strerror(errno));
}

static void put(struct entry *e, const void *data, size_t size)
{
    check(fwrite(data, 1, size, e->file) == size, "cache: cannot write %s", e->temporary);
    hash_bytes(&e->sum, data, size), e->sums.bytes[e->part] += size;
}

static void get(struct entry *e, void *data, size_t size)
{
    check(fread(data, 1, size, e->file) == size, "cache: %s is truncated", e->path);
}

// Matrix i's codes as a record: its byte count, then the bytes.
static void put_codes(struct entry *e, const struct quantized_model *q, size_t i)
{
    put(e, &q->packed_bytes[i], sizeof(size_t));
    if (q->packed_bytes[i]) put(e, q->packed[i], q->packed_bytes[i]);
    if (memory_budget) quantized_release(q, i);
}

static void get_codes(struct entry *e, struct quantized_model *q, size_t i)
{
    size_t bytes;
    get(e, &bytes, sizeof(bytes));
    if (calibrate_cache_only || q->values.model->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1)
        check(bytes == calibrate_codes_bytes(q->values.model, q, i), "cache: %s has a wrong byte count for matrix %zu", e->path, i);
    if (!bytes) return;
    check(!q->codes || bytes <= calibrate_codes_bytes(q->values.model, q, i), "cache: %s does not fit", e->path);
    get(e, codes_place(q, i, bytes), bytes);
    quantized_release(q, i);
}

static void hash_applications(CC_SHA256_CTX *h, const struct application *run, unsigned count)
{
    hash_bytes(h, &count, sizeof(count));
    for (unsigned i = 0; i < count; ++i) {
        const unsigned fields[] = {run[i].block, run[i].layer, run[i].pass, run[i].control};
        hash_bytes(h, fields, sizeof(fields));
    }
}

// Hash the bound decoder's configuration and the PLE rows its exact calibration requests actually fetch. The table
// is external to the composition's weight bindings, and other table rows cannot affect a calibration record.
static void bound_cache_context(struct calibration *x)
{
    CC_SHA256_CTX h;
    CC_SHA256_Init(&h);
    static const char version[] = "bound text calibration 1";
    hash_bytes(&h, version, sizeof(version));
    if (composition_rounds_inputs(x->c)) {  // the taps of matrices rounding their inputs are rounded too
        static const char rounded[] = "e4m3 block inputs 1";
        hash_bytes(&h, rounded, sizeof(rounded));
    }
    hash_applications(&h, x->c->run, x->c->run_count);
    char digest[65], *config = model_config_path(x->m->directory);
    sha256_file(config, digest);
    hash_bytes(&h, digest, sizeof(digest));
    free(config);
    if (x->c->indexed_attention) {
        static const char index_version[] = "qsa calibration 1";
        hash_bytes(&h, index_version, sizeof(index_version));
        hash_bytes(&h, &x->c->context, sizeof(x->c->context));
        for (unsigned a = 0; a < x->c->run_count; ++a) {
            const struct application *visit = x->c->run + a;
            const struct block *block = x->c->blocks + visit->block;
            for (unsigned i = 0; i < block->count; ++i) {
                const struct op *o = block->ops + i;
                if (o->tech != TECH_ATTENTION || !o->p.attention.index_heads) continue;
                for (enum slot s = SLOT_QSA_QK; s <= SLOT_QSA_K_NORM; ++s)
                    hash_binding(&h, x->m, op_binding(x->c, o, visit->layer, s));
                model_drop_pages(x->m);
            }
        }
    }
    const struct ple_manifest *ple = x->m->ple;
    if (ple) {
        const size_t columns = (ple->order - 1) * ple->heads_per * ple->row_bytes / sizeof(uint16_t);
        const size_t L = x->rows.length;
        for (unsigned l = 0; l < x->c->layers; ++l) {
            if (!x->c->ngram_layer || !x->c->ngram_layer[l]) continue;
            for (size_t r = 0; r < x->rows.count; ++r) {
                float *features = bound_text_ple_inputs(x->m, l, x->rows.ids + r * L, (unsigned)L);
                hash_bytes(&h, features, L * columns * sizeof(float));
                free(features);
            }
            model_drop_pages(x->m);
        }
    }
    CC_SHA256_Final(x->bound_hash, &h);
}

// The key of a model-level matrix: its width, its tensor and, for the head, what its input moment depends on (every
// layer and the calibration rows).
static void model_key(const struct calibration *x, size_t i, unsigned char key[CC_SHA256_DIGEST_LENGTH])
{
    CC_SHA256_CTX h;
    CC_SHA256_Init(&h);
    hash_bytes(&h, quantizer_version, sizeof(quantizer_version));
    const char *factor = quant_factor_variant();
    if (factor) hash_bytes(&h, factor, strlen(factor) + 1);
    hash_bytes(&h, &i, sizeof(i)), hash_bytes(&h, &x->q->bits[i], sizeof(unsigned));
    hash_binding(&h, x->m, x->c->matrices[i].binding);
    if (!i) {
        hash_bytes(&h, x->rows_hash, sizeof(x->rows_hash));
        if (x->c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) hash_bytes(&h, x->bound_hash, sizeof(x->bound_hash));
        if (x->c->loop.passes) hash_applications(&h, x->c->run, x->c->run_count);
        for (unsigned k = 0; k < sizeof(x->c->model_bindings) / sizeof(*x->c->model_bindings); ++k)
            hash_binding(&h, x->m, x->c->model_bindings + k);
        for (unsigned l = 0; l < x->c->layers; ++l) hash_layer(&h, x, l);
    }
    model_drop_pages(x->m);
    CC_SHA256_Final(key, &h);
}

// K_s = H(K_{s-1}, the segment's widths, its layers' tensors, routing options and targets).
static void segment_key(struct calibration *x, const struct segment *g)
{
    CC_SHA256_CTX h;
    CC_SHA256_Init(&h);
    hash_bytes(&h, x->key, sizeof(x->key));
    if (g->a1 - g->a0 > g->count) hash_applications(&h, x->c->run + g->a0, g->a1 - g->a0);
    const size_t N = x->rows.count * x->rows.length, E = x->m->experts;
    for (unsigned j = 0; j < g->count; ++j) {
        const unsigned l = g->layers[j];
        size_t first, end;
        layer_entries(x->c, l, &first, &end);
        hash_bytes(&h, &l, sizeof(l)), hash_bytes(&h, x->q->bits + first, (end - first) * sizeof(unsigned));
        if (x->q->expert_bits) hash_bytes(&h, x->q->expert_bits + (size_t)l * E, E * sizeof(unsigned));
        if (x->options && x->options->targets && x->store->streamed)
            hash_bytes(&h, x->options->targets + (size_t)l * N * E, N * E * sizeof(float));
        hash_layer(&h, x, l);
    }
    if (x->options && x->options->target_run)
        for (unsigned a = g->a0; a < g->a1; ++a) {
            const unsigned v = target_visit(x->options, x->c->run + a);
            hash_bytes(&h, &v, sizeof(v));
            if (v < x->options->target_applications) hash_bytes(&h, x->options->targets + (size_t)v * N * E, N * E * sizeof(float));
        }
    model_drop_pages(x->m);
    CC_SHA256_Final(x->key, &h);
}

static struct reference original_of(const struct reference *r);

// The base of the chain: the rows, the routing options, and the codes of what embeds them.
static void chain_start(struct calibration *x)
{
    CC_SHA256_CTX h;
    CC_SHA256_Init(&h);
    hash_bytes(&h, quantizer_version, sizeof(quantizer_version));
    const char *factor = quant_factor_variant();
    if (factor) hash_bytes(&h, factor, strlen(factor) + 1);
    hash_bytes(&h, x->rows_hash, sizeof(x->rows_hash));
    if (x->c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) hash_bytes(&h, x->bound_hash, sizeof(x->bound_hash));
    const struct expert_options *o = x->options;
    const bool route = o != NULL;
    hash_bytes(&h, &route, sizeof(route));
    if (o) {
        hash_bytes(&h, &o->weighting, sizeof(o->weighting)), hash_bytes(&h, &o->prior, sizeof(o->prior));
        hash_bytes(&h, &o->focus, sizeof(o->focus));
        const bool refit = o->targets != NULL;
        hash_bytes(&h, &refit, sizeof(refit));
        if (o->language) hash_bytes(&h, o->language, x->rows.count);
    }
    const size_t i = x->m->tied_embeddings ? 0 : x->q->count - 1;
    hash_bytes(&h, x->q->packed[i], x->q->packed_bytes[i]);
    if (quant_compensate() && (!x->m->experts || x->options)) {
        // Compensation fits against the unquantized teacher embedding; include it even in cache-only mode.
        struct reference orig = original_of(&x->q->values);
        const size_t L = x->rows.length, W = x->m->width;
        float *row = checked_malloc(L * W * sizeof(float));
        for (size_t k = 0; k < x->rows.count; ++k) {
            reference_embed(&orig, NULL, x->rows.ids + k * L, L, row);
            hash_bytes(&h, row, L * W * sizeof(float));
        }
        free(row);
        if (x->q->values.mapped) free(orig.layers);
    }
    if (memory_budget) quantized_release(x->q, i);
    CC_SHA256_Final(x->key, &h);
    x->hits = true;
}

static void put_state(struct calibration *x, struct entry *e)
{
    const size_t W = x->m->width;
    if (x->store->streamed) {
        const size_t bytes = x->stream.row_bytes;
        float *row = checked_malloc(bytes);
        for (size_t r = 0; r < x->rows.count; ++r) stream_read(&x->stream, r, 1, row), put(e, row, bytes);
        free(row);
        return;
    }
    const struct carry *s = &x->carry;
    const size_t bytes = s->T * W * sizeof(float);
    const unsigned has_pre = s->pre_h != NULL, counts[5] = {s->n, s->pre_n, s->previous_count, s->pass, has_pre};
    put(e, counts, sizeof(counts));
    put(e, s->h, bytes);
    for (unsigned k = 0; k < s->n; ++k) put(e, s->B[k], bytes);
    if (has_pre) put(e, s->pre_h, bytes);
    for (unsigned k = 0; k < s->previous_count; ++k) put(e, s->previous[k], bytes);
}

static void get_state(struct calibration *x, struct entry *e)
{
    const size_t W = x->m->width;
    if (x->store->streamed) {
        const size_t bytes = x->stream.row_bytes;
        float *row = checked_malloc(bytes);
        for (size_t r = 0; r < x->rows.count; ++r) get(e, row, bytes), stream_write(&x->stream, r, 1, row);
        free(row);
        return;
    }
    struct carry *s = &x->carry;
    const size_t T = s->T, bytes = T * W * sizeof(float), mapped_bytes = s->mapped_bytes;
    float **B = s->B;
    carry_clear(s);
    unsigned counts[5];
    get(e, counts, sizeof(counts));
    *s = (struct carry){.T = T, .L = x->rows.length, .mapped_bytes = mapped_bytes, .B = B, .n = counts[0], .pre_n = counts[1],
                        .previous_count = counts[2], .pass = counts[3]};
    check(s->n <= x->m->layers + 2 && s->previous_count <= CARRY_PREVIOUS, "cache: %s: bad state", e->path);
    get(e, s->h = carry_buffer(s, W), bytes);
    for (unsigned k = 0; k < s->n; ++k) get(e, s->B[k] = carry_buffer(s, W), bytes);
    if (counts[4]) get(e, s->pre_h = carry_buffer(s, W), bytes);
    for (unsigned k = 0; k < s->previous_count; ++k) get(e, s->previous[k] = carry_buffer(s, W), bytes);
}

static size_t carry_product(size_t a, size_t b, const struct entry *e)
{
    check(!a || b <= SIZE_MAX / a, "cache-only: %s: calibration carry size overflow", e->path);
    return a * b;
}

// Every strict hit ends at the carry record. Its shape follows the application list, without embedding or running rows.
static void skip_state(struct calibration *x, struct entry *e, const struct segment *g)
{
    size_t matrices = 1;
    if (!x->store->streamed) {
        const struct composition *c = x->c;
        unsigned *state = x->cached_carry;
        for (unsigned i = g->a0; i < g->a1; ++i) {
            const struct application *a = c->run + i;
            if (a->control & CONTROL_SAVE) state[STATE_PRE_BLOCKS] = state[STATE_BLOCKS], state[STATE_HAS_PRE] = 1;
            if (a->control & CONTROL_RESTART) {
                check(state[STATE_HAS_PRE] && state[STATE_BLOCKS] > state[STATE_PRE_BLOCKS],
                      "cache-only: %s: invalid carry restart", e->path);
                state[STATE_PREVIOUS] = state[STATE_BLOCKS] - state[STATE_PRE_BLOCKS];
                check(state[STATE_PREVIOUS] <= CARRY_PREVIOUS, "cache-only: %s: too many saved message sources", e->path);
                state[STATE_BLOCKS] = state[STATE_PRE_BLOCKS];
            }
            const struct block *b = c->blocks + a->block;
            if (c->residual.block && a->layer % c->residual.block == 0)
                for (unsigned j = 0; j < b->count; ++j)
                    state[STATE_BLOCKS] += b->ops[j].tech == TECH_WRITE && b->ops[j].p.write.partial;
            check(state[STATE_BLOCKS] <= x->m->layers + 2, "cache-only: %s: too many saved block states", e->path);
            if (c->loop.passes && a->layer + 1u == c->loop.end) ++state[STATE_PASS];
        }
        unsigned saved[STATE_FIELDS];
        get(e, saved, sizeof(saved));
        check(!memcmp(saved, state, sizeof(saved)), "cache-only: %s: invalid calibration carry counts", e->path);
        matrices += state[STATE_BLOCKS] + state[STATE_PREVIOUS] + state[STATE_HAS_PRE];
    }
    const size_t tokens = carry_product(x->rows.count, x->rows.length, e);
    const size_t streams = x->c->residual.streams ? x->c->residual.streams : 1;
    const size_t width = carry_product(x->m->width, streams, e);
    const size_t bytes = carry_product(carry_product(tokens, width, e), sizeof(float), e);
    const size_t extent = carry_product(matrices, bytes, e);
    const off_t at = ftello(e->file);
    struct stat st;
    check(at >= 0 && !fstat(fileno(e->file), &st) && st.st_size >= at, "cache-only: %s is truncated or unreadable", e->path);
    const uintmax_t present = (uintmax_t)(st.st_size - at);
    check(present >= extent, "cache-only: %s is truncated in the calibration carry", e->path);
    check(present == extent, "cache-only: %s has trailing bytes or a read error", e->path);
    check(!fseeko(e->file, st.st_size, SEEK_SET), "cache-only: cannot skip carry in %s", e->path);
    check(extent <= SIZE_MAX - x->cached_carry_bytes, "cache-only: calibration carry size overflow");
    x->cached_carry_bytes += extent;
}

// A segment's entry: per layer its entries' codes, its refit router and routing counts; then the state after it.
static void segment_store(struct calibration *x, const struct segment *g)
{
    struct entry e;
    entry_write(&e, x->key, "segment");
    const size_t E = x->m->experts, W = x->m->width;
    for (unsigned j = 0; j < g->count; ++j) {
        const unsigned l = g->layers[j];
        size_t first, end;
        layer_entries(x->c, l, &first, &end);
        for (size_t i = first; i < end; ++i) put_codes(&e, x->q, i);
        const bool router = x->q->routers && x->q->routers[l];
        put(&e, &router, sizeof(router));
        if (router) put(&e, x->q->routers[l], E * W * sizeof(float));
        if (E) put(&e, x->q->expert_uses + (size_t)l * E, E * sizeof(uint32_t));
    }
    const off_t codes = ftello(e.file);
    entry_end_part(&e);
    put_state(x, &e);
    entry_commit(&e);
    if (!carry_last(x)) return;
    // The previous record's carry is consumed: this one's follows it. Cut after the rename, so a crash keeps one.
    check(!x->carry_record[0] || !truncate(x->carry_record, x->carry_codes), "cache: cannot drop the carry of %s",
          x->carry_record);
    snprintf(x->carry_record, sizeof(x->carry_record), "%s", e.path), x->carry_codes = codes;
}

static bool segment_load(struct calibration *x, struct segment *g)
{
    struct entry e;
    if (!entry_read(&e, x->key, "segment")) return false;
    const size_t E = x->m->experts, W = x->m->width;
    for (unsigned j = 0; j < g->count; ++j) {
        const unsigned l = g->layers[j];
        size_t first, end;
        layer_entries(x->c, l, &first, &end);
        for (size_t i = first; i < end; ++i) get_codes(&e, x->q, i);
        uint8_t router;
        _Static_assert(sizeof(router) == sizeof(bool), "calibration record uses one byte for the router flag");
        get(&e, &router, sizeof(router));
        check(router <= 1, "cache: %s: bad router flag", e.path);
        if (router) {
            check(x->q->routers, "cache: %s has a refit router this compile does not", e.path);
            free(x->q->routers[l]);
            get(&e, x->q->routers[l] = checked_malloc(E * W * sizeof(float)), E * W * sizeof(float));
        }
        if (E) get(&e, x->q->expert_uses + (size_t)l * E, E * sizeof(uint32_t));
    }
    const off_t codes = ftello(e.file);
    x->carryless = e.carryless;
    if (calibrate_cache_only) skip_state(x, &e, g);
    else if (!x->carryless) get_state(x, &e);
    if (carry_last(x) && !calibrate_cache_only)
        snprintf(x->carry_record, sizeof(x->carry_record), "%s", e.path), x->carry_codes = codes;
    entry_finish_read(&e);
    g->ready |= R_CACHED;
    return true;
}

// The next segment from the cache. The first miss ends the hits, and calibration goes on from the state after the last
// one: x->stream or x->carry holds it unless that record's carry was cut off.
static bool segment_cached(struct calibration *x, struct segment *g)
{
    if (!calibrate_cache) return false;
    segment_key(x, g);
    if (x->hits && segment_load(x, g)) return true;
    check(!x->carryless, "cache: no record of layer %u follows the one whose carry was dropped (MODELC_CACHE_CARRY=last); "
                         "remove %s", g->layers[0], calibrate_cache);
    return x->hits = false;
}

// ---- Taps: the moments of every matrix input over the segment's applications ----

struct tap_context {
    struct calibration *x;
    unsigned layer;
    size_t offset, tokens;   // streamed: the row's first token within the chunk, the chunk's tokens
    float *buffer[TAPS];     // streamed: the chunk's inputs, summed at the end of the chunk
    size_t columns[TAPS];
    bool filled[TAPS];
};

static void tap_moment(void *context, int slot, const float *in, size_t T, size_t columns)
{
    struct tap_context *t = context;
    struct layer_work *w = t->x->work + t->layer;
    if (slot >= TAPS || slot == TAP_GATE || ((slot == TAP_K || slot == TAP_V) && w->alias)) return;
    if (slot == TAP_Q) __atomic_fetch_add(&w->tokens, T, __ATOMIC_RELAXED);  // rows side by side (row_workers)
    if (!w->h[slot]) w->h[slot] = moment_new(columns), w->n[slot] = columns;
    if (!t->x->store->streamed) {
        moment_add(w->h[slot], in, T, columns);
        return;
    }
    if (!t->buffer[slot]) t->buffer[slot] = checked_malloc(t->tokens * columns * sizeof(float)), t->columns[slot] = columns;
    memcpy(t->buffer[slot] + t->offset * columns, in, T * columns * sizeof(float));
    t->filled[slot] = true;
}

// The loop's pooled moments wait in a file between a layer's applications in a segment: twelve looped layers' at once
// would add ~2.9 GB to the sweep's peak on Inkling 2 Mini. out: written at the layer's offset and freed; else read back.
static void park(struct calibration *x, unsigned l, bool out)
{
    struct layer_work *w = x->work + l;
    if (out == w->parked) return;
    if (!x->park.fd) x->park = stream_open(1);
    if (w->place < 0) {  // the taps a layer has are the same in every application: one place each
        w->place = x->park_end;
        for (int k = 0; k < TAPS; ++k) x->park_end += (long)(w->n[k] * w->n[k] * sizeof(double));
    }
    size_t offset = (size_t)w->place;
    for (int k = 0; k < TAPS; ++k) {
        if (!w->n[k]) continue;
        const size_t bytes = w->n[k] * w->n[k] * sizeof(double);
        if (out) {
            stream_write(&x->park, offset, bytes, w->h[k]);
            free(w->h[k]), w->h[k] = NULL;
        } else {
            w->h[k] = moment_new(w->n[k]);
            stream_read(&x->park, offset, bytes, w->h[k]);
        }
        offset += bytes;
    }
    w->parked = out;
}

// The next application of layer l after a within the segment, or a1.
static unsigned next_use(const struct calibration *x, const struct segment *g, unsigned a, unsigned l)
{
    for (++a; a < g->a1 && x->c->run[a].layer != l; ++a) {}
    return a;
}

// Under --memory, the streamed passes run a chunk's rows side by side (at most 4: the forwards are BLAS-bound and the
// SME units are shared per cluster). Each row's application is the one it had alone (its own carry, per-thread scratch,
// interpret.c), the taps write disjoint places of the chunk's buffers and the moments are still summed per chunk in
// order, so every bit is the same. The layer must be widened before (reference_layer is not thread-safe): the first
// row runs alone, which also makes every lazy allocation of tap_moment.
static unsigned row_workers(const struct calibration *x, size_t rows)
{
    const struct model *m = x->m;
    const size_t L = x->rows.length, W = m->width, F = m->experts ? m->expert_hidden : m->hidden;
    const size_t bytes = (L * L + L * (8 * W + 3 * F) + (m->experts ? 3 * F * W : 0)) * sizeof(float);
    return memory_workers(0, bytes, rows < 4 ? (unsigned)rows : 4);
}

struct taps_job { struct calibration *x; const struct application *a; float *rows; struct tap_context *own; bool attention_only; };

static void tap_row(void *context, unsigned worker, size_t k)
{
    const struct taps_job *j = context;
    const size_t W = j->x->m->width, L = j->x->rows.length, r = k + 1;  // row 0 ran alone
    struct tap_context *t = j->own + worker;
    t->offset = r * L;
    const struct interpret_taps taps = {.tap = tap_moment, .context = t, .attention_only = j->attention_only};
    struct carry row = {.T = L, .L = L, .h = j->rows + r * L * W};
    j->x->store->apply(j->x, j->a, &row, &taps);
}

// A chunk's moments on a thread of their own while the next chunk's rows run (under --memory, when a second set of tap
// buffers fits): each moment still gets the chunks in order (the next job starts after this one is joined) and each
// sum is moment_add's alone, so the bits are the same.
struct moment_job {
    struct layer_work *w;
    float *buffer[TAPS];
    size_t columns[TAPS], tokens;
    bool filled[TAPS];
    pthread_t thread;
};

static void *moments_run(void *argument)
{
    const struct moment_job *j = argument;
    for (int k = 0; k < TAPS; ++k)
        if (j->filled[k]) moment_add(j->w->h[k], j->buffer[k], j->tokens, j->columns[k]);
    return NULL;
}

static void taps_pass(struct calibration *x, struct segment *g)
{
    const struct composition *c = x->c;
    const size_t W = x->m->width, L = x->rows.length;
    const bool attention_only = g->count == 1 && routed(x, g->layers[0]);  // the MoE quantizer takes its inputs itself
    struct tap_context t = {.x = x};
    const struct interpret_taps taps = {.tap = tap_moment, .context = &t, .attention_only = attention_only};
    if (!x->store->streamed) {
        struct carry copy;
        carry_copy(&copy, &x->carry, W, x->m->layers);
        for (unsigned a = g->a0; a < g->a1; ++a) {
            t.layer = c->run[a].layer;
            park(x, t.layer, false);
            x->store->apply(x, c->run + a, &copy, &taps);
            if (g->a1 - g->a0 > 1 && next_use(x, g, a, t.layer) != a + 1) {
                // Keep pooled moments while there is room for the next widened layer and its preparation.
                // Recheck after each application so a large model can still spill individual layers.
                bool keep = false;
                if (memory_budget >= (6ULL << 30)) {
                    const struct layer_work *w = x->work + t.layer;
                    size_t moments = 0, prepare_peak = 0;
                    for (int k = 0; k < TAPS; ++k) {
                        moments += w->n[k] * w->n[k] * sizeof(double);
                        if (w->n[k]) {
                            const size_t bytes = quant_prepare_bytes(w->n[k]);
                            if (bytes > prepare_peak) prepare_peak = bytes;
                        }
                    }
                    const size_t used = memory_footprint();
                    // Leave half the budget available for widening, the carry and parallel GPTQ jobs.
                    keep = used && used < memory_budget / 2 && moments + prepare_peak < memory_budget / 2 - used;
                }
                if (!keep) park(x, t.layer, true);
            }
        }
        carry_free(&copy);
        return;
    }
    check(g->a1 - g->a0 == 1, "calibrate: a streamed model with a loop");  // A streamed loop would need a separate buffer per application.
    const size_t chunk = x->rows.count < CALIBRATION_CHUNK ? x->rows.count : CALIBRATION_CHUNK;
    t.tokens = chunk * L;
    float *scratch = checked_malloc(chunk * L * W * sizeof(float));
    t.layer = c->run[g->a0].layer;
    struct layer_work *w = x->work + t.layer;
    struct moment_job moments;
    float *spare[TAPS] = {0};
    bool pending = false, beside = false;
    for (size_t c0 = 0; c0 < x->rows.count; c0 += chunk) {  // the layer still has its original weights
        const size_t rows = x->rows.count - c0 < chunk ? x->rows.count - c0 : chunk;
        stream_read(&x->stream, c0, rows, scratch);
        memset(t.filled, 0, sizeof(t.filled));
        const unsigned workers = memory_budget ? row_workers(x, rows - 1) : 1;
        for (size_t r = 0; r < (workers > 1 ? 1 : rows); ++r) {
            struct carry row = {.T = L, .L = L, .h = scratch + r * L * W};
            t.offset = r * L;
            x->store->apply(x, c->run + g->a0, &row, &taps);
        }
        if (workers > 1) {
            struct tap_context own[4] = {t, t, t, t};
            struct taps_job job = {x, c->run + g->a0, scratch, own, attention_only};
            ordered_for(rows - 1, workers, &job, tap_row, NULL);
        }
        if (pending) pthread_join(moments.thread, NULL), pending = false;
        if (!c0 && memory_budget && x->rows.count > chunk) {  // a second set of buffers within the budget?
            size_t bytes = 0;
            for (int k = 0; k < TAPS; ++k) bytes += t.buffer[k] ? t.tokens * t.columns[k] * sizeof(float) : 0;
            beside = memory_workers(0, bytes, 2) == 2;
        }
        if (!beside) {
            for (int k = 0; k < TAPS; ++k)
                if (t.filled[k]) moment_add(w->h[k], t.buffer[k], rows * L, t.columns[k]);
            continue;
        }
        moments.w = w, moments.tokens = rows * L;
        memcpy(moments.buffer, t.buffer, sizeof(t.buffer)), memcpy(moments.columns, t.columns, sizeof(t.columns));
        memcpy(moments.filled, t.filled, sizeof(t.filled));
        check(pthread_create(&moments.thread, NULL, moments_run, &moments) == 0, "cannot start a moments thread");
        pending = true;
        for (int k = 0; k < TAPS; ++k) {  // the next chunk's rows go to the other set
            if (t.buffer[k] && !spare[k]) spare[k] = checked_malloc(t.tokens * t.columns[k] * sizeof(float));
            float *next = spare[k];
            spare[k] = t.buffer[k], t.buffer[k] = next;
        }
    }
    if (pending) pthread_join(moments.thread, NULL);
    for (int k = 0; k < TAPS; ++k) free(t.buffer[k]), free(spare[k]);
    free(scratch);
}

// ---- Prepare and quantize: one task graph per layer ----

struct layer_job {
    struct calibration *x;
    unsigned layer;
    int taps[TAPS];             // task k < prepares: prepare taps[k]
    size_t prepares, *entries;  // then quantize entries[k - prepares]
};

static void quantize_collection(struct calibration *x, unsigned l, size_t i, const struct prepared *input);

static void layer_task(void *context, unsigned worker, size_t k)
{
    (void)worker;
    const struct layer_job *j = context;
    struct calibration *x = j->x;
    struct layer_work *w = x->work + j->layer;
    if (k < j->prepares) {
        const int t = j->taps[k];
        moment_scale(w->h[t], w->n[t], w->tokens);
        prepare(w->h[t], w->n[t], w->p + t);
        w->h[t] = NULL, w->prepared[t] = true;
        return;
    }
    const size_t i = j->entries[k - j->prepares];
    enum slot s;
    entry_op(x->c, i, &s);
    const struct matrix *m = x->store->matrix(x, j->layer, s);
    float *values = quantize_one(m, NULL, w->p + input_of(s, w->alias), x->q, i, x->store->layer_values, 1);
    x->store->quantized(x, j->layer, s, values);
    quantized_release(x->q, i);
}

// One layer: its inputs prepared, each matrix quantized once its input is, within the memory budget side by side (each
// GPTQ as alone: the same codes).
static void quantize_layer(struct calibration *x, unsigned l)
{
    struct layer_work *w = x->work + l;
    park(x, l, false);
    x->store->open(x, l);
    size_t first, end, widest = 0, largest = 0;
    layer_entries(x->c, l, &first, &end);
    struct layer_job job = {x, l, {0}, 0, checked_malloc((end - first) * sizeof(size_t))};
    long *after = checked_malloc((TAPS + end - first) * sizeof(long));
    long task_of[TAPS];
    for (int t = 0; t < TAPS; ++t) {
        task_of[t] = -1;
        if (!w->h[t]) continue;
        task_of[t] = (long)job.prepares, after[job.prepares] = -1, job.taps[job.prepares++] = t;
        widest = w->n[t] > widest ? w->n[t] : widest;
    }
    size_t tasks = job.prepares, experts = SIZE_MAX;
    for (size_t i = first; i < end; ++i) {
        enum slot s;
        const struct op *o = entry_op(x->c, i, &s);
        int input = input_of(s, w->alias);
        if (o->tech == TECH_MOE) {
            if (routed(x, l) || !collection_first(x->c, i)) continue;  // routed: the experts pass
            check(experts == SIZE_MAX && task_of[TAP_MLP] >= 0, "calibrate: experts need one tapped input");
            experts = i;
            continue;
        } else {
            const struct matrix *m = x->store->matrix(x, l, s);
            const size_t bytes = m->rows * m->columns * 2 * sizeof(float) + quantize_prepared_bytes(m->rows, m->columns);
            largest = bytes > largest ? bytes : largest;
        }
        if (x->teacher.fd && input >= 0 && task_of[input] < 0) continue;  // compensated_pass: another input's turn
        check(input >= 0 && task_of[input] >= 0, "calibrate: %s has no tapped input", x->c->matrices[i].label);
        after[tasks] = task_of[input], job.entries[tasks++ - job.prepares] = i;
    }
    const size_t prepare_bytes = quant_prepare_bytes(widest);
    after_for(tasks, memory_workers(0, prepare_bytes > largest ? prepare_bytes : largest, (unsigned)tasks), after, &job,
              layer_task);
    if (experts != SIZE_MAX) quantize_collection(x, l, experts, w->p + TAP_MLP);
    for (int t = 0; t < TAPS; ++t)
        if (w->prepared[t]) quant_prepared_free(w->p + t), w->prepared[t] = false;
    w->tokens = 0;
    memset(w->n, 0, sizeof(w->n));
    free(job.entries), free(after);
    if (x->store->release) x->store->release(x, l);
}

struct collection_entry { size_t offset; unsigned expert, bits; };
struct collection_job {
    struct calibration *x;
    const struct prepared *input, *identity;
    const struct collection_entry *entries;
    unsigned layer;
    size_t width, hidden, padded;
    uint8_t *codes;
    float **buffers;
    bool parallel;
};

static void quantize_expert(void *context, unsigned worker, size_t index)
{
    const struct collection_job *j = context;
    const struct collection_entry *e = j->entries + index;
    const size_t W = j->width, F = j->hidden, Fp = j->padded;
    float *gate_up = j->buffers[worker], *down = gate_up + 2 * F * W;
    float *work = down + W * F, *values = work + Fp * W;
    uint8_t *at = j->codes + e->offset;
    const bool old_serial = serial_apply;
    serial_apply |= j->parallel;
    j->x->store->expert(j->x, j->layer, e->expert, gate_up, down);
    const unsigned gate = expert_gate_width(e->bits);
    for (unsigned which = 0; which < 2; ++which, at += pack_bytes(Fp, W, gate)) {
        memset(work, 0, Fp * W * sizeof(float));
        memcpy(work, gate_up + which * F * W, F * W * sizeof(float));
        quantize_prepared(work, Fp, j->input, gate, values, at);
    }
    memset(work, 0, Fp * W * sizeof(float));
    for (size_t r = 0; r < W; ++r) memcpy(work + r * Fp, down + r * F, F * sizeof(float));
    quantize_prepared(work, W, j->identity, expert_down_width(e->bits), values, at);
    serial_apply = old_serial;
}

// Each expert writes its own gate | up | down at an offset fixed by expert id and width.
static void quantize_collection(struct calibration *x, unsigned l, size_t i, const struct prepared *input)
{
    const struct op *o = moe_of(x->c, l);
    const size_t W = x->m->width, F = o->p.moe.hidden, Fp = padded(F), E = o->p.moe.experts;
    struct collection_entry *entries = checked_malloc(E * sizeof(*entries));
    unsigned count = 0;
    size_t total = 0;
    bool table = false;
    for (unsigned e = 0; e < E; ++e) {
        const unsigned bits = expert_width(x->q, l, e, i, (unsigned)E);
        if (bits == WIDTH_PRUNED) continue;
        entries[count++] = (struct collection_entry){total, e, bits};
        total += one_expert_bytes(W, F, 3, bits);
        table |= (bits & QUANT_TABLE) != 0;
    }
    struct prepared *identity = &x->expert_identity;
    if (identity->n != Fp) {
        quant_prepared_free(identity);
        prepare(identity_moment(Fp), Fp, identity);
    }
    const size_t gate_scratch = quantize_prepared_bytes(Fp, W), down_scratch = quantize_prepared_bytes(W, Fp);
    size_t scratch = gate_scratch > down_scratch ? gate_scratch : down_scratch;
    if (table) {
        const size_t gate = quantize_table_bytes(Fp, W), down = quantize_table_bytes(W, Fp);
        if (gate > scratch) scratch = gate;
        if (down > scratch) scratch = down;
    }
    const size_t widen = 2 * F * W * sizeof(float);
    const size_t bytes = (3 * F + 2 * Fp) * W * sizeof(float);
    const unsigned workers = memory_workers(x->q->codes ? 0 : total, bytes + (widen > scratch ? widen : scratch), count);
    float **buffers = checked_malloc(workers * sizeof(*buffers));
    for (unsigned w = 0; w < workers; ++w) buffers[w] = checked_malloc(bytes);
    struct collection_job job = {x, input, identity, entries, l, W, F, Fp, codes_place(x->q, i, total), buffers, workers > 1};
    ordered_for(count, workers, &job, quantize_expert, NULL);
    for (unsigned w = 0; w < workers; ++w) free(buffers[w]);
    free(buffers), free(entries);
    if (workers > 1) fprintf(stderr, "quantize: layer %u, %u experts on %u workers\n", l, count, workers);
    if (x->store->experts_done) x->store->experts_done(x, l, i);
    quantized_release(x->q, i);
}

static void quantize_pass(struct calibration *x, struct segment *g)
{
    for (unsigned j = 0; j < g->count; ++j) quantize_layer(x, g->layers[j]);
}

// ---- Error compensation (MODELC_COMPENSATE=1) ----
//
// The original model runs beside the quantized one on the calibration rows. A layer's inputs are taken in order (q k v; o;
// gate up; down), each through the matrices quantized before it, and a matrix moves to the least-squares answer for the
// inputs x^ it will really get, H = sum x^ x^^T, before it is quantized against that H:
//   a read (q, k, v, gate, up) gives on x^ what the original gives on its x:  W += W (sum (x - x^) x^^T) (H + r)^-1
//   a write (o, down) brings the stream s^ after it to the original's s:      W +=   (sum (s - s^) x^^T) (H + r)^-1
// s - s^ is the stream's whole error, so each write also takes out what the layers before it left.

struct teacher_job { const struct calibration *x; const struct reference_layer *y; size_t batch; float *rows; };

static void teacher_rows(void *context, unsigned worker, size_t k)
{
    const struct teacher_job *j = context;
    const struct calibration *x = j->x;
    const size_t values = x->rows.length * x->m->width, first = k * j->batch;
    const size_t rows = x->rows.count - first < j->batch ? x->rows.count - first : j->batch;
    float *h = j->rows + worker * 2 * j->batch * values, *middle = h + j->batch * values;
    stream_read(&x->teacher, first, rows, h);
    memcpy(middle, h, rows * values * sizeof(float));
    for (size_t r = 0; r < rows; ++r)
        reference_block(x->m, j->y, middle + r * values, x->rows.length, &(struct block_inputs){.attention_only = true});
    stream_write(&x->middle, first, rows, middle);
    reference_blocks(x->m, j->y, h, rows, x->rows.length, NULL);
    stream_write(&x->teacher, first, rows, h);
}

// The original's rows through its layers below end: the next one, or all those the cache skipped.
static void teacher_until(struct calibration *x, unsigned end)
{
    const size_t batch = x->m->experts ? sweep_batch_rows(x->rows.length) : 1, count = (x->rows.count + batch - 1) / batch;
    const unsigned workers = memory_budget && batch == 1 ? row_workers(x, count) : 1;
    struct teacher_job job = {.x = x, .batch = batch};
    job.rows = checked_malloc(workers * 2 * batch * x->rows.length * x->m->width * sizeof(float));
    for (; x->taught < end; ++x->taught) {
        job.y = reference_layer(&x->original, x->taught);
        ordered_for(count, workers, &job, teacher_rows, NULL);
        reference_release(&x->original, x->taught);
    }
    free(job.rows);
}

struct compensate_job {
    const struct calibration *x;
    const struct reference_layer *y;
    int slot;
    size_t columns, first;        // the input's width; the chunk's first row
    float *input, *error, *rows;  // the chunk's x^ and x - x^ or s - s^; [worker][a row of both models]
};

static void compensate_row(void *context, unsigned worker, size_t k)
{
    const struct compensate_job *j = context;
    const struct model *m = j->x->m;
    const size_t W = m->width, L = j->x->rows.length, row = j->first + k;
    float *input = j->input + k * L * j->columns, *error = j->error + k * L * W;
    float *own = j->rows + worker * 2 * L * W, *aim = own + L * W;
    const bool ffn = j->slot == TAP_MLP;
    stream_read(&j->x->stream, row, 1, own);
    stream_read(j->slot == TAP_O || ffn ? &j->x->middle : &j->x->teacher, row, 1, aim);
    if (j->slot == TAP_O) reference_block(m, j->y, own, L, &(struct block_inputs){.output = input, .attention_only = true});
    if (j->slot == TAP_DOWN) reference_block(m, j->y, own, L, &(struct block_inputs){.down = input});
    if (ffn) reference_block(m, j->y, own, L, &(struct block_inputs){.attention_only = true});
    if (j->slot == TAP_Q || ffn) {
        const float *gain = ffn ? j->y->ffn_norm : j->y->attention_norm;
        tech_rms(own, L, W, m->norm_eps, gain, input), tech_rms(aim, L, W, m->norm_eps, gain, aim);
        own = input;
    }
    for (size_t i = 0; i < L * W; ++i) error[i] = aim[i] - own[i];
}

// Input slot (columns wide) of layer l: its moment h for the quantizer and the solved correction (width x columns).
static float *compensation(struct calibration *x, unsigned l, int slot, size_t columns, double *h)
{
    const size_t W = x->m->width, L = x->rows.length, count = x->rows.count;
    const size_t chunk = count < CALIBRATION_CHUNK ? count : CALIBRATION_CHUNK;
    const unsigned workers = memory_budget ? row_workers(x, chunk) : 1;
    struct compensate_job job = {x, reference_layer(&x->q->values, l), slot, columns, 0,
                                 checked_malloc(chunk * L * columns * sizeof(float)), checked_malloc(chunk * L * W * sizeof(float)),
                                 checked_malloc(workers * 2 * L * W * sizeof(float))};
    double *c = calloc(W * columns, sizeof(double));
    check(c, "out of memory");
    for (; job.first < count; job.first += chunk) {
        const size_t rows = count - job.first < chunk ? count - job.first : chunk;
        ordered_for(rows, workers, &job, compensate_row, NULL);
        moment_add(h, job.input, rows * L, columns);
        moment_cross(c, job.error, job.input, rows * L, W, columns, 1);
    }
    free(job.input), free(job.error), free(job.rows);
    double *solve = checked_malloc(columns * columns * sizeof(double));
    memcpy(solve, h, columns * columns * sizeof(double));
    float *move = ridge_solve(solve, c, columns, W, (double)(count * L));
    free(solve), free(c);
    return move;
}

static bool compensated(const struct calibration *x, const struct segment *g) { (void)g; return x->teacher.fd != 0; }
static bool plain(const struct calibration *x, const struct segment *g) { return !compensated(x, g); }

static void compensated_pass(struct calibration *x, struct segment *g)
{
    const unsigned l = g->layers[0];
    const struct { int slot; size_t columns; } inputs[] = {{TAP_Q, x->m->width}, {TAP_O, (size_t)x->m->heads * x->m->head_dim},
                                                           {TAP_MLP, x->m->width}, {TAP_DOWN, x->m->hidden}};
    size_t first, end;
    layer_entries(x->c, l, &first, &end);
    teacher_until(x, l);
    for (int k = 0; k < (routed(x, l) ? 2 : 4); ++k) {  // routed: the experts correct their own (experts.c)
        const int slot = inputs[k].slot;
        const size_t n = inputs[k].columns;
        double *h = moment_new(n);
        float *move = compensation(x, l, slot, n, h);
        if (!k) teacher_until(x, l + 1);  // q, k and v read the state before the layer, the others follow it
        for (size_t i = first; i < end; ++i) {
            enum slot s;
            entry_op(x->c, i, &s);
            if (input_of(s, true) != slot) continue;
            const struct matrix *w = x->store->matrix(x, l, s);
            if (slot == TAP_Q || slot == TAP_MLP) compensate_read(w->data, w->rows, n, move);
            else for (size_t e = 0; e < w->rows * n; ++e) w->data[e] += move[e];
        }
        free(move);
        x->work[l].h[slot] = h, x->work[l].n[slot] = n, x->work[l].tokens = x->rows.count * x->rows.length;
        quantize_layer(x, l);
    }
}

// ---- Experts that take their own inputs (GPTQ on routed tokens): they also run the layer forward ----

static bool experts_apply(const struct calibration *x, const struct segment *g)
{
    return g->count == 1 && routed(x, g->layers[0]);
}

static void experts_pass(struct calibration *x, struct segment *g)
{
    check(x->store->streamed, "calibrate: routed experts need a streamed store");
    const unsigned l = g->layers[0];
    size_t first, end;
    layer_entries(x->c, l, &first, &end);
    for (size_t i = first; i < end; ++i) {
        enum slot s;
        if (entry_op(x->c, i, &s)->tech == TECH_MOE && collection_first(x->c, i))
            quantize_routed_experts(x->q, l, &x->stream, x->teacher.fd ? &x->middle : NULL, x->rows, x->options);
    }
}

static bool applied_refit(const struct calibration *x, const struct segment *g)
{
    (void)g;
    return !x->store->streamed && x->options && x->options->targets;
}

struct refit_tap {
    double *stats;
    const float *targets;
    size_t tokens, width, experts;
    unsigned hits;
};

static void tap_refit(void *context, int slot, const float *in, size_t T, size_t columns)
{
    if (slot != TAP_MLP) return;
    struct refit_tap *t = context;
    check(T == t->tokens && columns == t->width && t->hits++ == 0, "router refit: unexpected MoE input shape");
    router_moments(t->stats, in, t->targets, T, columns, t->experts);
}

static void refit_pass(struct calibration *x, struct segment *g)
{
    const size_t W = x->m->width, E = x->m->experts, T = x->rows.count * x->rows.length;
    const size_t bytes = (W + E) * W * sizeof(double);
    double **stats = calloc(x->m->layers, sizeof(*stats));
    size_t *samples = calloc(x->m->layers, sizeof(*samples));
    check(stats && samples, "out of memory");
    // Collect each visit through the quantized segment with its original routers. Replay afterward with the fitted ones.
    struct carry copy;
    carry_copy(&copy, &x->carry, W, x->m->layers);
    for (unsigned a = g->a0; a < g->a1; ++a) {
        const struct application *visit = x->c->run + a;
        const unsigned l = visit->layer, v = target_visit(x->options, visit);
        if (v == x->options->target_applications) {
            x->store->apply(x, visit, &copy, NULL);  // an added loop pass has no teacher logits
            continue;
        }
        if (!stats[l]) stats[l] = scratch_map(bytes);
        struct refit_tap t = {stats[l], x->options->targets + (size_t)v * T * E, T, W, E, 0};
        const struct interpret_taps taps = {.tap = tap_refit, .context = &t};
        x->store->apply(x, visit, &copy, &taps);
        check(t.hits == 1, "router refit: application %u has no MoE input", a);
        samples[l] += T;
    }
    carry_free(&copy);
    for (unsigned j = 0; j < g->count; ++j) {
        const unsigned l = g->layers[j];
        check(samples[l] != 0, "router refit: layer %u has no matching teacher application", l);
        struct inkling_layer original;
        inkling_layer_open(inkling_of(x), l, &original);
        check(original.router.rows == E && original.router.columns == W, "router refit: wrong router shape at layer %u", l);
        float *router = x->q->routers[l] = checked_malloc(E * W * sizeof(float));
        memcpy(router, original.router.data, E * W * sizeof(float));
        inkling_layer_close(&original);
        fit_applied_router(router, stats[l], samples[l], W, E);
        scratch_unmap(stats[l], bytes);
    }
    free(stats), free(samples);
}

// ---- Forward: the state through the quantized layers, counting where the rows route ----

struct route_context { struct calibration *x; unsigned layer; uint32_t *uses; };  // uses: layers x experts counts

static void count_route(void *context, const uint32_t *chosen, size_t T)
{
    const struct route_context *r = context;
    const struct op *o = moe_of(r->x->c, r->layer);
    uint32_t *uses = r->uses + (size_t)r->layer * o->p.moe.experts;
    for (size_t i = 0; i < T * o->p.moe.top_k; ++i) ++uses[chosen[i]];
}

static bool forward_applies(const struct calibration *x, const struct segment *g) { return !experts_apply(x, g); }

// Rows side by side (row_workers), each worker counting its routes on its own; the counts are added after (integers).
struct forward_job { struct calibration *x; const struct segment *g; float *rows; struct route_context *route; };

static void forward_row(void *context, unsigned worker, size_t k)
{
    const struct forward_job *j = context;
    struct calibration *x = j->x;
    const size_t W = x->m->width, L = x->rows.length;
    float *row = j->rows + worker * L * W;
    struct route_context *r = j->route + worker;
    const struct interpret_taps taps = {.route = count_route, .context = r};
    stream_read(&x->stream, k, 1, row);
    for (unsigned a = j->g->a0; a < j->g->a1; ++a) {
        struct carry carry = {.T = L, .L = L, .h = row};
        r->layer = x->c->run[a].layer;
        x->store->apply(x, x->c->run + a, &carry, &taps);
    }
    stream_write(&x->stream, k, 1, row);
}

static void forward_pass(struct calibration *x, struct segment *g)
{
    const struct composition *c = x->c;
    struct route_context r = {x, 0, x->q->expert_uses};
    const struct interpret_taps taps = {.route = count_route, .context = &r};
    if (!x->store->streamed) {
        for (unsigned a = g->a0; a < g->a1; ++a) r.layer = c->run[a].layer, x->store->apply(x, c->run + a, &x->carry, &taps);
        return;
    }
    const size_t W = x->m->width, L = x->rows.length;
    const unsigned workers = memory_budget && g->a1 - g->a0 == 1 ? row_workers(x, x->rows.count) : 1;
    if (workers > 1) {
        const size_t counts = x->q->expert_uses ? (size_t)x->m->layers * x->m->experts : 0;
        float *rows = checked_malloc(workers * L * W * sizeof(float));
        struct route_context route[4];
        for (unsigned k = 0; k < workers; ++k) {
            route[k] = (struct route_context){x, 0, counts ? calloc(counts, sizeof(uint32_t)) : NULL};
            check(!counts || route[k].uses, "out of memory");
        }
        x->store->open(x, g->layers[0]);  // widened here, not by the workers at once
        struct forward_job job = {x, g, rows, route};
        ordered_for(x->rows.count, workers, &job, forward_row, NULL);
        for (unsigned k = 0; k < workers; ++k) {
            for (size_t i = 0; i < counts; ++i) x->q->expert_uses[i] += route[k].uses[i];
            free(route[k].uses);
        }
        free(rows);
        return;
    }
    float *row = checked_malloc(L * W * sizeof(float));
    for (size_t k = 0; k < x->rows.count; ++k) {
        stream_read(&x->stream, k, 1, row);
        for (unsigned a = g->a0; a < g->a1; ++a) {
            struct carry carry = {.T = L, .L = L, .h = row};
            r.layer = c->run[a].layer;
            x->store->apply(x, c->run + a, &carry, &taps);
        }
        stream_write(&x->stream, k, 1, row);
    }
    free(row);
}

// The passes in order. A pass runs when it applies and its inputs are produced; a cache hit produces R_CACHED at once.
static const struct pass passes[] = {
    {"taps", R_STATE | R_WEIGHTS, R_MOMENTS, plain, taps_pass},
    {"prepare + quantize", R_MOMENTS | R_WEIGHTS, R_PREPARED | R_CODES, plain, quantize_pass},
    {"compensate + quantize", R_STATE | R_WEIGHTS, R_PREPARED | R_CODES, compensated, compensated_pass},
    {"experts", R_STATE | R_CODES | R_WEIGHTS, R_CODES | R_ROUTERS | R_USES | R_STATE, experts_apply, experts_pass},
    {"router refit", R_STATE | R_CODES | R_WEIGHTS, R_ROUTERS, applied_refit, refit_pass},
    {"forward", R_STATE | R_CODES, R_STATE | R_USES | R_ROUTERS, forward_applies, forward_pass},
};

static void run_segment(struct calibration *x, struct segment *g)
{
    g->start = seconds();
    if (segment_cached(x, g)) {
        x->cached_seconds += seconds() - g->start;
        fprintf(stderr, "quantize: layer%s %u%s from the cache (%.1f s)\n", g->count > 1 ? "s" : "", g->layers[0],
                g->count > 1 ? " ..." : "", seconds() - g->start);
        return;
    }
    check(!calibrate_cache_only, "cache-only: cannot reconstruct a missing segment");
    g->ready = R_STATE | R_WEIGHTS;
    for (size_t k = 0; k < sizeof(passes) / sizeof(*passes); ++k) {
        const struct pass *p = passes + k;
        if (!p->applies(x, g)) continue;
        check((p->in & g->ready) == p->in, "calibrate: pass %s before its inputs", p->name);
        p->run(x, g);
        g->ready |= p->out;
    }
    check((g->ready & R_CACHED) == R_CACHED, "calibrate: a segment without all its outputs");
    for (unsigned j = 0; j < g->count; ++j) {
        const unsigned l = g->layers[j];
        if (x->store->close) x->store->close(x, l);
        size_t first, end;
        layer_entries(x->c, l, &first, &end);
        for (size_t i = first; i < end; ++i) quantized_release(x->q, i);
    }
    if (calibrate_cache) segment_store(x, g);
    for (unsigned j = 0; j < g->count; ++j)
        fprintf(stderr, "quantize: layer %u (%.0f s)\n", g->layers[j], seconds() - g->start);
}

// ---- The model-level matrices ----

// The head's codes, and its values when kept (model_values, or for the word cache): from the cache, the word cache or
// GPTQ on the FP reference's final hidden states. head_done puts them in place.
static float *head_codes(struct calibration *x, struct word_cache *cache)
{
    struct quantized_model *q = x->q;
    const struct composition *c = x->c;
    const size_t W = x->m->width, N = x->rows.count * x->rows.length;
    const struct tensor *head = c->matrices[0].binding->tensor;
    const size_t vocab = (size_t)head->shape[0], words = vocab * W;
    unsigned char key[CC_SHA256_DIGEST_LENGTH];
    struct entry e;
    float *word = NULL;
    if (calibrate_cache) model_key(x, 0, key);
    const double start = seconds();
    if (calibrate_cache && entry_read(&e, key, "matrix")) {
        get_codes(&e, q, 0);
        entry_finish_read(&e);
        if (x->model_values || cache) {  // the codes' values, bit for bit GPTQ's
            struct rotation rotation = rotation_make(W);
            unpack_matrix(q->packed[0], vocab, W, q->bits[0], &rotation, word = checked_malloc(words * sizeof(float)));
            rotation_free(&rotation);
        }
        fprintf(stderr, "quantize: %s from the cache (%.1f s)\n", c->matrices[0].label, seconds() - start);
        x->cached_seconds += seconds() - start;
    } else if (cache && cache->values && cache->bits == q->bits[0]) {
        memcpy(codes_place(q, 0, cache->packed_bytes), cache->packed, cache->packed_bytes);
        word = checked_malloc(words * sizeof(float));
        for (size_t i = 0; i < words; ++i) word[i] = cache->values[i];  // FP16 values: exact
    } else {
        struct prepared p;
        if (cache && cache->values) {
            p = cache->h;
        } else {
            float *final = x->store->final(x);
            prepare(second_moment(final, N, W), W, &p);
            free(final);
        }
        const struct matrix w = {x->store->model_matrix ? x->store->model_matrix(x, 0) : NULL, vocab, W, false};
        word = quantize_one(&w, head, &p, q, 0, x->model_values || cache, 0);
        if (cache) {
            free(cache->packed), free(cache->values);
            cache->h = p, cache->bits = q->bits[0], cache->packed_bytes = q->packed_bytes[0];
            cache->packed = checked_malloc(q->packed_bytes[0]);
            memcpy(cache->packed, q->packed[0], q->packed_bytes[0]);
            cache->values = checked_malloc(words * sizeof(_Float16));
            for (size_t i = 0; i < words; ++i) cache->values[i] = (_Float16)word[i];
        } else {
            quant_prepared_free(&p);
        }
        if (calibrate_cache) entry_write(&e, key, "matrix"), put_codes(&e, q, 0), entry_commit(&e);
    }
    return word;
}

static void head_done(struct calibration *x, float *word)
{
    if (x->store->head_done) x->store->head_done(x, word);
    else quantized_release(x->q, 0), free(word);
    fprintf(stderr, "quantize: %s at %u bits\n", x->c->matrices[0].label, x->q->bits[0]);
}

// The embedding to nearest: its inputs are one-hot, so GPTQ has nothing to compensate.
static void embedding_matrix(struct calibration *x)
{
    struct quantized_model *q = x->q;
    const struct composition *c = x->c;
    const size_t W = x->m->width, last = q->count - 1;
    unsigned char key[CC_SHA256_DIGEST_LENGTH];
    struct entry e;
    const struct tensor *t = c->matrices[last].binding->tensor;
    float *embedding = NULL;
    if (calibrate_cache) model_key(x, last, key);
    if (calibrate_cache && entry_read(&e, key, "matrix")) {
        get_codes(&e, q, last);
        entry_finish_read(&e);
        if (calibrate_cache_only) fprintf(stderr, "quantize: embedding from the cache\n");
        if (x->model_values) {
            struct rotation rotation = rotation_make(W);
            unpack_matrix(q->packed[last], (size_t)t->shape[0], W, q->bits[last], &rotation,
                          embedding = checked_malloc((size_t)t->shape[0] * W * sizeof(float)));
            rotation_free(&rotation);
        }
    } else {
        struct prepared p;
        prepare(identity_moment(W), W, &p);
        const struct matrix w = {x->store->model_matrix ? x->store->model_matrix(x, last) : NULL, (size_t)t->shape[0], W, false};
        embedding = quantize_one(&w, t, &p, q, last, x->model_values, 0);
        quant_prepared_free(&p);
        if (calibrate_cache) entry_write(&e, key, "matrix"), put_codes(&e, q, last), entry_commit(&e);
    }
    quantized_release(q, last);
    if (x->store->embedding_done) x->store->embedding_done(x, embedding);
    else free(embedding);
    fprintf(stderr, "quantize: embedding at %u bits\n", q->bits[last]);
}

// The head runs on its own thread beside the layer loop: its final hidden states are the FP
// model's, which the loop never changes, and an untied model's loop starts from the embedding, not from the head's
// codes. Its own calibration copy (cached_seconds) and its own FP reference: the mapped checkpoint with layer slots of
// its own and no codes, so every layer it widens is the checkpoint's, as before the loop (routers, packed and the
// expert widths were all unset then). What it shares with the loop: the checkpoint mapping (read only; drop_range
// remaps it under the other thread, util.c), the codes file (matrix 0's own pages; the loop touches only its layers')
// and q->packed[0], q->packed_bytes[0] (no layer reads them). The arithmetic of every step is the one it had on the
// main thread (per-thread scratch and rotary table, interpret.c), so the codes are the same bytes.
struct head_thread {
    struct calibration y;
    struct reference fp;
    struct word_cache *cache;
    float *word;
    double timers[TIMERS];
    pthread_t thread;
};

static void *head_run(void *argument)
{
    struct head_thread *h = argument;
    h->word = head_codes(&h->y, h->cache);
    if (!h->y.model_values) free(h->word), h->word = NULL;  // mapped: head_done would free them unread
    quantized_release(h->y.q, 0);
    memcpy(h->timers, timers, sizeof(timers));
    return NULL;
}

// Whether the head runs beside the loop: a mapped dense store under --memory, an untied model, and room in the budget
// for the head's working set (its final hidden states, a sweep batch, one widened layer) twice over.
static bool head_beside(const struct calibration *x)
{
    const struct model *m = x->m;
    if (!memory_budget || x->c->tied || x->store != &dense_store || !x->q->values.mapped || quant_factor_variant()) return false;
    const size_t bytes = 2 * x->rows.count * x->rows.length * m->width * sizeof(float)
                         + (size_t)SWEEP_TOKENS * m->width * sizeof(float) + layer_bytes(m);
    return memory_workers(0, bytes, 2) == 2;
}

// The original model as it was before the loop: a mapped one with layer slots of its own and no codes, an open one's
// layers until they are quantized; the embedding from the checkpoint.
static struct reference original_of(const struct reference *r)
{
    struct reference own = *r;
    if (r->mapped) own.layers = calloc(r->model->layers, sizeof(*own.layers));
    check(own.layers, "out of memory");
    own.embedding = NULL, own.packed = NULL, own.bits = NULL, own.expert_bits = NULL, own.routers = NULL;
    return own;
}

static void head_start(struct head_thread *h, struct calibration *x, struct word_cache *cache)
{
    h->y = *x, h->y.cached_seconds = 0, h->cache = cache;
    h->fp = original_of(&x->q->values);
    h->y.fp = &h->fp;
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 8u << 20);
    check(pthread_create(&h->thread, &attributes, head_run, h) == 0, "cannot start the head's thread");
    pthread_attr_destroy(&attributes);
}

static void head_join(struct head_thread *h, struct calibration *x)
{
    pthread_join(h->thread, NULL);
    free(h->fp.layers);  // each layer released by the sweep
    for (int k = 0; k < TIMERS; ++k) timers[k] += h->timers[k];
    x->cached_seconds += h->y.cached_seconds;
    head_done(x, h->word);
}

// ---- Bound hyper decoder ----

// Store independent calibration rows so the resident hyper carry is one row, even when a layer reads multiple
// inputs in separate passes. The head's teacher and the quantized sweep use this same execution geometry.
static void bound_embed_rows(struct calibration *x, const struct stream *stream, float *row, float *embedding, size_t L)
{
    for (size_t r = 0; r < x->rows.count; ++r) {
        bound_text_embed(x->fp, x->rows.ids + r * L, (unsigned)L, row, embedding);
        stream_write(stream, r, 1, row);
    }
}

static struct stream bound_rows(struct calibration *x, float *row, float *embedding, size_t L)
{
    struct stream stream = stream_open(L * x->c->residual.streams * x->m->width * sizeof(float));
    bound_embed_rows(x, &stream, row, embedding, L);
    return stream;
}

// What a pass collects at input `slot`: the sums of its second moments, as it is (moment[0]) and rounded to E4M3 blocks
// (moment[1]: matrices rounding their inputs read the same input as others that do not), and its rows, rounded when
// round (as the products reading them see them). NULL: not collected.
struct bound_tap {
    int slot;
    size_t columns;
    double *moment[2];
    float *rows;
    bool round;
    float *row;    // for the moments: [worker][the input of its row]
};

// What a pass runs: application a on the state in input, from op `first` of its block (0: all of it).
struct bound_part { const struct application *a; const struct stream *input; unsigned first; };

// The op after the block's first write when the ops from it on read nothing written before them but the carry: a pass can
// then start there, on the state stored after that write. 0: none (a block whose MoE reads a shortcut of the layer's
// input, a block with one write).
static unsigned bound_second_half(const struct block *b)
{
    unsigned first = 0;
    while (first < b->count && b->ops[first].tech != TECH_HYPER_WRITE && b->ops[first].tech != TECH_STREAM_WRITE) ++first;
    bool written[BUFFERS] = {[BUFFER_CARRY] = true};
    if (++first >= b->count) return 0;
    for (unsigned i = first; i < b->count; ++i) {
        for (int j = 0; j < 3; ++j)
            if (!written[b->ops[i].in[j]]) return 0;
        for (int j = 0; j < 3; ++j) written[b->ops[i].out[j]] = true;
    }
    return first;
}

// The reference with application a's block cut to its ops [first, stop], stop giving only its input: a MoE op ends an
// inputs-only application where it reads (interpret_moe_inputs), so op stop becomes one. The layer is opened on the whole
// block, then cut (its matrices are found through their ops).
struct bound_view {
    struct reference reference;
    struct model model;
    struct composition composition;
    struct block *blocks;
    struct op *ops;
};

static void bound_view_open(struct bound_view *v, const struct reference *r, const struct application *a)
{
    const struct composition *c = r->model->composition;
    const struct block *b = c->blocks + a->block;
    v->blocks = checked_malloc(c->block_count * sizeof(*v->blocks)), v->ops = checked_malloc(b->count * sizeof(*v->ops));
    memcpy(v->blocks, c->blocks, c->block_count * sizeof(*v->blocks)), memcpy(v->ops, b->ops, b->count * sizeof(*v->ops));
    v->composition = *c, v->composition.blocks = v->blocks;
    v->model = *r->model, v->model.composition = &v->composition;
    v->reference = *r, v->reference.model = &v->model;
}

static void bound_view_cut(struct bound_view *v, const struct application *a, unsigned first, unsigned stop)
{
    struct block *b = v->blocks + a->block;
    if (stop < b->count) v->ops[stop].tech = TECH_MOE, b->count = stop + 1;
    b->ops = v->ops + first, b->count -= first;
    if (first) v->composition.ngram_layer = NULL;  // its injection is before the first write
}

struct bound_job {
    const struct calibration *x;
    const struct bound_part *part;
    const struct bound_text_layer *layer;
    const struct bound_tap *taps;
    unsigned count;
    const struct stream *output;
    struct interpret_taps controls;
    bool inputs_only, stopped;        // stopped: at an op whose input is taps' only one
    const float *moe_out;             // the batch's MoE outputs, or NULL
    float *carry;                     // [worker][a row's state]
    size_t row0;                      // the batch's first row
};

struct bound_row { const struct bound_job *job; unsigned worker, seen; size_t row; };

static void collect_bound_tap(void *context, int slot, const float *in, size_t tokens, size_t columns)
{
    struct bound_row *r = context;
    const struct bound_job *j = r->job;
    const size_t values = tokens * columns;
    for (unsigned i = 0; i < j->count; ++i) {
        const struct bound_tap *tap = j->taps + i;
        if (j->stopped ? slot != TAP_MLP : slot != tap->slot) continue;
        check(!(r->seen >> i & 1) && tokens == j->x->rows.length && columns == tap->columns,
              "calibrate: wrong bound input tap shape");
        r->seen |= 1u << i;
        if (tap->row) memcpy(tap->row + r->worker * values, in, values * sizeof(float));
        if (!tap->rows) continue;
        memcpy(tap->rows + r->row * values, in, values * sizeof(float));
        if (tap->round) e4m3_blocks_round(tap->rows + r->row * values, values);
    }
}

static void bound_row(void *context, unsigned worker, size_t k)
{
    const struct bound_job *j = context;
    const struct calibration *x = j->x;
    const size_t L = x->rows.length, W = x->m->width, row = j->row0 + k;
    float *carry = j->carry + worker * L * W * x->c->residual.streams;
    struct bound_row r = {j, worker, 0, row};
    struct interpret_taps taps = j->controls;
    taps.context = &r;
    stream_read(j->part->input, row, 1, carry);
    if (j->moe_out) bound_text_apply_moe(j->layer, x->rows.ids + row * L, (unsigned)L, carry, j->moe_out + k * L * W);
    else bound_text_apply(j->layer, x->rows.ids + row * L, (unsigned)L, carry, j->count ? &taps : NULL, j->inputs_only);
    check(r.seen == (1u << j->count) - 1, "calibrate: missing bound input tap in layer %u", j->part->a->layer);
    if (j->output) stream_write(j->output, row, 1, carry);
}

// The row's products into the moments, in row order: one float product per row, summed in double. A product of several
// rows would only save the triangle's mirror and sum (ssyrk costs the same per token) and lengthen the float sums.
static void bound_row_moments(void *context, unsigned worker, size_t k)
{
    const struct bound_job *j = context;
    const size_t L = j->x->rows.length;
    (void)k;
    for (unsigned i = 0; i < j->count; ++i) {
        const struct bound_tap *tap = j->taps + i;
        if (!tap->row) continue;
        float *const row = tap->row + worker * L * tap->columns;
        if (tap->moment[0]) moment_add(tap->moment[0], row, L, tap->columns);
        if (!tap->moment[1]) continue;
        e4m3_blocks_round(row, L * tap->columns);
        moment_add(tap->moment[1], row, L, tap->columns);
    }
}

// One pass over the rows: each stops once every tap has its input, or runs to the block's end when there is none. output
// (or NULL): the state where it stopped. moe: the MoE's inputs, all rows, when known: its experts then run once per
// batch of rows (bound_text_moe) instead of once per row.
//
// Under --memory rows run side by side, as in the dense store (row_workers): each has its own state and per-thread
// scratch, and the moments are summed in row order, so the workers do not change a bit. One at a time where a row runs
// the routed experts itself (they take the budget's workers) or reads the PLE table (its reader is not shared).
static void bound_pass(struct calibration *x, const struct bound_part *part, struct bound_tap *taps, unsigned count,
                       const float *moe, const struct stream *output)
{
    const struct application *a = part->a;
    const struct block *b = x->c->blocks + a->block;
    const size_t L = x->rows.length, W = x->m->width, N = x->rows.count, streams = x->c->residual.streams;
    unsigned slots = 0, stop = b->count;
    for (unsigned i = 0; i < count; ++i) slots |= 1u << taps[i].slot;
    const unsigned mixer = 1u << TAP_Q | 1u << TAP_INDEX | 1u << TAP_O, inside = 1u << TAP_DOWN | 1u << TAP_EXPERT;
    bool experts = false;
    for (unsigned i = part->first; i < b->count; ++i) {
        const enum tech tech = b->ops[i].tech;
        experts |= tech == TECH_MOE;
        if (stop == b->count && ((slots == 1u << TAP_Q && (tech == TECH_ATTENTION || tech == TECH_DELTANET)) ||
                                 (slots == 1u << TAP_MLP && tech == TECH_FFN))) stop = i;
    }
    struct bound_view view;
    bound_view_open(&view, x->fp, a);
    struct bound_text_layer *layer = bound_text_layer_open(&view.reference, a);
    bound_view_cut(&view, a, part->first, stop);
    bound_text_layer_set_ple(layer, x->ple_bundle);
    struct bound_job job = {.x = x, .part = part, .layer = layer, .taps = taps, .count = count, .output = output,
        .stopped = stop < b->count, .inputs_only = stop < b->count || (slots && !(slots & (inside | 1u << TAP_LATENT))),
        .controls = {.tap = collect_bound_tap, .attention_only = slots && !(slots & ~mixer), .skip_routed = slots & inside}};

    experts &= !moe && (!slots || slots & 1u << TAP_LATENT);
    const bool ple = !part->first && x->c->ngram_layer && x->c->ngram_layer[a->layer];
    const size_t batch = moe && bound_moe_rows(L) < N ? bound_moe_rows(L) : N;
    // A row: its state, the block's buffers, an attention's or delta rule's products, the taps and a moment's product.
    size_t row_bytes = (L * W * streams * 9 + L * (L + 8 * W + 3 * x->m->hidden)) * sizeof(float);
    for (unsigned i = 0; i < count; ++i) row_bytes += (L + taps[i].columns) * taps[i].columns * sizeof(float);
    const unsigned most = batch < 4 ? (unsigned)batch : 4;
    const unsigned workers = memory_budget && !experts && !ple ? memory_workers(0, row_bytes, most) : 1;
    job.carry = checked_malloc(workers * L * W * streams * sizeof(float));
    for (unsigned i = 0; i < count; ++i)
        if (taps[i].moment[0] || taps[i].moment[1]) taps[i].row = checked_malloc(workers * L * taps[i].columns * sizeof(float));
    float *moe_out = moe ? checked_malloc(batch * L * W * sizeof(float)) : NULL;
    job.moe_out = moe_out;
    for (; job.row0 < N; job.row0 += batch) {
        const size_t rows = N - job.row0 < batch ? N - job.row0 : batch;
        if (moe) bound_text_moe(layer, moe + job.row0 * L * W, rows * L, (unsigned)L, moe_out, NULL);
        ordered_for(rows, workers, &job, bound_row, bound_row_moments);
    }
    for (unsigned i = 0; i < count; ++i) free(taps[i].row);
    free(moe_out), free(job.carry);
    bound_text_layer_close(layer);
    free(view.blocks), free(view.ops);
    model_drop_pages(x->m);
}

static float *bound_final_from(struct calibration *x, const struct stream *input)
{
    const size_t L = x->rows.length, W = x->m->width;
    float *out = checked_malloc(x->rows.count * L * W * sizeof(float));
    float *row = checked_malloc(L * W * x->c->residual.streams * sizeof(float));
    struct stream stream = {.fd = -1};
    if (!input) stream = bound_text_sweep(x->fp, x->rows, L, NULL, NULL), input = &stream;
    for (size_t r = 0; r < x->rows.count; ++r) {
        stream_read(input, r, 1, row);
        bound_text_merge(x->m, (unsigned)L, row, out + r * L * W);
    }
    if (stream.fd >= 0) stream_close(&stream);
    free(row);
    return out;
}

static float *bound_final(struct calibration *x) { return bound_final_from(x, NULL); }
static float *bound_staged_final(struct calibration *x) { return bound_final_from(x, &x->stream); }
static const struct store bound_store = {.streamed = true, .final = bound_final};
static const struct store bound_head_store = {.streamed = true, .final = bound_staged_final};

// The moments the layer's matrices reading tap are quantized against; false when none reads it.
static bool bound_moments(const struct calibration *x, unsigned l, struct bound_tap *tap)
{
    size_t first, end, columns = 0;
    bool reads[2] = {false, false};  // matrices reading the input as it is, and rounded (round_input)
    layer_entries(x->c, l, &first, &end);
    for (size_t i = first; i < end; ++i) {
        enum slot slot;
        if (matrix_input(x->m, i, &slot) != tap->slot) continue;
        const struct binding *b = x->c->matrices[i].binding;
        const struct tensor *t = b->tensor;
        check(t && t->rank == 2 && (!columns || columns == t->shape[1]),
              "calibrate: incompatible bound projection in layer %u", l);
        columns = t->shape[1], reads[b->round_input] = true;
    }
    if (!columns) return false;
    check(columns % QUANT_GROUP == 0 && (!tap->rows || columns == tap->columns),
          "calibrate: unsupported bound projection input width %zu", columns);
    tap->columns = columns;
    for (int r = 0; r < 2; ++r) tap->moment[r] = reads[r] ? moment_new(columns) : NULL;
    return true;
}

// The layer's matrices reading tap, GPTQ against its moments (freed). A block-scaled source is quantized from its widened
// values (its scales applied).
static void bound_codes(struct calibration *x, unsigned l, struct bound_tap *tap)
{
    const size_t columns = tap->columns;
    size_t first, end;
    struct prepared prepared[2];
    for (int r = 0; r < 2; ++r)
        if (tap->moment[r]) {
            moment_scale(tap->moment[r], columns, x->rows.count * x->rows.length);
            prepare(tap->moment[r], columns, prepared + r);
        }
    layer_entries(x->c, l, &first, &end);
    for (size_t i = first; i < end; ++i) {
        enum slot slot;
        if (matrix_input(x->m, i, &slot) != tap->slot) continue;
        const struct binding *b = x->c->matrices[i].binding;
        const struct tensor *t = b->tensor;
        const bool scaled = b->scale || b->source != SRC_PLAIN;
        float *widened = scaled ? checked_malloc(t->shape[0] * columns * sizeof(float)) : NULL;
        if (scaled) reference_widen_binding(b, 0, 0, t->shape[0] * columns, widened);
        const struct matrix m = {widened, t->shape[0], columns, false};
        quantize_one(&m, scaled ? NULL : t, prepared + b->round_input, x->q, i, false, 0);
        quantized_release(x->q, i);
        free(widened);
    }
    for (int r = 0; r < 2; ++r)
        if (tap->moment[r]) quant_prepared_free(prepared + r);
}

// One pass for the inputs of taps some matrix reads or whose rows are wanted (none: no pass), then those matrices. The
// inputs must not depend on one another's matrices. output: as in bound_pass.
static void bound_stage(struct calibration *x, const struct bound_part *part, struct bound_tap *taps, unsigned count,
                        const struct stream *output)
{
    unsigned used = 0;
    for (unsigned i = 0; i < count; ++i)
        if (bound_moments(x, part->a->layer, taps + i) || taps[i].rows) taps[used++] = taps[i];
    if (!used) return;
    bound_pass(x, part, taps, used, NULL, output);
    for (unsigned i = 0; i < used; ++i)
        if (taps[i].moment[0] || taps[i].moment[1]) bound_codes(x, part->a->layer, taps + i);
}

static void check_bound_calibration(const struct calibration *x, size_t first, size_t end,
                                    const struct expert_options *options)
{
    const struct composition *c = x->c;
    const size_t L = x->rows.length;
    check(x->q->values.mapped && (c->residual.kind == RESIDUAL_HYPER || c->residual.kind == RESIDUAL_STREAMS)
          && c->run_count == c->layers && !c->loop.passes && x->rows.ids && L && x->rows.count && L <= c->context,
          "calibrate: expected mapped hyper or streams blocks and complete rows within dense scope");
    check(options && !options->targets, "calibrate: bound decoder requires routed expert fitting without router refit");
    for (size_t i = first; i < end; ++i) {
        const struct matrix_entry *e = c->matrices + i;
        const struct tensor *t = e->binding->tensor;
        if ((t && t->rank == 3) || (e->layer >= 0 && collection_first(c, i))) continue;  // the expert fitter validates its collection
        check(t && t->rank == 2 && t->shape[0] % 4 == 0 && t->shape[1] % QUANT_GROUP == 0
              && ((x->q->bits[i] >= 2 && x->q->bits[i] <= 6) || x->q->bits[i] == 8),
              "calibrate: unsupported bound matrix shape or width for %s", e->label);
    }
}

static float *bound_inputs(size_t bytes) { return memory_budget ? scratch_map_reclaimable(bytes) : checked_malloc(bytes); }

static void bound_inputs_free(float *inputs)
{
    if (memory_budget) scratch_unmap_reclaimable(inputs);
    else free(inputs);
}

// The layer's codes and the state after it. Each pass gives every input that depends only on matrices already quantized:
// the mixer's, its output projection's, the MoE's (or FFN's), then what is inside it. inputs: room for the experts'.
static void bound_application_codes(struct calibration *x, const struct application *a, const struct stream *input,
                                    const struct stream *output, float *inputs, const struct expert_options *options)
{
    const size_t N = x->rows.count * x->rows.length, W = x->m->width;
    struct bound_part part = {a, input, 0};
    bound_stage(x, &part, (struct bound_tap[]){{.slot = TAP_Q}, {.slot = TAP_INDEX}}, 2, NULL);
    bound_stage(x, &part, (struct bound_tap[]){{.slot = TAP_O}}, 1, NULL);

    const struct op *moe = NULL;
    if (calibrate_collection(x->c, a->layer, &moe) == SIZE_MAX) moe = NULL;
    // Experts on their own input (a latent MoE's: the quantized reduction of its second input, the router's), as their
    // products read it; the router reads the routed input as it is.
    const bool latent = moe && moe->in[1];
    const bool round = moe && op_binding(x->c, moe, (int)a->layer, SLOT_EXPERT_UP)->round_input;
    const size_t D = moe ? model_expert_width(x->m) : 0;
    check(D <= W, "calibrate: experts wider than the model");
    check(!round || latent, "calibrate: rounded expert inputs need the router's own input");
    float *routed = latent ? bound_inputs(N * W * sizeof(float)) : NULL;
    // From the MoE's input on, a block whose second half reads only the carry goes on from the state before it.
    const unsigned half = moe ? bound_second_half(x->c->blocks + a->block) : 0;
    struct bound_tap entry[] = {{.slot = TAP_MLP, .rows = moe && !latent ? inputs : NULL, .columns = D},
                                {.slot = TAP_ROUTED, .rows = routed, .columns = W}};
    bound_stage(x, &part, entry, 2, half ? output : NULL);
    if (half) part.input = output, part.first = half;
    struct bound_tap inner[] = {{.slot = TAP_DOWN},
                                {.slot = TAP_EXPERT, .rows = latent ? inputs : NULL, .columns = D, .round = round}};
    bound_stage(x, &part, inner, 2, NULL);
    if (moe) {
        quantize_bound_experts(x->q, a->layer, x->rows, options, inputs, routed);
        bound_inputs_free(routed);
        if (memory_budget) scratch_drop(inputs);
    }
    bound_stage(x, &part, (struct bound_tap[]){{.slot = TAP_LATENT}}, 1, NULL);  // on the quantized experts' normed sum
    bound_pass(x, &part, NULL, 0, moe && !latent ? inputs : NULL, output);
    for (size_t i = composition_matrix_begin(x->c, a->layer); i < composition_matrix_begin(x->c, a->layer + 1); ++i) {
        check(x->q->packed[i], "calibrate: missing codes for %s", x->c->matrices[i].label);
        quantized_release(x->q, i);
    }
}

static void quantize_bound(struct calibration *x, struct word_cache *cache, const struct expert_options *options)
{
    const struct composition *c = x->c;
    const size_t L = x->rows.length, W = x->m->width, N = x->rows.count * L;
    check_bound_calibration(x, 0, x->q->count, options);
    x->store = &bound_store;
    if (calibrate_cache) bound_cache_context(x);
    head_done(x, head_codes(x, cache));
    if (!c->tied) embedding_matrix(x);

    float *row = NULL, *inputs = NULL;
    if (!calibrate_cache_only) {
        row = checked_malloc(L * W * c->residual.streams * sizeof(float));
        inputs = bound_inputs(N * W * sizeof(float));
        x->stream = bound_rows(x, row, inputs, L);
    }
    if (calibrate_cache) chain_start(x);
    for (unsigned j = 0; j < c->run_count; ++j) {
        const struct application *a = c->run + j;
        unsigned l = a->layer;
        struct segment segment = {.a0 = j, .a1 = j + 1, .index = j, .layers = &l, .count = 1, .start = seconds()};
        if (segment_cached(x, &segment)) {
            fprintf(stderr, "quantize: bound layer %u from cache\n", l);
            continue;
        }
        check(!calibrate_cache_only, "cache-only: missing bound layer %u", l);
        bound_application_codes(x, a, &x->stream, &x->stream, inputs, options);
        if (calibrate_cache) segment_store(x, &segment);
        fprintf(stderr, "quantize: bound layer %u (%.1f s)\n", l, seconds() - segment.start);
    }
    if (calibrate_cache_only) fprintf(stderr, "cache-only: skipped %zu bytes of bound calibration carry\n", x->cached_carry_bytes);
    else stream_close(&x->stream);
    bound_inputs_free(inputs);
    free(row);
    timers_report("quantize");
}

// ---- The loop ----

static void quantized_arrays(struct quantized_model *q, const struct model *m, const unsigned *bits,
                             const struct expert_options *experts)
{
    const struct composition *c = m->composition;
    q->count = c->matrix_count;
    q->bits = checked_malloc(q->count * sizeof(unsigned));
    memcpy(q->bits, bits, q->count * sizeof(unsigned));
    q->packed = calloc(q->count, sizeof(uint8_t *));  // NULL until quantized: a mapped values widens from codes then
    q->packed_bytes = calloc(q->count, sizeof(size_t));
    check(q->packed && q->packed_bytes, "out of memory");
    if (m->experts) {
        q->expert_uses = calloc((size_t)m->layers * m->experts, sizeof(uint32_t));
        check(q->expert_uses, "out of memory");
    }
    if (experts && m->experts) {  // Per-expert widths fall back to the gate slot width.
        const size_t E = m->experts;
        q->expert_bits = checked_malloc((size_t)m->layers * E * sizeof(unsigned));
        for (size_t i = 0; i < (size_t)m->layers * E; ++i) {
            const struct op *moe;
            const size_t matrix = calibrate_collection(c, (unsigned)(i / E), &moe);  // SIZE_MAX: a layer without experts
            q->expert_bits[i] = matrix == SIZE_MAX ? WIDTH_PRUNED : experts->bits ? experts->bits[i] : bits[matrix];
        }
        q->values.expert_bits = q->expert_bits;
    }
}

void quantize_bound_stage(const struct bound_calibration_stage *stage, struct quantized_model *q)
{
    const struct model *m = stage->model;
    const struct composition *c = m->composition;
    const struct application *a = stage->application;
    check(!calibrate_cache && !calibrate_cache_only && c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 &&
          !c->tied && m->experts, "quantize-layer: the stage requires separate embeddings and bound routed experts");
    *q = (struct quantized_model){.values = {.model = m, .mapped = true}};
    quantized_arrays(q, m, stage->bits, stage->options);
    q->values.packed = q->packed, q->values.bits = q->bits;
    if (memory_budget) q->values.code_owner = q;
    struct calibration x = {.m = m, .c = c, .q = q, .rows = stage->rows, .store = &bound_store, .fp = &q->values,
                            .ple_bundle = stage->ple};
    size_t first = q->count - 1, end = q->count;
    if (stage->head) first = 0, end = 1;
    else if (a) first = composition_matrix_begin(c, a->layer), end = composition_matrix_begin(c, a->layer + 1);
    check_bound_calibration(&x, first, end, stage->options);
    codes_open(q, m, first, end, stage->codes_fd);
    if (stage->head) {
        check(stage->in && stage->in->fd >= 0 && !stage->out && !a && !stage->ple,
              "quantize-layer: head requires the original BF16 final carry and no outgoing state");
        x.stream = *stage->in;
        x.store = &bound_head_store;
        head_done(&x, head_codes(&x, NULL));
        return;
    }
    const size_t L = stage->rows.length, W = m->width;
    float *row = checked_malloc(stage->out->row_bytes);
    if (a) {
        size_t bytes, tap_row;
        check(!__builtin_mul_overflow(L * W, sizeof(float), &tap_row) &&
              !__builtin_mul_overflow(stage->rows.count, tap_row, &bytes),
              "quantize-layer: tapped inputs overflow");
        float *inputs = bound_inputs(bytes);
        bound_application_codes(&x, a, stage->in, stage->out, inputs, stage->options);
        bound_inputs_free(inputs);
    } else {
        embedding_matrix(&x);
        float *embedding = checked_malloc(L * W * sizeof(float));
        bound_embed_rows(&x, stage->out, row, embedding, L);
        free(embedding);
    }
    free(row);
}

void quantize_model(struct reference *reference, struct rows calibration, const unsigned *bits, struct quantized_model *q,
                    struct word_cache *cache, const struct expert_options *experts)
{
    const struct model *m = reference->model;
    const struct composition *c = m->composition;
    memset(q, 0, sizeof(*q));
    // The FP32 weights become q->values and are replaced matrix by matrix: one copy of the model in memory.
    q->values = *reference;
    reference->model = NULL, reference->inkling = NULL;
    struct calibration x = {.m = m, .c = c, .q = q, .rows = calibration, .store = q->values.inkling ? &inkling_store : &dense_store,
                            .fp = &q->values};
    const bool mapped = q->values.inkling || q->values.mapped;
    x.model_values = !mapped;
    check(!calibrate_cache || mapped, "--cache: a mapped reference only (not with --reconstruct)");
    check(!calibrate_cache_only || (calibrate_cache && !cache), "cache-only: requires persistent calibration records");
    quantized_arrays(q, m, bits, experts);
    if (experts && m->experts) {
        if (experts->targets) {
            check((!q->values.inkling && !experts->target_run && !experts->target_applications)
                      || (q->values.inkling && experts->target_run && experts->target_applications),
                  "router refit: expected %s targets", q->values.inkling ? "teacher application-major" : "layer-major");
            const size_t groups = q->values.inkling ? experts->target_applications : m->layers;
            check(experts->target_values == groups * calibration.count * calibration.length * m->experts,
                  "router refit: targets do not match the calibration rows and experts");
            q->routers = calloc(m->layers, sizeof(float *));
            check(q->routers != NULL, "out of memory");
            q->values.routers = q->routers;
            if (q->values.inkling) {
                q->values.inkling->routers = q->routers;
                for (unsigned a = 0; a < experts->target_applications; ++a)
                    check(experts->target_run[a].layer < m->layers && target_visit(experts, experts->target_run + a) == a,
                          "router refit: invalid teacher application %u", a);
            }
        }
        if (!q->values.inkling || experts->targets) x.options = experts;
    }
    if (mapped) codes_open(q, m, 0, q->count, stream_open(1).fd);
    if (q->values.inkling) {
        q->values.inkling->packed = q->packed;
        q->values.inkling->bits = q->bits;
        q->values.inkling->expert_bits = q->expert_bits;
        if (memory_budget) q->values.inkling->code_owner = q;
    } else if (mapped) {
        q->values.packed = q->packed, q->values.bits = q->bits;
        if (memory_budget) q->values.code_owner = q;
    }
    if (calibrate_cache) {
        if (!calibrate_cache_only)
            check(mkdir(calibrate_cache, 0755) == 0 || errno == EEXIST, "--cache: cannot create %s", calibrate_cache);
        CC_SHA256_CTX h;
        CC_SHA256_Init(&h);
        hash_bytes(&h, &calibration.count, sizeof(size_t)), hash_bytes(&h, &calibration.length, sizeof(size_t));
        hash_bytes(&h, calibration.ids, calibration.count * calibration.length * sizeof(uint32_t));
        CC_SHA256_Final(x.rows_hash, &h);
    }

    if (c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        quantize_bound(&x, cache, experts);
        return;
    }
    // The head (and the tied embedding), on the reference's final hidden states, beside the loop when it can be; a
    // separate embedding to nearest.
    struct head_thread head;
    const bool beside = !calibrate_cache_only && head_beside(&x);
    if (beside) head_start(&head, &x, cache);
    else head_done(&x, head_codes(&x, cache));
    if (!c->tied) embedding_matrix(&x);

    // The applications in order, a segment at a time, on the rows' state: a stream on disk (one chunk of rows in memory)
    // for a running sum, else the carry of all rows.
    const size_t W = m->width, L = calibration.length;
    if (!calibrate_cache_only && x.store->streamed) {
        x.stream = stream_open(L * W * sizeof(float));
        float *row = checked_malloc(L * W * sizeof(float));
        for (size_t k = 0; k < calibration.count; ++k)
            reference_embed(&q->values, NULL, calibration.ids + k * L, L, row), stream_write(&x.stream, k, 1, row);
        if (quant_compensate() && (!m->experts || x.options)) {
            x.original = original_of(&q->values);
            x.teacher = stream_open(L * W * sizeof(float)), x.middle = stream_open(L * W * sizeof(float));
            for (size_t k = 0; k < calibration.count; ++k)
                reference_embed(&x.original, NULL, calibration.ids + k * L, L, row), stream_write(&x.teacher, k, 1, row);
        }
        free(row);
    } else if (!calibrate_cache_only) {
        x.store->begin(&x, &x.carry);
        if (x.carry.mapped_bytes)
            fprintf(stderr, "quantize: keeping %zu calibration tokens in file-backed carry matrices (%zu bytes each)\n",
                    x.carry.T, x.carry.mapped_bytes);
    }
    if (!calibrate_cache_only) {
        x.work = calloc(c->layers, sizeof(*x.work));
        check(x.work, "out of memory");
        for (unsigned l = 0; l < c->layers; ++l) {
            x.work[l].place = -1, x.work[l].alias = true;
            for (unsigned a = 0; a < c->run_count; ++a) {
                if (c->run[a].layer != l) continue;
                const struct block *b = c->blocks + c->run[a].block;
                for (unsigned k = 0; k < b->count; ++k)
                    if (b->ops[k].tech == TECH_ATTENTION && b->ops[k].p.attention.inputs == 3) x.work[l].alias = false;
            }
        }
    }
    if (calibrate_cache) chain_start(&x);
    unsigned *layers = checked_malloc(c->layers * sizeof(unsigned)), index = 0;
    for (unsigned a0 = 0, a1; a0 < c->run_count; a0 = a1, ++index) {
        struct segment g = {a0, a0 + 1, index, layers, 0, 0, 0};
        for (unsigned a = a0; a < g.a1; ++a) {  // grow until no layer in it is applied after it
            const unsigned l = c->run[a].layer;
            bool seen = false;
            for (unsigned j = 0; j < g.count; ++j) seen |= layers[j] == l;
            if (!seen) layers[g.count++] = l;
            for (unsigned b = g.a1; b < c->run_count; ++b)
                if (c->run[b].layer == l) g.a1 = b + 1;
        }
        a1 = g.a1;
        run_segment(&x, &g);
    }
    if (beside) head_join(&head, &x);
    free(layers), free(x.work);
    quant_prepared_free(&x.expert_identity);
    if (x.park.fd) stream_close(&x.park);
    if (x.teacher.fd) stream_close(&x.teacher), stream_close(&x.middle), free(mapped ? x.original.layers : NULL);
    if (calibrate_cache_only) fprintf(stderr, "cache-only: skipped %zu bytes of calibration carry\n", x.cached_carry_bytes);
    else if (x.store->streamed) stream_close(&x.stream);
    else carry_free(&x.carry);
    if (calibrate_cache) fprintf(stderr, "quantize: %.1f s of it reading the cache\n", x.cached_seconds);
    timers_report("quantize");
}
