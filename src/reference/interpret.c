// The reference interpreter: one application of a block's ops on the carry (interpret.h).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "../common/minifloat.h"
#include "interpret.h"
#include "tech_deltanet.h"
#include "tech_hyper.h"
#include "tech_ngram.h"

void tech_linear(const float *x, size_t count, const struct matrix *w, const float *bias, float *y)
{
    float *rounded = NULL;
    if (w->round_input) {
        rounded = checked_malloc(count * w->columns * sizeof(float));
        memcpy(rounded, x, count * w->columns * sizeof(float));
        e4m3_blocks_round(rounded, count * w->columns);
        x = rounded;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)count, (int)w->rows, (int)w->columns, 1, x,
                (int)w->columns, w->data, (int)w->columns, 0, y, (int)w->rows);
    free(rounded);
    if (bias)
        for (size_t t = 0; t < count; ++t)
            for (size_t i = 0; i < w->rows; ++i) y[t * w->rows + i] += bias[i];
}

// One set per thread, freed when the thread ends (a pthread key's destructor): the calibration loop runs the head's
// forward and a chunk's rows on threads of their own beside the main one. The parallel loops inside a technology get
// these buffers through their jobs, never by calling tech_scratch.
struct scratch_set { struct { float *data; size_t floats; } buffer[SCRATCH_BUFFERS]; };
static pthread_key_t scratch_key;
static pthread_once_t scratch_once = PTHREAD_ONCE_INIT;

static void scratch_free(void *set)
{
    struct scratch_set *s = set;
    for (int i = 0; i < SCRATCH_BUFFERS; ++i) free(s->buffer[i].data);
    free(s);
}

static void scratch_key_make(void) { check(pthread_key_create(&scratch_key, scratch_free) == 0, "no thread key"); }

float *tech_scratch(int which, size_t floats)
{
    pthread_once(&scratch_once, scratch_key_make);
    struct scratch_set *s = pthread_getspecific(scratch_key);
    if (!s) check((s = calloc(1, sizeof(*s))) && pthread_setspecific(scratch_key, s) == 0, "out of memory");
    if (s->buffer[which].floats != floats) {
        free(s->buffer[which].data);
        s->buffer[which].data = checked_malloc(floats * sizeof(float)), s->buffer[which].floats = floats;
    }
    return s->buffer[which].data;
}

float *carry_buffer(const struct carry *s, size_t width)
{
    return s->mapped_bytes ? scratch_map_reclaimable(s->mapped_bytes) : checked_malloc(s->T * width * sizeof(float));
}

static void carry_buffer_free(const struct carry *s, float *p)
{
    if (s->mapped_bytes) scratch_unmap_reclaimable(p);
    else free(p);
}

static float *copy(const struct carry *s, const float *x, size_t width)
{
    float *c = carry_buffer(s, width);
    memcpy(c, x, s->T * width * sizeof(float));
    return c;
}

// The loop's control before an application: save the carry entering the loop, or restart from it with the previous
// pass's block states after its first (that one is pre_h, the same in every pass) and its output as message sources.
static void control(struct carry *s, uint8_t control, size_t width)
{
    if (control & CONTROL_SAVE) s->pre_h = copy(s, s->h, width), s->pre_n = s->n;
    if (!(control & CONTROL_RESTART)) return;
    for (unsigned i = 0; i < s->previous_count; ++i) carry_buffer_free(s, s->previous[i]);
    s->previous_count = s->n - s->pre_n;
    check(s->previous_count <= CARRY_PREVIOUS, "reference: %u message sources", s->previous_count);
    for (unsigned i = 0; i + 1 < s->previous_count; ++i) s->previous[i] = s->B[s->pre_n + 1 + i];
    s->previous[s->previous_count - 1] = s->h;
    carry_buffer_free(s, s->B[s->pre_n]);
    s->h = copy(s, s->pre_h, width), s->n = s->pre_n;
}

void interpret_hyper_read(const struct hyper_connection_p *p, const struct matrix *slot, const float *carry, unsigned width,
                          unsigned tokens, float *out, float *inject)
{
    const struct hyper_shape shape = {p->streams, width, p->rank, p->eps};
    const size_t count = (size_t)p->streams * width;
    float *norm = tech_scratch(SCRATCH_WEIGHTS, count);
    for (size_t j = 0; j < count; ++j) norm[j] = 1 + slot[0].data[j];
    const struct hyper_weights w = {norm, slot[SLOT_HYPER_DOWN - SLOT_HYPER_NORM].data,
                                   slot[SLOT_HYPER_UP - SLOT_HYPER_NORM].data, slot[SLOT_HYPER_INJECT - SLOT_HYPER_NORM].data};
    check(!w.inject || inject, "reference: hyper read has no injection output");
    reference_hyper_read(&shape, &w, carry, tokens, out, inject);
}

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

void interpret_stream_read(const struct stream_p *p, const struct matrix *slot, const float *carry, unsigned width,
                           size_t tokens, float *out)
{
    const float *logit = slot[0].data, *norm = slot[SLOT_STREAM_NORM - SLOT_STREAM_READ_LOGIT].data;
    for (size_t t = 0; t < tokens; ++t) {
        float *y = out + t * width;
        const float *s = carry + t * p->streams * width;
        memset(y, 0, width * sizeof(float));
        for (unsigned j = 0; j < p->streams; ++j) {
            const float weight = sigmoid(logit[j]);
            for (unsigned i = 0; i < width; ++i) y[i] += weight * s[(size_t)j * width + i];
        }
        tech_rms_row(y, norm, width, p->eps, y);
    }
}

static void interpret_stream_write(const struct stream_p *p, const struct matrix *slot, const float *y, unsigned width,
                                   size_t tokens, float *carry)
{
    const float *write = slot[0].data, *retention = slot[SLOT_STREAM_RETENTION - SLOT_STREAM_WRITE_LOGIT].data;
    for (size_t t = 0; t < tokens; ++t)
        for (unsigned j = 0; j < p->streams; ++j) {
            float *s = carry + (t * p->streams + j) * width;
            const float keep = 1 - p->max_forget * sigmoid(-retention[j]), gain = 2 * sigmoid(write[j]);
            for (unsigned i = 0; i < width; ++i) s[i] = s[i] * keep + gain * y[t * width + i];
        }
}

static void interpret_delta(const struct delta_p *p, const struct matrix *slot, const float *input, unsigned width,
                            size_t tokens, unsigned length, float *out, const struct interpret_taps *taps)
{
#define D(slot_name) slot[SLOT_DELTA_##slot_name - SLOT_DELTA_QKV]
    const struct deltanet_shape shape = {width, p->qk_heads, p->v_heads, p->key_width, p->value_width, p->taps,
                                        p->eps, p->sigmoid_gate, p->updates, p->gate_first,
                                        D(NORM).rows == (size_t)p->v_heads * p->value_width};
    struct deltanet_weights w = {D(QKV).data, D(Z).data, D(B).data, D(A).data, D(CONV).data, D(A_LOG).data,
                                 D(DT_BIAS).data, D(NORM).data, D(OUT).data};
    float *packed = NULL, *conv = NULL;
    if (D(Q).data) {  // separate projections and convolutions: the packed q | k | v channels, in that order
        const struct matrix *part[3] = {&D(Q), &D(K), &D(V)}, *taps_of[3] = {&D(Q_CONV), &D(K_CONV), &D(V_CONV)};
        const size_t C = deltanet_channels(&shape);
        packed = checked_malloc(C * width * sizeof(float)), conv = checked_malloc(C * p->taps * sizeof(float));
        for (size_t i = 0, row = 0; i < 3; row += part[i]->rows, ++i) {
            memcpy(packed + row * width, part[i]->data, part[i]->rows * width * sizeof(float));
            memcpy(conv + row * p->taps, taps_of[i]->data, part[i]->rows * p->taps * sizeof(float));
        }
        w.qkv = packed, w.conv = conv;
    }
#undef D
    for (size_t first = 0; first < tokens; first += length)
        reference_deltanet_tapped(&shape, &w, input + first * width, length, NULL, NULL, out + first * width, taps);
    free(packed), free(conv);
}

static void interpret_ngram(const struct op *o, const struct matrix *slot, const struct composition *c,
                            struct carry *s, const float *embeddings)
{
    check(embeddings && s->L && s->T % s->L == 0, "reference: a configured PLE layer needs prepared embedding rows");
    const struct ngram_injection_p *p = &o->p.ngram;
    const struct ngram_shape shape = {c->residual.streams, c->width, p->embed, p->taps, p->dilation, p->eps};
    const size_t W = (size_t)shape.streams * shape.width;
    float *norm = tech_scratch(SCRATCH_WEIGHTS, 3 * W);
    for (unsigned j = 0; j < 3; ++j)
        for (size_t k = 0; k < W; ++k)
            norm[j * W + k] = 1 + slot[SLOT_NGRAM_KEY_NORM - SLOT_NGRAM_KEY + j].data[k];
    const struct ngram_weights w = {slot[0].data, slot[SLOT_NGRAM_VALUE - SLOT_NGRAM_KEY].data, norm, norm + W,
                                     norm + 2 * W, slot[SLOT_NGRAM_CONV - SLOT_NGRAM_KEY].data};
    for (size_t first = 0; first < s->T; first += s->L)
        reference_ngram(&shape, &w, s->h + first * W, embeddings + first * p->embed, (unsigned)s->L, NULL);
}

static void interpret_block(const struct composition *c, const struct application *a, const struct layer_weights *w,
                  struct carry *s, const struct interpret_taps *taps, bool vendor, bool stop_at_moe)
{
    const struct block *b = c->blocks + a->block;
    const size_t W = c->width, T = s->T, L = s->L;
    const unsigned streams = c->residual.streams;
    const bool hyper = c->residual.streams != 0;  // a carry of streams x width
    const size_t scratch_width = hyper && streams > W ? streams : W;
    check(!hyper || (streams && T <= UINT_MAX && !s->mapped_bytes), "reference: unsupported hyper carry storage");
    check(!hyper || L <= c->context, "reference: hyper mixer row exceeds the validated context");
    control(s, a->control, hyper ? streams * W : W);
    float *buffer[BUFFERS] = {s->h};
    unsigned last[BUFFERS] = {0};
    for (unsigned i = 0; i < b->count; ++i)
        for (int j = 0; j < 3; ++j) {
            const uint8_t id[2] = {b->ops[i].in[j], b->ops[i].out[j]};
            for (int k = 0; k < 2; ++k) {
                if (s->mapped_bytes) last[id[k]] = i;
                else if (id[k] && !buffer[id[k]]) buffer[id[k]] = carry_buffer(s, scratch_width);
            }
        }
    void (*tap)(void *, int, const float *, size_t, size_t) = taps ? taps->tap : NULL;
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        const struct matrix *x = w->slot + o->first;
        if (s->mapped_bytes)
            for (int j = 0; j < 3; ++j) {
                const uint8_t id[2] = {o->in[j], o->out[j]};
                for (int k = 0; k < 2; ++k)
                    if (id[k] && !buffer[id[k]]) buffer[id[k]] = carry_buffer(s, W);
            }
        float *in = buffer[o->in[0]], *out = buffer[o->out[0]];
        switch (o->tech) {
        case TECH_NORM: tech_rms(in, T, W, o->p.norm.eps, x->data, out); break;
        case TECH_ATTENTION: {
            const bool three = o->p.attention.inputs == 3;
            const float *const inputs[3] = {in, buffer[o->in[three]], buffer[o->in[2 * three]]};
            for (int k = 0; tap && k < 3; ++k) tap(taps->context, TAP_Q + k, inputs[k], T, W);
            tech_attention(&o->p.attention, x, inputs, T, L, out, taps, s->mapped_bytes != 0);
            break;
        }
        case TECH_NGRAM:
            if (c->ngram_layer && a->layer < c->layers && c->ngram_layer[a->layer]) {
                check(hyper && in == s->h && out == s->h, "reference: PLE injection requires the hyper carry");
                interpret_ngram(o, x, c, s, w->ngram_embeddings);
            }
            break;
        case TECH_DELTANET:
            check(L && L <= UINT_MAX && T % L == 0, "reference: DeltaNet needs complete independent rows");
            if (tap) tap(taps->context, TAP_Q, in, T, W);
            interpret_delta(&o->p.delta, x, in, c->width, T, (unsigned)L, out, taps);
            break;
        case TECH_HYPER_READ:
            check(hyper && in == s->h && out != s->h && streams == o->p.hyper.streams,
                  "reference: invalid hyper read buffers");
            interpret_hyper_read(&o->p.hyper, x, in, c->width, (unsigned)T, out,
                                 o->out[1] ? buffer[o->out[1]] : NULL);
            break;
        case TECH_HYPER_WRITE: {
            const struct hyper_connection_p *p = &o->p.hyper;
            check(hyper && o->in[0] && o->in[1] && !o->out[0] && streams == p->streams,
                  "reference: invalid hyper write buffers");
            const struct hyper_shape shape = {streams, c->width, p->rank, p->eps};
            reference_hyper_write(&shape, s->h, in, buffer[o->in[1]], (unsigned)T);
            if (taps && taps->attention_only) i = b->count;
            break;
        }
        case TECH_CONV:
            if (out != in) memcpy(out, in, T * W * sizeof(float));
            tech_short_convolution(out, T, L, W, x->data, o->p.conv.taps);
            break;
        case TECH_FFN:
            if (tap) tap(taps->context, TAP_MLP, in, T, W);
            tech_ffn(&o->p.ffn, x, in, T, out, taps);
            break;
        case TECH_MOE: {
            if (tap) tap(taps->context, TAP_MLP, in, T, W);
            if (tap && o->in[1]) tap(taps->context, TAP_ROUTED, buffer[o->in[1]], T, W);
            if (stop_at_moe) { i = b->count; break; }
            if (w->moe_out) { memcpy(out, w->moe_out, T * W * sizeof(float)); break; }
            const bool nvfp4 = op_binding(c, o, a->layer, SLOT_EXPERT_GATE_UP)->source == SRC_NVFP4;
            struct layer_weights routed = *w;
            if (o->in[1]) routed.routed_input = buffer[o->in[1]];
            tech_moe(&o->p.moe, x, &routed, vendor, nvfp4, in, T, out, taps);
            break;
        }
        case TECH_STREAM_READ:
            check(hyper && in == s->h && out != s->h && streams == o->p.stream.streams, "reference: invalid stream read buffers");
            interpret_stream_read(&o->p.stream, x, in, c->width, T, out);
            break;
        case TECH_STREAM_WRITE:
            check(hyper && o->out[0] == BUFFER_CARRY && in != s->h && streams == o->p.stream.streams,
                  "reference: invalid stream write buffers");
            interpret_stream_write(&o->p.stream, x, in, c->width, T, s->h);
            if (taps && taps->attention_only) i = b->count;
            break;
        case TECH_READ: {  // over the completed block states and the input (the current partial sum)
            if (!x->data) {
                memcpy(out, in, T * W * sizeof(float));
                break;
            }
            const float **sources = checked_malloc((s->n + 1) * sizeof(*sources));
            for (unsigned k = 0; k < s->n; ++k) sources[k] = s->B[k];
            sources[s->n] = in;
            float *const outs[3] = {out, buffer[o->out[1]], buffer[o->out[2]]};
            tech_attention_residual(sources, s->n + 1, x->data, o->p.read.queries, T, W, outs);
            free(sources);
            break;
        }
        case TECH_WRITE:
            if (o->p.write.partial && a->layer % c->residual.block == 0) {
                // A block boundary: the carry completes a block state and the partial sum restarts from the input.
                s->B[s->n++] = s->h, s->h = buffer[0] = NULL;
                memcpy(out, in, T * W * sizeof(float));
            } else {
                if (o->out[0] == BUFFER_CARRY && !s->h) s->h = buffer[0] = out = carry_buffer(s, W);
                const float *base = buffer[o->in[1]];
                for (size_t k = 0; k < T * W; ++k) out[k] = in[k] + base[k];
            }
            if (o->out[0] == BUFFER_CARRY && i + 1 < b->count && tap) tap(taps->context, TAP_CARRY, s->h, T, W);
            if (taps && taps->attention_only) i = b->count;  // stop: the carry holds the stream after attention
            break;
        case TECH_MESSAGE: {
            float *message = carry_buffer(s, W);
            tech_attention_residual((const float *const *)s->previous, s->previous_count, x[3].data, 1, T, W, &message);
            tech_message_gate(&o->p.message, x, in, message, T, W, out, s->mapped_bytes != 0);
            carry_buffer_free(s, message);
            break;
        }
        default: fail("reference: %s is not a layer technology", tech_name(o->tech));
        }
        if (s->mapped_bytes)
            for (unsigned id = 1; id < BUFFERS; ++id)
                if (last[id] == i) carry_buffer_free(s, buffer[id]), buffer[id] = NULL;
    }
    for (int i = 1; i < BUFFERS; ++i) carry_buffer_free(s, buffer[i]);
    if (c->loop.passes && a->layer + 1 == c->loop.end) ++s->pass;
}

void interpret_application(const struct composition *c, const struct application *a, const struct layer_weights *w,
                           struct carry *s, const struct interpret_taps *taps, bool vendor)
{
    interpret_block(c, a, w, s, taps, vendor, false);
}

void interpret_moe_inputs(const struct composition *c, const struct application *a, const struct layer_weights *w,
                           struct carry *s, const struct interpret_taps *taps)
{
    interpret_block(c, a, w, s, taps, false, true);
}


void carry_copy(struct carry *to, const struct carry *from, size_t width, unsigned layers)
{
    *to = *from;
    to->B = checked_malloc((layers + 2) * sizeof(*to->B));
    for (unsigned i = 0; i < from->n; ++i) to->B[i] = copy(to, from->B[i], width);
    for (unsigned i = 0; i < from->previous_count; ++i) to->previous[i] = copy(to, from->previous[i], width);
    to->h = copy(to, from->h, width);
    to->pre_h = from->pre_h ? copy(to, from->pre_h, width) : NULL;
}

void carry_park(struct carry *s)
{
    if (!s->mapped_bytes) return;
    scratch_drop(s->h);
    scratch_drop(s->pre_h);
    for (unsigned i = 0; i < s->n; ++i) scratch_drop(s->B[i]);
    for (unsigned i = 0; i < s->previous_count; ++i) scratch_drop(s->previous[i]);
}

void carry_clear(struct carry *s)
{
    for (unsigned i = 0; i < s->n; ++i) carry_buffer_free(s, s->B[i]);
    for (unsigned i = 0; i < s->previous_count; ++i) carry_buffer_free(s, s->previous[i]);
    carry_buffer_free(s, s->h), carry_buffer_free(s, s->pre_h);
}

void carry_free(struct carry *s)
{
    carry_clear(s);
    free(s->B);
    memset(s, 0, sizeof(*s));
}
