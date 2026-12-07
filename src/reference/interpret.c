// The reference interpreter: one application of a block's ops on the carry (interpret.h).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "interpret.h"

void tech_linear(const float *x, size_t count, const struct matrix *w, const float *bias, float *y)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)count, (int)w->rows, (int)w->columns, 1, x,
                (int)w->columns, w->data, (int)w->columns, 0, y, (int)w->rows);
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
    return s->mapped_bytes ? scratch_map(s->mapped_bytes) : checked_malloc(s->T * width * sizeof(float));
}

static void carry_buffer_free(const struct carry *s, float *p)
{
    if (s->mapped_bytes) scratch_unmap(p, s->mapped_bytes);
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

void interpret_application(const struct composition *c, const struct application *a, const struct layer_weights *w,
                           struct carry *s, const struct interpret_taps *taps, bool vendor)
{
    const struct block *b = c->blocks + a->block;
    const size_t W = c->width, T = s->T, L = s->L;
    control(s, a->control, W);
    float *buffer[BUFFERS] = {s->h};
    unsigned last[BUFFERS] = {0};
    for (unsigned i = 0; i < b->count; ++i)
        for (int j = 0; j < 3; ++j) {
            const uint8_t id[2] = {b->ops[i].in[j], b->ops[i].out[j]};
            for (int k = 0; k < 2; ++k) {
                if (s->mapped_bytes) last[id[k]] = i;
                else if (id[k] && !buffer[id[k]]) buffer[id[k]] = carry_buffer(s, W);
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
            const bool nvfp4 = op_binding(c, o, a->layer, SLOT_EXPERT_GATE_UP)->source == SRC_NVFP4;
            tech_moe(&o->p.moe, x, w, vendor, nvfp4, in, T, out, taps);
            break;
        }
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

void carry_copy(struct carry *to, const struct carry *from, size_t width, unsigned layers)
{
    *to = *from;
    to->B = checked_malloc((layers + 2) * sizeof(*to->B));
    for (unsigned i = 0; i < from->n; ++i) to->B[i] = copy(to, from->B[i], width);
    for (unsigned i = 0; i < from->previous_count; ++i) to->previous[i] = copy(to, from->previous[i], width);
    to->h = copy(to, from->h, width);
    to->pre_h = from->pre_h ? copy(to, from->pre_h, width) : NULL;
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
