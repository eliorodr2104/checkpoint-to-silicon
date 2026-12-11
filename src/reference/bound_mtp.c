#define ACCELERATE_NEW_LAPACK
#include "bound_mtp.h"

#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "bound_text.h"
#include "interpret.h"
#include "tech_hyper.h"

struct bound_mtp {
    const struct reference *reference;
    unsigned variant;
    struct matrix fc_embedding, fc_hidden;
    float *owned[DRAFT_ROLES];
    struct matrix weight[DRAFT_ROLES];
    struct application application;
};

struct bound_mtp *bound_mtp_open(const struct reference *r, unsigned variant)
{
    const struct composition *c = r->model->composition;
    check(c->draft.present && c->residual.kind == RESIDUAL_HYPER, "reference: this model has no draft head");
    struct bound_mtp *m = calloc(1, sizeof(*m));
    check(m, "out of memory");
    m->reference = r, m->variant = variant;
    for (unsigned k = 0; k < DRAFT_ROLES; ++k) m->weight[k] = bound_text_read_weight(c->draft.model[k].tensor, m->owned + k);
    m->application = (struct application){(uint16_t)c->draft.block, (uint16_t)c->layers, 0, 0};
    return m;
}

void bound_mtp_close(struct bound_mtp *m)
{
    if (!m) return;
    for (unsigned k = 0; k < DRAFT_ROLES; ++k) free(m->owned[k]);
    free(m);
}

void bound_mtp_forward(const struct bound_mtp *m, const uint32_t *next, unsigned T, const float *hidden, float *streams_out,
                       float *merged)
{
    const struct model *model = m->reference->model;
    const struct composition *c = model->composition;
    const unsigned S = c->residual.streams, W = c->width;
    const size_t N = (size_t)S * W;
    const float eps = model->norm_eps;
    const struct matrix *norm_e = m->weight + DRAFT_NORM_EMBEDDING, *norm_h = m->weight + DRAFT_NORM_HIDDEN;
    const float offset = m->variant & 2 ? 0.f : 1.f;
    float *wh = checked_malloc(N * sizeof(float)), *we = checked_malloc(W * sizeof(float));
    for (size_t i = 0; i < N; ++i) wh[i] = offset + norm_h->data[i];
    for (size_t i = 0; i < W; ++i) we[i] = offset + norm_e->data[i];
    // Normalized embedding of each following token and normalized hidden streams.
    float *e = checked_malloc((size_t)T * W * sizeof(float)), *h = checked_malloc((size_t)T * N * sizeof(float));
    const struct tensor *table = op_binding(c, c->prologue, -1, SLOT_EMBED_WEIGHT)->tensor;
    for (unsigned t = 0; t < T; ++t) {
        check(next[t] < c->vocab, "reference: invalid token ID %u", next[t]);
        reference_widen(table, (size_t)next[t] * W, W, e + (size_t)t * W);
    }
    tech_rms(e, T, W, eps, we, e);
    if (m->variant & 1) tech_rms(hidden, T, N, eps, wh, h);
    else
        for (size_t r = 0; r < (size_t)T * S; ++r)
            tech_rms_row(hidden + r * W, wh + (r % S) * W, W, eps, h + r * W);
    // H'_s = fc_hidden h_s + fc_embedding e, for every stream.
    float *carry = checked_malloc((size_t)T * N * sizeof(float)), *fe = checked_malloc((size_t)T * W * sizeof(float));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)((size_t)T * S), (int)W, (int)W, 1, h, (int)W,
                m->weight[DRAFT_FC_HIDDEN].data, (int)W, 0, carry, (int)W);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)W, (int)W, 1, e, (int)W,
                m->weight[DRAFT_FC_EMBEDDING].data, (int)W, 0, fe, (int)W);
    for (size_t t = 0; t < T; ++t)
        for (unsigned s = 0; s < S; ++s)
            for (unsigned i = 0; i < W; ++i) carry[(t * S + s) * W + i] += fe[t * W + i];
    struct bound_text_layer *layer = bound_text_layer_open(m->reference, &m->application);
    bound_text_apply(layer, next, T, carry, NULL, false);
    bound_text_layer_close(layer);
    if (streams_out) memcpy(streams_out, carry, (size_t)T * N * sizeof(float));
    if (merged) {
        const struct hyper_connection_p *p = &c->epilogue->p.hyper;
        const struct matrix mixer[4] = {m->weight[DRAFT_MIX_NORM], m->weight[DRAFT_MIX_DOWN], m->weight[DRAFT_MIX_UP], {0}};
        interpret_hyper_read(p, mixer, carry, W, T, merged, NULL);
    }
    free(carry), free(fe), free(e), free(h), free(wh), free(we);
}
