#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../frontend/dspark.h"
#include "dspark_block.h"
#include "dspark_decode.h"
#include "inkling.h"
#include "dspark_head.h"

static uint32_t greedy(const float *row, size_t vocab)
{
    float peak = -INFINITY;
    uint32_t id = 0;
    for (uint32_t i = 0; i < vocab; ++i)
        if (row[i] > peak) peak = row[i], id = i;
    return id;
}

struct dspark_verification inkling_dspark_verify(const struct inkling *k, const struct dspark_checkpoint *d,
                                                 const uint32_t *ids, size_t count, uint32_t *drafts)
{
    const size_t W = d->width, V = d->vocab, steps = d->block - 1;
    check(k->model->width == W && k->model->vocab == d->padded_vocab && k->unpadded == V && k->head->dtype == DTYPE_BF16 &&
              d->visit[d->taps - 1] == inkling_applications(k), "DSpark: incompatible BF16 Inkling target");
    check(count && d->block <= d->context && count <= d->context - d->block &&
              (!k->model->context || count + d->block <= k->model->context),
          "DSpark: prompt plus draft exceeds the context");
    uint16_t *features = checked_malloc(count * d->taps * W * sizeof(*features));
    float *logits = checked_malloc(d->block * V * sizeof(*logits));
    float *final = inkling_dspark_features(k, ids, count, d->visit, d->taps, features);
    inkling_logits(k, final + (count - 1) * W, 1, logits);
    free(final);
    struct dspark_verification result = {.anchor = greedy(logits, V)};

    struct inkling_state input;
    inkling_begin(k, &input, &result.anchor, 1, 1);
    uint16_t *anchor = checked_malloc(W * sizeof(*anchor));
    for (size_t j = 0; j < W; ++j) anchor[j] = bfloat16_bits(input.carry.h[j]);
    inkling_state_free(k, &input);
    struct dspark_context_kv *context = checked_malloc(d->layers * sizeof(*context));
    const size_t KV = (size_t)d->kv_heads * d->head_dim, stride = d->taps * W;
    for (unsigned l = 0; l < d->layers; ++l) {
        const size_t window = d->layer[l].context_window, n = window && window < count ? window : count;
        uint16_t *kv = checked_malloc(2 * n * KV * sizeof(*kv));
        dspark_build_context_kv(d, l, features + (count - n) * stride, n, count - n, kv, kv + n * KV);
        context[l] = (struct dspark_context_kv){kv, kv + n * KV, n};
    }
    uint16_t *hidden = checked_malloc(d->block * W * sizeof(*hidden));
    dspark_block_forward(d, anchor, count, context, hidden);
    for (unsigned l = 0; l < d->layers; ++l) free((void *)context[l].keys);
    free(context), free(anchor);
    const uint16_t *readout = (const uint16_t *)k->head->data;
    uint16_t *folded = checked_malloc(V * (d->rank + 1) * sizeof(*folded)), *bias = folded + V * d->rank;
    dspark_fold_readout(d, readout, folded, bias);
    dspark_suggest(d, readout, folded, bias, hidden, features + (count - 1) * stride, result.anchor, NULL, (unsigned)steps, drafts);
    free(folded);
    model_drop_pages(k->model);
    free(hidden), free(features);

    uint32_t *verify = checked_malloc((count + d->block) * sizeof(*verify));
    memcpy(verify, ids, count * sizeof(*verify));
    verify[count] = result.anchor;
    memcpy(verify + count + 1, drafts, steps * sizeof(*verify));
    final = inkling_forward(k, verify, count + d->block, NULL);
    inkling_logits(k, final + count * W, d->block, logits);
    while (result.accepted < steps && greedy(logits + result.accepted * V, V) == drafts[result.accepted]) ++result.accepted;
    result.next = greedy(logits + result.accepted * V, V);
    free(final), free(verify), free(logits);
    return result;
}
