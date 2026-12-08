// Parameters shared by the checkpoint binder and the runtime row hash.
#pragma once

#include <stdint.h>

#define NGRAM_MAX_ORDER 4
#define NGRAM_MAX_HEADS 32
struct ngram_hash_p {
    unsigned order, heads_per;
    uint32_t eos;
    uint64_t multiplier[NGRAM_MAX_ORDER], size[NGRAM_MAX_HEADS], offset[NGRAM_MAX_HEADS];
};

static inline void ngram_hash_reset(const struct ngram_hash_p *h, uint32_t *context)
{
    for (unsigned i = 1; i < h->order; ++i) context[i - 1] = h->eos;
}
