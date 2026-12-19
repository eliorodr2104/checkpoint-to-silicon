// Layer order and row boundaries shared by checkpoint scoring and compiled decoders.
#pragma once
#include <stdbool.h>
#include <stddef.h>

enum { SWEEP_TOKENS = 8192 };

static inline size_t sweep_capacity(size_t tokens, size_t limit)
{
    return tokens && tokens < limit ? limit / tokens : 1;
}

static inline size_t sweep_batch_rows(size_t tokens)
{
    return sweep_capacity(tokens, SWEEP_TOKENS);
}

// A layer stays active through all batches. A partial batch never crosses a layer boundary.
struct layer_sweep {
    size_t layers, rows, batch;
    size_t layer, first, count;
};

static inline bool sweep_next(struct layer_sweep *s)
{
    s->first += s->count;
    if (s->first == s->rows) {
        ++s->layer;
        s->first = 0;
    }
    if (s->layer >= s->layers || !s->rows || !s->batch) return false;
    s->count = s->rows-s->first < s->batch ? s->rows-s->first : s->batch;
    return true;
}
