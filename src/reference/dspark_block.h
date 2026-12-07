// Standalone DSpark dense reference. The checkpoint loader owns the BF16 weight arrays.
#pragma once

#include <stddef.h>
#include <stdint.h>

struct dspark_checkpoint;

struct dspark_context_kv {
    const uint16_t *keys, *values;  // [count][kv_heads][head_dim], a contiguous committed suffix ending at the anchor
    size_t count;
};

// Project this layer's BF16 target features [count][taps][width] to context K/V in chronological order.
// Keys leave this function normalized and rotated at absolute positions [position, position + count).
void dspark_build_context_kv(const struct dspark_checkpoint *model, unsigned layer, const uint16_t *features,
                             size_t count, size_t position, uint16_t *keys, uint16_t *values);

// Evaluate one bidirectional draft block (target-normalized anchor, then learned masks) and return its final BF16
// states [block][width], including the anchor. Each local layer needs min(position, window) committed rows, each
// full layer all position rows. This function never puts the draft block in the caller's committed cache.
void dspark_block_forward(const struct dspark_checkpoint *model, const uint16_t *anchor, size_t position,
                           const struct dspark_context_kv *context, uint16_t *hidden);
