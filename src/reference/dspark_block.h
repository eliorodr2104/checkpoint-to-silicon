// DSpark's dense draft on the CPU. The checkpoint loader owns the weight arrays, BF16 or packed (dspark.h).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct dspark_checkpoint;

// Rows [first, first + rows) of a BF16 or packed matrix as FP32.
void dspark_widen(bool packed, const uint16_t *weights, size_t cols, size_t first, size_t rows, float *out);
// out[t][r] = weights[r] . input[t] for BF16 inputs [tokens][cols] and outputs [tokens][rows]. Tiles of rows are widened and
// multiplied in FP32 on dispatch workers (MODELC_THREADS); the result does not depend on their number.
void dspark_linear(bool packed, const uint16_t *weights, const uint16_t *input, size_t tokens, size_t rows, size_t cols,
                   uint16_t *out);
size_t dspark_linear_workspace(size_t tokens, size_t rows, size_t cols);

struct dspark_context_kv {
    const uint16_t *keys, *values;  // [count][kv_heads][head_dim], a contiguous committed suffix ending at the anchor
    size_t count;
};

// Project this layer's BF16 target features [count][taps][width] to context K/V in chronological order.
// Keys leave this function normalized and rotated at absolute positions [position, position + count).
size_t dspark_context_workspace(const struct dspark_checkpoint *model, size_t count);
void dspark_build_context_kv(const struct dspark_checkpoint *model, unsigned layer, const uint16_t *features,
                             size_t count, size_t position, uint16_t *keys, uint16_t *values);

// Evaluate one bidirectional draft block (target-normalized anchor, then learned masks) and return its final BF16
// states [block][width], including the anchor. Each local layer needs min(position, window) committed rows, each
// full layer all position rows. This function never puts the draft block in the caller's committed cache.
void dspark_block_forward(const struct dspark_checkpoint *model, const uint16_t *anchor, size_t position,
                           const struct dspark_context_kv *context, uint16_t *hidden);
