#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct dspark_checkpoint;

// Fold the correction's rank-to-hidden projection through the original row-major BF16 readout once.
void dspark_fold_readout(const struct dspark_checkpoint *draft, const uint16_t *readout, uint16_t *folded, uint16_t *bias);
size_t dspark_fold_workspace(const struct dspark_checkpoint *draft);

// Greedy Markov proposals from draft states [block][width] and the last committed target features [taps][width].
// A target with a pruned vocabulary can pass a mask in token-id order to admit only its readable tokens.
void dspark_suggest(const struct dspark_checkpoint *draft, const uint16_t *readout, const uint16_t *folded,
                    const uint16_t *bias, const uint16_t *hidden, const uint16_t *last_features, uint32_t anchor,
                    const bool *keep, unsigned steps, uint32_t *proposals);
size_t dspark_suggest_workspace(const struct dspark_checkpoint *draft, unsigned steps);
