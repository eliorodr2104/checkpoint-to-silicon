#pragma once

#include <stdint.h>
#include <stdio.h>

struct model;
struct tensor;

const struct tensor *bound_text_head(const struct model *model);
// Runs a single contiguous sequence from position zero. If provided, trace receives the
// concatenated hyper streams after each stored-layer application.
void bound_text_forward(const struct model *model, const uint32_t *ids, unsigned tokens, float *merged, FILE *trace);
