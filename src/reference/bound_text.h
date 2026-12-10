#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

struct model;
struct tensor;
struct reference;
struct application;
struct interpret_taps;
struct rows;
struct stream;
struct bound_text_layer;
struct ple_bundle_reader;

const struct tensor *bound_text_head(const struct model *model);
// Runs a single contiguous sequence from position zero. If provided, trace receives the
// concatenated hyper streams after each stored-layer application.
void bound_text_forward(const struct model *model, const uint32_t *ids, unsigned tokens, float *merged, FILE *trace);
void bound_text_reference_forward(const struct reference *reference, const uint32_t *ids, unsigned tokens,
                                   float *merged, FILE *trace);
void bound_text_embed(const struct reference *reference, const uint32_t *ids, unsigned tokens, float *carry, float *row);
// PLE's actual fetched features, before its projected key/value, for a single row.
float *bound_text_ple_inputs(const struct model *model, unsigned layer, const uint32_t *ids, unsigned tokens);
// The table rows (BF16, split across parts in order) widened to out [count][columns], on all threads.
void bound_text_gather_rows(const struct tensor *const *table, unsigned parts, const uint64_t *rows, size_t count, float *out);
void bound_text_merge(const struct model *model, unsigned tokens, const float *carry, float *merged);
struct bound_text_layer *bound_text_layer_open(const struct reference *reference, const struct application *application);
// Borrow a reader for this application's PLE. NULL uses the original table fragments.
void bound_text_layer_set_ple(struct bound_text_layer *layer, struct ple_bundle_reader *reader);
void bound_text_apply(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row,
                      const struct interpret_taps *taps, bool inputs_only);
// Forward independent rows with one weight load per layer. With groups, add route counts to [group, layer, expert].
struct stream bound_text_sweep(const struct reference *reference, struct rows rows, size_t stride,
                                const uint8_t *groups, uint64_t *counts);
void bound_text_layer_close(struct bound_text_layer *layer);
