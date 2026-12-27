#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include "../common/sweep.h"

struct model;
struct tensor;
struct binding;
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
// The same, keeping the final hyper streams: carry (tokens x streams x width floats) after the last layer.
void bound_text_reference_carry(const struct reference *reference, const uint32_t *ids, unsigned tokens, float *carry,
                                float *merged, FILE *trace);
struct matrix;
struct matrix bound_text_read_weight(const struct binding *binding, float **owned);  // owned: free() when done, or NULL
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
// The application's MoE op, or NULL.
struct op;
const struct op *bound_text_moe_op(const struct bound_text_layer *layer);
// x: the row's MoE input (tokens x width), as bound_text_apply would feed the MoE; the row's carry stops there.
void bound_text_moe_input(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row, float *x);
// A MoE on a second input (the router's, op in[1]): x its experts' inputs (tokens x their width, the latent), z the
// router's (tokens x width); the whole application runs, so the row's carry is the layer's output after.
void bound_text_routed_inputs(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row, float *x,
                              float *z);
// The MoE's output on tokens / length rows of MoE inputs, each row's bits as bound_text_apply computes them, the experts'
// weights fetched once. Then bound_text_apply_moe runs a whole row with its slice of out in place of the MoE.
void bound_text_moe(const struct bound_text_layer *layer, const float *x, size_t tokens, unsigned length, float *out,
                    const struct interpret_taps *taps);
void bound_text_apply_moe(const struct bound_text_layer *layer, const uint32_t *ids, unsigned tokens, float *row,
                          const float *moe_out);
// Rows of `length` tokens per bound_text_moe call: a fixed token count, so the batches never depend on the threads.
static inline size_t bound_moe_rows(size_t length)
{
    return sweep_capacity(length, 16384);
}
// Forward independent rows with one weight load per layer. With groups, add route counts to [group, layer, expert].
struct stream bound_text_sweep(const struct reference *reference, struct rows rows, size_t stride,
                                const uint8_t *groups, uint64_t *counts);
// The same from application `from` on, starting each row from its carry in prefix (read only) instead of its embedding.
struct stream bound_text_sweep_from(const struct reference *reference, struct rows rows, size_t stride, unsigned from,
                                    const struct stream *prefix);
void bound_text_layer_close(struct bound_text_layer *layer);
