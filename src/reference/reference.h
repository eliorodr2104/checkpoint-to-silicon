// The reference model: the checkpoint's own arithmetic in FP32 (weights widened from BF16/FP16), with Accelerate.
// Later stages measure against it: KL of a quantized matrix, GPTQ statistics, the quality gate.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "../common/util.h"
#include "../common/sweep.h"
#include "../common/score.h"
#include "../ir/model.h"

// One weight matrix in FP32, rows x columns, row-major (the checkpoint's [out, in] layout). round_input: its products read
// the input rounded to E4M3 blocks (its binding's round_input; tech_linear).
struct matrix { float *data; size_t rows, columns; bool round_input; };

struct reference_layer {
    float *attention_norm, *ffn_norm, *q_bias, *k_bias, *v_bias, *o_bias, *q_norm, *k_norm;  // NULL when absent
    struct matrix q, k, v, o, gate, up, down;  // gate, up, down: dense FFN layers only
    struct matrix router, *expert_gate, *expert_up, *expert_down;  // MoE layers (router.data set): experts entries each
    // Experts stay compact (data NULL) and are widened per use (reference_expert): from the checkpoint (source: gate,
    // up, down, experts entries each), or, once quantized, from their codes (packed at bits, gate | up | down per expert).
    const struct tensor **source;
    const uint8_t *packed;
    unsigned bits;
    const unsigned *expert_bits;  // per expert, its width in packed (experts one after the other); NULL: all at bits
    bool open;  // widened (reference_layer_open, or reference_layer on a mapped reference)
};

struct quantized_model;

struct reference {
    const struct model *model;
    float *embedding, *final_norm;  // embedding: vocab x width
    struct matrix head;             // aliases the embedding when tied
    struct reference_layer *layers;
    // Mapped (reference_map, the streaming compile): only the final norm is widened at open. A layer is widened when
    // reference_layer asks for it and freed by reference_release: from the mapped checkpoint with the norm folds applied
    // (folds: 2 per layer, attention then FFN, or NULL), or, once a quantized model holds its codes (packed and bits,
    // indexed as matrix_count, packed[i] NULL until quantized), from them. The embedding (NULL) is widened per row and
    // the head (data NULL) per scoring call, both from their codes once quantized. Every function here takes either kind.
    bool mapped;
    const bool *folds;
    uint8_t *const *packed;
    const unsigned *bits;
    const struct quantized_model *code_owner;  // backing file of this mapped reference under a memory limit
    // MoE, once quantized with per-expert widths: layers x experts widths of the gate slots' experts (NULL: the
    // slot's width), and per layer a refit router (experts x width, or NULL: the checkpoint's), both read by
    // reference_layer. A gate slot's codes may be set before the layer's q (a sensitivity probe): only the experts
    // then come from codes.
    const unsigned *expert_bits;
    float *const *routers;
    // Inkling 2 (inkling2_loop): its own reference (inkling.h) behind this one; open, map, close, scoring and routing
    // go to it, quantize_model and lower to their Inkling versions.
    struct inkling *inkling;
};

// Widens every weight to FP32. Dense and qwen3_moe-style MoE layers (router, top-k experts, no shared expert); fails on
// shared experts and sliding windows.
void reference_open(struct reference *reference, const struct model *model);
// The mapped kind: nothing but the final norm widened (struct reference above).
void reference_map(struct reference *reference, const struct model *model);
void reference_close(struct reference *reference);
// Layer l, widened if it is not (mapped); reference_release frees it again (mapped only, and the checkpoint pages it
// read stop counting against the process). Layers of an open reference stay as they are.
struct reference_layer *reference_layer(const struct reference *reference, unsigned l);
void reference_release(const struct reference *reference, unsigned l);
// Elements [first, first + count) of a checkpoint tensor in FP32.
void reference_widen(const struct tensor *tensor, size_t first, size_t count, float *out);
// The same for a binding's tensor (expert e's when it holds one tensor per expert) in its source format, block scales
// applied: the one widening of every block-scaled source (first and count whole blocks of 32 for those).
void reference_widen_binding(const struct binding *binding, unsigned expert, size_t first, size_t count, float *out);
// One layer's weights alone, widened (reference_layer_close frees them).
void reference_layer_open(struct reference_layer *layer, const struct model *model, unsigned index);
void reference_layer_close(struct reference_layer *layer, const struct model *model);

// Token rows, each of the same length and each a sequence of its own starting at position 0.
struct rows { const uint32_t *ids; size_t count, length; };

// Exact rewrite: folds the attention norm weights (ffn: the FFN norm's) of a layer into the columns of q, k, v (gate,
// up) and sets them to 1. The function is the same; what changes is the range of each group the quantizer sees.
void reference_fold(struct reference *reference, unsigned layer, bool ffn);

// The matrix of a layer with this role (q, k, v, o, gate, up or down).
struct matrix *reference_slot(struct reference_layer *layer, enum role role);
// Expert e's matrix (which: 0 gate, 1 up, 2 down) of a MoE layer in FP32, widened into `into` (rows x columns floats).
struct matrix reference_expert(const struct model *model, const struct reference_layer *layer, unsigned e, int which,
                               float *into);

// Where reference_block copies the input of each matrix (count rows each, NULL to skip): the attention norm output
// (q, k, v: width), the attention mix (o: heads x head_dim), the FFN norm output (gate, up, router: width), SiLU(gate) up
// (down: hidden; dense layers only); and middle, the residual stream between attention and FFN (width). attention_only:
// stop there (x gets middle; ffn, if set, still gets the FFN norm output).
struct block_inputs { float *attention, *output, *ffn, *down, *middle; bool attention_only; };

// The MoE routing of T tokens from their router logits p (T x experts, overwritten): softmax over all experts, the
// experts_per_token most likely (ties: the lower id; chosen, most weight first), their weights renormalized if
// norm_topk_prob (weight, T x experts_per_token). widths (or NULL): the layer's expert widths, WIDTH_PRUNED never chosen.
void reference_route(const struct model *model, float *p, size_t T, const unsigned *widths, uint32_t *chosen, float *weight);
// One decoder block with weights y on x (count x width, positions 0..count-1), in place.
void reference_block(const struct model *model, const struct reference_layer *y, float *x, size_t count,
                     const struct block_inputs *inputs);
// The same, and on a MoE layer the experts each token chose: count x experts_per_token, most weight first (NULL: skip).
void reference_block_routed(const struct model *model, const struct reference_layer *y, float *x, size_t count,
                            const struct block_inputs *inputs, uint32_t *experts);
// One application of the block on x (T x width, one row from position 0), in place, its matrix inputs and routing to
// taps (interpret.h; NULL: none): the calibration loop's view of this store.
struct interpret_taps;
void reference_apply(const struct model *model, const struct reference_layer *y, float *x, size_t T,
                     const struct interpret_taps *taps);
// rows sequences of T tokens each (x: rows x T x width, each from position 0) through one block, in place: a dense
// layer row by row as reference_block; a MoE layer's attention row by row, then its experts over all rows' tokens at
// once (each expert widened once, not once per row: on the 30B the widening, not the products, was most of a sweep).
// experts (or NULL): rows x T x experts_per_token chosen experts.
void reference_blocks(const struct model *model, const struct reference_layer *y, float *x, size_t rows, size_t T,
                      uint32_t *experts);
// x (count x width) gets the embedding rows of ids; embedding NULL is the model's own.
void reference_embed(const struct reference *reference, const float *embedding, const uint32_t *ids, size_t count,
                     float *x);
void reference_final_norm(const struct reference *reference, float *x, size_t count);
// y (count x rows) = x (count x columns) w^T.
void reference_linear(const float *x, size_t count, const struct matrix *w, float *y);

// Layer-major sweep: rows sequences of length tokens each (a stream of rows x tokens x width floats) through every
// layer, each layer widened once (reference_layer, then reference_release) and run row by row as reference_block, so
// the values equal a row-major forward. counts (MoE, or NULL): per group (group[row], or 0 when group is NULL), layer and
// expert, how often the rows route to it (groups x layers x experts, added to). trace (or NULL): the chosen experts,
// rows x layers x tokens x experts per token bytes (MoE layers only; experts <= 256).
void reference_sweep(const struct reference *reference, const struct stream *stream, size_t rows, size_t tokens,
                     uint64_t *counts, const unsigned *group, uint8_t *trace);

// Next-token scores of the sequence: total NLL of ids[1..count) given the prefix, and how many were the argmax.
struct score { double nll; size_t tokens, hits; double kl; };  // kl: reference_score_kl only
struct score reference_score(const struct reference *reference, const uint32_t *ids, size_t count);
// The same, and per position the REFERENCE_TOP most likely next tokens with their log-probabilities, most likely first:
// top and logp hold (count - 1) x REFERENCE_TOP each. Short vocabularies pad with the first id and -INFINITY.
struct score reference_score_top(const struct reference *reference, const uint32_t *ids, size_t count, uint32_t *top,
                                 float *logp);
// Number of complete rows per forward batch at this many predicted positions per row.
size_t reference_score_batch(const struct reference *reference, size_t tokens);
// The same for rows sequences of length count each (ids: rows x count), layer-major: scores[row] per row, and top and
// logp (NULL to skip) rows x (count - 1) x REFERENCE_TOP. Equal to reference_score_top row by row.
void reference_score_rows(const struct reference *reference, const uint32_t *ids, size_t rows, size_t count,
                          struct score *scores, uint32_t *top, float *logp);
// Score final bound-text carries with the same merge and readout as reference_score_rows. Each reader call supplies
// (rows.length - 1) x residual.streams x width floats. The last ID is a target, as in the original scorer.
void reference_score_bound_carry(const struct reference *reference, struct rows rows,
                                 void (*read_carry)(void *context, size_t row, float *carry), void *context,
                                 struct score *scores, uint32_t *top, float *logp, const bool *keep);
// reference_score_rows, and per row the KL(reference || this model) summed over its positions, from the reference's top
// tokens and log-probabilities (as reference_score_rows gave them; NULL: kl 0): those tokens plus one bin for the rest,
// as the binaries' `score` with MODEL_SCORE_TOP.
void reference_score_kl(const struct reference *reference, const uint32_t *ids, size_t rows, size_t count,
                        struct score *scores, const uint32_t *top, const float *logp);
// reference_score_kl of the layers from `from` on: prefix holds per row of held its carry at that layer's input,
// (held.length - 1) x width floats (bound decoder: x streams), read only. Not for the looped checkpoint.
void reference_score_kl_from(const struct reference *reference, struct rows held, unsigned from,
                             const struct stream *prefix, struct score *scores, const uint32_t *top, const float *logp);
void reference_score_kept(const struct reference *reference, const uint32_t *ids, size_t rows, size_t count,
                          struct score *scores, const uint32_t *top, const float *logp, const bool *keep);

// Routing profile (routing.c) as JSON on out: per language (en, it) the first `tokens` tokens of a corpus split in rows
// of 512, each its own sequence; per MoE layer how often each expert is chosen and the share of routing events its
// best 1, 2, 4, ..., experts experts take, and that share averaged over the layers. trace (a path, or NULL) gets the
// per-token top-k IDs as bytes, English rows then Italian. Ordinary sweeps are row/layer/token/rank. Repeated
// applications stream application/row/token/rank and expose their stored layer IDs in application_layers.
// trace_ids optionally exports the same input rows and records the two files' SHA-256 digests in the profile.
void reference_routing(FILE *out, const struct reference *reference, const char *corpora, const char *split, size_t tokens,
                       const char *trace, const char *trace_ids);
