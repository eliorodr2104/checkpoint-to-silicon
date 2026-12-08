// FP32 reference of Inkling 2 (model_type inkling2_loop), the arithmetic of transformers 5.26's
// Inkling2LoopForCausalLM with float activations: the vendor's NVFP4 activation quantization inside the experts is not
// applied by default. The `vendor` option enables it for comparison. The reference maps the checkpoint and widens
// only the model-level vectors at open; a layer's weights are widened per
// application and freed after it, the experts per use from their NVFP4/MXFP8 codes (src/frontend/nvfp4.c), the
// embedding per token and the unembedding in blocks of rows. Once quantized (packed set), the quantized matrices widen
// from their codes instead: the C model of a compiled Inkling.
// Peak memory on Inkling 2 Mini: one layer (~110 MB) plus one expert and the activations.
#pragma once

#include <stdbool.h>
#include <stdio.h>

#include "interpret.h"
#include "reference.h"

// A layer's shape (set at open) and, while it runs, its weights in FP32.
struct inkling_layer {
    bool full, loop, nvfp4;             // full attention (else sliding window); looped layer; experts NVFP4 (else MXFP8)
    unsigned heads, kv_heads, head_dim, extent, queries;  // extent: relative-bias distances; queries: 0 (layer 0), 1, 3
    float *attention_queries, *mlp_query;  // queries x W, W: block attention residuals before attention and MLP
    float *norm[3], *mlp_norm;          // sliding: norm[0] before q, k, v; full: one each
    struct matrix q, k, v, relative, sink, gate, o, router, k_dynamic, v_dynamic;  // k/v_dynamic: full layers only
    float *q_scale, *relative_scale, *relative_proj, *router_bias;  // heads x D, heads x d_rel, d_rel x extent, E
    float *k_conv, *v_conv;             // sliding: C x taps (conv1d, last tap current); full: taps x C (first current)
    float *attention_conv, *mlp_conv;   // W x taps
    struct matrix controller[4][3];     // loop layers: q, k, v, mlp message gates; down, forget, gain
};

// The quantized matrices, in the order of a compiled Inkling's widths: 0 the head, per layer q, k, v, the attention's
// output gate, o and the experts (all of the layer's at one width), last the embedding. Other weights stay as stored.
enum { INKLING_Q, INKLING_K, INKLING_V, INKLING_GATE, INKLING_O, INKLING_EXPERTS, INKLING_MATRICES };
size_t inkling_matrix_count(const struct model *model);
size_t inkling_matrix(unsigned layer, int slot);
void inkling_matrix_label(const struct model *model, size_t index, char label[16]);
// The experts' inner width as quantized: expert_hidden rounded up to a quantization group (zero rows and columns: the
// tiny checkpoint's 32), and the bytes of one expert at a width: gate | up | down in the pack_matrix layout.
unsigned inkling_padded(const struct model *model);

struct quantized_model;

struct inkling {
    const struct model *model;
    unsigned taps, d_rel, window, block, loop_start, loop_end, passes, rank, unpadded;
    float qk_clip, relative_clip, log_floor, log_alpha, gate_cap, up_cap, route_scale, logit_cap;
    const struct tensor *embedding;     // BF16 rows, widened per token
    float *embedding_norm, *final_norm, *output_query, *message_queries;  // message: loop layers x 4 (q, k, v, mlp) x W
    const struct tensor *head;          // the unembedding; its first unpadded rows are used (Inkling2UnpadVocab)
    struct inkling_layer *layers;
    bool vendor;                        // expert inputs quantized as the vendor's semantics say (inkling_quantize_input)
    // Quantized (the C model): matrix i (inkling_matrix order) widens from packed[i] at bits[i] where packed[i] is set.
    uint8_t *const *packed;
    const unsigned *bits;
    const struct quantized_model *code_owner;  // borrowed while its file-backed codes are used under a memory limit
    // Per-expert widths (layers x experts, NULL: the experts matrix's): experts one after the other in its codes at their
    // widths; a WIDTH_PRUNED expert has no codes and the router never chooses it.
    const unsigned *expert_bits;
    float *const *routers;  // fitted BF16 values widened to FP32, one router per stored layer
};

void inkling_open(struct inkling *inkling, const struct model *model);
void inkling_close(struct inkling *inkling);
// The composition's application count (48 for Inkling 2 Mini) and the stored layer of application a.
unsigned inkling_applications(const struct inkling *inkling);
unsigned inkling_layer_of(const struct inkling *inkling, unsigned application);
// Layer l's weights widened into y (from the codes where quantized); inkling_layer_close frees them.
void inkling_layer_open(const struct inkling *inkling, unsigned l, struct inkling_layer *y);
void inkling_layer_close(struct inkling_layer *y);
// Expert e of layer l in FP32: gate_up (2F x W, gate rows first) and down (W x F), from the codes where quantized.
void inkling_expert_weights(const struct inkling *inkling, unsigned l, unsigned e, float *gate_up, float *down);
void inkling_expert_weights_reclaim(const struct inkling *inkling, unsigned l, unsigned e, float *gate_up, float *down);

// What a layer application feeds its matrices, for calibration: tap(slot, x, T, columns) with slot INKLING_Q (the input
// of q and of the output gate), INKLING_K, INKLING_V, INKLING_O or INKLING_EXPERTS (the MLP's normed input: the
// router's and every expert's), and route(chosen, T): the experts each token chose (T x experts_per_token).
struct inkling_taps {
    void (*tap)(void *context, int slot, const float *x, size_t T, size_t columns);
    void (*route)(void *context, const uint32_t *chosen, size_t T);
    void *context;
};

// The forward pass, layer-major over rows sequences of length L each (T = rows x L tokens, each row its own sequence
// from position 0): the state between layer applications. inkling_begin embeds; inkling_apply runs the next application
// (a: its composition run entry; y: its stored layer's weights, opened by the caller; taps may be NULL); inkling_finish returns
// the final normed hidden states (T x W, malloc'd) and frees the state.
struct inkling_state { struct carry carry; };
void inkling_begin(const struct inkling *inkling, struct inkling_state *state, const uint32_t *ids, size_t rows, size_t L);
void inkling_apply(const struct inkling *inkling, struct inkling_state *state, const struct application *a,
                   const struct inkling_layer *y,
                   const struct inkling_taps *taps);
float *inkling_finish(const struct inkling *inkling, struct inkling_state *state);
void inkling_state_copy(const struct inkling *inkling, struct inkling_state *to, const struct inkling_state *from);
void inkling_state_free(const struct inkling *inkling, struct inkling_state *state);

// Hidden states after the final norm for ids[0..count) at positions 0..count-1: count x width, malloc'd. states (NULL:
// skip) gets each layer application's output in order, applications x count x width.
float *inkling_forward(const struct inkling *inkling, const uint32_t *ids, size_t count, float *states);
// DSpark's BF16 target features [token][tap][width]. Visit IDs are sorted and zero-based; inkling_applications()
// selects the final normalized stream. Each other ID selects the carry entering that visit, after any loop restart.
// Returns the FP32 final normalized stream (caller frees it), as inkling_forward does.
float *inkling_dspark_features(const struct inkling *inkling, const uint32_t *ids, size_t count, const unsigned *visits,
                              size_t taps, uint16_t *features);
// Softcapped logits of count rows of final hidden states: count x unpadded.
// The final normed hidden states of rows sequences of L tokens each (rows x L x width, malloc'd), layer-major.
float *inkling_rows(const struct inkling *inkling, const uint32_t *ids, size_t rows, size_t L);
// Forward one or two independent batches with the same shape and their own carry and GEMMs. A second batch
// shares the widened layer and can reuse a few widened experts from the same visit if memory has been reserved.
enum { INKLING_RETAINED_EXPERTS = 8 };
struct inkling_batch_stats { size_t layer_opens, expert_widens, expert_hits; };
size_t inkling_expert_widening_bytes(const struct inkling *inkling);
struct inkling_batch_stats inkling_rows_batches(const struct inkling *inkling, const uint32_t *const ids[2], size_t rows,
                                                size_t L, unsigned expert_slots, float *hidden[2]);
// The unembedding's unpadded rows in FP32 (unpadded x width into w), from its codes once quantized.
void inkling_head(const struct inkling *inkling, float *w);
enum { INKLING_HEAD_BLOCK = 4096 };
size_t inkling_head_tile_rows(size_t remaining);
void inkling_head_rows(const struct inkling *inkling, size_t first, size_t count, float *w);
void inkling_release_head(const struct inkling *inkling);  // after the last readout tile from the codes
void inkling_logits(const struct inkling *inkling, const float *hidden, size_t count, float *logits);
// Total NLL of ids[1..count) given the prefix, and how many were the argmax.
struct score inkling_score(const struct inkling *inkling, const uint32_t *ids, size_t count);

// The vendor's quantization of expert inputs, per row of x (rows x columns, in place): NVFP4 (hf_quant_config's
// "fouroversix_mae": per-token amax, tensor scale amax / (6 x 256), per block of 16 an e4m3 scale mapping the block's
// maximum to 6 or to 4, whichever reconstructs with the smaller absolute error, E2M1 rounded to nearest even) or MXFP8
// (an E8M0 scale 2^(floor(log2 max) - 8) per 32, e4m3 values rounded to nearest even).
void inkling_quantize_input(float *x, size_t rows, size_t columns, bool nvfp4);

// Routing profile per layer application (routing.c's JSON with "applications" for "layers").
void inkling_routing(FILE *out, const struct inkling *inkling, const char *corpora, const char *split, size_t tokens,
                    const char *trace_path, const char *trace_ids);
