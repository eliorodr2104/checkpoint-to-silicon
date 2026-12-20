// The reference interprets the model composition: one layer application
// is its block's ops in order, each a call to the FP32 function of its technology (tech_*.c). Each application sees whole
// rows (rows x L tokens, each row its own sequence from position 0); only the carry crosses applications.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../ir/composition.h"
#include "reference.h"

// The residual scheme's state between applications: the stream h (T x W); for block attention residuals the completed
// block states B[0..n), and for a loop the stream entering it (pre_h, pre_n) and the previous pass's block states after
// its first and its output (the message sources).
enum { CARRY_PREVIOUS = 8 };
struct carry {
    size_t T, L;
    size_t mapped_bytes;  // bytes of each T x W matrix when backed by a scratch file, zero for heap
    float *h, **B, *pre_h, *previous[CARRY_PREVIOUS];
    unsigned n, pre_n, previous_count, pass;
};

// An application's weights: slot[op->first + s - slot_first[op->tech]] widened (data NULL: absent; vectors rows x 1).
// expert(context, e, which, into): expert e's gate (which 0), up (1) or down (2), or gate | up rows then down (3), widened
// into `into` unless it is already (the returned matrix says where).
struct stacked_expert_source {
    const struct tensor *gate_up, *down;
    const struct model *model;  // eligible to reclaim mapped BF16 source pages under a memory limit
    const struct binding *up_each, *down_each;  // one tensor per expert (no gate), in place of the stacked ones
};
struct matrix reference_stacked_expert(const void *source, unsigned expert, int which, float *into);

struct layer_weights {
    const struct matrix *slot;
    struct matrix (*expert)(const void *context, unsigned e, int which, float *into);
    const void *context;
    const unsigned *widths;  // MoE: per expert its width; a WIDTH_PRUNED expert is never chosen (NULL: none pruned)
    const float *ngram_embeddings;  // PLE: prepared rows of shape T x E, required on configured layers only
    const float *moe_out;           // MoE: its T x width output already computed (tech_moe_rows), or NULL
    const float *routed_input;      // MoE: the router's and the routed experts' input (op in[1]), NULL: the op's input
};

// Read flattened hyper streams using one plus the stored norm, including the final merge without injection.
void interpret_hyper_read(const struct hyper_connection_p *p, const struct matrix *slot, const float *carry, unsigned width,
                          unsigned tokens, float *out, float *inject);
// A fixed-weight read of the streams carry (stream_p): out [tokens][width].
void interpret_stream_read(const struct stream_p *p, const struct matrix *slot, const float *carry, unsigned width,
                           size_t tokens, float *out);

// What an application feeds its matrices, for calibration: tap(slot, x, T, columns) with TAP_Q, TAP_K, TAP_V (the
// attention's inputs; the output gate reads q's), TAP_O (the mixed heads), TAP_MLP (the FFN's or the experts' input),
// TAP_DOWN (a dense FFN's or a gate-free shared expert's down input), TAP_ROUTED (a MoE's second input: the router's and
// the latent reduction's), TAP_EXPERT (the routed experts' input: the latent, or the routed input), TAP_LATENT (the
// normed latent sum, the expansion's input), TAP_INDEX (the LayerNorm'ed input of a sparse index's query projection)
// and TAP_CARRY (the carry after a write that is not the block's last); route(chosen, T): the experts each token chose.
// attention_only: stop after the first write.
enum { TAP_Q, TAP_K, TAP_V, TAP_GATE, TAP_O, TAP_MLP, TAP_DOWN, TAP_ROUTED, TAP_EXPERT, TAP_LATENT, TAP_INDEX, TAP_CARRY };
struct interpret_taps {
    void (*tap)(void *context, int slot, const float *x, size_t T, size_t columns);
    void (*route)(void *context, const uint32_t *chosen, size_t T);
    void *context;
    bool attention_only;
    // Two-matrix MoE: a pass tapping only its experts' or shared expert's inputs skips the routed experts (its output
    // is then not the layer's).
    bool skip_routed;
    // Softmax MoE: one weighted term of the routed sum, before the shared expert.
    void (*routed_term)(void *context, unsigned expert, float weight, const float *output, size_t width);
};

// One application of the run list on the carry (taps may be NULL). vendor: experts read their inputs quantized as
// the checkpoint's vendor does (moe_quantize_input).
void interpret_application(const struct composition *c, const struct application *a, const struct layer_weights *w,
                           struct carry *carry, const struct interpret_taps *taps, bool vendor);
// Apply the prefix of the block through TAP_MLP and stop before the MoE computation.
void interpret_moe_inputs(const struct composition *c, const struct application *a, const struct layer_weights *w,
                           struct carry *carry, const struct interpret_taps *taps);
void carry_copy(struct carry *to, const struct carry *from, size_t width, unsigned layers);
float *carry_buffer(const struct carry *carry, size_t width);
void carry_park(struct carry *carry);  // drop the process mappings of an idle carry
void carry_clear(struct carry *carry);  // release values, leaving the state pointer array for reuse
void carry_free(struct carry *carry);

// Technologies (FP32, Accelerate). y[T x rows] = x[T x columns] w^T (+ bias).
void tech_linear(const float *x, size_t T, const struct matrix *w, const float *bias, float *y);
// Scratch buffers kept between calls (one set per thread) and reallocated when their size changes; each is written in
// full before it is read.
enum { SCRATCH_Q, SCRATCH_K, SCRATCH_V, SCRATCH_MIXED, SCRATCH_GATE, SCRATCH_UP, SCRATCH_SCORES, SCRATCH_ROUTER,
       SCRATCH_GATHER, SCRATCH_EXPERT, SCRATCH_WEIGHTS, SCRATCH_BUFFER, SCRATCH_BUFFERS = SCRATCH_BUFFER + 8 };
float *tech_scratch(int which, size_t floats);
// RMS norm of each width-long row (weight NULL: unweighted); in place allowed.
void tech_rms_row(const float *x, const float *weight, size_t width, float eps, float *y);
void tech_rms(const float *x, size_t rows, size_t width, float eps, const float *weight, float *y);
void tech_attention(const struct attention_p *p, const struct matrix *w, const float *const in[3], size_t T, size_t L,
                    float *out, const struct interpret_taps *taps, bool reuse_workspace);
void tech_ffn(const struct ffn_p *p, const struct matrix *w, const float *x, size_t T, float *out,
              const struct interpret_taps *taps);
void tech_silu(float *gate, const float *up, size_t count);  // gate = SiLU(gate) up
void tech_relu2_tanh(float *x, size_t count, float clamp);    // x = (clamp max(tanh(x / clamp), 0))^2
// Softmax routing over score (T x E, overwritten): the top K per token (ties: the lower id) and their probabilities,
// renormalized to sum 1 if renormalize (reference_route, quantize_routed_experts). widths (or NULL): experts at
// WIDTH_PRUNED are never chosen, the router falls through to the next; the probabilities stay those of all E.
void moe_route_softmax(float *score, size_t T, size_t E, size_t K, bool renormalize, const unsigned *widths,
                       uint32_t *chosen, float *weight);
// Sigmoid routing over score (T x E logits, overwritten by their sigmoids): the top K of score + bias (widths: as above)
// and their scores renormalized to sum 1, times scale.
void moe_route_sigmoid(float *score, size_t T, size_t E, size_t K, const float *bias, float scale, const unsigned *widths,
                       uint32_t *chosen, float *weight);
// One expert of a capped op on n rows of in: down (n x width) from gate_up (2F x width, gate rows first) and down_w
// (width x F); hidden (n x 2F) and act (n x F) are scratch.
void moe_expert_capped(const struct moe_p *p, const struct matrix *gate_up, const struct matrix *down_w, const float *in,
                       size_t n, float *hidden, float *act, float *down, bool vendor, bool nvfp4);
void tech_moe(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights, bool vendor,
              bool nvfp4, const float *x, size_t T, float *out, const struct interpret_taps *taps);
// tech_moe on T / L rows of L tokens, each row's products as one tech_moe of L tokens computes them (so the same bits),
// every expert's weights fetched once for all rows. taps: route sees all T tokens; routed_term needs L == T.
void tech_moe_rows(const struct moe_p *p, const struct matrix *w, const struct layer_weights *weights, bool vendor,
                   bool nvfp4, const float *x, size_t T, size_t L, float *out, const struct interpret_taps *taps);
void moe_quantize_input(float *x, size_t rows, size_t columns, bool nvfp4);
void tech_short_convolution(float *x, size_t T, size_t L, size_t C, const float *w, unsigned taps);
void tech_dynamic_convolution(float *x, const float *input, size_t T, size_t L, unsigned heads, unsigned D,
                              const float *fixed, const struct matrix *proj, unsigned taps);
void tech_attention_residual(const float *const *states, unsigned n, const float *queries, unsigned count, size_t T,
                             size_t W, float *const *out);
void tech_message_gate(const struct message_p *p, const struct matrix *gate, const float *h, const float *message,
                       size_t T, size_t W, float *out, bool reuse_workspace);
