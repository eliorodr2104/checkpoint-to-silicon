// Model composition: per layer kind (a block) a short
// list of technology instances (ops) with their parameters and tensor bindings, a run list of layer applications, a
// residual scheme and the list of quantizable matrices. compose() builds it from config.json and the checkpoint's
// tensor names through one recipe per model_type (src/frontend/recipes.c, data only); every stage after the frontend
// reads this, never a model_type.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

struct json;

struct model;
struct tensor;

enum tech { TECH_EMBED, TECH_NORM, TECH_ATTENTION, TECH_CONV, TECH_FFN, TECH_MOE, TECH_READ, TECH_WRITE, TECH_MESSAGE,
            TECH_UNEMBED, TECH_HYPER_READ, TECH_HYPER_WRITE, TECH_DELTANET, TECH_NGRAM, TECH_STREAM_READ, TECH_STREAM_WRITE,
            TECH_COUNT };

// Binding slots, grouped by technology (slot_first[tech] .. slot_first[tech + 1]); an op's slot s is binding
// op->first + s - slot_first[op->tech] of its layer's row. Absent tensors leave the binding empty.
enum slot {
    SLOT_EMBED_WEIGHT,
    SLOT_NORM_WEIGHT,                                                      // none: unweighted
    SLOT_Q, SLOT_K, SLOT_V, SLOT_O, SLOT_Q_BIAS, SLOT_K_BIAS, SLOT_V_BIAS, SLOT_O_BIAS, SLOT_Q_NORM, SLOT_K_NORM,
    SLOT_GATE, SLOT_SINK, SLOT_RELATIVE, SLOT_Q_SCALE, SLOT_RELATIVE_SCALE, SLOT_RELATIVE_PROJ,  // output gate, ...
    SLOT_K_CONV, SLOT_V_CONV, SLOT_K_DYNAMIC, SLOT_V_DYNAMIC,             // k/v short convolutions
    SLOT_QSA_QK, SLOT_QSA_Q_NORM, SLOT_QSA_K_NORM,                       // compressed sparse index: packed q|k, or
    SLOT_QSA_Q, SLOT_QSA_K, SLOT_QSA_WEIGHTS, SLOT_QSA_Q_NORM_BIAS, SLOT_QSA_K_NORM_BIAS,  // separate, LayerNorms, head weights
    SLOT_CONV_WEIGHT,
    SLOT_FFN_GATE, SLOT_FFN_UP, SLOT_FFN_DOWN,
    SLOT_ROUTER, SLOT_ROUTER_BIAS, SLOT_EXPERT_GATE, SLOT_EXPERT_UP, SLOT_EXPERT_DOWN, SLOT_EXPERT_GATE_UP,
    SLOT_SHARED_GATE, SLOT_SHARED_UP, SLOT_SHARED_DOWN, SLOT_SHARED_EXPERT_GATE,
    SLOT_LATENT_DOWN, SLOT_LATENT_NORM, SLOT_LATENT_UP,                    // routed experts in a latent width
    SLOT_READ_QUERIES,
    SLOT_WRITE_NONE,                                                       // writes bind nothing
    SLOT_MESSAGE_DOWN, SLOT_MESSAGE_FORGET, SLOT_MESSAGE_GAIN, SLOT_MESSAGE_QUERY,
    SLOT_UNEMBED_WEIGHT,
    SLOT_HYPER_NORM, SLOT_HYPER_DOWN, SLOT_HYPER_UP, SLOT_HYPER_INJECT,
    SLOT_HYPER_WRITE_NONE,
    SLOT_DELTA_QKV, SLOT_DELTA_Z, SLOT_DELTA_B, SLOT_DELTA_A, SLOT_DELTA_CONV, SLOT_DELTA_A_LOG,
    SLOT_DELTA_DT_BIAS, SLOT_DELTA_NORM, SLOT_DELTA_OUT,
    SLOT_DELTA_Q, SLOT_DELTA_K, SLOT_DELTA_V, SLOT_DELTA_Q_CONV, SLOT_DELTA_K_CONV, SLOT_DELTA_V_CONV,  // or separate
    SLOT_NGRAM_KEY, SLOT_NGRAM_VALUE, SLOT_NGRAM_KEY_NORM, SLOT_NGRAM_QUERY_NORM, SLOT_NGRAM_CONV_NORM, SLOT_NGRAM_CONV,
    SLOT_STREAM_READ_LOGIT, SLOT_STREAM_NORM, SLOT_STREAM_WRITE_LOGIT, SLOT_STREAM_RETENTION,
    SLOT_COUNT
};
extern const enum slot slot_first[TECH_COUNT + 1];
const char *tech_name(enum tech tech);
const char *slot_label(enum slot slot);

// How a binding's tensor is stored in the checkpoint, told by its dtype and its companion block scale (binding scale).
// With a scale, one per 32 columns, E8M0 (U8) or FP32: MXFP4 (U8 pairs of E2M1, the even column in the low nibble),
// MXFP8 (float8_e4m3fn) and E4M3 blocks (BF16, FP16 or FP32 values the vendor rounds to float8_e4m3fn under the scale).
// Without one: U8 is NVFP4 and float8_e4m3fn MXFP8 with factors read by tensor name (src/frontend/nvfp4.c).
enum source { SRC_PLAIN, SRC_NVFP4, SRC_MXFP8, SRC_MXFP4, SRC_E4M3_BLOCKS };

// One tensor, or rows of one, an op uses. Experts: either one stacked tensor (experts x rows x columns) or, when the
// checkpoint has one tensor per expert, experts holds them (count entries).
struct binding {
    const struct tensor *tensor;          // NULL: absent
    const struct tensor **experts;
    uint32_t row0, stride;                // rows used: row0, row0 + stride, ... (interleaved gate/up: stride 2)
    enum source source;
    const struct tensor *scale, **expert_scales;  // the block scales (per expert with experts), NULL: none
    // Its products read their input rounded to float8_e4m3fn in blocks of 32 under power-of-two scales
    // (e4m3_blocks_round): the checkpoint declares dynamic FP8 block activations for its block-scaled matrices.
    bool round_input;
};

enum rope { ROPE_NONE, ROPE_PLAIN, ROPE_SCALED_LINEAR, ROPE_SCALED_BANDS };
enum router_score { SCORE_SOFTMAX, SCORE_SIGMOID };
// The carry: one sum, block states, or streams x width (hyper: read and written through learned mixes of the streams;
// streams: through fixed per-stream weights, stream_p).
enum residual { RESIDUAL_SUM, RESIDUAL_BLOCK_ATTENTION, RESIDUAL_HYPER, RESIDUAL_STREAMS };
// The FFN and expert activation: SwiGLU (gate, up, down), or the square of c tanh(relu(h) / c) (up, down; clamp c).
enum activation { ACT_SWIGLU, ACT_RELU2_TANH };

struct norm_p { float eps; };
struct attention_p {
    unsigned heads, kv_heads, head_dim, inputs;  // inputs: 1 (q, k, v read one buffer) or 3
    unsigned window;                             // sliding window, 0: none
    enum rope rope;
    double theta, factor, low, high, original;   // RoPE and its scaling (linear: factor; banded: all four)
    // Dynamic YaRN on plain RoPE: plain below yarn_original positions; a row or session
    // past it runs at the scale yarn_scale gives (factor at most yarn_factor) from position yarn_original on, every
    // key re-rotated once. yarn_original 0: none (no RoPE, or linear/banded scaling).
    double yarn_original, yarn_factor, beta_fast, beta_slow;
    bool yarn_truncate;                          // the correction range rounded outward (transformers' truncate)
    unsigned taps;                               // k/v short convolutions (bound k_conv/v_conv), 0: none
    unsigned d_rel, extent;                      // relative bias from the hidden state (bound relative), 0: none
    float qk_clip, relative_clip;                // scaled L2 clips (bound q_scale/relative_scale), 0: none
    float log_floor, log_alpha;                  // log scaling of q and r, floor 0: none
    float eps;                                   // q/k norms, value norm
    bool value_norm;                             // unweighted RMS norm of each value head
    unsigned rotary_dim;                        // rotary prefix of each head; zero: the whole head
    bool qk_norm_offset;                         // Q/K RMS weights store multiplier minus 1
    unsigned index_heads, index_dim, index_group, index_budget;  // 0 heads: no sparse index
    // The index's own projections: q from LayerNorm(x) (weight and bias), k LayerNorm'ed after its projection, per
    // query head weights from x (SLOT_QSA_WEIGHTS) on the scores; else the packed q|k with RMSNorms (SLOT_QSA_QK).
    bool index_layer_norm;
    float index_eps;                             // the index's LayerNorms
    bool q_gate_packed;                           // SLOT_Q holds alternate head-sized query and output-gate rows
};
struct conv_p { unsigned channels, taps; };
struct ffn_p { unsigned hidden; enum activation activation; float clamp; };
struct moe_p {
    unsigned experts, top_k, hidden, shared_hidden;
    enum router_score score;
    bool renormalize;                            // the top-k weights to sum 1
    float scale;                                 // times the weights (1: none)
    float gate_cap, up_cap;                      // softcapped SwiGLU, 0: plain SwiGLU
    bool shared_gate_required;                   // requires the shared output sigmoid projection
    enum activation activation;                  // the experts' and the shared expert's
    float clamp;
    // Routed experts in this width (SLOT_LATENT_*: reduced, then RMSNorm'ed with eps and expanded after their sum),
    // 0: the model's. With an input in[1], the router and the routed experts read it, the shared expert in[0].
    unsigned latent;
    float eps;
};
struct read_p { unsigned queries; };             // block attention residual reads: queries outputs
struct write_p { bool partial; };                // block attention residual: the attention's write (partial sum)
struct message_p { unsigned rank, index; float eps; };  // index: which message query (q, k, v, mlp)

struct hyper_connection_p { unsigned streams, rank; float eps; };
struct delta_p {
    unsigned qk_heads, v_heads, key_width, value_width, taps;
    float eps;
    bool sigmoid_gate;
    unsigned updates;                            // delta-rule updates per token (keys, values, betas each), 1: one
    bool gate_first;                             // the output gated, then normed (else normed, then gated)
};
// Fixed-weight multi-stream residual: a read is RMSNorm(sum_j sigmoid(r_j) s_j) w; a write s_j <- (1 - max_forget
// sigmoid(-q_j)) s_j + 2 sigmoid(w_j) y (r, w, q: the bound logits).
struct stream_p { unsigned streams; float eps, max_forget; };

struct ngram_injection_p { unsigned embed, taps, dilation; float eps; };

struct op {
    enum tech tech;
    union { struct norm_p norm; struct attention_p attention; struct conv_p conv; struct ffn_p ffn; struct moe_p moe;
            struct read_p read; struct write_p write; struct message_p message; struct hyper_connection_p hyper;
            struct delta_p delta; struct ngram_injection_p ngram; struct stream_p stream; } p;
    uint8_t in[3], out[3];   // buffer ids within the block, BUFFER_CARRY the residual scheme's carry
    uint16_t first;          // its bindings in the layer's binding row
    const char *label;       // the recipe's name for the instance (its bindings' namespace)
};
enum { BUFFER_CARRY = 0, BUFFERS = 8, QSA_MAX_CONTEXT = 1048576 };

struct block { struct op *ops; unsigned count, bindings; const char *name; };
// One layer application: stored layer, its block, the loop pass (0 outside the loop). control: CONTROL_SAVE (the
// carry is saved before it: the loop starts), CONTROL_RESTART (the carry restarts from the saved one, messages from
// the previous pass).
enum { CONTROL_SAVE = 1, CONTROL_RESTART = 2 };
struct application { uint16_t block, layer, pass; uint8_t control; };

// A quantizable matrix, in the order of the widths JSON: label ("word", "head", "3.q", "3.gate", "embedding"),
// layer (-1: model level) and the binding (NULL: a slot kept only for the order, as a MoE layer's up and down).
struct matrix_entry { char label[16]; int layer; const struct binding *binding; };

// How the frontend validated the source tensors for readers that still widen a checkpoint directly.
enum checkpoint_layout { CHECKPOINT_ROLE_TAGGED, CHECKPOINT_LOOPED_TEXT_V1, CHECKPOINT_BOUND_TEXT_V1 };

// The checkpoint's own speculative drafter (multi-token-prediction head): one more layer of a block's kind, bound as
// bindings[layers] (op_binding with layer == layers), after a fusion of the previous hidden carry and the next token's
// embedding, and its own final merge. present: false when the checkpoint has none.
enum draft_role { DRAFT_FC_EMBEDDING, DRAFT_FC_HIDDEN, DRAFT_NORM_EMBEDDING, DRAFT_NORM_HIDDEN, DRAFT_MIX_NORM,
                  DRAFT_MIX_DOWN, DRAFT_MIX_UP, DRAFT_ROLES };

struct composition {
    const char *model_type;
    enum checkpoint_layout checkpoint_layout;
    unsigned width, vocab, readout, layers, context;   // readout: logits used (<= vocab)
    float logit_cap;                                   // tanh(x / cap) cap on the logits, 0: none
    bool tied, indexed_attention;
    struct op prologue[2], epilogue[3];                // embed (+ norm); final read (block residual), norm, unembed
    unsigned prologue_count, epilogue_count;
    struct binding model_bindings[8];                  // the prologue's and epilogue's (op.first indexes it)
    struct block *blocks;          unsigned block_count;
    unsigned *block_of;                                // per stored layer, its block outside loop passes >= 2
    struct application *run;       unsigned run_count;
    bool *ngram_layer;                                // stored layers with a PLE injection, or NULL
    struct binding **bindings;                         // [stored layer][its block's bindings]; looped blocks share;
                                                       // row [layers] is the draft layer's when draft.present
    struct { bool present; unsigned block; struct binding model[DRAFT_ROLES]; } draft;
    struct { enum residual kind; unsigned block, streams; } residual;
    struct { unsigned start, end, passes; } loop;      // passes 0: no loop
    struct matrix_entry *matrices; size_t matrix_count;
    size_t tensors_bound, tensors_ignored;
};

void composition_free(struct composition *composition);
// Entries of stored layer l are [begin(l), begin(l+1)); model-level entries are outside this range.
size_t composition_matrix_begin(const struct composition *composition, unsigned layer);
// Whether any binding's products read rounded inputs (round_input): caches of calibration and measurement key on it.
bool composition_rounds_inputs(const struct composition *composition);
// The first `layers` stored layers only (a cut of a model, MODELC_LAYERS): their applications and matrices, the
// model-level ones kept. Not inside or after a loop.
void composition_cut(struct composition *composition, unsigned layers);
// The fixed loop can repeat its learned shared transition. A checkpoint with a pass-specific transition is refused.
void composition_check_loop_passes(const struct composition *composition, unsigned passes);
void composition_set_loop_passes(struct composition *composition, unsigned passes);
void composition_print(FILE *out, const struct composition *composition);

// A technology's capability record: what its runtime kernel keeps and serves,
// repeated by the runtime in schedule.h (MODEL_KV_FORMATS, MODEL_GPU, MODEL_RESTART_MARGIN) and printed by info.
// kv_formats: bit f for KV format f of the op's state (0: no KV); state: its run-time state class (NULL: none);
// restart: the state restarts at any earlier position (else only within a ring's margin); sme: its products run on
// the SME unit in prefill; metal: a Metal kernel exists; expert_tiers: its experts are served from the expert file.
struct tech_caps { unsigned kv_formats; const char *state; bool restart, sme, metal, expert_tiers; };
struct tech_caps tech_caps(const struct op *op);
// Per feature, applies or refused with the missing capability named, from the composition's ops (inspect).
void composition_features(FILE *out, const struct composition *composition);
// The binding of an op's slot in stored layer l (model-level ops: l < 0).
const struct binding *op_binding(const struct composition *c, const struct op *op, int layer, enum slot slot);
// The rotary angle per position of dimension pair i (i < head_dim / 2), scaling included, as transformers computes it.
static inline unsigned rotary_dimensions(const struct attention_p *p)
{
    return p->rotary_dim ? p->rotary_dim : p->head_dim;
}
double rope_frequency(const struct attention_p *attention, unsigned pair);
// YaRN at scale s > 1 (arXiv 2309.00071), as transformers' _compute_yarn_parameters: pair i's frequency, and the
// attention factor that multiplies cos and sin (0.1 ln s + 1).
double yarn_frequency(const struct attention_p *attention, double scale, unsigned pair);
double yarn_attention(double scale);
// The YaRN scale for a row or session whose positions end at `end`: 1 up to yarn_original, else the smallest of 2, 4,
// 8, ... (yarn_factor last) that covers it; 0 when no scale does (past yarn_original x yarn_factor) or there is no YaRN.
double yarn_scale(const struct attention_p *attention, size_t end);
// The rope_scaling object of a config (or of the env MODELC_ROPE_SCALING, a JSON object that replaces it, as
// vLLM's --rope-scaling does: Qwen3's card asks for YaRN with original_max_position_embeddings 32768), NULL if none.
const struct json *rope_scaling(const struct json *config);
