// The shape of a recipe (src/frontend/recipes.c): what config.json and the tensor names cannot say about a family.
// Model import and composition share one recipe and the same parsed checkpoint configuration.
#pragma once

#include <stdint.h>

#include "../ir/composition.h"

// Config fields a composition reads. Defaults when a recipe gives no key or the key is absent: kv_heads = heads,
// head_dim = width / heads, local_* = the global ones, local_extent = window, expert_hidden = hidden,
// readout = vocab; else the key's fallback. round_inputs: nonzero when the block-scaled matrices' products read
// dynamic FP8 block activations (binding round_input).
enum field {
    F_LAYERS, F_WIDTH, F_VOCAB, F_READOUT, F_CONTEXT, F_HIDDEN, F_HEADS, F_KV_HEADS, F_HEAD_DIM, F_LOCAL_HEADS,
    F_LOCAL_KV_HEADS, F_LOCAL_HEAD_DIM, F_EPS, F_THETA, F_TIED, F_WINDOW, F_EXTENT, F_LOCAL_EXTENT, F_EXPERTS, F_TOP_K,
    F_EXPERT_HIDDEN, F_SHARED_HIDDEN, F_RENORMALIZE, F_ROUTE_SCALE, F_GATE_CAP, F_UP_CAP, F_D_REL, F_TAPS, F_BLOCK,
    F_LOOP_START, F_LOOP_END, F_PASSES, F_RANK, F_QK_CLIP, F_REL_CLIP, F_LOG_FLOOR, F_LOG_ALPHA, F_LOGIT_CAP, F_ROTARY_FRACTION, F_HYPER_STREAMS, F_HYPER_RANK,
    F_DELTA_HEADS, F_DELTA_VALUE_HEADS, F_DELTA_KEY_WIDTH, F_DELTA_VALUE_WIDTH, F_DELTA_TAPS, F_DENSE_INDEX_LIMIT,
    F_NGRAM_EMBED, F_NGRAM_TAPS, F_NGRAM_DILATION,
    F_QSA_HEADS, F_QSA_KV_HEADS, F_QSA_DIM, F_QSA_GROUP, F_QSA_CONTEXT, F_INDEX_EPS, F_DELTA_UPDATES, F_MAX_FORGET,
    F_ACT_CLAMP, F_LATENT, F_ROUND_INPUTS, F_FIELDS
};
// keys: config names separated by '|' (the first present wins), a '.' descends into an object.
struct recipe_key { enum field field; const char *keys; double fallback; };

// Op flags: attention of a local (sliding) layer, three separate inputs, no RoPE, log scaling, value heads normed;
// sigmoid router scores; the partial write of a block attention residual; the sparse index's own LayerNorm'ed
// projections (attention_p); a delta rule's output gated before its norm; the squared clamped ReLU activation.
enum { OP_LOCAL = 1, OP_THREE = 2, OP_NO_ROPE = 4, OP_LOG_SCALE = 8, OP_VALUE_NORM = 16, OP_SIGMOID = 32,
       OP_PARTIAL = 64, OP_QK_NORM_OFFSET = 128, OP_PACKED_Q_GATE = 256, OP_FIXED_ROPE = 512, OP_SHARED_GATE = 1024,
       OP_QSA = 2048, OP_INDEX_LAYER_NORM = 4096, OP_GATE_FIRST = 8192, OP_RELU2 = 16384 };
// n: read queries, message index. Ops with one label share their bindings.
struct recipe_op { enum tech tech; const char *label; uint8_t in[3], out[3]; unsigned flags, n; };
enum { RECIPE_OPS = 24, RECIPE_BLOCKS = 4, RECIPE_TENSORS = 64 };
struct recipe_block { const char *name; struct recipe_op ops[RECIPE_OPS]; };

// A checkpoint name with up to two %d (layer, then expert) bound to an op's slot. layer_offset: the tensor's index
// minus the layer (attn_queries.N serves layer N + 1). loop_stride: a model-level tensor whose rows serve the loop's
// layers, row loop_stride x (layer - loop start) + loop_row.
struct recipe_tensor {
    const char *pattern, *label;
    enum slot slot;
    unsigned stride;                        // rows interleaved with others (gate/up pairs: 2), 0: plain
    int layer_offset;
    unsigned loop_stride, loop_row;
};
// A tensor of the draft head outside its layer (the fusion, its norms, its final merge).
struct recipe_draft_tensor { const char *pattern; enum draft_role role; };
// A quantizable matrix of each layer, in the widths JSON order.
struct recipe_matrix { const char *name, *label; enum slot slot; };

struct recipe {
    const char *model_type, *root;          // root: the config object holding the keys (NULL: the top level)
    struct recipe_key keys[48];
    // Layer kinds (0 or 1): kind_key's strings (kind_values[0], [1]); else listed in ids_key (kind 0, the others 1);
    // else every period-th layer (counting from 1) is kind 1; period 0: all kind 0.
    const char *kind_key, *kind_values[2], *ids_key, *ngram_layers_key;
    unsigned period;
    // Or a pattern: pattern_key's string, one character per layer index; pattern_join runs in the stored layer of the
    // character before it (its tensors under either index), and a stored layer's characters name its block
    // (pattern_blocks[b] for block b).
    const char *pattern_key, *pattern_blocks[RECIPE_BLOCKS];
    char pattern_join;
    int block_of[2][2];                     // [kind][in a loop pass after the first] -> blocks
    struct recipe_block blocks[RECIPE_BLOCKS];
    struct recipe_op prologue[2], epilogue[3];
    struct recipe_tensor tensors[RECIPE_TENSORS];
    // The draft head: its layer's tensors are the layer_prefix ones with draft_prefix in their place; draft_kinds_key
    // lists its layer kind (as kind_key does). NULL draft_prefix: none.
    const char *layer_prefix, *draft_prefix, *draft_kinds_key;
    struct recipe_draft_tensor draft_tensors[8];
    const char *ignored[8];                 // name prefixes no op binds (a vision tower)
    const char *external[8];                // named metadata, table parts or weights outside the bounded forward
    // Tensors stored with a bound one: its name with suffix in place of `of` (NULL: appended). scale: the bound tensor's
    // block scales (composition.h, enum source), else only accounted for.
    struct recipe_companion { const char *suffix, *of; bool scale; } companions[4];
    struct recipe_matrix matrices[18];
    unsigned matrix_blocks[18];            // allowed block indices for a matrix entry; zero means every block
    enum residual residual;
    enum checkpoint_layout checkpoint_layout;
};

// The rope_scaling type of the banded scaling (composition.h's ROPE_SCALED_BANDS), as transformers names it.
extern const char rope_banded[];
extern const struct recipe recipes[];
extern const unsigned recipe_count;

struct json;
const struct recipe *recipe_for_type(const char *type);
// Header verification for mixer-only projections. These recipes are separate from runnable model import.
const struct recipe *mixer_recipe(const struct json *config);
// The recipe of a params.json checkpoint (no config.json), after its configuration is checked against it.
const struct recipe *params_recipe(const struct json *params);
bool recipe_binds_tensor(const struct recipe *recipe, const char *name);
// The recipe of model->model_type applied to its config.json and tensors; fails naming the first tensor no op binds.
struct composition *compose(struct model *model, const struct recipe *recipe, const struct json *config, const char *path);
