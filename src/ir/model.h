// The model as the compiler sees it: architecture constants from config.json and every weight tensor tagged with
// its role. Later stages read only this, never the checkpoint's own names.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../common/util.h"
#include "composition.h"

enum dtype { DTYPE_F32, DTYPE_F16, DTYPE_BF16, DTYPE_F64, DTYPE_I8, DTYPE_U8, DTYPE_I16, DTYPE_I32, DTYPE_I64, DTYPE_BOOL,
            DTYPE_F8_E4M3 };  // F8_E4M3: Inkling's experts (src/frontend/nvfp4.c)
size_t dtype_bytes(enum dtype type);
const char *dtype_name(enum dtype type);

enum { MAX_RANK = 5 };

struct tensor {
    char *name;
    enum dtype dtype;
    unsigned rank;
    uint64_t shape[MAX_RANK];
    const uint8_t *data;  // inside a mapped checkpoint file
    uint64_t bytes;
};

// Roles of the dense decoder (Llama, Qwen2/3, Mistral) and of the MoE blocks (Qwen-MoE, Mixtral).
enum role {
    ROLE_EMBEDDING, ROLE_HEAD, ROLE_FINAL_NORM,                        // model level
    ROLE_ATTENTION_NORM, ROLE_FFN_NORM,                                 // per layer
    ROLE_Q, ROLE_K, ROLE_V, ROLE_O, ROLE_Q_BIAS, ROLE_K_BIAS, ROLE_V_BIAS, ROLE_O_BIAS, ROLE_Q_NORM, ROLE_K_NORM,
    ROLE_GATE, ROLE_UP, ROLE_DOWN,
    ROLE_ROUTER, ROLE_EXPERT_GATE, ROLE_EXPERT_UP, ROLE_EXPERT_DOWN,    // MoE: one tensor per expert
    ROLE_SHARED_GATE, ROLE_SHARED_UP, ROLE_SHARED_DOWN, ROLE_SHARED_EXPERT_GATE,
    ROLE_COUNT
};
const char *role_name(enum role role);

struct tagged {
    const struct tensor *tensor;
    enum role role;
    int layer;   // -1 for model-level tensors
    int expert;  // -1 unless ROLE_EXPERT_*
};

struct tokenizer_source;

struct model {
    char *directory, *model_type, *architecture;
    bool roles_absent;  // a config nested in text_config (nvfp4.c): no role tags, the composition binds by name
    unsigned layers, width, hidden, heads, kv_heads, head_dim, vocab, context;
    unsigned experts, experts_per_token, expert_hidden, shared_expert_hidden;  // 0 for dense models
    // The routed experts' input and output width (a latent MoE's latent) and their matrices: 3 (gate, up, down) or 2
    // (up, down); 0: width and 3 (model_expert_width, model_expert_matrices).
    unsigned expert_width, expert_matrices;
    bool norm_topk_prob;                // MoE: the top-k router weights renormalized to sum 1 (always for Mixtral)
    float norm_eps, rope_theta;
    bool tied_embeddings;
    // RoPE scaling from config.json "rope_scaling": none, "linear" (factor) or "llama3" (factor, low_freq_factor,
    // high_freq_factor, original_max_position_embeddings); "yarn" is plain here, its dynamic scales are in the
    // composition (attention_p). Other types fail in the frontend.
    enum rope_type { ROPE_DEFAULT, ROPE_LINEAR, ROPE_LLAMA3 } rope_type;
    double rope_factor, rope_low, rope_high, rope_original;
    bool sliding_window;                // config asks for sliding-window attention
    unsigned stop_ids[8], stop_count;   // end-of-sequence tokens: generation_config.json, else config.json

    struct tensor *tensors;
    size_t tensor_count;
    struct tagged *tagged;  // tensor_count entries, same order
    struct mapped *files;
    size_t file_count;
    struct composition *composition;  // the model as technologies (composition.h), built by model_open
    struct tokenizer_source *tokenizer_source;  // immutable local codec selection, or NULL for legacy root assets
    struct ple_manifest *ple;                 // checked n-gram table and I64 extents, when enabled
};

static inline unsigned model_expert_width(const struct model *m) { return m->expert_width ? m->expert_width : m->width; }
static inline unsigned model_expert_matrices(const struct model *m) { return m->expert_matrices ? m->expert_matrices : 3; }

// Reads config.json and the safetensors checkpoint (single file or sharded index) of a Hugging Face directory,
// tags every tensor and checks shapes against the config. Fails with a message on anything unsupported.
void model_open(struct model *model, const char *directory);
// The configuration model_open reads: config.json, or params.json without it (malloc'd); caches key on its hash.
char *model_config_path(const char *directory);
struct recipe;
struct json;
// Finalize a model's graph from its tensor descriptors. Bound text can use metadata-only descriptors.
void model_bind_layout(struct model *model, const struct recipe *recipe, const struct json *config, const char *path);
void model_stop_ids(struct model *model, const struct json *config, const struct json *generation);
void model_close(struct model *model);
// After the weights were copied (reference_open): the checkpoint's pages stop counting against this process.
void model_drop_pages(const struct model *model);
void model_drop_range(const struct model *model, const uint8_t *start, size_t bytes);

// The tensor with this role, layer and expert (-1 where it does not apply), or NULL.
const struct tensor *model_find(const struct model *model, enum role role, int layer, int expert);
uint64_t tensor_elements(const struct tensor *tensor);
// The rotary angle per position of dimension pair i (i < head_dim / 2), scaling included, as transformers computes it.
double model_rope_frequency(const struct model *model, unsigned pair);
