// Hugging Face directory -> struct model: config.json, checkpoint, tensor roles and shape checks.
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/json.h"
#include "nvfp4.h"
#include "recipes.h"
#include "ple.h"
#include "safetensors.h"
#include "tokenizer.h"

static const char *const ROLE_NAMES[ROLE_COUNT] = {
    "embedding", "head", "final_norm", "attention_norm", "ffn_norm",
    "q", "k", "v", "o", "q_bias", "k_bias", "v_bias", "o_bias", "q_norm", "k_norm",
    "gate", "up", "down", "router", "expert_gate", "expert_up", "expert_down",
    "shared_gate", "shared_up", "shared_down", "shared_expert_gate",
};

const char *role_name(enum role role) { return ROLE_NAMES[role]; }

// Checkpoint names after "model.layers.N." (and after "experts.E." for per-expert tensors).
static const struct { const char *suffix; enum role role; } LAYER_NAMES[] = {
    {"input_layernorm.weight", ROLE_ATTENTION_NORM},
    {"post_attention_layernorm.weight", ROLE_FFN_NORM},
    {"self_attn.q_proj.weight", ROLE_Q}, {"self_attn.k_proj.weight", ROLE_K},
    {"self_attn.v_proj.weight", ROLE_V}, {"self_attn.o_proj.weight", ROLE_O},
    {"self_attn.q_proj.bias", ROLE_Q_BIAS}, {"self_attn.k_proj.bias", ROLE_K_BIAS},
    {"self_attn.v_proj.bias", ROLE_V_BIAS}, {"self_attn.o_proj.bias", ROLE_O_BIAS},
    {"self_attn.q_norm.weight", ROLE_Q_NORM}, {"self_attn.k_norm.weight", ROLE_K_NORM},
    {"mlp.gate_proj.weight", ROLE_GATE}, {"mlp.up_proj.weight", ROLE_UP}, {"mlp.down_proj.weight", ROLE_DOWN},
    {"mlp.gate.weight", ROLE_ROUTER}, {"block_sparse_moe.gate.weight", ROLE_ROUTER},
    {"mlp.shared_expert.gate_proj.weight", ROLE_SHARED_GATE}, {"mlp.shared_expert.up_proj.weight", ROLE_SHARED_UP},
    {"mlp.shared_expert.down_proj.weight", ROLE_SHARED_DOWN},
    {"mlp.shared_expert_gate.weight", ROLE_SHARED_EXPERT_GATE},
};
static const struct { const char *prefix, *suffix; enum role role; } EXPERT_NAMES[] = {
    {"mlp.experts.", "gate_proj.weight", ROLE_EXPERT_GATE}, {"mlp.experts.", "up_proj.weight", ROLE_EXPERT_UP},
    {"mlp.experts.", "down_proj.weight", ROLE_EXPERT_DOWN},
    {"block_sparse_moe.experts.", "w1.weight", ROLE_EXPERT_GATE}, {"block_sparse_moe.experts.", "w3.weight", ROLE_EXPERT_UP},
    {"block_sparse_moe.experts.", "w2.weight", ROLE_EXPERT_DOWN},
};

static struct tagged tag(const struct tensor *t)
{
    struct tagged out = {t, ROLE_COUNT, -1, -1};
    if (!strcmp(t->name, "model.embed_tokens.weight")) out.role = ROLE_EMBEDDING;
    else if (!strcmp(t->name, "lm_head.weight")) out.role = ROLE_HEAD;
    else if (!strcmp(t->name, "model.norm.weight")) out.role = ROLE_FINAL_NORM;
    int layer, used = 0;
    if (out.role != ROLE_COUNT || sscanf(t->name, "model.layers.%d.%n", &layer, &used) != 1 || !used) return out;
    const char *rest = t->name + used;
    out.layer = layer;
    for (size_t i = 0; i < sizeof(LAYER_NAMES) / sizeof(*LAYER_NAMES); ++i)
        if (!strcmp(rest, LAYER_NAMES[i].suffix)) out.role = LAYER_NAMES[i].role;
    for (size_t i = 0; i < sizeof(EXPERT_NAMES) / sizeof(*EXPERT_NAMES); ++i) {
        size_t length = strlen(EXPERT_NAMES[i].prefix);
        int expert, after = 0;
        if (strncmp(rest, EXPERT_NAMES[i].prefix, length) || sscanf(rest + length, "%d.%n", &expert, &after) != 1 || !after)
            continue;
        if (!strcmp(rest + length + after, EXPERT_NAMES[i].suffix)) out.role = EXPERT_NAMES[i].role, out.expert = expert;
    }
    return out;
}

double model_rope_frequency(const struct model *m, unsigned i)
{
    const double base = pow(m->rope_theta, -2.0 * i / m->head_dim);
    if (m->rope_type == ROPE_LINEAR) return base / m->rope_factor;
    if (m->rope_type != ROPE_LLAMA3) return base;
    // Llama 3: long wavelengths slowed by the factor, short ones kept, a smooth blend between.
    const double wavelength = 2 * M_PI / base, low = m->rope_original / m->rope_low, high = m->rope_original / m->rope_high;
    if (wavelength < high) return base;
    if (wavelength > low) return base / m->rope_factor;
    const double smooth = (m->rope_original / wavelength - m->rope_low) / (m->rope_high - m->rope_low);
    return (1 - smooth) * base / m->rope_factor + smooth * base;
}

// A linear scan per lookup. Validation took about 0.3 s at 18,000 tensors on a large MoE.
const struct tensor *model_find(const struct model *model, enum role role, int layer, int expert)
{
    for (size_t i = 0; i < model->tensor_count; ++i) {
        const struct tagged *t = model->tagged + i;
        if (t->role == role && t->layer == layer && t->expert == expert) return t->tensor;
    }
    return NULL;
}

static unsigned config_count(const struct json *config, const char *key, unsigned fallback)
{
    double value = json_number(config, key, fallback);
    check(value >= 0 && value <= 1e9 && value == (unsigned)value, "config.json: bad %s", key);
    return (unsigned)value;
}

static void stop_ids_from(struct model *m, const struct json *object)
{
    const struct json *eos = object ? json_get(object, "eos_token_id") : NULL;
    if (!eos || eos->type == JSON_NULL) return;
    const struct json *items = eos->type == JSON_ARRAY ? eos->items : eos;
    const size_t count = eos->type == JSON_ARRAY ? eos->count : 1;
    for (size_t i = 0; i < count && m->stop_count < sizeof(m->stop_ids) / sizeof(*m->stop_ids); ++i) {
        check(items[i].type == JSON_NUMBER && items[i].number >= 0, "eos_token_id: not a token id");
        m->stop_ids[m->stop_count++] = (unsigned)items[i].number;
    }
}

void model_stop_ids(struct model *m, const struct json *config, const struct json *generation)
{
    stop_ids_from(m, generation);
    if (!m->stop_count) stop_ids_from(m, config);
    if (!m->stop_count && m->roles_absent) stop_ids_from(m, json_get(config, "text_config"));
}

// A byte-rank tokenizer (tekken.json) ends a sequence at its control token "</s>" when the configuration names no
// end-of-sequence token (a params.json checkpoint).
static void byte_rank_stop_id(struct model *m)
{
    char *path = path_join(m->directory, "tekken.json");
    if (file_exists(path)) {
        char *text = read_text(path, NULL);
        const char *error = NULL;
        struct json *root = json_parse(text, &error);
        check(root, "%s: %s", path, error);
        free(text);
        const struct json *special = json_get(root, "special_tokens");
        for (size_t i = 0; special && special->type == JSON_ARRAY && i < special->count && !m->stop_count; ++i)
            if (!strcmp(json_string(special->items + i, "token_str", ""), "</s>")) {
                double rank = json_number(special->items + i, "rank", -1);
                check(rank >= 0 && rank <= UINT_MAX && rank == floor(rank), "%s: invalid </s> rank", path);
                m->stop_ids[m->stop_count++] = (unsigned)rank;
            }
        json_free(root);
    }
    free(path);
}

static void read_stop_ids(struct model *m, const struct json *config)
{
    char *path = path_join(m->directory, "generation_config.json");
    struct json *generation = NULL;
    if (file_exists(path)) {
        char *text = read_text(path, NULL);
        const char *error = NULL;
        generation = json_parse(text, &error);
        check(generation, "%s: %s", path, error);
        free(text);
    }
    free(path);
    model_stop_ids(m, config, generation);
    if (!m->stop_count) byte_rank_stop_id(m);
    json_free(generation);
}

static void read_config(struct model *m, const struct recipe *recipe, const struct json *config, const char *path)
{
    const char *type = recipe->model_type;
    m->model_type = checked_strdup(type);
    const bool nested = !json_get(config, "hidden_size");  // a text_config, or a params.json
    check(nested == (recipe->checkpoint_layout != CHECKPOINT_ROLE_TAGGED),
          "%s: configuration dimensions disagree with the declared checkpoint layout", path);
    if (recipe->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        const struct json *architectures = json_get(config, "architectures");
        m->architecture = checked_strdup(architectures && architectures->type == JSON_ARRAY && architectures->count
                                         && architectures->items[0].type == JSON_STRING ? architectures->items[0].string : type);
        m->roles_absent = true;
        read_stop_ids(m, config);
        return;
    }
    if (nested) {
        text_config(m, config);
        read_stop_ids(m, config);
        return;
    }
    const struct json *architectures = json_get(config, "architectures");
    m->architecture = checked_strdup(architectures && architectures->type == JSON_ARRAY && architectures->count
                                     && architectures->items[0].type == JSON_STRING ? architectures->items[0].string : type);

    m->layers = config_count(config, "num_hidden_layers", 0);
    m->width = config_count(config, "hidden_size", 0);
    m->hidden = config_count(config, "intermediate_size", 0);
    m->heads = config_count(config, "num_attention_heads", 0);
    m->kv_heads = config_count(config, "num_key_value_heads", m->heads);
    m->vocab = config_count(config, "vocab_size", 0);
    m->context = config_count(config, "max_position_embeddings", 0);
    check(m->layers && m->width && m->heads && m->kv_heads && m->vocab && m->heads % m->kv_heads == 0,
          "%s: missing or inconsistent dimensions", path);
    m->head_dim = config_count(config, "head_dim", m->width / m->heads);
    m->norm_eps = (float)json_number(config, "rms_norm_eps", 1e-6);
    m->rope_theta = (float)json_number(config, "rope_theta", 10000);
    m->tied_embeddings = json_bool(config, "tie_word_embeddings", false);
    const struct json *scaling = rope_scaling(config);
    if (scaling) {
        const char *rope = json_string(scaling, "rope_type", json_string(scaling, "type", "default"));
        m->rope_factor = json_number(scaling, "factor", 1);
        // YaRN is dynamic (compose.c, attention_p's yarn fields): plain RoPE below its original context.
        if (!strcmp(rope, "yarn")) m->rope_factor = 1;
        else if (!strcmp(rope, "linear")) m->rope_type = ROPE_LINEAR;
        else if (!strcmp(rope, "llama3")) {
            m->rope_type = ROPE_LLAMA3;
            m->rope_low = json_number(scaling, "low_freq_factor", 1);
            m->rope_high = json_number(scaling, "high_freq_factor", 4);
            m->rope_original = json_number(scaling, "original_max_position_embeddings", 8192);
            check(m->rope_high > m->rope_low, "%s: llama3 rope_scaling needs high_freq_factor > low_freq_factor", path);
        } else check(!strcmp(rope, "default"), "%s: unsupported rope_scaling type %s", path, rope);
        check(m->rope_factor > 0, "%s: invalid rope_scaling factor", path);
    }
    m->sliding_window = json_bool(config, "use_sliding_window", false);
    const char *activation = json_string(config, "hidden_act", json_string(config, "hidden_activation", "silu"));
    check(!strcmp(activation, "silu"), "%s: unsupported activation %s", path, activation);
    m->experts = config_count(config, "num_experts", config_count(config, "num_local_experts", 0));
    m->experts_per_token = config_count(config, "num_experts_per_tok", 0);
    m->expert_hidden = config_count(config, "moe_intermediate_size", m->hidden);
    m->shared_expert_hidden = config_count(config, "shared_expert_intermediate_size", 0);
    read_stop_ids(m, config);
}

// Expected shape of a role, as rows x columns (columns 0: a vector of rows entries).
static void expected_shape(const struct model *m, enum role role, uint64_t *rows, uint64_t *columns)
{
    const uint64_t q = (uint64_t)m->heads * m->head_dim, kv = (uint64_t)m->kv_heads * m->head_dim;
    *columns = m->width;
    switch (role) {
    case ROLE_EMBEDDING: case ROLE_HEAD: *rows = m->vocab; break;
    case ROLE_FINAL_NORM: case ROLE_ATTENTION_NORM: case ROLE_FFN_NORM: *rows = m->width, *columns = 0; break;
    case ROLE_Q: *rows = q; break;
    case ROLE_K: case ROLE_V: *rows = kv; break;
    case ROLE_O: *rows = m->width, *columns = q; break;
    case ROLE_Q_BIAS: *rows = q, *columns = 0; break;
    case ROLE_K_BIAS: case ROLE_V_BIAS: *rows = kv, *columns = 0; break;
    case ROLE_O_BIAS: *rows = m->width, *columns = 0; break;
    case ROLE_Q_NORM: case ROLE_K_NORM: *rows = m->head_dim, *columns = 0; break;
    case ROLE_GATE: case ROLE_UP: *rows = m->hidden; break;
    case ROLE_DOWN: *rows = m->width, *columns = m->hidden; break;
    case ROLE_ROUTER: *rows = m->experts; break;
    case ROLE_EXPERT_GATE: case ROLE_EXPERT_UP: *rows = m->expert_hidden; break;
    case ROLE_EXPERT_DOWN: *rows = m->width, *columns = m->expert_hidden; break;
    case ROLE_SHARED_GATE: case ROLE_SHARED_UP: *rows = m->shared_expert_hidden; break;
    case ROLE_SHARED_DOWN: *rows = m->width, *columns = m->shared_expert_hidden; break;
    case ROLE_SHARED_EXPERT_GATE: *rows = 1; break;
    case ROLE_COUNT: *rows = 0; break;
    }
}

static void validate(const struct model *m)
{
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const struct tagged *t = m->tagged + i;
        const struct tensor *x = t->tensor;
        check(t->role != ROLE_COUNT, "tensor %s: unknown role for model_type %s", x->name, m->model_type);
        check(t->layer < (int)m->layers && (t->expert < 0 || t->expert < (int)m->experts),
              "tensor %s: layer or expert out of range", x->name);
        check(model_find(m, t->role, t->layer, t->expert) == x, "tensor %s: duplicate role", x->name);
        uint64_t rows, columns;
        expected_shape(m, t->role, &rows, &columns);
        bool ok = columns ? x->rank == 2 && x->shape[0] == rows && x->shape[1] == columns
                          : x->rank == 1 && x->shape[0] == rows;
        check(ok, "tensor %s: shape does not match config.json (expected %llu x %llu)", x->name,
              (unsigned long long)rows, (unsigned long long)columns);
    }
    check(model_find(m, ROLE_EMBEDDING, -1, -1) && model_find(m, ROLE_FINAL_NORM, -1, -1),
          "checkpoint lacks the embedding or the final norm");
    check(m->tied_embeddings || model_find(m, ROLE_HEAD, -1, -1), "untied model without lm_head.weight");
    static const enum role ATTENTION[] = {ROLE_ATTENTION_NORM, ROLE_FFN_NORM, ROLE_Q, ROLE_K, ROLE_V, ROLE_O};
    for (int layer = 0; layer < (int)m->layers; ++layer) {
        for (size_t r = 0; r < sizeof(ATTENTION) / sizeof(*ATTENTION); ++r)
            check(model_find(m, ATTENTION[r], layer, -1), "layer %d: no %s", layer, role_name(ATTENTION[r]));
        bool dense = model_find(m, ROLE_GATE, layer, -1) && model_find(m, ROLE_UP, layer, -1)
                     && model_find(m, ROLE_DOWN, layer, -1);
        bool sparse = m->experts && model_find(m, ROLE_ROUTER, layer, -1);
        for (int e = 0; sparse && e < (int)m->experts; ++e)
            sparse = model_find(m, ROLE_EXPERT_GATE, layer, e) && model_find(m, ROLE_EXPERT_UP, layer, e)
                     && model_find(m, ROLE_EXPERT_DOWN, layer, e);
        check(dense != sparse, "layer %d: needs either gate/up/down or a router with all %u experts", layer, m->experts);
    }
}

static void bound_model_fields(struct model *m)
{
    const struct composition *c = m->composition;
    m->layers = c->layers, m->width = c->width, m->vocab = c->vocab, m->context = c->context, m->tied_embeddings = c->tied;
    for (unsigned b = 0; b < c->block_count; ++b)
        for (unsigned j = 0; j < c->blocks[b].count; ++j) {
            const struct op *o = c->blocks[b].ops + j;
            if (o->tech == TECH_ATTENTION) {
                const struct attention_p *a = &o->p.attention;
                m->heads = a->heads, m->kv_heads = a->kv_heads, m->head_dim = a->head_dim;
                m->norm_eps = a->eps, m->rope_theta = (float)a->theta;
            }
            if (o->tech == TECH_MOE) {
                const struct moe_p *a = &o->p.moe;
                m->experts = a->experts, m->experts_per_token = a->top_k, m->hidden = m->expert_hidden = a->hidden;
                m->shared_expert_hidden = a->shared_hidden;
                m->expert_width = a->latent ? a->latent : m->width;
                m->expert_matrices = a->activation == ACT_SWIGLU ? 3 : 2;
            }
        }
}

void model_bind_layout(struct model *model, const struct recipe *recipe, const struct json *config, const char *path)
{
    model->composition = compose(model, recipe, config, path);
    if (recipe->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) bound_model_fields(model);
}

char *model_config_path(const char *directory)
{
    char *path = path_join(directory, "config.json");
    if (!file_exists(path)) free(path), path = path_join(directory, "params.json");  // a Mistral-native checkpoint
    return path;
}

void model_open(struct model *model, const char *directory)
{
    memset(model, 0, sizeof(*model));
    model->directory = checked_strdup(directory);
    char *path = model_config_path(directory);
    const bool params = !strcmp(path + strlen(path) - strlen("params.json"), "params.json");
    char *text = read_text(path, NULL);
    const char *error = NULL;
    struct json *config = json_parse(text, &error);
    check(config && config->type == JSON_OBJECT, "%s: %s", path, error ? error : "not an object");
    const struct recipe *recipe = params ? params_recipe(config) : mixer_recipe(config);
    if (!recipe) recipe = recipe_for_type(json_string(config, "model_type", ""));
    read_config(model, recipe, config, path);
    model->tokenizer_source = tokenizer_source_load(directory);
    read_checkpoint(model);
    model->tagged = checked_malloc(model->tensor_count * sizeof(*model->tagged));
    for (size_t i = 0; i < model->tensor_count; ++i) model->tagged[i] = tag(model->tensors + i);
    if (!model->roles_absent) validate(model);  // a nested config has no role tags: its composition is the check
    model_bind_layout(model, recipe, config, path);
    if (recipe->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        const struct composition *c = model->composition;
        for (unsigned l = 0; c->ngram_layer && l < c->layers; ++l)
            if (c->ngram_layer[l]) {
                model->ple = checked_malloc(sizeof(*model->ple));
                read_ple_checkpoint_metadata(directory, config, model->ple, NULL, NULL);
                break;
            }
    }
    json_free(config);
    free(text);
    free(path);
}

void model_drop_range(const struct model *model, const uint8_t *start, size_t bytes)
{
    for (size_t i = 0; i < model->file_count; ++i) {
        const struct mapped file = model->files[i];
        const size_t offset = (uintptr_t)start - (uintptr_t)file.data;
        if (offset >= file.size || bytes > file.size - offset) continue;
        drop_range(file, offset, bytes);
        return;
    }
}

void model_drop_pages(const struct model *model)
{
    for (size_t i = 0; i < model->file_count; ++i) drop_pages(model->files[i]);
}

void model_close(struct model *model)
{
    composition_free(model->composition);
    for (size_t i = 0; i < model->tensor_count; ++i) free(model->tensors[i].name);
    for (size_t i = 0; i < model->file_count; ++i) unmap_file(model->files[i]);
    free(model->tensors);
    free(model->tagged);
    free(model->files);
    free(model->directory);
    free(model->model_type);
    free(model->architecture);
    tokenizer_source_free(model->tokenizer_source);
    if (model->ple) {
        ple_manifest_free(model->ple);
        free(model->ple);
    }
    memset(model, 0, sizeof(*model));
}
