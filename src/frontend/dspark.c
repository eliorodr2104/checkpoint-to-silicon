#include "dspark.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/json.h"
#include "safetensors.h"

static unsigned integer(double value, const char *name)
{
    check(value >= 0 && value <= 1e9 && value == (unsigned)value, "DSpark config: invalid %s", name);
    return (unsigned)value;
}

static unsigned dimension(const struct json *config, const char *name)
{
    const unsigned value = integer(json_number(config, name, -1), name);
    check(value != 0, "DSpark config: %s must be positive", name);
    return value;
}

static float positive(const struct json *config, const char *name)
{
    const float value = (float)json_number(config, name, 0);
    check(isfinite(value) && value > 0, "DSpark config: invalid %s", name);
    return value;
}

static unsigned array_id(const struct json *array, size_t i, const char *name)
{
    const struct json *value = array->items + i;
    check(value->type == JSON_NUMBER, "DSpark config: %s must contain integers", name);
    return integer(value->number, name);
}

bool dspark_config_open(struct dspark_checkpoint *d, const char *directory)
{
    memset(d, 0, sizeof(*d));
    char *path = path_join(directory, "config.json"), *text = read_text(path, NULL);
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root && root->type == JSON_OBJECT, "%s: %s", path, error ? error : "expected an object");
    const struct json *target = json_get(root, "text_config"), *mtp = json_get(root, "mtp_config");
    if (!mtp || strcmp(json_string(mtp, "markov_head_type", ""), "rnn_hidden")) {
        json_free(root), free(text), free(path);
        return false;
    }
    const struct json *loop = json_get(target, "loop_config");
    check(target && loop && !json_bool(loop, "is_varloop", false), "DSpark config: expected a fixed-loop target");
    check(!strcmp(json_string(mtp, "torch_dtype", ""), "bfloat16") && !json_bool(mtp, "q_bias", false) &&
              !json_bool(mtp, "o_bias", false), "DSpark config: expected an unbiased BF16 rnn_hidden drafter");
    d->width = dimension(mtp, "hidden_size"), d->layers = dimension(mtp, "num_hidden_layers");
    d->heads = dimension(mtp, "num_attention_heads"), d->kv_heads = dimension(mtp, "num_key_value_heads");
    d->head_dim = dimension(mtp, "head_dim"), d->hidden = dimension(mtp, "intermediate_size");
    d->context = dimension(mtp, "max_position_embeddings"), d->block = dimension(mtp, "block_size");
    d->rank = dimension(mtp, "markov_rank");
    d->vocab = dimension(target, "unpadded_vocab_size"), d->padded_vocab = dimension(target, "vocab_size");
    d->eps = positive(mtp, "rms_norm_eps"), d->theta = positive(mtp, "rope_theta"), d->cap = positive(target, "final_logit_softcapping");
    check(d->width == dimension(target, "hidden_size") && d->vocab <= d->padded_vocab && d->heads % d->kv_heads == 0 &&
              !(d->head_dim % 2) && d->block >= 2 && d->block <= d->context, "DSpark config: incompatible target or attention dimensions");
    const unsigned layers = dimension(target, "num_hidden_layers"), passes = dimension(loop, "num_passes");
    const unsigned start = integer(json_number(loop, "core_start", -1), "core_start"), end = dimension(loop, "core_end");
    check(start < end && end <= layers, "DSpark config: invalid loop bounds");
    const uint64_t visits = layers + (uint64_t)(passes - 1) * (end - start);
    const struct json *taps = json_get(mtp, "target_layer_ids"), *local = json_get(mtp, "local_layer_ids");
    check(taps && taps->type == JSON_ARRAY && taps->count && taps->count <= visits + 1 && taps->count <= UINT32_MAX,
          "DSpark config: invalid target_layer_ids");
    check(local && local->type == JSON_ARRAY && local->count <= d->layers, "DSpark config: invalid local_layer_ids");
    d->taps = (unsigned)taps->count;
    d->visit = checked_malloc(taps->count * sizeof(*d->visit));
    for (size_t i = 0; i < taps->count; ++i) {
        const unsigned id = array_id(taps, i, "target_layer_ids");
        check(id <= visits && (!i || d->visit[i - 1] < id), "DSpark config: invalid target visit %u", id);
        d->visit[i] = id;
    }
    check(d->visit[d->taps - 1] == visits, "DSpark config: target_layer_ids must include the final normalized stream");
    d->layer = calloc(d->layers, sizeof(*d->layer));
    check(d->layer, "DSpark: cannot allocate layer metadata");
    const unsigned window = local->count ? dimension(mtp, "sliding_window_size") : 0;
    for (size_t i = 0; i < local->count; ++i) {
        const unsigned id = array_id(local, i, "local_layer_ids");
        check(id < d->layers && !d->layer[id].context_window, "DSpark config: invalid or repeated local layer %u", id);
        d->layer[id].context_window = window;
    }
    json_free(root), free(text), free(path);
    return true;
}

struct dspark_binding { const char *name; uint64_t rows, cols; const uint16_t **into; };

static const struct tensor *tensor_at(const struct model *m, const char *name)
{
    for (size_t i = 0; i < m->tensor_count; ++i)
        if (!strcmp(m->tensors[i].name, name)) return m->tensors + i;
    return NULL;
}

bool dspark_packable(const char *name)
{
    const char *const ends[] = {"proj.weight", "proj_ctx.weight", "markov_w1.weight"};
    const size_t n = strlen(name);
    for (size_t i = 0; i < sizeof(ends) / sizeof(*ends); ++i)
        if (n >= strlen(ends[i]) && !strcmp(name + n - strlen(ends[i]), ends[i])) return true;
    return false;
}

static void bind(const struct model *storage, const char *name, const struct dspark_binding *b, bool packed)
{
    if (packed && dspark_packable(name)) {
        char stored[112];
        snprintf(stored, sizeof(stored), "%s" DSPARK_PACKED, name);
        const struct tensor *t = tensor_at(storage, stored);
        check(t && t->dtype == DTYPE_U8 && t->rank == 2 && t->shape[0] == b->rows && b->cols % DSPARK_GROUP == 0 &&
                  t->shape[1] == b->cols / DSPARK_GROUP * DSPARK_GROUP_BYTES, "DSpark tensor %s: missing or wrong packed shape", stored);
        *b->into = (const uint16_t *)t->data;
        return;
    }
    const struct tensor *t = tensor_at(storage, name);
    check(t && t->dtype == DTYPE_BF16 && t->rank == (b->cols ? 2u : 1u) && t->shape[0] == b->rows &&
              (!b->cols || t->shape[1] == b->cols), "DSpark tensor %s: missing or wrong BF16 shape", name);
    *b->into = (const uint16_t *)t->data;
}

static void validate_layout(const struct model *storage)
{
    const struct mapped file = storage->files[0];
    uint64_t header;
    memcpy(&header, file.data, sizeof(header));  // Safetensors and the arm64 target are little endian.
    const size_t payload = file.size - 8 - (size_t)header;
    size_t bytes = 0;
    for (size_t i = 0; i < storage->tensor_count; ++i) {
        const struct tensor *a = storage->tensors + i;
        check(!((uintptr_t)a->data % sizeof(uint16_t)), "DSpark tensor %s: unaligned data", a->name);
        check(a->bytes <= payload - bytes, "DSpark: overlapping tensors or invalid payload size");
        bytes += (size_t)a->bytes;
        for (size_t j = 0; j < i; ++j) {
            const struct tensor *b = storage->tensors + j;
            check(strcmp(a->name, b->name), "DSpark: duplicate tensor %s", a->name);
            check(a->data + a->bytes <= b->data || b->data + b->bytes <= a->data, "DSpark tensor %s overlaps %s", a->name, b->name);
        }
    }
    check(bytes == payload, "DSpark: sidecar payload has unclaimed bytes");
}

void dspark_checkpoint_open(struct dspark_checkpoint *d, const char *directory, const char *sidecar)
{
    check(dspark_config_open(d, directory), "DSpark config: missing rnn_hidden mtp_config");
    char *default_path = sidecar ? NULL : path_join(directory, "mtp.safetensors");
    d->storage = calloc(1, sizeof(*d->storage));
    check(d->storage, "DSpark: cannot allocate sidecar metadata");
    read_safetensors_file(d->storage, sidecar ? sidecar : default_path);
    free(default_path);
    d->sidecar_bytes = d->storage->files[0].size;
    validate_layout(d->storage);
    const uint64_t W = d->width, F = d->hidden, H = d->head_dim, Q = d->heads * H, KV = d->kv_heads * H, R = d->rank;
    const struct dspark_binding global[] = {
        {"fuse_weight", (uint64_t)d->layers + 1, d->taps, &d->fuse}, {"mask_embed", W, 0, &d->mask}, {"norm.weight", W, 0, &d->norm},
        {"markov_head.dflare_norm.weight", W, 0, &d->markov_norm}, {"markov_head.markov_w1.weight", d->padded_vocab, R, &d->previous},
        {"markov_head.rnn_proj.weight", 3 * R, 2 * (W + R), &d->projection}, {"markov_head.rnn_proj.bias", 3 * R, 0, &d->projection_bias},
        {"markov_head.hidden_out.weight", W, R, &d->hidden_out}, {"markov_head.hidden_out.bias", W, 0, &d->hidden_out_bias},
    };
    d->packed = tensor_at(d->storage, "markov_head.rnn_proj.weight" DSPARK_PACKED) != NULL;
    size_t expected = sizeof(global) / sizeof(*global);
    for (size_t i = 0; i < expected; ++i) bind(d->storage, global[i].name, global + i, d->packed);
    for (unsigned l = 0; l < d->layers; ++l) {
        struct dspark_layer *layer = d->layer + l;
        layer->fuse = d->fuse + (size_t)l * d->taps;
        const struct dspark_binding weights[] = {
            {"dflare_norm.weight", W, 0, &layer->dflare_norm}, {"input_layernorm.weight", W, 0, &layer->input_norm},
            {"post_attention_layernorm.weight", W, 0, &layer->post_norm}, {"self_attn.q_norm.weight", H, 0, &layer->q_norm},
            {"self_attn.k_norm.weight", H, 0, &layer->k_norm}, {"self_attn.k_norm_ctx.weight", H, 0, &layer->k_ctx_norm},
            {"self_attn.q_proj.weight", Q, W, &layer->q}, {"self_attn.k_proj.weight", KV, W, &layer->k},
            {"self_attn.v_proj.weight", KV, W, &layer->v}, {"self_attn.o_proj.weight", W, Q, &layer->o},
            {"self_attn.k_proj_ctx.weight", KV, W, &layer->k_ctx}, {"self_attn.v_proj_ctx.weight", KV, W, &layer->v_ctx},
            {"mlp.gate_proj.weight", F, W, &layer->gate}, {"mlp.up_proj.weight", F, W, &layer->up}, {"mlp.down_proj.weight", W, F, &layer->down},
        };
        const size_t count = sizeof(weights) / sizeof(*weights);
        expected += count;
        for (size_t i = 0; i < count; ++i) {
            char name[96];
            snprintf(name, sizeof(name), "layers.%u.%s", l, weights[i].name);
            bind(d->storage, name, weights + i, d->packed);
        }
    }
    check(d->storage->tensor_count == expected, "DSpark: expected %zu tensors, got %zu", expected, d->storage->tensor_count);
}

const uint16_t *dspark_checkpoint_head(struct dspark_checkpoint *d, const char *directory, const char *name)
{
    check(!d->head_storage, "DSpark: target readout already mapped");
    char *path = path_join(directory, "model.safetensors");
    if (!file_exists(path)) {
        free(path);
        char *index = path_join(directory, "model.safetensors.index.json"), *text = read_text(index, NULL);
        const char *error = NULL;
        struct json *root = json_parse(text, &error);
        check(root && root->type == JSON_OBJECT, "DSpark: %s: %s", index, error ? error : "expected an object");
        const char *shard = json_string(json_get(root, "weight_map"), name, NULL);
        check(shard && *shard && !strchr(shard, '/') && strcmp(shard, ".") && strcmp(shard, ".."),
              "DSpark: missing target readout shard for %s", name);
        path = path_join(directory, shard);
        json_free(root), free(text), free(index);
    }
    d->head_storage = calloc(1, sizeof(*d->head_storage));
    check(d->head_storage, "DSpark: cannot allocate target readout metadata");
    read_safetensors_file(d->head_storage, path);
    free(path);
    const struct tensor *t = tensor_at(d->head_storage, name);
    check(t && t->dtype == DTYPE_BF16 && t->rank == 2 && t->shape[0] == d->padded_vocab && t->shape[1] == d->width
              && !((uintptr_t)t->data % sizeof(uint16_t)), "DSpark: invalid original BF16 target readout %s", name);
    d->head_bytes = (size_t)d->vocab * d->width * sizeof(uint16_t);
    return (const uint16_t *)t->data;
}

static void storage_close(struct model *storage)
{
    if (!storage) return;
    for (size_t i = 0; i < storage->tensor_count; ++i) free(storage->tensors[i].name);
    for (size_t i = 0; i < storage->file_count; ++i) unmap_file(storage->files[i]);
    free(storage->tensors), free(storage->files), free(storage);
}

void dspark_checkpoint_close(struct dspark_checkpoint *d)
{
    storage_close(d->storage), storage_close(d->head_storage);
    free(d->visit), free(d->layer);
    memset(d, 0, sizeof(*d));
}
