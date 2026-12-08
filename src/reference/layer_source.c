#include "layer_source.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../frontend/nvfp4.h"
#include "../frontend/ple.h"
#include "../frontend/recipes.h"
#include "bound_text.h"
#include "reference.h"

enum layer_dependency { LAYER_WEIGHT = 1, PLE_HASH, PLE_TABLE, DEPENDENCY_COUNT };

struct layer_layout {
    struct model model;
    struct json *manifest, *index;
    const struct json *shards, *owners;
    const struct application *application;
    uint8_t *needed;
};

static void add_descriptor(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    (void)path;
    (void)offset;
    struct model *m = context;
    m->tensors = checked_realloc(m->tensors, (m->tensor_count + 1) * sizeof(*m->tensors));
    struct tensor *target = m->tensors + m->tensor_count++;
    *target = *tensor;
    target->name = checked_strdup(tensor->name);
}

static void add_ple_dependency(void *context, const char *name, bool table)
{
    const struct layer_layout *layout = context;
    const struct tensor *tensor = model_tensor(&layout->model, name);
    check(tensor, "apply-layer: missing PLE descriptor %s", name);
    layout->needed[tensor - layout->model.tensors] = table ? PLE_TABLE : PLE_HASH;
}

static unsigned number(const char *text, unsigned limit, const char *what)
{
    check(*text && strspn(text, "0123456789") == strlen(text), "apply-layer: invalid %s", what);
    errno = 0;
    const unsigned long value = strtoul(text, NULL, 10);
    check(!errno && value <= limit, "apply-layer: %s exceeds %u", what, limit);
    return (unsigned)value;
}

static void load_layout(struct layer_layout *layout, const char *directory, const char *pin, const char *layer)
{
    char *manifest_path = path_join(directory, "shards.json");
    layout->manifest = read_pinned_json(manifest_path, pin, NULL);
    check(json_number(layout->manifest, "schema", -1) == 1, "apply-layer: unsupported shard manifest schema");
    char *config_path = path_join(directory, "config.json"), *index_path = path_join(directory, "model.safetensors.index.json");
    struct json *config = read_pinned_json(config_path, json_string(layout->manifest, "config_sha256", ""), NULL);
    layout->index = read_pinned_json(index_path, json_string(layout->manifest, "index_sha256", ""), NULL);
    layout->shards = json_get(layout->manifest, "shards"), layout->owners = json_get(layout->index, "weight_map");
    const struct recipe *recipe = mixer_recipe(config);
    check(recipe && recipe->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1, "apply-layer: requires the bound-text reference");
    struct model *m = &layout->model;
    m->model_type = checked_strdup(recipe->model_type);
    m->ple = checked_malloc(sizeof(*m->ple));
    read_ple_pinned_metadata(directory, layout->index, layout->shards, config, m->ple, add_descriptor, m);
    model_bind_layout(m, recipe, config, config_path);
    const struct composition *c = m->composition;
    check(c->layers && c->run_count == c->layers && !c->loop.passes && c->residual.kind == RESIDUAL_HYPER,
          "apply-layer: requires one independent application per stored layer");
    const unsigned l = number(layer, c->layers - 1, "layer");
    const struct application *application = layout->application = c->run + l;
    check(application->layer == l && !application->control && !application->pass, "apply-layer: unsupported application");
    const struct block *block = c->blocks + application->block;
    layout->needed = calloc(m->tensor_count, sizeof(*layout->needed));
    check(layout->needed, "out of memory");
    for (unsigned i = 0; i < block->count; ++i) {
        const struct op *o = block->ops + i;
        for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
            const struct binding *b = op_binding(c, o, (int)l, s);
            if (!b->tensor) continue;
            check(!b->row0 && !b->stride && !b->experts && b->source == SRC_PLAIN,
                  "apply-layer: unsupported tensor layout %s", b->tensor->name);
            layout->needed[b->tensor - m->tensors] = LAYER_WEIGHT;
        }
    }
    if (c->ngram_layer && c->ngram_layer[l]) ple_layer_dependencies(m->ple, l, add_ple_dependency, layout);
    json_free(config);
    free(manifest_path), free(config_path), free(index_path);
}

static struct file_hash *bind_fragment(struct layer_layout *layout, struct model *fragments, char *const *args)
{
    const char *owner = args[0], *pin = args[1], *path = args[2];
    const struct json *declared = json_get(layout->shards, owner);
    check(declared, "apply-layer: unknown source shard %s", owner);
    const size_t first = fragments->tensor_count;
    struct file_hash *proof = read_pinned_fragment(fragments, path, pin, owner, json_string(declared, "source_sha256", ""));
    bool used = false;
    for (size_t i = first; i < fragments->tensor_count; ++i) {
        const struct tensor *actual = fragments->tensors + i;
        const char *expected_owner = json_string(layout->owners, actual->name, "");
        const struct tensor *expected = model_tensor(&layout->model, actual->name);
        check(expected && !strcmp(owner, expected_owner) && expected->dtype == actual->dtype && expected->bytes == actual->bytes
              && expected->rank == actual->rank && !memcmp(expected->shape, actual->shape, sizeof(actual->shape)),
              "apply-layer: %s conflicts with the pinned layout for %s", path, actual->name);
        const size_t at = (size_t)(expected - layout->model.tensors);
        if (!layout->needed[at]) continue;
        struct tensor *bound = layout->model.tensors + at;
        check(!bound->data, "apply-layer: duplicate fragment weight %s", bound->name);
        bound->data = actual->data;
        used = true;
    }
    check(used, "apply-layer: %s carries no dependency of the selected layer", path);
    return proof;
}

static uint32_t *read_layer_ids(const struct model *m, unsigned *tokens)
{
    char word[32];
    check(scanf("%31s", word) == 1, "apply-layer: expected COUNT ID ...");
    *tokens = number(word, m->context, "token count");
    check(*tokens && m->vocab, "apply-layer: empty row or vocabulary");
    uint32_t *ids = checked_malloc((size_t)*tokens * sizeof(*ids));
    for (unsigned i = 0; i < *tokens; ++i) {
        check(scanf("%31s", word) == 1, "apply-layer: expected %u token IDs", *tokens);
        ids[i] = number(word, m->vocab - 1, "token ID");
    }
    check(scanf("%31s", word) == EOF && feof(stdin), "apply-layer: expected exactly one token row");
    return ids;
}

static void write_carry(const char *path, const float *carry, size_t bytes)
{
    char *temporary = checked_malloc(strlen(path) + sizeof(".part.XXXXXX"));
    sprintf(temporary, "%s.part.XXXXXX", path);
    const int fd = mkstemp(temporary);
    FILE *out = fd < 0 ? NULL : fdopen(fd, "wb");
    bool ok = out && fwrite(carry, 1, bytes, out) == bytes && !fflush(out) && !fsync(fd);
    if (out) ok = !fclose(out) && ok;
    else if (fd >= 0) close(fd);
    if (ok) ok = !renamex_np(temporary, path, RENAME_EXCL);
    if (!ok && fd >= 0) unlink(temporary);
    free(temporary);
    check(ok, "apply-layer: cannot publish carry %s", path);
}

void run_pinned_layer(const char *directory, const char *pin, const char *layer, const char *input, const char *output,
                      char *const *arguments, size_t count)
{
    struct layer_layout layout = {0};
    load_layout(&layout, directory, pin, layer);
    struct model *m = &layout.model;
    struct model fragments = {0};
    struct file_hash **proof = count ? checked_malloc(count * sizeof(*proof)) : NULL;
    for (size_t i = 0; i < count; ++i) proof[i] = bind_fragment(&layout, &fragments, arguments + 3 * i);
    uint64_t descriptor_bytes = 0, dependency_bytes[DEPENDENCY_COUNT] = {0};
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const struct tensor *t = m->tensors + i;
        descriptor_bytes += sizeof(*t) + strlen(t->name) + 1;
        const unsigned needed = layout.needed[i];
        if (!needed) continue;
        if (!input) {
            const char *owner = json_string(layout.owners, t->name, "");
            check(*owner, "apply-layer: no owner for %s", t->name);
            fwrite(owner, 1, strlen(owner) + 1, stdout);
            fwrite(t->name, 1, strlen(t->name) + 1, stdout);
            continue;
        }
        check(t->data, "apply-layer: missing fragment tensor %s from %s", t->name, json_string(layout.owners, t->name, ""));
        dependency_bytes[needed] += t->bytes;
    }
    if (input) {
        unsigned tokens;
        uint32_t *ids = read_layer_ids(m, &tokens);
        size_t bytes;
        check(!__builtin_mul_overflow((size_t)tokens * m->width, (size_t)m->composition->residual.streams * sizeof(float), &bytes),
              "apply-layer: carry size overflows");
        struct mapped row = map_file(input);
        check(row.size == bytes, "apply-layer: %s must have %zu bytes of FP32 carry", input, bytes);
        float *carry = checked_malloc(bytes);
        memcpy(carry, row.data, bytes);
        unmap_file(row);
        const struct reference source = {.model = m};
        struct bound_text_layer *weights = bound_text_layer_open(&source, layout.application);
        bound_text_apply(weights, ids, tokens, carry, NULL, false);
        bound_text_layer_close(weights);
        uint64_t fragment_bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            char hex[65];
            const char *path = arguments[3 * i + 2];
            check(sha256_file_cached(path, hex, proof[i]), "apply-layer: fragment %s changed during forward", path);
            fragment_bytes += fragments.files[i].size;
            file_hash_free(proof[i]);
        }
        write_carry(output, carry, bytes);
        printf("{\"layer\":%u,\"tokens\":%u,\"descriptors\":%zu,\"tensor_descriptor_bytes\":%llu,"
               "\"weight_tensor_bytes\":%llu,\"ple_hash_tensor_bytes\":%llu,\"ple_table_tensor_bytes\":%llu,"
               "\"fragment_file_bytes\":%llu}\n",
               layout.application->layer, tokens, m->tensor_count, (unsigned long long)descriptor_bytes,
               (unsigned long long)dependency_bytes[LAYER_WEIGHT], (unsigned long long)dependency_bytes[PLE_HASH],
               (unsigned long long)dependency_bytes[PLE_TABLE], (unsigned long long)fragment_bytes);
        free(carry), free(ids);
    }
    check(!ferror(stdout) && !fflush(stdout), "apply-layer: cannot write result");
    free(proof), free(layout.needed);
    model_close(&fragments), model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}
