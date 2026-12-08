// Bind a checkpoint's sharded per-layer N-gram embedding without visiting its tensor payload.
#include "ple.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "../common/json.h"

struct ple_reader {
    struct ple_manifest *manifest;
    size_t expected;
    safetensors_metadata_fn visit;
    void *context;
};

static unsigned count_field(double n, const char *name)
{
    check(n >= 1 && n <= UINT_MAX && (unsigned)n == n, "PLE: invalid %s", name);
    return (unsigned)n;
}

static const char *read_number(const char *p, unsigned *n)
{
    if (*p < '0' || *p > '9') return NULL;
    char *end;
    unsigned long value = strtoul(p, &end, 10);
    if (value > UINT_MAX) return NULL;
    *n = (unsigned)value;
    return end;
}

static void bind_ple_extent(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    static const char prefix[] = "model.language_model.layers.";
    static const char array[] = ".ple.ple_embedding.ngram_embedding.";
    static const char shard[] = "shard_";
    const struct ple_reader *reader = context;
    if (reader->visit) reader->visit(reader->context, tensor, path, offset);
    if (strncmp(tensor->name, prefix, sizeof(prefix) - 1)) return;
    unsigned layer, piece;
    const char *at = read_number(tensor->name + sizeof(prefix) - 1, &layer);
    if (!at || strncmp(at, array, sizeof(array) - 1)) return;
    at += sizeof(array) - 1;
    const char *suffix = strncmp(at, shard, sizeof(shard) - 1) ? NULL : read_number(at + sizeof(shard) - 1, &piece);
    struct ple_manifest *manifest = reader->manifest;
    check(suffix && !strcmp(suffix, ".weight") && piece < manifest->parts_per_layer && manifest->count < reader->expected,
          "PLE: invalid or unexpected part %s", tensor->name);
    check(tensor->dtype == DTYPE_BF16 && tensor->rank == 2 && tensor->shape[0] && tensor->shape[1] == manifest->row_bytes / 2,
          "PLE: BF16 row geometry disagrees with config for %s", tensor->name);
    manifest->parts = checked_realloc(manifest->parts, (manifest->count + 1) * sizeof(*manifest->parts));
    manifest->parts[manifest->count++] = (struct ple_extent){checked_strdup(path), offset, tensor->shape[0], layer, piece};
}

static int by_layer(const void *p, const void *q)
{
    const unsigned a = *(const unsigned *)p, b = *(const unsigned *)q;
    return (a > b) - (a < b);
}

static int by_layer_piece(const void *p, const void *q)
{
    const struct ple_extent *a = p, *b = q;
    if (a->layer != b->layer) return by_layer(&a->layer, &b->layer);
    return by_layer(&a->piece, &b->piece);
}

size_t read_ple_checkpoint_metadata(const char *directory, const struct json *config, struct ple_manifest *manifest,
                                    safetensors_metadata_fn visit, void *context)
{
    *manifest = (struct ple_manifest){0};
    const struct json *text = json_get(config, "text_config");
    if (!text) text = config;
    const struct json *layers = json_get(text, "ple_layer_ids");
    if (!layers) return read_checkpoint_metadata(directory, visit, context);
    check(layers->type == JSON_ARRAY, "PLE: expected ple_layer_ids array");
    if (!layers->count) return read_checkpoint_metadata(directory, visit, context);

    const unsigned layer_count = count_field(json_number(text, "num_hidden_layers", 0), "num_hidden_layers");
    const unsigned order = count_field(json_number(text, "ngram_size", 0), "ngram_size");
    const unsigned heads_per = count_field(json_number(text, "heads_per_ngram", 0), "heads_per_ngram");
    const unsigned embed = count_field(json_number(text, "ple_embed_dim", 0), "ple_embed_dim");
    const uint64_t heads = (uint64_t)(order - 1) * heads_per;
    check(heads && !(embed % heads) && embed / heads <= UINT_MAX / 2, "PLE: invalid embedding row width");
    manifest->row_bytes = 2 * (unsigned)(embed / heads);
    manifest->parts_per_layer = count_field(json_number(text, "split_ngram_parts", 0), "split_ngram_parts");
    size_t count;
    check(layers->count <= layer_count && !__builtin_mul_overflow(layers->count, (size_t)manifest->parts_per_layer, &count) &&
          count <= SIZE_MAX / sizeof(*manifest->parts), "PLE: too many table parts");
    unsigned *layer_ids = checked_malloc(layers->count * sizeof(*layer_ids));
    for (size_t i = 0; i < layers->count; ++i) {
        const struct json *value = layers->items + i;
        check(value->type == JSON_NUMBER && value->number <= layer_count, "PLE: invalid layer id");
        layer_ids[i] = count_field(value->number, "layer id") - 1;
    }
    qsort(layer_ids, layers->count, sizeof(*layer_ids), by_layer);
    for (size_t i = 1; i < layers->count; ++i) check(layer_ids[i] != layer_ids[i - 1], "PLE: duplicate layer id");

    struct ple_reader reader = {manifest, count, visit, context};
    const size_t files = read_checkpoint_metadata(directory, bind_ple_extent, &reader);
    check(manifest->count == count, "PLE: expected %zu table parts, found %zu", count, manifest->count);
    qsort(manifest->parts, count, sizeof(*manifest->parts), by_layer_piece);
    uint64_t rows = 0;
    for (size_t i = 0; i < count; ++i) {
        const struct ple_extent *part = manifest->parts + i;
        const unsigned piece = (unsigned)(i % manifest->parts_per_layer);
        check(part->layer == layer_ids[i / manifest->parts_per_layer] && part->piece == piece,
              "PLE: wrong layer or missing/duplicate part at layer %u, part %u", part->layer, part->piece);
        if (!piece) rows = 0;
        check(part->rows <= UINT64_MAX - rows, "PLE: logical row count overflow");
        rows += part->rows;
    }
    free(layer_ids);
    return files;
}

void ple_manifest_free(struct ple_manifest *manifest)
{
    for (size_t i = 0; i < manifest->count; ++i) free(manifest->parts[i].path);
    free(manifest->parts);
    *manifest = (struct ple_manifest){0};
}
