// Safetensors checkpoints: an 8-byte little-endian header length, a JSON header
// {name: {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {...}}, then the raw data.
#include "safetensors.h"

#include <stdlib.h>
#include <string.h>

#include "../common/json.h"

size_t dtype_bytes(enum dtype type)
{
    static const size_t bytes[] = {4, 2, 2, 8, 1, 1, 2, 4, 8, 1, 1};
    return bytes[type];
}

const char *dtype_name(enum dtype type)
{
    static const char *names[] = {"F32", "F16", "BF16", "F64", "I8", "U8", "I16", "I32", "I64", "BOOL", "F8_E4M3"};
    return names[type];
}

static enum dtype parse_dtype(const char *name, const char *tensor)
{
    for (enum dtype type = DTYPE_F32; type <= DTYPE_F8_E4M3; ++type)
        if (!strcmp(name, dtype_name(type))) return type;
    fail("tensor %s: unsupported dtype %s", tensor, name);
}

uint64_t tensor_elements(const struct tensor *tensor)
{
    uint64_t count = 1;
    for (unsigned i = 0; i < tensor->rank; ++i) count *= tensor->shape[i];
    return count;
}

static uint64_t header_number(const struct json *value, const char *tensor, const char *field)
{
    check(value->type == JSON_NUMBER && value->number >= 0 && value->number < 0x1p64,
          "tensor %s: invalid %s", tensor, field);
    const uint64_t integer = (uint64_t)value->number;
    check((double)integer == value->number, "tensor %s: fractional %s", tensor, field);
    return integer;
}

void read_safetensors_file(struct model *model, const char *path)
{
    struct mapped file = map_file(path);
    check(file.size >= 8, "%s: too short for safetensors", path);
    uint64_t header = 0;
    for (int i = 7; i >= 0; --i) header = header << 8 | file.data[i];
    check(header <= file.size - 8, "%s: header length %llu past the end", path, (unsigned long long)header);
    char *text = checked_malloc(header + 1);
    memcpy(text, file.data + 8, header);
    text[header] = '\0';
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root && root->type == JSON_OBJECT, "%s: bad header: %s", path, error ? error : "not an object");
    const uint8_t *base = file.data + 8 + header;
    const uint64_t available = file.size - 8 - header;

    model->files = checked_realloc(model->files, (model->file_count + 1) * sizeof(*model->files));
    model->files[model->file_count++] = file;
    model->tensors = checked_realloc(model->tensors, (model->tensor_count + root->count) * sizeof(*model->tensors));
    for (size_t i = 0; i < root->count; ++i) {
        const struct json *entry = root->items + i;
        if (!strcmp(entry->key, "__metadata__")) continue;
        struct tensor *t = model->tensors + model->tensor_count;
        memset(t, 0, sizeof(*t));
        t->name = checked_strdup(entry->key);
        t->dtype = parse_dtype(json_string(entry, "dtype", ""), t->name);
        const struct json *shape = json_get(entry, "shape"), *offsets = json_get(entry, "data_offsets");
        check(shape && shape->type == JSON_ARRAY && shape->count <= MAX_RANK, "tensor %s: bad shape", t->name);
        check(offsets && offsets->type == JSON_ARRAY && offsets->count == 2, "tensor %s: bad data_offsets", t->name);
        t->rank = (unsigned)shape->count;
        uint64_t bytes = dtype_bytes(t->dtype);
        for (unsigned d = 0; d < t->rank; ++d) {
            t->shape[d] = header_number(shape->items + d, t->name, "shape dimension");
            check(!t->shape[d] || bytes <= UINT64_MAX / t->shape[d], "tensor %s: shape size overflow", t->name);
            bytes *= t->shape[d];
        }
        const uint64_t begin = header_number(offsets->items, t->name, "start offset");
        const uint64_t end = header_number(offsets->items + 1, t->name, "end offset");
        check(begin <= end && end <= available, "tensor %s: data outside the file", t->name);
        t->bytes = end - begin;
        check(t->bytes == bytes, "tensor %s: size does not match shape", t->name);
        t->data = base + begin;
        ++model->tensor_count;
    }
    json_free(root);
    free(text);
}

void read_checkpoint(struct model *model)
{
    char *single = path_join(model->directory, "model.safetensors");
    char *index = path_join(model->directory, "model.safetensors.index.json");
    if (file_exists(single)) {
        read_safetensors_file(model, single);
    } else {
        check(file_exists(index), "%s: no model.safetensors or model.safetensors.index.json", model->directory);
        char *text = read_text(index, NULL);
        const char *error = NULL;
        struct json *root = json_parse(text, &error);
        check(root, "%s: %s", index, error);
        const struct json *map = json_get(root, "weight_map");
        check(map && map->type == JSON_OBJECT, "%s: no weight_map", index);
        for (size_t i = 0; i < map->count; ++i) {  // each shard once, in first-use order
            check(map->items[i].type == JSON_STRING, "%s: weight_map entry is not a file name", index);
            const char *name = map->items[i].string;
            bool seen = false;
            for (size_t j = 0; j < i && !seen; ++j) seen = !strcmp(map->items[j].string, name);
            if (seen) continue;
            char *path = path_join(model->directory, name);
            read_safetensors_file(model, path);
            free(path);
        }
        json_free(root);
        free(text);
    }
    free(single);
    free(index);
    check(model->tensor_count, "%s: checkpoint has no tensors", model->directory);
}
