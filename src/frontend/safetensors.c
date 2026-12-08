// Safetensors checkpoints: an 8-byte little-endian header length, a JSON header
// {name: {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {...}}, then the raw data.
#include "safetensors.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

static uint64_t header_size(const uint8_t bytes[8], uint64_t file_size, const char *path)
{
    uint64_t header = 0;
    for (int i = 7; i >= 0; --i) header = header << 8 | bytes[i];
    check(header <= file_size - 8, "%s: header length %llu past the end", path, (unsigned long long)header);
    return header;
}

static struct json *parse_header(char *text, uint64_t header, const char *path)
{
    check(!memchr(text, '\0', header), "%s: NUL inside safetensors header", path);
    text[header] = '\0';
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root && root->type == JSON_OBJECT, "%s: bad header: %s", path, error ? error : "not an object");
    return root;
}

static struct tensor tensor_descriptor(const struct json *entry, uint64_t available, uint64_t *offset)
{
    struct tensor t = {.name = entry->key, .dtype = parse_dtype(json_string(entry, "dtype", ""), entry->key)};
    const struct json *shape = json_get(entry, "shape"), *offsets = json_get(entry, "data_offsets");
    check(shape && shape->type == JSON_ARRAY && shape->count <= MAX_RANK, "tensor %s: bad shape", t.name);
    check(offsets && offsets->type == JSON_ARRAY && offsets->count == 2, "tensor %s: bad data_offsets", t.name);
    t.rank = (unsigned)shape->count;
    uint64_t bytes = dtype_bytes(t.dtype);
    for (unsigned d = 0; d < t.rank; ++d) {
        t.shape[d] = header_number(shape->items + d, t.name, "shape dimension");
        check(!t.shape[d] || bytes <= UINT64_MAX / t.shape[d], "tensor %s: shape size overflow", t.name);
        bytes *= t.shape[d];
    }
    const uint64_t begin = header_number(offsets->items, t.name, "start offset");
    const uint64_t end = header_number(offsets->items + 1, t.name, "end offset");
    check(begin <= end && end <= available, "tensor %s: data outside the file", t.name);
    t.bytes = end - begin;
    check(t.bytes == bytes, "tensor %s: size does not match shape", t.name);
    *offset = begin;
    return t;
}

void read_safetensors_file(struct model *model, const char *path)
{
    struct mapped file = map_file(path);
    check(file.size >= 8, "%s: too short for safetensors", path);
    const uint64_t header = header_size(file.data, file.size, path);
    char *text = checked_malloc(header + 1);
    memcpy(text, file.data + 8, header);
    struct json *root = parse_header(text, header, path);
    const uint8_t *base = file.data + 8 + header;
    const uint64_t available = file.size - 8 - header;
    model->files = checked_realloc(model->files, (model->file_count + 1) * sizeof(*model->files));
    model->files[model->file_count++] = file;
    model->tensors = checked_realloc(model->tensors, (model->tensor_count + root->count) * sizeof(*model->tensors));
    for (size_t i = 0; i < root->count; ++i) {
        const struct json *entry = root->items + i;
        if (!strcmp(entry->key, "__metadata__")) continue;
        uint64_t offset;
        struct tensor t = tensor_descriptor(entry, available, &offset);
        t.name = checked_strdup(t.name);
        t.data = base + offset;
        model->tensors[model->tensor_count++] = t;
    }
    json_free(root);
    free(text);
}

typedef void (*shard_fn)(void *context, const char *path, const struct json *map, const char *name);

static bool relative_shard(const struct json *entry)
{
    const char *name = entry->string;
    if (!entry->count || strlen(name) != entry->count) return false;
    for (const char *component = name;;) {
        size_t n = strcspn(component, "/");
        if (!n || (n == 1 && component[0] == '.') || (n == 2 && !strncmp(component, "..", 2))) return false;
        if (!component[n]) return true;
        component += n + 1;
    }
}

static size_t read_shards(const char *directory, shard_fn shard, void *context, bool metadata)
{
    size_t files = 0;
    char *single = path_join(directory, "model.safetensors");
    char *index = path_join(directory, "model.safetensors.index.json");
    if (file_exists(single)) {
        shard(context, single, NULL, NULL);
        files = 1;
    } else {
        check(file_exists(index), "%s: no model.safetensors or model.safetensors.index.json", directory);
        char *text = read_text(index, NULL);
        const char *error = NULL;
        struct json *root = json_parse(text, &error);
        check(root, "%s: %s", index, error);
        const struct json *map = json_get(root, "weight_map");
        check(map && map->type == JSON_OBJECT, "%s: no weight_map", index);
        for (size_t i = 0; i < map->count; ++i) {
            const struct json *entry = map->items + i;
            check(entry->type == JSON_STRING, "%s: weight_map entry is not a file name", index);
            if (metadata) {
                check(relative_shard(entry), "%s: invalid weight_map file name", index);
                check(json_get(map, entry->key) == entry, "%s: duplicate weight_map tensor %s", index, entry->key);
            }
        }
        for (size_t i = 0; i < map->count; ++i) {  // each shard once, in first-use order
            const char *name = map->items[i].string;
            bool seen = false;
            for (size_t j = 0; j < i && !seen; ++j) seen = !strcmp(map->items[j].string, name);
            if (seen) continue;
            char *path = path_join(directory, name);
            shard(context, path, map, name);
            ++files;
            free(path);
        }
        json_free(root);
        free(text);
    }
    free(single);
    free(index);
    return files;
}

static void map_shard(void *context, const char *path, const struct json *map, const char *name)
{
    (void)map, (void)name;
    read_safetensors_file(context, path);
}

void read_checkpoint(struct model *model)
{
    read_shards(model->directory, map_shard, model, false);
    check(model->tensor_count, "%s: checkpoint has no tensors", model->directory);
}

static void read_header_bytes(int fd, uint8_t *out, size_t count, off_t offset, const char *path)
{
    for (size_t read = 0; read < count;) {
        const ssize_t got = pread(fd, out + read, count - read, offset + (off_t)read);
        if (got < 0 && errno == EINTR) continue;
        check(got > 0, "%s: incomplete safetensors header", path);
        read += (size_t)got;
    }
}

struct metadata_scan { safetensors_metadata_fn visit; void *context; };
struct tensor_extent { struct tensor tensor; uint64_t offset; };

static int by_extent(const void *p, const void *q)
{
    const struct tensor_extent *a = p, *b = q;
    if (a->offset != b->offset) return a->offset < b->offset ? -1 : 1;
    return (a->tensor.bytes > b->tensor.bytes) - (a->tensor.bytes < b->tensor.bytes);
}

static void metadata_shard(void *context, const char *path, const struct json *map, const char *name)
{
    const struct metadata_scan *scan = context;
    struct stat status;
    const int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode), "%s: cannot open regular safetensors file", path);
    check(status.st_size >= 8, "%s: too short for safetensors", path);
    uint8_t prefix[8];
    read_header_bytes(fd, prefix, sizeof(prefix), 0, path);
    const uint64_t header = header_size(prefix, (uint64_t)status.st_size, path);
    check(header <= 100000000, "%s: safetensors header exceeds 100 MB", path);
    char *text = checked_malloc(header + 1);
    read_header_bytes(fd, (uint8_t *)text, header, 8, path);
    close(fd);
    struct json *root = parse_header(text, header, path);
    free(text);

    const uint64_t available = (uint64_t)status.st_size - 8 - header;
    struct tensor_extent *extents = checked_malloc(root->count * sizeof(*extents));
    size_t count = 0, expected = 0;
    if (map)
        for (size_t i = 0; i < map->count; ++i) expected += !strcmp(map->items[i].string, name);
    for (size_t i = 0; i < root->count; ++i) {
        const struct json *entry = root->items + i;
        check(json_get(root, entry->key) == entry, "%s: duplicate header key %s", path, entry->key);
        if (!strcmp(entry->key, "__metadata__")) continue;
        if (map) {
            const struct json *assigned = json_get(map, entry->key);
            check(assigned && !strcmp(assigned->string, name), "%s: tensor %s is absent from the shard index", path,
                  entry->key);
        }
        struct tensor_extent *e = &extents[count++];
        e->tensor = tensor_descriptor(entry, available, &e->offset);
    }
    check(count && (!map || count == expected), "%s: missing tensors from the shard index", path);
    qsort(extents, count, sizeof(*extents), by_extent);
    uint64_t end = 0;
    for (size_t i = 0; i < count; ++i) {
        check(extents[i].offset == end, "%s: gap or overlap in tensor extents at %s", path, extents[i].tensor.name);
        end += extents[i].tensor.bytes;
    }
    check(end == available, "%s: trailing data after tensor extents", path);
    if (scan->visit)
        for (size_t i = 0; i < count; ++i)
            scan->visit(scan->context, &extents[i].tensor, path, 8 + header + extents[i].offset);
    free(extents);
    json_free(root);
}

size_t read_checkpoint_metadata(const char *directory, safetensors_metadata_fn visit, void *context)
{
    const size_t files = read_shards(directory, metadata_shard, &(struct metadata_scan){visit, context}, true);
    check(files, "%s: checkpoint has no tensors", directory);
    return files;
}
