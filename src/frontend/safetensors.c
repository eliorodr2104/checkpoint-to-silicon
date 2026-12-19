// Safetensors checkpoints: an 8-byte little-endian header length, a JSON header
// {name: {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {...}}, then the raw data.
#include "safetensors.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/table.h"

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

static const struct json *weight_map(const struct json *root, const char *index, bool validate)
{
    const struct json *map = json_get(root, "weight_map");
    check(map && map->type == JSON_OBJECT, "%s: no weight_map", index);
    if (validate)
        for (size_t i = 0; i < root->count; ++i)
            check(json_get(root, root->items[i].key) == root->items + i, "%s: duplicate index member", index);
    struct table keys;
    if (validate) table_init(&keys);
    for (size_t i = 0; i < map->count; ++i) {
        const struct json *entry = map->items + i;
        check(entry->type == JSON_STRING, "%s: weight_map entry is not a file name", index);
        if (validate) {
            check(relative_shard(entry), "%s: invalid weight_map file name", index);
            table_put(&keys, entry->key, strlen(entry->key), 0);
            check(keys.count == i + 1, "%s: duplicate weight_map tensor %s", index, entry->key);
        }
    }
    if (validate) table_free(&keys);
    return map;
}

static const struct json *load_weight_map(const char *index, struct json **root, bool validate)
{
    size_t size;
    char *text = read_text(index, &size);
    check(!validate || !memchr(text, '\0', size), "%s: NUL inside shard index", index);
    const char *error = NULL;
    *root = json_parse(text, &error);
    check(*root, "%s: %s", index, error);
    free(text);
    return weight_map(*root, index, validate);
}

static size_t read_indexed_shards(const char *directory, const struct json *map, shard_fn shard, void *context)
{
    size_t files = 0;
    struct table visited;
    table_init(&visited);
    for (size_t i = 0; i < map->count; ++i) {  // each shard once, in first-use order
        const char *name = map->items[i].string;
        table_put(&visited, name, strlen(name), 0);
        if (visited.count == files) continue;
        char *path = path_join(directory, name);
        shard(context, path, map, name);
        ++files;
        free(path);
    }
    table_free(&visited);
    return files;
}

static size_t read_shards(const char *directory, shard_fn shard, void *context, bool metadata)
{
    size_t files = 0;
    char *single = path_join(directory, "model.safetensors");
    char *index = path_join(directory, "model.safetensors.index.json");
    if (!file_exists(single) && !file_exists(index)) {
        free(single);
        free(index);
        single = path_join(directory, "consolidated.safetensors");
        index = path_join(directory, "consolidated.safetensors.index.json");
    }
    if (file_exists(single)) {
        shard(context, single, NULL, NULL);
        files = 1;
    } else {
        check(file_exists(index), "%s: no model.safetensors or model.safetensors.index.json (also tried consolidated)", directory);
        struct json *root;
        const struct json *map = load_weight_map(index, &root, metadata);
        files = read_indexed_shards(directory, map, shard, context);
        json_free(root);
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

static bool read_bytes(int fd, uint8_t *out, size_t count, off_t offset)
{
    for (size_t read = 0; read < count;) {
        const ssize_t got = pread(fd, out + read, count - read, offset + (off_t)read);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        read += (size_t)got;
    }
    return true;
}

struct metadata_scan { safetensors_metadata_fn visit; void *context; };
struct tensor_extent { struct tensor tensor; uint64_t offset; };

static int by_extent(const void *p, const void *q)
{
    const struct tensor_extent *a = p, *b = q;
    if (a->offset != b->offset) return a->offset < b->offset ? -1 : 1;
    return (a->tensor.bytes > b->tensor.bytes) - (a->tensor.bytes < b->tensor.bytes);
}

static int open_shard(const char *path, struct stat *status)
{
    const int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, status) && S_ISREG(status->st_mode), "%s: cannot open regular safetensors file", path);
    check(status->st_size >= 8, "%s: too short for safetensors", path);
    return fd;
}

static char *read_shard_header_text(int fd, const char *path, uint64_t size, uint64_t *header)
{
    uint8_t prefix[8];
    check(read_bytes(fd, prefix, sizeof(prefix), 0), "%s: incomplete safetensors header", path);
    *header = header_size(prefix, size, path);
    check(*header <= 100000000, "%s: safetensors header exceeds 100 MB", path);
    char *text = checked_malloc(*header + 1);
    check(read_bytes(fd, (uint8_t *)text, *header, 8), "%s: incomplete safetensors header", path);
    return text;
}

static struct json *read_shard_header(int fd, const char *path, uint64_t size, uint64_t *header)
{
    char *text = read_shard_header_text(fd, path, size, header);
    struct json *root = parse_header(text, *header, path);
    free(text);
    return root;
}

static void scan_layout(const struct metadata_scan *scan, const struct json *root, const char *path,
                        uint64_t size, uint64_t header, const struct json *map, const char *name)
{
    check(size >= 8 && header <= size - 8, "%s: safetensors header exceeds the pinned file size", path);
    const uint64_t available = size - 8 - header;
    struct tensor_extent *extents = checked_malloc(root->count * sizeof(*extents));
    size_t count = 0, expected = 0;
    struct table keys, assigned;
    table_init(&keys);
    table_init(&assigned);
    if (map)
        for (size_t i = 0; i < map->count; ++i)
            if (!strcmp(map->items[i].string, name)) {
                const char *key = map->items[i].key;
                table_put(&assigned, key, strlen(key), 0);
                ++expected;
            }
    for (size_t i = 0; i < root->count; ++i) {
        const struct json *entry = root->items + i;
        table_put(&keys, entry->key, strlen(entry->key), 0);
        check(keys.count == i + 1, "%s: duplicate header key %s", path, entry->key);
        if (!strcmp(entry->key, "__metadata__")) continue;
        if (map) {
            int64_t unused;
            check(table_get(&assigned, entry->key, strlen(entry->key), &unused), "%s: tensor %s is absent from the shard index", path,
                  entry->key);
        }
        struct tensor_extent *e = &extents[count++];
        e->tensor = tensor_descriptor(entry, available, &e->offset);
    }
    table_free(&assigned);
    table_free(&keys);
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
}

static void scan_shard(const struct metadata_scan *scan, int fd, const char *path, uint64_t size,
                       const struct json *map, const char *name)
{
    uint64_t header;
    struct json *root = read_shard_header(fd, path, size, &header);
    scan_layout(scan, root, path, size, header, map, name);
    json_free(root);
}

static void metadata_shard(void *context, const char *path, const struct json *map, const char *name)
{
    struct stat status;
    const int fd = open_shard(path, &status);
    scan_shard(context, fd, path, (uint64_t)status.st_size, map, name);
    close(fd);
}

size_t read_checkpoint_metadata(const char *directory, safetensors_metadata_fn visit, void *context)
{
    const size_t files = read_shards(directory, metadata_shard, &(struct metadata_scan){visit, context}, true);
    check(files, "%s: checkpoint has no tensors", directory);
    return files;
}

struct shard_selection {
    char *const *names;
    size_t count;
    struct tensor_extent *extents;
};

struct shard_batch {
    struct shard_selection *selections;
    size_t count;
};

static void select_extents(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    (void)path;
    const struct shard_batch *batch = context;
    for (size_t g = 0; g < batch->count; ++g) {
        const struct shard_selection *selection = batch->selections + g;
        for (size_t i = 0; i < selection->count; ++i)
            if (!strcmp(selection->names[i], tensor->name)) {
                selection->extents[i] = (struct tensor_extent){*tensor, offset};
                selection->extents[i].tensor.name = selection->names[i];
                break;
            }
    }
}

static void finish_digest(CC_SHA256_CTX *hash, char hex[65])
{
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, hash);
    for (unsigned i = 0; i < sizeof(digest); ++i) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
}

static void shard_digest(int fd, uint64_t bytes, uint8_t *buffer, size_t capacity, char hex[65], const char *path)
{
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    for (uint64_t at = 0; at < bytes;) {
        const size_t n = bytes - at < capacity ? (size_t)(bytes - at) : capacity;
        check(read_bytes(fd, buffer, n, (off_t)at), "%s: cannot read shard for verification", path);
        CC_SHA256_Update(&hash, buffer, (CC_LONG)n);
        at += n;
    }
    finish_digest(&hash, hex);
}

static bool sha_pin(const char *hex)
{
    return hex && strlen(hex) == 64 && strspn(hex, "0123456789abcdef") == 64;
}

struct file_hash *open_pinned_safetensors(const char *path, const char *expected, const char *header_pin, const char *kind,
                                         int *opened, struct stat *status)
{
    check(sha_pin(expected) && (!header_pin || sha_pin(header_pin)), "%s: invalid safetensors pin", path);
    const int fd = open_shard(path, status);
    (void)fcntl(fd, F_NOCACHE, 1);
    struct file_hash *proof = file_hash_record(fd, expected);
    check(!fstat(fd, status) && status->st_size >= 8, "%s: cannot stat pinned file", path);
    enum { CHUNK = 1 << 20 };
    uint8_t *buffer = checked_malloc(CHUNK);
    char actual[65];
    shard_digest(fd, (uint64_t)status->st_size, buffer, CHUNK, actual, path);
    free(buffer);
    check(!strcmp(actual, expected), "%s: SHA-256 does not match the pinned %s", path, kind);
    if (header_pin) {
        uint64_t bytes;
        char *header = read_shard_header_text(fd, path, (uint64_t)status->st_size, &bytes);
        sha256_bytes((const uint8_t *)header, bytes, actual);
        free(header);
        check(!strcmp(actual, header_pin), "%s: SHA-256 does not match the pinned header", path);
    }
    check(sha256_fd_cached(fd, actual, proof), "%s: source changed during verification", path);
    *opened = fd;
    return proof;
}

struct json *read_pinned_json(const char *path, const char *expected, size_t *bytes)
{
    struct stat status;
    const int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode), "%s: cannot open regular pinned JSON", path);
    check(sha_pin(expected) && status.st_size > 0 && status.st_size <= 100000000, "%s: invalid JSON size or SHA-256 pin", path);
    const size_t size = (size_t)status.st_size;
    char *text = checked_malloc(size + 1), hex[65];
    check(read_bytes(fd, (uint8_t *)text, size, 0), "%s: cannot read pinned JSON", path);
    close(fd);
    sha256_bytes((const uint8_t *)text, size, hex);
    check(!strcmp(hex, expected), "%s: SHA-256 does not match the pinned JSON", path);
    struct json *root = parse_header(text, size, path);
    free(text);
    if (bytes) *bytes = size;
    return root;
}

struct pinned_headers {
    const struct json *shards;
    struct metadata_scan scan;
};

static void pinned_header(void *context, const char *path, const struct json *map, const char *name)
{
    const struct pinned_headers *headers = context;
    const struct json *shard = json_get(headers->shards, name);
    check(shard, "%s: no pinned header", path);
    check(sha_pin(json_string(shard, "source_sha256", "")), "%s: invalid source shard pin", path);
    const struct json *length = json_get(shard, "file_bytes");
    check(length, "%s: missing pinned file size", path);
    const uint64_t size = header_number(length, path, "source file bytes");
    char *header_path = checked_malloc(strlen(path) + sizeof(".json"));
    sprintf(header_path, "%s.json", path);
    size_t bytes;
    struct json *root = read_pinned_json(header_path, json_string(shard, "header_sha256", ""), &bytes);
    scan_layout(&headers->scan, root, header_path, size, bytes, map, name);
    json_free(root);
    free(header_path);
}

size_t read_pinned_headers(const char *directory, const struct json *index, const struct json *shards,
                           safetensors_metadata_fn visit, void *context)
{
    const struct json *map = weight_map(index, directory, true);
    check(shards && shards->type == JSON_OBJECT && shards->count, "%s: missing pinned shards", directory);
    char *headers = path_join(directory, "headers");
    const size_t count = read_indexed_shards(headers, map, pinned_header, &(struct pinned_headers){shards, {visit, context}});
    free(headers);
    check(count == shards->count, "%s: extra or duplicate pinned shard", directory);
    return count;
}

struct shard_hashes {
    const struct json *shards;
    char (*hashes)[65];
    size_t count;
};

static void pinned_shard_hash(void *context, const char *path, const struct json *map, const char *name)
{
    (void)path;
    (void)map;
    struct shard_hashes *out = context;
    const char *digest = json_string(json_get(out->shards, name), "source_sha256", "");
    check(out->count < out->shards->count && sha_pin(digest), "gate-teacher: missing or invalid pin for shard %s", name);
    memcpy(out->hashes[out->count++], digest, 65);
}

size_t read_pinned_shard_hashes(const struct json *index, const struct json *shards, char (*hashes)[65])
{
    check(shards && shards->type == JSON_OBJECT && shards->count, "gate-teacher: missing pinned source shards");
    const struct json *map = weight_map(index, "gate-teacher checkpoint index", true);
    struct shard_hashes out = {.shards = shards, .hashes = hashes};
    read_indexed_shards(".", map, pinned_shard_hash, &out);
    check(out.count == shards->count, "gate-teacher: extra or duplicate source shard");
    return out.count;
}

struct mapped_fragment { struct model *model; const uint8_t *data; };

static void map_fragment_tensor(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    (void)path;
    const struct mapped_fragment *fragment = context;
    struct model *m = fragment->model;
    m->tensors = checked_realloc(m->tensors, (m->tensor_count + 1) * sizeof(*m->tensors));
    struct tensor *t = m->tensors + m->tensor_count++;
    *t = *tensor;
    t->name = checked_strdup(tensor->name), t->data = fragment->data + offset;
}

static struct file_hash *map_pinned_tensors(struct model *m, const char *path, const char *expected,
                                            const char *shard, const char *source)
{
    struct stat status;
    int fd;
    check(!shard || sha_pin(source), "%s: invalid source shard pin", path);
    struct file_hash *version = open_pinned_safetensors(path, expected, NULL, "fragment", &fd, &status);
    uint64_t header;
    struct json *root = read_shard_header(fd, path, (uint64_t)status.st_size, &header);
    const struct json *meta = json_get(root, "__metadata__");
    check(!shard || (!strcmp(shard, json_string(meta, "c2si_source_shard", "")) &&
                     !strcmp(source, json_string(meta, "c2si_source_sha256", ""))),
          "%s: fragment source does not match the pinned shard", path);
    const uint8_t *data = mmap(NULL, (size_t)status.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    check(data != MAP_FAILED, "%s: cannot map pinned fragment", path);
    struct mapped_fragment fragment = {m, data};
    scan_layout(&(struct metadata_scan){map_fragment_tensor, &fragment}, root, path, (uint64_t)status.st_size, header, NULL, NULL);
    json_free(root);
    m->files = checked_realloc(m->files, (m->file_count + 1) * sizeof(*m->files));
    m->files[m->file_count++] = (struct mapped){data, (size_t)status.st_size, fd};
    return version;
}

struct file_hash *read_pinned_fragment(struct model *m, const char *path, const char *expected,
                                      const char *shard, const char *source)
{
    check(shard && *shard && source, "%s: missing fragment source identity", path);
    return map_pinned_tensors(m, path, expected, shard, source);
}

struct file_hash *read_pinned_tensor_file(struct model *m, const char *path, const char *expected)
{
    return map_pinned_tensors(m, path, expected, NULL, NULL);
}

static void write_header_string(FILE *header, const char *name)
{
    fputc('"', header);
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        if (*p < 32) fprintf(header, "\\u%04x", (unsigned)*p);
        else {
            if (*p == '"' || *p == '\\') fputc('\\', header);
            fputc(*p, header);
        }
    }
    fputc('"', header);
}

static char *subset_header(const struct shard_selection *selection, const char *shard, const char *source, size_t *bytes)
{
    char *text = NULL;
    FILE *header = open_memstream(&text, bytes);
    check(header, "cannot assemble a safetensors header");
    fputs("{\"__metadata__\":{\"c2si_source_shard\":", header);
    write_header_string(header, shard);
    fprintf(header, ",\"c2si_source_sha256\":\"%s\"}", source);
    uint64_t start = 0;
    for (size_t i = 0; i < selection->count; ++i) {
        const struct tensor *tensor = &selection->extents[i].tensor;
        fputc(',', header);
        write_header_string(header, tensor->name);
        fprintf(header, ":{\"dtype\":\"%s\",\"shape\":[", dtype_name(tensor->dtype));
        for (unsigned d = 0; d < tensor->rank; ++d)
            fprintf(header, "%s%" PRIu64, d ? "," : "", tensor->shape[d]);
        fprintf(header, "],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}", start, start + tensor->bytes);
        start += tensor->bytes;
    }
    fputc('}', header);
    check(!ferror(header) && !fclose(header) && *bytes <= 100000000, "cannot assemble a safetensors header");
    return text;
}

static bool write_hashed(FILE *out, CC_SHA256_CTX *hash, const void *data, size_t bytes)
{
    if (fwrite(data, 1, bytes, out) != bytes) return false;
    CC_SHA256_Update(hash, data, (CC_LONG)bytes);
    return true;
}

static bool copy_extents(FILE *out, CC_SHA256_CTX *hash, int fd, const struct shard_selection *selection,
                         uint8_t *buffer, size_t capacity)
{
    for (size_t i = 0; i < selection->count; ++i) {
        const struct tensor_extent *e = selection->extents + i;
        for (uint64_t at = 0; at < e->tensor.bytes;) {
            const size_t n = e->tensor.bytes - at < capacity ? (size_t)(e->tensor.bytes - at) : capacity;
            if (!read_bytes(fd, buffer, n, (off_t)(e->offset + at)) || !write_hashed(out, hash, buffer, n)) return false;
            at += n;
        }
    }
    return true;
}

enum { EXTRACT_CHUNK = 1 << 20 };

static void publish_fragment(int fd, const char *path, const struct file_hash *version,
                             const char *shard, const char *expected, const struct shard_selection *selection,
                             uint8_t *buffer, struct shard_output *group)
{
    const char *output = group->path;
    char hex[65];
    size_t bytes;
    char *header = subset_header(selection, shard, expected, &bytes);
    const size_t pad = (8 - bytes % 8) % 8;
    uint8_t prefix[8];
    for (unsigned i = 0; i < sizeof(prefix); ++i) prefix[i] = (uint8_t)((uint64_t)(bytes + pad) >> (8 * i));

    char *temporary = checked_malloc(strlen(output) + sizeof(".part.XXXXXX"));
    sprintf(temporary, "%s.part.XXXXXX", output);
    const int staged = mkstemp(temporary);
    FILE *out = staged < 0 ? NULL : fdopen(staged, "wb");
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    bool ok = out && write_hashed(out, &hash, prefix, sizeof(prefix)) &&
              write_hashed(out, &hash, header, bytes) && write_hashed(out, &hash, "        ", pad) &&
              copy_extents(out, &hash, fd, selection, buffer, EXTRACT_CHUNK) && !fflush(out) && !fsync(staged);
    const off_t written = ok ? ftello(out) : -1;
    ok = ok && written >= 0;
    if (out) ok = !fclose(out) && ok;
    else if (staged >= 0) close(staged);
    const bool unchanged = sha256_fd_cached(fd, hex, version) && sha256_file_cached(path, hex, version);
    if (ok && unchanged) ok = !renamex_np(temporary, output, RENAME_EXCL);
    if ((!ok || !unchanged) && staged >= 0) unlink(temporary);
    check(unchanged, "%s: source shard changed during extraction", path);
    check(ok, "extract-shard: cannot publish %s", output);
    finish_digest(&hash, group->sha256);
    group->bytes = (uint64_t)written;
    free(temporary), free(header);
}

void extract_checkpoint_groups(const char *index, const char *shard, const char *expected,
                              struct shard_output *outputs, size_t groups)
{
    check(groups && sha_pin(expected), "extract-shard: expected a group and a lowercase SHA-256");
    struct stat status;
    struct json *root;
    const struct json *map = load_weight_map(index, &root, true);
    struct shard_batch batch = {calloc(groups, sizeof(*batch.selections)), groups};
    check(batch.selections, "out of memory");
    for (size_t g = 0; g < groups; ++g) {
        const struct shard_output *group = outputs + g;
        check(group->count && *group->path, "extract-shard: empty tensor group or output");
        check(lstat(group->path, &status) && errno == ENOENT, "extract-shard: output %s must be a new file", group->path);
        for (size_t j = 0; j < g; ++j)
            check(strcmp(group->path, outputs[j].path), "extract-shard: duplicate output %s", group->path);
        for (size_t i = 0; i < group->count; ++i) {
            const char *name = group->names[i];
            const struct json *entry = json_get(map, name);
            check(entry && !strcmp(entry->string, shard), "%s: tensor %s is not indexed in %s", index, name, shard);
            for (size_t j = 0; j < i; ++j) check(strcmp(name, group->names[j]), "extract-shard: duplicate tensor %s", name);
        }
        struct shard_selection *selection = batch.selections + g;
        *selection = (struct shard_selection){group->names, group->count, calloc(group->count, sizeof(*selection->extents))};
        check(selection->extents, "out of memory");
    }
    char *path = path_sibling(index, shard);
    int fd;
    struct file_hash *proof = open_pinned_safetensors(path, expected, NULL, "shard", &fd, &status);
    scan_shard(&(struct metadata_scan){select_extents, &batch}, fd, path, (uint64_t)status.st_size, map, shard);
    json_free(root);
    uint8_t *buffer = checked_malloc(EXTRACT_CHUNK);
    for (size_t g = 0; g < groups; ++g) {
        struct shard_selection *selection = batch.selections + g;
        for (size_t i = 0; i < selection->count; ++i)
            check(selection->extents[i].offset, "%s: missing requested tensor %s", path, selection->names[i]);
        publish_fragment(fd, path, proof, shard, expected, selection, buffer, outputs + g);
        free(selection->extents);
    }
    file_hash_free(proof);
    close(fd);
    free(batch.selections), free(buffer), free(path);
}

uint64_t extract_checkpoint_shard(const char *index, const char *shard, const char *expected, const char *output,
                                  char *const *names, size_t count, char fragment_sha[65])
{
    struct shard_output one = {.path = output, .names = names, .count = count};
    extract_checkpoint_groups(index, shard, expected, &one, 1);
    memcpy(fragment_sha, one.sha256, sizeof(one.sha256));
    return one.bytes;
}
