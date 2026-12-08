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

static const struct json *load_weight_map(const char *index, struct json **root, bool validate)
{
    size_t size;
    char *text = read_text(index, &size);
    check(!validate || !memchr(text, '\0', size), "%s: NUL inside shard index", index);
    const char *error = NULL;
    *root = json_parse(text, &error);
    check(*root, "%s: %s", index, error);
    free(text);
    const struct json *map = json_get(*root, "weight_map");
    check(map && map->type == JSON_OBJECT, "%s: no weight_map", index);
    if (validate)
        for (size_t i = 0; i < (*root)->count; ++i)
            check(json_get(*root, (*root)->items[i].key) == (*root)->items + i, "%s: duplicate index member", index);
    for (size_t i = 0; i < map->count; ++i) {
        const struct json *entry = map->items + i;
        check(entry->type == JSON_STRING, "%s: weight_map entry is not a file name", index);
        if (validate) {
            check(relative_shard(entry), "%s: invalid weight_map file name", index);
            check(json_get(map, entry->key) == entry, "%s: duplicate weight_map tensor %s", index, entry->key);
        }
    }
    return map;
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
        struct json *root;
        const struct json *map = load_weight_map(index, &root, metadata);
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

static void scan_shard(const struct metadata_scan *scan, int fd, const char *path, uint64_t size,
                       const struct json *map, const char *name)
{
    uint8_t prefix[8];
    check(read_bytes(fd, prefix, sizeof(prefix), 0), "%s: incomplete safetensors header", path);
    const uint64_t header = header_size(prefix, size, path);
    check(header <= 100000000, "%s: safetensors header exceeds 100 MB", path);
    char *text = checked_malloc(header + 1);
    check(read_bytes(fd, (uint8_t *)text, header, 8), "%s: incomplete safetensors header", path);
    struct json *root = parse_header(text, header, path);
    free(text);

    const uint64_t available = size - 8 - header;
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

static void select_extent(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    (void)path;
    const struct shard_selection *selection = context;
    for (size_t i = 0; i < selection->count; ++i)
        if (!strcmp(selection->names[i], tensor->name)) {
            selection->extents[i] = (struct tensor_extent){*tensor, offset};
            selection->extents[i].tensor.name = selection->names[i];
            break;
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

uint64_t extract_checkpoint_shard(const char *index, const char *shard, const char *expected, const char *output,
                                  char *const *names, size_t count, char fragment_sha[65])
{
    check(count && strlen(expected) == 64 && strspn(expected, "0123456789abcdef") == 64,
          "extract-shard: expected at least one tensor and a lowercase SHA-256");
    struct stat status;
    check(lstat(output, &status) && errno == ENOENT, "extract-shard: output %s must be a new file", output);
    struct json *root;
    const struct json *map = load_weight_map(index, &root, true);
    for (size_t i = 0; i < count; ++i) {
        const struct json *entry = json_get(map, names[i]);
        check(entry && !strcmp(entry->string, shard), "%s: tensor %s is not indexed in %s", index, names[i], shard);
        for (size_t j = 0; j < i; ++j) check(strcmp(names[i], names[j]), "extract-shard: duplicate tensor %s", names[i]);
    }
    char *path = path_sibling(index, shard);
    const int fd = open_shard(path, &status);
    (void)fcntl(fd, F_NOCACHE, 1);
    // The pinned descriptor and pathname must still name this version after hashing and copying.
    struct file_hash *version = file_hash_record(fd, expected);
    check(!fstat(fd, &status) && status.st_size >= 8, "%s: cannot stat source shard", path);
    enum { CHUNK = 1 << 20 };
    uint8_t *buffer = checked_malloc(CHUNK);
    char hex[65];
    shard_digest(fd, (uint64_t)status.st_size, buffer, CHUNK, hex, path);
    check(!strcmp(hex, expected), "%s: SHA-256 does not match the pinned shard", path);
    check(sha256_fd_cached(fd, hex, version), "%s: source shard changed during verification", path);
    struct shard_selection selection = {names, count, calloc(count, sizeof(*selection.extents))};
    check(selection.extents, "out of memory");
    scan_shard(&(struct metadata_scan){select_extent, &selection}, fd, path, (uint64_t)status.st_size, map, shard);
    for (size_t i = 0; i < count; ++i)
        check(selection.extents[i].offset, "%s: missing requested tensor %s", path, names[i]);
    json_free(root);
    size_t bytes;
    char *header = subset_header(&selection, shard, expected, &bytes);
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
              copy_extents(out, &hash, fd, &selection, buffer, CHUNK) && !fflush(out) && !fsync(staged);
    const off_t written = ok ? ftello(out) : -1;
    ok = ok && written >= 0;
    if (out) ok = !fclose(out) && ok;
    else if (staged >= 0) close(staged);
    const bool unchanged = sha256_fd_cached(fd, hex, version) && sha256_file_cached(path, hex, version);
    if (ok && unchanged) ok = !renamex_np(temporary, output, RENAME_EXCL);
    if ((!ok || !unchanged) && staged >= 0) unlink(temporary);
    check(unchanged, "%s: source shard changed during extraction", path);
    check(ok, "extract-shard: cannot publish %s", output);
    finish_digest(&hash, fragment_sha);
    file_hash_free(version);
    close(fd);
    free(temporary), free(header), free(selection.extents), free(buffer), free(path);
    return (uint64_t)written;
}
