// Bind a checkpoint's N-gram table and load only the small integer hash parameters it needs.
#include "ple.h"
#include "nvfp4.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../../runtime/tech/ngram_hash.h"
#include "../../runtime/tech/ngram_compact.h"
#include "../common/json.h"

enum { PLE_MULTIPLIERS, PLE_SIZES, PLE_OFFSETS, PLE_HASH_ARRAYS };
static const char *const hash_names[] = {"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"};
struct ple_hash_source { char *path, *name; uint64_t offset; };
struct ple_layer {
    unsigned id;
    uint64_t rows;
    struct ple_hash_source hash[PLE_HASH_ARRAYS];
};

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

static struct ple_layer *find_ple_layer(const struct ple_manifest *manifest, unsigned id)
{
    for (size_t i = 0; i < manifest->layer_count; ++i)
        if (manifest->layers[i].id == id) return &manifest->layers[i];
    fail("PLE: undeclared layer %u", id);
}

static void bind_ple_extent(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    static const char prefix[] = "model.language_model.layers.";
    static const char embedding[] = ".ple.ple_embedding.";
    static const char shard[] = "ngram_embedding.shard_";
    const struct ple_reader *reader = context;
    if (reader->visit) reader->visit(reader->context, tensor, path, offset);
    if (strncmp(tensor->name, prefix, sizeof(prefix) - 1)) return;
    unsigned layer, piece;
    const char *at = read_number(tensor->name + sizeof(prefix) - 1, &layer);
    if (!at || strncmp(at, embedding, sizeof(embedding) - 1)) return;
    at += sizeof(embedding) - 1;
    struct ple_manifest *manifest = reader->manifest;
    if (strncmp(at, shard, sizeof(shard) - 1)) {
        for (unsigned field = 0; field < PLE_HASH_ARRAYS; ++field) {
            if (strcmp(at, hash_names[field])) continue;
            struct ple_hash_source *source = &find_ple_layer(manifest, layer)->hash[field];
            const unsigned entries = field == PLE_MULTIPLIERS ? manifest->order : (manifest->order - 1) * manifest->heads_per;
            check(!source->path && tensor->dtype == DTYPE_I64 && tensor->rank == 1 && tensor->shape[0] == entries,
                  "PLE: invalid or duplicate I64 parameter %s", tensor->name);
            *source = (struct ple_hash_source){checked_strdup(path), checked_strdup(tensor->name), offset};
            break;
        }
        return;
    }
    const char *suffix = read_number(at + sizeof(shard) - 1, &piece);
    check(suffix && !strcmp(suffix, ".weight") && piece < manifest->parts_per_layer && manifest->count < reader->expected,
          "PLE: invalid or unexpected part %s", tensor->name);
    check(tensor->dtype == DTYPE_BF16 && tensor->rank == 2 && tensor->shape[0] && tensor->shape[1] == manifest->row_bytes / 2,
          "PLE: BF16 row geometry disagrees with config for %s", tensor->name);
    manifest->parts = checked_realloc(manifest->parts, (manifest->count + 1) * sizeof(*manifest->parts));
    manifest->parts[manifest->count++] = (struct ple_extent){checked_strdup(path), checked_strdup(tensor->name), offset, tensor->shape[0], layer, piece};
}

static int compare_unsigned(unsigned a, unsigned b)
{
    return (a > b) - (a < b);
}

static int by_layer(const void *p, const void *q)
{
    const struct ple_layer *a = p, *b = q;
    return compare_unsigned(a->id, b->id);
}

static int by_layer_piece(const void *p, const void *q)
{
    const struct ple_extent *a = p, *b = q;
    if (a->layer != b->layer) return compare_unsigned(a->layer, b->layer);
    return compare_unsigned(a->piece, b->piece);
}

static size_t read_ple_source_metadata(const char *directory, const struct json *index, const struct json *shards,
                                       safetensors_metadata_fn visit, void *context)
{
    return index ? read_pinned_headers(directory, index, shards, visit, context)
                 : read_checkpoint_metadata(directory, visit, context);
}

static size_t read_ple_metadata(const char *directory, const struct json *index, const struct json *shards,
                                const struct json *config, struct ple_manifest *manifest,
                                safetensors_metadata_fn visit, void *context)
{
    *manifest = (struct ple_manifest){0};
    const struct json *text = json_get(config, "text_config");
    if (!text) text = config;
    const struct json *layers = json_get(text, "ple_layer_ids");
    if (!layers) return read_ple_source_metadata(directory, index, shards, visit, context);
    check(layers->type == JSON_ARRAY, "PLE: expected ple_layer_ids array");
    if (!layers->count) return read_ple_source_metadata(directory, index, shards, visit, context);

    const unsigned layer_count = count_field(json_number(text, "num_hidden_layers", 0), "num_hidden_layers");
    const unsigned order = count_field(json_number(text, "ngram_size", 0), "ngram_size");
    const unsigned heads_per = count_field(json_number(text, "heads_per_ngram", 0), "heads_per_ngram");
    const unsigned embed = count_field(json_number(text, "ple_embed_dim", 0), "ple_embed_dim");
    const uint64_t heads = (uint64_t)(order - 1) * heads_per;
    check(order <= NGRAM_MAX_ORDER && heads <= NGRAM_MAX_HEADS, "PLE: unsupported hash geometry");
    check(heads && !(embed % heads) && embed / heads <= UINT_MAX / 2, "PLE: invalid embedding row width");
    manifest->order = order, manifest->heads_per = heads_per;
    manifest->vocab = count_field(json_number(text, "vocab_size", 0), "vocab_size");
    const struct json *eos = json_get(text, "eos_token_id");
    if (eos && eos->type == JSON_ARRAY) eos = eos->count ? eos->items : NULL;
    check(eos && eos->type == JSON_NUMBER && eos->number >= 0 && eos->number < manifest->vocab &&
          (unsigned)eos->number == eos->number, "PLE: invalid EOS token");
    manifest->eos = (unsigned)eos->number;
    manifest->row_bytes = 2 * (unsigned)(embed / heads);
    manifest->parts_per_layer = count_field(json_number(text, "split_ngram_parts", 0), "split_ngram_parts");
    size_t count;
    check(layers->count <= layer_count && !__builtin_mul_overflow(layers->count, (size_t)manifest->parts_per_layer, &count) &&
          count <= SIZE_MAX / sizeof(*manifest->parts), "PLE: too many table parts");
    manifest->layer_count = layers->count;
    manifest->layers = calloc(layers->count, sizeof(*manifest->layers));
    check(manifest->layers, "PLE: out of memory");
    for (size_t i = 0; i < layers->count; ++i) {
        const struct json *value = layers->items + i;
        check(value->type == JSON_NUMBER && value->number <= layer_count, "PLE: invalid layer id");
        manifest->layers[i].id = count_field(value->number, "layer id") - 1;
    }
    qsort(manifest->layers, layers->count, sizeof(*manifest->layers), by_layer);
    for (size_t i = 1; i < layers->count; ++i)
        check(manifest->layers[i].id != manifest->layers[i - 1].id, "PLE: duplicate layer id");

    struct ple_reader reader = {manifest, count, visit, context};
    const size_t files = read_ple_source_metadata(directory, index, shards, bind_ple_extent, &reader);
    check(manifest->count == count, "PLE: expected %zu table parts, found %zu", count, manifest->count);
    qsort(manifest->parts, count, sizeof(*manifest->parts), by_layer_piece);
    for (size_t i = 0; i < count; ++i) {
        const struct ple_extent *part = manifest->parts + i;
        struct ple_layer *layer = manifest->layers + i / manifest->parts_per_layer;
        const unsigned piece = (unsigned)(i % manifest->parts_per_layer);
        check(part->layer == layer->id && part->piece == piece,
              "PLE: wrong layer or missing/duplicate part at layer %u, part %u", part->layer, part->piece);
        check(part->rows <= UINT64_MAX - layer->rows, "PLE: logical row count overflow");
        layer->rows += part->rows;
    }
    for (size_t i = 0; i < manifest->layer_count; ++i)
        for (unsigned p = 0; p < PLE_HASH_ARRAYS; ++p)
            check(manifest->layers[i].hash[p].path, "PLE: layer %u missing I64 parameter %s", manifest->layers[i].id, hash_names[p]);
    return files;
}

size_t read_ple_checkpoint_metadata(const char *directory, const struct json *config, struct ple_manifest *manifest,
                                    safetensors_metadata_fn visit, void *context)
{
    return read_ple_metadata(directory, NULL, NULL, config, manifest, visit, context);
}

size_t read_ple_pinned_metadata(const char *directory, const struct json *index, const struct json *shards,
                                const struct json *config, struct ple_manifest *manifest,
                                safetensors_metadata_fn visit, void *context)
{
    return read_ple_metadata(directory, index, shards, config, manifest, visit, context);
}

void ple_layer_dependencies(const struct ple_manifest *manifest, unsigned layer,
                            void (*visit)(void *, const char *, bool table), void *context)
{
    const struct ple_layer *stored = find_ple_layer(manifest, layer);
    for (unsigned i = 0; i < PLE_HASH_ARRAYS; ++i) visit(context, stored->hash[i].name, false);
    for (size_t j = 0; j < manifest->count; ++j)
        if (manifest->parts[j].layer == layer) visit(context, manifest->parts[j].name, true);
}

static void decode_ple_i64(const uint8_t *bytes, unsigned count, uint64_t *out, const char *name)
{
    for (unsigned i = 0; i < count; ++i) {
        uint64_t value = 0;
        for (unsigned b = 0; b < 8; ++b) value |= (uint64_t)bytes[8 * i + b] << (8 * b);
        check(value <= INT64_MAX, "PLE: negative I64 parameter in %s", name);
        out[i] = value;
    }
}

static void read_ple_i64(const struct ple_hash_source *source, unsigned count, uint64_t *out, const struct model *model)
{
    if (model) {
        const struct tensor *t = model_tensor(model, source->name);
        check(t && t->data && t->rank == 1 && t->dtype == DTYPE_I64 && t->shape[0] == count,
              "PLE: invalid mapped %s", source->name);
        decode_ple_i64(t->data, count, out, t->name);
        return;
    }
    uint8_t bytes[8 * NGRAM_MAX_HEADS];
    const size_t length = 8 * count;
    struct stat status;
    const int fd = open(source->path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode), "PLE: cannot open regular file %s", source->path);
    check(status.st_size >= 0 && source->offset <= (uint64_t)status.st_size &&
          length <= (uint64_t)status.st_size - source->offset, "PLE: I64 parameter outside %s", source->path);
    ssize_t got;
    do got = pread(fd, bytes, length, (off_t)source->offset);
    while (got < 0 && errno == EINTR);
    close(fd);
    check(got == (ssize_t)length, "PLE: truncated I64 parameter in %s", source->path);
    decode_ple_i64(bytes, count, out, source->path);
}

static void load_ple_hash_from(const struct ple_manifest *manifest, const struct model *model, unsigned layer,
                               struct ngram_hash_p *hash)
{
    const struct ple_layer *table = find_ple_layer(manifest, layer);
    *hash = (struct ngram_hash_p){.order = manifest->order, .heads_per = manifest->heads_per, .eos = manifest->eos};
    const unsigned heads = (hash->order - 1) * hash->heads_per;
    read_ple_i64(&table->hash[PLE_MULTIPLIERS], hash->order, hash->multiplier, model);
    read_ple_i64(&table->hash[PLE_SIZES], heads, hash->size, model);
    read_ple_i64(&table->hash[PLE_OFFSETS], heads, hash->offset, model);
    // Vendor multipliers keep signed products nonnegative. XOR then keeps that sign bit clear.
    const uint64_t highest_token = manifest->vocab - 1;
    for (unsigned i = 0; i < hash->order; ++i)
        check(hash->multiplier[i] && (!highest_token || hash->multiplier[i] <= INT64_MAX / highest_token),
              "PLE: multiplier exceeds signed hash range at layer %u", layer);
    for (unsigned i = 0; i < heads; ++i)
        check(hash->size[i] && hash->offset[i] <= table->rows && hash->size[i] <= table->rows - hash->offset[i],
              "PLE: head %u exceeds table at layer %u", i, layer);
}

void load_ple_hash(const struct ple_manifest *manifest, unsigned layer, struct ngram_hash_p *hash)
{
    load_ple_hash_from(manifest, NULL, layer, hash);
}

void load_mapped_ple_hash(const struct model *model, unsigned layer, struct ngram_hash_p *hash)
{
    load_ple_hash_from(model->ple, model, layer, hash);
}

const struct tensor *ple_mapped_part(const struct model *model, const struct ple_extent *extent)
{
    const struct tensor *t = model_tensor(model, extent->name);
    check(t && t->dtype == DTYPE_BF16 && t->rank == 2 && t->shape[0] == extent->rows && t->shape[1] == model->ple->row_bytes / 2,
          "PLE: invalid mapped table part %s", extent->name);
    return t;
}

void ple_manifest_cut(struct ple_manifest *manifest, unsigned layers)
{
    size_t keep = 0;
    while (keep < manifest->layer_count && manifest->layers[keep].id < layers) ++keep;
    const size_t parts = keep * manifest->parts_per_layer;
    for (size_t i = parts; i < manifest->count; ++i) {
        free(manifest->parts[i].path);
        free(manifest->parts[i].name);
    }
    for (size_t i = keep; i < manifest->layer_count; ++i)
        for (unsigned p = 0; p < PLE_HASH_ARRAYS; ++p) {
            free(manifest->layers[i].hash[p].path);
            free(manifest->layers[i].hash[p].name);
        }
    manifest->count = parts, manifest->layer_count = keep;
}

void ple_manifest_free(struct ple_manifest *manifest)
{
    ple_manifest_cut(manifest, 0);
    free(manifest->parts);
    free(manifest->layers);
    *manifest = (struct ple_manifest){0};
}

static bool write_at(int fd, const unsigned char *data, size_t length, off_t at)
{
    while (length) {
        const ssize_t n = pwrite(fd, data, length, at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data += n, at += n, length -= (size_t)n;
    }
    return true;
}

static int ple_extent_fd(const struct model *model, const struct ple_extent *part, size_t length)
{
    const struct tensor *tensor = ple_mapped_part(model, part);
    for (size_t i = 0; i < model->file_count; ++i) {
        const struct mapped file = model->files[i];
        if (part->offset <= file.size && length <= file.size - (size_t)part->offset &&
            file.data + (size_t)part->offset == tensor->data) return file.fd;
    }
    return -1;
}

struct mapped_ple_pages {
    const struct model *model;
    size_t piece, used, available;
    int fd;
    struct stat status;
};

static bool read_mapped_ple_page(void *context, unsigned char *buffer, size_t bytes, uint64_t offset)
{
    (void)offset;
    struct mapped_ple_pages *pages = context;
    const struct ple_manifest *manifest = pages->model->ple;
    for (size_t got = 0; got < bytes;) {
        if (pages->piece >= manifest->count) return false;
        const struct ple_extent *part = manifest->parts + pages->piece;
        if (!pages->used) {
            pages->available = (size_t)part->rows * manifest->row_bytes;
            pages->fd = ple_extent_fd(pages->model, part, pages->available);
            if (pages->fd < 0 || fstat(pages->fd, &pages->status) || !S_ISREG(pages->status.st_mode) ||
                pages->status.st_size < 0 || part->offset > (uint64_t)pages->status.st_size ||
                pages->available > (uint64_t)pages->status.st_size - part->offset) return false;
        }
        const size_t left = pages->available - pages->used;
        const size_t take = left < bytes - got ? left : bytes - got;
        if (!ngram_read_all(pages->fd, buffer + got, take, (off_t)(part->offset + pages->used))) return false;
        pages->used += take, got += take;
        if (pages->used == pages->available) {
            struct stat after;
            const struct stat *before = &pages->status;
            if (fstat(pages->fd, &after) || before->st_size != after.st_size ||
                before->st_mtimespec.tv_sec != after.st_mtimespec.tv_sec ||
                before->st_mtimespec.tv_nsec != after.st_mtimespec.tv_nsec ||
                before->st_ctimespec.tv_sec != after.st_ctimespec.tv_sec ||
                before->st_ctimespec.tv_nsec != after.st_ctimespec.tv_nsec) return false;
            ++pages->piece, pages->used = 0;
        }
    }
    return true;
}

struct staged_ple_part {
    const char *owner;
    uint64_t destination, bytes;
    bool received;
    unsigned char digest[NGRAM_DIGEST_BYTES];
};

struct staged_ple_pages {
    int fd;
    struct staged_ple_part *parts;
    size_t count, next;
    uint64_t used;
    CC_SHA256_CTX hash;
};

static bool read_staged_ple_page(void *context, unsigned char *buffer, size_t bytes, uint64_t offset)
{
    struct staged_ple_pages *pages = context;
    if (!ngram_read_all(pages->fd, buffer, bytes, (off_t)offset)) return false;
    for (size_t pos = 0; pos < bytes;) {
        if (pages->next == pages->count) return false;
        const struct staged_ple_part *part = pages->parts + pages->next;
        if (offset + pos != part->destination + pages->used) return false;
        if (!pages->used) CC_SHA256_Init(&pages->hash);
        const uint64_t left = part->bytes - pages->used;
        const size_t n = left < bytes - pos ? (size_t)left : bytes - pos;
        CC_SHA256_Update(&pages->hash, buffer + pos, (CC_LONG)n);
        pos += n;
        pages->used += n;
        if (pages->used == part->bytes) {
            unsigned char actual[NGRAM_DIGEST_BYTES];
            CC_SHA256_Final(actual, &pages->hash);
            if (memcmp(actual, part->digest, sizeof(actual))) return false;
            ++pages->next;
            pages->used = 0;
        }
    }
    return true;
}

typedef bool (*ple_page_source)(void *, unsigned char *, size_t, uint64_t);

static bool export_ple_pages(int output, struct ple_bundle *bundle, ple_page_source read_page, void *source,
                            bool write_payload, bool write_index, char *file_hex)
{
    enum { CHUNK = 1 << 20 };
    unsigned char *buffer = checked_malloc(CHUNK);
    unsigned char hashes[CHUNK / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES];
    CC_SHA256_CTX hash, file_hash;
    CC_SHA256_Init(&hash);
    if (file_hex) CC_SHA256_Init(&file_hash);
    bool ok = true;
    for (unsigned l = 0; l < bundle->layer_count && ok; ++l) {
        const struct ple_bundle_layer *layer = bundle->layers + l;
        // Mixed extents have no closed-form size: they tile the payload, so a layer ends where the next begins.
        const size_t bytes = bundle->format == NGRAM_PLE_MIXED
            ? (size_t)((l + 1 < bundle->layer_count ? layer[1].offset : bundle->payload) - layer->offset)
            : (size_t)ngram_extent_bytes(bundle->format, layer->rows, bundle->row_bytes);
        for (size_t at = 0; at < bytes && ok;) {
            const size_t n = bytes - at < CHUNK ? bytes - at : CHUNK;
            const uint64_t pos = layer->offset + at;
            if (!(ok = read_page(source, buffer, n, pos))) break;
            size_t index = 0;
            for (size_t start = 0; start < n; start += NGRAM_FILE_BLOCK) {
                const unsigned length = (unsigned)(n - start < NGRAM_FILE_BLOCK ? n - start : NGRAM_FILE_BLOCK);
                CC_SHA256(buffer + start, length, hashes + index);
                index += NGRAM_DIGEST_BYTES;
            }
            if (write_payload && !(ok = write_at(output, buffer, n, (off_t)pos))) break;
            const off_t index_at = (off_t)(bundle->payload + pos / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES);
            if (write_index) ok = write_at(output, hashes, index, index_at);
            else {
                // In recovery the published index is an input. Verify it without rewriting any bytes.
                unsigned char existing[sizeof(hashes)];
                ok = ngram_read_all(output, existing, index, index_at) && !memcmp(existing, hashes, index);
            }
            CC_SHA256_Update(&hash, hashes, (CC_LONG)index);
            if (file_hex) CC_SHA256_Update(&file_hash, buffer, (CC_LONG)n);
            at += n;
        }
        if (ok && file_hex && bytes % NGRAM_FILE_BLOCK) {
            static const unsigned char zeros[NGRAM_FILE_BLOCK];
            const size_t pad = NGRAM_FILE_BLOCK - bytes % NGRAM_FILE_BLOCK;
            if (!write_payload)
                ok = ngram_read_all(output, buffer, pad, (off_t)(layer->offset + bytes)) && !memcmp(buffer, zeros, pad);
            CC_SHA256_Update(&file_hash, zeros, (CC_LONG)pad);
        }
    }
    CC_SHA256_Final(bundle->digest, &hash);
    if (ok && file_hex) {
        // The payload (including sparse padding) comes first. Revisit only the appended index.
        const size_t index = ngram_index_bytes(bundle->payload);
        for (size_t at = 0; ok && at < index;) {
            const size_t n = index - at < CHUNK ? index - at : CHUNK;
            ok = ngram_read_all(output, buffer, n, (off_t)(bundle->payload + at));
            if (ok) CC_SHA256_Update(&file_hash, buffer, (CC_LONG)n);
            at += n;
        }
        unsigned char digest[NGRAM_DIGEST_BYTES];
        CC_SHA256_Final(digest, &file_hash);
        for (unsigned i = 0; i < sizeof(digest); ++i) snprintf(file_hex + 2 * i, 3, "%02x", digest[i]);
    }
    free(buffer);
    return ok;
}

static uint64_t ple_layout(const struct ple_manifest *manifest, struct ple_bundle_layer *layers)
{
    check(manifest->layer_count && manifest->layer_count <= UINT_MAX && manifest->row_bytes &&
          !(NGRAM_FILE_BLOCK % manifest->row_bytes), "PLE: unsupported runtime table layout");
    uint64_t payload = 0;
    for (unsigned l = 0; l < manifest->layer_count; ++l) {
        const struct ple_layer *layer = manifest->layers + l;
        check(layer->rows && payload <= INT64_MAX - (NGRAM_FILE_BLOCK - 1) &&
              layer->rows <= (INT64_MAX - payload - (NGRAM_FILE_BLOCK - 1)) / manifest->row_bytes,
              "PLE: runtime table too large");
        const uint64_t bytes = layer->rows * manifest->row_bytes;
        if (layers) layers[l] = (struct ple_bundle_layer){layer->id, payload, layer->rows};
        payload += (bytes + NGRAM_FILE_BLOCK - 1) / NGRAM_FILE_BLOCK * NGRAM_FILE_BLOCK;
    }
    return payload;
}

static size_t ple_file_bytes(uint64_t payload)
{
    const size_t index = ngram_index_bytes(payload);
    check(index && payload <= SIZE_MAX - index, "PLE: invalid runtime table size");
    return (size_t)payload + index;
}

size_t ple_bundle_bytes(const struct ple_manifest *manifest)
{
    return manifest && manifest->layer_count ? ple_file_bytes(ple_layout(manifest, NULL)) : 0;
}

struct ple_bundle describe_ple_bundle(const struct ple_manifest *manifest)
{
    if (!manifest || !manifest->layer_count) return (struct ple_bundle){0};
    struct ple_bundle bundle = {.row_bytes = manifest->row_bytes, .layer_count = (unsigned)manifest->layer_count,
                                .format = NGRAM_PLE_BF16,
                                .layers = checked_malloc(manifest->layer_count * sizeof(*bundle.layers))};
    bundle.payload = ple_layout(manifest, bundle.layers);
    bundle.bytes = ple_file_bytes(bundle.payload);
    return bundle;
}

struct compact_ple_pages {
    const struct ple_bundle *source, *target;
    unsigned layer, stride, slots;
    int fd;
    uint16_t *rows;
};

static bool read_compact_ple_page(void *context, unsigned char *buffer, size_t bytes, uint64_t offset)
{
    struct compact_ple_pages *p = context;
    const struct ple_bundle *target = p->target;
    while (p->layer + 1 < target->layer_count && offset >= target->layers[p->layer + 1].offset) ++p->layer;
    const struct ple_bundle_layer *layer = &target->layers[p->layer];
    const uint64_t source_offset = p->source->layers[p->layer].offset;
    const unsigned width = target->row_bytes / sizeof(*p->rows);
    memset(buffer, 0, bytes);
    for (size_t at = 0; at < bytes; at += NGRAM_FILE_BLOCK) {
        const uint64_t first = (offset + at - layer->offset) / NGRAM_FILE_BLOCK * p->slots;
        const unsigned n = layer->rows - first < p->slots ? (unsigned)(layer->rows - first) : p->slots;
        if (!ngram_read_all(p->fd, p->rows, (size_t)n * target->row_bytes,
                            (off_t)(source_offset + first * target->row_bytes))) return false;
        for (unsigned i = 0; i < n; ++i)
            if (!ngram_pack_row(p->rows + (size_t)i * width, target->format, width,
                                buffer + at + (size_t)i * p->stride)) return false;
        ngram_compact_block_tag(target->format, width, buffer + at + NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES);
    }
    return true;
}

struct ple_bundle compact_ple_bundle(const struct ple_bundle *source, int fd, const char *output,
                                     unsigned bits, char file_sha256[65])
{
    const unsigned format = ngram_format_from_bits(bits);
    const unsigned stride = ngram_record_bytes(format, source->row_bytes);
    check(stride && source->format == NGRAM_PLE_BF16 && source->layer_count &&
          ngram_file_size(fd, source->payload, ngram_index_bytes(source->payload)),
          "PLE: compact export requires a sealed BF16 source, rows of 4 to 128 values in groups of four, and 4, 6 or 8 bits");
    struct ple_bundle target = {.row_bytes = source->row_bytes, .layer_count = source->layer_count, .format = format,
        .layers = checked_malloc((size_t)source->layer_count * sizeof(*target.layers))};
    for (unsigned l = 0; l < target.layer_count; ++l) {
        const struct ple_bundle_layer *src = &source->layers[l];
        const uint64_t extent = ngram_extent_bytes(format, src->rows, target.row_bytes);
        check(extent && extent <= INT64_MAX - target.payload, "PLE: compact table too large");
        target.layers[l] = (struct ple_bundle_layer){src->layer, target.payload, src->rows};
        target.payload += extent;
    }
    target.bytes = ple_file_bytes(target.payload);
    const unsigned slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / stride;
    struct compact_ple_pages pages = {source, &target, 0, stride, slots, fd, checked_malloc((size_t)slots * target.row_bytes)};
    const int out = open(output, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    check(out >= 0, "PLE: cannot stage compact table %s: %s", output, strerror(errno));
    const bool ok = !ftruncate(out, (off_t)target.bytes) &&
                    export_ple_pages(out, &target, read_compact_ple_page, &pages, true, true, file_sha256) && !fsync(out);
    free(pages.rows);
    const int closed = close(out);
    check(ok && !closed, "PLE: cannot encode compact table %s (unreadable source, write failure or value outside the codec range)", output);
    return target;
}

struct mixed_ple_pages {
    const struct ple_bundle *source, *target;
    const struct ple_mixed_plan *plan;
    uint32_t **first;  // per layer: the first block of each group
    unsigned layer;
    int fd;
    uint16_t *rows;
};

static void write_mixed_header(const struct ple_mixed_layer *layer, unsigned group_rows, uint64_t block, unsigned char *out)
{
    const uint64_t room = NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES;
    for (uint64_t i = 0; i < room; ++i) {
        const uint64_t at = block * room + i;
        if (at < NGRAM_MIXED_HEADER_BYTES) {
            const uint32_t meta[3] = {0x584d4c50u /* "PLMX" */, group_rows, (uint32_t)layer->groups};
            out[i] = (unsigned char)(meta[at / 4] >> (8 * (at % 4)));
        } else if (at - NGRAM_MIXED_HEADER_BYTES < layer->groups) out[i] = layer->format[at - NGRAM_MIXED_HEADER_BYTES];
    }
}

static bool read_mixed_ple_page(void *context, unsigned char *buffer, size_t bytes, uint64_t offset)
{
    struct mixed_ple_pages *p = context;
    const struct ple_bundle *target = p->target;
    const unsigned width = target->row_bytes / sizeof(*p->rows), group_rows = p->plan->group_rows;
    memset(buffer, 0, bytes);
    for (size_t at = 0; at < bytes; at += NGRAM_FILE_BLOCK) {
        while (p->layer + 1 < target->layer_count && offset + at >= target->layers[p->layer + 1].offset) ++p->layer;
        const unsigned l = p->layer;
        const struct ple_mixed_layer *layer = p->plan->layers + l;
        const uint64_t block = (offset + at - target->layers[l].offset) / NGRAM_FILE_BLOCK;
        unsigned char *out = buffer + at;
        if (block < ngram_mixed_header_blocks(layer->groups)) {
            write_mixed_header(layer, group_rows, block, out);
            ngram_compact_block_tag(NGRAM_PLE_MIXED, width, out + NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES);
            continue;
        }
        const uint32_t *first = p->first[l];
        uint64_t lo = 0, hi = layer->groups - 1;  // the last group that starts at or before this block
        while (lo < hi) {
            const uint64_t mid = (lo + hi + 1) / 2;
            if (first[mid] <= block) lo = mid;
            else hi = mid - 1;
        }
        const unsigned format = layer->format[lo], record = ngram_record_bytes(format, target->row_bytes);
        const unsigned slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / record;
        const uint64_t row = lo * group_rows + (block - first[lo]) * slots, end = (lo + 1) * group_rows;
        const uint64_t last = end < layer->rows ? end : layer->rows;
        const unsigned n = last - row < slots ? (unsigned)(last - row) : slots;
        if (!ngram_read_all(p->fd, p->rows, (size_t)n * target->row_bytes,
                            (off_t)(p->source->layers[l].offset + row * target->row_bytes))) return false;
        for (unsigned i = 0; i < n; ++i)
            if (!ngram_pack_row(p->rows + (size_t)i * width, format, width, out + (size_t)i * record)) return false;
        ngram_compact_block_tag(format, width, out + NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES);
    }
    return true;
}

struct ple_bundle compact_ple_bundle_mixed(const struct ple_bundle *source, int fd, const char *output,
                                           const struct ple_mixed_plan *plan, char file_sha256[65])
{
    check(source->format == NGRAM_PLE_BF16 && source->layer_count == plan->layer_count && plan->group_rows &&
          ngram_record_bytes(NGRAM_PLE_INT4, source->row_bytes) &&
          ngram_file_size(fd, source->payload, ngram_index_bytes(source->payload)),
          "PLE: mixed export requires a sealed BF16 source, rows of 4 to 128 values in groups of four and a plan for its layers");
    struct ple_bundle target = {.row_bytes = source->row_bytes, .layer_count = source->layer_count, .format = NGRAM_PLE_MIXED,
        .layers = checked_malloc((size_t)source->layer_count * sizeof(*target.layers))};
    uint32_t **first = checked_malloc((size_t)source->layer_count * sizeof(*first));
    for (unsigned l = 0; l < target.layer_count; ++l) {
        const struct ple_bundle_layer *src = &source->layers[l];
        const struct ple_mixed_layer *layer = &plan->layers[l];
        first[l] = checked_malloc(layer->groups * sizeof(**first));
        check(layer->rows == src->rows, "PLE: mixed plan rows differ from layer %u", src->layer);
        const uint64_t blocks = ngram_mixed_layout(layer->format, layer->groups, layer->rows, plan->group_rows,
                                                   target.row_bytes, first[l]);
        check(blocks && blocks <= (uint64_t)(INT64_MAX - target.payload) / NGRAM_FILE_BLOCK, "PLE: invalid mixed plan for layer %u",
              src->layer);
        target.layers[l] = (struct ple_bundle_layer){src->layer, target.payload, src->rows};
        target.payload += blocks * NGRAM_FILE_BLOCK;
    }
    target.bytes = ple_file_bytes(target.payload);
    // The smallest record (ternary) fits the most rows in a block.
    const unsigned slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / ngram_record_bytes(NGRAM_PLE_TERNARY, source->row_bytes);
    struct mixed_ple_pages pages = {source, &target, plan, first, 0, fd, checked_malloc((size_t)slots * target.row_bytes)};
    const int out = open(output, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    check(out >= 0, "PLE: cannot stage mixed table %s: %s", output, strerror(errno));
    const bool ok = !ftruncate(out, (off_t)target.bytes) &&
                    export_ple_pages(out, &target, read_mixed_ple_page, &pages, true, true, file_sha256) && !fsync(out);
    for (unsigned l = 0; l < target.layer_count; ++l) free(first[l]);
    free(first), free(pages.rows);
    const int closed = close(out);
    check(ok && !closed, "PLE: cannot encode mixed table %s (unreadable source, write failure or value outside the codec range)", output);
    return target;
}

struct ple_bundle export_ple_bundle(const struct model *model, const char *path, struct file_hash **file_hash)
{
    if (file_hash) *file_hash = NULL;
    struct ple_bundle bundle = describe_ple_bundle(model->ple);
    if (!bundle.layer_count) return bundle;
    char *temporary = checked_malloc(strlen(path) + sizeof(".part.XXXXXX"));
    sprintf(temporary, "%s.part.XXXXXX", path);
    const int fd = mkstemp(temporary);
    check(fd >= 0, "PLE: cannot stage %s: %s", path, strerror(errno));
    (void)fcntl(fd, F_NOCACHE, 1);
    char file_hex[65];
    struct mapped_ple_pages source = {.model = model};
    bool ok = !ftruncate(fd, (off_t)bundle.bytes) &&
              export_ple_pages(fd, &bundle, read_mapped_ple_page, &source, true, true, file_hash ? file_hex : NULL) &&
              source.piece == model->ple->count && !source.used && !fsync(fd);
    // Keep an open descriptor across rename to attest the published inode and its post-rename timestamp.
    const int pin = ok && file_hash ? fcntl(fd, F_DUPFD_CLOEXEC, 0) : -1;
    if (file_hash && pin < 0) ok = false;
    if (close(fd)) ok = false;
    if (ok) ok = !rename(temporary, path);
    if (ok && file_hash) *file_hash = file_hash_record(pin, file_hex);
    if (pin >= 0) close(pin);
    if (!ok) unlink(temporary);
    free(temporary);
    check(ok, "PLE: cannot publish %s (source, write or sync failed)", path);
    return bundle;
}

// The standalone producer owns one staging file. A rejected shard or receipt removes the unpublished output.
static char *pending_ple;
static void discard_pending_ple(void)
{
    if (pending_ple) unlink(pending_ple);
}

static void copy_shard_ple(int output, int fd, const struct ple_manifest *manifest, const char *owner,
                           struct staged_ple_part *parts, unsigned char *buffer, size_t capacity)
{
    for (size_t j = 0; j < manifest->count; ++j) {
        struct staged_ple_part *part = parts + j;
        if (strcmp(part->owner, owner)) continue;
        const struct ple_extent *extent = manifest->parts + j;
        const uint64_t bytes = part->bytes;
        CC_SHA256_CTX hash;
        CC_SHA256_Init(&hash);
        for (uint64_t at = 0; at < bytes;) {
            const size_t n = bytes - at < capacity ? (size_t)(bytes - at) : capacity;
            check(ngram_read_all(fd, buffer, n, (off_t)(extent->offset + at)) &&
                  write_at(output, buffer, n, (off_t)(part->destination + at)),
                  "export-ple: cannot stage %s", extent->name);
            CC_SHA256_Update(&hash, buffer, (CC_LONG)n);
            at += n;
        }
        CC_SHA256_Final(part->digest, &hash);
        part->received = true;
    }
}

static void report_progressive_ple(const struct ple_bundle *bundle, const char *manifest_pin, const char *file_hex,
                                   const struct stat *status)
{
    printf("{\"event\":\"bundle\",\"schema\":1,\"producer\":\"c2si export-ple\",\"source_manifest_sha256\":\"%s\","
           "\"row_bytes\":%u,\"payload_bytes\":%" PRIu64 ",\"file_bytes\":%zu,\"allocated_bytes\":%" PRIu64
           ",\"file_sha256\":\"%s\",\"index_sha256\":\"",
           manifest_pin, bundle->row_bytes, bundle->payload, bundle->bytes, (uint64_t)status->st_blocks * 512, file_hex);
    for (unsigned i = 0; i < sizeof(bundle->digest); ++i) printf("%02x", bundle->digest[i]);
    fputs("\",\"layers\":[", stdout);
    for (unsigned i = 0; i < bundle->layer_count; ++i) {
        const struct ple_bundle_layer *layer = bundle->layers + i;
        printf("%s{\"layer\":%u,\"offset\":%" PRIu64 ",\"rows\":%" PRIu64 "}",
               i ? "," : "", layer->layer, layer->offset, layer->rows);
    }
    puts("]}");
    check(!ferror(stdout) && !fflush(stdout), "export-ple: cannot write receipt");
}

// The state directory and output must support a same-volume, exclusive rename.
struct ple_resume {
    int directory, lock, output_directory;
    bool published;
    const char *output_name;
    char payload[sizeof("bundle..part") + 64];
};

static int open_output_directory(const char *path)
{
    char *parent = path_sibling(path, ".");
    const int fd = open(parent, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    check(fd >= 0, "export-ple: cannot open directory %s: %s", parent, strerror(errno));
    free(parent);
    return fd;
}

static int open_resumed_ple(struct ple_resume *resume, const char *directory, const char *from, const char *pin,
                            const char *output, size_t bytes, struct stat *status)
{
    const bool start = !strcmp(from, "-");
    if (start && !mkdir(directory, 0700)) {
        const int parent = open_output_directory(directory);
        check(!fsync(parent) && !close(parent), "export-ple: cannot sync state directory creation");
    } else if (start) check(errno == EEXIST, "export-ple: cannot create staging state %s", directory);
    resume->directory = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    check(resume->directory >= 0, "export-ple: cannot open staging state %s", directory);
    resume->lock = openat(resume->directory, "lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
    struct stat lock_status;
    check(resume->lock >= 0 && !fstat(resume->lock, &lock_status) && S_ISREG(lock_status.st_mode) && lock_status.st_nlink == 1,
          "export-ple: invalid staging lock");
    check(!flock(resume->lock, LOCK_EX | LOCK_NB), "export-ple: staging state is already in use");
    snprintf(resume->payload, sizeof(resume->payload), "bundle.%s.part", pin);
    resume->output_directory = open_output_directory(output);
    const char *slash = strrchr(output, '/');
    resume->output_name = slash ? slash + 1 : output;
    const int flags = O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK;
    int staged = openat(resume->output_directory, resume->output_name, O_RDONLY | flags);
    const bool published = staged >= 0;
    if (published) check(!start, "export-ple: output %s must be a new file without a checkpoint", output);
    else {
        check(errno == ENOENT, "export-ple: cannot open output %s", output);
        staged = openat(resume->directory, resume->payload, O_RDWR | flags);
        if (staged < 0 && errno == ENOENT && start)
            staged = openat(resume->directory, resume->payload, O_RDWR | O_CREAT | O_EXCL | flags, 0600);
    }
    check(staged >= 0 && !fstat(staged, status) && S_ISREG(status->st_mode) && status->st_nlink == 1,
          "export-ple: cannot open the staged bundle");
    if (start && !status->st_size)
        check(!ftruncate(staged, (off_t)bytes) && !fstat(staged, status), "export-ple: cannot size staged %s", output);
    check(status->st_size == (off_t)bytes, "export-ple: staged bundle size differs from the pinned layout");
    resume->published = published;
    return staged;
}

static char *read_ple_checkpoint(int directory, const char *name, const char *pin, size_t maximum)
{
    struct stat status;
    const int fd = openat(directory, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && status.st_size > 0 &&
          (uint64_t)status.st_size <= maximum, "export-ple: missing or invalid staging checkpoint");
    const size_t size = (size_t)status.st_size;
    char *text = checked_malloc(size + 1), actual[65];
    check(ngram_read_all(fd, (unsigned char *)text, size, 0) && !close(fd), "export-ple: cannot read staging checkpoint");
    sha256_bytes((const uint8_t *)text, size, actual);
    check(!strcmp(pin, actual), "export-ple: staging checkpoint SHA-256 mismatch");
    check(!memchr(text, '\0', size), "export-ple: invalid staging checkpoint JSON");
    text[size] = '\0';
    return text;
}

static bool exact_number(const struct json *record, const char *key, uint64_t expected)
{
    char text[32];
    snprintf(text, sizeof(text), "%" PRIu64, expected);
    const struct json *value = json_get(record, key);
    return value && value->type == JSON_STRING && value->count == strlen(text) && !memcmp(value->string, text, value->count);
}

static void require_staged_extent(int fd, const struct staged_ple_part *part, unsigned char *buffer, size_t capacity)
{
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    for (uint64_t at = 0; at < part->bytes;) {
        const size_t n = part->bytes - at < capacity ? (size_t)(part->bytes - at) : capacity;
        check(ngram_read_all(fd, buffer, n, (off_t)(part->destination + at)), "export-ple: cannot read staged extent");
        CC_SHA256_Update(&hash, buffer, (CC_LONG)n);
        at += n;
    }
    unsigned char actual[NGRAM_DIGEST_BYTES];
    CC_SHA256_Final(actual, &hash);
    check(!memcmp(actual, part->digest, sizeof(actual)), "export-ple: acknowledged staging extent changed at byte %" PRIu64,
          part->destination);
}

static size_t restore_ple_checkpoint(const struct ple_resume *resume, const char *pin, const char *from,
                                     const struct stat *status, int staged, struct staged_ple_part *parts, size_t count,
                                     unsigned char *buffer, size_t capacity)
{
    if (!strcmp(from, "-")) return 0;
    check(strlen(from) == 64 && strspn(from, "0123456789abcdef") == 64, "export-ple: invalid checkpoint pin");
    check(count <= (SIZE_MAX - 512) / 256, "export-ple: staging checkpoint too large");
    char name[sizeof(".json") + 64];
    snprintf(name, sizeof(name), "%s.json", from);
    char *text = read_ple_checkpoint(resume->directory, name, from, 512 + 256 * count);
    const char *error = NULL;
    struct json *record = json_parse(text, &error);
    const struct json *list = record ? json_get(record, "parts") : NULL;
    check(record && record->type == JSON_OBJECT && json_number(record, "schema", -1) == 1 && list &&
          list->type == JSON_ARRAY && list->count && list->count <= count, "export-ple: invalid staging checkpoint");
    const struct json *manifest = json_get(record, "source_manifest_sha256");
    check(manifest && manifest->type == JSON_STRING && manifest->count == 64 && !memcmp(manifest->string, pin, 64),
          "export-ple: staging checkpoint source manifest differs");
    check(exact_number(record, "device", (uint64_t)status->st_dev) &&
          exact_number(record, "inode", (uint64_t)status->st_ino) &&
          exact_number(record, "file_bytes", (uint64_t)status->st_size), "export-ple: staged bundle identity differs");
    struct file_hash *version = file_hash_record(staged, from);
    char proof[65];
    for (size_t i = 0; i < list->count; ++i) {
        const struct json *item = list->items + i;
        const double j = json_number(item, "part", -1);
        check(j >= 0 && j < count && (size_t)j == j && !parts[(size_t)j].received,
              "export-ple: invalid or duplicate staging checkpoint part");
        struct staged_ple_part *part = parts + (size_t)j;
        const struct json *digest = json_get(item, "sha256");
        check(exact_number(item, "offset", part->destination) && exact_number(item, "bytes", part->bytes) &&
              digest && digest->type == JSON_STRING && digest->count == 64 &&
              strspn(digest->string, "0123456789abcdef") == 64, "export-ple: staging checkpoint extent differs");
        const char *hex = digest->string;
        for (size_t k = 0; k < sizeof(part->digest); ++k) {
            unsigned byte;
            check(sscanf(hex + 2 * k, "%2x", &byte) == 1, "export-ple: invalid staging extent digest");
            part->digest[k] = (unsigned char)byte;
        }
        // The final read-only seal checks already-published payload and index together.
        if (!resume->published) require_staged_extent(staged, part, buffer, capacity);
        part->received = true;
    }
    check(sha256_fd_cached(staged, proof, version), "export-ple: staged bundle changed during checkpoint verification");
    const size_t ingested = list->count;
    file_hash_free(version);
    json_free(record), free(text);
    return ingested;
}

static void save_ple_checkpoint(const struct ple_resume *resume, const char *pin, const struct stat *status,
                                const struct staged_ple_part *parts, size_t count, char hex[65])
{
    char *text = NULL;
    size_t bytes = 0;
    FILE *stream = open_memstream(&text, &bytes);
    check(stream, "export-ple: cannot write staging checkpoint");
    fprintf(stream, "{\"schema\":1,\"source_manifest_sha256\":\"%s\",\"device\":\"%" PRIu64
                    "\",\"inode\":\"%" PRIu64 "\",\"file_bytes\":\"%" PRIu64 "\",\"parts\":[",
            pin, (uint64_t)status->st_dev, (uint64_t)status->st_ino, (uint64_t)status->st_size);
    bool first = true;
    for (size_t j = 0; j < count; ++j) {
        const struct staged_ple_part *part = parts + j;
        if (!part->received) continue;
        fprintf(stream, "%s{\"part\":%zu,\"offset\":\"%" PRIu64 "\",\"bytes\":\"%" PRIu64 "\",\"sha256\":\"",
                first ? "" : ",", j, part->destination, part->bytes);
        for (size_t k = 0; k < sizeof(part->digest); ++k) fprintf(stream, "%02x", part->digest[k]);
        fputs("\"}", stream);
        first = false;
    }
    fputs("]}\n", stream);
    check(!ferror(stream) && !fclose(stream), "export-ple: cannot finish staging checkpoint");
    sha256_bytes((const uint8_t *)text, bytes, hex);
    char name[sizeof(".json") + 64];
    snprintf(name, sizeof(name), "%s.json", hex);
    const char *temporary = ".checkpoint.part";
    const int directory = resume->directory;
    check(!unlinkat(directory, temporary, 0) || errno == ENOENT, "export-ple: cannot replace unpublished checkpoint");
    const int fd = openat(directory, temporary, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    check(fd >= 0 && write_at(fd, (const unsigned char *)text, bytes, 0) && !fsync(fd) && !close(fd),
          "export-ple: cannot sync staging checkpoint");
    if (renameatx_np(directory, temporary, directory, name, RENAME_EXCL)) {
        check(errno == EEXIST, "export-ple: cannot publish staging checkpoint");
        // A crash after publication but before acknowledgement can reproduce the exact same checkpoint.
        char *previous = read_ple_checkpoint(directory, name, hex, bytes);
        check(!unlinkat(directory, temporary, 0), "export-ple: cannot remove redundant checkpoint");
        free(previous);
    }
    check(!fsync(directory), "export-ple: cannot sync staging checkpoint directory");
    free(text);
}

void export_ple_progressive(const char *layout, const char *pin, const char *source, const char *output,
                            const char *state, const char *from)
{
    char *receipt = path_join(layout, "shards.json"), *config_path = path_join(layout, "config.json");
    char *index_path = path_join(layout, "model.safetensors.index.json");
    struct json *record = read_pinned_json(receipt, pin, NULL);
    check(json_number(record, "schema", -1) == 1, "export-ple: unsupported source manifest schema");
    struct json *config = read_pinned_json(config_path, json_string(record, "config_sha256", ""), NULL);
    struct json *index = read_pinned_json(index_path, json_string(record, "index_sha256", ""), NULL);
    const struct json *shards = json_get(record, "shards"), *owners = json_get(index, "weight_map");
    struct ple_manifest manifest;
    read_ple_pinned_metadata(layout, index, shards, config, &manifest, NULL, NULL);
    check(manifest.count, "export-ple: source has no PLE tables");
    struct ple_bundle bundle = describe_ple_bundle(&manifest);
    struct staged_ple_part *parts = checked_malloc(manifest.count * sizeof(*parts));
    for (unsigned l = 0; l < bundle.layer_count; ++l) {
        uint64_t destination = bundle.layers[l].offset;
        for (unsigned k = 0; k < manifest.parts_per_layer; ++k) {
            const size_t j = (size_t)l * manifest.parts_per_layer + k;
            parts[j] = (struct staged_ple_part){.owner = json_string(owners, manifest.parts[j].name, ""),
                .destination = destination, .bytes = manifest.parts[j].rows * manifest.row_bytes};
            check(*parts[j].owner, "export-ple: no source shard for %s", manifest.parts[j].name);
            destination += parts[j].bytes;
        }
    }
    if (!source) {
        for (size_t j = 0; j < manifest.count; ++j) {
            bool seen = false;
            for (size_t k = 0; k < j && !seen; ++k) seen = !strcmp(parts[k].owner, parts[j].owner);
            if (!seen) fwrite(parts[j].owner, 1, strlen(parts[j].owner) + 1, stdout);
        }
        check(!ferror(stdout) && !fflush(stdout), "export-ple: cannot write dependencies");
    } else {
        struct stat status;
        struct ple_resume resume = {0};
        int staged;
        if (state) staged = open_resumed_ple(&resume, state, from, pin, output, bundle.bytes, &status);
        else {
            check(lstat(output, &status) && errno == ENOENT, "export-ple: output %s must be a new file", output);
            check(!atexit(discard_pending_ple), "export-ple: cannot register staging cleanup");
            pending_ple = checked_malloc(strlen(output) + sizeof(".part.XXXXXX"));
            sprintf(pending_ple, "%s.part.XXXXXX", output);
            staged = mkstemp(pending_ple);
            check(staged >= 0 && !ftruncate(staged, (off_t)bundle.bytes), "export-ple: cannot stage %s", output);
        }
        (void)fcntl(staged, F_NOCACHE, 1);
        enum { CHUNK = 1 << 20 };
        unsigned char *buffer = checked_malloc(CHUNK);
        size_t ingested = state ? restore_ple_checkpoint(&resume, pin, from, &status, staged, parts, manifest.count, buffer, CHUNK) : 0;
        check(!resume.published || ingested == manifest.count, "export-ple: published bundle needs a complete checkpoint");
        size_t capacity = 0;
        char *owner = NULL;
        ssize_t length;
        while ((length = getdelim(&owner, &capacity, '\0', stdin)) >= 0) {
            check(length > 1 && !owner[length - 1], "export-ple: expected a NUL-terminated source shard name");
            size_t needed = 0;
            for (size_t j = 0; j < manifest.count; ++j)
                needed += !parts[j].received && !strcmp(parts[j].owner, owner);
            check(needed, "export-ple: duplicate or unexpected shard %s", owner);
            const struct json *shard = json_get(shards, owner);
            char *path = path_join(source, owner);
            const char *source_sha = json_string(shard, "source_sha256", "");
            struct stat original;
            int fd;
            struct file_hash *proof = open_pinned_safetensors(path, source_sha, json_string(shard, "header_sha256", ""),
                                                            "shard", &fd, &original);
            check(json_number(shard, "file_bytes", -1) == (double)original.st_size,
                  "export-ple: source size differs from the pinned manifest for %s", owner);
            copy_shard_ple(staged, fd, &manifest, owner, parts, buffer, CHUNK);
            char verified[65];
            check(sha256_fd_cached(fd, verified, proof) && sha256_file_cached(path, verified, proof),
                  "export-ple: source shard changed during copy %s", owner);
            check(!close(fd), "export-ple: cannot close source %s", owner);
            file_hash_free(proof);
            check(!fsync(staged) && !fstat(staged, &status), "export-ple: cannot flush shard %s", owner);
            char checkpoint[65];
            if (state) {
                struct file_hash *version = file_hash_record(staged, source_sha);
                for (size_t j = 0; j < manifest.count; ++j)
                    if (!strcmp(parts[j].owner, owner)) require_staged_extent(staged, parts + j, buffer, CHUNK);
                check(sha256_fd_cached(staged, verified, version), "export-ple: staged bytes changed during acknowledgement");
                file_hash_free(version);
                save_ple_checkpoint(&resume, pin, &status, parts, manifest.count, checkpoint);
            }
            ingested += needed;
            printf("{\"event\":\"shard\",\"source_sha256\":\"%s\",\"source_file_bytes\":%" PRIu64
                   ",\"source_allocated_bytes\":%" PRIu64 ",\"parts\":%zu,\"bundle_file_bytes\":%zu,"
                   "\"bundle_allocated_bytes\":%" PRIu64,
                   source_sha, (uint64_t)original.st_size, (uint64_t)original.st_blocks * 512, ingested,
                   bundle.bytes, (uint64_t)status.st_blocks * 512);
            if (state) printf(",\"checkpoint_sha256\":\"%s\"", checkpoint);
            puts("}");
            check(!ferror(stdout) && !fflush(stdout), "export-ple: cannot acknowledge source shard");
            free(path);
        }
        check(!ferror(stdin) && ingested == manifest.count, "export-ple: input ended with missing table parts");
        free(owner), free(buffer);
        char file_hex[65];
        struct staged_ple_pages pages = {.fd = staged, .parts = parts, .count = manifest.count};
        struct file_hash *published_version = resume.published ? file_hash_record(staged, from) : NULL;
        char proof[65];
        check(export_ple_pages(staged, &bundle, read_staged_ple_page, &pages, false, !resume.published, file_hex) &&
              pages.next == pages.count && (resume.published ? sha256_fd_cached(staged, proof, published_version) : !fsync(staged)) &&
              !fstat(staged, &status) && status.st_size == (off_t)bundle.bytes,
              resume.published ? "export-ple: cannot verify published bundle index" : "export-ple: cannot seal bundle index");
        file_hash_free(published_version);
        json_free(read_pinned_json(receipt, pin, NULL));
        check(!close(staged), "export-ple: cannot close staged bundle");
        if (state) {
            struct stat named;
            const int directory_fd = resume.published ? resume.output_directory : resume.directory;
            const char *name = resume.published ? resume.output_name : resume.payload;
            check(!fstatat(directory_fd, name, &named, AT_SYMLINK_NOFOLLOW) && S_ISREG(named.st_mode) &&
                  named.st_dev == status.st_dev && named.st_ino == status.st_ino && named.st_size == status.st_size &&
                  named.st_mtimespec.tv_sec == status.st_mtimespec.tv_sec && named.st_mtimespec.tv_nsec == status.st_mtimespec.tv_nsec &&
                  named.st_ctimespec.tv_sec == status.st_ctimespec.tv_sec && named.st_ctimespec.tv_nsec == status.st_ctimespec.tv_nsec,
                  "export-ple: staged bundle changed before publication");
            if (!resume.published)
                check(!renameatx_np(resume.directory, resume.payload, resume.output_directory, resume.output_name, RENAME_EXCL) &&
                      !fsync(resume.output_directory) && !fsync(resume.directory), "export-ple: cannot publish %s", output);
            check(!close(resume.output_directory) && !close(resume.directory), "export-ple: cannot close staging directories");
        } else {
            check(!renamex_np(pending_ple, output, RENAME_EXCL), "export-ple: cannot publish %s", output);
            free(pending_ple), pending_ple = NULL;
        }
        report_progressive_ple(&bundle, pin, file_hex, &status);
        if (state) check(!close(resume.lock), "export-ple: cannot release staging lock");
    }
    free(parts), free(bundle.layers);
    ple_manifest_free(&manifest);
    json_free(index), json_free(config), json_free(record);
    free(receipt), free(config_path), free(index_path);
}
