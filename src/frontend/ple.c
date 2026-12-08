// Bind a checkpoint's N-gram table and load only the small integer hash parameters it needs.
#include "ple.h"
#include "nvfp4.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../../runtime/tech/ngram_hash.h"
#include "../../runtime/tech/ngram_sidecar.h"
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

static bool export_ple_pages(const struct model *model, int output, struct ple_bundle *bundle, char *file_hex)
{
    enum { CHUNK = 1 << 20 };
    unsigned char *buffer = checked_malloc(CHUNK);
    unsigned char hashes[CHUNK / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES];
    size_t piece = 0, used = 0, available = 0;
    int input = -1;
    struct stat source = {0};
    CC_SHA256_CTX hash, file_hash;
    CC_SHA256_Init(&hash);
    if (file_hex) CC_SHA256_Init(&file_hash);
    bool ok = true;
    for (unsigned l = 0; l < bundle->layer_count && ok; ++l) {
        const struct ple_bundle_layer *layer = bundle->layers + l;
        const size_t bytes = (size_t)layer->rows * bundle->row_bytes;
        for (size_t at = 0; at < bytes && ok;) {
            const size_t n = bytes - at < CHUNK ? bytes - at : CHUNK;
            for (size_t got = 0; got < n && ok;) {
                const struct ple_extent *part = model->ple->parts + piece;
                if (!used) {
                    available = (size_t)part->rows * bundle->row_bytes;
                    input = ple_extent_fd(model, part, available);
                    if (input < 0 || fstat(input, &source) || !S_ISREG(source.st_mode) ||
                        source.st_size < 0 || part->offset > (uint64_t)source.st_size ||
                        available > (uint64_t)source.st_size - part->offset) { ok = false; break; }
                }
                const size_t take = available - used < n - got ? available - used : n - got;
                ok = ngram_read_all(input, buffer + got, take, (off_t)(part->offset + used));
                used += take, got += take;
                if (ok && used == available) {
                    struct stat after;
                    ok = !fstat(input, &after) && source.st_size == after.st_size &&
                         source.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec &&
                         source.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec &&
                         source.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec &&
                         source.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec;
                    ++piece, used = 0;
                }
            }
            if (!ok) break;
            size_t index = 0;
            for (size_t start = 0; start < n; start += NGRAM_FILE_BLOCK) {
                const unsigned length = (unsigned)(n - start < NGRAM_FILE_BLOCK ? n - start : NGRAM_FILE_BLOCK);
                CC_SHA256(buffer + start, length, hashes + index);
                index += NGRAM_DIGEST_BYTES;
            }
            const uint64_t pos = layer->offset + at;
            ok = write_at(output, buffer, n, (off_t)pos) &&
                 write_at(output, hashes, index, (off_t)(bundle->payload + pos / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES));
            CC_SHA256_Update(&hash, hashes, (CC_LONG)index);
            if (file_hex) CC_SHA256_Update(&file_hash, buffer, (CC_LONG)n);
            at += n;
        }
        if (file_hex && bytes % NGRAM_FILE_BLOCK) {
            static const unsigned char zeros[NGRAM_FILE_BLOCK];
            CC_SHA256_Update(&file_hash, zeros, (CC_LONG)(NGRAM_FILE_BLOCK - bytes % NGRAM_FILE_BLOCK));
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
    return ok && piece == model->ple->count && !used;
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
                                .layers = checked_malloc(manifest->layer_count * sizeof(*bundle.layers))};
    bundle.payload = ple_layout(manifest, bundle.layers);
    bundle.bytes = ple_file_bytes(bundle.payload);
    return bundle;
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
    bool ok = !ftruncate(fd, (off_t)bundle.bytes) &&
              export_ple_pages(model, fd, &bundle, file_hash ? file_hex : NULL) && !fsync(fd);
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
