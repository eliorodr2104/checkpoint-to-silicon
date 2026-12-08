#include "ple_bundle.h"

#include "../common/json.h"
#include "../frontend/ple.h"
#include "../../runtime/tech/ngram.c"
#include "../../runtime/tech/ngram_compact.h"
#include "ple_codec.h"

struct ple_bundle_reader {
    struct ple_bundle layout;
    struct ngram_table table;
    unsigned preview_format;
    struct ple_codec preview_codec;
};

struct ple_bundle_reader *ple_bundle_reader_open(const struct ple_manifest *manifest, const char *bundle,
                                                const char *receipt, const char *receipt_sha256,
                                                const char *source_manifest_sha256)
{
    struct json *record = read_pinned_json(receipt, receipt_sha256, NULL);
    check(json_number(record, "schema", -1) == 1 && *json_string(record, "producer", "") &&
          !strcmp(json_string(record, "source_manifest_sha256", ""), source_manifest_sha256),
          "PLE: receipt does not identify this source manifest");
    struct ple_bundle layout = describe_ple_bundle(manifest);
    const struct json *layers = json_get(record, "layers");
    check(layout.layer_count && layers && layers->type == JSON_ARRAY && layers->count == layout.layer_count &&
          json_number(record, "row_bytes", -1) == (double)layout.row_bytes &&
          json_number(record, "payload_bytes", -1) == (double)layout.payload,
          "PLE: receipt geometry does not match the canonical layout");
    const char *hex = json_string(record, "index_sha256", "");
    check(strlen(hex) == 2 * NGRAM_DIGEST_BYTES && ngram_decode_digest(hex, layout.digest),
          "PLE: invalid receipt index SHA-256");
    struct ngram_part *parts = checked_malloc(layout.layer_count * sizeof(*parts));
    for (unsigned i = 0; i < layout.layer_count; ++i) {
        const struct ple_bundle_layer *layer = layout.layers + i;
        const struct json *entry = layers->items + i;
        check(json_number(entry, "layer", -1) == layer->layer && json_number(entry, "offset", -1) == (double)layer->offset &&
              json_number(entry, "rows", -1) == (double)layer->rows,
              "PLE: receipt extent does not match canonical layer %u", layer->layer);
        parts[i] = (struct ngram_part){bundle, (off_t)layer->offset, layer->rows};
    }
    struct ple_bundle_reader *reader = checked_malloc(sizeof(*reader));
    reader->layout = layout;
    reader->preview_format = 0;
    reader->preview_codec = (struct ple_codec){0};
    check(ngram_open_published(&reader->table, parts, layout.layer_count, layout.row_bytes, NGRAM_PUBLISHED_ROUND,
                               layout.payload, layout.digest), "PLE: missing, truncated or unauthenticated bundle %s", bundle);
    free(parts), json_free(record);
    return reader;
}

void ple_bundle_reader_preview(struct ple_bundle_reader *reader, unsigned bits)
{
    const unsigned format = ngram_format_from_bits(bits);
    check(!reader->preview_codec.kind && format && ngram_record_bytes(format, reader->layout.row_bytes),
          "PLE: unsupported uniform preview row geometry or incompatible codec");
    reader->preview_format = format;
}

void ple_bundle_reader_preview_plan(struct ple_bundle_reader *reader, const struct ple_codec *codec)
{
    check(!reader->preview_format && ple_codec_row_bytes(codec) &&
          (size_t)codec->row_values * sizeof(uint16_t) == reader->layout.row_bytes,
          "PLE: preview plan does not match the bundle rows");
    reader->preview_codec = *codec;
}

struct ple_bundle_stats ple_bundle_reader_stats(const struct ple_bundle_reader *reader)
{
    if (!reader) return (struct ple_bundle_stats){0};
    const struct ngram_table *table = &reader->table;
    return (struct ple_bundle_stats){ngram_index_bytes(reader->layout.payload), table->stats.rows,
                                     table->stats.reads, table->stats.bytes};
}

const struct ple_bundle *ple_bundle_reader_layout(const struct ple_bundle_reader *reader)
{
    return reader ? &reader->layout : NULL;
}

void ple_bundle_reader_close(struct ple_bundle_reader *reader)
{
    if (!reader) return;
    ngram_close(&reader->table);
    free(reader->layout.layers), free(reader);
}

float *ple_bundle_features(struct ple_bundle_reader *reader, const struct model *model, unsigned layer,
                           const uint32_t *ids, unsigned tokens)
{
    unsigned at = 0;
    while (at < reader->layout.layer_count && reader->layout.layers[at].layer != layer) ++at;
    check(at < reader->layout.layer_count && tokens, "PLE: invalid row or no bundle extent for layer %u", layer);
    struct ngram_hash_p hash;
    load_mapped_ple_hash(model, layer, &hash);
    const unsigned heads = (hash.order - 1) * hash.heads_per;
    const size_t columns = reader->layout.row_bytes / sizeof(uint16_t), stride = heads * columns;
    size_t bytes;
    check(!__builtin_mul_overflow((size_t)tokens, stride * sizeof(float), &bytes), "PLE: feature size overflow");
    float *features = checked_malloc(bytes);
    const unsigned cap = tokens < NGRAM_PUBLISHED_TOKENS ? tokens : NGRAM_PUBLISHED_TOKENS;
    uint16_t *packed = checked_malloc((size_t)cap * stride * sizeof(*packed));
    uint64_t rows[NGRAM_PUBLISHED_TOKENS * NGRAM_MAX_HEADS];
    uint32_t context[NGRAM_MAX_ORDER - 1];
    ngram_hash_reset(&hash, context);
    const uint64_t base = reader->table.extents[at].first;
    for (unsigned first = 0; first < tokens;) {
        const unsigned n = tokens - first < cap ? tokens - first : cap;
        ngram_hash_rows(&hash, context, ids + first, n, rows);
        for (unsigned i = 0; i < n * heads; ++i) {
            check(rows[i] < reader->layout.layers[at].rows, "PLE: hash row outside layer %u", layer);
            rows[i] += base;
        }
        check(ngram_fetch(&reader->table, rows, n * heads, packed), "PLE: unreadable or unauthenticated table block");
        float *out = features + (size_t)first * stride;
        if (reader->preview_codec.kind) {
            for (unsigned r = 0; r < n * heads; ++r) {
                const size_t start = (size_t)r * columns;
                check(ple_codec_preview(&reader->preview_codec, packed + start, out + start),
                      "PLE: row cannot be represented in the preview plan");
            }
        } else if (reader->preview_format) {
            unsigned char encoded[2 + NGRAM_COMPACT_MAX_WIDTH];
            for (unsigned r = 0; r < n * heads; ++r) {
                const size_t start = (size_t)r * columns;
                check(ngram_pack_row(packed + start, reader->preview_format, (unsigned)columns, encoded) &&
                      ngram_unpack_row(encoded, reader->preview_format, (unsigned)columns, out + start),
                      "PLE: row cannot be represented in the preview format");
            }
        } else ngram_widen(packed, (size_t)n * stride, out);
        first += n;
    }
    free(packed);
    return features;
}
