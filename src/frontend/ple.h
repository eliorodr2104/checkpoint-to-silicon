#pragma once

#include "safetensors.h"

struct json;
struct file_hash;
struct ngram_hash_p;
struct ple_layer;

// The BF16 table's parts in (stored layer, numeric piece) order. Offsets include the safetensors header.
struct ple_extent { char *path, *name; uint64_t offset, rows; unsigned layer, piece; };
struct ple_manifest {
    struct ple_extent *parts;
    struct ple_layer *layers;
    size_t count, layer_count;
    unsigned row_bytes, parts_per_layer, order, heads_per, vocab, eos;
};

// Validates the checkpoint metadata, and binds PLE parts when the config declares enabled PLE layers.
// A caller can consume the other tensor descriptors during the same scan through visit.
size_t read_ple_checkpoint_metadata(const char *directory, const struct json *config, struct ple_manifest *manifest,
                                    safetensors_metadata_fn visit, void *context);
size_t read_ple_pinned_metadata(const char *directory, const struct json *index, const struct json *shards,
                                const struct json *config, struct ple_manifest *manifest,
                                safetensors_metadata_fn visit, void *context);
void ple_layer_dependencies(const struct ple_manifest *manifest, unsigned layer,
                            void (*visit)(void *, const char *, bool table), void *context);
// Loads and validates only the three I64 hash arrays for a stored layer. The caller supplies in-vocabulary token IDs.
void load_ple_hash(const struct ple_manifest *manifest, unsigned layer, struct ngram_hash_p *hash);
// The reference already has the source shards mapped. Read the bound I64 parameters and individual BF16 rows there.
void load_mapped_ple_hash(const struct model *model, unsigned layer, struct ngram_hash_p *hash);
const struct tensor *ple_mapped_part(const struct model *model, const struct ple_extent *extent);
// Retain the table parts and parameter tensors for stored layers below the cut.
void ple_manifest_cut(struct ple_manifest *manifest, unsigned layers);
void ple_manifest_free(struct ple_manifest *manifest);

struct ple_bundle {
    size_t bytes;
    uint64_t payload;
    unsigned row_bytes, layer_count, format;
    struct ple_bundle_layer { unsigned layer; uint64_t offset, rows; } *layers;
    unsigned char digest[32];
};
// Canonical on-disk extents, also used to check a receipt before opening its table.
// The caller owns layers. The digest is populated by the exporter.
struct ple_bundle describe_ple_bundle(const struct ple_manifest *manifest);
// Publish ordered BF16 layer extents and their authenticated block index, without materializing the embeddings.
// A caller owns the returned layers array and emits the layout and digest in the schedule.
size_t ple_bundle_bytes(const struct ple_manifest *manifest);
// With file_hash, also return the digest of the complete published file. The caller frees it.
struct ple_bundle export_ple_bundle(const struct model *model, const char *path, struct file_hash **file_hash);
// Re-encode an already authenticated canonical BF16 sidecar on the supplied descriptor.
struct ple_bundle compact_ple_bundle(const struct ple_bundle *source, int fd, const char *output,
                                     unsigned bits, char file_sha256[65]);
// Source root NULL lists the table shards. Optionally keep durable state and resume from a pinned checkpoint or "-".
void export_ple_progressive(const char *layout, const char *pin, const char *source, const char *output,
                            const char *state, const char *from);
