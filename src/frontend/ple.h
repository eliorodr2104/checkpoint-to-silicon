#pragma once

#include "safetensors.h"

struct json;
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
// Loads and validates only the three I64 hash arrays for a stored layer. The caller supplies in-vocabulary token IDs.
void load_ple_hash(const struct ple_manifest *manifest, unsigned layer, struct ngram_hash_p *hash);
// The reference already has the source shards mapped. Read the bound I64 parameters and individual BF16 rows there.
void load_mapped_ple_hash(const struct model *model, unsigned layer, struct ngram_hash_p *hash);
const struct tensor *ple_mapped_part(const struct model *model, const struct ple_extent *extent);
void ple_manifest_free(struct ple_manifest *manifest);
