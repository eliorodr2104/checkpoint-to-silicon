#pragma once

#include "safetensors.h"

struct json;

// The BF16 table's parts in (stored layer, numeric piece) order. Offsets include the safetensors header.
struct ple_extent { char *path; uint64_t offset, rows; unsigned layer, piece; };
struct ple_manifest {
    struct ple_extent *parts;
    size_t count;
    unsigned row_bytes, parts_per_layer;
};

// Validates the checkpoint metadata, and binds PLE parts when the config declares enabled PLE layers.
// A caller can consume the other tensor descriptors during the same scan through visit.
size_t read_ple_checkpoint_metadata(const char *directory, const struct json *config, struct ple_manifest *manifest,
                                    safetensors_metadata_fn visit, void *context);
void ple_manifest_free(struct ple_manifest *manifest);
