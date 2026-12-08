#pragma once

#include "../reference/layer_source.h"

struct file_hash;
struct staged_lower_request {
    const struct model *model;
    const char *manifest, *widths, *output;
    const struct pinned_layer_options *options;
    struct file_hash *const *proofs;
    char *const *fragments;  // shard, digest, path triples
    size_t fragment_count;
};

// Standard input carries the pinned calibration receipts in embed, decoder, head order.
// The stage packages remain read-only. Publish the ordinary link inputs together in a new directory.
void write_staged_lower(const struct staged_lower_request *request);
