#pragma once

#include "sequential.h"

struct file_hash;
struct layer_stage_request {
    const struct model *model;
    const struct application *application;
    struct rows rows;
    const char *manifest_pin, *plan, *previous, *output;
    struct ple_bundle_reader *ple;
    const char *ple_pin;
    struct file_hash *const *proofs;
    char *const *fragments;  // shard, digest, path triples
    size_t fragment_count;
};

// Publish carry.f32, codes.bin and receipt.json together. The request's files and model are borrowed.
void write_layer_stage(const struct layer_stage_request *request);
