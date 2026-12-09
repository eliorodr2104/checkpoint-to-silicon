#pragma once

#include "../ir/model.h"

// Appends tensors from one mapped file. model_close releases this storage even without a composed model.
void read_safetensors_file(struct model *model, const char *path);
// Maps every checkpoint file of model->directory and appends its tensors to model->tensors.
void read_checkpoint(struct model *model);

// Visits checked metadata without mapping or reading tensor payloads. tensor->data is NULL. The descriptor and
// source path are valid only during the call. offset is byte-relative to the source file, including its header.
typedef void (*safetensors_metadata_fn)(void *context, const struct tensor *tensor, const char *path, uint64_t offset);
size_t read_checkpoint_metadata(const char *directory, safetensors_metadata_fn visit, void *context);

struct json;
struct file_hash;
struct stat;
// Verify the contents and optionally the original header of the returned open descriptor.
struct file_hash *open_pinned_safetensors(const char *path, const char *expected, const char *header_pin, const char *kind,
                                         int *opened, struct stat *status);
struct json *read_pinned_json(const char *path, const char *sha256, size_t *bytes);
// Read the original headers and pinned file sizes from a layer-major staging directory.
size_t read_pinned_headers(const char *directory, const struct json *index, const struct json *shards,
                           safetensors_metadata_fn visit, void *context);
// Fill shards->count digests in the same first-use order as loading the original checkpoint.
size_t read_pinned_shard_hashes(const struct json *index, const struct json *shards, char (*hashes)[65]);
// Append mapped, verified subset tensors and keep their file pinned in model. Caller rechecks the returned proof
// before publishing results and frees it separately from model_close.
struct file_hash *read_pinned_fragment(struct model *model, const char *path, const char *expected,
                                      const char *shard, const char *source);

// Read a pinned safetensors file whose source/range identities are authenticated separately.
struct file_hash *read_pinned_tensor_file(struct model *model, const char *path, const char *expected);

struct shard_output {
    const char *path;
    char *const *names;
    size_t count;
    uint64_t bytes;
    char sha256[65];
};
// Authenticate one indexed source and write each ordered group as an independent safetensors fragment.
void extract_checkpoint_groups(const char *index, const char *shard, const char *expected,
                              struct shard_output *outputs, size_t groups);
// Extract one ordered tensor group and return its byte size and digest.
uint64_t extract_checkpoint_shard(const char *index, const char *shard, const char *expected, const char *output,
                                  char *const *names, size_t count, char fragment_sha[65]);
