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
