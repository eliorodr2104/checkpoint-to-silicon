#pragma once

#include "../ir/model.h"

// Appends tensors from one mapped file. model_close releases this storage even without a composed model.
void read_safetensors_file(struct model *model, const char *path);
// Maps every checkpoint file of model->directory and appends its tensors to model->tensors.
void read_checkpoint(struct model *model);
