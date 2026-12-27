// The checkpoint's draft head (composition.h, draft) lowered to a sidecar the runtime maps: its small weights as the
// checkpoint stores them, its norm weights with the stored 1 + w applied, and its experts rounded to group-wise integers.
// Deterministic: the same checkpoint and bits give the same bytes.
#pragma once

#include <stddef.h>
#include <stdint.h>

// Text header (magic line, "param NAME VALUE" lines, "tensor NAME DTYPE ROWS COLUMNS OFFSET BYTES" lines, "end"), padded to
// a page, then the tensors at page-aligned offsets. dtypes: f32, bf16, q4g32 / q8g32 (expert matrices: f16 scales
// rows x columns/32, then codes). bits: 4 or 8, the experts' width.
//
// An Inkling checkpoint with a DSpark drafter instead gives a packed DSpark sidecar (frontend/dspark.h; bits: 4): the
// safetensors file to install as DIR/mtp.safetensors next to its config.json. OUTPUT must not exist, so the BF16 original
// cannot be overwritten. Only the drafter's own files are read.
void draft_pack(const char *model_directory, const char *output, unsigned bits);
// Internal group32 linear matrices additionally support symmetric Q3 and three levels in two bits.
void *draft_quantize(const float *w, size_t rows, size_t columns, unsigned bits, size_t *bytes);

// Relative squared reconstruction error with the actual FP16 scales.
double draft_error(const float *weights, size_t count, unsigned bits);
// Lowest supported group32 width within the sampled relative RMS budget.
unsigned draft_width(const float *weights, size_t count, double tolerance);
// Q3 tail in the same 64-column affine layout as the target head.
void draft_head_pack3(uint8_t *dst, const float *block, unsigned n, unsigned width);
