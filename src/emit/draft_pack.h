// The checkpoint's draft head (composition.h, draft) lowered to a sidecar the runtime maps: its small weights as the
// checkpoint stores them, its norm weights with the stored 1 + w applied, and its experts rounded to group-wise integers.
// Deterministic: the same checkpoint and bits give the same bytes.
#pragma once

#include <stddef.h>

// Text header (magic line, "param NAME VALUE" lines, "tensor NAME DTYPE ROWS COLUMNS OFFSET BYTES" lines, "end"), padded to
// a page, then the tensors at page-aligned offsets. dtypes: f32, bf16, q4g32 / q8g32 (expert matrices: f16 scales
// rows x columns/32, then codes). bits: 4 or 8, the experts' width.
void draft_pack(const char *model_directory, const char *output, unsigned bits);
