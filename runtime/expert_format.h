#pragma once

#include <stdbool.h>
#include <stddef.h>

// A scalar descriptor keeps the legacy width (0 pruned, 1 ternary, 2-4 affine, table widths). A projection descriptor is
// EXPERT_PROJECTION_FORMAT_V1 | down << 5 | gate: gate and up share bits 0-4, down is bits 5-7; equal widths collapse.
#define EXPERT_PROJECTION_FORMAT_V1 256u
// Width 1 in a projection is a ternary matrix: base-3 in the expert file, 2-bit codes after the read, never in the
// mapped prefix. A plan or sidecar with one is version 2; all-affine projections stay version 1, unchanged.
#define EXPERT_PROJECTION_FORMAT_V2 2u

static inline unsigned expert_projection_v1(unsigned gate, unsigned down)
{
    return gate == down ? gate : EXPERT_PROJECTION_FORMAT_V1 | (down << 5) | gate;
}

static inline unsigned expert_gate_width(unsigned format)
{
    return format & EXPERT_PROJECTION_FORMAT_V1 ? format & 31u : format;
}

static inline unsigned expert_down_width(unsigned format)
{
    return format & EXPERT_PROJECTION_FORMAT_V1 ? (format >> 5) & 7u : format;
}

// Whether a matrix of the format is ternary (a scalar 1 too), and the version a projection needs: 0 not a projection.
static inline bool expert_has_ternary(unsigned format)
{
    return format != 0 && (expert_gate_width(format) == 1 || expert_down_width(format) == 1);
}

static inline unsigned expert_projection_version(unsigned format)
{
    return !(format & EXPERT_PROJECTION_FORMAT_V1) ? 0 : expert_has_ternary(format) ? EXPERT_PROJECTION_FORMAT_V2 : 1;
}

// The layout the kernels read: a ternary matrix runs as 2-bit codes.
static inline unsigned expert_compute_format(unsigned format)
{
    if (!(format & EXPERT_PROJECTION_FORMAT_V1)) return format == 1 ? 2 : format;
    const unsigned gate = expert_gate_width(format), down = expert_down_width(format);
    return expert_projection_v1(gate == 1 ? 2 : gate, down == 1 ? 2 : down);
}

enum { EXPERT_ALIGN = 16384 };
#define EXPERT_LAYOUT_RECORD_BYTES 40
#define EXPERT_LAYOUT_MAGIC "C2SIEX01"

static inline bool expert_layout_padding(size_t extent)
{
    const size_t tail = extent % EXPERT_ALIGN;
    return tail && EXPERT_ALIGN - tail >= EXPERT_LAYOUT_RECORD_BYTES;
}
