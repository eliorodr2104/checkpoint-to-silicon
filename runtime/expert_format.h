#pragma once

#include <stdbool.h>
#include <stddef.h>

// A scalar descriptor keeps the legacy width, including table widths. Version 1 stores a shared gate/up width
// and an independent down width, both affine 2–4 bit. Only expert extents carry the version tag.
#define EXPERT_PROJECTION_FORMAT_V1 256u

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

enum { EXPERT_ALIGN = 16384 };
#define EXPERT_LAYOUT_RECORD_BYTES 40
#define EXPERT_LAYOUT_MAGIC "C2SIEX01"

static inline bool expert_layout_padding(size_t extent)
{
    const size_t tail = extent % EXPERT_ALIGN;
    return tail && EXPERT_ALIGN - tail >= EXPERT_LAYOUT_RECORD_BYTES;
}
