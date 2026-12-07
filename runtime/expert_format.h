#pragma once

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
