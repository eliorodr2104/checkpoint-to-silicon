#pragma once

#include "ngram_sidecar.h"

#include <math.h>

static inline void ngram_compact_block_tag(unsigned format, unsigned width, unsigned char tag[NGRAM_COMPACT_TAG_BYTES])
{
    tag[0] = 'P', tag[1] = 'L', tag[2] = (unsigned char)format, tag[3] = (unsigned char)width;
}

static inline bool ngram_pack_row(const uint16_t *source, unsigned format, unsigned count, unsigned char *out)
{
    const unsigned width = ngram_packed_bits(format);
    if (!width || !count || count > NGRAM_COMPACT_MAX_WIDTH || count % 4) return false;
    const unsigned mask = (1u << width) - 1, limit = mask / 2, bytes = width / 2;
    float values[NGRAM_COMPACT_MAX_WIDTH], peak = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t bits = (uint32_t)source[i] << 16;
        memcpy(values + i, &bits, sizeof(bits));
        if (!isfinite(values[i])) return false;
        peak = fmaxf(peak, fabsf(values[i]));
    }
    if (peak > 65504.f * limit) return false;
    const _Float16 stored = peak ? (_Float16)fmax((double)peak / limit, 0x1p-24) : 0;
    uint16_t bits;
    memcpy(&bits, &stored, sizeof(bits));
    out[0] = (unsigned char)bits;
    out[1] = (unsigned char)(bits >> 8);
    const float scale = (float)stored;
    out += 2;
    for (unsigned i = 0; i < count; i += 4, out += bytes) {
        uint32_t word = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const float value = values[i + j];
            const double q = scale ? fmin(limit, fabs((double)value / scale)) : 0;
            unsigned magnitude = (unsigned)q;
            const double fraction = q - magnitude;
            magnitude += fraction > 0.5 || (fraction == 0.5 && (magnitude & 1));
            const unsigned sample = value < 0 ? 0u - magnitude : magnitude;
            word |= (sample & mask) << (j * width);
        }
        for (unsigned j = 0; j < bytes; ++j) out[j] = (unsigned char)(word >> (8 * j));
    }
    return true;
}

static inline bool ngram_unpack_row(const unsigned char *source, unsigned format, unsigned count, float *out)
{
    const unsigned width = ngram_packed_bits(format);
    if (!width || !count || count > NGRAM_COMPACT_MAX_WIDTH || count % 4) return false;
    const uint16_t bits = (uint16_t)source[0] | (uint16_t)source[1] << 8;
    _Float16 stored;
    memcpy(&stored, &bits, sizeof(stored));
    const float scale = (float)stored;
    if (!isfinite(scale) || scale < 0) return false;
    source += 2;
    const unsigned range = 1u << width, bytes = width / 2;
    for (unsigned i = 0; i < count; i += 4, source += bytes) {
        uint32_t word = 0;
        for (unsigned j = 0; j < bytes; ++j) word |= (uint32_t)source[j] << (8 * j);
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned sample = (word >> (j * width)) & (range - 1);
            out[i + j] = scale * ((int)sample - (sample >= range / 2 ? (int)range : 0));
        }
    }
    return true;
}
