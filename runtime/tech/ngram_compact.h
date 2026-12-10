#pragma once

#include "ngram_sidecar.h"

#include <math.h>

static inline void ngram_compact_block_tag(unsigned format, unsigned width, unsigned char tag[NGRAM_COMPACT_TAG_BYTES])
{
    tag[0] = 'P', tag[1] = 'L', tag[2] = (unsigned char)format, tag[3] = (unsigned char)width;
}

static inline void ngram_store_scale(_Float16 stored, unsigned char out[2])
{
    uint16_t bits;
    memcpy(&bits, &stored, sizeof(bits));
    out[0] = (unsigned char)bits;
    out[1] = (unsigned char)(bits >> 8);
}

// Ternary row: FP16 scale s, then five trits per byte (digit = value / s + 1, first trit lowest, unused trits 1).
// s starts at mean |x| and takes four rounds of "mean |x| over the values above s / 2"; |x| / s rounds half to even.
static inline bool ngram_pack_ternary(const float *values, float peak, unsigned count, unsigned char *out)
{
    if (peak > 65504.f) return false;
    double scale = 0;
    for (unsigned i = 0; i < count; ++i) scale += fabs((double)values[i]);
    scale /= count;
    for (unsigned pass = 0; scale && pass < 4; ++pass) {
        double sum = 0;
        unsigned n = 0;
        for (unsigned i = 0; i < count; ++i)
            if (fabs((double)values[i]) > scale / 2) sum += fabs((double)values[i]), ++n;
        scale = sum / n;
    }
    const _Float16 stored = peak ? (_Float16)fmax(scale, 0x1p-24) : 0;
    ngram_store_scale(stored, out);
    const float step = (float)stored;
    out += 2;
    for (unsigned i = 0; i < count; i += 5, ++out) {
        unsigned byte = 0, place = 1;
        for (unsigned j = 0; j < 5; ++j, place *= 3) {
            unsigned digit = 1;
            if (i + j < count && step && fabs((double)values[i + j]) / step > 0.5) digit = values[i + j] < 0 ? 0 : 2;
            byte += digit * place;
        }
        *out = (unsigned char)byte;
    }
    return true;
}

static inline bool ngram_pack_row(const uint16_t *source, unsigned format, unsigned count, unsigned char *out)
{
    const unsigned width = ngram_packed_bits(format);
    if ((!width && format != NGRAM_PLE_TERNARY) || !count || count > NGRAM_COMPACT_MAX_WIDTH || count % 4) return false;
    const unsigned mask = (1u << width) - 1, limit = mask / 2, bytes = width / 2;
    float values[NGRAM_COMPACT_MAX_WIDTH], peak = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t bits = (uint32_t)source[i] << 16;
        memcpy(values + i, &bits, sizeof(bits));
        if (!isfinite(values[i])) return false;
        peak = fmaxf(peak, fabsf(values[i]));
    }
    if (format == NGRAM_PLE_TERNARY) return ngram_pack_ternary(values, peak, count, out);
    if (peak > 65504.f * limit) return false;
    const _Float16 stored = peak ? (_Float16)fmax((double)peak / limit, 0x1p-24) : 0;
    ngram_store_scale(stored, out);
    const float scale = (float)stored;
    out += 2;
    unsigned samples[NGRAM_COMPACT_MAX_WIDTH];
    for (unsigned i = 0; i < count; ++i) {
        const float value = values[i];
        const double q = scale ? fmin(limit, fabs((double)value / scale)) : 0;
        unsigned magnitude = (unsigned)q;
        const double fraction = q - magnitude;
        magnitude += fraction > 0.5 || (fraction == 0.5 && (magnitude & 1));
        samples[i] = (value < 0 ? 0u - magnitude : magnitude) & mask;
    }
    if (width == 3) {  // a bit stream, least significant bit first: 4 samples take 12 bits
        uint32_t held = 0;
        unsigned have = 0;
        for (unsigned i = 0; i < count; ++i) {
            held |= samples[i] << have, have += 3;
            for (; have >= 8; have -= 8, held >>= 8) *out++ = (unsigned char)held;
        }
        if (have) *out = (unsigned char)held;
        return true;
    }
    for (unsigned i = 0; i < count; i += 4, out += bytes) {
        uint32_t word = 0;
        for (unsigned j = 0; j < 4; ++j) word |= samples[i + j] << (j * width);
        for (unsigned j = 0; j < bytes; ++j) out[j] = (unsigned char)(word >> (8 * j));
    }
    return true;
}

static inline bool ngram_unpack_row(const unsigned char *source, unsigned format, unsigned count, float *out)
{
    const unsigned width = ngram_packed_bits(format);
    if ((!width && format != NGRAM_PLE_TERNARY) || !count || count > NGRAM_COMPACT_MAX_WIDTH || count % 4) return false;
    const uint16_t bits = (uint16_t)source[0] | (uint16_t)source[1] << 8;
    _Float16 stored;
    memcpy(&stored, &bits, sizeof(stored));
    const float scale = (float)stored;
    if (!isfinite(scale) || scale < 0) return false;
    source += 2;
    if (format == NGRAM_PLE_TERNARY) {
        for (unsigned i = 0; i < count; i += 5, ++source) {
            unsigned byte = *source;
            if (byte > 242) return false;  // 3^5 - 1
            for (unsigned j = 0; j < 5 && i + j < count; ++j, byte /= 3) out[i + j] = scale * ((int)(byte % 3) - 1);
        }
        return true;
    }
    const unsigned range = 1u << width, bytes = width / 2;
    if (width == 3) {
        uint32_t held = 0;
        unsigned have = 0;
        for (unsigned i = 0; i < count; ++i, held >>= 3, have -= 3) {
            if (have < 3) held |= (uint32_t)*source++ << have, have += 8;
            const unsigned sample = held & (range - 1);
            out[i] = scale * ((int)sample - (sample >= range / 2 ? (int)range : 0));
        }
        return true;
    }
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
