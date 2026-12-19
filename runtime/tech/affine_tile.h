#pragma once

#define TILE_TOKENS 8  // tokens per kernel call: a block is processed in slices of up to 8 tokens
struct activations {
    unsigned cols, tokens;
    bool residual;
    int8_t q[BLOCK][MAX_COLS], r[BLOCK][MAX_COLS];
    float scale[BLOCK][MAX_COLS / QUANT_GROUP], sums[BLOCK][MAX_COLS / QUANT_GROUP];
    float rest[BLOCK][MAX_COLS / QUANT_GROUP];  // sum of the rounding errors x - scale * q of the group
};
// Without the residual plane the rounding error e enters the product as sum(c * e). With c = m + (c - m),
// m the middle code (2^bits - 1) / 2, the part m * sum(e) is exact from the group's error sum and costs one
// multiply-add; only sum((c - m) * e) is lost, about a quarter of the error for uniform codes.
#ifndef CENTERED_CORRECTION
#define CENTERED_CORRECTION 1
#endif

// Columns [c0, c1) of token t, x its whole row: c0 and c1 on rotation-block boundaries, so a pool unit can prepare
// its own columns (the same operations as rotate_input, so the result does not depend on the split).
static void prepare_span(struct activations *in, const float *x, unsigned t, unsigned c0, unsigned c1)
{
    unsigned block;
    const signed char *signs;
    rotation_of(in->cols, &block, &signs);
    float rotated[MAX_COLS];
    memcpy(rotated, x + c0, (c1 - c0) * sizeof(float));
    hadamard(rotated, c1 - c0, block);
    const float unit = 1.0f / sqrtf((float)block);
    for (unsigned i = 0; i < c1 - c0; ++i) rotated[i] *= unit * signs[c0 + i];
    const bool residual = in->residual;
    for (unsigned g = c0 / QUANT_GROUP; g < c1 / QUANT_GROUP; ++g) {
        const float *v = rotated + g * QUANT_GROUP - c0;
        float32x4_t peak = vdupq_n_f32(0), sum = peak;
        for (unsigned j = 0; j < QUANT_GROUP; j += 4) {
            float32x4_t a = vld1q_f32(v + j);
            peak = vmaxq_f32(peak, vabsq_f32(a));
            sum = vaddq_f32(sum, a);
        }
        float top = vmaxvq_f32(peak), scale = top > 0 ? top / 127 : 1;
        float32x4_t inverse = vdupq_n_f32(1 / scale), fine = vdupq_n_f32(254), lost = vdupq_n_f32(0);
        for (unsigned j = 0; j < QUANT_GROUP; j += 16) {
            int32x4_t i[4], f[4];
            for (unsigned k = 0; k < 4; ++k) {
                float32x4_t a = vmulq_f32(vld1q_f32(v + j + 4 * k), inverse);
                i[k] = vcvtnq_s32_f32(a);
                lost = vaddq_f32(lost, vsubq_f32(a, vcvtq_f32_s32(i[k])));
                f[k] = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(a, vcvtq_f32_s32(i[k])), fine));
            }
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i[0]), vqmovn_s32(i[1]));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i[2]), vqmovn_s32(i[3]));
            vst1q_s8(in->q[t] + g * QUANT_GROUP + j, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
            if (!residual) continue;
            h0 = vcombine_s16(vqmovn_s32(f[0]), vqmovn_s32(f[1]));
            h1 = vcombine_s16(vqmovn_s32(f[2]), vqmovn_s32(f[3]));
            vst1q_s8(in->r[t] + g * QUANT_GROUP + j, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
        in->scale[t][g] = scale;
        in->sums[t][g] = vaddvq_f32(sum);
        in->rest[t][g] = scale * vaddvq_f32(lost);
    }
}

static void quant_prepare(struct activations *in, const float *x, unsigned cols, unsigned tokens, bool residual)
{
    check(cols % QUANT_GROUP == 0 && cols <= MAX_COLS && tokens && tokens <= BLOCK, "invalid quantized input");
    in->cols = cols;
    in->tokens = tokens;
    in->residual = residual;
    for (unsigned t = 0; t < tokens; ++t) prepare_span(in, x + (size_t)t * cols, t, 0, cols);
}

// Quantized matrices are stored in tiles of 4 rows: the 4 FP16 row units, then per group of 64 columns the 4 scale
// codes and the 4 zeros (8 bytes), then the 4 row payloads interleaved in chunks of 4 bytes (chunk k of row r at
// 8 + 16 k + 4 r). One 16-byte load holds 4 columns of 4 rows, so block b of a group
// (columns 4b..4b+3, lane 4r + j = row r, column 4b + j) is the operand of USDOT by element.
static inline __attribute__((always_inline)) uint8x16_t tile_block(const unsigned char *p, unsigned bits, unsigned b)
{
    if (bits == 8) return vld1q_u8(p + 16 * b);
    uint8x16_t c;
    if (bits >= 4) {  // nibble byte k = code k | code k + 32 << 4, so chunk b % 8 holds blocks b and b + 8
        uint8x16_t n = vld1q_u8(p + 16 * (b % 8));
        c = b < 8 ? vandq_u8(n, vdupq_n_u8(15)) : vshrq_n_u8(n, 4);
        if (bits == 5)  // plane byte j, bit 2i + h = code 16i + 8h + j: block b is bit b / 2 of chunk b % 2
            c = vorrq_u8(c, vandq_u8(vshlq_u8(vld1q_u8(p + 128 + 16 * (b % 2)), vdupq_n_s8((int8_t)(4 - (int)b / 2))),
                                     vdupq_n_u8(16)));
        if (bits == 6)  // crumb byte k, bits 2i = code 16i + k: block b is crumb b / 4 of chunk b % 4
            c = vorrq_u8(c, vshlq_n_u8(vandq_u8(vshlq_u8(vld1q_u8(p + 128 + 16 * (b % 4)), vdupq_n_s8((int8_t)(-2 * (int)(b / 4)))),
                                                vdupq_n_u8(3)), 4));
    } else {
        c = vandq_u8(vshlq_u8(vld1q_u8(p + 16 * (b % 4)), vdupq_n_s8((int8_t)(-2 * (int)(b / 4)))), vdupq_n_u8(3));
        if (bits == 3)
            c = vorrq_u8(c, vandq_u8(vshlq_u8(vld1q_u8(p + 64 + 16 * (b % 2)), vdupq_n_s8((int8_t)(2 - (int)b / 2))),
                                     vdupq_n_u8(4)));
    }
    return c;
}

// One tile of 4 rows against T tokens: USDOT by element multiplies block 4u + l with columns 4l..4l+3 of
// the token's 16-column vector u, so the result is 4 rows of a token with no horizontal sum, and each
// activation vector is loaded once per 4 rows (kernels/tilebench.c, variant L).
static inline __attribute__((always_inline)) void quant_tile_layout(const unsigned char *tile, unsigned bits,
                                                             const struct activations *in, unsigned t0, unsigned T,
                                                             bool residual, float *y, unsigned rows, bool local_units)
{
    const size_t group = 4 * (2 + 8 * bits);
    const float middle = (float)((1u << bits) - 1) / 2;
    float32x4_t units = tile_units(tile);
    if (!local_units) tile += 8;
    float32x4_t acc[TILE_TOKENS];
    for (unsigned t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0);
    for (unsigned g = 0; g < in->cols / QUANT_GROUP; ++g, tile += group) {
        // Independently fitted column groups carry their own row units.
        if (local_units) units = tile_units(tile), tile += 8;
        int32x4_t q[TILE_TOKENS], r[TILE_TOKENS];
        for (unsigned t = 0; t < T; ++t) q[t] = r[t] = vdupq_n_s32(0);
#pragma clang loop unroll(full)
        for (unsigned u = 0; u < 4; ++u) {
            uint8x16_t k0 = tile_block(tile + 8, bits, 4 * u), k1 = tile_block(tile + 8, bits, 4 * u + 1);
            uint8x16_t k2 = tile_block(tile + 8, bits, 4 * u + 2), k3 = tile_block(tile + 8, bits, 4 * u + 3);
            for (unsigned t = 0; t < T; ++t) {
                int8x16_t a = vld1q_s8(in->q[t0 + t] + g * QUANT_GROUP + 16 * u);
                q[t] = vusdotq_laneq_s32(q[t], k0, a, 0);
                q[t] = vusdotq_laneq_s32(q[t], k1, a, 1);
                q[t] = vusdotq_laneq_s32(q[t], k2, a, 2);
                q[t] = vusdotq_laneq_s32(q[t], k3, a, 3);
                if (residual) {
                    int8x16_t e = vld1q_s8(in->r[t0 + t] + g * QUANT_GROUP + 16 * u);
                    r[t] = vusdotq_laneq_s32(r[t], k0, e, 0);
                    r[t] = vusdotq_laneq_s32(r[t], k1, e, 1);
                    r[t] = vusdotq_laneq_s32(r[t], k2, e, 2);
                    r[t] = vusdotq_laneq_s32(r[t], k3, e, 3);
                }
            }
        }
        float32x4_t lows, scales;
        tile_header(tile, units, &lows, &scales);
        for (unsigned t = 0; t < T; ++t) {
            int32x4_t s = residual ? vmlaq_n_s32(r[t], q[t], 254) : q[t];  // |q| <= 64 * 255 * 127: 254 q fits
            float step = in->scale[t0 + t][g] * (residual ? 1.0f / 254 : 1.0f);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(s), vmulq_n_f32(scales, step));
            acc[t] = vfmaq_n_f32(acc[t], lows, in->sums[t0 + t][g]);
            if (!residual && CENTERED_CORRECTION)
                acc[t] = vfmaq_n_f32(acc[t], vmulq_n_f32(scales, middle), in->rest[t0 + t][g]);
        }
    }
    for (unsigned t = 0; t < T; ++t) vst1q_f32(y + (size_t)t * rows, acc[t]);
}

static inline __attribute__((always_inline)) void quant_tile(const unsigned char *tile, unsigned bits,
                                                             const struct activations *in, unsigned t0, unsigned T,
                                                             bool residual, float *y, unsigned rows)
{
    quant_tile_layout(tile, bits, in, t0, T, residual, y, rows, false);
}
