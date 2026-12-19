#pragma once

// A tile's 4 FP16 row units (its first 8 bytes).
static inline float32x4_t tile_units(const unsigned char *tile)
{
    return vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(tile)));
}

// A tile group's header (4 scale codes, 4 zeros in half steps) as the 4 rows' scales (code x unit) and offsets
// (-(zero / 2) x scale), the same products the compiler evaluated.
static inline __attribute__((always_inline)) void tile_header(const unsigned char *p, float32x4_t units, float32x4_t *lows,
                                                              float32x4_t *scales)
{
    const uint8x8_t h = vld1_u8(p);
    *scales = vmulq_f32(units, vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(h)))));
    *lows = vmulq_f32(vnegq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vreinterpret_s8_u8(h))))), 0.5f)),
                      *scales);
}
