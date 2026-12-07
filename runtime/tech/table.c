// The table format (QUANT_TABLE in src/quant/quant.h): per matrix 16 int8 levels just before its
// operand offset, per row an FP16 unit, 3- or 4-bit codes in panels of 32 rows, value = unit x level[code]. The levels
// are integers, so every product here is exact integer arithmetic on the int8 levels:
// - NEON (decode, short blocks, experts): TBL looks 16 codes up into their int8 levels, SDOT multiplies them with the
//   int8 activations, and per group of 64 columns the int32 sum is scaled by the activation scale:
//     y[r] = unit[r] x (sum over g, in order, of fma(float(sum_g), scale[g]) (then fma(middle, rest[g]) without the
//     residual plane: the centered correction, middle = (first level + last level) / 2)).
//   table_tile (4 rows, up to 8 tokens) and table_panel4 (32 rows of 4-bit codes, one token: decode) do the same float
//   operations in the same order, so a row is bit-identical whichever kernel ran it.
// - SME (prefill): the levels are the SMOPA operands themselves, row scale = unit and row middle = 0 in sme_rows'
//   finish. table_span writes a span of a panel as int8 or int16 operands (NEON TBL); 4-bit codes on int8 operands
//   skip it: sme_fused.c expands them with LUTI4 inside the SMOPA loop.
// Included into native.c after quant_tile. Assumptions (unchecked here, checked by pack_table at compile time): the
// levels are ascending int8 with 2^bits used, rows come in whole panels of 32, columns in whole groups of 64.

static inline int8x16_t table_levels(struct weight w)
{
    return vld1q_s8((const int8_t *)weight_base(w) - TABLE_PREFIX);
}

static inline float table_middle(int8x16_t levels, unsigned bits)
{
    int8_t l[16];
    vst1q_s8(l, levels);
    return ((float)l[0] + (float)l[(1u << bits) - 1]) / 2;
}

// 8 bytes of 4-bit codes (a 4-row x 4-column block, nibbles in element order 4 row + column) as their int8 levels in
// the SDOT layout, lane 4 row + column.
static inline __attribute__((always_inline)) int8x16_t table_block4(const unsigned char *p, int8x16_t levels)
{
    const uint8x8_t x = vld1_u8(p);
    const int8x8_t lo = vqtbl1_s8(levels, vand_u8(x, vdup_n_u8(15))), hi = vqtbl1_s8(levels, vshr_n_u8(x, 4));
    return vcombine_s8(vzip1_s8(lo, hi), vzip2_s8(lo, hi));
}

// Block b of group g of tile q (rows 4q..4q+3 of the panel whose codes start at codes) as int8 levels, SDOT layout.
static inline __attribute__((always_inline)) int8x16_t table_block(const unsigned char *codes, unsigned bits, unsigned groups,
                                                                    unsigned q, unsigned g, unsigned b, int8x16_t levels)
{
    if (bits == 4) return table_block4(codes + 64 * (16 * g + b) + 8 * q, levels);
    return vqtbl1q_s8(levels, tile_block(codes + ((size_t)q * groups + g) * 96, 3, b));
}

// Tile q (rows 4q..4q+3) of a panel against T tokens of in from t0; y as quant_tile's.
static inline __attribute__((always_inline)) void table_tile(const unsigned char *panel, unsigned q, unsigned bits,
                                                             int8x16_t levels, float middle, const struct activations *in,
                                                             unsigned t0, unsigned T, bool residual, float *y, unsigned rows)
{
    const unsigned groups = in->cols / QUANT_GROUP;
    const float32x4_t units = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(panel + 8 * q)));
    const unsigned char *codes = panel + 2 * TABLE_PANEL;
    float32x4_t acc[TILE_TOKENS];
    for (unsigned t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0);
    for (unsigned g = 0; g < groups; ++g) {
        int32x4_t s[TILE_TOKENS], r[TILE_TOKENS];
        for (unsigned t = 0; t < T; ++t) s[t] = r[t] = vdupq_n_s32(0);
#pragma clang loop unroll(full)
        for (unsigned u = 0; u < 4; ++u) {
            const int8x16_t w0 = table_block(codes, bits, groups, q, g, 4 * u, levels);
            const int8x16_t w1 = table_block(codes, bits, groups, q, g, 4 * u + 1, levels);
            const int8x16_t w2 = table_block(codes, bits, groups, q, g, 4 * u + 2, levels);
            const int8x16_t w3 = table_block(codes, bits, groups, q, g, 4 * u + 3, levels);
            for (unsigned t = 0; t < T; ++t) {
                const int8x16_t a = vld1q_s8(in->q[t0 + t] + g * QUANT_GROUP + 16 * u);
                s[t] = vdotq_laneq_s32(s[t], w0, a, 0);
                s[t] = vdotq_laneq_s32(s[t], w1, a, 1);
                s[t] = vdotq_laneq_s32(s[t], w2, a, 2);
                s[t] = vdotq_laneq_s32(s[t], w3, a, 3);
                if (residual) {
                    const int8x16_t e = vld1q_s8(in->r[t0 + t] + g * QUANT_GROUP + 16 * u);
                    r[t] = vdotq_laneq_s32(r[t], w0, e, 0);
                    r[t] = vdotq_laneq_s32(r[t], w1, e, 1);
                    r[t] = vdotq_laneq_s32(r[t], w2, e, 2);
                    r[t] = vdotq_laneq_s32(r[t], w3, e, 3);
                }
            }
        }
        for (unsigned t = 0; t < T; ++t) {
            const int32x4_t sum = residual ? vmlaq_n_s32(r[t], s[t], 254) : s[t];  // |s| <= 64 x 127 x 127: 254 s fits
            const float step = in->scale[t0 + t][g] * (residual ? 1.0f / 254 : 1.0f);
            acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(sum), step);
            if (!residual && CENTERED_CORRECTION) acc[t] = vfmaq_n_f32(acc[t], vdupq_n_f32(middle), in->rest[t0 + t][g]);
        }
    }
    for (unsigned t = 0; t < T; ++t) vst1q_f32(y + (size_t)t * rows, vmulq_f32(acc[t], units));
}

// A whole panel of 4-bit codes against one token without the residual plane (decode): each 64-byte load is one block
// of all 32 rows, looked up and multiplied with one activation lane, so the panel streams once; bit-identical to
// table_tile on each of its 8 tiles.
static void table_panel4(const unsigned char *panel, int8x16_t levels, float middle, const struct activations *in, unsigned t,
                         float *y)
{
    const unsigned groups = in->cols / QUANT_GROUP;
    const unsigned char *codes = panel + 2 * TABLE_PANEL;
    const uint8x16_t low = vdupq_n_u8(15);
    float32x4_t acc[8];
    for (unsigned i = 0; i < 8; ++i) acc[i] = vdupq_n_f32(0);
    for (unsigned g = 0; g < groups; ++g) {
        int32x4_t s[8];
        for (unsigned i = 0; i < 8; ++i) s[i] = vdupq_n_s32(0);
#pragma clang loop unroll(full)
        for (unsigned u = 0; u < 4; ++u) {
            const int8x16_t a = vld1q_s8(in->q[t] + g * QUANT_GROUP + 16 * u);
#define TABLE_LANE(k)                                                                                                      \
    {                                                                                                                      \
        const uint8x16x4_t x = vld1q_u8_x4(codes + 64 * (16 * g + 4 * u + (k)));                                           \
        for (unsigned c = 0; c < 4; ++c) {                                                                                 \
            const int8x16_t lo = vqtbl1q_s8(levels, vandq_u8(x.val[c], low)), hi = vqtbl1q_s8(levels, vshrq_n_u8(x.val[c], 4)); \
            s[2 * c] = vdotq_laneq_s32(s[2 * c], vzip1q_s8(lo, hi), a, k);                                                \
            s[2 * c + 1] = vdotq_laneq_s32(s[2 * c + 1], vzip2q_s8(lo, hi), a, k);                                        \
        }                                                                                                                  \
    }
            TABLE_LANE(0) TABLE_LANE(1) TABLE_LANE(2) TABLE_LANE(3)
#undef TABLE_LANE
        }
        const float scale = in->scale[t][g], rest = in->rest[t][g];
        for (unsigned i = 0; i < 8; ++i) {
            acc[i] = vfmaq_n_f32(acc[i], vcvtq_f32_s32(s[i]), scale);
            if (CENTERED_CORRECTION) acc[i] = vfmaq_n_f32(acc[i], vdupq_n_f32(middle), rest);
        }
    }
    for (unsigned i = 0; i < 8; ++i)
        vst1q_f32(y + 4 * i, vmulq_f32(acc[i], vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(panel + 8 * i)))));
}

// quant_rows_at for a table-format matrix: rows [begin, end) (multiples of 4) and tokens [first, first + tokens).
static void table_rows(struct weight weight, unsigned rows, const struct activations *in, unsigned first, unsigned tokens,
                       float *y, unsigned begin, unsigned end)
{
    const unsigned char *base = weight_base(weight);
    const unsigned bits = weight.bits & ~WEIGHT_TABLE;
    check(begin % 4 == 0 && end % 4 == 0 && (bits == 3 || bits == 4), "table rows come in tiles of 4, at 3 or 4 bits");
    const size_t panel_bytes = (size_t)TABLE_PANEL * quant_row_bytes(weight.bits, in->cols);
    const int8x16_t levels = table_levels(weight);
    const float middle = table_middle(levels, bits);
    for (unsigned t0 = 0; t0 < tokens; t0 += TILE_TOKENS) {
        const unsigned T = tokens - t0 < TILE_TOKENS ? tokens - t0 : TILE_TOKENS;
        for (unsigned i = begin; i < end;) {
            const unsigned char *panel = base + (size_t)(i / TABLE_PANEL) * panel_bytes;
            float *out = y + (size_t)t0 * rows + i;
#if NEON_QUANT_TAGS & (1u << (WEIGHT_TABLE | 4))
            if (bits == 4 && T == 1 && !in->residual && i % TABLE_PANEL == 0 && i + TABLE_PANEL <= end) {
                table_panel4(panel, levels, middle, in, first + t0, out);
                i += TABLE_PANEL;
                continue;
            }
#endif
            const unsigned q = i % TABLE_PANEL / 4;
#define TILE(B, T) if (in->residual) table_tile(panel, q, B, levels, middle, in, first + t0, T, true, out, rows); \
                   else table_tile(panel, q, B, levels, middle, in, first + t0, T, false, out, rows); break;
#define WIDTH(B) case B: switch (T) { case 1: TILE(B, 1) case 2: TILE(B, 2) case 3: TILE(B, 3) case 4: TILE(B, 4) \
                                      case 5: TILE(B, 5) case 6: TILE(B, 6) case 7: TILE(B, 7) default: TILE(B, 8) } break;
            switch (bits) {
#if NEON_QUANT_TAGS & (1u << (WEIGHT_TABLE | 3))
            WIDTH(3)
#endif
#if NEON_QUANT_TAGS & (1u << (WEIGHT_TABLE | 4))
            WIDTH(4)
#endif
#if (NEON_QUANT_TAGS & NEON_TABLE_TAGS) != NEON_TABLE_TAGS
            default: table_tile(panel, q, bits, levels, middle, in, first + t0, T, in->residual, out, rows);
#endif
            }
#undef WIDTH
#undef TILE
            i += 4;
        }
    }
}

// Row id's values, unrotated (quant_lookup for the table format: the embedding).
static void table_lookup(struct weight weight, unsigned id, float *x, unsigned cols)
{
    const unsigned bits = weight.bits & ~WEIGHT_TABLE, groups = cols / QUANT_GROUP, r = id % TABLE_PANEL, q = r / 4;
    const unsigned char *panel = weight_base(weight) + (size_t)(id / TABLE_PANEL) * TABLE_PANEL * quant_row_bytes(weight.bits, cols);
    const int8x16_t levels = table_levels(weight);
    uint16_t bits16;
    memcpy(&bits16, panel + 2 * r, 2);
    const float unit = fp16(bits16);
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned b = 0; b < 16; ++b) {
            int8_t v[16];  // the tile's 4 rows x 4 columns
            vst1q_s8(v, table_block(panel + 2 * TABLE_PANEL, bits, groups, q, g, b, levels));
            for (unsigned j = 0; j < 4; ++j) x[g * QUANT_GROUP + 4 * b + j] = unit * (float)v[4 * (r % 4) + j];
        }
    rotate_row(x, cols);
}

// The 32 rows' units of a panel as floats (the SME row scales; their middles are 0).
static inline void table_units(const unsigned char *panel, float *scales, float *middles)
{
    for (unsigned i = 0; i < 8; ++i) vst1q_f32(scales + 4 * i, vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(panel + 8 * i))));
    memset(middles, 0, TABLE_PANEL * sizeof(float));
}

// Groups [g0, g1) of a panel as SMOPA operands into out, the layouts of dequant_groups: narrow, int8 words 32 q + r =
// row r, columns 4q..4q+3 (block b of group g at q = 16 (g - g0) + b, which is table_block's own layout); else int16
// words 32 q + r = row r, columns 2q, 2q + 1.
static inline __attribute__((always_inline)) void table_span(const unsigned char *panel, unsigned bits, bool narrow,
                                                             unsigned cols, unsigned g0, unsigned g1, int8x16_t levels,
                                                             uint32_t *out)
{
    const unsigned groups = cols / QUANT_GROUP;
    const unsigned char *codes = panel + 2 * TABLE_PANEL;
    for (unsigned g = g0; g < g1; ++g)
        for (unsigned tile = 0; tile < 8; ++tile)
#pragma clang loop unroll(full)
            for (unsigned b = 0; b < 16; ++b) {
                const int8x16_t v = table_block(codes, bits, groups, tile, g, b, levels);
                if (narrow) {
                    vst1q_s8((int8_t *)(out + (size_t)(16 * (g - g0) + b) * 32 + 4 * tile), v);
                    continue;
                }
                const uint32x4_t w01 = vreinterpretq_u32_s16(vmovl_s8(vget_low_s8(v))), w23 = vreinterpretq_u32_s16(vmovl_high_s8(v));
                uint32_t *o = out + (size_t)(32 * (g - g0) + 2 * b) * 32 + 4 * tile;
                vst1q_u32(o, vuzp1q_u32(w01, w23));
                vst1q_u32(o + 32, vuzp2q_u32(w01, w23));
            }
}
