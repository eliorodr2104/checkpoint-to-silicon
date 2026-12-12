// SME prefill without a panel pass. Included into native.c after the SME panel code: it
// uses dequant_rows / dequant_groups, struct sme_input, the pool and silu_up.
//
// The panel path converts every weight of a phase to int8/int16 panels in memory (one pool phase), multiplies them on
// one SME thread (plus the E unit's helper), then applies the scales (a third phase). Here one pool unit owns 32 rows
// end to end: it converts one activation span of its panel into an L1/L2 scratch with the same NEON code, multiplies
// it at once on its cluster's SME unit (every core issues SMOPA; the unit interleaves them), folds the span's int32
// sums into the FP32 partials and, after the last span, writes y (SiLU(gate) * up for gate/up). No panel or int32
// plane reaches DRAM, conversion on the other cores overlaps the unit, and the arithmetic is the panel path's: the
// same integer operands and sums, the same float operations in the same order (sme_rows), so y is bit-identical.
//
// LUTI4/LUTI2 cannot do the expansion bit-exactly for this format: ZT0 holds one table and one SMOPA operand holds 16
// rows, while a code's integer value depends on its (row, group) header. A 16-row table in Z registers costs ~11
// streaming ops per 64 weights at 4 bits (TBL x4 + index arithmetic) against ~6 the unit hides under SMOPA: measured
// 1,075 against 3,400-3,900 GOPS for LUTI4 (bench/smebench.c tbl16, luti4; under load). LUTI4 serves the per-matrix
// table format (tech/table.c): fused_table below.

struct fused_scratch {
    _Alignas(128) int32_t sums[(BLOCK + 31) / 32 * 32][32];  // one span's sums, token-major
    _Alignas(128) float part[2][(BLOCK + 31) / 32 * 32][32];  // sum over spans of sums x token scale (gate, up)
    _Alignas(128) uint32_t panel[];  // 32 rows, one span, two int16 values per word
};
static _Thread_local struct fused_scratch *fused_scratch;
static bool sme_fused = true;  // MODEL_SME_FUSED=0: the panel path
static bool fused_tables = true;  // MODEL_SME_TABLES=0: int8 operands without tables (table_groups)
static bool fused_s16_lut = true;  // MODEL_SME_S16_LUT=0: int16 operands by arithmetic for every weight (dequant_groups), as before
static bool fused_luti = true;    // MODEL_SME_LUTI=0: 4-bit table-format codes through table_span instead of LUTI4

// The int32 sums of the panel's 32 rows over word columns [q0, q1) of every token tile, token-major.
__arm_locally_streaming __arm_new("za") static void fused_span(const uint32_t *w, const struct sme_input *in,
                                                              unsigned q0, unsigned q1, int32_t (*sums)[32])
{
    const svbool_t bytes = svptrue_b8(), halves = svptrue_b16(), words = svptrue_b32();
    for (unsigned tile = 0; tile < (in->tokens + 31) / 32; ++tile) {
        const uint32_t (*x)[32] = in->words[tile];
        svzero_za();
        if (in->narrow)
            for (unsigned q = q0; q < q1; ++q) {
                const uint32_t *v = w + 32 * (q - q0);
                svint8_t w0 = svreinterpret_s8_u32(svld1_u32(words, v)), w1 = svreinterpret_s8_u32(svld1_u32(words, v + 16));
                svint8_t x0 = svreinterpret_s8_u32(svld1_u32(words, x[q])), x1 = svreinterpret_s8_u32(svld1_u32(words, x[q] + 16));
                svmopa_za32_s8_m(0, bytes, bytes, w0, x0);
                svmopa_za32_s8_m(1, bytes, bytes, w1, x0);
                svmopa_za32_s8_m(2, bytes, bytes, w0, x1);
                svmopa_za32_s8_m(3, bytes, bytes, w1, x1);
            }
        else
            for (unsigned q = q0; q < q1; ++q) {
                const uint32_t *v = w + 32 * (q - q0);
                svint16_t w0 = svreinterpret_s16_u32(svld1_u32(words, v)), w1 = svreinterpret_s16_u32(svld1_u32(words, v + 16));
                svint16_t x0 = svreinterpret_s16_u32(svld1_u32(words, x[q])), x1 = svreinterpret_s16_u32(svld1_u32(words, x[q] + 16));
                svmopa_za32_s16_m(0, halves, halves, w0, x0);
                svmopa_za32_s16_m(1, halves, halves, w1, x0);
                svmopa_za32_s16_m(2, halves, halves, w0, x1);
                svmopa_za32_s16_m(3, halves, halves, w1, x1);
            }
        const unsigned left = in->tokens - 32 * tile;
        for (unsigned j = 0; j < 16 && j < left; ++j) {
            svst1_ver_za32(0, j, words, sums[32 * tile + j]);
            svst1_ver_za32(1, j, words, sums[32 * tile + j] + 16);
        }
        for (unsigned j = 0; j < 16 && 16 + j < left; ++j) {
            svst1_ver_za32(2, j, words, sums[32 * tile + 16 + j]);
            svst1_ver_za32(3, j, words, sums[32 * tile + 16 + j] + 16);
        }
    }
}

// dequant_groups for int8 operands through tables: a tile group's 4 rows x 2^bits int8 values (each computed as
// dequant_groups computes it: fma, round to nearest even, saturating narrows), then one TBL per block of 16 codes, index
// code | row << bits. Same integers for 2^bits / 64 of the float work: 2-5 bits (6 bits would have as many entries as
// weights).
static inline __attribute__((always_inline)) void table_groups(const unsigned char *base, size_t stride, unsigned bits,
                                                               unsigned g0, unsigned g1, const struct panel_rows *r,
                                                               uint32_t *out)
{
    const size_t group = 4 * (2 + 8 * bits);
    const unsigned levels = 1u << bits;
    static const uint8_t lanes[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    const uint8x16_t row = vshlq_u8(vld1q_u8(lanes), vdupq_n_s8((int8_t)bits));
    float32x4_t codes[8];  // 0..31 as floats, 4 per vector
    for (unsigned v = 0; v < levels / 4 && v < 8; ++v) {
        const float c[4] = {(float)(4 * v), (float)(4 * v + 1), (float)(4 * v + 2), (float)(4 * v + 3)};
        codes[v] = vld1q_f32(c);
    }
    for (unsigned g = g0; g < g1; ++g)
        for (unsigned tile = 0; tile < 8; ++tile) {
            const unsigned char *t = base + 4 * tile * stride + 8 + g * group;
            float32x4_t lows, scales;
            tile_header(t, r->units[tile], &lows, &scales);
            const float32x4_t lo = vmulq_f32(vsubq_f32(lows, r->middle[tile]), r->inverse[tile]), step = vmulq_f32(scales, r->inverse[tile]);
            const float los[4] = {vgetq_lane_f32(lo, 0), vgetq_lane_f32(lo, 1), vgetq_lane_f32(lo, 2), vgetq_lane_f32(lo, 3)};
            const float steps[4] = {vgetq_lane_f32(step, 0), vgetq_lane_f32(step, 1), vgetq_lane_f32(step, 2), vgetq_lane_f32(step, 3)};
            _Alignas(16) int8_t table[128];  // row r at r << bits
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned v = 0; v < levels / 4; v += 2) {
                    const int32x4_t q0 = vcvtnq_s32_f32(vfmaq_f32(vdupq_n_f32(los[i]), vdupq_n_f32(steps[i]), codes[v]));
                    const int32x4_t q1 = levels > 4 ? vcvtnq_s32_f32(vfmaq_f32(vdupq_n_f32(los[i]), vdupq_n_f32(steps[i]), codes[v + 1]))
                                                    : q0;
                    const int8x8_t b = vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
                    if (levels > 4) vst1_s8(table + (i << bits) + 4 * v, b);
                    else vst1_lane_s32((int32_t *)(void *)(table + (i << bits)), vreinterpret_s32_s8(b), 0);
                }
            const uint8x16x4_t lo4 = vld1q_u8_x4((const uint8_t *)table), hi4 = vld1q_u8_x4((const uint8_t *)table + 64);
#pragma clang loop unroll(full)
            for (unsigned b = 0; b < 16; ++b) {
                const uint8x16_t index = vorrq_u8(tile_block(t + 8, bits, b), row);
                uint8x16_t q;
                if (bits <= 2) q = vqtbl1q_u8(lo4.val[0], index);
                else if (bits == 3) q = vqtbl2q_u8((uint8x16x2_t){{lo4.val[0], lo4.val[1]}}, index);
                else if (bits == 4) q = vqtbl4q_u8(lo4, index);
                else q = vorrq_u8(vqtbl4q_u8(lo4, index), vqtbl4q_u8(hi4, vsubq_u8(index, vdupq_n_u8(64))));
                vst1q_u8((uint8_t *)(out + (size_t)(16 * (g - g0) + b) * 32 + 4 * tile), q);
            }
        }
}

// dequant_groups for int16 operands through tables, as table_groups is for int8: a tile group's 4 rows x 2^bits int16
// values, each computed as dequant_groups computes it (fma, round to nearest even, saturating narrow), split into a low and
// a high byte table (2-4 bits: 1, 2 or 4 table registers each), then two TBL per block of 16 codes, zipped back into
// int16 and placed by the same uzp as dequant_groups: the same words for 2^bits / 64 of the float work.
static inline __attribute__((always_inline)) void table16_groups(const unsigned char *base, size_t stride, unsigned bits,
                                                                 unsigned g0, unsigned g1, const struct panel_rows *r,
                                                                 uint32_t *out)
{
    const size_t group = 4 * (2 + 8 * bits);
    const unsigned levels = 1u << bits;
    static const uint8_t lanes[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    const uint8x16_t row = vshlq_u8(vld1q_u8(lanes), vdupq_n_s8((int8_t)bits));
    float32x4_t codes[4];  // 0..15 as floats, 4 per vector
    for (unsigned v = 0; v < levels / 4; ++v) {
        const float c[4] = {(float)(4 * v), (float)(4 * v + 1), (float)(4 * v + 2), (float)(4 * v + 3)};
        codes[v] = vld1q_f32(c);
    }
    for (unsigned g = g0; g < g1; ++g)
        for (unsigned tile = 0; tile < 8; ++tile) {
            const unsigned char *t = base + 4 * tile * stride + 8 + g * group;
            float32x4_t lows, scales;
            tile_header(t, r->units[tile], &lows, &scales);
            const float32x4_t lo = vmulq_f32(vsubq_f32(lows, r->middle[tile]), r->inverse[tile]), step = vmulq_f32(scales, r->inverse[tile]);
            const float los[4] = {vgetq_lane_f32(lo, 0), vgetq_lane_f32(lo, 1), vgetq_lane_f32(lo, 2), vgetq_lane_f32(lo, 3)};
            const float steps[4] = {vgetq_lane_f32(step, 0), vgetq_lane_f32(step, 1), vgetq_lane_f32(step, 2), vgetq_lane_f32(step, 3)};
            _Alignas(16) int16_t table[64];  // row r at r << bits
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned v = 0; v < levels / 4; ++v)
                    vst1_s16(table + (i << bits) + 4 * v,
                             vqmovn_s32(vcvtnq_s32_f32(vfmaq_f32(vdupq_n_f32(los[i]), vdupq_n_f32(steps[i]), codes[v]))));
            uint8x16_t low[4], high[4];  // entries 16 k .. 16 k + 15: low bytes, high bytes
            for (unsigned k = 0; k < levels / 4; ++k) {
                const uint8x16x2_t both = vld2q_u8((const uint8_t *)table + 32 * k);
                low[k] = both.val[0], high[k] = both.val[1];
            }
#pragma clang loop unroll(full)
            for (unsigned b = 0; b < 16; ++b) {
                const uint8x16_t index = vorrq_u8(tile_block(t + 8, bits, b), row);
                uint8x16_t l, h;
                if (bits == 2) l = vqtbl1q_u8(low[0], index), h = vqtbl1q_u8(high[0], index);
                else if (bits == 3)
                    l = vqtbl2q_u8((uint8x16x2_t){{low[0], low[1]}}, index), h = vqtbl2q_u8((uint8x16x2_t){{high[0], high[1]}}, index);
                else
                    l = vqtbl4q_u8((uint8x16x4_t){{low[0], low[1], low[2], low[3]}}, index),
                    h = vqtbl4q_u8((uint8x16x4_t){{high[0], high[1], high[2], high[3]}}, index);
                // words: row r, columns (0, 1) then (2, 3)
                const uint32x4_t w01 = vreinterpretq_u32_u8(vzip1q_u8(l, h)), w23 = vreinterpretq_u32_u8(vzip2q_u8(l, h));
                uint32_t *o = out + (size_t)(32 * (g - g0) + 2 * b) * 32 + 4 * tile;
                vst1q_u32(o, vuzp1q_u32(w01, w23));
                vst1q_u32(o + 32, vuzp2q_u32(w01, w23));
            }
        }
}

// Matrix k's panel: per span, convert, multiply, and fold into part as sme_rows does (sum 0 x scale 0, then fma per span).
static inline __attribute__((always_inline)) void fused_matrix(const struct phase *p, unsigned k, unsigned panel,
                                                               unsigned bits, float (*part)[32], float *scales,
                                                               float *middles)
{
    const struct sme_input *in = p->sme;
    struct fused_scratch *f = fused_scratch;
    const unsigned per = in->narrow ? 4 : 2, groups = in->span / QUANT_GROUP;
    const size_t stride = quant_row_bytes(bits, in->cols);
    const unsigned char *base = weight_base(p->weight[k]) + (size_t)32 * panel * stride;
    struct panel_rows r;
    dequant_rows(base, stride, bits, in->cols, in->levels, &r, scales, middles);
    for (unsigned s = 0; s < in->spans; ++s) {
        if (in->narrow && bits <= 5 && fused_tables) table_groups(base, stride, bits, s * groups, (s + 1) * groups, &r, f->panel);
        else if (in->narrow) dequant_groups(base, stride, bits, true, s * groups, (s + 1) * groups, &r, f->panel);
        else if (bits >= 2 && bits <= 4 && fused_s16_lut) table16_groups(base, stride, bits, s * groups, (s + 1) * groups, &r, f->panel);
        else dequant_groups(base, stride, bits, false, s * groups, (s + 1) * groups, &r, f->panel);
        fused_span(f->panel, in, s * in->span / per, (s + 1) * in->span / per, f->sums);
        for (unsigned t = 0; t < in->tokens; ++t) {
            const float token = in->scale[t][s];
            for (unsigned i = 0; i < 32; i += 4) {
                const float32x4_t a = vcvtq_f32_s32(vld1q_s32(f->sums[t] + i));
                vst1q_f32(part[t] + i, s ? vfmaq_n_f32(vld1q_f32(part[t] + i), a, token) : vmulq_n_f32(a, token));
            }
        }
    }
}

// fused_span for 4-bit table-format codes on int8 operands: the codes are the operands' indices. Word column q's 64
// bytes (block q of the panel: 32 rows x 4 columns) are LUTI4 segment 0 (rows 0-15) and 1 (rows 16-31) through ZT0,
// which holds the matrix's levels (table: 64 bytes, level k at byte 4k: LUTI4 reads ZT0 as 16 32-bit entries and an
// 8-bit lookup takes an entry's low byte; measured, see bench/tablebench.c). No scratch, no conversion: the same int8
// operands as table_span writes, so the same sums. LUTI4 does not slow SMOPA (M4 facts: 3,991 vs 3,988 GOPS).
__arm_locally_streaming __arm_new("za", "zt0") static void fused_span_luti4(const uint8_t *codes, const uint8_t *table,
                                                                          const struct sme_input *in, unsigned q0,
                                                                          unsigned q1, int32_t (*sums)[32])
{
    const svbool_t bytes = svptrue_b8(), words = svptrue_b32();
    svldr_zt(0, table);
    for (unsigned tile = 0; tile < (in->tokens + 31) / 32; ++tile) {
        const uint32_t (*x)[32] = in->words[tile];
        svzero_za();
        for (unsigned q = q0; q < q1; ++q) {
            const svuint8_t c = svld1_u8(bytes, codes + 64 * (size_t)q);
            const svint8_t w0 = svreinterpret_s8_u8(svluti4_lane_zt_u8(0, c, 0)), w1 = svreinterpret_s8_u8(svluti4_lane_zt_u8(0, c, 1));
            const svint8_t x0 = svreinterpret_s8_u32(svld1_u32(words, x[q])), x1 = svreinterpret_s8_u32(svld1_u32(words, x[q] + 16));
            svmopa_za32_s8_m(0, bytes, bytes, w0, x0);
            svmopa_za32_s8_m(1, bytes, bytes, w1, x0);
            svmopa_za32_s8_m(2, bytes, bytes, w0, x1);
            svmopa_za32_s8_m(3, bytes, bytes, w1, x1);
        }
        const unsigned left = in->tokens - 32 * tile;
        for (unsigned j = 0; j < 16 && j < left; ++j) {
            svst1_ver_za32(0, j, words, sums[32 * tile + j]);
            svst1_ver_za32(1, j, words, sums[32 * tile + j] + 16);
        }
        for (unsigned j = 0; j < 16 && 16 + j < left; ++j) {
            svst1_ver_za32(2, j, words, sums[32 * tile + 16 + j]);
            svst1_ver_za32(3, j, words, sums[32 * tile + 16 + j] + 16);
        }
    }
}

// fused_matrix for a table-format matrix: row scales its units, row middles 0; per span the operands from LUTI4 (4
// bits, int8) or table_span (NEON TBL into the scratch), then the same fold.
static inline __attribute__((always_inline)) void fused_table(const struct phase *p, unsigned k, unsigned panel, unsigned bits,
                                                              float (*part)[32], float *scales, float *middles)
{
    const struct sme_input *in = p->sme;
    struct fused_scratch *f = fused_scratch;
    const unsigned per = in->narrow ? 4 : 2, groups = in->span / QUANT_GROUP;
    const unsigned char *base = weight_base(p->weight[k]) + (size_t)TABLE_PANEL * panel * quant_row_bytes(p->weight[k].bits, in->cols);
    const int8x16_t levels = table_levels(p->weight[k]);
    _Alignas(64) int8_t table[64] = {0};  // ZT0 as LUTI4 reads it: 16 entries of 32 bits, an 8-bit lookup takes the low byte
    int8_t l[16];
    vst1q_s8(l, levels);
    for (unsigned i = 0; i < 16; ++i) table[4 * i] = l[i];
    table_units(base, scales, middles);
    for (unsigned s = 0; s < in->spans; ++s) {
        const unsigned q0 = s * in->span / per, q1 = (s + 1) * in->span / per;
        if (bits == 4 && in->narrow && fused_luti) fused_span_luti4(base + 2 * TABLE_PANEL, (const uint8_t *)table, in, q0, q1, f->sums);
        else {
            if (in->narrow) table_span(base, bits, true, in->cols, s * groups, (s + 1) * groups, levels, f->panel);
            else table_span(base, bits, false, in->cols, s * groups, (s + 1) * groups, levels, f->panel);
            fused_span(f->panel, in, q0, q1, f->sums);
        }
        for (unsigned t = 0; t < in->tokens; ++t) {
            const float token = in->scale[t][s];
            for (unsigned i = 0; i < 32; i += 4) {
                const float32x4_t a = vcvtq_f32_s32(vld1q_s32(f->sums[t] + i));
                vst1q_f32(part[t] + i, s ? vfmaq_n_f32(vld1q_f32(part[t] + i), a, token) : vmulq_n_f32(a, token));
            }
        }
    }
}

static void chain_rows(unsigned row0);
#ifdef MODEL_EXPERTS
static void moe_activate(const struct moe_c *c, float *g, const float *u, unsigned n);
#endif

static inline float32x4_t fused_value(const float *part, const float *scales, const float *middles, float sum)
{
    return vfmaq_n_f32(vmulq_f32(vld1q_f32(part), vld1q_f32(scales)), vld1q_f32(middles), sum);
}

// Unit c: panel c of its matrix (gated: the same panel of gate and up).
static void fused_unit(const struct phase *p, unsigned c)
{
    if (!fused_scratch) {
        const unsigned span = MAX_COLS < sme_wide ? MAX_COLS : sme_wide;
        const size_t columns = span / QUANT_GROUP * QUANT_GROUP;
        fused_scratch = aligned_alloc(128, sizeof(*fused_scratch) + 32 * columns * sizeof(int16_t));
        check(fused_scratch != NULL, "SME allocation failed");
    }
    unsigned k = 0;
    while (c >= p->first[k + 1]) ++k;
    const unsigned panel = c - p->first[k], rows = p->rows[k];
    const struct sme_input *in = p->sme;
    float scales[2][32], middles[2][32];
    float (*part)[(BLOCK + 31) / 32 * 32][32] = fused_scratch->part;
    for (unsigned m = 0; m < (p->gated ? 2u : 1u); ++m) {
        const unsigned j = p->gated ? m : k;
#define FUSED(b) fused_matrix(p, j, panel, b, part[m], scales[m], middles[m])
        switch (p->weight[j].bits) {
        case WEIGHT_TABLE | 3: fused_table(p, j, panel, 3, part[m], scales[m], middles[m]); break;
        case WEIGHT_TABLE | 4: fused_table(p, j, panel, 4, part[m], scales[m], middles[m]); break;
        case 2: FUSED(2); break;
        case 3: FUSED(3); break;
        case 4: FUSED(4); break;
        case 5: FUSED(5); break;
        case 6: FUSED(6); break;
        default: FUSED(8); break;
        }
#undef FUSED
    }
#ifdef MODEL_EXPERTS
    if (p->sme_capped_gate) {
        for (unsigned t = 0; t < in->tokens; ++t)
            for (unsigned i = 0; i < 32; i += 4) {
                float gate[4], up[4];
                vst1q_f32(gate, fused_value(part[0][t] + i, scales[0] + i, middles[0] + i, in->sum[t]));
                vst1q_f32(up, fused_value(part[1][t] + i, scales[1] + i, middles[1] + i, in->sum[t]));
                moe_activate(p->sme_capped_gate, gate, up, 4);
                vst1q_f32(p->y[k] + (size_t)t * rows + 32 * panel + i, vld1q_f32(gate));
            }
        return;
    }
#endif
    for (unsigned t = 0; t < in->tokens; ++t)
        for (unsigned i = 0; i < 32; i += 4) {
            float32x4_t v = fused_value(part[0][t] + i, scales[0] + i, middles[0] + i, in->sum[t]);
            if (p->gated) v = silu_up(v, fused_value(part[1][t] + i, scales[1] + i, middles[1] + i, in->sum[t]));
            vst1q_f32(p->y[k] + (size_t)t * rows + 32 * panel + i, v);
        }
    if (p->block) chain_rows(32 * panel);
}

// gate/up -> down: the gate/up units also prepare down's activations, bit for bit as sme_prepare would from y[0]. The
// unit completing a rotation block of y[0]'s columns rotates it for every token into `rotated` (block Hadamard and
// signs, as rotate_input does per block); the one completing the last block of a span quantizes the span (its peak
// is a maximum, so order-free) into the words; the one completing the last span takes each token's sum in
// sme_prepare's order. The down call then skips its activation phase. MODEL_SME_CHAIN=0: off.
static bool sme_chain = true;
static struct fused_chain {
    struct sme_input in;     // down's activations
    const float *y;          // gate/up's y[0], down's x
    unsigned rows, block, blocks;
    const signed char *signs;
    float (*rotated)[MAX_COLS];
    _Atomic unsigned done[MAX_COLS / 32], span_blocks[SME_SPANS], spans;
} chain;
static const float *chain_ready;  // y[0] whose down activations chain.in holds, until the next SME call

static void chain_span(unsigned s)
{
    struct sme_input *in = &chain.in;
    for (unsigned t = 0; t < in->tokens; ++t) {
        const float *v = chain.rotated[t] + s * in->span;
        float32x4_t peak = vdupq_n_f32(0);
        for (unsigned j = 0; j < in->span; j += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(v + j)));
        float top = vmaxvq_f32(peak), scale = top > 0 ? top / in->levels : 1, inverse = 1 / scale;
        in->scale[t][s] = scale;
        uint32_t (*out)[32] = in->words[t / 32];
        for (unsigned j = 0; j < in->span; j += 8) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j), inverse));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j + 4), inverse));
            const int16x8_t h = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            if (in->narrow) {
                const uint32x2_t w = vreinterpret_u32_s8(vqmovn_s16(h));
                const unsigned q = (s * in->span + j) / 4;
                out[q][t % 32] = vget_lane_u32(w, 0), out[q + 1][t % 32] = vget_lane_u32(w, 1);
            } else {
                const uint32x4_t w = vreinterpretq_u32_s16(h);
                const unsigned q = (s * in->span + j) / 2;
                out[q][t % 32] = vgetq_lane_u32(w, 0), out[q + 1][t % 32] = vgetq_lane_u32(w, 1);
                out[q + 2][t % 32] = vgetq_lane_u32(w, 2), out[q + 3][t % 32] = vgetq_lane_u32(w, 3);
            }
        }
    }
    if (atomic_fetch_add_explicit(&chain.spans, 1, memory_order_acq_rel) + 1 < in->spans) return;
    const unsigned words = in->narrow ? in->cols / 4 : in->cols / 2;
    for (unsigned t = 0; t < (in->tokens + 31) / 32 * 32; ++t) {
        if (t >= in->tokens) {  // a tile's tokens past the block: zero, as sme_prepare leaves them
            for (unsigned q = 0; q < words; ++q) in->words[t / 32][q][t % 32] = 0;
            for (unsigned c = 0; c < in->spans; ++c) in->scale[t][c] = 0;
            in->sum[t] = 0;
            continue;
        }
        float32x4_t sum = vdupq_n_f32(0);
        for (unsigned j = 0; j < in->cols; j += 4) sum = vaddq_f32(sum, vld1q_f32(chain.rotated[t] + j));
        in->sum[t] = vaddvq_f32(sum);
    }
}

static void chain_block(unsigned b)
{
    const unsigned block = chain.block, first = b * block;
    const float scale = 1.0f / sqrtf((float)block);
    for (unsigned t = 0; t < chain.in.tokens; ++t) {
        float *v = chain.rotated[t] + first;
        memcpy(v, chain.y + (size_t)t * chain.rows + first, block * sizeof(float));
        hadamard(v, block, block);
        for (unsigned i = 0; i < block; ++i) v[i] *= scale * chain.signs[first + i];
    }
    const unsigned span = chain.in.span;
    for (unsigned s = first / span; s < chain.in.spans && s * span < first + block; ++s) {
        const unsigned blocks = ((s + 1) * span - 1) / block - s * span / block + 1;  // blocks the span touches
        if (atomic_fetch_add_explicit(&chain.span_blocks[s], 1, memory_order_acq_rel) + 1 == blocks) chain_span(s);
    }
}

// After unit c wrote rows [row0, row0 + 32) of y[0]: the rotation blocks it completed.
static void chain_rows(unsigned row0)
{
    for (unsigned b = row0 / chain.block; b < chain.blocks && b * chain.block < row0 + 32; ++b) {
        const unsigned lo = b * chain.block > row0 ? b * chain.block : row0;
        const unsigned hi = (b + 1) * chain.block < row0 + 32 ? (b + 1) * chain.block : row0 + 32, n = hi - lo;
        if (atomic_fetch_add_explicit(&chain.done[b], n, memory_order_acq_rel) + n == chain.block) chain_block(b);
    }
}

// The activations (one pool phase, as for the panel path, unless gate/up's units prepared them), then one unit per
// panel.
// An input the caller already placed in fused_input (an SME expert reusing its tokens' prepared rows, tech/moe.c): the
// call whose x is fused_x_ready, with that shape, skips its activation phase, as for `chain_ready` above.
static struct sme_input fused_input;
static const float *fused_x_ready;

static void sme_fused_many(unsigned count, const struct weight *weight, float *const *y, const unsigned *rows,
                           const float *x, unsigned cols, unsigned tokens, bool gated, bool narrow, const struct moe_c *capped)
{
    struct sme_input *in = &fused_input;
    const bool ready = x == chain_ready && chain.in.cols == cols && chain.in.tokens == tokens && chain.in.narrow == narrow;
    const bool placed = x == fused_x_ready && fused_input.cols == cols && fused_input.tokens == tokens && fused_input.narrow == narrow;
    chain_ready = fused_x_ready = NULL;
    uint64_t at = sme_stage(SME_STAGES, 0);
    if (ready) in = &chain.in;
    else if (!placed) {
        sme_shape(in, cols, tokens, narrow);
        struct phase *p = next_phase();
        p->task = sme_dequant;
        p->count = 0;
        p->cols = cols;
        p->tokens = tokens;
        p->x = x;
        p->sme = in;
        p->gated = false;
        p->first[0] = (tokens + 31) / 32 * 8;  // groups of 4 tokens, whole tiles of 32
        run_pool(p);
    }
    at = sme_stage(SME_CONVERT, at);
    // gate/up whose y[0] is down's input (the model's hidden width, whole rotation blocks)
    const bool chained = sme_chain && gated && !capped && rows[0] == MODEL_HIDDEN;
    if (chained) {
        if (!chain.rotated) {
            chain.rotated = aligned_alloc(128, sizeof(*chain.rotated) * ((BLOCK + 31) / 32 * 32));
            check(chain.rotated != NULL, "SME allocation failed");
        }
        sme_shape(&chain.in, rows[0], tokens, !(sme_int16 & INPUT_DOWN));
        chain.y = y[0], chain.rows = rows[0];
        rotation_of(rows[0], &chain.block, &chain.signs);
        chain.blocks = rows[0] / chain.block;
        check(rows[0] % chain.block == 0 && chain.blocks <= MAX_COLS / 32, "SME chain needs whole rotation blocks");
        for (unsigned b = 0; b < chain.blocks; ++b) atomic_store_explicit(&chain.done[b], 0, memory_order_relaxed);
        for (unsigned s = 0; s < chain.in.spans; ++s) atomic_store_explicit(&chain.span_blocks[s], 0, memory_order_relaxed);
        atomic_store_explicit(&chain.spans, 0, memory_order_relaxed);
    }
    struct phase *f = next_phase();
    f->task = fused_unit;
    f->count = gated ? 1 : count;
    f->cols = cols;
    f->tokens = tokens;
    f->sme = in;
    f->sme_capped_gate = capped;
    f->gated = gated;
    f->block = chained ? chain.block : 0;  // fused_unit: also prepare down's activations
    f->sme_split = true;  // panels at the SME units' P:E ratio, learned from the large phases (run_pool)
    f->first[0] = 0;
    for (unsigned k = 0; k < count; ++k) f->weight[k] = weight[k], f->rows[k] = rows[k], f->y[k] = y[k];
    for (unsigned k = 0; k < f->count; ++k) f->first[k + 1] = f->first[k] + rows[k] / 32;
    for (unsigned k = 0; k < count; ++k)
        f->task_bytes += (double)rows[k] * quant_row_bytes(weight[k].bits, cols), f->flops += 2.0 * rows[k] * cols * tokens;
    run_pool(f);
    if (chained) chain_ready = y[0];
    sme_stage(SME_GEMM, at);
}
