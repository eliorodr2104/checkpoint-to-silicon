// Attention on the SME unit with int8 SMOPA. Included by native.c after tech/attention.c,
// whose structures (struct phase, struct partial, widen_row, query_int8) it uses; attention.c declares the two entry
// points and calls them.
//
// Decode (sme_decode_scores, MODEL_SME_DECODE=0: off): the scores of a chunk's int8 keys (int8 rows, int8 keys,
// KIVI and compact codes) as one 16 x 16 int32 tile per 16 positions, rows the group's query heads (and their
// remainders for codes), columns the positions. Integer sums are exact, and the floats are formed with the NEON
// path's expressions, so the scores are bit-identical; FP16 and e4m3 keys stay on NEON's FP32 path.
//
// Prefill (sme8_attention, from MODEL_SME_INT8_FROM cached positions, else the FP32 FMOPA path): scores by int8 SMOPA, keys in int8 on one
// scale per (layer, KV head, channel) over the whole cache, queries in int8 per (token, head) after the channel
// scales; P V in FP32 as before. On M4 the 2-way MOPAs (FP16 widening, int16) run at the FP32 MAC rate and a
// remainder query doubled the stores (no faster than FP32), so only the scores use SMOPA.
//
// Assumptions (unchecked at run time, asserted at compile time where possible): SVL is 512 bits (16 int32 lanes, as
// the rest of the SME code); a chunk of decode positions is at most 512. Head widths: decode any multiple of 16 up to
// 128, prefill multiples of 64 (sme_values' slices); other widths keep the NEON and FP32 paths.

#if SME_PREFILL
#define QUADS (MODEL_HEAD_WIDTH / 4)

// ---- Decode -------------------------------------------------------------------------------------------------------

// Query rows of a tile: the heads, then (codes) their remainders; at most two blocks of 16 (ZA tiles 0 and 1),
// keys transposed through tiles 2 (channels 0-63) and 3 (64-127).
#define DECODE_ROWS (2 * GROUP_HEADS)
#define DECODE_BLOCKS ((DECODE_ROWS + 15) / 16)
#define DECODE_SME (DECODE_BLOCKS <= 2 && MODEL_HEAD_WIDTH % 16 == 0 && MODEL_HEAD_WIDTH <= 128)
#define DECODE_SPAN 512  // attention_span's maximum

// Per tile k of `tiles`: rows[k] the 16 key rows `stride` bytes apart (n[k] of them valid), query[k] the tile's
// queries as [quad][16 rows][4]; out[r][16 k + i]: row r's sum against key i.
__arm_locally_streaming __arm_new("za") static void sme_decode_tiles(const int8_t *const *rows, const unsigned *n,
                                                                    size_t stride, const int8_t *const *query,
                                                                    unsigned tiles, unsigned blocks,
                                                                    int32_t (*out)[DECODE_SPAN])
{
    const svbool_t all = svptrue_b8(), all32 = svptrue_b32(), row32 = svwhilelt_b32_u32(0, QUADS < 16 ? QUADS : 16);
    for (unsigned k = 0; k < tiles; ++k) {
        svzero_za();
        for (unsigned i = 0; i < n[k]; ++i) {
            svld1_hor_za32(2, i, row32, rows[k] + i * stride);
            if (MODEL_HEAD_WIDTH == 128) svld1_hor_za32(3, i, all32, rows[k] + i * stride + 64);
        }
        const int8_t *q = query[k];
        for (unsigned d = 0; d < QUADS; ++d) {
            // Column d of the transposed keys: channels 4d..4d+3 of the 16 positions.
            const svint8_t key = svreinterpret_s8_s32(d < 16 ? svread_ver_za32_s32_m(svdup_n_s32(0), all32, 2, d)
                                                             : svread_ver_za32_s32_m(svdup_n_s32(0), all32, 3, d - 16));
            svmopa_za32_s8_m(0, all, all, svld1_s8(all, q + (size_t)d * 64), key);
            if (blocks == 2) svmopa_za32_s8_m(1, all, all, svld1_s8(all, q + (size_t)(QUADS + d) * 64), key);
        }
        for (unsigned r = 0; r < 16; ++r) {
            svst1_hor_za32(0, r, all32, out[r] + 16 * k);
            if (blocks == 2) svst1_hor_za32(1, r, all32, out[16 + r] + 16 * k);
        }
    }
}

// q8[r] (r < count) as [block][quad][16][4], rows past count zero.
static void decode_transpose(const int8x16_t (*q8)[MODEL_HEAD_WIDTH / 16], unsigned count, int8_t *out)
{
    memset(out, 0, (size_t)DECODE_BLOCKS * QUADS * 64);
    for (unsigned r = 0; r < count; ++r)
        for (unsigned d = 0; d < QUADS; ++d)
            memcpy(out + ((size_t)(r / 16 * QUADS + d) * 16 + r % 16) * 4, (const int8_t *)q8[r] + 4 * d, 4);
}

static bool sme_decode;  // the unit is there and MODEL_SME_DECODE is not 0

// The scores of the int8 tiles of a decode task's positions [begin, end): weight[h][i - begin], equal to the NEON
// int8 path's. Returns where they end (begin: none, the caller scores everything).
static unsigned sme_decode_scores(const struct phase *p, const float (*query)[MODEL_HEAD_WIDTH], unsigned group,
                                  unsigned begin, unsigned end, unsigned closed, float (*weight)[DECODE_SPAN])
{
    if (!DECODE_SME || !sme_decode) return begin;
    const bool rows_format = kv_side(p->kv_format, 0) == KV_INT8, compact = p->kv_format == KV_COMPACT;
    const unsigned stop = rows_format ? end : closed < end ? closed : end;
    if (stop <= begin || stop - begin > DECODE_SPAN) return begin;
    const unsigned tiles = (stop - begin + ATTENTION_TILE - 1) / ATTENTION_TILE;
    const int8_t *rows[DECODE_SPAN / ATTENTION_TILE], *queries[DECODE_SPAN / ATTENTION_TILE];
    unsigned n[DECODE_SPAN / ATTENTION_TILE];
    // Queries: one for the int8 rows; per KIVI group for codes (6 groups cover any span of 512 positions).
    int8_t transposed[6][DECODE_BLOCKS * QUADS * 64] __attribute__((aligned(64)));
    float scale[6][GROUP_HEADS], rest_scale[6][GROUP_HEADS];
    int8x16_t q8[DECODE_ROWS][MODEL_HEAD_WIDTH / 16];
    const unsigned first = begin / KIVI_GROUP;
    if (rows_format) {
        for (unsigned h = 0; h < GROUP_HEADS; ++h) scale[0][h] = query_int8(query[h], q8[h]);
        decode_transpose((const int8x16_t (*)[MODEL_HEAD_WIDTH / 16])q8, GROUP_HEADS, transposed[0]);
    } else
        for (unsigned g = first; g <= (stop - 1) / KIVI_GROUP; ++g) {
            const float *channel = compact ? compact_key_scales(compact_block(&p->kv, g, group))
                                           : p->kv.key_scales + (size_t)g * MODEL_KV + group * MODEL_HEAD_WIDTH;
            for (unsigned h = 0; h < GROUP_HEADS; ++h) {  // attend_group's operations, in its order
                float x[MODEL_HEAD_WIDTH];
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 4) vst1q_f32(x + j, vmulq_f32(vld1q_f32(query[h] + j), vld1q_f32(channel + j)));
                const float qs = scale[g - first][h] = query_int8(x, q8[h]);
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 16)
                    for (unsigned k = 0; k < 16; ++k) x[j + k] -= qs * ((const int8_t *)&q8[h][j / 16])[k];
                rest_scale[g - first][h] = query_int8(x, q8[GROUP_HEADS + h]);
            }
            decode_transpose((const int8x16_t (*)[MODEL_HEAD_WIDTH / 16])q8, DECODE_ROWS, transposed[g - first]);
        }
    size_t stride = MODEL_KV;
    for (unsigned k = 0; k < tiles; ++k) {
        const unsigned tile = begin + k * ATTENTION_TILE;
        n[k] = stop - tile < ATTENTION_TILE ? stop - tile : ATTENTION_TILE;
        queries[k] = transposed[rows_format ? 0 : tile / KIVI_GROUP - first];
        if (compact) rows[k] = compact_block(&p->kv, tile / KIVI_GROUP, group) + tile % KIVI_GROUP * COMPACT_ROW, stride = COMPACT_ROW;
        else rows[k] = (const int8_t *)(rows_format ? p->kv.keys : p->kv.codes) + (size_t)tile * MODEL_KV + group * MODEL_HEAD_WIDTH;
    }
    int32_t sums[DECODE_BLOCKS * 16][DECODE_SPAN];
    sme_decode_tiles(rows, n, stride, queries, tiles, rows_format ? (GROUP_HEADS + 15) / 16 : DECODE_BLOCKS, sums);
    for (unsigned h = 0; h < GROUP_HEADS; ++h)
        for (unsigned i = 0; i < stop - begin; ++i) {
            if (rows_format) {
                const float *key_scale = p->kv.key_scales + (size_t)(begin + i) * MODEL_KV_HEADS + group;
                weight[h][i] = (float)sums[h][i] * scale[0][h] * key_scale[0];
            } else {  // four at a time to the end of the tile (sums past stop are 0), with the group's scales
                const unsigned g = (begin + i) / KIVI_GROUP - first;
                const float32x4_t a = vcvtq_f32_s32(vld1q_s32(sums[h] + i)), b = vcvtq_f32_s32(vld1q_s32(sums[GROUP_HEADS + h] + i));
                vst1q_f32(weight[h] + i, vaddq_f32(vmulq_n_f32(a, scale[g][h]), vmulq_n_f32(b, rest_scale[g][h])));
                i += 3;
            }
        }
    return stop;
}

// ---- Prefill ------------------------------------------------------------------------------------------------------

// The layer's cache for sme8_attend: keys in int8 as [KV head][quad][position][4] on one scale per (KV head,
// channel) over the whole cache, values in FP32 as sme_attend reads them; positions padded to stride with zeros.
static struct { int8_t *kt; float *vt, *peak, scale[MODEL_KV], inverse[MODEL_KV]; } sme8;
#define SME8_SPAN 128

static void sme8_peak_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned h = u % MODEL_KV_HEADS, n0 = u / MODEL_KV_HEADS * SME8_SPAN;
    const unsigned n1 = n0 + SME8_SPAN < widen.N ? n0 + SME8_SPAN : widen.N;
    float *peak = sme8.peak + (size_t)(u / MODEL_KV_HEADS) * MODEL_KV;
    for (unsigned c = h * MODEL_HEAD_WIDTH; c < (h + 1) * MODEL_HEAD_WIDTH; c += 8) {
        float32x4_t top[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
        for (unsigned n = n0; n < n1; ++n) {
            float32x4_t v[2];
            widen_row(0, n, c, v);
            top[0] = vmaxq_f32(top[0], vabsq_f32(v[0])), top[1] = vmaxq_f32(top[1], vabsq_f32(v[1]));
        }
        vst1q_f32(peak + c, top[0]), vst1q_f32(peak + c + 4, top[1]);
    }
}

static void sme8_pack_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned h = u % MODEL_KV_HEADS, n0 = u / MODEL_KV_HEADS * SME8_SPAN, N = widen.N, stride = widen.stride;
    const unsigned n1 = n0 + SME8_SPAN < stride ? n0 + SME8_SPAN : stride;
    for (unsigned c = h * MODEL_HEAD_WIDTH; c < (h + 1) * MODEL_HEAD_WIDTH; c += 8) {
        const float32x4_t inverse[2] = {vld1q_f32(sme8.inverse + c), vld1q_f32(sme8.inverse + c + 4)};
        int8_t *kt = sme8.kt + ((size_t)h * QUADS + c % MODEL_HEAD_WIDTH / 4) * stride * 4;
        for (unsigned n = n0; n < n1; ++n) {
            float32x4_t k[2] = {vdupq_n_f32(0), vdupq_n_f32(0)}, v[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
            if (n < N) widen_row(0, n, c, k), widen_row(1, n, c, v);
            const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(k[0], inverse[0])), b = vcvtnq_s32_f32(vmulq_f32(k[1], inverse[1]));
            const int8x8_t q = vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
            vst1_lane_u32((uint32_t *)(kt + (size_t)n * 4), vreinterpret_u32_s8(q), 0);
            vst1_lane_u32((uint32_t *)(kt + ((size_t)stride + n) * 4), vreinterpret_u32_s8(q), 1);
            vst1q_f32(sme8.vt + (size_t)n * MODEL_KV + c, v[0]), vst1q_f32(sme8.vt + (size_t)n * MODEL_KV + c + 4, v[1]);
        }
    }
}

// a[n][32] = keys n of kt (count rounded up to 32) against the 32 queries q, as [quad][32][4].
__arm_locally_streaming __arm_new("za") static void sme8_scores(const int8_t *kt, size_t stride, const int8_t *q,
                                                               unsigned keys, int32_t (*a)[32])
{
    const svbool_t all = svptrue_b8(), all32 = svptrue_b32();
    for (unsigned n0 = 0; n0 < keys; n0 += 32) {
        svzero_za();
        for (unsigned d = 0; d < QUADS; ++d) {
            const int8_t *k = kt + ((size_t)d * stride + n0) * 4;
            const svint8_t k0 = svld1_s8(all, k), k1 = svld1_s8(all, k + 64);
            const svint8_t q0 = svld1_s8(all, q + (size_t)d * 128), q1 = svld1_s8(all, q + (size_t)d * 128 + 64);
            svmopa_za32_s8_m(0, all, all, k0, q0);
            svmopa_za32_s8_m(1, all, all, k1, q0);
            svmopa_za32_s8_m(2, all, all, k0, q1);
            svmopa_za32_s8_m(3, all, all, k1, q1);
        }
        for (unsigned i = 0; i < 16; ++i) {
            svst1_hor_za32(0, i, all32, a[n0 + i]);
            svst1_hor_za32(2, i, all32, a[n0 + i] + 16);
            svst1_hor_za32(1, i, all32, a[n0 + 16 + i]);
            svst1_hor_za32(3, i, all32, a[n0 + 16 + i] + 16);
        }
    }
}

// Task c: query head c / tiles, tokens 32 (c % tiles) on; sme_attend with int8 scores.
static void sme8_attend(const struct phase *p, unsigned c)
{
    static __thread float (*st)[32];
    static __thread unsigned capacity;
    const unsigned tiles = (p->tokens + 31) / 32, h = c / tiles, t0 = 32 * (c % tiles), g = h / GROUP_HEADS;
    const unsigned rows = p->tokens - t0 < 32 ? p->tokens - t0 : 32, base = p->position + t0, visible = base + rows;
    if (p->cols > capacity) {
        if (st) munmap(st, page_bytes((size_t)capacity * sizeof(*st)));
        st = kv_reserve(page_bytes((size_t)p->cols * sizeof(*st)));
        capacity = p->cols;
    }
    // Queries times the channel scales, in int8 per token on its own scale, as [quad][32][4].
    int8_t qt[QUADS][32][4] __attribute__((aligned(64))) = {0};
    float qs[32] = {0};
    for (unsigned r = 0; r < rows; ++r) {
        const float *q = p->query + (size_t)(t0 + r) * MODEL_Q + h * MODEL_HEAD_WIDTH, *scale = sme8.scale + g * MODEL_HEAD_WIDTH;
        float x[MODEL_HEAD_WIDTH];
        int8x16_t q8[MODEL_HEAD_WIDTH / 16];
        for (unsigned d = 0; d < MODEL_HEAD_WIDTH; d += 4)
            vst1q_f32(x + d, vmulq_f32(vmulq_n_f32(vld1q_f32(q + d), MODEL_ATTENTION_SCALE), vld1q_f32(scale + d)));
        qs[r] = query_int8(x, q8);
        for (unsigned d = 0; d < QUADS; ++d) memcpy(qt[d][r], (const int8_t *)q8 + 4 * d, 4);
    }
    static __thread int32_t a[SME_CHUNK][32];
    const int8_t *kt = sme8.kt + (size_t)g * QUADS * p->cols * 4;
    float32x4_t top[8], sum[8], q_scale[8];
    const uint32x4_t lane = {0, 1, 2, 3};
    for (unsigned j = 0; j < 8; ++j) top[j] = vdupq_n_f32(-INFINITY), sum[j] = vdupq_n_f32(0), q_scale[j] = vld1q_f32(qs + 4 * j);
    for (unsigned n0 = 0; n0 < visible; n0 += SME_CHUNK) {
        const unsigned end = visible - n0 < SME_CHUNK ? visible : n0 + SME_CHUNK;
        sme8_scores(kt + (size_t)n0 * 4, p->cols, qt[0][0], end - n0, a);
        for (unsigned n = n0; n < end; ++n)
            for (unsigned j = 0; j < 8; ++j) {
                float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a[n - n0] + 4 * j)), q_scale[j]);
                if (n >= base)
                    v = vbslq_f32(vcleq_u32(vdupq_n_u32(n - base), vaddq_u32(lane, vdupq_n_u32(4 * j))), v, vdupq_n_f32(-INFINITY));
                vst1q_f32(st[n] + 4 * j, v);
                top[j] = vmaxq_f32(top[j], v);
            }
    }
    float out[32][MODEL_HEAD_WIDTH];
    for (unsigned n0 = 0; n0 < visible; n0 += SME_CHUNK) {  // as sme_attend
        const unsigned end = visible - n0 < SME_CHUNK ? visible : n0 + SME_CHUNK;
        for (unsigned n = n0; n < end; ++n)
            for (unsigned j = 0; j < 8; ++j) {
                float32x4_t v = vld1q_f32(st[n] + 4 * j), e = exp_neon(vsubq_f32(v, top[j]));
                e = vbslq_f32(vceqq_f32(v, vdupq_n_f32(-INFINITY)), vdupq_n_f32(0), e);
                vst1q_f32(st[n] + 4 * j, e);
                sum[j] = vaddq_f32(sum[j], e);
            }
        sme_values((const float (*)[32])st + n0, end - n0, sme8.vt + (size_t)n0 * MODEL_KV + g * MODEL_HEAD_WIDTH, out, n0 > 0);
    }
    float inverse[32];
    for (unsigned j = 0; j < 8; ++j) vst1q_f32(inverse + 4 * j, vdivq_f32(vdupq_n_f32(1), sum[j]));
    for (unsigned r = 0; r < rows; ++r) {
        float *o = p->y[0] + (size_t)(t0 + r) * MODEL_Q + h * MODEL_HEAD_WIDTH;
        for (unsigned d = 0; d < MODEL_HEAD_WIDTH; d += 4) vst1q_f32(o + d, vmulq_n_f32(vld1q_f32(out[r] + d), inverse[r]));
    }
}

// Int8 scores for passes whose cache holds at least this many positions (MODEL_SME_INT8_FROM; above MODEL_CONTEXT:
// never). 8,192 as KIVI's default: 2 x 4,096-token rows of the 0.5B lost 0.0018 nat to it.
#ifndef SME_INT8_FROM
#define SME_INT8_FROM 8192
#endif
static unsigned sme8_from = SME_INT8_FROM;

// A block's attention with int8 scores: the keys' channel peaks over the cache, the int8 keys and FP32 values, the
// tasks. Like sme_attention, every block packs the whole cache again.
static void sme8_attention(const float *query, const struct kv_layer *kv, unsigned format, unsigned T, unsigned position,
                           float *mixed)
{
    if (MODEL_HEAD_WIDTH % 64) {
        sme_attention(query, kv, format, T, position, mixed, NULL);
        return;
    }
    static struct scratch keys, values, peaks;
    static size_t score_charge;
    const unsigned N = position + T, stride = (N + SME8_SPAN - 1) / SME8_SPAN * SME8_SPAN, spans = stride / SME8_SPAN;
    const size_t most = (size_t)MODEL_KV * KV_POSITIONS;
    sme8.kt = scratch_workspace(&keys, (size_t)MODEL_KV * stride, most);
    sme8.vt = scratch_workspace(&values, (size_t)MODEL_KV * stride * sizeof(float), most * sizeof(float));
    sme8.peak = scratch_workspace(&peaks, (size_t)MODEL_KV * spans * sizeof(float), most / SME8_SPAN * sizeof(float));
    memory_peak(&score_charge, (workers + 1) * (page_bytes((size_t)stride * 32 * sizeof(float)) + SME_CHUNK * 32 * sizeof(int32_t)));
    const uint64_t at = sme_stage(SME_STAGES, 0);
    widen = (typeof(widen)){NULL, NULL, *kv, format, N, stride, 0, position, 0, NULL, NULL};
    const unsigned filled = (N + SME8_SPAN - 1) / SME8_SPAN;
    tasks(sme8_peak_task, MODEL_KV_HEADS * filled);
    for (unsigned c = 0; c < MODEL_KV; ++c) {
        float top = 0;
        for (unsigned s = 0; s < filled; ++s) top = fmaxf(top, sme8.peak[(size_t)s * MODEL_KV + c]);
        sme8.scale[c] = top / 127, sme8.inverse[c] = top > 0 ? 127 / top : 0;
    }
    tasks(sme8_pack_task, MODEL_KV_HEADS * spans);
    struct phase *p = next_phase();
    *p = (struct phase){.task = sme8_attend, .first = {MODEL_HEADS * ((T + 31) / 32)}, .query = query,
                        .position = position, .tokens = T, .cols = stride, .y = {mixed}};
    run_pool(p);
    sme_stage(SME_ATTEND, at);
}
#endif
