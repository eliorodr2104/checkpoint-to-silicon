// Attention (technology attention): biases, RoPE, grouped-query attention over the KV cache split in chunks (NEON),
// their merge, and the SME base case for blocks. Included by native.c, one translation unit; the KV formats are native.c's.

static void add_bias(float *x, size_t offset, unsigned n)
{
    if (offset == SIZE_MAX) return;
    const uint16_t *bias = operand(offset);
    for (unsigned i = 0; i < n; ++i) x[i] += fp16(bias[i]);
}

static void rotate_heads(float *x, unsigned heads, unsigned pairs, const float *cosine, const float *sine)
{
    for (unsigned h = 0; h < heads; ++h) {
        float *head = x + h * MODEL_HEAD_WIDTH;
        for (unsigned j = 0; j < pairs; ++j) {
            const unsigned k = j + pairs;
            float a = head[j], b = head[k];
            head[j] = a * cosine[j] - b * sine[j];
            head[k] = b * cosine[j] + a * sine[j];
        }
    }
}

// One head of token t of the block (task = t * heads + head): a single pass with a running maximum,
// so no score buffer is needed and any thread can take any task.
// Grouped-query attention, split over positions as in flash decoding. One task = one token of the
// block, one KV head and one chunk of positions (about 8 chunks per token, 32 to 512 positions each); it handles the GROUP_HEADS query heads
// that share that KV head, so every key and value is read once instead of once per query head. Each
// task leaves a partial softmax (running maximum, denominator, weighted sum of values per head) and
// merge_attention combines the chunks.
#define ATTENTION_TILE 16
#define KEYS_AT_ONCE 4
#define GROUP_HEADS (MODEL_HEADS / MODEL_KV_HEADS)
struct partial {
    float maximum[GROUP_HEADS], denominator[GROUP_HEADS], sum[GROUP_HEADS][MODEL_HEAD_WIDTH];
};

// Positions per chunk for a token that sees `positions` positions: a function of the token alone, so its sums run in
// the same order in any block (a verification pass gives the logits a one-token step gives, and drafts stay exact).
static unsigned attention_span(unsigned positions)
{
    const unsigned span = ((positions + 7) / 8 + ATTENTION_TILE - 1) / ATTENTION_TILE * ATTENTION_TILE;
    return span < 32 ? 32 : span > 512 ? 512 : span;
}

#if MODEL_QSA
// Keep at most eight chunks as the indexed context grows. Only selected tiles perform attention arithmetic.
static unsigned qsa_attention_span(unsigned positions)
{
    const unsigned span = ((positions + 7) / 8 + ATTENTION_TILE - 1) / ATTENTION_TILE * ATTENTION_TILE;
    return span < 32 ? 32 : span;
}
#endif

// A head's query in int8 on its own scale, which it returns.
static float query_int8(const float *x, int8x16_t q8[MODEL_HEAD_WIDTH / 16])
{
    float32x4_t peak = vdupq_n_f32(0);
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(x + j)));
    const float top = vmaxvq_f32(peak), inverse = top > 0 ? 127 / top : 0;
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 16) {
        int16x8_t half[2];
        for (unsigned k = 0; k < 2; ++k)
            half[k] = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 8 * k), inverse))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 8 * k + 4), inverse))));
        q8[j / 16] = vcombine_s8(vqmovn_s16(half[0]), vqmovn_s16(half[1]));
    }
    return top / 127;
}

// Score up to three query heads against a tile, widening FP16 vectors directly into the two FMA chains.
// Four keys at a time for up to two heads, two for three heads to keep the accumulators in registers.
static inline __attribute__((always_inline)) void tile_scores(const void *keys, size_t stride, const float *query,
                                                             unsigned width, unsigned heads, unsigned n, bool half,
                                                             float (*weight)[ATTENTION_TILE])
{
    const unsigned step = heads == 3 ? 2 : 4;
    for (unsigned i = 0; i < n; i += step) {
        float32x4_t s[3][4][2];
        size_t rows[4];
        // The caller masks unused lanes. Reuse a live row there to keep tail loads in bounds.
        for (unsigned r = 0; r < step; ++r) rows[r] = (size_t)(i + (r < n - i ? r : 0)) * stride;
        for (unsigned h = 0; h < heads; ++h)
            for (unsigned r = 0; r < step; ++r) s[h][r][0] = s[h][r][1] = vdupq_n_f32(0);
        for (unsigned j = 0; j < width; j += 8) {
            float32x4_t k[4][2];
            for (unsigned r = 0; r < step; ++r) {
                if (half) {
                    const float16x8_t x = vld1q_f16((const kv_t *)keys + rows[r] + j);
                    k[r][0] = vcvt_f32_f16(vget_low_f16(x)), k[r][1] = vcvt_high_f32_f16(x);
                } else {
                    const float *x = (const float *)keys + rows[r] + j;
                    k[r][0] = vld1q_f32(x), k[r][1] = vld1q_f32(x + 4);
                }
            }
            for (unsigned h = 0; h < heads; ++h) {
                const float *q = query + (size_t)h * width + j;
                const float32x4_t q0 = vld1q_f32(q), q1 = vld1q_f32(q + 4);
                for (unsigned r = 0; r < step; ++r)
                    s[h][r][0] = vfmaq_f32(s[h][r][0], q0, k[r][0]), s[h][r][1] = vfmaq_f32(s[h][r][1], q1, k[r][1]);
            }
        }
        for (unsigned h = 0; h < heads; ++h) {
            float32x4_t t[4];
            for (unsigned r = 0; r < step; ++r) t[r] = vaddq_f32(s[h][r][0], s[h][r][1]);
            const float32x4_t pair = vpaddq_f32(t[0], t[1]);
            if (step == 4) vst1q_f32(weight[h] + i, vpaddq_f32(pair, vpaddq_f32(t[2], t[3])));
            else vst1_f32(weight[h] + i, vpadd_f32(vget_low_f32(pair), vget_high_f32(pair)));
        }
    }
}

// Four adjacent distances per vector. Each lane still adds the projection terms in rank order.
static void relative_tile(float *weight, unsigned n, unsigned closest, const float *relative, const float *proj,
                          unsigned rank, unsigned extent)
{
    const unsigned live = closest < extent ? (n < extent - closest ? n : extent - closest) : 0;
    if (live == ATTENTION_TILE) {
        float32x4_t bias[ATTENTION_TILE / 4] = {0};
        for (unsigned j = 0; j < rank; ++j) {
            const float *p = proj + (size_t)j * extent + closest;
            for (unsigned d = 0; d < ATTENTION_TILE / 4; ++d)
                bias[d] = vaddq_f32(bias[d], vmulq_n_f32(vld1q_f32(p + 4 * d), relative[j]));
        }
        for (unsigned d = 0; d < ATTENTION_TILE / 4; ++d) {
            const float32x4_t reverse = vrev64q_f32(bias[ATTENTION_TILE / 4 - 1 - d]);
            vst1q_f32(weight + 4 * d, vaddq_f32(vld1q_f32(weight + 4 * d), vextq_f32(reverse, reverse, 2)));
        }
        return;
    }
    float bias[ATTENTION_TILE] = {0};
    for (unsigned j = 0; j < rank && live; ++j) {
        const float *p = proj + (size_t)j * extent + closest;
        const float r = relative[j];
        unsigned d = 0;
        for (; d + 4 <= live; d += 4)
            vst1q_f32(bias + d, vaddq_f32(vld1q_f32(bias + d), vmulq_n_f32(vld1q_f32(p + d), r)));
        for (; d < live; ++d) bias[d] += r * p[d];
    }
    for (unsigned i = 0; i < n; ++i) weight[i] += bias[n - 1 - i];
}

// Values [at, at + 8) of rows stored as type, in FP32.
static inline void value_row(unsigned type, const void *rows, size_t at, float32x4_t v[2])
{
    if (type == KV_INT8) {
        const int16x8_t x = vmovl_s8(vld1_s8((const int8_t *)rows + at));
        v[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), v[1] = vcvtq_f32_s32(vmovl_high_s16(x));
        return;
    }
    const float16x8_t x = type == KV_FP16 ? vld1q_f16((const kv_t *)rows + at) : e4m3_half(vld1_s8((const int8_t *)rows + at));
    v[0] = vcvt_f32_f16(vget_low_f16(x)), v[1] = vcvt_high_f32_f16(x);
}

#if SME_PREFILL  // tech/sme_attention.c
static unsigned sme_decode_scores(const struct phase *p, const float (*query)[MODEL_HEAD_WIDTH], unsigned group,
                                  unsigned begin, unsigned end, unsigned closed, float (*weight)[512]);
static unsigned sme8_from;
static void sme8_attention(const float *query, const struct kv_layer *kv, unsigned format, unsigned T, unsigned position,
                           float *mixed);
static bool sme_scan(struct phase *p, unsigned rows, unsigned T);
#endif

// The partial of index task. done: its first positions, whole tiles, are in it already (scan_unit).
static void attend_chunk(const struct phase *p, unsigned task, unsigned done)
{
    uint64_t mark = attention_detail_start();
    const unsigned chunk = task % p->chunks, group = task / p->chunks % MODEL_KV_HEADS;
    const unsigned t = task / (p->chunks * MODEL_KV_HEADS), last = p->position + t;
    // A window: positions from first on, chunks from its tile; all a function of the token alone, as without one.
    const unsigned first = p->window && last + 1 > p->window ? last + 1 - p->window : 0;
    const unsigned from = first / ATTENTION_TILE * ATTENTION_TILE;
    const unsigned span =
#if MODEL_QSA
        p->qsa_partials ? qsa_attention_span(last + 1 - from) :
#endif
        attention_span(last + 1 - from);
    const unsigned begin = from + chunk * span + done;
    const unsigned end = begin - done + span < last + 1 ? begin - done + span : last + 1;
    struct partial *out = p->partials + task;
    if (begin >= end) {
        // This block pads shorter rows to the same chunk count. The merge skips sums with zero denominator.
        for (unsigned h = 0; h < GROUP_HEADS; ++h) out->maximum[h] = -INFINITY, out->denominator[h] = 0;
        detail_end(DETAIL_ATTENTION_SETUP, mark);
        return;
    }
    const unsigned key_type = kv_side(p->kv_format, 0), value_type = kv_side(p->kv_format, 1);
    const kv_t *keys16 = p->kv.keys;
    float query[GROUP_HEADS][MODEL_HEAD_WIDTH], query_scale[GROUP_HEADS];
    int8x16_t query8[GROUP_HEADS][MODEL_HEAD_WIDTH / 16];  // int8 keys: each head's query in int8 on its own scale
    // KIVI: plus what query8 leaves, in int8 on its own scale (one int8 query alone cost the 0.5B +0.0014 nat more).
    int8x16_t rest8[GROUP_HEADS][MODEL_HEAD_WIDTH / 16];
    float rest_scale[GROUP_HEADS];
    for (unsigned h = 0; h < GROUP_HEADS; ++h) {
        const float *q = p->query + (size_t)t * MODEL_Q + (group * GROUP_HEADS + h) * MODEL_HEAD_WIDTH;
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 4)
            vst1q_f32(query[h] + j, vmulq_n_f32(vld1q_f32(q + j), MODEL_ATTENTION_SCALE));
        if (!done) {
            out->maximum[h] = -INFINITY;
            out->denominator[h] = 0;
            memset(out->sum[h], 0, sizeof(out->sum[h]));
        }
        if (key_type == KV_INT8) query_scale[h] = query_int8(query[h], query8[h]);
    }
    const bool compact = p->kv_format == KV_COMPACT;
    // Compact: this token's complete groups are in codes too (as a one-token step reads them, so drafts stay exact).
    const unsigned own = (last + 1) / KIVI_GROUP * KIVI_GROUP;
    const unsigned closed = compact && own > p->kv.quantized ? own : p->kv.quantized;
    unsigned kivi_group = UINT_MAX;  // KIVI: the group query8 is for
    unsigned sme_end = begin;  // int8 tiles below it scored on the SME unit
    float sme_weight[GROUP_HEADS][512];
    detail_end(DETAIL_ATTENTION_SETUP, mark);
    uint64_t stage[4] = {0};
    mark = mark ? mach_absolute_time() : 0;
#if SME_PREFILL
    if (!p->kv_spill_state
#if MODEL_QSA
        && !p->qsa_partials
#endif
    )
        sme_end = sme_decode_scores(p, (const float (*)[MODEL_HEAD_WIDTH])query, group, begin, end, closed, sme_weight);
#endif
    unsigned row = p->slots ? begin % p->slots : begin;
    _Static_assert(KIVI_GROUP % ATTENTION_TILE == 0, "attention tiles cannot straddle compact KV groups");
    struct kv_spill_lease spill = {0};
    unsigned spill_group = UINT_MAX;
    for (unsigned tile = begin; tile < end; tile += ATTENTION_TILE) {
#ifdef MODEL_DENSE_PAGE_SELECTION
        if (p->attention_pages && !p->attention_pages[(size_t)(tile / ATTENTION_TILE) * MODEL_KV_HEADS + group]) {
            row += ATTENTION_TILE;  // selection is positional FP16 only
            continue;
        }
#endif
        const unsigned n = end - tile < ATTENTION_TILE ? end - tile : ATTENTION_TILE;
#if MODEL_QSA
        const uint16_t selected = p->qsa_mask ? p->qsa_mask[(size_t)t * p->qsa_stride + tile / ATTENTION_TILE] : UINT16_MAX;
        if (!selected) {
            row += ATTENTION_TILE;
            continue;
        }
#endif
        // KIVI: a tile of a group in codes scores in int8, each head's query times the group's channel scales.
        const bool codes = tile < closed;
        const unsigned tile_type = codes ? KV_INT8 : key_type;
        // The tile's rows: FP16 or e4m3 keys MODEL_KV apart, int8 keys key_stride apart, values, their scales.
        // A ring's tiles are contiguous (slots % 16 == 0). Only crossing its end changes the row walk.
        const kv_t *key16 = keys16 + (size_t)row * MODEL_KV + group * MODEL_HEAD_WIDTH;
        const int8_t *keys8;
        const void *values;
        const float *value_scale = NULL, *channel = NULL;
        size_t key_stride = MODEL_KV, value_stride = MODEL_KV, scale_stride = MODEL_KV_HEADS;
        if (compact) {
            const unsigned g = tile / KIVI_GROUP;
            const int8_t *block;
            if (__builtin_expect(p->kv_spill_state != 0, 0)) {
                if (spill_group != g) {
                    if (spill.slot) kv_spill_release(&kv_spill, &spill);
                    const unsigned state = p->kv_spill_state - 1;
                    const bool found = p->kv_spill_hot_only ? kv_spill_hot_page(&kv_spill, state, g, &spill)
                                                            : kv_spill_acquire(&kv_spill, state, g, &spill);
                    if (!found) {
                        fprintf(stderr, "MODEL_KV_SPILL: KV load failed: %s\n", strerror(p->kv_spill_hot_only ? EIO : errno));
                        fflush(stderr);
                        _Exit(EXIT_FAILURE);  // other workers can still hold leases
                    }
                    spill_group = g;
                }
                block = (const int8_t *)spill.data + (size_t)group * COMPACT_BLOCK;
            } else
                block = compact_block(&p->kv, g, group);
            key16 = keys16 + (size_t)(tile % (2 * KIVI_GROUP)) * MODEL_KV + group * MODEL_HEAD_WIDTH;
            keys8 = block + tile % KIVI_GROUP * COMPACT_ROW, values = keys8 + MODEL_HEAD_WIDTH;
            key_stride = value_stride = COMPACT_ROW, scale_stride = 1;
            value_scale = compact_value_scales(block) + tile % KIVI_GROUP, channel = compact_key_scales(block);
        } else {
            const size_t at = (size_t)row * MODEL_KV + group * MODEL_HEAD_WIDTH;
            keys8 = (const int8_t *)(codes ? p->kv.codes : p->kv.keys) + at;
            values = (const unsigned char *)p->kv.values + at * kv_bytes(value_type);
            if (p->kv.value_scales) value_scale = p->kv.value_scales + (size_t)row * MODEL_KV_HEADS + group;
            if (codes) channel = p->kv.key_scales + (size_t)(tile / KIVI_GROUP) * MODEL_KV + group * MODEL_HEAD_WIDTH;
        }
        if (codes && tile >= sme_end && tile / KIVI_GROUP != kivi_group) {
            kivi_group = tile / KIVI_GROUP;
            for (unsigned h = 0; h < GROUP_HEADS; ++h) {
                float x[MODEL_HEAD_WIDTH];
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 4) vst1q_f32(x + j, vmulq_f32(vld1q_f32(query[h] + j), vld1q_f32(channel + j)));
                query_scale[h] = query_int8(x, query8[h]);
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 16)
                    for (unsigned k = 0; k < 16; ++k) x[j + k] -= query_scale[h] * ((const int8_t *)&query8[h][j / 16])[k];
                rest_scale[h] = query_int8(x, rest8[h]);
            }
        }
        const float *key_scale = key_type == KV_FP16 ? NULL : p->kv.key_scales + (size_t)row * MODEL_KV_HEADS + group;
        float weight[GROUP_HEADS][ATTENTION_TILE];
#if MODEL_GPU_HYBRID_ATTENTION
        if (p->hybrid_qk.scores) {
            for (unsigned h = 0; h < GROUP_HEADS; ++h) {
                const float *scores = p->hybrid_qk.scores + ((size_t)t * MODEL_HEADS + group * GROUP_HEADS + h) * p->hybrid_qk.keys;
                for (unsigned i = 0; i < n; ++i)
                    weight[h][i] = tile + i < p->hybrid_qk.first ? 0 : scores[tile + i - p->hybrid_qk.first];
            }
        } else
#endif
        if (tile < sme_end)
            for (unsigned h = 0; h < GROUP_HEADS; ++h) memcpy(weight[h], sme_weight[h] + (tile - begin), n * sizeof(float));
        else if (tile_type == KV_FP16 && GROUP_HEADS <= 3)
            tile_scores(key16, MODEL_KV, query[0], MODEL_HEAD_WIDTH, GROUP_HEADS, n, true, weight);
        else if (tile_type != KV_INT8) {
            // Widen once for head groups above three, and for e4m3's software conversion.
            float wide[ATTENTION_TILE][MODEL_HEAD_WIDTH];
            for (unsigned i = 0; i < n; ++i)
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 8) {
                    const size_t at = (size_t)i * MODEL_KV + j;
                    const float16x8_t k = key_type == KV_FP16 ? vld1q_f16(key16 + at) : e4m3_half(vld1_s8(keys8 + at));
                    vst1q_f32(wide[i] + j, vcvt_f32_f16(vget_low_f16(k)));
                    vst1q_f32(wide[i] + j + 4, vcvt_high_f32_f16(k));
                }
            unsigned h = 0;
            for (; h + 2 <= GROUP_HEADS; h += 2)
                tile_scores(wide, MODEL_HEAD_WIDTH, query[h], MODEL_HEAD_WIDTH, 2, n, false, weight + h);
            if (h < GROUP_HEADS)
                tile_scores(wide, MODEL_HEAD_WIDTH, query[h], MODEL_HEAD_WIDTH, 1, n, false, weight + h);
        }
        for (unsigned h = 0; h < GROUP_HEADS; ++h)
            for (unsigned i = 0; tile_type == KV_INT8 && tile >= sme_end && i < n; i += KEYS_AT_ONCE) {
                const unsigned m = n - i < KEYS_AT_ONCE ? n - i : KEYS_AT_ONCE;
                int32x4_t s[KEYS_AT_ONCE], s2[KEYS_AT_ONCE];
                for (unsigned r = 0; r < KEYS_AT_ONCE; ++r) s[r] = s2[r] = vdupq_n_s32(0);
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 16; ++j)
                    for (unsigned r = 0; r < m; ++r) {
                        const int8x16_t k = vld1q_s8(keys8 + (size_t)(i + r) * key_stride + 16 * j);
                        s[r] = vdotq_s32(s[r], query8[h][j], k);
                        if (codes) s2[r] = vdotq_s32(s2[r], rest8[h][j], k);
                    }
                for (unsigned r = 0; r < m; ++r)
                    weight[h][i + r] = codes ? (float)vaddvq_s32(s[r]) * query_scale[h] + (float)vaddvq_s32(s2[r]) * rest_scale[h]
                                             : (float)vaddvq_s32(s[r]) * query_scale[h] * key_scale[(i + r) * MODEL_KV_HEADS];
            }
        mark = detail_lap(mark, &stage[0]);
        // The heads side by side, so that no head's chain of maxima or sums waits on its own latency; each head
        // still adds its weights in position order.
        float total[GROUP_HEADS];
        for (unsigned h = 0; h < GROUP_HEADS; ++h) {
            for (unsigned i = 0; key_type == KV_E4M3 && i < n; ++i) weight[h][i] *= key_scale[i * MODEL_KV_HEADS];
            for (unsigned i = 0; tile + i < first && i < n; ++i) weight[h][i] = -INFINITY;  // before the window
#if MODEL_QSA
            if (selected != UINT16_MAX)
                for (unsigned i = 0; i < n; ++i)
                    if (!(selected >> i & 1)) weight[h][i] = -INFINITY;
#endif
            if (p->proj) {  // the relative bias of each position closer than extent
                const float *r = p->relative + ((size_t)t * MODEL_HEADS + group * GROUP_HEADS + h) * p->d_rel;
                relative_tile(weight[h], n, last - (tile + n - 1), r, p->proj, p->d_rel, p->extent);
            }
            mark = detail_lap(mark, &stage[1]);
            for (unsigned i = n; i < ATTENTION_TILE; ++i) weight[h][i] = -INFINITY;
            float32x4_t peak = vdupq_n_f32(out->maximum[h]);
            for (unsigned i = 0; i < ATTENTION_TILE; i += 4) peak = vmaxq_f32(peak, vld1q_f32(weight[h] + i));
            const float top = vmaxvq_f32(peak);
            const float rescale = isfinite(top) && top == out->maximum[h] ? 1.0f : expf(out->maximum[h] - top);
            total[h] = out->denominator[h] * rescale;
            if (rescale != 1)
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 4)
                    vst1q_f32(out->sum[h] + j, vmulq_n_f32(vld1q_f32(out->sum[h] + j), rescale));
            if (n == 16) expf_rows_16(weight[h], top);
            else expf_rows(weight[h], n, top);
            out->maximum[h] = top;
            mark = detail_lap(mark, &stage[2]);
        }
        for (unsigned i = 0; i < n; ++i)
            for (unsigned h = 0; h < GROUP_HEADS; ++h) total[h] += weight[h][i];
        for (unsigned h = 0; h < GROUP_HEADS; ++h) out->denominator[h] = total[h];
        // 8-bit rows: each value row's scale goes into its weights.
        if (value_type != KV_FP16)
            for (unsigned h = 0; h < GROUP_HEADS; ++h)
                for (unsigned i = 0; i < n; ++i) weight[h][i] *= value_scale[i * scale_stride];
        mark = detail_lap(mark, &stage[2]);
        // Values in slices of 8 dimensions, the slice of every query head in registers, the weights of four
        // positions in one register per head.
        for (unsigned slice = 0; slice < MODEL_HEAD_WIDTH; slice += 8) {
            float32x4_t acc[GROUP_HEADS][2];
            for (unsigned h = 0; h < GROUP_HEADS; ++h)
                acc[h][0] = vld1q_f32(out->sum[h] + slice), acc[h][1] = vld1q_f32(out->sum[h] + slice + 4);
            unsigned i = 0;
#if MODEL_QSA
            if (selected != UINT16_MAX) {
                // Inactive lanes have no values, even if a masked-out cached value is nonfinite.
                for (; i < n; ++i) {
                    if (!(selected >> i & 1)) continue;
                    float32x4_t v[2];
                    value_row(value_type, values, slice + (size_t)i * value_stride, v);
                    for (unsigned h = 0; h < GROUP_HEADS; ++h)
                        for (unsigned k = 0; k < 2; ++k) acc[h][k] = vfmaq_n_f32(acc[h][k], v[k], weight[h][i]);
                }
            }
#endif
            for (; i + 4 <= n; i += 4) {
                float32x4_t w[GROUP_HEADS], v[4][2];
                for (unsigned h = 0; h < GROUP_HEADS; ++h) w[h] = vld1q_f32(weight[h] + i);
                for (unsigned r = 0; r < 4; ++r) value_row(value_type, values, slice + (size_t)(i + r) * value_stride, v[r]);
                for (unsigned h = 0; h < GROUP_HEADS; ++h)
                    for (unsigned k = 0; k < 2; ++k) {
                        acc[h][k] = vfmaq_laneq_f32(acc[h][k], v[0][k], w[h], 0);
                        acc[h][k] = vfmaq_laneq_f32(acc[h][k], v[1][k], w[h], 1);
                        acc[h][k] = vfmaq_laneq_f32(acc[h][k], v[2][k], w[h], 2);
                        acc[h][k] = vfmaq_laneq_f32(acc[h][k], v[3][k], w[h], 3);
                    }
            }
            for (; i < n; ++i) {
                float32x4_t v[2];
                value_row(value_type, values, slice + (size_t)i * value_stride, v);
                for (unsigned h = 0; h < GROUP_HEADS; ++h)
                    for (unsigned k = 0; k < 2; ++k) acc[h][k] = vfmaq_n_f32(acc[h][k], v[k], weight[h][i]);
            }
            for (unsigned h = 0; h < GROUP_HEADS; ++h)
                vst1q_f32(out->sum[h] + slice, acc[h][0]), vst1q_f32(out->sum[h] + slice + 4, acc[h][1]);
        }
        row += ATTENTION_TILE;
        if (row == p->slots) row = 0;
        mark = detail_lap(mark, &stage[3]);
    }
    if (spill.slot) kv_spill_release(&kv_spill, &spill);
    if (mark)
        for (unsigned i = 0; i < 4; ++i)
            atomic_fetch_add_explicit(&detail_ticks[DETAIL_ATTENTION_QK + i], stage[i], memory_order_relaxed);
}

static void attend_group(const struct phase *p, unsigned task)
{
    if (p->by_chunk) {  // the partials' order is by token
        const unsigned r = task / p->by_chunk, t = task % p->by_chunk;
        task = (t * MODEL_KV_HEADS + r % MODEL_KV_HEADS) * p->chunks + p->chunk_from + r / MODEL_KV_HEADS;
    }
    attend_chunk(p, task, 0);
}

// Softmax over all chunks of each (token, query head): rescale every chunk to the common maximum. One (token, KV head)
// group at a time: its GROUP_HEADS heads read only that group's chunks and write only their own rows of mixed.
static void merge_group(const struct phase *p, unsigned t, unsigned group, float *mixed)
{
    const struct partial *chunk = p->partials + (size_t)(t * MODEL_KV_HEADS + group) * p->chunks;
    for (unsigned h = 0; h < GROUP_HEADS; ++h) {
        const float sink = p->sinks ? p->sinks[(size_t)t * MODEL_HEADS + group * GROUP_HEADS + h] : -INFINITY;
        float top = sink, total = 0;  // a sink: one more logit without a value
        for (unsigned c = 0; c < p->chunks; ++c) top = fmaxf(top, chunk[c].maximum[h]);
        if (p->sinks) total = expf(sink - top);
        float32x4_t acc[MODEL_HEAD_WIDTH / 4];
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 4; ++j) acc[j] = vdupq_n_f32(0);
        for (unsigned c = 0; c < p->chunks; ++c) {
            if (chunk[c].denominator[h] == 0) continue;  // chunk beyond this token's position
            float factor = expf(chunk[c].maximum[h] - top);
            total += chunk[c].denominator[h] * factor;
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 4; ++j)
                acc[j] = vfmaq_n_f32(acc[j], vld1q_f32(chunk[c].sum[h] + 4 * j), factor);
        }
        float *out = mixed + (size_t)t * MODEL_Q + (group * GROUP_HEADS + h) * MODEL_HEAD_WIDTH;
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 4; ++j) vst1q_f32(out + 4 * j, vmulq_n_f32(acc[j], 1 / total));
    }
}

// The merge of a block of 16 tokens or more runs over the (token, KV head) groups in the pool after the chunk phase; the
// groups share nothing, so the bytes are those of the serial merge, which shorter blocks keep on main.
static struct {
    const struct phase *p;
    float *mixed;
} merge_job;

static void merge_span(void *context, unsigned first, unsigned last)
{
    (void)context;
    for (unsigned i = first; i < last; ++i) merge_group(merge_job.p, i / MODEL_KV_HEADS, i % MODEL_KV_HEADS, merge_job.mixed);
}

static void merge_attention(const struct phase *p, unsigned T, float *mixed)
{
    const uint64_t mark = attention_detail_start();
    if (T >= 16) {
        merge_job.p = p, merge_job.mixed = mixed;
        span_run(merge_span, NULL, T * MODEL_KV_HEADS, 16);
    } else
        for (unsigned t = 0; t < T; ++t)
            for (unsigned group = 0; group < MODEL_KV_HEADS; ++group) merge_group(p, t, group, mixed);
    detail_end(DETAIL_ATTENTION_MERGE, mark);
}

#if SME_PREFILL
// Attention of a block on the SME unit, FP32 throughout. Per KV head the keys are transposed once; per query head
// and tile of 32 tokens, scores^T = K Q^T (rows: keys, columns: the 32 queries; sme_outer, tech/bf16.c), a causal
// softmax down the columns with NEON outside streaming mode, then out = P V.
// out = P V over keys [0, keys), or out += it (more): the sums go on from out in ZA, in the same order as in one call.
__arm_locally_streaming __arm_new("za") static void sme_values(const float (*st)[32], unsigned keys, const float *v,
                                                            float (*out)[MODEL_HEAD_WIDTH], bool more)
{
    enum { SLICE = MODEL_HEAD_WIDTH < 64 ? MODEL_HEAD_WIDTH : 64, TILES = SLICE / 16 };  // ZA tiles of 16 columns used
    const svbool_t all = svptrue_b32();
    for (unsigned slice = 0; slice < MODEL_HEAD_WIDTH; slice += SLICE)
    for (unsigned half = 0; half < 2; ++half) {
        svzero_za();
        for (unsigned i = 0; i < 16 && more; ++i) {
            svld1_hor_za32(0, i, all, out[16 * half + i] + slice);
            if (TILES > 1) svld1_hor_za32(1, i, all, out[16 * half + i] + slice + 16);
            if (TILES > 2) svld1_hor_za32(2, i, all, out[16 * half + i] + slice + 32);
            if (TILES > 3) svld1_hor_za32(3, i, all, out[16 * half + i] + slice + 48);
        }
        for (unsigned n = 0; n < keys; ++n) {
            svfloat32_t p = svld1_f32(all, st[n] + 16 * half);
            const float *row = v + (size_t)n * MODEL_KV + slice;
            svmopa_za32_f32_m(0, all, all, p, svld1_f32(all, row));
            if (TILES > 1) svmopa_za32_f32_m(1, all, all, p, svld1_f32(all, row + 16));
            if (TILES > 2) svmopa_za32_f32_m(2, all, all, p, svld1_f32(all, row + 32));
            if (TILES > 3) svmopa_za32_f32_m(3, all, all, p, svld1_f32(all, row + 48));
        }
        for (unsigned i = 0; i < 16; ++i) {
            svst1_hor_za32(0, i, all, out[16 * half + i] + slice);
            if (TILES > 1) svst1_hor_za32(1, i, all, out[16 * half + i] + slice + 16);
            if (TILES > 2) svst1_hor_za32(2, i, all, out[16 * half + i] + slice + 32);
            if (TILES > 3) svst1_hor_za32(3, i, all, out[16 * half + i] + slice + 48);
        }
    }
}

// A key at offset a from the query tile contributes only to rows with 0 <= row - a < extent.
static inline void sme_add_relative(float *score, const float *bias, unsigned rows, unsigned extent, int a)
{
    const int limit = a + (int)extent;
    if (limit <= 0) return;
    const unsigned stop = (unsigned)limit < rows ? (unsigned)limit : rows;
    for (unsigned r = a > 0 ? (unsigned)a : 0; r < stop; ++r)
        score[r] += bias[(size_t)r * extent + (unsigned)((int)r - a)];
}

// Task c of the attention phase: query head c / tiles, tokens 32 (c % tiles) on; p->keys holds the transposed
// keys of every KV head ([head][dimension][p->cols]). Two passes by SME_CHUNK keys, each on a chunk still in L1:
// scores, mask and maximum; then exponentials, sums and values. One pass per step over all the scores (2 MB per task
// at 16k) went over them four times; the numbers are those of one pass per step.
#define SME_CHUNK 256
static void sme_attend(const struct phase *p, unsigned c)
{
    static struct scratch scores[POOL_MAX + 1];  // one per thread that runs this task (scratch_get)
    static _Atomic unsigned threads;
    static __thread struct scratch *mine;
    static __thread float *bias;  // per extent, not per context
    static __thread unsigned bias_capacity;
    if (!mine) {
        const unsigned i = atomic_fetch_add(&threads, 1);
        check(i <= POOL_MAX, "attention: more threads than scratch buffers");
        mine = scores + i;
    }
    const unsigned tiles = (p->tokens + 31) / 32, h = c / tiles, t0 = 32 * (c % tiles), g = h / GROUP_HEADS;
    const unsigned rows = p->tokens - t0 < 32 ? p->tokens - t0 : 32, base = p->position + t0, visible = base + rows;
    float (*st)[32] = scratch_get(mine, (size_t)p->cols * sizeof(*st), (size_t)KV_POSITIONS * sizeof(*st));
    float qt[MODEL_HEAD_WIDTH][32], out[32][MODEL_HEAD_WIDTH];
    for (unsigned r = 0; r < 32; ++r)
        for (unsigned d = 0; d < MODEL_HEAD_WIDTH; ++d)
            qt[d][r] = r < rows ? p->query[(size_t)(t0 + r) * MODEL_Q + h * MODEL_HEAD_WIDTH + d] * MODEL_ATTENTION_SCALE : 0;
    // Relative bias rows: bias[r][d] = r_r . proj[:, d], the query's bias at distance d < extent.
    if (p->proj) {
        if (32 * p->extent > bias_capacity) {
            if (bias) munmap(bias, page_bytes((size_t)bias_capacity * sizeof(float)));
            bias = kv_reserve(page_bytes(32 * (size_t)p->extent * sizeof(float)));
            bias_capacity = 32 * p->extent;
        }
        for (unsigned r = 0; r < rows; ++r) {
            const float *q = p->relative + ((size_t)(t0 + r) * MODEL_HEADS + h) * p->d_rel;
            float *b = bias + (size_t)r * p->extent;
            memset(b, 0, p->extent * sizeof(float));
            for (unsigned j = 0; j < p->d_rel; ++j)
                for (unsigned d = 0; d < p->extent; ++d) b[d] += q[j] * p->proj[(size_t)j * p->extent + d];
        }
    }
    // Key i is position start + i, visible to query r (position base + r) when it is not after it and, with a window,
    // closer than the window: only keys from base on, or within the window's edge, are masked.
    const unsigned start = p->start, lowest = p->window && base + 1 > p->window + start ? base + 1 - p->window - start : 0;
    float32x4_t top[8], sum[8];
    const int32x4_t lane = {0, 1, 2, 3};
    for (unsigned j = 0; j < 8; ++j) {
        top[j] = vdupq_n_f32(-INFINITY), sum[j] = vdupq_n_f32(0);
        if (p->sinks) {  // a sink: one more logit per query, without a value
            float sink[4];
            for (unsigned k = 0; k < 4; ++k)
                sink[k] = 4 * j + k < rows ? p->sinks[(size_t)(t0 + 4 * j + k) * MODEL_HEADS + h] : -INFINITY;
            top[j] = vld1q_f32(sink);
        }
    }
    const unsigned keys = visible - start;
    // FMOPA loads and stores full 32-row tiles. Align the score origin without adding earlier keys to the softmax.
    for (unsigned n0 = lowest / 32 * 32; n0 < keys; n0 += SME_CHUNK) {
        const unsigned end = keys - n0 < SME_CHUNK ? keys : n0 + SME_CHUNK;
        sme_outer(p->keys + (size_t)g * MODEL_HEAD_WIDTH * p->cols + n0, p->cols, qt[0], end - n0, st + n0, MODEL_HEAD_WIDTH);
        for (unsigned n = n0 < lowest ? lowest : n0; n < end; ++n) {
            const int a = (int)(start + n) - (int)base;  // key position - base: masked lanes r < a, or r >= a + window
            const bool causal = a > 0 || (!p->window && a == 0), windowed = p->window && a + (int)p->window <= 31;
            if (causal || windowed || (a == 0 && p->window))
                for (unsigned j = 0; j < 8; ++j) {
                    const int32x4_t r = vaddq_s32(lane, vdupq_n_s32(4 * (int)j));
                    uint32x4_t keep = vcleq_s32(vdupq_n_s32(a), r);
                    if (p->window) keep = vandq_u32(keep, vcltq_s32(r, vdupq_n_s32(a + (int)p->window)));
                    vst1q_f32(st[n] + 4 * j, vbslq_f32(keep, vld1q_f32(st[n] + 4 * j), vdupq_n_f32(-INFINITY)));
                }
            if (p->proj) sme_add_relative(st[n], bias, rows, p->extent, a);
            for (unsigned j = 0; j < 8; ++j) top[j] = vmaxq_f32(top[j], vld1q_f32(st[n] + 4 * j));
        }
    }
    if (p->sinks)
        for (unsigned j = 0; j < 8; ++j) {
            float sink[4];
            for (unsigned k = 0; k < 4; ++k)
                sink[k] = 4 * j + k < rows ? p->sinks[(size_t)(t0 + 4 * j + k) * MODEL_HEADS + h] : -INFINITY;
            const float32x4_t v = vld1q_f32(sink);
            sum[j] = vbslq_f32(vceqq_f32(v, vdupq_n_f32(-INFINITY)), vdupq_n_f32(0), exp_neon(vsubq_f32(v, top[j])));
        }
    for (unsigned n0 = lowest; n0 < keys; n0 += SME_CHUNK) {
        const unsigned end = keys - n0 < SME_CHUNK ? keys : n0 + SME_CHUNK;
        for (unsigned n = n0; n < end; ++n)
            for (unsigned j = 0; j < 8; ++j) {
                float32x4_t v = vld1q_f32(st[n] + 4 * j), e = exp_neon(vsubq_f32(v, top[j]));
                e = vbslq_f32(vceqq_f32(v, vdupq_n_f32(-INFINITY)), vdupq_n_f32(0), e);
                vst1q_f32(st[n] + 4 * j, e);
                sum[j] = vaddq_f32(sum[j], e);
            }
        sme_values((const float (*)[32])st + n0, end - n0, p->values + (size_t)n0 * MODEL_KV + g * MODEL_HEAD_WIDTH, out, n0 > lowest);
    }
    float inverse[32];
    for (unsigned j = 0; j < 8; ++j) vst1q_f32(inverse + 4 * j, vdivq_f32(vdupq_n_f32(1), sum[j]));
    for (unsigned r = 0; r < rows; ++r) {
        float *o = p->y[0] + (size_t)(t0 + r) * MODEL_Q + h * MODEL_HEAD_WIDTH;
        for (unsigned d = 0; d < MODEL_HEAD_WIDTH; d += 4) vst1q_f32(o + d, vmulq_n_f32(vld1q_f32(out[r] + d), inverse[r]));
    }
}

// The cache widened for sme_attend: one pool unit per KV head and WIDEN_SPAN positions, in every KV format (was a
// serial loop on main). FP16 and e4m3 widen exactly and an 8-bit code times its scale is one product, so the copy is
// bit-identical to the scalar one it replaces; keys are transposed 4 positions x 4 channels at a time in registers.
#define WIDEN_SPAN 32
// A ring (slots rows): positions before `position` from its rows, the block's own from own_keys/own_values; keys are
// widened from position start (index n - start).
static struct {
    float *kt, *vt;
    struct kv_layer kv;
    unsigned format, N, stride, slots, position, start;
    const kv_t *own_keys, *own_values;
} widen;

// Channels [c, c + 8) of position n's key (side 0) or value (1), in FP32.
static inline void widen_row(unsigned side, unsigned n, unsigned c, float32x4_t v[2])
{
    const struct kv_layer *kv = &widen.kv;
    const unsigned h = c / MODEL_HEAD_WIDTH, j = c % MODEL_HEAD_WIDTH;
    if (widen.slots) {
        const kv_t *rows = n < widen.position ? (const kv_t *)(side ? kv->values : kv->keys) + (size_t)(n % widen.slots) * MODEL_KV
                                              : (side ? widen.own_values : widen.own_keys) + (size_t)(n - widen.position) * MODEL_KV;
        value_row(KV_FP16, rows, c, v);
        return;
    }
    if (widen.format == KV_COMPACT) {
        const int8_t *block = compact_block(kv, n / KIVI_GROUP, h);
        if (side) {  // int8 values, one scale per position
            value_row(KV_INT8, block + n % KIVI_GROUP * COMPACT_ROW + MODEL_HEAD_WIDTH, j, v);
            const float scale = compact_value_scales(block)[n % KIVI_GROUP];
            v[0] = vmulq_n_f32(v[0], scale), v[1] = vmulq_n_f32(v[1], scale);
        } else if (n < widen.N / KIVI_GROUP * KIVI_GROUP) {  // a complete group: codes times channel scales
            value_row(KV_INT8, block + n % KIVI_GROUP * COMPACT_ROW, j, v);
            const float *scale = compact_key_scales(block) + j;
            v[0] = vmulq_f32(v[0], vld1q_f32(scale)), v[1] = vmulq_f32(v[1], vld1q_f32(scale + 4));
        } else  // the open group, from the ring
            value_row(KV_FP16, kv->keys, (size_t)(n % (2 * KIVI_GROUP)) * MODEL_KV + c, v);
        return;
    }
    const unsigned type = kv_side(widen.format, side);
    value_row(type, side ? kv->values : kv->keys, (size_t)n * MODEL_KV + c, v);
    if (type == KV_FP16) return;
    const float scale = (side ? kv->value_scales : kv->key_scales)[(size_t)n * MODEL_KV_HEADS + h];
    v[0] = vmulq_n_f32(v[0], scale), v[1] = vmulq_n_f32(v[1], scale);
}

static void widen_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned h = u % MODEL_KV_HEADS, n0 = u / MODEL_KV_HEADS * WIDEN_SPAN, N = widen.N - widen.start, stride = widen.stride;
    const unsigned S = widen.start;  // index n holds position S + n
    const unsigned n1 = n0 + WIDEN_SPAN < N ? n0 + WIDEN_SPAN : N;
    for (unsigned c = h * MODEL_HEAD_WIDTH; c < (h + 1) * MODEL_HEAD_WIDTH; c += 8) {
        float *kt = widen.kt + (size_t)c * stride;
        unsigned n = n0;
        for (; n + 4 <= n1; n += 4) {
            float32x4_t r[4][2];
            for (unsigned i = 0; i < 4; ++i) widen_row(0, S + n + i, c, r[i]);
            for (unsigned k = 0; k < 2; ++k) {  // rows: positions; out: channels 4 k + i
                const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(r[0][k], r[1][k])), t1 = vreinterpretq_f64_f32(vtrn2q_f32(r[0][k], r[1][k]));
                const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(r[2][k], r[3][k])), t3 = vreinterpretq_f64_f32(vtrn2q_f32(r[2][k], r[3][k]));
                vst1q_f32(kt + (size_t)(4 * k) * stride + n, vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)));
                vst1q_f32(kt + (size_t)(4 * k + 1) * stride + n, vreinterpretq_f32_f64(vtrn1q_f64(t1, t3)));
                vst1q_f32(kt + (size_t)(4 * k + 2) * stride + n, vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)));
                vst1q_f32(kt + (size_t)(4 * k + 3) * stride + n, vreinterpretq_f32_f64(vtrn2q_f64(t1, t3)));
            }
        }
        for (; n < n1; ++n) {
            float32x4_t r[2];
            float row[8];
            widen_row(0, S + n, c, r);
            vst1q_f32(row, r[0]), vst1q_f32(row + 4, r[1]);
            for (unsigned i = 0; i < 8; ++i) kt[(size_t)i * stride + n] = row[i];
        }
        if (n1 == N)
            for (unsigned i = 0; i < 8; ++i) memset(kt + (size_t)i * stride + N, 0, (stride - N) * sizeof(float));
        for (n = n0; n < n1; ++n) {
            float32x4_t v[2];
            widen_row(1, S + n, c, v);
            vst1q_f32(widen.vt + (size_t)n * MODEL_KV + c, v[0]), vst1q_f32(widen.vt + (size_t)n * MODEL_KV + c + 4, v[1]);
        }
    }
}

// The cache is widened for the FP32 outer products: keys transposed, values as they are. Every block widens all of
// it again (0.5B: 0.4 s of 2.7 s attention at 8k, 1.3 of 14.5 at 16k), and that keeps it in L2 for the tasks: copies
// per layer widened once made the attention 1.5x slower (cold in DRAM), FP16 values read from the cache too.
static void sme_attention(const float *query, const struct kv_layer *kv, unsigned format, unsigned T, unsigned position,
                          float *mixed, const struct phase *options)
{
    static struct scratch widened[2];
    static size_t score_charge, bias_charge;
    const unsigned start = options ? options->start : 0, N = position + T, stride = (N - start + 31) / 32 * 32;
    const size_t bytes = (size_t)MODEL_KV * stride * sizeof(float), most = (size_t)MODEL_KV * KV_POSITIONS * sizeof(float);
    float *kt = scratch_workspace(widened, bytes, most), *vt = scratch_workspace(widened + 1, bytes, most);
    const unsigned threads = workers + 1;
    memory_peak(&score_charge, threads * page_bytes((size_t)stride * 32 * sizeof(float)));
    if (options && options->proj)
        memory_peak(&bias_charge, threads * page_bytes((size_t)options->extent * 32 * sizeof(float)));
    const uint64_t at = sme_stage(SME_STAGES, 0);
    widen = (typeof(widen)){kt, vt, *kv, format, N, stride, options ? options->slots : 0, position, start,
                            options ? (const kv_t *)options->keys : NULL, options ? (const kv_t *)options->values : NULL};
    tasks(widen_task, MODEL_KV_HEADS * ((N - start + WIDEN_SPAN - 1) / WIDEN_SPAN));
    struct phase *p = next_phase();
    *p = (struct phase){.task = sme_attend, .first = {MODEL_HEADS * ((T + 31) / 32)}, .keys = kt, .values = vt,
                        .query = query, .position = position, .tokens = T, .cols = stride, .y = {mixed}};
    if (options)
        p->window = options->window, p->start = start, p->extent = options->extent, p->d_rel = options->d_rel,
        p->sinks = options->sinks, p->relative = options->relative, p->proj = options->proj;
    run_pool(p);
    sme_stage(SME_ATTEND, at);
}
#endif

// The chunk phases of T rows on the CPU, everything in `options` set but the units. Compact blocks go chunk by chunk, all
// rows of one before the next, so that its groups stay in the L2 and a spilled group is read once per block, not per row.
// A spilled state is visited in waves of groups that fit in RAM together, each read by the store's threads while the wave
// before it is scanned, and the first wave of the next state during the layers in between. The partials are the same in
// any order. Sparse masks read few groups, on demand. One token's leases keep the order by KV head: the pool hands out runs
// of units, and one worker taking a chunk's heads in turn would read its groups for each.
static void attention_scan(const struct phase *options, unsigned T, bool here)
{
    const unsigned chunks = options->chunks, state = options->kv_spill_state, end = options->position + T;
    const bool spilled = state && kv_spill.spilled;
    bool waves = spilled && !options->window;
    unsigned low = attention_span(options->position + 1), high = attention_span(end);
#if MODEL_QSA
    waves &= !options->qsa_mask;
    if (options->qsa_partials) low = qsa_attention_span(options->position + 1), high = qsa_attention_span(end);
#endif
    const unsigned groups = (end + KIVI_GROUP - 1) / KIVI_GROUP, limit = groups <= kv_spill.slots ? groups : kv_spill.slots / 2;
    // One token's waves of a single chunk would leave two units to the pool, and the disk idle in between: with so little
    // RAM the workers' own reads are faster.
    if (T == 1 && groups > kv_spill.slots && limit * KIVI_GROUP < 2 * high) waves = false;
    for (unsigned from = 0, to; from < chunks; from = to) {
        bool resident = !spilled;
        to = chunks;
        if (waves) {
            const unsigned first = from * low / KIVI_GROUP;
            unsigned last = first;
            for (to = from; to < chunks; ++to) {
                const unsigned need = to + 1 < chunks ? ((to + 1) * high + KIVI_GROUP - 1) / KIVI_GROUP : groups;
                if ((need < groups ? need : groups) - first > limit) break;
                last = need < groups ? need : groups;
            }
            resident = to > from;
            if (!resident) to = chunks;  // not even one chunk fits: the workers lease the rest
            else if (!kv_spill_gather(&kv_spill, state - 1, first, last)) {
                fprintf(stderr, "MODEL_KV_SPILL: KV load failed: %s\n", strerror(errno));
                exit(EXIT_FAILURE);
            } else if (to < chunks) kv_spill_ahead(&kv_spill, state - 1, last, last + limit, first);
        }
        struct phase *p = next_phase();
        *p = *options;
        p->task = attend_group, p->first[0] = (to - from) * MODEL_KV_HEADS * T, p->kv_spill_hot_only = resident;
        if (options->kv_format == KV_COMPACT && (T > 1 || waves)) p->by_chunk = T, p->chunk_from = from;
#if SME_PREFILL
        if (T > 1) sme_scan(p, (to - from) * MODEL_KV_HEADS, T);
#endif
        if (here) run_here(p);
        else {
            if (to == chunks) announce(p);
            run_pool(p);
        }
    }
    if (waves) kv_spill_ahead(&kv_spill, state % MODEL_KV_LAYERS, 0, limit, 0);
}

// Per token after q/k/v: biases, q/k norms, RoPE, the int8 formats' rotation.
static void step_qkv(const struct phase *p, unsigned t)
{
    (void)p;
    const struct attention_w *d = step.attention;
    float *query = step.query[t], *key = step.key[t], *value = step.value[t];
    add_bias(query, d->bias_q, MODEL_Q);
    add_bias(key, d->bias_k, MODEL_KV);
    add_bias(value, d->bias_v, MODEL_KV);
    head_norm(query, MODEL_HEADS, d->q_norm);
    head_norm(key, MODEL_KV_HEADS, d->k_norm);
    rotate_heads(query, MODEL_HEADS, MODEL_HEAD_WIDTH / 2, step.cosine[t], step.sine[t]);
    rotate_heads(key, MODEL_KV_HEADS, MODEL_HEAD_WIDTH / 2, step.cosine[t], step.sine[t]);
    if (kv_side(step.format, 0) == KV_INT8) {
        rotate_kv(query, MODEL_HEADS, false);
        rotate_kv(key, MODEL_KV_HEADS, false);
    }
    if (kv_side(step.format, 1) == KV_INT8) rotate_kv(value, MODEL_KV_HEADS, false);
}

static void step_mixed(const struct phase *p, unsigned t)
{
    (void)p;
    rotate_kv(step.mixed[t], MODEL_HEADS, true);
}

// An attention instance's constants (forward.h: one static const per op, so the call sites fold them). Past the shape,
// the options of attention_block (zero: none): a sliding window, a relative bias (d_rel values per head from the
// input, a projection over distances below extent), k/v short convolutions of taps (dynamic: plus per-token weights),
// scaled L2 clips of q/k and of the relative values, log scaling of q and r from log_floor positions, an RMS norm of
// each value head (eps), a sigmoid output gate and a sink logit per head.
// Bit zero was the dynamic-convolution bool in retained lowered drivers.
enum attention_options { ATTENTION_DYNAMIC = 1, ATTENTION_PACKED_Q_GATE = 2, ATTENTION_FIXED_ROPE = 4 };
struct attention_c {
    unsigned heads, kv_heads, head_width;
    unsigned window, d_rel, extent, taps;
    float qk_clip, relative_clip, log_floor, log_alpha, eps;
    bool value_norm, gate, sink;
    unsigned options;
};

#ifdef MODEL_DENSE_PAGE_SELECTION
static struct {
    bool enabled;
    unsigned layer, top, recent, threshold;
    const void *keys;
    unsigned closed, end;
    size_t applied;
} attention_pages;

static struct {
    bool enabled;
    const uint8_t *mask;
    const void *values;
    const struct compiled_model *pending;
    unsigned position;
    size_t calls, pages, hints;
} attention_page_prefetch;

struct attention_page_bound { kv_t lower[MODEL_HEAD_WIDTH], upper[MODEL_HEAD_WIDTH]; };
struct attention_page_rank { double score; unsigned page; };
enum { ATTENTION_SUPERPAGE_PAGES = 512 / ATTENTION_TILE };
_Static_assert(512 % ATTENTION_TILE == 0, "attention must tile a superpage");
struct attention_superpage_bound { struct attention_page_bound bound; bool finite; };

static struct {
    bool enabled;
    unsigned closed;
    size_t queries, scored, leaves_scored, leaves_pruned, flat_fallbacks;
} attention_hierarchy;
#endif

static void attention_pages_open(unsigned format, bool mode)
{
    const char *top = SETTING("ATTN_TOP_PAGES");
    if (!top || !strcmp(top, "all")) return;
#ifdef MODEL_DENSE_PAGE_SELECTION
    const char *prefill = SETTING("PREFILL"), *decode = SETTING("DECODE"), *draft = SETTING("DRAFT");
    if (mode && format == KV_FP16 && !MODEL_RING_STATES && prefill && !strcmp(prefill, "neon") &&
        decode && !strcmp(decode, "cpu") && draft && !strcmp(draft, "0") && !SETTING("MTP_DIR")) {
        const unsigned pages = (KV_POSITIONS + ATTENTION_TILE - 1) / ATTENTION_TILE;
        attention_pages.top = setting("ATTN_TOP_PAGES", 0, pages);
        const unsigned recent = setting("ATTN_RECENT_PAGES", 1, pages);
        attention_pages.recent = recent ? recent : 1;
        attention_pages.threshold = setting("ATTN_MIN_TOKENS", 2048, KV_POSITIONS);
        const char *layer = SETTING("ATTN_PAGE_LAYER");
        attention_pages.layer = layer ? number(layer, MODEL_LAYERS, "MODEL_ATTN_PAGE_LAYER: expected a 1-based layer") - 1
                                     : MODEL_LAYERS - 1;
        attention_pages.enabled = true;
        attention_page_prefetch.enabled = setting("ATTN_PREFETCH", 0, 1);
        attention_hierarchy.enabled = setting("ATTN_HIERARCHY", 0, 1);
        return;
    }
#else
    (void)format, (void)mode;
#endif
    fputs("MODEL_ATTN_TOP_PAGES: requires a positional dense FP16 decode, MODEL_KV=0 MODEL_PREFILL=neon MODEL_DECODE=cpu "
          "MODEL_DRAFT=0 (serve also MODEL_REUSE=0)\n", stderr);
}

#ifdef MODEL_DENSE_PAGE_SELECTION
static void attention_page_close(struct attention_page_bound *out, const kv_t *keys)
{
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 8) {
        float16x8_t lo = vld1q_f16(keys + j), hi = lo;
        for (unsigned i = 1; i < ATTENTION_TILE; ++i) {
            const float16x8_t key = vld1q_f16(keys + (size_t)i * MODEL_KV + j);
            lo = vminq_f16(lo, key), hi = vmaxq_f16(hi, key);
        }
        vst1q_f16(out->lower + j, lo), vst1q_f16(out->upper + j, hi);
    }
}

static int attention_rank_order(const void *left, const void *right)
{
    const struct attention_page_rank *a = left, *b = right;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return (a->page > b->page) - (a->page < b->page);
}

static bool attention_bound_rank(const struct attention_page_bound *b, const float *query, double *score)
{
    double best = -INFINITY;
    for (unsigned h = 0; h < GROUP_HEADS; ++h) {
        const float *q = query + (size_t)h * MODEL_HEAD_WIDTH;
        double bound = 0;
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j)
            bound += (double)q[j] * (q[j] < 0 ? b->lower[j] : b->upper[j]);
        if (!isfinite(bound)) return false;
        if (bound > best) best = bound;
    }
    *score = best;
    return true;
}

static void attention_superpage_close(struct attention_superpage_bound *super, const struct attention_page_bound *first)
{
    *super = (struct attention_superpage_bound){*first, true};
    for (unsigned page = 0; page < ATTENTION_SUPERPAGE_PAGES; ++page) {
        const struct attention_page_bound *leaf = first + (size_t)page * MODEL_KV_HEADS;
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) {
            const float lo = leaf->lower[j], hi = leaf->upper[j];
            if (!isfinite(lo) || !isfinite(hi)) {
                super->finite = false;
                return; // the selector must consult these leaves, including their original nonfinite checks
            }
            if (lo < super->bound.lower[j]) super->bound.lower[j] = leaf->lower[j];
            if (hi > super->bound.upper[j]) super->bound.upper[j] = leaf->upper[j];
        }
    }
}

static const struct attention_superpage_bound *attention_superpages(const struct attention_page_bound *bounds, size_t pages,
                                                                     unsigned older)
{
    const unsigned complete = older / ATTENTION_SUPERPAGE_PAGES;
    if (!complete) return NULL;
    const size_t unit = MODEL_KV_HEADS * sizeof(struct attention_superpage_bound);
    const size_t bytes = complete * unit, used = attention_superpage_scratch.used;
    const size_t additional = bytes > used ? page_bytes(bytes) - page_bytes(used) : 0;
    if (memory.bounded && additional > memory_room()) {
        ++attention_hierarchy.flat_fallbacks;
        return NULL;
    }
    if (!used) attention_hierarchy.closed = 0;
    struct attention_superpage_bound *super = scratch_workspace(&attention_superpage_scratch, bytes,
                                                                 pages / ATTENTION_SUPERPAGE_PAGES * unit);
    for (unsigned p = attention_hierarchy.closed; p < complete; ++p)
        for (unsigned g = 0; g < MODEL_KV_HEADS; ++g)
            attention_superpage_close(super + (size_t)p * MODEL_KV_HEADS + g,
                                      bounds + (size_t)p * ATTENTION_SUPERPAGE_PAGES * MODEL_KV_HEADS + g);
    attention_hierarchy.closed = complete;
    ++attention_hierarchy.queries;
    return super;
}

// Keep the weakest live candidate at the root. Higher scores and then lower page IDs win.
static void attention_keep_page(struct attention_page_rank *heap, unsigned *n, unsigned limit, struct attention_page_rank item)
{
    if (*n < limit) {
        unsigned i = (*n)++;
        while (i) {
            const unsigned parent = (i - 1) / 2;
            if (attention_rank_order(&item, heap + parent) <= 0) break;
            heap[i] = heap[parent];
            i = parent;
        }
        heap[i] = item;
        return;
    }
    if (attention_rank_order(&item, heap) >= 0) return;
    unsigned i = 0;
    while (2 * i + 1 < *n) {
        unsigned child = 2 * i + 1;
        if (child + 1 < *n && attention_rank_order(heap + child + 1, heap + child) > 0) ++child;
        if (attention_rank_order(&item, heap + child) >= 0) break;
        heap[i] = heap[child];
        i = child;
    }
    heap[i] = item;
}

static bool attention_hierarchical_rank(struct attention_page_rank *rank, const struct attention_page_bound *bounds,
                                        const struct attention_superpage_bound *super, unsigned g, const float *query,
                                        unsigned older, unsigned top)
{
    unsigned n = 0;
    for (unsigned first = 0; first < older; first += ATTENTION_SUPERPAGE_PAGES) {
        const unsigned end = older - first < ATTENTION_SUPERPAGE_PAGES ? older : first + ATTENTION_SUPERPAGE_PAGES;
        if (end - first == ATTENTION_SUPERPAGE_PAGES && n == top) {
            const struct attention_superpage_bound *b = super + (size_t)(first / ATTENTION_SUPERPAGE_PAGES) * MODEL_KV_HEADS + g;
            struct attention_page_rank optimistic = {.page = first};
            attention_hierarchy.scored += b->finite;
            // Each term of a finite union bound is at least the corresponding leaf term. Both use the same FP64
            // reduction order. Even a tied score cannot improve the heap if the first page ID loses the tie.
            if (b->finite && attention_bound_rank(&b->bound, query, &optimistic.score) && attention_rank_order(&optimistic, rank) >= 0) {
                attention_hierarchy.leaves_pruned += ATTENTION_SUPERPAGE_PAGES;
                continue;
            }
        }
        for (unsigned page = first; page < end; ++page) {
            struct attention_page_rank item = {.page = page};
            ++attention_hierarchy.leaves_scored;
            if (!attention_bound_rank(bounds + (size_t)page * MODEL_KV_HEADS + g, query, &item.score)) return false;
            attention_keep_page(rank, &n, top, item);
        }
    }
    return true;
}

static const uint8_t *attention_page_mask(const struct attention_c *c, const struct compiled_model *model,
                                          const struct kv_layer *kv, unsigned layer, unsigned T, unsigned position,
                                          const float *query)
{
    if (attention_page_prefetch.enabled && layer == attention_pages.layer) attention_page_prefetch.mask = NULL;
    if (!attention_pages.enabled || layer != attention_pages.layer || T != 1 || model->format != KV_FP16 ||
        c->heads != MODEL_HEADS || c->kv_heads != MODEL_KV_HEADS || c->head_width != MODEL_HEAD_WIDTH ||
        c->window || c->d_rel || c->taps || c->sink || rope_scale || position + 1 < attention_pages.threshold)
        return NULL;

    const unsigned visible = position / ATTENTION_TILE + 1;
    const unsigned older = visible > attention_pages.recent ? visible - attention_pages.recent : 0;
    if (older <= attention_pages.top) return NULL;

    // Reserve room for one layer only. Grow the bounds as complete pages become eligible.
    const size_t pages = ((size_t)KV_POSITIONS + ATTENTION_TILE - 1) / ATTENTION_TILE;
    const size_t rank_bytes = attention_pages.top ? pages * sizeof(struct attention_page_rank) : 0;
    const size_t masks = pages * MODEL_KV_HEADS;
    const size_t offset = rank_bytes + ((masks + sizeof(kv_t) - 1) & ~(sizeof(kv_t) - 1));
    const size_t per = attention_pages.top ? sizeof(struct attention_page_bound) * MODEL_KV_HEADS : 0;
    const size_t bytes = offset + older * per;
    const size_t used = attention_page_scratch.used;
    const size_t additional = bytes > used ? page_bytes(bytes) - page_bytes(used) : 0;
    if (memory.bounded && additional > memory_room()) {
        if (attention_superpage_scratch.used) scratch_release(&attention_superpage_scratch);
        if (additional > memory_room()) return NULL;
    }
    if (!used || kv->keys != attention_pages.keys || position < attention_pages.end) {
        attention_pages.closed = 0;
        attention_hierarchy.closed = 0;
    }
    attention_pages.keys = kv->keys;
    attention_pages.end = position + 1;
    char *arena = scratch_workspace(&attention_page_scratch, bytes, offset + pages * per);
    struct attention_page_rank *rank = (void *)arena;
    uint8_t *mask = (void *)(arena + rank_bytes);
    memset(mask, 0, (size_t)older * MODEL_KV_HEADS);
    memset(mask + (size_t)older * MODEL_KV_HEADS, 1, (size_t)(visible - older) * MODEL_KV_HEADS);
    if (!attention_pages.top) {
        ++attention_pages.applied;
        return mask;
    }
    struct attention_page_bound *bounds = (void *)(arena + offset);
    for (unsigned page = attention_pages.closed; page < older; ++page)
        for (unsigned g = 0; g < MODEL_KV_HEADS; ++g)
            attention_page_close(bounds + (size_t)page * MODEL_KV_HEADS + g,
                                 (const kv_t *)kv->keys + (size_t)page * ATTENTION_TILE * MODEL_KV + g * MODEL_HEAD_WIDTH);
    attention_pages.closed = older;
    const struct attention_superpage_bound *super =
        attention_hierarchy.enabled ? attention_superpages(bounds, pages, older) : NULL;
    for (unsigned g = 0; g < MODEL_KV_HEADS; ++g) {
        const float *q = query + (size_t)g * GROUP_HEADS * MODEL_HEAD_WIDTH;
        if (super) {
            if (!attention_hierarchical_rank(rank, bounds, super, g, q, older, attention_pages.top)) return NULL;
        } else {
            for (unsigned page = 0; page < older; ++page) {
                rank[page].page = page;
                if (!attention_bound_rank(bounds + (size_t)page * MODEL_KV_HEADS + g, q, &rank[page].score)) return NULL;
            }
            qsort(rank, older, sizeof(*rank), attention_rank_order);
        }
        for (unsigned i = 0; i < attention_pages.top; ++i) mask[(size_t)rank[i].page * MODEL_KV_HEADS + g] = 1;
    }
    if (attention_page_prefetch.enabled) {
        attention_page_prefetch.mask = mask;
        attention_page_prefetch.values = kv->values;
    }
    ++attention_pages.applied;
    return mask;
}

static void attention_prefetch_arm(const struct compiled_model *model, unsigned layer, unsigned T, unsigned position)
{
    if (attention_page_prefetch.enabled && attention_pages.enabled && T == 1 && layer + 1 == attention_pages.layer &&
        attention_page_prefetch.mask && attention_page_scratch.used && position == attention_pages.end &&
        position < model->context && position <= kv_valid && model->format == KV_FP16 && !rope_scale) {
        attention_page_prefetch.pending = model;
        attention_page_prefetch.position = position;
    }
}

static inline void attention_prefetch_line(const void *p)
{
    __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(p));
}

static void attention_prefetch_pending(void (*hint)(const void *))
{
    const struct compiled_model *model = attention_page_prefetch.pending;
    attention_page_prefetch.pending = NULL;
    // The preceding FFN can grow its scratch and release this optional workspace. A rewind releases it as well.
    if (!model || !attention_pages.enabled || !attention_page_prefetch.enabled || !attention_page_prefetch.mask ||
        !attention_page_scratch.used || rope_scale || model->format != KV_FP16)
        return;
    const unsigned position = attention_page_prefetch.position;
    if (position != attention_pages.end || position > kv_valid || position >= model->context) return;
    const struct kv_layer kv = kv_layer(model->work->cache, model->context, KV_FP16, attention_pages.layer);
    if (kv.keys != attention_pages.keys || kv.values != attention_page_prefetch.values) return;

    // Only the previous token's optional selected pages. The mask and attention arithmetic have no hint-dependent state.
    const unsigned visible = (position - 1) / ATTENTION_TILE + 1;
    const unsigned older = visible - attention_pages.recent;
    ++attention_page_prefetch.calls;
    for (unsigned page = 0; page < older && (page + 1) * ATTENTION_TILE <= position; ++page)
        for (unsigned group = 0; group < MODEL_KV_HEADS; ++group) {
            if (!attention_page_prefetch.mask[(size_t)page * MODEL_KV_HEADS + group]) continue;
            ++attention_page_prefetch.pages;
            for (unsigned row = 0; row < ATTENTION_TILE; ++row) {
                const size_t at = ((size_t)page * ATTENTION_TILE + row) * MODEL_KV + group * MODEL_HEAD_WIDTH;
                for (unsigned col = 0; col < MODEL_HEAD_WIDTH; col += 128 / sizeof(kv_t)) {
                    hint((const kv_t *)kv.keys + at + col);
                    hint((const kv_t *)kv.values + at + col);
                    attention_page_prefetch.hints += 2;
                }
            }
        }
}
#endif

static struct { bool active; unsigned layer, written; } attention_trace;

static void attention_trace_vector(const float *row, unsigned count)
{
    putchar('[');
    for (unsigned i = 0; i < count; ++i) {
        check(isfinite(row[i]), "attention-trace: nonfinite tensor value");
        printf("%s%.8e", i ? "," : "", (double)row[i]);  // nine significant digits and a floating-point signed zero
    }
    putchar(']');
}

__attribute__((cold, noinline)) static void attention_trace_row(const struct attention_c *c, const struct kv_layer *kv,
                                                              unsigned format, unsigned T, unsigned position,
                                                              const float *query, const float *mixed)
{
    check(format == KV_FP16 && T == 1 && position == attention_trace.written &&
          c->heads == MODEL_HEADS && c->kv_heads == MODEL_KV_HEADS && c->head_width == MODEL_HEAD_WIDTH &&
          !c->window && !c->d_rel && !c->taps && !c->sink, "attention-trace: incompatible attention visit");
    const kv_t *keys = (const kv_t *)kv->keys + (size_t)position * MODEL_KV;
    const kv_t *values = (const kv_t *)kv->values + (size_t)position * MODEL_KV;
    float row[MODEL_KV];
    printf("{\"op\":\"write\",\"position\":%u,\"key\":", position);
    for (unsigned i = 0; i < MODEL_KV; ++i) row[i] = keys[i];
    attention_trace_vector(row, MODEL_KV);
    fputs(",\"value\":", stdout);
    for (unsigned i = 0; i < MODEL_KV; ++i) row[i] = values[i];
    attention_trace_vector(row, MODEL_KV);
    printf("}\n{\"op\":\"query\",\"position\":%u,\"query\":", position);
    attention_trace_vector(query, MODEL_Q);
    fputs(",\"native_attention\":", stdout);
    attention_trace_vector(mixed, MODEL_Q);
    puts("}");
    ++attention_trace.written;
}

// One attention op over the block, step.normalized in, step.residual out: q/k/v in one pool phase, per token the
// biases, q/k norms, RoPE and rotation (step_qkv), the block's keys and values stored, attention (SME from sme_tokens
// tokens, else chunked NEON tasks and their merge), o. plan: the op's q/k/v entry in model_plan (o is the next).
static void attention_layer(const struct attention_c *c, const struct attention_w *w, struct compiled_model *model,
                            unsigned layer, unsigned T, unsigned position, unsigned plan)
{
#ifdef MODEL_DENSE_PAGE_SELECTION
    // If the previous attention had no following FFN, its hint is no longer ahead of this layer.
    if (attention_page_prefetch.pending) attention_page_prefetch.pending = NULL;
#endif
    static struct scratch partial_scratch;
    float (*query)[MODEL_Q] = step.query, (*mixed)[MODEL_Q] = step.mixed;
    step.attention = w;
    struct weight qkv[3] = {w->q, w->k, w->v};
    float *qkv_out[3] = {query[0], step.key[0], step.value[0]};
    unsigned qkv_rows[3] = {c->heads * c->head_width, c->kv_heads * c->head_width, c->kv_heads * c->head_width};
    upcoming = pool_after(plan, T);
    quant_multiply_many(3, qkv, qkv_out, qkv_rows, step.normalized[0], MODEL_WIDTH, T, false, INPUT_QKV);
    const struct kscope rope = kscope_set(K_ATTN_CORE, 0);
    per_token(step_qkv, T);
    kscope = rope;
    // The whole block's keys and values go in first; causality comes from each task's last position.
    kv_grow(model, position + T);  // the reservation's pages for the block's positions
    kivi_rewrite(layer, position);
#if GPU_PREFILL
    if (split_waiting) {  // the GPU's earlier positions first: compact stores positions in order
        if (split_failed) return;
        const double waited = milliseconds();
        const bool ok = gpu_wait_layer(layer);
        split_wait_ms += milliseconds() - waited;
        if (!ok) { split_failed = true; return; }
        if (shadow && position == shadow_from + shadow_tokens) shadow_pack(model, layer);
    }
#endif
    const struct kv_layer kv = attention_store(model, layer, position, T, step.key[0], step.value[0]);
    const struct kscope core = kscope_set(K_ATTN_CORE, 0);
#if SME_PREFILL
    if (!kv_spill_enabled && use_sme && T >= sme_tokens) {
        if (position + T >= sme8_from) sme8_attention(query[0], &kv, model->format, T, position, mixed[0]);
        else sme_attention(query[0], &kv, model->format, T, position, mixed[0], NULL);
    } else
#endif
    {
        unsigned chunks = 1;
        for (unsigned t = 0; t < T; ++t) {
            const unsigned need = (position + t) / attention_span(position + t + 1) + 1;
            chunks = need > chunks ? need : chunks;
        }
        const unsigned tasks = T * MODEL_KV_HEADS * chunks, most = (KV_POSITIONS - 1) / attention_span(KV_POSITIONS) + 1;
        check(T <= BLOCK, "attention: a pass longer than a block");
        struct partial *partials = scratch_workspace(&partial_scratch, tasks * sizeof(struct partial),
                                                     (size_t)BLOCK * MODEL_KV_HEADS * most * sizeof(struct partial));
        struct phase attention = {.kv = kv, .kv_format = model->format, .query = query[0], .partials = partials,
                                  .position = position, .chunks = chunks, .kv_spill_state = kv_spill_enabled ? layer + 1 : 0};
#ifdef MODEL_DENSE_PAGE_SELECTION
        if (attention_pages.enabled) attention.attention_pages = attention_page_mask(c, model, &kv, layer, T, position, query[0]);
#endif
        const bool here = T == 1 && position < attend_main;
        if (!here) upcoming = pool_after(plan, T);
        attention_scan(&attention, T, here);
        merge_attention(&attention, T, mixed[0]);
    }
    kscope = core;
    if (__builtin_expect(attention_trace.active, 0) && layer == attention_trace.layer)
        attention_trace_row(c, &kv, model->format, T, position, query[0], mixed[0]);
    if (kv_side(model->format, 1) == KV_INT8) {
        const struct kscope rotate = kscope_set(K_ATTN_CORE, 0);
        per_token(step_mixed, T);
        kscope = rotate;
    }
    unsigned width = MODEL_WIDTH;
    float *out = step.residual[0];
    upcoming = pool_after(plan + 1, T);
    quant_multiply_many(1, &w->o, &out, &width, mixed[0], MODEL_Q, T, false, INPUT_O);
#ifdef MODEL_DENSE_PAGE_SELECTION
    if (attention_page_prefetch.enabled) attention_prefetch_arm(model, layer, T, position);
#endif
}

// ---- Attention with options (the generated driver of compositions with block residuals or loops) ----
// Attention state classes: an attention without a window keeps a positional KV state (index `state` of the
// cache, every KV format: FP16, int8, e4m3, int8 keys, KIVI, compact); a sliding one a ring of MODEL_RING_SLOTS FP16 rows
// (position % slots), at least the window plus RING_MARGIN, a multiple of 16 so no tile wraps. NEON writes a ring by
// sub-blocks of at most RING_MARGIN tokens before attending them, so a row still read is never overwritten; SME widens
// the ring's earlier rows and the block's own, then stores the block. A kv_heads below MODEL_KV_HEADS is stored with
// each head repeated (grouped-query attention reads the same values; lower checks the division).
#ifndef MODEL_RELATIVE_MAX
#define MODEL_RELATIVE_MAX 1  // the largest heads x d_rel of the composition's attentions
#endif
#ifndef MODEL_DYNAMIC_MAX
#define MODEL_DYNAMIC_MAX 1   // the largest kv_heads x taps of a dynamic convolution
#endif
#define RING_MARGIN 32
static kv_t *ring_base;  // MODEL_RING_STATES x (keys, values) x MODEL_RING_SLOTS x MODEL_KV, one reservation

static void l2_clip(float *v, unsigned n, float threshold)
{
    float factor = threshold / (sqrtf(dot_f32(v, v, n)) + 1e-6f);
    if (factor > 1) factor = 1;
    for (unsigned i = 0; i < n; ++i) v[i] *= factor;
}

// Heads of n values times scale (heads x n), L2-clipped, times the log scale (1: none).
static void scaled_clip(float *x, unsigned heads, unsigned n, const float *scale, float threshold, float log_scale)
{
    for (unsigned h = 0; h < heads; ++h) {
        float *v = x + h * n;
        for (unsigned i = 0; i < n; ++i) v[i] *= scale[h * n + i];
        l2_clip(v, n, threshold);
        if (log_scale != 1)
            for (unsigned i = 0; i < n; ++i) v[i] *= log_scale;
    }
}

static struct {
    const struct attention_c *c;
    const struct attention_w *w;
    unsigned position, format;
    float *query, *relative, *key, *value, *gate, (*mixed)[MODEL_Q];
    const float *packed;
    float (*wide_key)[MODEL_KV], (*wide_value)[MODEL_KV];
} att;

#if MODEL_QSA
#include "qsa_driver.c"
#endif

// Per token after the products and convolutions: attention options, head repetition, the int8 formats' rotation.
static void attention_prepare(const struct phase *p, unsigned t)
{
    const uint64_t mark = attention_detail_start();
    (void)p;
    const struct attention_c *c = att.c;
    const unsigned C = c->kv_heads * MODEL_HEAD_WIDTH, repeat = MODEL_KV_HEADS / c->kv_heads;
    float *q = att.query + (size_t)t * MODEL_Q, *k = att.key + (size_t)t * C, *v = att.value + (size_t)t * C;
    if (att.packed) {
        const float *packed = att.packed + (size_t)t * 2 * MODEL_Q;
        float *gate = att.gate + (size_t)t * MODEL_Q;
        for (unsigned h = 0; h < MODEL_HEADS; ++h) {
            const unsigned at = h * MODEL_HEAD_WIDTH;
            memcpy(q + at, packed + 2 * at, MODEL_HEAD_WIDTH * sizeof(float));
            memcpy(gate + at, packed + 2 * at + MODEL_HEAD_WIDTH, MODEL_HEAD_WIDTH * sizeof(float));
        }
    }
#ifdef MODEL_GENERAL_ROTARY_PAIRS
    if (c->options & ATTENTION_FIXED_ROPE) {
        const unsigned pairs = MODEL_GENERAL_ROTARY_PAIRS;
        const float *qn = att.w->q_norm == SIZE_MAX ? NULL : vector_f32(att.w->q_norm);
        const float *kn = att.w->k_norm == SIZE_MAX ? NULL : vector_f32(att.w->k_norm);
        if (qn)
            for (unsigned h = 0; h < MODEL_HEADS; ++h) {
                float *x = q + h * MODEL_HEAD_WIDTH;
                rms_row(x, MODEL_HEAD_WIDTH, c->eps, qn, x);
            }
        if (kn)
            for (unsigned h = 0; h < c->kv_heads; ++h) {
                float *x = k + h * MODEL_HEAD_WIDTH;
                rms_row(x, MODEL_HEAD_WIDTH, c->eps, kn, x);
            }
        float cosine[MODEL_GENERAL_ROTARY_PAIRS], sine[MODEL_GENERAL_ROTARY_PAIRS];
        for (unsigned j = 0; j < pairs; ++j) {
            const float angle = (att.position + t) * model_frequency[j];
            cosine[j] = cosf(angle), sine[j] = sinf(angle);
        }
        rotate_heads(q, MODEL_HEADS, pairs, cosine, sine);
        rotate_heads(k, c->kv_heads, pairs, cosine, sine);
    }
#endif
    const float log = c->log_floor ? 1 + c->log_alpha * logf(fmaxf((float)(att.position + t + 1) / c->log_floor, 1)) : 1;
    if (c->qk_clip) scaled_clip(q, MODEL_HEADS, MODEL_HEAD_WIDTH, vector_f32(att.w->q_scale), c->qk_clip, log);
    if (c->relative_clip)
        scaled_clip(att.relative + (size_t)t * MODEL_HEADS * c->d_rel, MODEL_HEADS, c->d_rel, vector_f32(att.w->relative_scale),
                    c->relative_clip, log);
    for (unsigned g = 0; g < c->kv_heads; ++g) {
        if (c->qk_clip) l2_clip(k + g * MODEL_HEAD_WIDTH, MODEL_HEAD_WIDTH, c->qk_clip);
        if (c->value_norm) rms_row(v + g * MODEL_HEAD_WIDTH, MODEL_HEAD_WIDTH, c->eps, NULL, v + g * MODEL_HEAD_WIDTH);
    }
    if (repeat > 1)
        for (unsigned g = 0; g < MODEL_KV_HEADS; ++g) {
            memcpy(att.wide_key[t] + g * MODEL_HEAD_WIDTH, k + g / repeat * MODEL_HEAD_WIDTH, MODEL_HEAD_WIDTH * sizeof(float));
            memcpy(att.wide_value[t] + g * MODEL_HEAD_WIDTH, v + g / repeat * MODEL_HEAD_WIDTH, MODEL_HEAD_WIDTH * sizeof(float));
        }
    if (kv_side(att.format, 0) == KV_INT8) rotate_kv(q, MODEL_HEADS, false), rotate_kv(att.wide_key[t], MODEL_KV_HEADS, false);
    if (kv_side(att.format, 1) == KV_INT8) rotate_kv(att.wide_value[t], MODEL_KV_HEADS, false);
    detail_end(DETAIL_ATTENTION_PREPARE, mark);
}

// Per token after the attention: the int8 values' rotation back, the output gate.
static void attention_finish(const struct phase *p, unsigned t)
{
    (void)p;
    float *out = att.mixed[t];
    if (kv_side(att.format, 1) == KV_INT8) rotate_kv(out, MODEL_HEADS, true);
    if (!att.c->gate && !att.packed) return;
    const float *gate = att.gate + (size_t)t * MODEL_Q;
    for (unsigned i = 0; i < MODEL_Q; i += 4) {  // sigmoid(gate), its expf four at a time
        const float32x4_t s = vdivq_f32(vdupq_n_f32(1), vaddq_f32(vdupq_n_f32(1), expf_libm(vnegq_f32(vld1q_f32(gate + i)))));
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), s));
    }
}

// Rows [t0, t0 + m) of the block into a ring (FP16).
static void ring_store(kv_t *keys, kv_t *values, unsigned position, unsigned t0, unsigned m)
{
    const unsigned slots = MODEL_RING_SLOTS ? MODEL_RING_SLOTS : 1;
    unsigned row = (position + t0) % slots;
    for (unsigned t = t0; t < t0 + m; ++t) {
        const size_t at = (size_t)row * MODEL_KV;
        for (unsigned i = 0; i < MODEL_KV; i += 8) {
            const float16x4_t k = vcvt_f16_f32(vld1q_f32(att.wide_key[t] + i));
            const float16x4_t v = vcvt_f16_f32(vld1q_f32(att.wide_value[t] + i));
            vst1q_f16(keys + at + i, vcvt_high_f16_f32(k, vld1q_f32(att.wide_key[t] + i + 4)));
            vst1q_f16(values + at + i, vcvt_high_f16_f32(v, vld1q_f32(att.wide_value[t] + i + 4)));
        }
        if (++row == slots) row = 0;
    }
}

// The current pass's ring rows, rounded just as they are when committed to the CPU ring.
static void attention_ring_halves(kv_t keys[][MODEL_KV], kv_t values[][MODEL_KV], unsigned T)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < MODEL_KV; i += 4)
            vst1_f16(keys[t] + i, vcvt_f16_f32(vld1q_f32(att.wide_key[t] + i))),
            vst1_f16(values[t] + i, vcvt_f16_f32(vld1q_f32(att.wide_value[t] + i)));
}

// One attention op over the block: q (and gate) from qh, k and v from kh and vh (one buffer: one decode phase), relative and
// sink rows, k/v convolutions (rings k_ring, v_ring), the per-token options, the state's keys and values, attention
// (SME from sme_tokens tokens, else chunked NEON tasks and their merge), the gate, o into out. plan: the op's entries
// in model_plan (q/gate, k/v, o).
static void attention_run_block(const struct attention_c *c, const struct attention_w *w, const struct qsa_c *index,
                                struct compiled_model *model, unsigned state, float *k_ring, float *v_ring, row_t *qh,
                                row_t *kh, row_t *vh, unsigned T, unsigned position, row_t *out, unsigned plan)
{
#if VERIFY_FORK
    if (verify_fork.active && T == 6) {
        // KV0 writes the same three logical slots twice. No sibling is visible to the other.
        attention_run_block(c, w, index, model, state, k_ring, v_ring, qh+3, kh+3, vh+3, 3, position, out+3, plan);
        if (qsa_enabled && index) {
            struct qsa_state *s = qsa_states + state;
            const size_t after = page_bytes(qsa_key_bytes(s));
            s->end = position;
            memory_uncharge(after - page_bytes(qsa_key_bytes(s)));
            memcpy(s->sum, verify_fork.qsa[state], index->dim * sizeof(float));
        }
        T = 3;
    }
#endif
    static float query[BLOCK][MODEL_Q], gate[BLOCK][MODEL_Q], mixed[BLOCK][MODEL_Q], key[BLOCK * MODEL_KV],
        value[BLOCK * MODEL_KV], conv_key[BLOCK * MODEL_KV], conv_value[BLOCK * MODEL_KV], wide_key[BLOCK][MODEL_KV],
        wide_value[BLOCK][MODEL_KV], relative[BLOCK * MODEL_RELATIVE_MAX], sink[BLOCK][MODEL_HEADS],
        dynamic[2][BLOCK * MODEL_DYNAMIC_MAX];
    static kv_t own_keys[BLOCK][MODEL_KV], own_values[BLOCK][MODEL_KV];
    static struct scratch partial_scratch, packed_scratch;
#if MODEL_QSA
    static struct scratch indexed_partials;
#endif
#ifdef MODEL_EXPERTS
    const uint64_t demand_enter = demand_trace.decode ? demand_tick() : 0;
    if (demand_enter) demand_trace.mixer_enter = demand_enter;
#endif
    const unsigned Q = MODEL_Q, C = c->kv_heads * c->head_width, width = MODEL_WIDTH;
    const bool ring = c->window != 0;
    const unsigned format = ring ? KV_FP16 : model->format;
    if (c->options & ATTENTION_FIXED_ROPE)
        check(position <= MODEL_CONTEXT && T <= MODEL_CONTEXT - position, "attention: position past the dense context limit");
    const bool packed_gate = (c->options & ATTENTION_PACKED_Q_GATE) != 0;
    const unsigned q_rows = packed_gate ? 2 * Q : Q;
    const size_t packed_row_bytes = (size_t)q_rows * sizeof(float);
    float *projected_q = packed_gate ? scratch_workspace(&packed_scratch, T * packed_row_bytes, BLOCK * packed_row_bytes) : query[0];
    const bool dynamic_conv = (c->options & ATTENTION_DYNAMIC) != 0;
    bool shared_decode = T == 1 && qh == kh && qh == vh;
#if MODEL_DFLASH
    if (verify_batch.active && verify_batch.specialize && T >= 3 && T <= 5 && !c->taps && qh == kh && qh == vh)
        shared_decode = true;
#endif
#if SME_PREFILL
    shared_decode &= !use_sme || T < sme_tokens;  // each original phase can independently use SME
#endif
    if (shared_decode) {
        const struct weight m[4] = {w->q, w->k, w->v, w->gate};
        const unsigned rows[4] = {q_rows, C, C, Q};
        float *y[4] = {projected_q, key, value, gate[0]};
        upcoming = pool_after(plan + 1, T);
        quant_multiply_many(c->gate ? 4 : 3, m, y, rows, qh[0], MODEL_WIDTH, T, false, INPUT_QKV);
    } else {
        const struct weight m[2] = {w->q, w->gate};
        float *y[2] = {projected_q, gate[0]};
        const unsigned rows[2] = {q_rows, Q};
        upcoming = pool_after(plan, T);
        quant_multiply_many(c->gate ? 2 : 1, m, y, rows, qh[0], MODEL_WIDTH, T, false, INPUT_QKV);
        upcoming = pool_after(plan + 1, T);
        float *kv_out[2] = {key, value};
        const unsigned kv_rows[2] = {C, C};
        if (kh == vh) {
            const struct weight kv_weights[2] = {w->k, w->v};
            quant_multiply_many(2, kv_weights, kv_out, kv_rows, kh[0], MODEL_WIDTH, T, false, INPUT_QKV);
        } else {
            quant_multiply_many(1, &w->k, kv_out, kv_rows, kh[0], MODEL_WIDTH, T, false, INPUT_QKV);
            quant_multiply_many(1, &w->v, kv_out + 1, kv_rows, vh[0], MODEL_WIDTH, T, false, INPUT_QKV);
        }
    }
    const bool joined_bf16 = shared_decode && c->taps && dynamic_conv;
    const struct kscope plain = kscope_set(K_ATTN_AUX, KBITS_BF16);  // the BF16 side products (MODEL_PROFILE=kernels)
    if (joined_bf16) {
        size_t offsets[4];
        unsigned rows[4], count = 0;
        float *y[4];
        if (c->d_rel) offsets[count] = w->relative, rows[count] = MODEL_HEADS * c->d_rel, y[count++] = relative;
        if (c->sink) offsets[count] = w->sink, rows[count] = MODEL_HEADS, y[count++] = sink[0];
        const unsigned dynamic_rows = c->kv_heads * c->taps;
        offsets[count] = w->k_dynamic, rows[count] = dynamic_rows, y[count++] = dynamic[0];
        offsets[count] = w->v_dynamic, rows[count] = dynamic_rows, y[count++] = dynamic[1];
        bf16_multiply(count, offsets, rows, y, qh[0], MODEL_WIDTH, T);
    } else if (c->d_rel || c->sink) {
        const size_t m[2] = {w->relative, w->sink};
        const unsigned rows[2] = {MODEL_HEADS * c->d_rel, MODEL_HEADS};
        float *y[2] = {relative, sink[0]};
        if (c->d_rel) bf16_multiply(c->sink ? 2 : 1, m, rows, y, qh[0], MODEL_WIDTH, T);
        else bf16_multiply(1, m + 1, rows + 1, y + 1, qh[0], MODEL_WIDTH, T);
    }
    kscope = plain;
    float *k = key, *v = value;
    if (c->taps) {
        if (dynamic_conv && !joined_bf16) {
            kscope_set(K_ATTN_AUX, KBITS_BF16);
            const size_t m[2] = {w->k_dynamic, w->v_dynamic};
            const unsigned rows[2] = {c->kv_heads * c->taps, c->kv_heads * c->taps};
            float *y[2] = {dynamic[0], dynamic[1]};
            bf16_multiply(kh == vh ? 2 : 1, m, rows, y, kh[0], MODEL_WIDTH, T);
            if (kh != vh) bf16_multiply(1, m + 1, rows + 1, y + 1, vh[0], MODEL_WIDTH, T);
        }
        kscope = plain;
        const uint64_t mark = detail_start();
        if (dynamic_conv) {
            convolve_dynamic(key, k_ring, c->kv_heads, c->head_width, c->taps, T, position, vector_f32(w->k_conv), dynamic[0], conv_key);
            convolve_dynamic(value, v_ring, c->kv_heads, c->head_width, c->taps, T, position, vector_f32(w->v_conv), dynamic[1], conv_value);
        } else {
            convolve(key, k_ring, C, c->taps, T, position, vector_f32(w->k_conv), conv_key);
            convolve(value, v_ring, C, c->taps, T, position, vector_f32(w->v_conv), conv_value);
        }
        remember(key, k_ring, C, T, position);
        remember(value, v_ring, C, T, position);
        k = conv_key, v = conv_value;
        detail_end(DETAIL_CONV, mark);
    }
    att.c = c, att.w = w, att.position = position, att.format = format, att.query = query[0], att.relative = relative;
    att.key = k, att.value = v, att.gate = gate[0], att.mixed = mixed;
    att.packed = packed_gate ? projected_q : NULL;
    // Equal KV widths already have the required head order and stride, including for the subsequent int8 rotation.
    att.wide_key = C == MODEL_KV ? (float (*)[MODEL_KV])k : wide_key;
    att.wide_value = C == MODEL_KV ? (float (*)[MODEL_KV])v : wide_value;
    const struct kscope core = kscope_set(K_ATTN_CORE, 0);  // everything but the projections (MODEL_PROFILE=kernels)
    per_token(attention_prepare, T);
    struct phase options = {.window = c->window, .slots = ring ? MODEL_RING_SLOTS : 0, .extent = c->extent, .d_rel = c->d_rel,
                            .sinks = c->sink ? sink[0] : NULL, .relative = c->d_rel ? relative : NULL,
                            .proj = c->d_rel ? vector_f32(w->relative_proj) : NULL};
#if MODEL_QSA
    // Keep the bounded reduction geometry when running full attention on an indexed layer.
    options.qsa_partials = index != NULL;
    if (qsa_enabled && index) {
        check(!ring && !c->d_rel && !c->taps && !c->sink && !c->qk_clip && !c->log_floor &&
              (index->q.bits || (c->options & ATTENTION_FIXED_ROPE)) && qh == kh && qh == vh,
              "QSA: unsupported attention options or input binding");
        qsa_prepare(&options, index, qh[0], c->eps, state, position, T);
    }
#ifdef MODEL_EXPERTS
    const uint64_t mask_ready = demand_enter && qsa_enabled && index ? demand_tick() : 0;
#endif
#else
    (void)index;
#endif
    struct kv_layer kv;
    kv_t *ring_keys = NULL, *ring_values = NULL;
    if (ring) {
        ring_keys = ring_base + (size_t)state * 2 * MODEL_RING_SLOTS * MODEL_KV, ring_values = ring_keys + (size_t)MODEL_RING_SLOTS * MODEL_KV;
        kv = (struct kv_layer){.keys = ring_keys, .values = ring_values};
    } else {
        kv_grow(model, position + T);
        kivi_rewrite(state, position);
        kv = attention_store(model, state, position, T, att.wide_key[0], att.wide_value[0]);
        if (kv_spill_enabled) options.kv_spill_state = state + 1;
    }
#if MODEL_GPU_HYBRID_ATTENTION
    if (!index && hybrid_prefill && (hybrid_ops & HYBRID_ATTENTION_FULL) && T > 1) {
        if (format == KV_FP16) {
            if (ring) attention_ring_halves(own_keys, own_values, T);
            const struct gpu_attention input = {
                .query = query[0], .relative = options.relative, .sinks = options.sinks,
                .keys = kv.keys, .values = kv.values, .new_keys = ring ? own_keys : NULL, .new_values = ring ? own_values : NULL,
                .projection = w->relative_proj, .tokens = T, .position = position, .window = c->window, .slots = options.slots,
                .heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS, .head_width = MODEL_HEAD_WIDTH,
                .rank = options.proj ? options.d_rel : 0, .extent = options.extent, .scale = MODEL_ATTENTION_SCALE,
            };
            if (gpu_hybrid_attention(&input, mixed[0])) {
                if (ring) {
                    // The GPU saw a snapshot. Publish the same trailing rows the CPU would retain.
                    const unsigned kept = T < MODEL_RING_SLOTS ? T : MODEL_RING_SLOTS;
                    ring_store(ring_keys, ring_values, position, T - kept, kept);
                    ++hybrid_attention_ring_batches;
                } else ++hybrid_attention_full_batches;
                goto finish_attention;
            }
        }
        ++hybrid_attention_fallbacks;
    }
#endif
#if SME_PREFILL
    if (!index && !options.kv_spill_state && use_sme && T >= sme_tokens) {
#if MODEL_GPU_HYBRID_ATTENTION
        if (hybrid_prefill && (hybrid_ops & HYBRID_ATTENTION) && T > 1) ++hybrid_attention_fallbacks;
#endif
        if (ring) {
            attention_ring_halves(own_keys, own_values, T);
            options.start = position + 1 > c->window ? position + 1 - c->window : 0;
            options.keys = (const float *)own_keys[0], options.values = (const float *)own_values[0];
        }
        // A global state without sinks or relative bias uses int8 SMOPA at or above sme8_from.
        if (!ring && !options.sinks && !options.proj && position + T >= sme8_from)
            sme8_attention(query[0], &kv, format, T, position, mixed[0]);
        else sme_attention(query[0], &kv, format, T, position, mixed[0], &options);
        if (ring) ring_store(ring_keys, ring_values, position, T > MODEL_RING_SLOTS ? T - MODEL_RING_SLOTS : 0, T < MODEL_RING_SLOTS ? T : MODEL_RING_SLOTS);
    } else
#endif
    {
        (void)own_keys, (void)own_values;
        const unsigned step = ring ? RING_MARGIN : T;
        for (unsigned t0 = 0; t0 < T; t0 += step) {
            const unsigned m = T - t0 < step ? T - t0 : step;
            if (ring) ring_store(ring_keys, ring_values, position, t0, m);
            unsigned chunks = 1;
            for (unsigned t = t0; t < t0 + m; ++t) {
                const unsigned last = position + t, first = c->window && last + 1 > c->window ? last + 1 - c->window : 0;
                const unsigned from = first / ATTENTION_TILE * ATTENTION_TILE;
                const unsigned span =
#if MODEL_QSA
                    index ? qsa_attention_span(last + 1 - from) :
#endif
                    attention_span(last + 1 - from);
                const unsigned need = (last - from) / span + 1;
                chunks = need > chunks ? need : chunks;
            }
            const unsigned tasks = m * MODEL_KV_HEADS * chunks;
            unsigned most = (KV_POSITIONS - 1) / attention_span(KV_POSITIONS) + 1;
            struct scratch *storage = &partial_scratch;
#if MODEL_QSA
            if (index) most = 8, storage = &indexed_partials;
#endif
            struct partial *partials = scratch_workspace(storage, tasks * sizeof(struct partial),
                                                         (size_t)BLOCK * MODEL_KV_HEADS * most * sizeof(struct partial));
            struct phase p = options;
            p.kv = kv, p.kv_format = format, p.query = query[t0];
            p.partials = partials, p.position = position + t0, p.chunks = chunks;
            if (p.sinks) p.sinks = sink[t0];
            if (p.relative) p.relative = relative + (size_t)t0 * MODEL_HEADS * c->d_rel;
#if MODEL_GPU_HYBRID_ATTENTION
            if (hybrid_prefill && (hybrid_ops & HYBRID_ATTENTION) && m > 1) {
                // Only the first two disk5 groups have contiguous FP16 keys from row zero.
                if (format == KV_FP16 || (format == KV_COMPACT && options.kv_spill_state && !kv.quantized)) {
                    const struct gpu_attention input = {
                        .query = query[t0], .keys = kv.keys, .tokens = m, .position = position + t0,
#if MODEL_QSA
                        .mask = options.qsa_mask, .mask_stride = options.qsa_stride,
#endif
                        .window = c->window, .slots = options.slots, .heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS,
                        .head_width = MODEL_HEAD_WIDTH, .scale = MODEL_ATTENTION_SCALE,
                    };
                    p.hybrid_qk = gpu_hybrid_qk(&input);
                }
                if (p.hybrid_qk.scores) {
                    if (ring) ++hybrid_attention_ring_batches;
                    else ++hybrid_attention_full_batches;
                } else ++hybrid_attention_fallbacks;
            }
#endif
#if MODEL_QSA && defined(MODEL_EXPERTS)
            const uint64_t consume = mask_ready ? demand_tick() : 0;
#endif
            const bool here = m == 1 && position < attend_main;
            if (!here) upcoming = pool_after(plan + 1, T);
            attention_scan(&p, m, here);
            merge_attention(&p, m, mixed[t0]);
#if MODEL_QSA && defined(MODEL_EXPERTS)
            if (consume) demand_mask(position, plan, state, index, demand_enter, mask_ready, consume,
                                     options.qsa_mask, options.qsa_stride);
#endif
        }
    }
#if MODEL_GPU_HYBRID_ATTENTION
finish_attention:
#endif
    per_token(attention_finish, T);
    kscope = core;
    float *o = out[0];
    upcoming = pool_after(plan + 2, T);
    quant_multiply_many(1, &w->o, &o, &width, mixed[0], MODEL_Q, T, false, INPUT_O);
}

static __attribute__((unused)) void attention_block(const struct attention_c *c, const struct attention_w *w,
                                                     struct compiled_model *model, unsigned state, float *k_ring,
                                                     float *v_ring, row_t *qh, row_t *kh, row_t *vh, unsigned T,
                                                     unsigned position, row_t *out, unsigned plan)
{
    const struct qsa_c *index = NULL;
#ifdef MODEL_QSA_HAS_ADDENDUM
    if (!c->window && state < MODEL_KV_LAYERS && model_qsa_addendum[state].heads) index = &model_qsa_addendum[state];
#endif
    attention_run_block(c, w, index, model, state, k_ring, v_ring, qh, kh, vh, T, position, out, plan);
}

#if MODEL_QSA
static __attribute__((unused)) void attention_block_indexed(const struct attention_c *c, const struct attention_w *w,
                                                            const struct qsa_c *index, struct compiled_model *model,
                                                            unsigned state, float *k_ring, float *v_ring, row_t *qh,
                                                            row_t *kh, row_t *vh, unsigned T, unsigned position, row_t *out,
                                                            unsigned plan)
{
    attention_run_block(c, w, index, model, state, k_ring, v_ring, qh, kh, vh, T, position, out, plan);
}
#endif
