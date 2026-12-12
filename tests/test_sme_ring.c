// Check the SME key tile bounds and repeat a sliding-window pass over an FP16 ring without a checkpoint.
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

#if SME_PREFILL
enum { TOKENS = 255, WINDOW = 6, STRIDE = 256, RANK = 4 };
static float query[TOKENS][MODEL_Q], mixed[TOKENS][MODEL_Q], first[TOKENS][MODEL_Q];
static float sinks[TOKENS][MODEL_HEADS], relative[TOKENS][MODEL_HEADS][RANK], proj[RANK][WINDOW];
static kv_t own_keys[TOKENS][MODEL_KV], own_values[TOKENS][MODEL_KV];
static kv_t ring_keys[MODEL_RING_SLOTS][MODEL_KV], ring_values[MODEL_RING_SLOTS][MODEL_KV];

static float input(unsigned p, unsigned c, unsigned seed)
{
    const uint32_t bits = ((p + seed) * 2654435761u) ^ ((c + seed) * 1664525u);
    return ((int)(bits >> 25) - 64) / 64.0f;
}

static void check_score_normalizers(void)
{
    enum { ROWS = 17 };
    float logits[ROWS][MODEL_READOUT];
    struct score_normalizer normalizers[ROWS];
    for (unsigned r = 0; r < ROWS; ++r) {
        for (unsigned j = 0; j < MODEL_READOUT; ++j) logits[r][j] = input(r, j, 4);
        logits[r][r] = logits[r][MODEL_READOUT - 1] = 10;  // tie across chunks
    }
    struct phase *phase = next_phase();
    phase->count = 0, phase->first[0] = ROWS, phase->x = logits[0];
    phase->task = score_normalizer_task, phase->normalizers = normalizers;
    run_pool(phase);
    for (unsigned r = 0; r < ROWS; ++r) {
        double mass = 0;
        for (unsigned j = 0; j < MODEL_READOUT; ++j) mass += exp((double)logits[r][j] - 10);
        assert(normalizers[r].best == token_of(r) && normalizers[r].log_mass == log(mass));
    }
}

static void check_readout_softcap(void)
{
    enum { ROWS = 8, COLS = 4100, STRIDE = COLS + 3 };
    static float padded[ROWS][STRIDE], compact[ROWS][COLS], expected[ROWS][COLS];
    for (unsigned t = 0; t < ROWS; ++t) {
        for (unsigned v = 0; v < STRIDE; ++v) padded[t][v] = ((int)((17 * v + t) % 103) - 51) * 0.5f;
        memcpy(expected[t], padded[t], sizeof(expected[t]));
    }
    finish_readout(padded[0], STRIDE, compact[0], COLS, ROWS, 0);
    assert(!memcmp(expected, compact, sizeof(compact)));
    finish_readout(compact[0], COLS, compact[0], COLS, ROWS, 15);
    for (unsigned t = 0; t < ROWS; ++t)
        for (unsigned v = 0; v < COLS; ++v) expected[t][v] = tanhf(padded[t][v] / 15.f) * 15.f;
    assert(!memcmp(expected, compact, sizeof(compact)));
    finish_readout(padded[0], STRIDE, compact[0], COLS, ROWS, 15);
    assert(!memcmp(expected, compact, sizeof(compact)));
    enum { WIDE = 32769 };
    static float single[WIDE], result[WIDE];
    for (unsigned j = 0; j < WIDE; ++j) single[j] = input(0, j, 19);
    finish_readout(single, WIDE, result, WIDE, 1, 15);
    for (unsigned j = 0; j < WIDE; ++j) assert(result[j] == tanhf(single[j] / 15.f) * 15.f);
}

static void check_restart_position(void)
{
    const unsigned group = KIVI_GROUP;
    state_wrote(0, group + MODEL_RESTART_MARGIN);
    compact_ring[0][1] = compact_ring[1][1] = 1;
    assert(restart_position(group + 1, KV_COMPACT, MODEL_RESTART_MARGIN) == group + 1);
    compact_ring[1][1] = 3;  // the second positional state has already overwritten this group's FP16 keys
    assert(restart_position(group + 1, KV_COMPACT, MODEL_RESTART_MARGIN) == group);
    state_wrote(group + MODEL_RESTART_MARGIN, 1);
    assert(restart_position(group + 1, KV_FP16, MODEL_RESTART_MARGIN) == group + 1);
    assert(restart_position(group, KV_FP16, MODEL_RESTART_MARGIN) == 0);
    // The compact floor is beyond the convolution/sliding rings.
    assert(restart_position(group + 1, KV_COMPACT, MODEL_RESTART_MARGIN) == 0);

    // At the tuning lengths, an exact group boundary needs only sealed codes from older groups. Just before it,
    // every layer needs the last group's FP16 keys, and rounding back a group exceeds the new convolution ring.
    const unsigned boundaries[] = {1024, 4096};
    for (unsigned i = 0; i < sizeof(boundaries) / sizeof(*boundaries); ++i) {
        const unsigned p = boundaries[i], g = (p - 1) / KIVI_GROUP;
        state_wrote(0, p + 16);
        compact_ring[0][g % 2] = compact_ring[1][g % 2] = g;
        assert(restart_position(p - 1, KV_COMPACT, 29) == p - 1);
        compact_ring[1][g % 2] = g + 2;
        assert(restart_position(p - 1, KV_COMPACT, 29) == 0);
        assert(restart_position(p, KV_COMPACT, 29) == p);
    }
    state_wrote(0, 1);
}

static void check_router_rows(void)
{
    // Just over half a MiB and a non-multiple of four, so both a pooled body and its BF16 tail are exercised.
    enum { ROWS = (512u << 10) / (MODEL_WIDTH * sizeof(uint16_t)) + 1 };
    static uint16_t weights[ROWS][MODEL_WIDTH];
    float x[MODEL_WIDTH], serial[ROWS], decoded[ROWS];
    for (unsigned c = 0; c < MODEL_WIDTH; ++c) x[c] = input(c, 0, 3) / (1 + c % 5);
    (void)next_phase();
    for (unsigned bf16 = 0; bf16 < 2; ++bf16) {
        for (unsigned r = 0; r < ROWS; ++r)
            for (unsigned c = 0; c < MODEL_WIDTH; ++c) {
                const float f = input(r, c, 7) / (1 + r % 7);
                if (bf16) {
                    uint32_t bits;
                    memcpy(&bits, &f, sizeof(bits));
                    weights[r][c] = (uint16_t)(bits >> 16);
                } else {
                    const float16_t half = (float16_t)f;
                    memcpy(weights[r] + c, &half, sizeof(half));
                }
            }
        router_logits(weights[0], x, ROWS, bf16, false, serial);
        const uint64_t before = atomic_load(&ticket) >> 32;
        router_logits(weights[0], x, ROWS, bf16, true, decoded);
        assert((atomic_load(&ticket) >> 32) == before + (workers > 0));
        assert(!memcmp(serial, decoded, sizeof(decoded)));
        // The old unit (four tasks for 256 rows) and the new one give the same bytes; both count their pool phase.
        float old_unit[ROWS];
        router_tasks = false;
        router_logits(weights[0], x, ROWS, bf16, true, old_unit);
        router_tasks = true;
        assert(!memcmp(serial, old_unit, sizeof(old_unit)));
    }
    // The unit is whole BF16 four-row groups and covers the rows; the measured geometry (256 rows) was 64 rows and four tasks
    // on ten threads and is now sixteen tasks of 16 rows.
    for (unsigned w = 1; w <= 15; ++w)
        for (unsigned rows = 8; rows <= 1100; rows += 3) {
            const unsigned unit = router_unit(rows, w), tasks = (rows + unit - 1) / unit;
            assert(unit && unit % 4 == 0 && tasks * unit >= rows && tasks <= 2 * (w + 1));
        }
    assert(router_unit(256, 9) == 16 && 256 / router_unit(256, 9) == 16);
    router_tasks = false;
    assert(router_unit(256, 9) == 64 && 256 / router_unit(256, 9) == 4);
    router_tasks = true;
    puts("test_sme_ring: FP16 and BF16 router rows are bit-identical with decode dispatch");
}

static int32_t max_int16_dot(unsigned levels)
{
    enum { COLS = 128, BITS = 4, GROUP = 4 * (2 + 8 * BITS), TILE = 8 + COLS / QUANT_GROUP * GROUP };
    unsigned char packed[8][TILE];
    for (unsigned tile = 0; tile < 8; ++tile) {
        const _Float16 units[] = {.25f, .25f, .25f, .25f};
        memcpy(packed[tile], units, sizeof(units));
        for (unsigned g = 0; g < COLS / QUANT_GROUP; ++g) {
            unsigned char *p = packed[tile] + 8 + g * GROUP;
            memset(p, 1, 4), memset(p + 4, 16, 4), memset(p + 8, 0xff, GROUP - 8);
        }
    }
    static struct sme_input input;
    input.cols = input.span = COLS, input.tokens = input.spans = 1, input.levels = (float)levels;
    uint32_t panel[COLS / 2][32];
    float scales[32], middles[32];
    dequant_panel(packed[0], TILE / 4, BITS, false, COLS, levels, panel[0], scales, middles);
    const uint32_t word = levels | levels << 16;
    for (unsigned j = 0; j < COLS / 2; ++j) {
        input.words[0][j][0] = word;
        for (unsigned r = 0; r < 32; ++r) assert(panel[j][r] == word);
    }
    int32_t sum[32][32];
    fused_span(panel[0], &input, 0, COLS / 2, sum);
    return sum[0][0];
}

static void check_int16_levels(void)
{
    unsigned reduced = 0;
    for (unsigned span = QUANT_GROUP; span <= 16384; span += QUANT_GROUP) {
        const unsigned old = (unsigned)fminf(floorf(sqrtf(2147483647.0f / span)), 32767);
        const unsigned levels = sme_int16_levels(span);
        const bool overflow = (uint64_t)span * old * old > INT32_MAX;
        assert(levels == old - overflow && (uint64_t)span * levels * levels <= INT32_MAX);
        reduced += overflow;
    }
    assert(sme_int16_levels(128) == 4095);
    assert(max_int16_dot(4096) == INT32_MIN);
    assert(max_int16_dot(sme_int16_levels(128)) == 128 * 4095 * 4095);
    printf("test_sme_ring: int16 limits reduce %u of %u spans and keep a maximum affine Q4 dot positive\n",
           reduced, 16384 / QUANT_GROUP);
}

static void check_score_bounds(void)
{
    static float keys[MODEL_KV][STRIDE], values[STRIDE][MODEL_KV];
    struct phase p = {.position = 0, .tokens = TOKENS, .window = WINDOW, .cols = STRIDE,
                      .keys = keys[0], .values = values[0], .query = query[0], .y = {mixed[0]}};
    sme_attend(&p, 0);
    assert(scratch_count == 1 && scratches[0]->used == STRIDE * 32 * sizeof(float));
    unsigned char *tail = (unsigned char *)scratches[0]->base + scratches[0]->used;
    memset(tail, 0xa5, 32 * 32 * sizeof(float));
    sme_attend(&p, (TOKENS - 1) / 32);
    for (unsigned i = 0; i < 32 * 32 * sizeof(float); ++i) assert(tail[i] == 0xa5);
}

static void sliding_window(unsigned position, unsigned tokens)
{
    const unsigned start = position + 1 > WINDOW ? position + 1 - WINDOW : 0;
    for (unsigned n = start; n < position + tokens; ++n)
        for (unsigned c = 0; c < MODEL_KV; ++c) {
            const unsigned r = n < position ? n % MODEL_RING_SLOTS : n - position;
            (n < position ? ring_keys : own_keys)[r][c] = input(n, c, 2);
            (n < position ? ring_values : own_values)[r][c] = input(n, c, 7);
        }
    for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned c = 0; c < MODEL_Q; ++c) query[t][c] = input(position + t, c, 3);
        for (unsigned h = 0; h < MODEL_HEADS; ++h) {
            sinks[t][h] = input(position + t, h, 5);
            for (unsigned j = 0; j < RANK; ++j) relative[t][h][j] = input(position + t, h * RANK + j, 11);
        }
    }
    for (unsigned j = 0; j < RANK; ++j)
        for (unsigned d = 0; d < WINDOW; ++d) proj[j][d] = input(j, d, 17);
    const struct kv_layer kv = {.keys = ring_keys, .values = ring_values};
    const struct phase p = {.start = start, .slots = MODEL_RING_SLOTS, .window = WINDOW, .extent = WINDOW, .d_rel = RANK,
                            .keys = (const float *)own_keys, .values = (const float *)own_values, .sinks = sinks[0],
                            .relative = relative[0][0], .proj = proj[0]};
    for (unsigned run = 0; run < 20; ++run) {
        sme_attention(query[0], &kv, KV_FP16, tokens, position, mixed[0], &p);
        if (run == 0) memcpy(first, mixed, tokens * sizeof(first[0]));
        else assert(!memcmp(first, mixed, tokens * sizeof(first[0])));
    }
    for (unsigned t = 0; t < tokens; ++t)
        for (unsigned h = 0; h < MODEL_HEADS; ++h) {
            float sum = expf(sinks[t][h]), value[MODEL_HEAD_WIDTH] = {0};
            const unsigned last = position + t, earliest = last + 1 > WINDOW ? last + 1 - WINDOW : 0;
            const unsigned group = h / GROUP_HEADS * MODEL_HEAD_WIDTH;
            for (unsigned n = earliest; n <= last; ++n) {
                float dot = 0, bias = 0;
                for (unsigned c = 0; c < MODEL_HEAD_WIDTH; ++c)
                    dot = fmaf(input(n, group + c, 2), query[t][h * MODEL_HEAD_WIDTH + c] * MODEL_ATTENTION_SCALE, dot);
                for (unsigned j = 0; j < RANK; ++j) bias += relative[t][h][j] * proj[j][last - n];
                const float weight = expf(dot + bias);
                sum += weight;
                for (unsigned c = 0; c < MODEL_HEAD_WIDTH; ++c)
                    value[c] = fmaf(input(n, group + c, 7), weight, value[c]);
            }
            for (unsigned c = 0; c < MODEL_HEAD_WIDTH; ++c)
                assert(fabsf(mixed[t][h * MODEL_HEAD_WIDTH + c] - value[c] / sum) < 2e-5f);
        }
}
#endif

int main(void)
{
#if SME_PREFILL
    check_int16_levels();
    int sme = 0;
    size_t size = sizeof(sme);
    check(!sysctlbyname("hw.optional.arm.FEAT_SME2", &sme, &size, NULL, 0) && sme, "test_sme_ring needs SME2");
    check_score_bounds();
    check_score_normalizers();
    check_readout_softcap();
    check_router_rows();
    check_restart_position();
    for (unsigned tokens = 252; tokens <= TOKENS; ++tokens) {
        sliding_window(0, tokens);
        sliding_window(MODEL_RING_SLOTS + 3, tokens);  // the earlier positions straddle the ring wrap
    }
    puts("test_sme_ring: score tiles bounded; 20 identical passes per shape; FP32 reference within 2e-5");
    return 0;
#else
    fputs("test_sme_ring needs an SME2 build\n", stderr);
    return 1;
#endif
}
