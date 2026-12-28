// Check exact NEON BF16 products and the SME relative-bias lane bounds without a checkpoint.
#define TEST_GATED_GQA
#define TEST_KV_SPILL_YARN
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

// FP32 affine multipliers as lowering stores them after adding one to the checkpoint values.
static const float gated_norm[2][MODEL_HEAD_WIDTH] __attribute__((used, section("__MODEL,__weights"))) = {
    {.625f, 1.125f, .875f, 1.375f, .75f, 1.5f, .9375f, 1.125f, [8 ... MODEL_HEAD_WIDTH - 1] = 1.125f},
    {1.5f, .875f, 1.125f, .9375f, .5f, 1.25f, .625f, 1.375f, [8 ... MODEL_HEAD_WIDTH - 1] = .875f},
};

enum { GATED_TOKENS = 7, TEST_QROWS = 2 * MODEL_Q, Q4_GROUP_BYTES = 136, TEST_TILE_BYTES = 8 + MODEL_WIDTH / 64 * Q4_GROUP_BYTES };

static struct weight gated_matrix(unsigned matrix, unsigned rows)
{
    static unsigned char packed[4][TEST_QROWS / 4][TEST_TILE_BYTES];
    for (unsigned r = 0; r < rows; r += 4) {
        unsigned char *tile = packed[matrix][r / 4];
        const _Float16 units[] = {.015625f, .015625f, .015625f, .015625f};
        memcpy(tile, units, sizeof(units));
        for (unsigned g = 0; g < MODEL_WIDTH / 64; ++g) {
            unsigned char *group = tile + 8 + g * Q4_GROUP_BYTES;
            memset(group, 1, 4), memset(group + 4, 16, 4);
            for (unsigned j = 0; j < 128; ++j) {
                uint32_t bits = (r + 1) * 2654435761u ^ (j + 2 * g + 1) * 1664525u ^ (matrix + 1) * 12387029u;
                bits ^= bits << 17;
                group[8 + j] = (uint8_t)(bits >> 19);
            }
        }
    }
    return at_address(packed[matrix][0], 4);
}

static void vendor_head(float *x, const float *norm, unsigned position)
{
    float square = 0;
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) square += x[j] * x[j];
    const float inverse = 1 / sqrtf(square / MODEL_HEAD_WIDTH + MODEL_NORM_EPS);
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) x[j] = (x[j] * inverse) * norm[j];
    // The pinned implementation's rotate_half operates only on the prefix of 8 channels.
    for (unsigned j = 0; j < 4; ++j) {
        float a = x[j], b = x[j + 4], phase = ldexpf((float)position, -3 * (int)j);
        x[j] = a * cosf(phase) - b * sinf(phase);
        x[j + 4] = b * cosf(phase) + a * sinf(phase);
    }
}

static void check_kv_rotation(void)
{
    enum { WIDTH = 32, HEADS = 4, KV_HEADS = 2 };
    _Static_assert(KV_HEAD_FORMATS(48) == 0x15 && KV_HEAD_FORMATS(192) == 0x15,
                   "non-power-of-two heads may use FP16, e4m3 and KIVI");
    _Static_assert(KV_HEAD_FORMATS(WIDTH) == 0x3f && KV_HEAD_FORMATS(128) == 0x3f,
                   "power-of-two heads keep all six formats");
    float kv[KV_HEADS][WIDTH], shared[HEADS][WIDTH], expected[HEADS][WIDTH];
    for (unsigned h = 0; h < KV_HEADS; ++h)
        for (unsigned j = 0; j < WIDTH; ++j) kv[h][j] = ((int)((13 * j + 23 * h) % 97) - 48) * .015625f;
    for (unsigned h = 0; h < HEADS; ++h) memcpy(shared[h], kv[h / 2], sizeof(shared[h]));
    memcpy(expected, shared, sizeof(shared));
    rotate_kv(shared[0], HEADS, false);
    rotate_kv(kv[0], KV_HEADS, false);
    for (unsigned h = 0; h < HEADS; ++h) assert(!memcmp(shared[h], kv[h / 2], sizeof(shared[h])));
    rotate_kv(shared[0], HEADS, true);
    for (unsigned h = 0; h < HEADS; ++h)
        for (unsigned j = 0; j < WIDTH; ++j) assert(fabsf(shared[h][j] - expected[h][j]) < 2e-7f);

    const uint64_t signs = 0x9e3779b97f4a7c15ULL;
    for (unsigned width = 64; width <= 256; width *= 2)
        for (unsigned back = 0; back < 2; ++back) {
            float original[HEADS * 256], changed[HEADS * 256];
            const unsigned n = HEADS * width;
            for (unsigned i = 0; i < n; ++i)
                original[i] = changed[i] = ((int)((29 * i + 17) % 127) - 63) * .015625f;
            rotate_kv_heads(changed, HEADS, width, back);
            for (unsigned i = 0; i < n && !back; ++i)
                if (signs >> i % 64 & 1) original[i] = -original[i];
            hadamard(original, n, width);
            const float scale = 1 / sqrtf(width);
            for (unsigned i = 0; i < n; ++i) original[i] *= back && signs >> i % 64 & 1 ? -scale : scale;
            assert(!memcmp(changed, original, n * sizeof(*original)));
        }
}

static void check_gated_gqa(void)
{
    struct attention_w w = {.q = gated_matrix(0, TEST_QROWS), .k = gated_matrix(1, MODEL_KV),
                            .v = gated_matrix(2, MODEL_KV), .o = gated_matrix(3, MODEL_WIDTH),
                            .q_norm = (uintptr_t)gated_norm[0] - (uintptr_t)weight_start,
                            .k_norm = (uintptr_t)gated_norm[1] - (uintptr_t)weight_start};
    const struct attention_c c = {.heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS, .head_width = MODEL_HEAD_WIDTH,
                                  .eps = MODEL_NORM_EPS, .options = ATTENTION_FIXED_ROPE | ATTENTION_PACKED_Q_GATE};
    row_t input[GATED_TOKENS], out[GATED_TOKENS], incremental[GATED_TOKENS];
    for (unsigned t = 0; t < GATED_TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j)
            input[t][j] = ((int)((13 * j + 23 * t) % 97) - 48) * .015625f;
    const struct weight qkv[] = {w.q, w.k, w.v};
    const unsigned dims[] = {TEST_QROWS, MODEL_KV, MODEL_KV};
    float packed[GATED_TOKENS][TEST_QROWS], query[GATED_TOKENS][MODEL_Q], key[GATED_TOKENS][MODEL_KV], value[GATED_TOKENS][MODEL_KV];
    float *output[] = {packed[0], key[0], value[0]};
    quant_multiply_many(3, qkv, output, dims, input[0], MODEL_WIDTH, GATED_TOKENS, false, INPUT_QKV);
    assert(memcmp(packed[0], packed[1], sizeof(packed[0])) != 0);
    for (unsigned t = 0; t < GATED_TOKENS; ++t) {
        for (unsigned h = 0; h < MODEL_HEADS; ++h) {
            float *x = query[t] + h * MODEL_HEAD_WIDTH;
            memcpy(x, packed[t] + h * 2 * MODEL_HEAD_WIDTH, MODEL_HEAD_WIDTH * sizeof(float));
            vendor_head(x, gated_norm[0], t);
        }
        for (unsigned h = 0; h < MODEL_KV_HEADS; ++h) vendor_head(key[t] + h * MODEL_HEAD_WIDTH, gated_norm[1], t);
    }

    const size_t bytes = cache_bytes(KV_POSITIONS, KV_FP16);
    struct compiled_workspace work = {.cache = kv_reserve(bytes)};
    struct compiled_model model = {.work = &work, .context = KV_POSITIONS, .format = KV_FP16};
    attention_block(&c, &w, &model, 0, NULL, NULL, input, input, input, GATED_TOKENS, 0, out, 0);
    for (unsigned t = 0; t < GATED_TOKENS; ++t)
        for (unsigned h = 0; h < MODEL_HEADS; ++h) {
            const unsigned hq = h * MODEL_HEAD_WIDTH, hk = h / GROUP_HEADS * MODEL_HEAD_WIDTH;
            double mass = 0, score[GATED_TOKENS];
            for (unsigned p = 0; p <= t; ++p) {
                double dot = 0;
                for (unsigned d = 0; d < MODEL_HEAD_WIDTH; ++d)
                    dot += query[t][hq + d] * (_Float16)key[p][hk + d];
                score[p] = exp(dot * MODEL_ATTENTION_SCALE), mass += score[p];
            }
            for (unsigned d = 0; d < MODEL_HEAD_WIDTH; ++d) {
                double mixed = 0;
                for (unsigned p = 0; p <= t; ++p) mixed += score[p] * (_Float16)value[p][hk + d];
                const double gate = 1.0 / (1 + exp(-packed[t][2 * hq + MODEL_HEAD_WIDTH + d]));
                assert(fabsf(att.query[t * MODEL_Q + hq + d] - query[t][hq + d]) < .00001f);
                assert(fabs(att.mixed[t][hq + d] - gate * mixed / mass) < .0001);
            }
        }
    kv_rewind(&model, 0);
    attention_block(&c, &w, &model, 0, NULL, NULL, input, input, input, 3, 0, incremental, 0);
    for (unsigned t = 3; t < GATED_TOKENS; ++t)
        attention_block(&c, &w, &model, 0, NULL, NULL, input + t, input + t, input + t, 1, t, incremental + t, 0);
    for (unsigned t = 0; t < GATED_TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) assert(fabsf(incremental[t][j] - out[t][j]) < .0001f);
    // Keep an old prompt, replace its suffix and decode one token at a time from the rewound cache.
    kv_rewind(&model, 3);
    for (unsigned t = 3; t < GATED_TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) input[t][j] += (int)((j + t) % 13) * .0625f;
    for (unsigned t = 3; t < GATED_TOKENS; ++t)
        attention_block(&c, &w, &model, 0, NULL, NULL, input + t, input + t, input + t, 1, t, incremental + t, 0);
    kv_rewind(&model, 0);
    attention_block(&c, &w, &model, 0, NULL, NULL, input, input, input, GATED_TOKENS, 0, out, 0);
    for (unsigned t = 3; t < GATED_TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) assert(fabsf(incremental[t][j] - out[t][j]) < .0001f);
    kv_rewind(&model, 0);
    assert(!munmap(work.cache, bytes));
    puts("test_attention_bf16: packed gated GQA matches half-split prefix, normalized heads and incremental FP16 KV");
}

enum { SPILL_ROWS = 276, SPILL_VISITS = 3 };

// Two positional states with a wrapped window ring, or dense states crossing a dynamic YaRN boundary.
static void check_spill_pass(struct compiled_model *model, row_t input[SPILL_ROWS], row_t out[SPILL_VISITS][SPILL_ROWS],
                             bool yarn)
{
    static row_t normalized[BLOCK], residual[BLOCK];
    static float query[BLOCK][MODEL_Q], mixed[BLOCK][MODEL_Q], key[BLOCK][MODEL_KV], value[BLOCK][MODEL_KV];
    static float cosine[BLOCK][MODEL_HEAD_WIDTH / 2], sine[BLOCK][MODEL_HEAD_WIDTH / 2];
    const struct attention_w weights = {.q = gated_matrix(0, MODEL_Q), .k = gated_matrix(1, MODEL_KV),
                                       .v = gated_matrix(2, MODEL_KV), .o = gated_matrix(3, MODEL_WIDTH),
                                       .bias_q = SIZE_MAX, .bias_k = SIZE_MAX, .bias_v = SIZE_MAX,
                                       .q_norm = SIZE_MAX, .k_norm = SIZE_MAX};
    struct attention_c shape = {.heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS,
                                .head_width = MODEL_HEAD_WIDTH, .eps = MODEL_NORM_EPS};
    const unsigned counts[] = {127, 1, 128, 4, 15, 1};
    unsigned position = 0;
    step.normalized = normalized, step.residual = residual, step.query = query, step.mixed = mixed;
    step.key = key, step.value = value, step.cosine = cosine, step.sine = sine;
    step.format = KV_COMPACT;
    yarn_on = yarn;
    rope_end = SPILL_ROWS;
    for (unsigned i = 0; i < sizeof(counts) / sizeof(*counts); ++i) {
        const unsigned n = counts[i];
        assert(rope_pass(model, position, n) == n);
        state_wrote(position, n);
        memcpy(step.normalized, input + position, (size_t)n * sizeof(row_t));
        for (unsigned t = 0; t < n; ++t)
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 2; ++j) {
                const float angle = (position + t) * model->work->frequency[j];
                step.cosine[t][j] = cosf(angle) * rope_gain, step.sine[t][j] = sinf(angle) * rope_gain;
            }
        attention_layer(&shape, &weights, model, 0, n, position, 0);
        memcpy(out[0] + position, step.residual, (size_t)n * sizeof(row_t));
        if (yarn) {
            memset(out[1] + position, 0, (size_t)n * sizeof(row_t));
            memcpy(step.normalized, out[0] + position, (size_t)n * sizeof(row_t));
            attention_layer(&shape, &weights, model, 1, n, position, 0);
            memcpy(out[2] + position, step.residual, (size_t)n * sizeof(row_t));
        } else {
            shape.window = 33;
            attention_block(&shape, &weights, model, 0, NULL, NULL, out[0] + position, out[0] + position, out[0] + position,
                            n, position, out[1] + position, 0);
            shape.window = 0;
            attention_block(&shape, &weights, model, 1, NULL, NULL, out[1] + position, out[1] + position, out[1] + position,
                            n, position, out[2] + position, 0);
        }
        position += n;
    }
    assert(position == SPILL_ROWS && position > MODEL_RING_SLOTS && rope_scale == (unsigned)yarn);
}

static void check_spill(const char *scratch)
{
    char directory[PATH_MAX];
    const int written = snprintf(directory, sizeof(directory), "%s/kv-spill-mixed-XXXXXX", scratch);
    assert(written > 0 && (size_t)written < sizeof(directory) && mkdtemp(directory));
    assert(!setenv("MODEL_KV_SPILL", directory, 1));
    static row_t input[2][SPILL_ROWS], expected[2][SPILL_VISITS][SPILL_ROWS], actual[SPILL_VISITS][SPILL_ROWS];
    for (unsigned v = 0; v < 2; ++v)
        for (unsigned t = 0; t < SPILL_ROWS; ++t)
            for (unsigned j = 0; j < MODEL_WIDTH; ++j)
                input[v][t][j] = ((int)((13 * j + 23 * t + 47 * v) % 97) - 48) * .015625f;
    memory.bounded = true;
    memory.total = 32 << 20;
    struct compiled_workspace ws = {0};
    memcpy(ws.frequency, model_frequency, sizeof(ws.frequency));
    struct compiled_model model = {.work = &ws, .format = KV_COMPACT};
    static unsigned char group0[2][KV_SPILL_COMPACT_BLOCK_BYTES];
    kv_open(&model);
    for (unsigned v = 0; v < 2; ++v) {
        check_spill_pass(&model, input[v], expected[v], v == 1);
        assert(isfinite(expected[v][2][SPILL_ROWS - 1][0]) && expected[v][2][SPILL_ROWS - 1][0] != 0);
        const struct kv_layer state = kv_layer(ws.cache, model.context, KV_COMPACT, 0);
        memcpy(group0[v], compact_block(&state, 0, 0), sizeof(group0[v]));
        kv_rewind(&model, 0);
    }
    assert(memcmp(expected[0], expected[1], sizeof(expected[0])));
    assert(!munmap(ws.cache, cache_bytes(model.context, model.format)) && !munmap(ring_base, page_bytes(RING_BYTES)));
    memory.fixed -= page_bytes(RING_BYTES);

    kv_spill_enabled = true;
    const size_t hot_rings = page_bytes(COMPACT_RING) + page_bytes(RING_BYTES);
    kv_spill_hot_limit = hot_rings + 3 * KV_SPILL_COMPACT_BLOCK_BYTES;
    kv_open(&model);
    for (unsigned replay = 0; replay < 3; ++replay) {
        const unsigned v = replay % 2;
        check_spill_pass(&model, input[v], actual, v == 1);
        assert(!memcmp(expected[replay % 2], actual, sizeof(actual)));
        assert(kv_spill_hot_bytes(&kv_spill) + hot_rings <= kv_spill_hot_limit);
        assert(kv_spill.ends[0] == 3 && kv_spill.ends[1] == 3);
        const struct kv_spill_stats stats = kv_spill_snapshot(&kv_spill);
        assert(stats.read_bytes && stats.write_bytes && stats.evictions);
        struct kv_spill_lease lease;
        assert(kv_spill_acquire(&kv_spill, 0, 0, &lease));
        assert(!memcmp(lease.data, group0[v], sizeof(group0[v])));
        kv_spill_release(&kv_spill, &lease);
        kv_rewind(&model, 0);
        assert(kv_spill.fd < 0 && !kv_spill_hot_bytes(&kv_spill) && !kv_spill.stats.evictions);
        assert(!rope_scale && rope_gain == 1 && !memcmp(ws.frequency, model_frequency, sizeof(ws.frequency)));
    }
    kv_spill_finish();
    assert(!munmap(ws.cache, page_bytes(COMPACT_RING)) && !munmap(ring_base, page_bytes(RING_BYTES)));
    assert(!rmdir(directory));
    puts("KV5 spill: mixed visits, FP16 window wrap, dynamic YaRN, cold codes and scales match resident KV5 byte for byte");
}

static float fixture_value(void)
{
    static uint32_t seed = 41;
    seed = seed * 1664525u + 1013904223u;
    return ldexpf((float)((int)(seed >> 8) - (1 << 23)), (int)(seed & 15) - 31);
}

static void check_bf16(void)
{
    enum { ROWS = 23, TOKENS = 5, COLS = 128 };
    uint16_t weight[ROWS * COLS];
    float x[TOKENS * COLS], actual[TOKENS * ROWS], expected[TOKENS * ROWS];
    for (unsigned i = 0; i < ROWS * COLS; ++i) {
        const float v = fixture_value();
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        weight[i] = (uint16_t)(bits >> 16);
    }
    for (unsigned i = 0; i < TOKENS * COLS; ++i) x[i] = fixture_value();
    const unsigned cols[] = {8, 24, COLS};
    for (unsigned c = 0; c < sizeof(cols) / sizeof(*cols); ++c)
        for (unsigned rows = 1; rows <= ROWS; ++rows)
            for (unsigned tokens = 1; tokens <= TOKENS; ++tokens) {
                for (unsigned i = 0; i < TOKENS * ROWS; ++i) actual[i] = expected[i] = -0x1.02p+20f;
                const struct bf16_job job = {weight, x, actual, rows};
                bf16_neon(1, &job, cols[c], tokens);
                for (unsigned t = 0; t < tokens; ++t)
                    for (unsigned r = 0; r < rows; ++r)
                        expected[t * rows + r] = dot_bf16(weight + r * cols[c], x + t * cols[c], cols[c]);
                assert(!memcmp(actual, expected, sizeof(actual)));
            }
}

static void check_bf16_batch(void)
{
    enum { JOBS = 6, COLS = 1024, ROWS = 97 };
    static uint16_t weights[JOBS][COLS * ROWS];
    static float input[JOBS][COLS], actual[JOBS][ROWS], expected[JOBS][ROWS];
    struct bf16_job jobs[JOBS];
    for (unsigned j = 0; j < JOBS; ++j) {
        for (unsigned i = 0; i < COLS; ++i) input[j][i] = fixture_value();
        for (unsigned i = 0; i < COLS * ROWS; ++i) {
            const float v = fixture_value();
            uint32_t bits;
            memcpy(&bits, &v, sizeof(bits));
            weights[j][i] = (uint16_t)(bits >> 16);
        }
        jobs[j] = (struct bf16_job){weights[j], input[j], actual[j], ROWS};
        for (unsigned r = 0; r < ROWS; ++r)
            expected[j][r] = dot_bf16(weights[j] + r * COLS, input[j], COLS);
    }
    bf16_neon(JOBS, jobs, COLS, 1);
    assert(!memcmp(actual, expected, sizeof(actual)));
}

static void check_message_blend(void)
{
    enum { JOBS = 3, RANK = 24 };
    uint16_t weights[JOBS][2][MODEL_WIDTH * RANK];
    float input[JOBS][RANK], hidden[JOBS][MODEL_WIDTH], message[JOBS][MODEL_WIDTH];
    float projected[JOBS][2][MODEL_WIDTH], actual[JOBS][MODEL_WIDTH], expected[JOBS][MODEL_WIDTH];
    struct bf16_job separate[2 * JOBS];
    struct message_gate_job paired[JOBS];
    for (unsigned j = 0; j < JOBS; ++j) {
        for (unsigned i = 0; i < RANK; ++i) input[j][i] = fixture_value();
        for (unsigned i = 0; i < MODEL_WIDTH; ++i) hidden[j][i] = fixture_value(), message[j][i] = fixture_value();
        for (unsigned g = 0; g < 2; ++g) {
            for (unsigned i = 0; i < MODEL_WIDTH * RANK; ++i) {
                const float f = fixture_value();
                uint32_t bits;
                memcpy(&bits, &f, sizeof(bits));
                weights[j][g][i] = (uint16_t)(bits >> 16);
            }
            separate[2 * j + g] = (struct bf16_job){weights[j][g], input[j], projected[j][g], MODEL_WIDTH};
        }
        paired[j] = (struct message_gate_job){weights[j][0], weights[j][1], input[j], hidden[j], message[j], actual[j]};
    }

    bf16_neon(2 * JOBS, separate, RANK, 1);
    setenv("MODEL_FUSE_MESSAGE", "1", 1);
    const bool pooled = workers && 2 * JOBS * RANK * MODEL_WIDTH > BF16_MAIN;
    assert(message_pool_gates(JOBS, RANK) == pooled);
    unsetenv("MODEL_FUSE_MESSAGE");
    if (!pooled) return;
    for (unsigned j = 0; j < JOBS; ++j)
        message_blend(hidden[j], message[j], projected[j][0], projected[j][1], expected[j], MODEL_WIDTH);
    const uint64_t ticket_before = atomic_load(&ticket) >> 32;
    assert(message_gates_neon(paired, JOBS, RANK));
    assert((atomic_load(&ticket) >> 32) == ticket_before + 1);
    assert(!memcmp(actual, expected, sizeof(actual)));

    paired[0].out = hidden[0] + 1;
    assert(!message_gates_neon(paired, JOBS, RANK));
    paired[0].out = hidden[1];
    assert(!message_gates_neon(paired, JOBS, RANK));
    paired[0].out = hidden[0];
    assert(message_gates_neon(paired, JOBS, RANK));
    assert(!memcmp(hidden[0], expected[0], sizeof(expected[0])));
    puts("test_attention_bf16: pooled message fusion matches the separate blend, with in-place output and alias guards");
}

static void check_message_sources(unsigned T, bool room)
{
    const size_t charged = page_bytes(CARRY_SOURCES * sizeof(row_t));
    const bool cached = T == 1 && room;
    struct carry s = {.h = take()};
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i) s.h[t][i] = fixture_value();
    carry_control(&s, 1, T);
    row_t query[3], expected[3][2], result[3][2];
    const float *queries[3] = {query[0], query[1], query[2]};
    row_t *expected_out[3] = {expected[0], expected[1], expected[2]};
    row_t *result_out[3] = {result[0], result[1], result[2]};
    for (unsigned q = 0; q < 3; ++q)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i) query[q][i] = fixture_value();

    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned block = 0; block < 2; ++block) {
            row_t *value = take();
            for (unsigned t = 0; t < T; ++t)
                for (unsigned i = 0; i < MODEL_WIDTH; ++i) value[t][i] = fixture_value();
            row_t *buffers[] = {s.h, value};
            residual_write(&s, buffers, 1, 0, 0, true, true, T);
            s.h = buffers[0];
            give(value);
        }
        const typeof(memory) saved = memory;
        memory.bounded = true;
        memory.total = room ? charged : 0;
        carry_control(&s, 2, T);
        assert(s.previous_count == 2 && (!!s.normalized_previous == cached));
        if (cached && !pass) assert(memory.scratch == charged);
        else assert(memory.scratch == saved.scratch);
        memory = saved;

        struct carry uncached = s;
        uncached.normalized_previous = NULL;
        for (unsigned q = 1; q <= 3; q += 2) {
            message_read(&uncached, queries, q, T, expected_out);
            message_read(&s, queries, q, T, result_out);
            for (unsigned i = 0; i < q; ++i)
                assert(!memcmp(expected[i], result[i], T * sizeof(row_t)));
        }
    }
    carry_free(&s);
}

static void check_message_cache(void)
{
    setenv("MODEL_CACHE_MESSAGE_SOURCES", "1", 1);
    check_message_sources(1, false);  // tight budget leaves the original read path active
    check_message_sources(1, true);   // both the single and triplet reads reuse each pass's new snapshots
    check_message_sources(2, true);   // bulk forward does not use a previous decode's scratch
    unsetenv("MODEL_CACHE_MESSAGE_SOURCES");
    puts("test_attention_bf16: cached message sources match repeated reads across restart, budget fallback and prefill");
}

static void check_empty_attention_chunks(void)
{
    enum { CHUNKS = 3 };
    struct partial live[MODEL_KV_HEADS] = {0}, padded[MODEL_KV_HEADS * CHUNKS];
    float query[MODEL_Q] = {0};
    struct phase p = {.position = 31, .chunks = CHUNKS, .partials = padded, .query = query, .kv_format = KV_INT8};
    for (unsigned g = 0; g < MODEL_KV_HEADS; ++g) {
        for (unsigned h = 0; h < GROUP_HEADS; ++h) {
            live[g].maximum[h] = 1, live[g].denominator[h] = 2;
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) live[g].sum[h][j] = (float)(g + h + j + 1);
        }
        padded[g * CHUNKS] = live[g];
        for (unsigned c = 1; c < CHUNKS; ++c) {
            const unsigned task = g * CHUNKS + c;
            struct partial *empty = padded + task;
            *empty = live[g];
            attend_group(&p, task);  // the first empty chunk starts at end, the next starts beyond it
            for (unsigned h = 0; h < GROUP_HEADS; ++h) {
                assert(empty->maximum[h] == -INFINITY);
                assert(empty->denominator[h] == 0 && !signbit(empty->denominator[h]));
            }
            assert(!memcmp(empty->sum, live[g].sum, sizeof(empty->sum)));
        }
    }
    float actual[MODEL_Q], expected[MODEL_Q];
    merge_attention(&p, 1, actual);
    p.chunks = 1, p.partials = live;
    merge_attention(&p, 1, expected);
    assert(!memcmp(actual, expected, sizeof(actual)));
}

static void check_fp16_qk(void)
{
    enum { WIDTH = 128, STRIDE = WIDTH + 8, HEADS = 3 };
    kv_t keys[ATTENTION_TILE][STRIDE];
    float widened[ATTENTION_TILE][STRIDE], queries[HEADS * WIDTH];
    const uint16_t special[] = {0, 0x8000, 1, 0x8001, 0x3c00, 0xbc00};  // signed zeros, subnormals, and +/-1
    for (unsigned i = 0; i < ATTENTION_TILE; ++i)
        for (unsigned j = 0; j < STRIDE; ++j) {
            keys[i][j] = (kv_t)fixture_value();
            if ((i + j) % 7 == 0) memcpy(&keys[i][j], &special[(i + j) % 6], sizeof(kv_t));
            widened[i][j] = (float)keys[i][j];
        }
    for (unsigned j = 0; j < HEADS * WIDTH; ++j) queries[j] = fixture_value();
    const unsigned widths[] = {16, WIDTH};
    for (unsigned w = 0; w < sizeof(widths) / sizeof(*widths); ++w)
        for (unsigned heads = 1; heads <= HEADS; ++heads)
            for (unsigned n = 1; n <= ATTENTION_TILE; ++n) {
                const unsigned width = widths[w];
                float actual[HEADS][ATTENTION_TILE], from_wide[HEADS][ATTENTION_TILE];
                tile_scores(keys, STRIDE, queries, width, heads, n, true, actual);
                tile_scores(widened, STRIDE, queries, width, heads, n, false, from_wide);
                for (unsigned h = 0; h < heads; ++h) {
                    const float *q = queries + h * width;
                    for (unsigned i = 0; i < n; ++i) {
                        float a[4] = {0}, b[4] = {0};
                        for (unsigned j = 0; j < width; j += 8)
                            for (unsigned lane = 0; lane < 4; ++lane) {
                                a[lane] = fmaf(q[j + lane], (float)keys[i][j + lane], a[lane]);
                                b[lane] = fmaf(q[j + lane + 4], (float)keys[i][j + lane + 4], b[lane]);
                            }
                        for (unsigned lane = 0; lane < 4; ++lane) a[lane] += b[lane];
                        const float expected = (a[0] + a[1]) + (a[2] + a[3]);
                        assert(!memcmp(&actual[h][i], &expected, sizeof(expected)));
                        assert(!memcmp(&from_wide[h][i], &expected, sizeof(expected)));
                    }
                }
            }
}

static void check_neon_relative_tile(void)
{
    enum { RANK = 17, EXTENT = 65 };
    float relative[RANK], projection[RANK * EXTENT], scores[ATTENTION_TILE];
    for (unsigned i = 0; i < RANK; ++i) relative[i] = fixture_value();
    for (unsigned i = 0; i < RANK * EXTENT; ++i) projection[i] = fixture_value();
    for (unsigned i = 0; i < ATTENTION_TILE; ++i) scores[i] = i % 2 ? fixture_value() : -INFINITY;
    for (unsigned n = 1; n <= ATTENTION_TILE; ++n)
        for (unsigned closest = 0; closest <= EXTENT + 2; ++closest) {
            float actual[ATTENTION_TILE], expected[ATTENTION_TILE];
            memcpy(actual, scores, sizeof(actual)), memcpy(expected, scores, sizeof(expected));
            relative_tile(actual, n, closest, relative, projection, RANK, EXTENT);
            for (unsigned i = 0; i < n; ++i) {
                const unsigned distance = closest + n - 1 - i;
                float bias = 0;
                for (unsigned j = 0; distance < EXTENT && j < RANK; ++j)
                    bias += relative[j] * projection[(size_t)j * EXTENT + distance];
                expected[i] += bias;
            }
            assert(!memcmp(actual, expected, sizeof(actual)));
        }
}

static void check_attention_exp(void)
{
    const float base[16] = {-103.98f, -87.4f, -10, -1.5f, -0.5f, -0.0f, 0, 0x1p-149f,
                            0.125f, 1, 7, 25, 69, 88.72f, 108, 127.99999f};
    const float exceptional[] = {-128, 128, -INFINITY, INFINITY, NAN};
    const float shifts[] = {0, 0.125f, -1, 128, -INFINITY, INFINITY, NAN};
    for (unsigned s = 0; s < sizeof(shifts) / sizeof(*shifts); ++s)
        for (unsigned lane = 0; lane <= 16; ++lane) {
            float input[16], want[16], actual[16];
            memcpy(input, base, sizeof(input));
            if (lane < 16) input[lane] = exceptional[lane % (sizeof(exceptional) / sizeof(*exceptional))];
            memcpy(want, input, sizeof(want)), memcpy(actual, input, sizeof(actual));
            expf_rows(want, 16, shifts[s]);
            expf_rows_16(actual, shifts[s]);
            assert(!memcmp(actual, want, sizeof(actual)));
            for (unsigned j = 0; j < 16; ++j) {
                const float scalar = expf(input[j] - shifts[s]);
                assert(!memcmp(&actual[j], &scalar, sizeof(scalar)) || (isnan(actual[j]) && isnan(scalar)));
            }
        }
}

#if SME_PREFILL
static void check_relative(void)
{
    enum { ROWS = 32, EXTENT = 65 };
    float bias[ROWS * EXTENT], scores[ROWS], actual[ROWS], expected[ROWS];
    for (unsigned i = 0; i < ROWS * EXTENT; ++i) bias[i] = fixture_value();
    for (unsigned r = 0; r < ROWS; ++r) scores[r] = r % 2 ? fixture_value() : -INFINITY;
    const unsigned extents[] = {0, 1, 6, EXTENT};
    for (unsigned e = 0; e < sizeof(extents) / sizeof(*extents); ++e)
        for (unsigned rows = 1; rows <= ROWS; ++rows)
            for (int a = -EXTENT - 2; a <= ROWS + 2; ++a) {
                const unsigned extent = extents[e];
                memcpy(actual, scores, sizeof(actual)), memcpy(expected, scores, sizeof(expected));
                sme_add_relative(actual, bias, rows, extent, a);
                for (unsigned r = 0; r < rows; ++r) {
                    const int distance = (int)r - a;
                    if (distance >= 0 && distance < (int)extent) expected[r] += bias[r * extent + (unsigned)distance];
                }
                assert(!memcmp(actual, expected, sizeof(actual)));
            }
}
#endif

int main(int argc, char **argv)
{
    assert(argc == 1 || argc == 2);
    if (argc == 2) {
        check_spill(argv[1]);
        return 0;
    }
    check_kv_rotation();
    check_gated_gqa();
    check_bf16();
    check_bf16_batch();
    check_message_blend();
    check_message_cache();
    check_empty_attention_chunks();
    check_neon_relative_tile();
    check_fp16_qk();
    check_attention_exp();
#if SME_PREFILL
    check_relative();
#endif
    puts("test_attention_bf16: BF16 token pairs, relative bias, and attention exponentials match bit for bit");
    return 0;
}
