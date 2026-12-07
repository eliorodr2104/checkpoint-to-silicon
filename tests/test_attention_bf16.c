// Check exact NEON BF16 products and the SME relative-bias lane bounds without a checkpoint.
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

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

int main(void)
{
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
