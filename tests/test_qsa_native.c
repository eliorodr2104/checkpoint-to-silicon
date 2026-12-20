// Vendor QSA equations through the actual BF16 projection, KV mask and NEON value accumulation.
#define TEST_QSA_NATIVE
#define TEST_GATED_GQA
#define TEST_DENSE_ATTENTION_PAGES
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { HEADS = 2, DIM = 12, GROUP = 4, BUDGET = 8, TOKENS = 37, ROWS = (HEADS + 1) * DIM };
struct fixture_weights {
    uint16_t qk[ROWS][MODEL_WIDTH];
    float q_norm[DIM], k_norm[DIM];
};
static const struct fixture_weights operands __attribute__((used, section("__MODEL,__weights"))) = {
    .qk = {
#define ROW(j) [j] = {[j] = 0x3f80, [90 - j] = 0xbe80}
        ROW(0), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7), ROW(8), ROW(9), ROW(10), ROW(11),
        ROW(12), ROW(13), ROW(14), ROW(15), ROW(16), ROW(17), ROW(18), ROW(19), ROW(20), ROW(21), ROW(22), ROW(23),
        ROW(24), ROW(25), ROW(26), ROW(27), ROW(28), ROW(29), ROW(30), ROW(31), ROW(32), ROW(33), ROW(34), ROW(35),
#undef ROW
    },
    .q_norm = {1, .5f, 1, .75f, 1, 1.25f, 1, 1.5f, 1, 1, 1, .75f},
    .k_norm = {.75f, 1.25f, .875f, 1.25f, 1, .625f, 1, 1.375f, .75f, 1, .875f, 1.5f},
};
_Static_assert(sizeof(operands) == OPERAND_BYTES, "fixture payload");
static const struct qsa_c indexer = {HEADS, DIM, GROUP, BUDGET, 0, offsetof(struct fixture_weights, q_norm),
                                     offsetof(struct fixture_weights, k_norm), {0, 0, false}, SIZE_MAX, SIZE_MAX, SIZE_MAX, 0};

static void vendor_norm_rotate(double *x, const float *norm, unsigned position)
{
    double square = 0;
    for (unsigned j = 0; j < DIM; ++j) square += x[j] * x[j];
    for (unsigned j = 0; j < DIM; ++j) x[j] *= norm[j] / sqrt(square / DIM + MODEL_NORM_EPS);
    for (unsigned j = 0; j < 4; ++j) {
        const double a = x[j], b = x[j + 4], phase = ldexp((double)position, -3 * (int)j);
        x[j] = a * cos(phase) - b * sin(phase);
        x[j + 4] = b * cos(phase) + a * sin(phase);
    }
}

static void vendor_selection(const float input[TOKENS][MODEL_WIDTH], bool selected[TOKENS][TOKENS],
                             double keys[TOKENS / GROUP][DIM])
{
    double projected[TOKENS][ROWS];
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned j = 0; j < ROWS; ++j) projected[t][j] = input[t][j] - .25 * input[t][90 - j];
    for (unsigned g = 0; g < TOKENS / GROUP; ++g) {
        for (unsigned j = 0; j < DIM; ++j)
            for (unsigned i = 0; i < GROUP; ++i) keys[g][j] += projected[g * GROUP + i][HEADS * DIM + j] / GROUP;
        vendor_norm_rotate(keys[g], operands.k_norm, g * GROUP);
    }
    for (unsigned t = 0; t < TOKENS; ++t) {
        const unsigned complete = (t + 1) / GROUP;
        double score[TOKENS / GROUP] = {0};
        for (unsigned h = 0; h < HEADS; ++h) {
            double *q = projected[t] + h * DIM;
            vendor_norm_rotate(q, operands.q_norm, t);
            for (unsigned g = 0; g < complete; ++g) {
                double s = 0;
                for (unsigned j = 0; j < DIM; ++j) s += q[j] * keys[g][j];
                score[g] += fmax(s, 0) / sqrt(DIM);
            }
        }
        for (unsigned i = 0; i < BUDGET / GROUP && i < complete; ++i) {
            unsigned best = 0;
            for (unsigned g = 1; g < complete; ++g)
                if (score[g] > score[best]) best = g;
            score[best] = -INFINITY;
            for (unsigned g = best * GROUP; g < (best + 1) * GROUP; ++g) selected[t][g] = true;
        }
        for (unsigned g = complete * GROUP; g <= t; ++g) selected[t][g] = true;
    }
}

static void check_masks(const struct phase *options, const bool expected[TOKENS][TOKENS], unsigned position, unsigned count)
{
    for (unsigned t = 0; t < count; ++t)
        for (unsigned i = 0; i <= position + t; ++i) {
            const bool actual = !options->qsa_mask || (options->qsa_mask[t * options->qsa_stride + i / ATTENTION_TILE] >> (i % ATTENTION_TILE) & 1);
            assert(actual == expected[position + t][i]);
        }
}

static void check_attention(const struct phase *options, const bool selected[TOKENS], unsigned position, unsigned local_row)
{
    kv_t keys[TOKENS][MODEL_KV], values[TOKENS][MODEL_KV];
    float query[MODEL_Q] = {0}, out[MODEL_Q];
    for (unsigned h = 0; h < MODEL_HEADS; ++h) query[h * MODEL_HEAD_WIDTH] = .125f * (h + 1);
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned i = 0; i < MODEL_KV; ++i) {
            keys[t][i] = selected[t] ? (float)(t % 9) / 8 : NAN;
            values[t][i] = selected[t] ? (float)(t + i) / 32 : NAN;
        }
    const unsigned chunks = position / qsa_attention_span(position + 1) + 1;
    struct partial partials[MODEL_KV_HEADS * chunks];
    const struct phase p = {.position = position, .chunks = chunks, .partials = partials, .query = query,
                            .kv = {.keys = keys, .values = values}, .kv_format = KV_FP16,
                            .qsa_mask = options->qsa_mask + local_row * options->qsa_stride,
                            .qsa_stride = options->qsa_stride, .qsa_partials = true};
    for (unsigned i = 0; i < MODEL_KV_HEADS * chunks; ++i) attend_group(&p, i);
    merge_attention(&p, 1, out);
    for (unsigned h = 0; h < MODEL_HEADS; ++h) {
        double sum = 0, mixed[MODEL_HEAD_WIDTH] = {0};
        for (unsigned t = 0; t <= position; ++t) {
            if (!selected[t]) continue;
            const double w = exp(query[h * MODEL_HEAD_WIDTH] * MODEL_ATTENTION_SCALE * keys[t][0]);
            sum += w;
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) mixed[j] += w * values[t][h / GROUP_HEADS * MODEL_HEAD_WIDTH + j];
        }
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) assert(fabs(out[h * MODEL_HEAD_WIDTH + j] - mixed[j] / sum) < 1e-6);
    }
}

static struct weight packed_fixture(unsigned matrix, unsigned rows)
{
    enum { GROUP_BYTES = 136, TILE_BYTES = 8 + MODEL_WIDTH / 64 * GROUP_BYTES };
    static unsigned char packed[4][MODEL_WIDTH / 4][TILE_BYTES];
    for (unsigned r = 0; r < rows / 4; ++r) {
        const _Float16 scale[] = {.015625f, .015625f, .015625f, .015625f};
        memcpy(packed[matrix][r], scale, sizeof(scale));
        for (unsigned g = 0; g < MODEL_WIDTH / 64; ++g) {
            unsigned char *block = packed[matrix][r] + 8 + g * GROUP_BYTES;
            memset(block, 1, 4), memset(block + 4, 16, 4);
            for (unsigned i = 0; i < 128; ++i) {
                uint32_t bits = (r + 1) * 2654435761u ^ (i + g + 1) * 1664525u ^ (matrix + 1) * 12387029u;
                block[8 + i] = (uint8_t)((bits ^ (bits << 17)) >> 19);
            }
        }
    }
    return (struct weight){(size_t)((uintptr_t)packed[matrix] - (uintptr_t)weight_start), 4, false};
}

static void check_block(row_t input[TOKENS])
{
    const struct attention_c c = {.heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS, .head_width = MODEL_HEAD_WIDTH,
                                  .eps = MODEL_NORM_EPS, .options = ATTENTION_FIXED_ROPE};
    const struct attention_w w = {.q = packed_fixture(0, MODEL_Q), .k = packed_fixture(1, MODEL_KV),
                                  .v = packed_fixture(2, MODEL_KV), .o = packed_fixture(3, MODEL_WIDTH),
                                  .q_norm = SIZE_MAX, .k_norm = SIZE_MAX};
    struct compiled_workspace ws = {0};
    struct compiled_model model = {.work = &ws, .format = KV_FP16};
    kv_open(&model);
    row_t bulk[TOKENS], decode[TOKENS], dense[TOKENS], opted_out[TOKENS];
    attention_block_indexed(&c, &w, &indexer, &model, 0, NULL, NULL, input, input, input, TOKENS, 0, bulk, 0);
    assert(qsa_states[0].end == TOKENS);
    kv_rewind(&model, 0);
    for (unsigned t = 0; t < TOKENS; ++t)
        attention_block_indexed(&c, &w, &indexer, &model, 0, NULL, NULL, input + t, input + t, input + t, 1, t, decode + t, 0);
    kv_rewind(&model, 0);
    attention_block(&c, &w, &model, 0, NULL, NULL, input, input, input, TOKENS, 0, dense, 0);
    assert(!qsa_states[0].end && !memcmp(bulk, dense, (BUDGET + GROUP - 1) * sizeof(row_t)));
    assert(memcmp(bulk[BUDGET + GROUP - 1], dense[BUDGET + GROUP - 1], sizeof(row_t)));
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) assert(fabsf(bulk[t][j] - decode[t][j]) < 0.0001f);
    kv_rewind(&model, 0);
    qsa_enabled = false;
    attention_block_indexed(&c, &w, &indexer, &model, 0, NULL, NULL, input, input, input, TOKENS, 0, opted_out, 0);
    assert(!qsa_cache_bytes() && !memcmp(dense, opted_out, sizeof(dense)));
    kv_rewind(&model, 0);
    qsa_enabled = true;
    assert(!munmap(ws.cache, cache_bytes(model.context, model.format)));
}

enum { SPILL_TOKENS = 421 };
#define TEST_COMPACT_BYTES (MODEL_KV_HEADS * COMPACT_BLOCK)

static void check_spill_rows(struct compiled_model *model, row_t input[SPILL_TOKENS], row_t output[SPILL_TOKENS])
{
    const struct attention_c c = {.heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS, .head_width = MODEL_HEAD_WIDTH,
                                  .eps = MODEL_NORM_EPS, .options = ATTENTION_FIXED_ROPE};
    const struct attention_w w = {.q = packed_fixture(0, MODEL_Q), .k = packed_fixture(1, MODEL_KV),
                                  .v = packed_fixture(2, MODEL_KV), .o = packed_fixture(3, MODEL_WIDTH),
                                  .q_norm = SIZE_MAX, .k_norm = SIZE_MAX};
    // Cross the first boundary inside one multi-row pass, then wrap both
    // FP16 ring halves before the final four one-token decode steps.
    const unsigned counts[] = {127, 2, 127, 128, 33, 1, 1, 1, 1};
    unsigned position = 0;
    for (unsigned i = 0; i < sizeof(counts)/sizeof(*counts); ++i) {
        const unsigned n = counts[i];
        kv_grow(model, position + n);
        state_wrote(position, n);
        attention_block_indexed(&c, &w, &indexer, model, 0, NULL, NULL,
                                input + position, input + position, input + position,
                                n, position, output + position, 0);
        position += n;
    }
    assert(position == SPILL_TOKENS);
    for (unsigned t = 0; t < SPILL_TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) assert(isfinite(output[t][j]));
}

static void check_spill(const char *directory)
{
    static row_t input[2][SPILL_TOKENS], expected[2][SPILL_TOKENS], actual[SPILL_TOKENS];
    unsigned char compressed[2][TEST_COMPACT_BYTES];
    uint32_t seed = 193;
    for (unsigned k = 0; k < 2; ++k)
        for (unsigned t = 0; t < SPILL_TOKENS; ++t)
            // These columns are outside the indexer's projection support. Its
            // equal scores keep the oldest groups in the mask as the ring wraps.
            for (unsigned j = 96; j < MODEL_WIDTH; ++j) {
                seed = seed * 1664525u + 1013904223u;
                input[k][t][j] = ((int)(seed >> 24) - 128) / 64.f;
            }

    struct compiled_workspace ws = {0};
    struct compiled_model model = {.work = &ws, .format = KV_COMPACT};
    memory.total = 16 << 20;
    kv_open(&model);
    for (unsigned k = 0; k < 2; ++k) {
        check_spill_rows(&model, input[k], expected[k]);
        const struct kv_layer all = kv_layer(ws.cache, model.context, KV_COMPACT, 0);
        assert(all.ring[0] == 2 && all.ring[1] == 3);
        memcpy(compressed[k], compact_block(&all, 0, 0), TEST_COMPACT_BYTES);
        kv_rewind(&model, 0);
    }
    assert(memcmp(expected[0], expected[1], sizeof(expected[0])));
    assert(memcmp(compressed[0], compressed[1], TEST_COMPACT_BYTES));
    assert(!munmap(ws.cache, cache_bytes(model.context, model.format)));
    ws.cache = NULL;

    assert(KV_SPILL_DEFAULT_HOT == ((size_t)1 << 30));
    assert(!setenv("MODEL_KV_SPILL", directory, 1));
    kv_spill_enabled = true;
    kv_spill_hot_limit = KV_SPILL_DEFAULT_HOT;
    kv_open(&model);
    check_spill_rows(&model, input[0], actual);
    assert(!memcmp(expected[0], actual, sizeof(actual)));
    assert(kv_spill_hot_bytes(&kv_spill) == 4 * TEST_COMPACT_BYTES);
    assert(kv_spill.fd < 0 && !kv_spill.stats.read_ops && !kv_spill.stats.write_ops);
    kv_rewind(&model, 0);
    kv_spill_finish();
    assert(!munmap(ws.cache, page_bytes(COMPACT_RING)));
    ws.cache = NULL;

    kv_spill_hot_limit = page_bytes(COMPACT_RING) + 2 * TEST_COMPACT_BYTES;
    kv_open(&model);
    uint64_t read_bytes = 0, write_bytes = 0;
    for (unsigned replay = 0; replay < 3; ++replay) {
        const unsigned k = replay == 1;
        check_spill_rows(&model, input[k], actual);
        assert(!memcmp(expected[k], actual, sizeof(actual)));
        assert(kv_spill.fd >= 0 && kv_spill_hot_bytes(&kv_spill) <= 2 * TEST_COMPACT_BYTES);
        assert(kv_spill.stats.read_ops && kv_spill.stats.write_ops && kv_spill.stats.evictions);
        assert(kv_spill.stats.read_bytes == kv_spill.stats.read_ops * TEST_COMPACT_BYTES);
        assert(kv_spill.stats.write_bytes == kv_spill.stats.write_ops * TEST_COMPACT_BYTES);
        read_bytes += kv_spill.stats.read_bytes;
        write_bytes += kv_spill.stats.write_bytes;

        struct kv_spill_lease lease;
        for (unsigned group = 1; group <= 2; ++group) {
            assert(kv_spill_acquire(&kv_spill, 0, group, &lease));
            kv_spill_release(&kv_spill, &lease);
        }
        const uint64_t reads = kv_spill.stats.read_ops;
        assert(kv_spill_acquire(&kv_spill, 0, 0, &lease));
        assert(kv_spill.stats.read_ops == reads + 1);
        assert(!memcmp(lease.data, compressed[k], TEST_COMPACT_BYTES));
        kv_spill_release(&kv_spill, &lease);
        kv_rewind(&model, 0);
        assert(kv_spill.fd < 0 && !kv_spill_hot_bytes(&kv_spill));
        assert(!kv_spill.stats.read_bytes && !kv_spill.stats.write_bytes && !qsa_cache_bytes());
        assert(memory.kv == page_bytes(COMPACT_RING) + kv_spill_memory_bytes(&kv_spill));
    }
    printf("test_qsa_native: KV5 spill A/B/A bit-identical (QSA %u), %llu bytes written, %llu bytes reread, exact cold INT8 blocks and scales\n",
           (unsigned)qsa_enabled, (unsigned long long)write_bytes, (unsigned long long)read_bytes);
    kv_spill_finish();
    assert(!munmap(ws.cache, page_bytes(COMPACT_RING)));
    ws.cache = NULL;
    kv_spill_enabled = false;
    assert(!unsetenv("MODEL_KV_SPILL"));
}

static void idle(const struct phase *phase, unsigned unit) { (void)phase, (void)unit; }

// The chunk merge over (token, KV head) groups in the pool (from 16 tokens) gives the bytes of the serial loop, with
// empty chunks (zero denominator, a maximum of -inf: tokens near the start and indexed tiles), sinks on and off, and a
// block under 16 tokens (always on main).
static void check_merge(void)
{
    enum { BLOCK_TOKENS = 37, CHUNKS = 5 };
    static struct partial partials[BLOCK_TOKENS * MODEL_KV_HEADS * CHUNKS];
    static float sinks[BLOCK_TOKENS * MODEL_HEADS], serial[BLOCK_TOKENS][MODEL_Q], pooled[BLOCK_TOKENS][MODEL_Q];
    uint32_t seed = 7;
    const unsigned tokens[] = {1, 15, 16, 17, BLOCK_TOKENS};
    for (unsigned i = 0; i < sizeof(partials) / sizeof(*partials); ++i)
        for (unsigned h = 0; h < GROUP_HEADS; ++h) {
            seed = seed * 1664525u + 1013904223u;
            const bool empty = i % CHUNKS >= 1 + i / (MODEL_KV_HEADS * CHUNKS) % CHUNKS;  // later chunks empty for early tokens
            partials[i].maximum[h] = empty ? -INFINITY : ((int)(seed >> 24) - 128) / 16.f;
            partials[i].denominator[h] = empty ? 0 : 1 + (seed >> 12 & 255) / 64.f;
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) {
                seed = seed * 1664525u + 1013904223u;
                partials[i].sum[h][j] = ((int)(seed >> 24) - 128) / 32.f;
            }
        }
    for (unsigned i = 0; i < sizeof(sinks) / sizeof(*sinks); ++i) sinks[i] = ((int)(i * 37 % 41) - 20) / 8.f;
    tasks(idle, 1);
    assert(workers);
    for (unsigned l = 0; l < sizeof(tokens) / sizeof(*tokens); ++l)
        for (unsigned sink = 0; sink < 2; ++sink) {
            struct phase p = {.partials = partials, .chunks = CHUNKS, .sinks = sink ? sinks : NULL};
            const uint64_t before = atomic_load(&ticket) >> 32;
            for (unsigned t = 0; t < tokens[l]; ++t)
                for (unsigned group = 0; group < MODEL_KV_HEADS; ++group) merge_group(&p, t, group, serial[0]);
            assert((atomic_load(&ticket) >> 32) == before);
            merge_attention(&p, tokens[l], pooled[0]);
            assert(!memcmp(serial, pooled, tokens[l] * sizeof(serial[0])));
            assert((atomic_load(&ticket) >> 32) == before + (tokens[l] >= 16));  // a pool phase from 16 tokens
        }
}

int main(int argc, char **argv)
{
    assert((const void *)&operands == (const void *)weight_start);
    assert(!qsa_enabled);
    check_merge();
    qsa_enabled = true;
    for (unsigned n = 1; n <= 1048576u; n *= 2) {
        const unsigned span = qsa_attention_span(n);
        assert(span && !(span % ATTENTION_TILE) && (n - 1) / span < 8);
    }
    memory.bounded = true;
    memory.total = 1 << 20;
    float input[TOKENS][MODEL_WIDTH];
    uint32_t seed = 193;
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) {
            seed = seed * 1664525u + 1013904223u;
            input[t][j] = ((int)(seed >> 24) - 128) / 64.f;
        }
    bool expected[TOKENS][TOKENS] = {0};
    double keys[TOKENS / GROUP][DIM] = {0};
    vendor_selection(input, expected, keys);
    struct phase bulk = {0};
    qsa_prepare(&bulk, &indexer, input[0], MODEL_NORM_EPS, 0, 0, TOKENS);
    check_masks(&bulk, expected, 0, TOKENS);
    assert(bulk.qsa_mask && qsa_states[0].end == TOKENS);
    check_attention(&bulk, expected[TOKENS - 1], TOKENS - 1, TOKENS - 1);
    for (unsigned g = 0; g < TOKENS / GROUP; ++g)
        for (unsigned j = 0; j < DIM; ++j) assert(fabs(qsa_states[0].keys[g * DIM + j] - keys[g][j]) < 8e-7);

    const unsigned early = 7;  // stop during an incomplete group, before top-k can exclude anything
    struct phase prefix = {0};
    qsa_prepare(&prefix, &indexer, input[0], MODEL_NORM_EPS, 1, 0, early);
    assert(!prefix.qsa_mask && qsa_states[1].end == early && qsa_states[0].end == TOKENS);
    for (unsigned t = early; t < TOKENS; ++t) {
        struct phase step = {0};
        qsa_prepare(&step, &indexer, input[t], MODEL_NORM_EPS, 1, t, 1);
        check_masks(&step, expected, t, 1);
    }
    assert(!memcmp(qsa_states[0].keys, qsa_states[1].keys, qsa_key_bytes(&qsa_states[0])));
    assert(qsa_cache_bytes() == 4 * vm_page_size && memory.scratch >= qsa_cache_bytes());

    // Reset both states and release their charged pages, even if the outer cache never grew.
    const size_t charged = memory.scratch;
    kv_rewind(NULL, 0);
    assert(!qsa_cache_bytes() && memory.scratch == charged - 4 * vm_page_size);
    struct phase replay = {0};
    qsa_prepare(&replay, &indexer, input[0], MODEL_NORM_EPS, 1, 0, TOKENS);
    check_masks(&replay, expected, 0, TOKENS);
    kv_rewind(NULL, 0);
    assert(!qsa_cache_bytes());
    check_block(input);
    assert(argc <= 2);
    if (argc == 2) {
        check_spill(argv[1]);
        qsa_enabled = false;
        check_spill(argv[1]);
    }
    struct rusage usage;
    assert(!getrusage(RUSAGE_SELF, &usage));
    printf("test_qsa_native: vendor QSA mask, borrowed KV softmax, indexed block, tail and reset; context %u, peak RSS %ld bytes\n",
           (unsigned)MODEL_CONTEXT, usage.ru_maxrss);
}
