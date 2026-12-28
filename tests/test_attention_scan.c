// The chunk scan of a block of tokens over compact KV (attention_scan): chunk order, the SME unit's kernel and a spilled
// store's waves give the bytes of the token-by-token NEON phase, over splits of a context. No checkpoint.
#ifndef TEST_SCAN_HEAD_WIDTH
#define TEST_SCAN_HEAD_WIDTH 256
#define TEST_SCAN_HEADS 16
#endif
#define TEST_QSA_CONTEXT 8192
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { POSITIONS = 5000, ROWS = 1500 };  // past 4,088 positions the chunks stop growing
static float *queries, *keys, *values, *expected;
static uint32_t seed = 7;

static float noise(void)
{
    seed = seed * 1664525u + 1013904223u;
    return (float)(seed >> 8) / 16777216.f - .5f;
}

static struct phase scan_options(const struct compiled_model *model, unsigned state, unsigned position, unsigned T)
{
    static struct scratch storage;
    const size_t at = (position + state * 131) % (ROWS - BLOCK);
    kv_grow(model, position + T);
    kivi_rewrite(state, position);
    const struct kv_layer kv = attention_store(model, state, position, T, keys + at * MODEL_KV, values + at * MODEL_KV);
    unsigned chunks = 1;
    for (unsigned t = 0; t < T; ++t) {
        const unsigned need = (position + t) / attention_span(position + t + 1) + 1;
        chunks = need > chunks ? need : chunks;
    }
    const unsigned most = (KV_POSITIONS - 1) / attention_span(KV_POSITIONS) + 1;
    struct partial *partials = scratch_workspace(&storage, (size_t)T * MODEL_KV_HEADS * chunks * sizeof(struct partial),
                                                 (size_t)BLOCK * MODEL_KV_HEADS * most * sizeof(struct partial));
    memset(partials, 0x5a, (size_t)T * MODEL_KV_HEADS * chunks * sizeof(struct partial));
    return (struct phase){.kv = kv, .kv_format = KV_COMPACT, .query = queries + at * MODEL_Q, .partials = partials,
                          .position = position, .chunks = chunks, .kv_spill_state = kv_spill_enabled ? state + 1 : 0};
}

// The same splits of the context each time: every pass of every state against `expected`, or into it.
static void check_context(bool reference, unsigned sme, unsigned positions)
{
    static float mixed[BLOCK * MODEL_Q];
    // 1,000 tokens and more after the first such pass are only stored: their attention would take most of the time.
    static const unsigned splits[] = {1, 130, 33, 64, 1, 300, 95, 1000, 32, 2, 280, 1024, 31, 1024, 47, 1, 1, 340, 128, 1, 250};
    struct compiled_workspace ws = {0};
    struct compiled_model model = {.work = &ws, .format = KV_COMPACT};
#if SME_PREFILL
    use_sme = sme;
#else
    (void)sme;
#endif
    kv_open(&model);
    float *out = expected;
    unsigned position = 0;
    for (unsigned i = 0; position < positions; ++i) {
        unsigned T = splits[i % (sizeof(splits) / sizeof(*splits))];
        T = T < BLOCK ? T : BLOCK, T = T < positions - position ? T : positions - position;
        for (unsigned state = 0; state < MODEL_KV_LAYERS; ++state, out += (size_t)T * MODEL_Q) {
            struct phase options = scan_options(&model, state, position, T);
            if (T >= 1000 && position > 1000) continue;
            if (reference) {
                struct phase *p = next_phase();
                *p = options, p->task = attend_group, p->first[0] = T * MODEL_KV_HEADS * options.chunks;
                run_pool(p);
            } else
                attention_scan(&options, T, false);
            merge_attention(&options, T, reference ? out : mixed);
            if (!reference && memcmp(mixed, out, (size_t)T * MODEL_Q * sizeof(float))) {
                size_t j = 0;
                while (!memcmp(mixed + j, out + j, sizeof(float))) ++j;
                fprintf(stderr, "sme %u, state %u, %u tokens at %u: row %zu channel %zu is %a, not %a\n", sme, state, T, position,
                        j / MODEL_Q, j % MODEL_Q, mixed[j], out[j]);
                abort();
            }
        }
        position += T;
    }
    if (kv_spill_enabled) {
        const struct kv_spill_stats stats = kv_spill_snapshot(&kv_spill);
        assert(kv_spill.spilled && stats.evictions && stats.read_ops);
        kv_spill_finish();
        assert(!munmap(ws.cache, page_bytes(COMPACT_RING)));
    } else
        assert(!munmap(ws.cache, cache_bytes(model.context, model.format)));
    kv_valid = kv_released = 0;
    memset(compact_ring, 0, sizeof(compact_ring));
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    char directory[PATH_MAX];
    const int written = snprintf(directory, sizeof(directory), "%s/attention-scan-XXXXXX", argv[1]);
    assert(written > 0 && (size_t)written < sizeof(directory) && mkdtemp(directory));
    assert(!setenv("MODEL_KV_SPILL", directory, 1));
    int sme = 0;
    size_t size = sizeof(sme);
    sme = !sysctlbyname("hw.optional.arm.FEAT_SME2", &sme, &size, NULL, 0) && sme;
    queries = malloc((size_t)ROWS * MODEL_Q * sizeof(float)), keys = malloc((size_t)ROWS * MODEL_KV * sizeof(float));
    values = malloc((size_t)ROWS * MODEL_KV * sizeof(float));
    expected = malloc((size_t)POSITIONS * MODEL_KV_LAYERS * MODEL_Q * sizeof(float));
    assert(queries && keys && values && expected);
    for (unsigned t = 0; t < ROWS; ++t) {
        // Flat rows, peaked ones, one with weights far below expf's range, one of zeros.
        const float gain = t % 97 == 5 ? 0 : t % 89 == 3 ? 300 : t % 7 ? 2 : 16;
        for (unsigned j = 0; j < MODEL_Q; ++j) queries[(size_t)t * MODEL_Q + j] = gain * noise();
        for (unsigned j = 0; j < MODEL_KV; ++j)
            keys[(size_t)t * MODEL_KV + j] = 4 * noise(), values[(size_t)t * MODEL_KV + j] = t % 61 ? noise() : 0;
    }
    check_context(true, false, POSITIONS);
    for (unsigned pass = 0; pass <= (unsigned)sme; ++pass) {
        // All in RAM; one state's groups (40) at a time; waves of 10; waves of 6, too short for one token, which leases;
        // not even one chunk, so all lease (slow: the first seven splits).
        const unsigned slots[] = {0, 48, 20, 12, 3};
        for (unsigned i = 0; i < sizeof(slots) / sizeof(*slots); ++i) {
            struct kv_spill layout;
            assert(kv_spill_layout(&layout, 1, 1, KV_SPILL_COMPACT_BLOCK_BYTES, SIZE_MAX));
            kv_spill_enabled = slots[i];
            kv_spill_hot_limit = page_bytes(COMPACT_RING) + page_bytes(RING_BYTES) + slots[i] * layout.stride;
            check_context(false, pass, slots[i] == 3 ? 624 : POSITIONS);
        }
    }
#if SME_PREFILL && SCAN_SME
    if (sme) {  // the kernel's workspace is optional
        scratch_release(&scan_scratch);
        const size_t used = memory.fixed + memory.scratch + memory.kv, bytes = page_bytes((workers + 1) * sizeof(struct scan_work));
        struct phase p = {.kv_format = KV_COMPACT};
        memory.bounded = true, memory.total = used + bytes - 1;
        assert(!sme_scan(&p, 1, BLOCK) && !p.task && !scan_scratch.used);
        ++memory.total;
        assert(sme_scan(&p, 1, BLOCK) && p.task == scan_unit && scan_scratch.used);
        // Optional scan scratch must be reclaimable when a later mandatory allocation shrinks room.
        memory.total = used + bytes - 1;
        memory_fit();
        assert(!scan_scratch.used);
        memory.bounded = false;
    }
#endif
    free(queries), free(keys), free(values), free(expected);
    assert(!rmdir(directory));
    printf("test_attention_scan: %u heads of %u over %u positions, NEON%s, resident and spilled: byte for byte the serial phase\n",
           MODEL_HEADS, MODEL_HEAD_WIDTH, POSITIONS, sme ? " and SME" : "");
    return 0;
}
