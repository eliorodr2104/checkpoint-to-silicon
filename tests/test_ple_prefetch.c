// Exercise the real driver's pipeline using two authenticated compact table extents.
#define TEST_DENSE_ATTENTION_PAGES
#define TEST_PLE_PREFETCH
#define main unused_model_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { W = 16, E = 128, T = 12 };
_Static_assert(W % 16 == 0, "the native PLE dot product requires a multiple of 16");
struct fixture_weights {
    uint16_t key[W][E], value[W][E];
    float key_norm[W], query_norm[W], conv_norm[W], conv[2 * W];
};
static const struct fixture_weights operands __attribute__((used, section("__MODEL,__weights"))) = {
#define ROW(i) [i] = {[i] = 0x3f80, [127 - i] = 0xbe80}
    .key = {ROW(0), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7)},
    .value = {ROW(7), ROW(6), ROW(5), ROW(4), ROW(3), ROW(2), ROW(1), ROW(0)},
#undef ROW
    .key_norm = {[0 ... W - 1] = 1}, .query_norm = {[0 ... W - 1] = 1}, .conv_norm = {[0 ... W - 1] = 1},
    .conv = {[0 ... W - 1] = 0.125f, [W ... 2 * W - 1] = 0.25f},
};
#define OFFSET(field) offsetof(struct fixture_weights, field)
static const struct ple_w weights = {OFFSET(key), OFFSET(value), OFFSET(key_norm), OFFSET(query_norm), OFFSET(conv_norm), OFFSET(conv)};
#undef OFFSET
static const struct ngram_p shape = {1, W, 2, 1, 2, 1e-6f};

// A mixed layer is a width-map block followed by one INT4 group holding every row.
#if MODEL_PLE_FORMAT == NGRAM_PLE_MIXED
#define ROW_FORMAT NGRAM_PLE_INT4
#define FIRST_DATA_BLOCK 1
#else
#define ROW_FORMAT MODEL_PLE_FORMAT
#define FIRST_DATA_BLOCK 0
#endif

static void fixture_table(const char *path, int fd)
{
    const unsigned record = ngram_record_bytes(ROW_FORMAT, MODEL_PLE_ROW_BYTES);
    const unsigned slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / record;
    unsigned char block[NGRAM_FILE_BLOCK], digest[NGRAM_DIGEST_BYTES], index[MODEL_PLE_PAYLOAD_BYTES / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES];
    struct ngram_part parts[MODEL_PLE_LAYERS];
    for (unsigned l = 0; l < MODEL_PLE_LAYERS; ++l) {
        const struct ple_layer_desc *d = &model_ple_layers[l];
        parts[l] = (struct ngram_part){path, (off_t)d->offset, d->rows};
        ple_state[l].first = l ? ple_state[l - 1].first + model_ple_layers[l - 1].rows : 0;
#if MODEL_PLE_FORMAT == NGRAM_PLE_MIXED
        memset(block, 0, sizeof(block));
        memcpy(block, "PLMX", 4);
        block[4] = (unsigned char)d->rows, block[5] = (unsigned char)(d->rows >> 8), block[8] = 1, block[NGRAM_MIXED_HEADER_BYTES] = NGRAM_PLE_INT4;
        ngram_compact_block_tag(NGRAM_PLE_MIXED, E, block + sizeof(block) - NGRAM_COMPACT_TAG_BYTES);
        assert(pwrite(fd, block, sizeof(block), (off_t)d->offset) == (ssize_t)sizeof(block));
        CC_SHA256(block, sizeof(block), index + d->offset / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES);
#endif
        for (unsigned row = 0; row < d->rows; row += slots) {
            memset(block, 0, sizeof(block));
            for (unsigned j = 0; j < slots && row + j < d->rows; ++j) {
                uint16_t source[E];
                for (unsigned c = 0; c < E; ++c) {
                    const float x = ((int)((row + j + c * (l + 1)) % 15) - 7) * .125f;
                    uint32_t bits;
                    memcpy(&bits, &x, sizeof(bits));
                    source[c] = (uint16_t)(bits >> 16);
                }
                assert(ngram_pack_row(source, ROW_FORMAT, E, block + j * record));
            }
            ngram_compact_block_tag(ROW_FORMAT, E, block + sizeof(block) - NGRAM_COMPACT_TAG_BYTES);
            const off_t off = (off_t)(d->offset + (FIRST_DATA_BLOCK + row / slots) * NGRAM_FILE_BLOCK);
            assert(pwrite(fd, block, sizeof(block), off) == (ssize_t)sizeof(block));
            CC_SHA256(block, sizeof(block), index + off / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES);
        }
    }
    assert(pwrite(fd, index, sizeof(index), MODEL_PLE_PAYLOAD_BYTES) == (ssize_t)sizeof(index));
    CC_SHA256(index, sizeof(index), digest);
    assert(ngram_open_published_format(&ple_table, parts, MODEL_PLE_LAYERS, MODEL_PLE_ROW_BYTES, NGRAM_PUBLISHED_ROUND,
                                       MODEL_PLE_PAYLOAD_BYTES, digest, MODEL_PLE_FORMAT));
}

static void step_ple(const unsigned id, unsigned pos, float *H)
{
    const struct timespec compute = {.tv_nsec = 500000};
    ple_prefetch_begin(id, pos);
    nanosleep(&compute, NULL);  // Stand in for work before the first injecting layer.
    ple_inject(&shape, &weights, 1, &id, 1, pos, H);
    nanosleep(&compute, NULL);
    ple_inject(&shape, &weights, 0, &id, 1, pos, H);
    ple_prefetch_end();
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    char path[PATH_MAX];
    assert(snprintf(path, sizeof(path), "%s/ple-prefetch.XXXXXX", argv[1]) < (int)sizeof(path));
    const int fd = mkstemp(path);
    assert(fd >= 0);
    fixture_table(path, fd);
    assert(!unlink(path));
    ple_prefetch.measure = true;
    const unsigned ids[T] = {23, 249, 15, 0, 239, 213, 121, 21, 21, 37, 17, 81};
    float off[T][W], on[T][W];
    for (unsigned pos = 0; pos < T; ++pos) {
        for (unsigned i = 0; i < W; ++i) off[pos][i] = on[pos][i] = (i + pos) * .125f;
        step_ple(ids[pos], pos, off[pos]);
    }
    const typeof(ple_table.stats) original = ple_table.stats;
    const double demand_ms = ple_prefetch.stats.wait_ms;
    memset(&ple_table.stats, 0, sizeof(ple_table.stats));
    memset(&ple_prefetch.stats, 0, sizeof(ple_prefetch.stats));
    const unsigned order[] = {1, 0}, duplicate[] = {1, 1};
    assert(!ple_prefetch_open(duplicate, 2));
    assert(!ple_prefetch_open(order, 1));
    memory.bounded = true;
    memory.total = page_bytes(MODEL_PLE_ROW_BYTES * 2) - 1;
    assert(!ple_prefetch_open(order, 2));
    memory.total = 8u << 20;
    assert(ple_prefetch_open(order, 2));
    assert(memory.scratch == page_bytes(ple_prefetch.bytes));
    for (unsigned pos = 0; pos < T; ++pos) step_ple(ids[pos], pos, on[pos]);
    if (memcmp(off, on, sizeof(off)))
        for (unsigned i = 0; i < T; ++i)
            for (unsigned j = 0; j < W; ++j)
                if (off[i][j] != on[i][j])
                    fprintf(stderr, "mismatch at %u,%u: %g != %g\n", i, j, off[i][j], on[i][j]);
    assert(!memcmp(off, on, sizeof(off)));
    bool changed_value = false;
    for (unsigned pos = 0; pos < T; ++pos)
        for (unsigned i = 0; i < W; ++i) changed_value |= on[pos][i] != (i + pos) * .125f;
    assert(changed_value);
    assert(original.rows == ple_table.stats.rows && original.reads == ple_table.stats.reads &&
           original.bytes == ple_table.stats.bytes);
    assert(ple_prefetch.stats.issued == 2 * T && ple_prefetch.stats.used == 2 * T &&
           !ple_prefetch.stats.failed && !ple_prefetch.stats.discarded);
    printf("compact PLE: %u decode tokens x 2 visits, %llu bytes & %llu reads (same OFF/ON); %u/%u ready, "
           "lead %.3f ms, exposed %.3f->%.3f ms; buffer %zu bytes (%zu budgeted)\n",
           T, (unsigned long long)original.bytes, (unsigned long long)original.reads, ple_prefetch.stats.ready,
           ple_prefetch.stats.used, ple_prefetch.stats.lead_ms, demand_ms, ple_prefetch.stats.wait_ms,
           ple_prefetch.bytes, page_bytes(ple_prefetch.bytes));

    // Prefill blocks of several chunks: chunk i + 1 is read while chunk i's products and mix run. The rows read, the embeddings,
    // the carry and the layer's state (hash context, convolution ring) are those of one call per chunk (a single chunk reads with
    // main waiting), across a block of 35 tokens (16 + 16 + 3, repeated and EOS ids), the next 19 at position 35, and a block that
    // is one chunk exactly.
    {
        enum { BLOCKS = 3, MOST = 35 };
        static const unsigned lengths[BLOCKS] = {MOST, 19, 16}, starts[BLOCKS] = {0, MOST, 0};
        unsigned long long reads[2] = {0, 0}, rows[2] = {0, 0};
        static float chunked[2][BLOCKS][MOST][W];
        static unsigned char rings[2][BLOCKS][1 << 14];
        static uint32_t contexts[2][BLOCKS][NGRAM_MAX_ORDER - 1];
        unsigned prefill[MOST];
        for (unsigned i = 0; i < MOST; ++i) prefill[i] = i % 11 == 7 ? 0 : (i * 37 + 11) % 250 + (i % 5 == 0 ? 0 : i % 3);
        for (unsigned pipelined = 0; pipelined < 2; ++pipelined) {
            const typeof(ple_table.stats) before = ple_table.stats;
            for (unsigned b = 0; b < BLOCKS; ++b) {
                for (unsigned t = 0; t < lengths[b]; ++t)
                    for (unsigned i = 0; i < W; ++i) chunked[pipelined][b][t][i] = (i + t) * .125f;
                const unsigned step = pipelined ? lengths[b] : NGRAM_PUBLISHED_TOKENS;  // one call, or one per chunk
                for (unsigned first = 0; first < lengths[b]; first += step) {
                    const unsigned n = lengths[b] - first < step ? lengths[b] - first : step;
                    for (unsigned layer = 0; layer < 2; ++layer)  // both layers, as one injecting visit after another
                        ple_inject(&shape, &weights, layer, prefill + first, n, starts[b] + first, chunked[pipelined][b][first]);
                }
                const struct ple_state *state = ple_state + ple_layer_index(0);
                assert(state->bytes <= sizeof(rings[0][0]));
                memcpy(rings[pipelined][b], state->ring, state->bytes);
                memcpy(contexts[pipelined][b], state->context, sizeof(state->context));
            }
            reads[pipelined] = ple_table.stats.reads - before.reads, rows[pipelined] = ple_table.stats.rows - before.rows;
        }
        assert(!memcmp(chunked[0], chunked[1], sizeof(chunked[0])) && !memcmp(rings[0], rings[1], sizeof(rings[0])) &&
               !memcmp(contexts[0], contexts[1], sizeof(contexts[0])) && reads[0] == reads[1] && rows[0] == rows[1] && rows[1]);
    }

    // Wrong preview identity must fall back to the causal demand lookup and avoid chaining.
    float expected[W] = {0}, actual[W] = {0};
    ple_inject(&shape, &weights, 1, ids, 1, 0, expected);
    ple_inject(&shape, &weights, 0, ids, 1, 0, expected);
    ple_prefetch_begin(ids[1], 0);
    ple_inject(&shape, &weights, 1, ids, 1, 0, actual);
    ple_inject(&shape, &weights, 0, ids, 1, 0, actual);
    ple_prefetch_end();
    assert(ple_prefetch.stats.discarded == 1 && !memcmp(expected, actual, sizeof(actual)));
    atomic_store_explicit(&memory.level, DISPATCH_MEMORYPRESSURE_WARN, memory_order_relaxed);
    ple_prefetch_begin(ids[1], 1);
    assert(!ple_prefetch.job);
    ple_prefetch_end();
    atomic_store_explicit(&memory.level, 0, memory_order_relaxed);

    // Flip a byte after admission. The worker must fail the same authenticated read as demand.
    const unsigned char changed = 0xff;  // First byte of this block is a finite FP16 scale.
    assert(pwrite(fd, &changed, 1, model_ple_layers[1].offset + FIRST_DATA_BLOCK * NGRAM_FILE_BLOCK) == 1);
    ple_prefetch_begin(0, 0);  // EOS reset with token 0 hashes to the first block.
    assert(!ple_prefetch_take(1, 0, 0, ple_prefetch.rows, ple_prefetch.count) && ple_prefetch.stats.failed == 1);
    float rejected[2 * 8 * E];  // the background read the pipeline starts refuses the same block
    ngram_fetch_compact_async(&ple_table, ple_prefetch.rows, ple_prefetch.count, rejected);
    assert(!ngram_wait(&ple_table));
    ple_prefetch_close();
    ngram_close(&ple_table);
    assert(!close(fd));
    puts("compact PLE: parity across EOS/reset, budget and pressure fallback, wrong-ID demand fallback, corrupted-block rejection");
}
