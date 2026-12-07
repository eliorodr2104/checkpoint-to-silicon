// Positional FP16 page selection through the real NEON mask, without a model or checkpoint.
#define TEST_DENSE_ATTENTION_PAGES
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { PAGES = 5, ROWS = PAGES * ATTENTION_TILE, POSITION = ROWS - 7 };

static void fill_keys(struct kv_layer kv, bool reversed)
{
    const float score[MODEL_KV_HEADS][PAGES] = {{8, 2, 1, -2, -1}, {2, 8, 1, -2, -1}};
    kv_t *keys = kv.keys, *values = kv.values;
    for (unsigned p = 0; p < ROWS; ++p)
        for (unsigned g = 0; g < MODEL_KV_HEADS; ++g)
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) {
                const size_t at = (size_t)p * MODEL_KV + g * MODEL_HEAD_WIDTH + j;
                keys[at] = j == 0 ? score[(g + reversed) % MODEL_KV_HEADS][p / ATTENTION_TILE] + (float)(p % 8) / 8 : 0;
                values[at] = (float)(p + 3 * g + j) / 8;
            }
}

static void run_attention(struct kv_layer kv, const uint8_t *mask, const float *query, float *out)
{
    const unsigned chunks = POSITION / attention_span(POSITION + 1) + 1;
    struct partial partials[MODEL_KV_HEADS * chunks];
    struct phase p = {.position = POSITION, .chunks = chunks, .partials = partials, .query = query, .kv = kv,
                      .kv_format = KV_FP16, .attention_pages = mask};
    for (unsigned task = 0; task < MODEL_KV_HEADS * chunks; ++task) attend_group(&p, task);
    merge_attention(&p, 1, out);
}

static void check_masked_output(struct kv_layer kv, const uint8_t *mask, const float *query)
{
    const kv_t *keys = kv.keys;
    kv_t *values = kv.values;
    float actual[MODEL_Q];
    // Poison every excluded payload, including the unwritten suffix of the last retained page.
    for (unsigned p = 0; p < ROWS; ++p)
        for (unsigned g = 0; g < MODEL_KV_HEADS; ++g)
            if (p > POSITION || !mask[(size_t)(p / ATTENTION_TILE) * MODEL_KV_HEADS + g])
                for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) values[(size_t)p * MODEL_KV + g * MODEL_HEAD_WIDTH + j] = NAN;
    run_attention(kv, mask, query, actual);
    for (unsigned h = 0; h < MODEL_HEADS; ++h) {
        const unsigned g = h / GROUP_HEADS;
        double mass = 0, expected[MODEL_HEAD_WIDTH] = {0};
        for (unsigned p = 0; p <= POSITION; ++p) {
            if (!mask[(size_t)(p / ATTENTION_TILE) * MODEL_KV_HEADS + g]) continue;
            const size_t at = (size_t)p * MODEL_KV + g * MODEL_HEAD_WIDTH;
            const double w = exp((double)query[h * MODEL_HEAD_WIDTH] * MODEL_ATTENTION_SCALE * keys[at]);
            mass += w;
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) expected[j] += w * values[at + j];
        }
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j)
            assert(fabs((double)actual[h * MODEL_HEAD_WIDTH + j] - expected[j] / mass) < 3e-5);
    }
}

int main(void)
{
    const struct attention_c plain = {.heads = MODEL_HEADS, .kv_heads = MODEL_KV_HEADS, .head_width = MODEL_HEAD_WIDTH};
    struct compiled_workspace *workspace = calloc(1, sizeof(*workspace));
    assert(workspace);
    const size_t bytes = cache_bytes(KV_POSITIONS, KV_FP16);
    workspace->cache = kv_reserve(bytes);
    struct compiled_model model = {.context = KV_POSITIONS, .format = KV_FP16, .work = workspace};
    struct kv_layer kv = kv_layer(workspace->cache, KV_POSITIONS, KV_FP16, 1);
    fill_keys(kv, false);
    float query[MODEL_Q] = {0};
    for (unsigned h = 0; h < MODEL_HEADS; ++h) query[h * MODEL_HEAD_WIDTH] = 1;
    assert(!setenv("MODEL_ATTN_TOP_PAGES", "all", 1));
    attention_pages_open(KV_FP16, true);
    const uint8_t *mask = attention_page_mask(&plain, &model, &kv, 1, 1, POSITION, query);
    assert(!mask && !attention_page_scratch.base);
    float dense[MODEL_Q], fallback[MODEL_Q];
    run_attention(kv, NULL, query, dense);
    run_attention(kv, mask, query, fallback);
    assert(!memcmp(dense, fallback, sizeof(dense)));

    assert(!setenv("MODEL_ATTN_TOP_PAGES", "1", 1) && !setenv("MODEL_ATTN_RECENT_PAGES", "2", 1) &&
           !setenv("MODEL_ATTN_MIN_TOKENS", "74", 1) && !setenv("MODEL_ATTN_PAGE_LAYER", "2", 1) &&
           !setenv("MODEL_PREFILL", "neon", 1) && !setenv("MODEL_DECODE", "cpu", 1) &&
           !setenv("MODEL_DRAFT", "0", 1) && !unsetenv("MODEL_MTP_DIR"));
    attention_pages_open(KV_FP16, true);
    assert(attention_pages.enabled);
    assert(!score_variant_selected("dense", true) && score_variant_selected("selected", true));
    assert(!attention_page_mask(&plain, &model, &kv, 1, 1, POSITION - 1, query));
    assert(!attention_page_mask(&plain, &model, &kv, 1, 2, POSITION, query));
    assert(!attention_page_mask(&plain, &model, &kv, 0, 1, POSITION, query));
    struct attention_c windowed = plain;
    windowed.window = 32;
    assert(!attention_page_mask(&windowed, &model, &kv, 1, 1, POSITION, query));
    model.format = KV_INT8;
    assert(!attention_page_mask(&plain, &model, &kv, 1, 1, POSITION, query));
    model.format = KV_FP16;
    assert(!attention_page_scratch.base);

    memory.bounded = true;
    memory.total = 1;
    assert(!attention_page_mask(&plain, &model, &kv, 1, 1, POSITION, query) && !attention_page_scratch.base);
    memory.total = 1u << 20;
    mask = attention_page_mask(&plain, &model, &kv, 1, 1, POSITION, query);
    const uint8_t expected[] = {1, 0, 0, 1, 0, 0, 1, 1, 1, 1};
    assert(mask && !memcmp(mask, expected, sizeof(expected)));
    check_masked_output(kv, mask, query);

    // Rewrite the same positions after rewind. The FP16 extrema have to come from the new keys.
    kv_valid = POSITION + 1;
    kv_rewind(&model, 0);
    assert(!kv_valid && !attention_page_scratch.used && !memory.scratch);
    fill_keys(kv, true);
    mask = attention_page_mask(&plain, &model, &kv, 1, 1, POSITION, query);
    const uint8_t reversed[] = {0, 1, 1, 0, 0, 0, 1, 1, 1, 1};
    assert(mask && !memcmp(mask, reversed, sizeof(reversed)));

    // A competing ordinary workspace may take the budget used by the optional selection.
    memory.total = memory.scratch;
    memory_charge(1);
    assert(!attention_page_scratch.used && memory.scratch == page_bytes(1));
    assert(!attention_page_mask(&plain, &model, &kv, 1, 1, POSITION, query));
    memory_uncharge(1);
    assert(!memory.scratch);
    assert(!munmap(attention_page_scratch.base, attention_page_scratch.bytes) && !munmap(workspace->cache, bytes));
    free(workspace);
    puts("test_attention_pages: GQA selection, skipped FP16 payload, exact fallback, rewind and budget release");
}
