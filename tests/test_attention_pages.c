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

static void run_attention(struct kv_layer kv, const uint8_t *mask, const float *query, unsigned position, float *out)
{
    const unsigned chunks = position / attention_span(position + 1) + 1;
    struct partial partials[MODEL_KV_HEADS * chunks];
    struct phase p = {.position = position, .chunks = chunks, .partials = partials, .query = query, .kv = kv,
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
    run_attention(kv, mask, query, POSITION, actual);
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

static struct {
    uintptr_t plane[2];
    unsigned seen[2][ROWS][MODEL_KV_HEADS];
} hint_trace;

static void check_hint_address(const void *p)
{
    const uintptr_t address = (uintptr_t)p;
    const unsigned plane = address >= hint_trace.plane[1] ? 1 : 0;
    assert(address >= hint_trace.plane[plane]);
    const size_t index = (address - hint_trace.plane[plane]) / sizeof(kv_t);
    const size_t row = index / MODEL_KV, group = index % MODEL_KV / MODEL_HEAD_WIDTH;
    assert(row < POSITION + 1);
    assert(row / ATTENTION_TILE == group);  // the fixture selects optional page 0 for head 0 and page 1 for head 1
    assert(index % MODEL_HEAD_WIDTH % (128 / sizeof(kv_t)) == 0);
    ++hint_trace.seen[plane][row][group];
}

static void check_previous_prefetch(struct compiled_model *model, const struct attention_c *plain, struct kv_layer *kv, const float *query)
{
    const uint8_t *without = attention_page_mask(plain, model, kv, 1, 1, POSITION, query);
    assert(without && !attention_page_prefetch.enabled);
    uint8_t saved[PAGES * MODEL_KV_HEADS];
    memcpy(saved, without, sizeof(saved));
    float baseline[MODEL_Q], candidate[MODEL_Q];
    run_attention(*kv, without, query, POSITION, baseline);

    assert(!setenv("MODEL_ATTN_PREFETCH", "1", 1));
    attention_pages_open(KV_FP16, true);
    const uint8_t *with = attention_page_mask(plain, model, kv, 1, 1, POSITION, query);
    assert(with && !memcmp(with, saved, sizeof(saved)));
    kv_valid = POSITION + 1;
    const unsigned next = POSITION + 1;
    attention_prefetch_arm(model, 1, 1, next);  // after the selected layer would be too late
    attention_prefetch_arm(model, 0, 2, next);
    attention_prefetch_arm(model, 0, 1, next + 1);
    assert(!attention_page_prefetch.pending);
    attention_prefetch_arm(model, 0, 1, next);
    assert(attention_page_prefetch.pending == model);
    hint_trace.plane[0] = (uintptr_t)kv->keys, hint_trace.plane[1] = (uintptr_t)kv->values;
    attention_prefetch_pending(check_hint_address);
    const unsigned lines = (MODEL_HEAD_WIDTH * sizeof(kv_t) + 127) / 128;
    for (unsigned plane = 0; plane < 2; ++plane)
        for (unsigned row = 0; row < ROWS; ++row)
            for (unsigned g = 0; g < MODEL_KV_HEADS; ++g)
                assert(hint_trace.seen[plane][row][g] == (row / ATTENTION_TILE == g ? lines : 0));
    assert(attention_page_prefetch.calls == 1 && attention_page_prefetch.pages == 2 &&
           attention_page_prefetch.hints == 4 * ATTENTION_TILE * lines);
    run_attention(*kv, with, query, POSITION, candidate);
    assert(!memcmp(baseline, candidate, sizeof(baseline)));

    attention_prefetch_arm(model, 0, 1, next);
    assert(attention_page_prefetch.pending == model);
    kv_rewind(model, 0);
    attention_prefetch_pending(check_hint_address);
    assert(!attention_page_prefetch.pending && attention_page_prefetch.calls == 1 && !attention_page_scratch.used);
}

enum { HIERARCHY_PAGES = 3 * ATTENTION_SUPERPAGE_PAGES + 7, HIERARCHY_POSITION = HIERARCHY_PAGES * ATTENTION_TILE - 7 };

static void fill_hierarchy_keys(struct kv_layer kv, unsigned preferred, bool random)
{
    uint32_t seed = 8721;
    kv_t *keys = kv.keys, *values = kv.values;
    for (unsigned row = 0; row <= HIERARCHY_POSITION; ++row) {
        const unsigned super = row / (ATTENTION_TILE * ATTENTION_SUPERPAGE_PAGES);
        for (unsigned g = 0; g < MODEL_KV_HEADS; ++g)
            for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) {
                seed = seed * 1664525u + 1013904223u;
                const size_t at = (size_t)row * MODEL_KV + g * MODEL_HEAD_WIDTH + j;
                keys[at] = random ? (float)((int)(seed >> 24) - 128) / 64
                                  : j ? 0.f : (g ? -1.f : 1.f) * (super == preferred ? 8.f : 1.f);
                values[at] = (float)((row + j + 3 * g) % 97) / 16;
            }
    }
}

static void check_hierarchy(struct compiled_model *model, const struct attention_c *plain, struct kv_layer *kv, float *query)
{
    assert(!setenv("MODEL_ATTN_PREFETCH", "0", 1) && !setenv("MODEL_ATTN_HIERARCHY", "0", 1));
    attention_pages_open(KV_FP16, true);
    for (unsigned h = 0; h < MODEL_HEADS; ++h) query[h * MODEL_HEAD_WIDTH] = h < GROUP_HEADS ? 1.f : -1.f;
    fill_hierarchy_keys(*kv, 0, false);
    const uint8_t *mask = attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query);
    uint8_t flat[HIERARCHY_PAGES * MODEL_KV_HEADS];
    assert(mask && !attention_superpage_scratch.base);
    memcpy(flat, mask, sizeof(flat));
    float baseline[MODEL_Q], candidate[MODEL_Q];
    run_attention(*kv, mask, query, HIERARCHY_POSITION, baseline);

    assert(!setenv("MODEL_ATTN_HIERARCHY", "1", 1));
    attention_pages_open(KV_FP16, true);
    assert(attention_hierarchy.enabled);
    const size_t headroom = memory.total;
    memory.total = memory.scratch;
    mask = attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query);
    assert(mask && !memcmp(flat, mask, sizeof(flat)) && !attention_superpage_scratch.base && attention_hierarchy.flat_fallbacks == 1);
    memory.total = headroom;
    mask = attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query);
    assert(mask && !memcmp(flat, mask, sizeof(flat)) && attention_superpage_scratch.used);
    assert(attention_hierarchy.leaves_pruned == 2 * ATTENTION_SUPERPAGE_PAGES * MODEL_KV_HEADS);
    run_attention(*kv, mask, query, HIERARCHY_POSITION, candidate);
    assert(!memcmp(baseline, candidate, sizeof(baseline)));

    // Keep the original shortlist when another workspace reclaims the optional parent summaries.
    memory.total = memory.scratch;
    memory_charge(1);
    assert(!attention_superpage_scratch.used && attention_page_scratch.used);
    memory_uncharge(1);
    memory.total = headroom;

    kv_valid = HIERARCHY_POSITION + 1;
    kv_rewind(model, 0);
    assert(!attention_page_scratch.used && !attention_superpage_scratch.used);
    fill_hierarchy_keys(*kv, 1, false);
    mask = attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query);
    assert(mask && !mask[0] && mask[ATTENTION_SUPERPAGE_PAGES * MODEL_KV_HEADS]);

    // A nonfinite leaf in a normally pruned superpage must still cause the original dense fallback.
    kv_valid = HIERARCHY_POSITION + 1;
    kv_rewind(model, 0);
    fill_hierarchy_keys(*kv, 0, false);
    kv_t *keys = kv->keys;
    for (unsigned row = 512; row < 512 + ATTENTION_TILE; ++row) keys[(size_t)row * MODEL_KV] = -INFINITY;
    assert(!attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query));
    attention_hierarchy.enabled = false;
    assert(!attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query));

    // Exercise heap replacement, ties, different query heads and the partial superpage.
    kv_valid = HIERARCHY_POSITION + 1;
    kv_rewind(model, 0);
    fill_hierarchy_keys(*kv, 0, true);
    const unsigned limits[] = {1, 3, 32, 33, HIERARCHY_PAGES - 3};
    for (unsigned i = 0; i < sizeof(limits) / sizeof(*limits); ++i) {
        for (unsigned j = 0; j < MODEL_Q; ++j) query[j] = i == 0 ? 0.f : (float)((int)(17 * j % 23) - 11) / 16;
        attention_pages.top = limits[i];
        attention_hierarchy.enabled = false;
        mask = attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query);
        assert(mask);
        memcpy(flat, mask, sizeof(flat));
        if (!i) assert(flat[0] && flat[1] && !flat[2]);
        attention_hierarchy.enabled = true;
        mask = attention_page_mask(plain, model, kv, 1, 1, HIERARCHY_POSITION, query);
        assert(mask && !memcmp(flat, mask, sizeof(flat)));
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
    run_attention(kv, NULL, query, POSITION, dense);
    run_attention(kv, mask, query, POSITION, fallback);
    assert(!memcmp(dense, fallback, sizeof(dense)));

    assert(!setenv("MODEL_ATTN_TOP_PAGES", "1", 1) && !setenv("MODEL_ATTN_RECENT_PAGES", "2", 1) &&
           !setenv("MODEL_ATTN_MIN_TOKENS", "74", 1) && !setenv("MODEL_ATTN_PAGE_LAYER", "2", 1) &&
           !setenv("MODEL_PREFILL", "neon", 1) && !setenv("MODEL_DECODE", "cpu", 1) &&
           !setenv("MODEL_DRAFT", "0", 1) && !setenv("MODEL_ATTN_PREFETCH", "0", 1) && !unsetenv("MODEL_MTP_DIR"));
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
    memory.total = 1u << 20;
    fill_keys(kv, false);
    check_previous_prefetch(&model, &plain, &kv, query);
    check_hierarchy(&model, &plain, &kv, query);
    assert(!munmap(attention_superpage_scratch.base, attention_superpage_scratch.bytes));
    assert(!munmap(attention_page_scratch.base, attention_page_scratch.bytes) && !munmap(workspace->cache, bytes));
    free(workspace);
    puts("test_attention_pages: GQA selection, causal hints, and exact superpage pruning with rewind and budget fallback");
}
