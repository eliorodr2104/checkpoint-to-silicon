// The generated hyper driver feeds original token IDs and one monotone position stream to this PLE injection.
#include "ngram.c"

struct ple_state {
    uint32_t context[NGRAM_MAX_ORDER - 1];
    uint64_t first;
    unsigned end;
    float *ring;
};
static struct ngram_table ple_table;
static struct ple_state ple_state[MODEL_PLE_LAYERS];
static struct scratch ple_scratch;

static void ple_open(void)
{
    char path[PATH_MAX + sizeof(".ple")];
    uint32_t capacity = PATH_MAX;
    check(_NSGetExecutablePath(path, &capacity) == 0, "PLE: cannot find executable path");
    strcat(path, ".ple");
    struct ngram_part parts[MODEL_PLE_LAYERS];
    for (unsigned l = 0; l < MODEL_PLE_LAYERS; ++l) {
        const struct ple_layer_desc *d = model_ple_layers + l;
        parts[l] = (struct ngram_part){path, (off_t)d->offset, d->rows};
        ple_state[l].first = l ? ple_state[l - 1].first + model_ple_layers[l - 1].rows : 0;
    }
    const size_t index = ngram_index_bytes(MODEL_PLE_PAYLOAD_BYTES);
    memory_charge(index);
    memory_charge(sizeof(struct ngram_extent) * MODEL_PLE_LAYERS);
    memory_charge((size_t)NGRAM_PUBLISHED_ROUND * NGRAM_FILE_BLOCK);
    memory_charge(NGRAM_PUBLISHED_ROUND * sizeof(*ple_table.entries));
    memory_charge(NGRAM_PUBLISHED_ROUND * sizeof(*ple_table.reads));
    memory_charge(NGRAM_PUBLISHED_ROUND * sizeof(*ple_table.got));
    unsigned char digest[NGRAM_DIGEST_BYTES];
    if (!ngram_decode_digest(MODEL_PLE_INDEX_SHA256, digest) ||
        !ngram_open_published_format(&ple_table, parts, MODEL_PLE_LAYERS, MODEL_PLE_ROW_BYTES, NGRAM_PUBLISHED_ROUND,
                                     MODEL_PLE_PAYLOAD_BYTES, digest, MODEL_PLE_FORMAT)) {
        fprintf(stderr, "PLE: missing, truncated or unauthenticated sidecar %s\n", path);
        exit(EXIT_FAILURE);
    }
}

static void ple_inject(const struct ngram_p *p, const struct ple_w *w, unsigned layer, const unsigned *ids,
                       unsigned T, unsigned position, float *H)
{
    if (w->key == SIZE_MAX) return;
    unsigned at = 0;
    while (at < MODEL_PLE_LAYERS && model_ple_layers[at].layer != layer) ++at;
    check(at < MODEL_PLE_LAYERS, "PLE: injecting layer is missing from the sidecar");
    struct ple_state *s = ple_state + at;
    const struct ngram_hash_p *hash = &model_ple_layers[at].hash;
    const unsigned heads = (hash->order - 1) * hash->heads_per;
    const unsigned N = p->streams * p->width, E = heads * (MODEL_PLE_ROW_BYTES / sizeof(uint16_t));
    if (!position) {
        if (!s->ring) {
            const size_t bytes = (size_t)p->ring * N * sizeof(float);
            memory_charge(bytes);
            s->ring = kv_reserve(bytes);
        }
        // Earlier positions are invalid at 0; ngram_mix overwrites each future ring slot before reading it.
        ngram_hash_reset(hash, s->context);
        s->end = 0;
    }
    check(s->ring && position == s->end, "PLE: cannot resume from an earlier position without replaying the prefix");

    const unsigned cap = T < NGRAM_PUBLISHED_TOKENS ? T : NGRAM_PUBLISHED_TOKENS;
    size_t per_token = heads * sizeof(uint64_t) + ((size_t)E + N + p->width) * sizeof(float);
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
    per_token += (size_t)E * sizeof(uint16_t);
#endif
    const size_t mix_bytes = (size_t)2 * N * sizeof(float);
    uint64_t *rows = scratch_workspace(&ple_scratch, cap * per_token + mix_bytes, NGRAM_PUBLISHED_TOKENS * per_token + mix_bytes);
    float *keys = (float *)(rows + (size_t)cap * heads);
    float *values = keys + (size_t)cap * N, *embeddings = values + (size_t)cap * p->width;
    float *mix = embeddings + (size_t)cap * E;
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
    uint16_t *packed = (uint16_t *)(mix + (size_t)2 * N);
#endif
    for (unsigned first = 0; first < T;) {
        const unsigned n = T - first < cap ? T - first : cap;
        ngram_hash_rows(hash, s->context, ids + first, n, rows);
        for (unsigned i = 0; i < n * heads; ++i) rows[i] += s->first;
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
        check(ngram_fetch(&ple_table, rows, n * heads, packed), "PLE: unreadable or unauthenticated table block");
        ngram_widen(packed, (size_t)n * E, embeddings);
#else
        check(ngram_fetch_compact(&ple_table, rows, n * heads, embeddings), "PLE: unreadable or unauthenticated compact table block");
#endif
        const struct bf16_job products[] = {{bf16_rows(w->key), embeddings, keys, N},
                                            {bf16_rows(w->value), embeddings, values, p->width}};
        bf16_neon(2, products, E, n);
        ngram_mix(p, vector_f32(w->norm_key), vector_f32(w->norm_query), vector_f32(w->norm_conv), vector_f32(w->conv),
                  s->ring, position + first, keys, values, n, H + (size_t)first * N, mix);
        first += n;
    }
    s->end = position + T;
}
