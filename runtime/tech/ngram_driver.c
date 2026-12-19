// The generated hyper driver feeds original token IDs and one monotone position stream to this PLE injection.
#include "ngram.c"
#include <Block.h>

struct ple_state {
    uint32_t context[NGRAM_MAX_ORDER - 1];
    uint64_t first;
    unsigned end;
    float *ring;
    size_t bytes;
};
static struct ngram_table ple_table;
static struct ple_state ple_state[MODEL_PLE_LAYERS];
static float *ple_trial[MODEL_PLE_LAYERS];
static struct scratch ple_scratch;

// A single buffer is shared between all injecting layers of the accepted token.
static struct {
    dispatch_queue_t queue;
    dispatch_block_t job;
    void *data;
    size_t bytes;
    unsigned order[MODEL_PLE_LAYERS], visit, token, position, count;
    uint64_t rows[NGRAM_MAX_HEADS];
    double issued, finished;
    bool ok, decode, measure;
    struct {
        unsigned issued, used, ready, failed, discarded;
        double lead_ms, wait_ms;
    } stats;
} ple_prefetch;

static unsigned ple_layer_index(unsigned layer)
{
    unsigned at = 0;
    while (at < MODEL_PLE_LAYERS && model_ple_layers[at].layer != layer) ++at;
    return at;
}

static bool ple_prefetch_open(const unsigned *order, unsigned n)
{
    if (n != MODEL_PLE_LAYERS) return false;
    bool seen[MODEL_PLE_LAYERS] = {0};
    unsigned heads_max = 0;
    for (unsigned i = 0; i < n; ++i) {
        const unsigned at = order[i];
        if (at >= n || seen[at]) return false;
        seen[at] = true;
        const struct ngram_hash_p *hash = &model_ple_layers[at].hash;
        if (hash->order < 2 || hash->order > NGRAM_MAX_ORDER ||
            !hash->heads_per || hash->heads_per > NGRAM_MAX_HEADS / (hash->order - 1)) return false;
        const unsigned heads = (hash->order - 1) * hash->heads_per;
        if (heads > heads_max) heads_max = heads;
    }
    const size_t bytes_per_row = (size_t)MODEL_PLE_ROW_BYTES * (MODEL_PLE_FORMAT == NGRAM_PLE_BF16 ? 1 : 2);
    const size_t bytes = bytes_per_row * heads_max;
    if (!bytes || bytes > (64u << 10) || (memory.bounded && memory_room() < page_bytes(bytes))) return false;
    void *data = malloc(bytes);
    if (!data) return false;
    dispatch_queue_t queue = dispatch_queue_create("c2si.ple-prefetch",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    if (!queue) return free(data), false;
    memory_charge(bytes);
    ple_prefetch.queue = queue;
    ple_prefetch.data = data, ple_prefetch.bytes = bytes;
    memcpy(ple_prefetch.order, order, sizeof(ple_prefetch.order));
    return true;
}

static void ple_prefetch_join(void)
{
    // On the serial queue this wait can promote the job to the priority of its consumer.
    dispatch_block_wait(ple_prefetch.job, DISPATCH_TIME_FOREVER);
    Block_release(ple_prefetch.job);
    ple_prefetch.job = NULL;
}

static void ple_prefetch_end(void)
{
    if (ple_prefetch.job) {
        dispatch_block_cancel(ple_prefetch.job);
        ple_prefetch_join();
        ++ple_prefetch.stats.discarded;
    }
    ple_prefetch.decode = false;
}

static void ple_prefetch_close(void)
{
    ple_prefetch_end();
    if (!ple_prefetch.queue) return;
    dispatch_release(ple_prefetch.queue);
    free(ple_prefetch.data);
    memory_uncharge(ple_prefetch.bytes);
    memset(&ple_prefetch, 0, sizeof(ple_prefetch));
}

static void ple_prefetch_issue(unsigned visit, unsigned token, unsigned position)
{
    const unsigned pressure = atomic_load_explicit(&memory.level, memory_order_relaxed);
    if (pressure & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) return;
    const unsigned at = ple_prefetch.order[visit];
    const struct ple_state *s = &ple_state[at];
    if (position && (!s->ring || s->end != position)) return;
    const struct ngram_hash_p *hash = &model_ple_layers[at].hash;
    uint32_t context[NGRAM_MAX_ORDER - 1];
    if (!position) ngram_hash_reset(hash, context);
    else memcpy(context, s->context, sizeof(context));

    const unsigned count = (hash->order - 1) * hash->heads_per;
    ngram_hash_rows(hash, context, &token, 1, ple_prefetch.rows);
    for (unsigned i = 0; i < count; ++i) ple_prefetch.rows[i] += s->first;
    ple_prefetch.visit = visit, ple_prefetch.token = token, ple_prefetch.position = position, ple_prefetch.count = count;
    ple_prefetch.ok = false;
    dispatch_block_t work = dispatch_block_create(DISPATCH_BLOCK_INHERIT_QOS_CLASS, ^{
        ple_prefetch.ok = ngram_fetch_rows(&ple_table, ple_prefetch.rows, count, ple_prefetch.data,
                                          MODEL_PLE_FORMAT != NGRAM_PLE_BF16, true);
        ple_prefetch.finished = milliseconds();
    });
    if (!work) return;
    ple_prefetch.job = work, ple_prefetch.issued = milliseconds();
    ++ple_prefetch.stats.issued;
    dispatch_async(ple_prefetch.queue, work);
}

static void ple_prefetch_begin(unsigned token, unsigned position)
{
    if (ple_prefetch.job) ple_prefetch_end();
    ple_prefetch.decode = ple_prefetch.measure;
    if (ple_prefetch.queue) ple_prefetch_issue(0, token, position);
}

static bool ple_prefetch_take(unsigned at, unsigned token, unsigned position, const uint64_t *rows, unsigned count)
{
    if (!ple_prefetch.job) return false;
    const bool match = ple_prefetch.order[ple_prefetch.visit] == at && ple_prefetch.token == token &&
                       ple_prefetch.position == position && ple_prefetch.count == count &&
                       !memcmp(ple_prefetch.rows, rows, count * sizeof(*rows));
    if (!match) {
        dispatch_block_cancel(ple_prefetch.job);
        ple_prefetch_join();
        ++ple_prefetch.stats.discarded;
        return false;
    }
    const double demand = milliseconds();
    ple_prefetch_join();
    if (!ple_prefetch.ok) {
        ++ple_prefetch.stats.failed;
        return false;
    }
    ++ple_prefetch.stats.used;
    ple_prefetch.stats.ready += ple_prefetch.finished <= demand;
    ple_prefetch.stats.lead_ms += demand - ple_prefetch.issued;
    return true;
}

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
#if MODEL_PLE_FORMAT == NGRAM_PLE_MIXED
    for (unsigned l = 0; l < MODEL_PLE_LAYERS; ++l) {  // the width map and group block table kept by the open table
        const struct ngram_extent *e = ple_table.extents + l;
        const uint64_t rows = e->end - e->first;
        memory_charge((size_t)(rows / e->group_rows + (rows % e->group_rows != 0)) * (1 + sizeof(*e->group_block)));
    }
#endif
}

// Hash one chunk's rows (the context advances) and start reading them in the background into out: the BF16 rows packed, or
// the compact rows widened. One read is in flight (the table's buffers); ngram_wait collects it.
static void ple_chunk_issue(const struct ngram_hash_p *hash, struct ple_state *s, const unsigned *ids, unsigned n,
                            unsigned heads, uint64_t *rows, void *out)
{
    ngram_hash_rows(hash, s->context, ids, n, rows);
    for (unsigned i = 0; i < n * heads; ++i) rows[i] += s->first;
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
    ngram_fetch_async(&ple_table, rows, n * heads, out);
#else
    ngram_fetch_compact_async(&ple_table, rows, n * heads, out);
#endif
}

static void ple_inject(const struct ngram_p *p, const struct ple_w *w, unsigned layer, const unsigned *ids,
                       unsigned T, unsigned position, float *H)
{
    if (w->key == SIZE_MAX) return;
    const unsigned at = ple_layer_index(layer);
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
            s->bytes = bytes;
        }
        // Earlier positions are invalid at 0; ngram_mix overwrites each future ring slot before reading it.
        ngram_hash_reset(hash, s->context);
        s->end = 0;
    }
    check(s->ring && position == s->end, "PLE: cannot resume from an earlier position without replaying the prefix");

#if VERIFY_FORK
    if (verify_fork.active && T == 6) {
        ple_inject(p, w, layer, ids+3, 3, position, H + 3*N);
        memcpy(s->context, verify_fork.ple[at], sizeof(s->context));
        memcpy(s->ring, verify_fork.ple[at] + sizeof(s->context), s->bytes);
        s->end = position;
        T = 3;
    }
#endif
    const unsigned cap = T < NGRAM_PUBLISHED_TOKENS ? T : NGRAM_PUBLISHED_TOKENS;
    size_t per_token = heads * sizeof(uint64_t) + ((size_t)E + N + p->width) * sizeof(float);
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
    per_token += (size_t)E * sizeof(uint16_t);
#endif
    // A block of more than one chunk reads chunk i + 1 in the background while chunk i's products and mix run, into a
    // second set of the buffers the reads fill; the hashing (which advances the context) still goes chunk by chunk, in order.
    const bool pipeline = T > cap;
    size_t twin_per_token = (size_t)E * sizeof(float);
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
    twin_per_token += (size_t)E * sizeof(uint16_t);
#endif
    const size_t mix_bytes = (size_t)2 * N * sizeof(float);
    const size_t twin_bytes = pipeline ? cap * twin_per_token + 16 : 0;
    uint64_t *rows = scratch_workspace(&ple_scratch, cap * per_token + mix_bytes + twin_bytes,
                                       NGRAM_PUBLISHED_TOKENS * (per_token + twin_per_token) + mix_bytes + 16);
    float *keys = (float *)(rows + (size_t)cap * heads);
    float *values = keys + (size_t)cap * N, *embeddings = values + (size_t)cap * p->width;
    float *mix = embeddings + (size_t)cap * E;
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
    uint16_t *packed = (uint16_t *)(mix + (size_t)2 * N);
    float *twin = (float *)(((uintptr_t)(packed + (size_t)cap * E) + 15) & ~(uintptr_t)15);
    uint16_t *twin_packed = (uint16_t *)(twin + (size_t)cap * E);
#else
    float *twin = (float *)(((uintptr_t)(mix + (size_t)2 * N) + 15) & ~(uintptr_t)15);
#endif
    if (pipeline) {
        float *embedding[2] = {embeddings, twin};
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
        uint16_t *pack[2] = {packed, twin_packed};
#endif
        ple_chunk_issue(hash, s, ids, cap, heads, rows,
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
                        pack[0]);
#else
                        embedding[0]);
#endif
        unsigned buffer = 0;
        for (unsigned first = 0; first < T;) {
            const unsigned n = T - first < cap ? T - first : cap, next = first + n;
            const uint64_t read = kernel_begin();  // MODEL_PROFILE=kernels: main's wait for the table rows
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
            check(ngram_wait(&ple_table), "PLE: unreadable or unauthenticated table block");
#else
            check(ngram_wait(&ple_table), "PLE: unreadable or unauthenticated compact table block");
#endif
            if (next < T)
                ple_chunk_issue(hash, s, ids + next, T - next < cap ? T - next : cap, heads, rows,
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
                                pack[buffer ^ 1]);
#else
                                embedding[buffer ^ 1]);
#endif
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
            ngram_widen(pack[buffer], (size_t)n * E, embedding[buffer]);
#endif
            outside_end(OUT_PLE, read);
            const struct bf16_job products[] = {{bf16_rows(w->key), embedding[buffer], keys, N},
                                                {bf16_rows(w->value), embedding[buffer], values, p->width}};
            const struct kscope outer = kscope_set(K_PLE, KBITS_BF16);
            bf16_neon(2, products, E, n);
            kscope = outer;
            ngram_mix(p, vector_f32(w->norm_key), vector_f32(w->norm_query), vector_f32(w->norm_conv), vector_f32(w->conv),
                      s->ring, position + first, keys, values, n, H + (size_t)first * N, mix);
            first = next, buffer ^= 1;
        }
        s->end = position + T;
        return;
    }
    for (unsigned first = 0; first < T;) {
        const unsigned n = T - first < cap ? T - first : cap;
        ngram_hash_rows(hash, s->context, ids + first, n, rows);
        for (unsigned i = 0; i < n * heads; ++i) rows[i] += s->first;
        const bool decode = ple_prefetch.decode && T == 1;
        const double demand = decode ? milliseconds() : 0;
        const uint64_t read = kernel_begin();  // MODEL_PROFILE=kernels: main's wait for the table rows
        const bool prefetched = decode && ple_prefetch_take(at, ids[first], position, rows, heads);
#if MODEL_PLE_FORMAT == NGRAM_PLE_BF16
        if (!prefetched)
            check(ngram_fetch(&ple_table, rows, n * heads, packed), "PLE: unreadable or unauthenticated table block");
        ngram_widen(prefetched ? ple_prefetch.data : packed, (size_t)n * E, embeddings);
#else
        if (prefetched) memcpy(embeddings, ple_prefetch.data, E * sizeof(*embeddings));
        else check(ngram_fetch_compact(&ple_table, rows, n * heads, embeddings),
                   "PLE: unreadable or unauthenticated compact table block");
#endif
        outside_end(OUT_PLE, read);
        if (decode) ple_prefetch.stats.wait_ms += milliseconds() - demand;
        if (prefetched && ple_prefetch.visit + 1 < MODEL_PLE_LAYERS)
            ple_prefetch_issue(ple_prefetch.visit + 1, ids[first], position);
        const struct bf16_job products[] = {{bf16_rows(w->key), embeddings, keys, N},
                                            {bf16_rows(w->value), embeddings, values, p->width}};
        const struct kscope outer = kscope_set(K_PLE, KBITS_BF16);
        bf16_neon(2, products, E, n);
        kscope = outer;
        for (unsigned j = 0; j < n; j += ple_trial[at] ? 1 : n) {
            ngram_mix(p, vector_f32(w->norm_key), vector_f32(w->norm_query), vector_f32(w->norm_conv), vector_f32(w->conv),
                      s->ring, position + first + j, keys + j * N, values + j * p->width,
                      ple_trial[at] ? 1 : n, H + (size_t)(first + j) * N, mix);
            if (ple_trial[at])
                memcpy(ple_trial[at] + (first + j) * N, s->ring + ((position + first + j) % p->ring) * N, N * sizeof(float));
        }
        first += n;
    }
    s->end = position + T;
}
