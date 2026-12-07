/* Decode attention kernel alone: one token against N cached positions of one layer (random keys and values stored by
 * the runtime's own kv_store and kivi_fill), all its tasks and the merge on one thread, min over R runs, per KV
 * format, with the SME int8 scores (tech/sme_attention.c) and without; also checks that both give the same bits.
 * Build (a lowered model's schedule.h and forward.h in DIR):
 *   xcrun clang -O3 -mcpu=apple-m4 -fblocks -ffp-contract=off -Wno-unused-function -I DIR -Dmain=native_main \
 *     bench/attnbench.c -framework Accelerate -framework IOKit -framework CoreFoundation -o attnbench
 * Usage: attnbench N [R]   (N <= MODEL_CONTEXT) */
#include "../runtime/native.c"
#undef main

static double attention_us(struct phase *p, unsigned tasks, float *mixed, unsigned runs)
{
    double best = 1e30;
    for (unsigned r = 0; r < runs; ++r) {
        const double t = milliseconds();
        for (unsigned task = 0; task < tasks; ++task) attend_group(p, task);
        merge_attention(p, 1, mixed);
        const double us = (milliseconds() - t) * 1e3;
        best = us < best ? us : best;
    }
    return best;
}

int main(int argc, char **argv)
{
    check(argc >= 2, "usage: attnbench N [RUNS]");
    const unsigned N = (unsigned)atoi(argv[1]), runs = argc > 2 ? (unsigned)atoi(argv[2]) : 50;
    check(N > 0 && N <= MODEL_CONTEXT, "N: 1..MODEL_CONTEXT");
    kivi_from = 1024;
    float *keys = malloc((size_t)KIVI_GROUP * MODEL_KV * sizeof(float)), *values = malloc((size_t)KIVI_GROUP * MODEL_KV * sizeof(float));
    float query[MODEL_Q], mixed[2][MODEL_Q];
    srand(1);
    for (unsigned i = 0; i < MODEL_Q; ++i) query[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    const unsigned formats[] = {KV_FP16, KV_INT8, KV_KIVI, KV_COMPACT};
    for (unsigned f = 0; f < 4; ++f) {
        const unsigned format = formats[f];
        void *cache = calloc(1, kv_cache_bytes(format, N));
        check(cache != NULL, "cache allocation failed");
        memset(compact_ring, 0, sizeof(compact_ring));
        kivi_done[0] = 0;
        struct kv_layer kv = kv_layer(cache, N, format, 0);
        for (unsigned at = 0; at < N; at += KIVI_GROUP) {
            const unsigned T = N - at < KIVI_GROUP ? N - at : KIVI_GROUP;
            for (unsigned i = 0; i < T * MODEL_KV; ++i)
                keys[i] = 4 * ((float)rand() / (float)RAND_MAX - 0.5f), values[i] = (float)rand() / (float)RAND_MAX - 0.5f;
            kv_store(&kv, format, 0, at, T, keys, values);
        }
        kivi_fill(&kv, 0, N);
        kv.quantized = format == KV_COMPACT ? compact_closed(N - 1, 1) : N - 1 >= kivi_from ? kivi_done[0] : 0;
        const unsigned chunks = (N - 1) / attention_span(N) + 1, tasks = MODEL_KV_HEADS * chunks;
        struct partial *partials = malloc(tasks * sizeof(*partials));
        struct phase p = {.kv = kv, .kv_format = format, .query = query, .partials = partials, .position = N - 1, .chunks = chunks};
        double us[2];
        for (unsigned s = 0; s < 2; ++s) {
            sme_decode = s;
            us[s] = attention_us(&p, tasks, mixed[s], runs);
        }
        printf("N %u format %u: NEON %.1f us, SME scores %.1f us per layer (%.2fx), %s\n", N, format, us[0], us[1],
               us[0] / us[1], memcmp(mixed[0], mixed[1], sizeof(mixed[0])) ? "DIFFERENT" : "bit-identical");
        free(partials), free(cache);
    }
    return 0;
}
