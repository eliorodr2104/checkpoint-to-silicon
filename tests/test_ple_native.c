// Link the real PLE controller and emitted weights against the C reference result.
#define TEST_DENSE_ATTENTION_PAGES
#define main unused_model_main
#include "../runtime/native.c"
#undef main
#include <assert.h>

int main(int argc, char **argv)
{
    enum { T = 37, W = MODEL_WIDTH, STREAMS = 4, N = STREAMS * W };
    assert(argc == 2);
    FILE *f = fopen(argv[1], "rb");
    unsigned ids[T];
    float initial[T][N], expected[T][N], batch[T][N], decode[T][N], split[T][N];
    assert(f && fread(ids, sizeof(ids), 1, f) == 1 && fread(initial, sizeof(initial), 1, f) == 1 &&
           fread(expected, sizeof(expected), 1, f) == 1 && !fclose(f));
    setenv("MODEL_THREADS", "2", 1);
    (void)next_phase();
    assert(workers == 1);
    memory.bounded = true;
    memory.total = 4 << 20;
    ple_open();
    assert(!ple_table.stats.reads);
    const struct ngram_p p = {STREAMS, W, FIXTURE_PLE_TAPS, FIXTURE_PLE_DILATION, FIXTURE_PLE_RING, FIXTURE_PLE_EPS};
    memcpy(batch, initial, sizeof(batch));
    memcpy(decode, initial, sizeof(decode));
    memcpy(split, initial, sizeof(split));
    ple_inject(&p, &fixture_weights, FIXTURE_PLE_LAYER, ids, T, 0, batch[0]);
    const uint64_t prefill_reads = ple_table.stats.reads, prefill_bytes = ple_table.stats.bytes;
    assert(ple_table.stats.rows == T * 4);
    for (unsigned t = 0; t < T; ++t) ple_inject(&p, &fixture_weights, FIXTURE_PLE_LAYER, ids + t, 1, t, decode[t]);
    unsigned first = 0;
    const unsigned lengths[] = {3, 1, 19, 14}; // boundary at the vendor EOS and across a dilated ring wrap
    for (unsigned j = 0; j < sizeof(lengths) / sizeof(*lengths); ++j) {
        ple_inject(&p, &fixture_weights, FIXTURE_PLE_LAYER, ids + first, lengths[j], first, split[first]);
        first += lengths[j];
    }
    assert(first == T && ple_table.stats.rows == 3 * T * 4);
    float max_ref = 0, max_decode = 0, max_split = 0;
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < N; ++i) {
            assert(isfinite(batch[t][i]) && isfinite(decode[t][i]) && isfinite(split[t][i]));
            max_ref = fmaxf(max_ref, fabsf(batch[t][i] - expected[t][i]));
            max_decode = fmaxf(max_decode, fabsf(batch[t][i] - decode[t][i]));
            max_split = fmaxf(max_split, fabsf(batch[t][i] - split[t][i]));
        }
    assert(max_ref < 2e-6f && max_decode < 2e-6f && max_split < 2e-6f);
    state_wrote(0, T);
    assert(restart_position(T - 1, KV_FP16, UINT_MAX) == 0);
    printf("vendor tiny PLE: %u tokens, %.9g vs C, %.9g decode, %.9g split; %llu reads, %llu bytes, %zu budgeted scratch\n",
           T, max_ref, max_decode, max_split, (unsigned long long)prefill_reads, (unsigned long long)prefill_bytes, memory.scratch);
    ngram_close(&ple_table);
}
