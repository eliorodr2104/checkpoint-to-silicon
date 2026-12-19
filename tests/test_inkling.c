// Inkling 2 reference on the tiny random inkling2_loop checkpoint (tools/make_tiny_inkling.py): the NLL of a fixed
// 24-token row equals transformers' Inkling2LoopForCausalLM in FP32 within rounding (tools/check_inkling.py checks every
// layer application against it, to 2e-6).
// Usage: test_inkling TINY_DIR                     the NLL check
//        test_inkling TINY_DIR --packed-score      compare bounded scoring with and without releasing packed pages
//        test_inkling TINY_DIR --paired-score      check shared layer opens and bitwise score parity
//        test_inkling DIR --hidden OUT < "N ID..."  each layer application's output, the final normed states and the
//                                                   logits, FP32, for check_inkling.py
//        test_inkling DIR --expert LAYER E OUT     expert E of LAYER widened: gate_up (gate rows first), then down
//        test_inkling DIR --vendor ROWS            float against the vendor's quantized expert inputs: per row NLL,
//                                                   KL(float || vendor) and argmax agreement; ROWS rows of 128
//                                                   predicted tokens, half English (wiki-test), half Italian (it-test),
//                                                   1,000 tokens apart (the tiny checkpoint: its fixed row)
#include <assert.h>
#include <math.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/compile.h"
#include "../src/frontend/corpus.h"
#include "../src/frontend/dspark.h"
#include "../src/frontend/nvfp4.h"
#include "../src/quant/quant.h"
#include "../src/reference/dspark_decode.h"
#include "../src/reference/inkling.h"

// NLL per token of ids[1..count) from logits (count - 1 rows of V), and per position the log-softmax into logp.
static double nll(const float *logits, const uint32_t *ids, size_t count, size_t V, double *logp)
{
    double total = 0;
    for (size_t t = 0; t + 1 < count; ++t) {
        const float *row = logits + t * V;
        double peak = -INFINITY, mass = 0;
        for (size_t v = 0; v < V; ++v) peak = fmax(peak, row[v]);
        for (size_t v = 0; v < V; ++v) mass += exp(row[v] - peak);
        for (size_t v = 0; v < V; ++v) logp[t * V + v] = row[v] - peak - log(mass);
        total -= logp[t * V + ids[t + 1]];
    }
    return total / (count - 1);
}

static void vendor_row(struct inkling *k, const uint32_t *ids, size_t count, const char *name)
{
    const size_t V = k->unpadded, T = count - 1;
    float *logits = checked_malloc(T * V * sizeof(float));
    double *logp[2] = {checked_malloc(T * V * sizeof(double)), checked_malloc(T * V * sizeof(double))}, loss[2];
    for (int vendor = 0; vendor < 2; ++vendor) {
        k->vendor = vendor;
        float *hidden = inkling_forward(k, ids, T, NULL);
        inkling_logits(k, hidden, T, logits);
        loss[vendor] = nll(logits, ids, count, V, logp[vendor]);
        free(hidden);
    }
    double kl = 0;
    size_t agree = 0;
    for (size_t t = 0; t < T; ++t) {
        size_t best[2] = {0, 0};
        for (size_t v = 0; v < V; ++v) {
            kl += exp(logp[0][t * V + v]) * (logp[0][t * V + v] - logp[1][t * V + v]);
            for (int i = 0; i < 2; ++i) if (logp[i][t * V + v] > logp[i][t * V + best[i]]) best[i] = v;
        }
        agree += best[0] == best[1];
    }
    printf("test_inkling: %s: NLL float %.6f, vendor %+.6f nat/token; KL(float || vendor) %.6f; argmax agrees %zu/%zu\n",
           name, loss[0], loss[1] - loss[0], kl / T, agree, T);
    k->vendor = false;
    free(logits), free(logp[0]), free(logp[1]);
}

static void write_floats(const char *path, const float *data, size_t count)
{
    FILE *f = fopen(path, "wb");
    check(f && fwrite(data, sizeof(float), count, f) == count && !fclose(f), "%s: cannot write", path);
}

static int check_readout_logits(bool real_geometry)
{
    enum { W = 2304, T = 64, B = INKLING_HEAD_BLOCK };
    const unsigned vocabs[] = {B - 1, B, B + 1, B + 13, 2 * B - 1, 2 * B, 2 * B + 1, 200058};
    const unsigned tokens[] = {1, 8, 63, 64};
    const size_t cases = sizeof(vocabs) / sizeof(*vocabs) - !real_geometry, max_vocab = vocabs[cases - 1];
    const size_t row_bytes = W * sizeof(float), tile_bytes = B * row_bytes, bytes = max_vocab * row_bytes;
    float *sample = checked_malloc(tile_bytes), *hidden = checked_malloc(T * W * sizeof(float));
    float *whole = checked_malloc(T * max_vocab * sizeof(float)), *tiled = checked_malloc(T * B * sizeof(float));
    uint32_t seed = 41;
    for (size_t i = 0; i < (size_t)B * W; ++i) {
        seed = seed * 1664525u + 1013904223u;
        sample[i] = (float)((int32_t)(seed >> 12) - (1 << 19)) * 0x1p-22f;
    }
    for (size_t i = 0; i < T * W; ++i) {
        seed = seed * 1664525u + 1013904223u;
        hidden[i] = (float)((int32_t)(seed >> 12) - (1 << 19)) * 0x1p-20f;
    }
    // Reuse the same varied, read-only backing tile at successive aligned offsets for the full-width oracle.
    struct stream file = stream_open(row_bytes);
    stream_write(&file, 0, B, sample);
    free(sample);
    char *weights = mmap(NULL, bytes, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
    assert(weights != MAP_FAILED);
    for (size_t at = 0; at < bytes; at += tile_bytes) {
        const size_t length = bytes - at < tile_bytes ? bytes - at : tile_bytes;
        assert(mmap(weights + at, length, PROT_READ, MAP_SHARED | MAP_FIXED, file.fd, 0) == weights + at);
    }
    unsigned failed = 0;
    for (size_t v = 0; v < cases; ++v)
        for (size_t t = 0; t < sizeof(tokens) / sizeof(*tokens); ++t) {
            const size_t V = vocabs[v], n = tokens[t];
            const struct matrix head = {(float *)weights, V, W, false};
            tech_linear(hidden, n, &head, NULL, whole);
            size_t unequal = 0;
            for (size_t first = 0, cols; first < V; first += cols) {
                cols = inkling_head_tile_rows(V - first);
                const struct matrix block = {head.data + first * W, cols, W, false};
                tech_linear(hidden, n, &block, NULL, tiled);
                for (size_t i = 0; i < n; ++i)
                    for (size_t j = 0; j < cols; ++j) {
                        const float a = whole[i * V + first + j], b = tiled[i * cols + j];
                        if (!memcmp(&a, &b, sizeof(a))) continue;
                        if (!unequal++)
                            fprintf(stderr, "tiled head: %zu positions, %zu vocabulary rows, first difference at %zu,%zu: %a vs %a\n",
                                    n, V, i, first + j, a, b);
                    }
            }
            failed += unequal != 0;
            if (real_geometry) printf("readout: %zu positions, %zu vocabulary rows, %zu differing logits\n", n, V, unequal);
        }
    assert(!munmap(weights, bytes));
    stream_close(&file);
    free(tiled), free(whole), free(hidden);
    return failed != 0;
}

static void check_score_readout(struct inkling *original)
{
    enum { ROWS = 2, T = 65, VP = INKLING_HEAD_BLOCK + 16, V = VP - 2, TOP = T * REFERENCE_TOP };
    struct inkling k = *original;
    const size_t W = k.model->width, G = W / QUANT_GROUP;
    const size_t span = (size_t)VP * W, matrices = inkling_matrix_count(k.model);
    uint16_t *raw = checked_malloc(span * sizeof(*raw));
    uint8_t *codes = checked_malloc(span), *packed = checked_malloc(pack_bytes(VP, W, 4));
    float *units = checked_malloc(VP * sizeof(float)), *scales = checked_malloc(VP * G * sizeof(float));
    float *offsets = checked_malloc(VP * G * sizeof(float)), *weights = checked_malloc(span * sizeof(float));
    uint8_t **layers = calloc(matrices, sizeof(*layers));
    unsigned *bits = calloc(matrices, sizeof(*bits));
    assert(layers && bits);
    for (size_t r = 0; r < VP; ++r) {
        units[r] = 0.125f;
        for (size_t g = 0; g < G; ++g) scales[r * G + g] = 0.125f, offsets[r * G + g] = -1;
        for (size_t c = 0; c < W; ++c) {
            const unsigned v = (unsigned)(((r % 127) * (c + 1) + c * c) % 16);
            codes[r * W + c] = (uint8_t)v;
            raw[r * W + c] = bfloat16_bits((float)v * 0.125f - 1);
        }
    }
    pack_matrix(codes, units, offsets, scales, VP, W, 4, packed);
    const struct tensor head = {.dtype = DTYPE_BF16, .rank = 2, .shape = {VP, W}, .data = (const uint8_t *)raw};
    k.head = &head, k.unpadded = V;
    struct reference r = {.model = k.model, .mapped = true, .inkling = &k};
    uint32_t ids[ROWS][T + 1], input[ROWS][T], top[ROWS][TOP], bounded_top[ROWS][TOP];
    float logp[ROWS][TOP], bounded_logp[ROWS][TOP];
    struct score baseline[ROWS], projected[ROWS], bounded[ROWS];
    for (unsigned row = 0; row < ROWS; ++row)
        for (unsigned t = 0; t <= T; ++t) {
            ids[row][t] = (37 * t + 103 * row + 9) % original->unpadded;
            if (t < T) input[row][t] = ids[row][t];
        }
    const size_t previous_budget = memory_budget;
    memory_budget = 0;
    float *hidden = inkling_rows(&k, input[0], ROWS, T);
    memory_budget = 1;
    float *spilled = inkling_rows(&k, input[0], ROWS, T);
    check(!memcmp(hidden, spilled, ROWS * T * W * sizeof(float)), "file-backed carry changed the fixed-batch hidden states");
    free(spilled);
    bool keep[V];
    for (unsigned id = 0; id < V; ++id) keep[id] = id % 7 != 3;
    for (unsigned variant = 0; variant < 2; ++variant) {
        layers[0] = variant ? packed : NULL, bits[0] = 4;
        k.packed = layers, k.bits = bits;
        memory_budget = 0;
        reference_score_rows(&r, ids[0], ROWS, T + 1, baseline, top[0], logp[0]);
        reference_score_kept(&r, ids[0], ROWS, T + 1, projected, top[0], logp[0], keep);
        memory_budget = 1;  // force mapped carry and head tiles with the same forward GEMM shape
        reference_score_rows(&r, ids[0], ROWS, T + 1, bounded, bounded_top[0], bounded_logp[0]);
        for (unsigned row = 0; row < ROWS; ++row)
            check(!memcmp(baseline + row, bounded + row, sizeof(*baseline)),
                  "%s readout row %u: full NLL %a, tiled %a", variant ? "packed" : "raw", row, baseline[row].nll, bounded[row].nll);
        assert(!memcmp(top, bounded_top, sizeof(top)) && !memcmp(logp, bounded_logp, sizeof(logp)));
        reference_score_kept(&r, ids[0], ROWS, T + 1, bounded, top[0], logp[0], keep);
        assert(!memcmp(projected, bounded, sizeof(projected)));

        memory_budget = 0;
        float *logits = checked_malloc(T * V * sizeof(float));
        inkling_head(&k, weights);
        for (unsigned row = 0; row < ROWS; ++row) {
            const struct matrix matrix = {weights, V, W, false};
            const float *state = hidden + row * T * W;
            tech_linear(state, T - 1, &matrix, NULL, logits);
            tech_linear(state + (T - 1) * W, 1, &matrix, NULL, logits + (T - 1) * V);
            for (size_t i = 0; i < T * V; ++i) logits[i] = tanhf(logits[i] / k.logit_cap) * k.logit_cap;
            double loss = 0;
            for (unsigned t = 0; t < T; ++t) {
                const float *x = logits + t * V;
                unsigned best = 0;
                for (unsigned v = 1; v < V; ++v) if (x[v] > x[best]) best = v;
                double mass = 0;
                for (unsigned v = 0; v < V; ++v) mass += exp((double)x[v] - x[best]);
                const double log_mass = log(mass);
                loss += x[best] + log_mass - x[ids[row][t + 1]];
                assert(top[row][t * REFERENCE_TOP] == best);
                for (unsigned j = 0; j < REFERENCE_TOP; ++j) {
                    const unsigned id = top[row][t * REFERENCE_TOP + j];
                    assert(logp[row][t * REFERENCE_TOP + j] == (float)(x[id] - x[best] - log_mass));
                }
            }
            assert(loss == baseline[row].nll);
        }
        free(logits);
    }
    memory_budget = previous_budget;
    free(hidden);
    free(bits), free(layers), free(weights), free(offsets), free(scales), free(units), free(packed), free(codes), free(raw);
}

static void check_packed_score(const struct model *model)
{
    enum { CALIBRATION = 8, LENGTH = 48, ROWS = 9, T = 65, VP = INKLING_HEAD_BLOCK + 16, V = VP - 2 };
    struct reference reference;
    reference_map(&reference, model);
    const unsigned vocab = reference.inkling->unpadded, padded = model->vocab;
    assert(vocab == 300 && padded == 320 && inkling_applications(reference.inkling) == 16);
    uint32_t calibration[CALIBRATION][LENGTH], ids[ROWS][T + 1], seed = 1;
    for (unsigned r = 0; r < CALIBRATION; ++r)
        for (unsigned i = 0; i < LENGTH; ++i) {
            seed = seed * 1664525u + 1013904223u;
            calibration[r][i] = 2 + (seed >> 8) % (vocab - 2);
        }
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned i = 0; i <= T; ++i) {
            seed = seed * 1664525u + 1013904223u;
            ids[r][i] = 2 + (seed >> 8) % (vocab - 2);
        }

    const size_t count = matrix_count(model), W = model->width, previous_budget = memory_budget;
    unsigned *widths = checked_malloc(count * sizeof(*widths));
    for (size_t i = 0; i < count; ++i) widths[i] = 4;
    struct quantized_model q;
    memory_budget = 0;
    quantize_model(&reference, (struct rows){calibration[0], CALIBRATION, LENGTH}, widths, &q, NULL, NULL);
    free(widths);
    assert(q.codes && q.packed_bytes[0] == pack_bytes(padded, W, 4));

    // The tiny head normally fits in one tile. Repeat whole packed panels in the same codes file,
    // without changing the embedding or any of the layer and expert matrices.
    const size_t head_at = q.codes_bytes, head_bytes = pack_bytes(VP, W, 4);
    const struct stream codes = {q.codes_fd, 1};
    for (size_t first = 0; first < VP; first += padded) {
        const size_t n = VP - first < padded ? VP - first : padded;
        stream_write(&codes, head_at + pack_bytes(first, W, 4), pack_bytes(n, W, 4), q.packed[0]);
    }
    assert(!munmap(q.codes, q.codes_bytes));
    q.codes_bytes += head_bytes;
    q.codes = mmap(NULL, q.codes_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, q.codes_fd, 0);
    assert(q.codes != MAP_FAILED);
    q.codes_offset[0] = head_at;
    q.packed_bytes[0] = head_bytes;
    for (size_t i = 0; i < count; ++i)
        if (q.packed_bytes[i]) q.packed[i] = q.codes + q.codes_offset[i];
    struct inkling *inkling = q.values.inkling;
    inkling->unpadded = V;

    uint32_t top[2][ROWS * T * REFERENCE_TOP];
    float logp[2][ROWS * T * REFERENCE_TOP];
    struct score scores[2][ROWS], kl[2][ROWS];
    memory_budget = 1;  // force file-backed carries and per-tile reads for both comparisons
    for (unsigned pass = 0; pass < 2; ++pass) {
        inkling->code_owner = pass ? &q : NULL;
        reference_score_rows(&q.values, ids[0], ROWS, T + 1, scores[pass], top[pass], logp[pass]);
        reference_score_kl(&q.values, ids[0], ROWS, T + 1, kl[pass], top[0], logp[0]);
    }
    assert(!memcmp(scores[0], scores[1], sizeof(scores[0])));
    assert(!memcmp(kl[0], kl[1], sizeof(kl[0])));
    assert(!memcmp(top[0], top[1], sizeof(top[0])) && !memcmp(logp[0], logp[1], sizeof(logp[0])));
    memory_budget = previous_budget;
    quantized_model_free(&q);
    puts("test_inkling: packed release preserves NLL, hits, KL and top-16 log probabilities across two batches and tiled readout");
}

static void check_paired_score(struct inkling *k)
{
    enum { BATCH = 8, T = 13, ROWS = 3 * BATCH + 1, TOP = ROWS * T * REFERENCE_TOP };
    const size_t W = k->model->width, V = k->unpadded, previous_budget = memory_budget;
    struct reference reference = {.model = k->model, .mapped = true, .inkling = k};
    assert(reference_score_batch(&reference, T) == BATCH);
    uint32_t ids[ROWS][T + 1], input[2][BATCH * T], seed = 391;
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned t = 0; t <= T; ++t) {
            seed = seed * 1664525u + 1013904223u;
            ids[r][t] = (seed >> 8) % V;
            if (r < 2 * BATCH && t < T) input[r / BATCH][r % BATCH * T + t] = ids[r][t];
        }

    memory_budget = 0;
    float *serial[2], *paired[2];
    size_t serial_opens = 0, serial_widens = 0;
    for (unsigned b = 0; b < 2; ++b) {
        float *single[2];
        const struct inkling_batch_stats stats =
            inkling_rows_batches(k, (const uint32_t *const[2]){input[b], NULL}, BATCH, T, 0, single);
        serial_opens += stats.layer_opens, serial_widens += stats.expert_widens;
        assert(!stats.expert_hits);
        serial[b] = single[0];
    }
    const uint32_t *inputs[2] = {input[0], input[1]};
    const struct inkling_batch_stats uncached = inkling_rows_batches(k, inputs, BATCH, T, 0, paired);
    assert(uncached.layer_opens && serial_opens == 2 * uncached.layer_opens);
    assert(!uncached.expert_hits && uncached.expert_widens == serial_widens);
    for (unsigned i = 0; i < 2; ++i) {
        assert(!memcmp(serial[i], paired[i], (size_t)BATCH * T * W * sizeof(float)));
        free(paired[i]);
    }
    const struct inkling_batch_stats cached = inkling_rows_batches(k, inputs, BATCH, T, INKLING_RETAINED_EXPERTS, paired);
    assert(cached.layer_opens == uncached.layer_opens && cached.expert_hits > 0);
    assert(cached.expert_widens + cached.expert_hits == serial_widens);
    float *a = checked_malloc((size_t)BATCH * T * V * sizeof(float)), *b = checked_malloc((size_t)BATCH * T * V * sizeof(float));
    for (unsigned i = 0; i < 2; ++i) {
        assert(!memcmp(serial[i], paired[i], (size_t)BATCH * T * W * sizeof(float)));
        inkling_logits(k, serial[i], BATCH * T, a);
        inkling_logits(k, paired[i], BATCH * T, b);
        assert(!memcmp(a, b, (size_t)BATCH * T * V * sizeof(float)));
        free(serial[i]), free(paired[i]);
    }
    free(a), free(b);

    const char *entry = getenv("MODELC_REFERENCE_PAIRED");
    char *saved = entry ? strdup(entry) : NULL;
    assert(!entry || saved);
    uint32_t top[2][TOP];
    float logp[2][TOP];
    struct score scores[2][ROWS];
    assert(!setenv("MODELC_REFERENCE_PAIRED", "0", 1));
    reference_score_rows(&reference, ids[0], ROWS, T + 1, scores[0], top[0], logp[0]);
    assert(!setenv("MODELC_REFERENCE_PAIRED", "1", 1));
    const size_t budgets[] = {0, 512u << 20, 1};
    for (size_t i = 0; i < sizeof(budgets) / sizeof(*budgets); ++i) {
        memory_budget = budgets[i];
        reference_score_rows(&reference, ids[0], ROWS, T + 1, scores[1], top[1], logp[1]);
        assert(!memcmp(scores[0], scores[1], sizeof(scores[0])));
        assert(!memcmp(top[0], top[1], sizeof(top[0])) && !memcmp(logp[0], logp[1], sizeof(logp[0])));
    }
    assert(!(saved ? setenv("MODELC_REFERENCE_PAIRED", saved, 1) : unsetenv("MODELC_REFERENCE_PAIRED")));
    free(saved);
    memory_budget = previous_budget;
    printf("test_inkling: %zu vs %zu layer opens, %zu vs %zu expert widens, bitwise hidden, logits and score parity\n",
           cached.layer_opens, serial_opens, cached.expert_widens, serial_widens);
}

static void check_reference_layout(struct model *m, const struct inkling *expected, const uint32_t *ids)
{
    const size_t tokens = 3;
    float *known = inkling_rows(expected, ids, 1, tokens);
    char alias[] = "compatible_test_recipe";
    char *name = m->model_type;
    const char *composition_name = m->composition->model_type;
    m->model_type = alias, m->composition->model_type = alias;
    void (*const open[])(struct reference *, const struct model *) = {reference_open, reference_map};
    for (unsigned i = 0; i < sizeof(open) / sizeof(*open); ++i) {
        struct reference r;
        open[i](&r, m);
        assert(r.inkling && r.mapped);
        float *result = inkling_rows(r.inkling, ids, 1, tokens);
        assert(!memcmp(result, known, tokens * m->width * sizeof(*result)));
        free(result);
        reference_close(&r);
    }
    m->model_type = name, m->composition->model_type = composition_name;
    free(known);
}

static void check_reference_rejection(char *binary, char *directory, char *mode, const char *expected)
{
    extern char **environ;
    int diagnostic[2];
    assert(!pipe(diagnostic));
    posix_spawn_file_actions_t actions;
    assert(!posix_spawn_file_actions_init(&actions));
    assert(!posix_spawn_file_actions_adddup2(&actions, diagnostic[1], STDERR_FILENO));
    assert(!posix_spawn_file_actions_addclose(&actions, diagnostic[0]));
    char *const argv[] = {binary, directory, mode, NULL};
    pid_t pid;
    assert(!posix_spawn(&pid, binary, &actions, NULL, argv, environ));
    assert(!posix_spawn_file_actions_destroy(&actions) && !close(diagnostic[1]));
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 1);
    char output[256];
    const ssize_t size = read(diagnostic[0], output, sizeof(output) - 1);
    assert(size > 0 && !close(diagnostic[0]));
    output[size] = '\0';
    assert(strstr(output, expected));
}

static void dspark_target_features(const struct inkling *k, const uint32_t *ids)
{
    enum { TOKENS = 3, TAPS = 5 };
    const unsigned restart = k->loop_end, visits[TAPS] = {0, k->loop_start, restart, restart + 1, inkling_applications(k)};
    const size_t W = k->model->width, span = TOKENS * W;
    float *states = checked_malloc(visits[TAPS - 1] * span * sizeof(*states));
    float *final = inkling_forward(k, ids, TOKENS, states);
    struct inkling_state input;
    inkling_begin(k, &input, ids, 1, TOKENS);
    const float *prelude = states + (k->loop_start - 1) * span;
    const float *expected[TAPS] = {input.carry.h, prelude, prelude, states + restart * span, final};
    uint16_t *features = checked_malloc(TAPS * span * sizeof(*features));
    free(inkling_dspark_features(k, ids, TOKENS, visits, TAPS, features));
    for (size_t tap = 0; tap < TAPS; ++tap)
        for (size_t t = 0; t < TOKENS; ++t)
            for (size_t j = 0; j < W; ++j)
                assert(features[(t * TAPS + tap) * W + j] == bfloat16_bits(expected[tap][t * W + j]));
    inkling_state_free(k, &input);
    free(features), free(final), free(states);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--score-head")) return check_readout_logits(true);
    if ((argc == 3 || argc == 4) && !strcmp(argv[1], "--dspark-checkpoint")) {
        struct dspark_checkpoint draft;
        dspark_checkpoint_open(&draft, argv[2], argc == 4 ? argv[3] : NULL);
        printf("DSpark: %u layers, %u taps, rank %u, block %u, %u/%u vocabulary rows\n",
               draft.layers, draft.taps, draft.rank, draft.block, draft.vocab, draft.padded_vocab);
        dspark_checkpoint_close(&draft);
        return 0;
    }
    const bool dspark = (argc == 3 || argc == 4) && !strcmp(argv[2], "--dspark");
    const bool packed_score = argc == 3 && !strcmp(argv[2], "--packed-score");
    const bool paired_score = argc == 3 && !strcmp(argv[2], "--paired-score");
    const bool bad_layout = argc == 3 && !strcmp(argv[2], "--bad-reference-layout");
    const bool bad_graph = argc == 3 && !strcmp(argv[2], "--bad-reference-graph");
    if (!dspark && !packed_score && !paired_score && !bad_layout && !bad_graph && argc != 2
        && !(argc == 4 && !strcmp(argv[2], "--hidden")) && !(argc == 6 && !strcmp(argv[2], "--expert"))
        && !(argc == 4 && !strcmp(argv[2], "--vendor"))) {
        fputs("usage: test_inkling DIR [--hidden OUT | --expert LAYER E OUT | --vendor ROWS | --packed-score | --paired-score]\n"
              "       test_inkling DIR --dspark [MTP_FILE] < TOKEN_IDS\n"
              "       test_inkling --dspark-checkpoint DIR [MTP_FILE]\n", stderr);
        return 2;
    }
    struct model m;
    model_open(&m, argv[1]);
    if (bad_layout || bad_graph) {
        struct reference r;
        if (bad_layout) {
            m.composition->checkpoint_layout = CHECKPOINT_ROLE_TAGGED;
            reference_open(&r, &m);
        } else {
            m.composition->residual.kind = RESIDUAL_SUM;
            reference_map(&r, &m);
        }
        reference_close(&r);
        model_close(&m);
        return 0;
    }
    if (packed_score) {
        check_packed_score(&m);
        model_close(&m);
        return 0;
    }
    if (argc == 6) {  // only the frontend: no reference weights
        const unsigned layer = (unsigned)atoi(argv[3]), e = (unsigned)atoi(argv[4]);
        const size_t W = m.width, F = m.expert_hidden;
        check(layer < m.layers && e < m.experts, "no expert %u of layer %u", e, layer);
        float *weights = checked_malloc(3 * F * W * sizeof(float));
        stacked_expert(&m, layer, e, weights, weights + 2 * F * W);
        write_floats(argv[5], weights, 3 * F * W);
        free(weights);
        model_close(&m);
        return 0;
    }
    struct inkling k;
    inkling_open(&k, &m);
    if (paired_score) {
        check_paired_score(&k);
    } else if (dspark) {
        struct dspark_checkpoint draft;
        dspark_checkpoint_open(&draft, argv[1], argc == 4 ? argv[3] : NULL);
        size_t count;
        check(scanf("%zu", &count) == 1 && count && count < draft.context && (!m.context || count < m.context),
              "--dspark: expected a count and token IDs on stdin");
        uint32_t *ids = checked_malloc(count * sizeof(*ids)), *drafts = checked_malloc((draft.block - 1) * sizeof(*drafts));
        for (size_t t = 0; t < count; ++t) check(scanf("%u", &ids[t]) == 1 && ids[t] < k.unpadded, "--dspark: invalid token ID");
        const struct dspark_verification v = inkling_dspark_verify(&k, &draft, ids, count, drafts);
        printf("DSpark anchor %u, proposed", v.anchor);
        for (unsigned t = 0; t + 1 < draft.block; ++t) printf(" %u", drafts[t]);
        printf(", accepted %zu, target next %u\n", v.accepted, v.next);
        free(drafts), free(ids);
        dspark_checkpoint_close(&draft);
    } else if (argc == 4 && !strcmp(argv[2], "--vendor")) {
        const size_t rows = (size_t)atoi(argv[3]), length = 129;
        if (k.unpadded == 300) {  // the tiny checkpoint: no tokenizer
            static const uint32_t ids[] = {5, 17, 254, 3, 99, 99, 42, 7, 180, 299, 0, 64, 12, 12, 12, 140,
                                           77, 230, 1, 8, 150, 33, 271, 96};
            vendor_row(&k, ids, sizeof(ids) / sizeof(*ids), "tiny row");
        } else {
            struct tokenizer *t = tokenizer_open(argv[1]);
            for (size_t r = 0; r < rows; ++r) {
                const char *language = r % 2 ? "it" : "en";
                size_t count;
                uint32_t *ids = corpus_tokens(t, "data/corpora", language, "test", &count);
                const size_t first = r / 2 * 1000;
                check(first + length <= count, "corpus too short");
                char name[64];
                snprintf(name, sizeof(name), "%s test from %zu", language, first);
                vendor_row(&k, ids + first, length, name);
                free(ids);
            }
            tokenizer_close(t);
        }
    } else if (argc == 4) {
        size_t T;
        check(scanf("%zu", &T) == 1 && T, "--hidden: expected a count and token ids on stdin");
        uint32_t *ids = checked_malloc(T * sizeof(uint32_t));
        for (size_t t = 0; t < T; ++t) check(scanf("%u", ids + t) == 1, "--hidden: %zu ids expected", T);
        const size_t W = m.width, A = inkling_applications(&k), V = k.unpadded;
        float *out = checked_malloc(((A + 1) * T * W + T * V) * sizeof(float));
        float *final = inkling_forward(&k, ids, T, out);
        memcpy(out + A * T * W, final, T * W * sizeof(float));
        inkling_logits(&k, final, T, out + (A + 1) * T * W);
        write_floats(argv[3], out, (A + 1) * T * W + T * V);
        free(final), free(out), free(ids);
    } else {
        static const uint32_t ids[] = {5, 17, 254, 3, 99, 99, 42, 7, 180, 299, 0, 64, 12, 12, 12, 140,
                                       77, 230, 1, 8, 150, 33, 271, 96};
        assert(inkling_applications(&k) == 16 && k.unpadded == 300 && m.vocab == 320);
        unsigned *widths = read_widths(&m, "tests/fixtures/tiny-inkling2-table.json");
        for (unsigned l = 0; l < m.layers; ++l)
            for (unsigned e = 0; e < m.experts; ++e)
                assert(widths[inkling_matrix_count(&m) + l * m.experts + e] == widths[inkling_matrix(l, INKLING_EXPERTS)]);
        free(widths);
        struct score s = inkling_score(&k, ids, sizeof(ids) / sizeof(*ids));
        assert(s.tokens == 23 && s.hits == 0);
        // transformers FP32 6.238963230 (FP64 6.238962961); a wrong attention-residual eps (1e-5) moves it by 1e-4.
        assert(fabs(s.nll / s.tokens - 6.238963230) < 1e-6);
        check_reference_layout(&m, &k, ids);
        check_reference_rejection(argv[0], argv[1], "--bad-reference-layout", "unsupported checkpoint weight layout");
        check_reference_rejection(argv[0], argv[1], "--bad-reference-graph", "incompatible fixed-loop text composition");
        assert(!check_readout_logits(false));
        check_score_readout(&k);
        check_paired_score(&k);
        check_packed_score(&m);
        dspark_target_features(&k, ids);
        printf("test_inkling: ok (%.9f)\n", s.nll / s.tokens);
    }
    inkling_close(&k);
    model_close(&m);
    return 0;
}
