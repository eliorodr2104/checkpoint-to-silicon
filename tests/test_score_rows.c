// Checkpoint-free comparison against the three-pass scorer. Optional --bench or MODEL_DIR packed-score.
#define quantized_release observed_release
#include "../src/reference/reference.c"
#undef quantized_release

#include <assert.h>
#include <sys/wait.h>

void quantized_release(const struct quantized_model *q, size_t i);

static size_t remapped[64], remaps;

void observed_release(const struct quantized_model *q, size_t i)
{
    assert(remaps < sizeof(remapped) / sizeof(remapped[0]));
    remapped[remaps++] = i;
    quantized_release(q, i);
}

static void previous_score_rows(const void *context, size_t begin, size_t end)
{
    const struct score_job *j = context;
    for (size_t i = begin; i < end; ++i) {
        const float *row = j->logits + i * j->V;
        size_t best = 0;
        if (j->keep) {
            while (best < j->V && !j->keep[best]) ++best;
            assert(best < j->V);
        }
        for (size_t k = best + 1; k < j->V; ++k)
            if ((!j->keep || j->keep[k]) && row[k] > row[best]) best = k;
        double total = 0;
        for (size_t k = 0; k < j->V; ++k)
            if (!j->keep || j->keep[k]) total += exp((double)row[k] - row[best]);
        j->nll[i] = j->keep && !j->keep[j->next[i]] ? log((double)j->V) : row[best] + log(total) - row[j->next[i]];
        j->best[i] = best;
        if (j->ref_top) {
            double kl = 0, p_in = 0, q_in = 0;
            for (unsigned k = 0; k < REFERENCE_TOP; ++k) {
                const uint32_t token = j->ref_top[i * REFERENCE_TOP + k];
                if (j->keep && !j->keep[token]) continue;
                const double lp = j->ref_logp[i * REFERENCE_TOP + k], p = exp(lp);
                const double log_q = row[token] - row[best] - log(total);
                kl += p * (lp - log_q), p_in += p, q_in += exp(log_q);
            }
            if (p_in < 1) kl += (1 - p_in) * log((1 - p_in) / fmax(1 - q_in, 1e-12));
            j->kl[i] = kl;
        }
        if (!j->top) continue;
        uint32_t *top = j->top + i * REFERENCE_TOP;
        float value[REFERENCE_TOP];
        unsigned n = 0;
        for (size_t k = 0; k < j->V; ++k) {
            if (n == REFERENCE_TOP && row[k] <= value[n - 1]) continue;
            unsigned at = n < REFERENCE_TOP ? n++ : n - 1;
            for (; at && value[at - 1] < row[k]; --at) value[at] = value[at - 1], top[at] = top[at - 1];
            value[at] = row[k], top[at] = (uint32_t)k;
        }
        for (unsigned m = 0; m < REFERENCE_TOP; ++m) j->logp[i * REFERENCE_TOP + m] = (float)(value[m] - row[best] - log(total));
    }
}

enum { ROWS = 32 };
struct results {
    double nll[ROWS], kl[ROWS];
    size_t best[ROWS];
    uint32_t top[ROWS * REFERENCE_TOP];
    float logp[ROWS * REFERENCE_TOP];
};

static void same_results(const struct results *a, const struct results *b)
{
    assert(!memcmp(a->best, b->best, sizeof(a->best)));
    assert(!memcmp(a->top, b->top, sizeof(a->top)));
    for (unsigned i = 0; i < ROWS; ++i) {
        assert(!memcmp(a->nll + i, b->nll + i, sizeof(double)) || (isnan(a->nll[i]) && isnan(b->nll[i])));
        assert(!memcmp(a->kl + i, b->kl + i, sizeof(double)) || (isnan(a->kl[i]) && isnan(b->kl[i])));
    }
    for (unsigned i = 0; i < ROWS * REFERENCE_TOP; ++i)
        assert(!memcmp(a->logp + i, b->logp + i, sizeof(float)) || (isnan(a->logp[i]) && isnan(b->logp[i])));
}

static float fixture_value(void)
{
    static uint32_t seed = 41;
    seed = seed * 1664525u + 1013904223u;
    return (float)((int)(seed >> 16) - 32768) / 2048.0f;
}

static void parity(void)
{
    enum { V = 137 };
    float logits[ROWS][V], ref_logp[ROWS * REFERENCE_TOP];
    uint32_t ids[ROWS], ref_top[ROWS * REFERENCE_TOP];
    bool keep[V];
    for (unsigned k = 0; k < V; ++k) keep[k] = k % 5 == 3;
    for (unsigned i = 0; i < ROWS; ++i) {
        for (unsigned k = 0; k < V; ++k) logits[i][k] = fixture_value();
        for (unsigned k = 0; k < REFERENCE_TOP; ++k)
            ref_logp[i * REFERENCE_TOP + k] = -4.3f - (float)k / 30;
    }
    for (unsigned k = 0; k < V; ++k) logits[0][k] = 0, logits[1][k] = -(float)k, logits[2][k] = -INFINITY;
    logits[0][0] = -0.0f, logits[3][0] = NAN, logits[4][3] = NAN, logits[5][V - 2] = NAN, logits[6][8] = INFINITY;
    const size_t widths[] = {7, REFERENCE_TOP, V};
    for (unsigned w = 0; w < sizeof(widths) / sizeof(*widths); ++w) {
        const size_t width = widths[w];
        float packed[ROWS * V];
        for (unsigned i = 0; i < ROWS; ++i) {
            memcpy(packed + i * width, logits[i], width * sizeof(float));
            ids[i] = (uint32_t)(i % width);
            for (unsigned k = 0; k < REFERENCE_TOP; ++k) ref_top[i * REFERENCE_TOP + k] = (uint32_t)((i + 17 * k) % width);
        }
        for (unsigned mode = 0; mode < 8; ++mode) {
            if (width < REFERENCE_TOP && (mode & 3)) continue;  // the previous scorer assumed a full top list
            struct results old = {0}, current = {0};
            struct score_job j = {packed, width, ids, old.nll, old.best, mode & 1 ? old.top : NULL, old.logp,
                                  mode & 2 ? ref_top : NULL, ref_logp, old.kl, mode & 4 ? keep : NULL};
            previous_score_rows(&j, 0, ROWS);
            j.nll = current.nll, j.best = current.best, j.top = mode & 1 ? current.top : NULL;
            j.logp = current.logp, j.kl = current.kl;
            score_distributions(&j, 0, ROWS);
            same_results(&old, &current);
        }
    }
    puts("test_score_rows: matching scores and top-token arrays for both scoring paths");
}

static void short_vocabulary(void)
{
    enum { V = 3 };
    const float teacher[V] = {1, 3, 2}, student[V] = {0.5f, -1.0f, 0.9f};
    const bool keep[V] = {true, false, true};
    const uint32_t next = 1;
    uint32_t top[REFERENCE_TOP];
    float logp[REFERENCE_TOP];
    size_t best;
    double nll, kl;
    score_distributions(&(struct score_job){teacher, V, &next, &nll, &best, top, logp, NULL, NULL, NULL, NULL}, 0, 1);
    assert(best == 1 && top[0] == 1 && top[1] == 2 && top[2] == 0);
    for (unsigned i = V; i < REFERENCE_TOP; ++i) assert(top[i] == top[0] && logp[i] == -INFINITY);
    const double normalization = log(exp(-2.0) + 1 + exp(-1.0));
    assert(logp[0] == (float)-normalization && logp[1] == (float)(-1 - normalization)
           && logp[2] == (float)(-2 - normalization));
    for (unsigned masked = 0; masked < 2; ++masked) {
        score_distributions(&(struct score_job){student, V, &next, &nll, &best, NULL, NULL, top, logp, &kl, masked ? keep : NULL}, 0, 1);
        assert(best == 2 && isfinite(kl));
        if (masked) assert(nll == log((double)V));
        double mass = 0, expected = 0, p_in = 0, q_in = 0;
        for (unsigned k = 0; k < V; ++k)
            if (!masked || keep[k]) mass += exp((double)student[k] - student[best]);
        for (unsigned i = 0; i < V; ++i) {
            const uint32_t k = top[i];
            if (masked && !keep[k]) continue;
            const double p = exp(logp[i]), log_q = student[k] - student[best] - log(mass);
            expected += p * (logp[i] - log_q), p_in += p, q_in += exp(log_q);
        }
        if (p_in < 1) expected += (1 - p_in) * log((1 - p_in) / fmax(1 - q_in, 1e-12));
        assert(kl == expected);
    }
}

static void bench(void)
{
    enum { V = 200058 };
    float *logits = checked_malloc((size_t)ROWS * V * sizeof(float));
    for (size_t i = 0; i < (size_t)ROWS * V; ++i) logits[i] = fixture_value();
    const uint32_t ids[ROWS] = {0};
    struct results old = {0}, current = {0};
    const struct score_job baseline = {logits, V, ids, old.nll, old.best, old.top, old.logp, NULL, NULL, NULL, NULL};
    const struct score_job candidate = {logits, V, ids, current.nll, current.best, current.top, current.logp, NULL, NULL, NULL, NULL};
    for (unsigned n = 0; n < 4; ++n) {
        const double start = seconds();
        if (n == 0 || n == 3) previous_score_rows(&baseline, 0, ROWS);
        else score_distributions(&candidate, 0, ROWS);
        printf("%s %.3f ms for %u × %u logits\n", n == 0 || n == 3 ? "old" : "new", (seconds() - start) * 1000, ROWS, V);
    }
    same_results(&old, &current);
    free(logits);
}

static void check_target_readout(void)
{
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        float weight = 1, hidden = 1;
        const struct matrix head = {&weight, 1, 1, false};
        const uint32_t ids[] = {0, 1};
        score_hidden(&head, -1, &hidden, ids, 2, NULL, NULL, NULL, NULL, 0, NULL);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
}

static void check_packed_score(const char *directory)
{
    enum { CALIBRATION = 2, ROWS = 4, TOKENS = 24, TOP = ROWS * (TOKENS - 1) * REFERENCE_TOP };
    struct model model;
    model_open(&model, directory);
    assert(model.layers == 2 && model.experts);
    struct reference reference;
    reference_map(&reference, &model);
    assert(!reference.inkling);
    const size_t count = matrix_count(&model), previous_budget = memory_budget;
    unsigned *widths = checked_malloc(count * sizeof(*widths));
    for (size_t i = 0; i < count; ++i) widths[i] = 4;
    uint32_t ids[ROWS][TOKENS];
    for (unsigned row = 0; row < ROWS; ++row)
        for (unsigned t = 0; t < TOKENS; ++t) ids[row][t] = 2 + (row * 73 + t * 11) % (model.vocab - 2);

    memory_budget = 2ULL << 30;
    struct quantized_model q;
    const struct expert_options options = {.weighting = 1, .prior = 16, .focus = -1};
    quantize_model(&reference, (struct rows){ids[0], CALIBRATION, TOKENS}, widths, &q, NULL, &options);
    assert(q.codes && q.values.code_owner == &q);
    free(widths);

    size_t expected[64], expected_count = 0;
    expected[expected_count++] = embedding_slot(&model);
    for (size_t i = 1; i < 1 + model.layers * LAYER_MATRICES; ++i)
        if (q.packed_bytes[i]) expected[expected_count++] = i;
    expected[expected_count++] = 0;

    uint32_t top[2][TOP];
    float logp[2][TOP];
    struct score scores[2][ROWS], kl[2][ROWS];
    q.values.code_owner = NULL;
    reference_score_rows(&q.values, ids[0], ROWS, TOKENS, scores[0], top[0], logp[0]);
    reference_score_kl(&q.values, ids[0], ROWS, TOKENS, kl[0], top[0], logp[0]);
    assert(remaps == 0);

    q.values.code_owner = &q;
    reference_score_rows(&q.values, ids[0], ROWS, TOKENS, scores[1], top[1], logp[1]);
    assert(remaps == expected_count && !memcmp(remapped, expected, remaps * sizeof(*remapped)));
    remaps = 0;
    reference_score_kl(&q.values, ids[0], ROWS, TOKENS, kl[1], top[0], logp[0]);
    assert(remaps == expected_count && !memcmp(remapped, expected, remaps * sizeof(*remapped)));
    assert(!memcmp(scores[0], scores[1], sizeof(scores[0])) && !memcmp(kl[0], kl[1], sizeof(kl[0])));
    assert(!memcmp(top[0], top[1], sizeof(top[0])) && !memcmp(logp[0], logp[1], sizeof(logp[0])));

    // A worker with its own widened layers can borrow packed codes, but may not remap the owner's file.
    struct reference borrowed = q.values;
    borrowed.layers = calloc(model.layers, sizeof(*borrowed.layers));
    assert(borrowed.layers);
    remaps = 0;
    reference_score_rows(&borrowed, ids[0], ROWS, TOKENS, scores[1], top[1], logp[1]);
    assert(remaps == 0 && !memcmp(scores[0], scores[1], sizeof(scores[0])));
    free(borrowed.layers);

    // A slot supplied by a separate cache does not identify a range of this codes file.
    const size_t slot = 2, bytes = q.packed_bytes[slot];
    assert(bytes);
    uint8_t *own = q.packed[slot], *cache = checked_malloc(bytes);
    q.packed[slot] = memcpy(cache, own, bytes);
    reference_score_rows(&q.values, ids[0], ROWS, TOKENS, scores[1], top[1], logp[1]);
    assert(remaps == expected_count - 1 && !memcmp(scores[0], scores[1], sizeof(scores[0])));
    for (size_t i = 0; i < remaps; ++i) assert(remapped[i] != slot);
    q.packed[slot] = own;
    free(cache);
    quantized_model_free(&q);
    model_close(&model);
    memory_budget = previous_budget;
    puts("test_score_rows: Qwen3 MoE packed scoring remaps only owned ranges with exact scores and repeated reads");
}

static void check_sweep(void)
{
    const size_t sizes[] = {1, sweep_batch_rows(511), sweep_capacity(511, 16384)};
    assert(sizes[1] == 16 && sizes[2] == 32 && sweep_batch_rows(SWEEP_TOKENS+1) == 1);
    for (size_t i = 0; i < sizeof(sizes)/sizeof(*sizes); ++i) {
        struct layer_sweep s = {.layers=3, .rows=35, .batch=sizes[i]};
        for (size_t layer = 0; layer < s.layers; ++layer)
            for (size_t j = 0; j < s.rows; j += sizes[i]) {
                assert(sweep_next(&s) && s.layer == layer && s.first == j);
                assert(s.count == (s.rows-j < sizes[i] ? s.rows-j : sizes[i]));
            }
        assert(!sweep_next(&s));
    }
}

int main(int argc, char **argv)
{
    check_sweep();
    if (argc == 3 && !strcmp(argv[2], "packed-score")) {
        check_packed_score(argv[1]);
        return 0;
    }
    check_target_readout();
    parity();
    short_vocabulary();
    if (argc == 2 && !strcmp(argv[1], "--bench")) bench();
    return 0;
}
