// Checkpoint-free comparison against the three-pass scorer. Optional --bench times 200,058-token logits.
#include "../src/reference/reference.c"

#include <assert.h>
#include <sys/wait.h>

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
            score_rows(&j, 0, ROWS);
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
    score_rows(&(struct score_job){teacher, V, &next, &nll, &best, top, logp, NULL, NULL, NULL, NULL}, 0, 1);
    assert(best == 1 && top[0] == 1 && top[1] == 2 && top[2] == 0);
    for (unsigned i = V; i < REFERENCE_TOP; ++i) assert(top[i] == top[0] && logp[i] == -INFINITY);
    const double normalization = log(exp(-2.0) + 1 + exp(-1.0));
    assert(logp[0] == (float)-normalization && logp[1] == (float)(-1 - normalization)
           && logp[2] == (float)(-2 - normalization));
    for (unsigned masked = 0; masked < 2; ++masked) {
        score_rows(&(struct score_job){student, V, &next, &nll, &best, NULL, NULL, top, logp, &kl, masked ? keep : NULL}, 0, 1);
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
        else score_rows(&candidate, 0, ROWS);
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
        const struct matrix head = {&weight, 1, 1};
        const uint32_t ids[] = {0, 1};
        score_hidden(&head, -1, &hidden, ids, 2, NULL, NULL, NULL, NULL, 0, NULL);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
}

int main(int argc, char **argv)
{
    check_target_readout();
    parity();
    short_vocabulary();
    if (argc == 2 && !strcmp(argv[1], "--bench")) bench();
    return 0;
}
