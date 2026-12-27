// The 4-bit anchor probes (MODELC_MOE_PROBE4) and the 6- and 8-bit embedding (MODELC_EMBED_WIDE), on the tiny qwen3_moe
// checkpoint: tables load with either flag off, the fitted curve passes through both probes and extrapolates to 2 bits,
// and the allocator takes the wide embedding with the least measured KL when the bytes are there.
// Usage: test_moe_anchor TINY_QWEN3MOE_DIR
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/analysis/sensitivity.h"
#include "../src/compile.h"
#include "../src/eval/eval.h"

static struct model m;
static struct reference r;
static struct moe_setup moe;
static char (*hash)[65];
static char file[] = "build/moe-anchor.XXXXXX";

static void load(struct sensitivity *s, bool require)
{
    const struct rows held = {moe.heldout.ids, 1, moe.heldout.length};
    moe_sensitivity_cached(file, (const char (*)[65])hash, &r, moe.calibration, held, 1, MOE_PRIOR, false, moe.language, false, require, s, NULL);
}

// The predicted KL of layer l's experts at a width, from two plans that differ only there.
static double layer_kl(const struct sensitivity *s, unsigned l, unsigned width)
{
    const size_t C = matrix_count(&m), E = m.experts;
    double sum = 0;
    unsigned *widths = checked_malloc(s->count * sizeof(unsigned));
    for (size_t u = 0; u < s->count; ++u) widths[u] = 4;
    for (size_t e = 0; e < E; ++e) widths[C + l * E + e] = width;
    sum = moe_predicted(s, widths);
    for (size_t e = 0; e < E; ++e) widths[C + l * E + e] = 4;
    sum -= moe_predicted(s, widths);
    free(widths);
    return sum;
}

static double width_sum(const struct moe_sensitivity *t, unsigned l, unsigned width)
{
    double sum = 0;
    for (size_t e = 0; e < t->experts; ++e) sum += t->errors[(l * t->experts + e) * EXPERT_WIDTHS + width];
    return sum;
}

static bool near(double a, double b) { return fabs(a - b) <= 1e-9 * fmax(fabs(a), fabs(b)); }

static void rewrite(const char *text, const char *from, const char *to, const char *with)
{
    const char *a = strstr(text, from), *b = a ? strstr(a, to) : NULL;
    assert(a && b);
    FILE *out = fopen(file, "w");
    assert(out);
    fprintf(out, "%.*s%s%s", (int)(a - text), text, with, b);
    assert(!fclose(out));
}

int main(int argc, char **argv)
{
    check(argc == 2, "usage: test_moe_anchor TINY_QWEN3MOE_DIR");
    setenv("MODELC_MOE_ROWS", "1", 1);
    unsetenv("MODELC_MOE_LOW"), unsetenv("MODELC_MOE_PROBE4"), setenv("MODELC_EMBED_WIDE", "1", 1);
    const int fd = mkstemp(file);
    assert(fd >= 0 && !close(fd) && !unlink(file));
    model_open(&m, argv[1]);
    moe_setup_open(&moe, &m, "data/corpora", -1);
    reference_map(&r, &m);
    hash = checked_malloc(m.file_count * sizeof(*hash));
    for (size_t i = 0; i < m.file_count; ++i) sha256_mapped(m.files[i], hash[i]);
    const size_t C = matrix_count(&m), embedding = C - 1;

    // The wide embedding measured, no probe4: one line through the origin.
    struct sensitivity plain, s;
    load(&plain, false);
    const struct moe_sensitivity *t = plain.moe;
    assert(t->embedding_wide && !t->probe4 && !t->slope);
    printf("test_moe_anchor: embedding KL %.3g at 3 bits, %.3g at 4, %.3g at 6, %.3g at 8\n", t->embedding_kl[0],
           t->embedding_kl[1], t->embedding_wide_kl[0], t->embedding_wide_kl[1]);
    assert(t->embedding_wide_kl[0] > 0 && t->embedding_wide_kl[0] < t->embedding_kl[1] / 4);
    double lo, hi;
    moe_range(&plain, &lo, &hi);
    unsigned *wide = moe_allocate(&plain, hi), *narrow = moe_allocate(&plain, lo);
    assert(wide[embedding] == (t->embedding_wide_kl[1] < t->embedding_wide_kl[0] ? 8 : 6) && narrow[embedding] == 3 && wide[0] == 4);
    assert(t->embedding_wide_kl[1] < t->embedding_wide_kl[0]);  // guards the 8-bit header zero-cap fix in quant.c:units_range
    for (size_t u = 0; u < embedding; ++u) assert(wide[u] <= 4);
    // The wide widths are options of the embedding alone.
    unsigned *head = checked_malloc(plain.count * sizeof(unsigned));
    memcpy(head, wide, plain.count * sizeof(unsigned));
    head[0] = 6;
    assert(isfinite(moe_predicted(&plain, wide)) && isnan(moe_predicted(&plain, head)));
    free(head), free(narrow);
    const double at2 = layer_kl(&plain, t->check_layer, 2);

    // A better 8-bit KL than the quantizer reaches today: the allocator takes 8 bits, at their bytes and KL.
    char *text = read_text(file, NULL), pair[96];
    snprintf(pair, sizeof(pair), " \"embedding_wide_kl\": [%.17g, %.17g],", t->embedding_wide_kl[0], t->embedding_wide_kl[0] / 16);
    rewrite(text, " \"embedding_wide_kl\": ", "\n \"probes\"", pair);
    load(&s, true);
    unsigned *eight = moe_allocate(&s, hi), *six = moe_allocate(&s, hi - 1);  // hi: every unit at its most bytes
    assert(eight[embedding] == 8 && six[embedding] == 6);
    assert(near(moe_predicted(&s, six) - moe_predicted(&s, eight), t->embedding_wide_kl[0] * 15 / 16));
    free(eight), free(six), sensitivity_free(&s);

    // A table saved before the wide widths loads with the flag off (require: a miss would exit), offering 3 and 4 bits.
    // With either flag on it is a miss.
    rewrite(text, " \"embedding_wide_kl\": ", "\n \"probes\"", "");
    fflush(stdout);
    for (int flag = 0; flag < 2; ++flag) {
        const pid_t child = fork();
        assert(child >= 0);
        if (!child) {
            if (flag) unsetenv("MODELC_EMBED_WIDE"), setenv("MODELC_MOE_PROBE4", "1", 1);
            load(&s, true), _exit(0);
        }
        int status;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
    }
    unsetenv("MODELC_EMBED_WIDE");
    load(&s, true);
    assert(!s.moe->embedding_wide && isnan(moe_predicted(&s, wide)) && layer_kl(&s, t->check_layer, 2) == at2);
    double old_hi;
    moe_range(&s, &lo, &old_hi);
    unsigned *old = moe_allocate(&s, old_hi);
    assert(old[embedding] == 4 && hi - old_hi == moe_unit_bytes(&m, embedding, 8) - moe_unit_bytes(&m, embedding, 4));
    free(old), sensitivity_free(&s);
    setenv("MODELC_EMBED_WIDE", "1", 1), setenv("MODELC_MOE_PROBE4", "1", 1);

    // A saturating layer, as Qwen4's and Inkling's: 4-bit KLs on KL = a S^0.5. The prediction passes through both probes
    // and follows the curve at 2 bits, below the line through the origin.
    char probes[MOE_ANCHORS * 32 + 32], *at = probes;
    double kl3[MOE_ANCHORS], kl4[MOE_ANCHORS];
    at += sprintf(at, " \"anchor_kl4\": [");
    for (unsigned a = 0; a < t->anchor_count; ++a) {
        const unsigned l = t->anchors[a];
        kl3[a] = t->kappa[l] * width_sum(t, l, 3), kl4[a] = kl3[a] * sqrt(width_sum(t, l, 4) / width_sum(t, l, 3));
        at += sprintf(at, "%s%.17g", a ? ", " : "", kl4[a]);
    }
    sprintf(at, "],");
    rewrite(text, "\n \"probes\"", "\n \"probes\"", probes);
    load(&s, true);
    assert(s.moe->probe4 && s.moe->slope && s.moe->embedding_wide);
    for (unsigned a = 0; a < t->anchor_count; ++a) {
        const unsigned l = t->anchors[a];
        const double kl2 = kl3[a] * sqrt(width_sum(t, l, 2) / width_sum(t, l, 3)), line = t->kappa[l] * width_sum(t, l, 2);
        assert(near(layer_kl(&s, l, 3), kl3[a] - kl4[a]) && near(layer_kl(&s, l, 2), kl2 - kl4[a]) && kl2 < 0.7 * line);
        printf("test_moe_anchor: layer %u at 2 bits: %.3g on the curve, %.3g on the line through the origin\n", l, kl2, line);
    }
    // Every expert still costs more at fewer bits, and the domain allocation takes the slopes too.
    unsigned *widths = checked_malloc(s.count * sizeof(unsigned));
    for (size_t u = C; u < s.count; ++u) {
        for (size_t v = 0; v < s.count; ++v) widths[v] = 4;
        double last = moe_predicted(&s, widths);
        for (unsigned b = 3; b >= 2; --b) {
            widths[u] = b;
            const double kl = moe_predicted(&s, widths);
            assert(t->uses[u - C] ? kl > last : kl >= last);
            last = kl;
        }
    }
    assert(s.moe->domains);
    unsigned *plan = moe_allocate(&s, (lo + hi) / 2);
    assert(isfinite(moe_predicted(&s, plan)));
    free(plan), free(widths), sensitivity_free(&s);
    // The flag off: the same file gives the line again.
    unsetenv("MODELC_MOE_PROBE4");
    load(&s, true);
    assert(!s.moe->slope && layer_kl(&s, t->check_layer, 2) == at2);
    sensitivity_free(&s);

    // Measured, not written by hand: the probes run, and the file reads back to the same predictions.
    setenv("MODELC_MOE_PROBE4", "1", 1);
    assert(!unlink(file));
    struct sensitivity measured;
    load(&measured, false), load(&s, true);
    assert(measured.moe->probes == t->probes && !memcmp(measured.moe->errors, t->errors, (plain.count - C) * EXPERT_WIDTHS * sizeof(double)));
    for (unsigned a = 0; a < t->anchor_count; ++a) {
        const double kl = measured.moe->anchor_kl4[a];
        printf("test_moe_anchor: layer %u: KL %.3g at 3 bits, %.3g at 4 (measured)\n", t->anchors[a], kl3[a], kl);
        assert(kl > 0 && kl < kl3[a] && kl == s.moe->anchor_kl4[a]);
    }
    assert(moe_predicted(&measured, wide) == moe_predicted(&s, wide));
    sensitivity_free(&measured), sensitivity_free(&s), sensitivity_free(&plain);
    unlink(file);
    char sidecar[64];
    snprintf(sidecar, sizeof(sidecar), "%s.domain-errors", file), unlink(sidecar);
    reference_close(&r);
    moe_setup_close(&moe);
    free((uint32_t *)moe.calibration.ids), free(text), free(wide), free(hash);
    model_close(&m);
    puts("test_moe_anchor: ok");
    return 0;
}
