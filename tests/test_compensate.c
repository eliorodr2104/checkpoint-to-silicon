// MODELC_COMPENSATE=1 (calibrate.c, compensated_pass; experts.c, compensate_down) on a dense or a routed MoE checkpoint:
// - unset and 0 give the same codes, and their cache records are not the compensated ones;
// - on rows that were not calibrated on, the quantized model's last hidden states are nearer the original's;
// - the codes depend neither on the threads a memory limit starts nor on how many layers came from the cache;
// - an expert no calibration token reaches keeps its down matrix.
// Usage: test_compensate MODEL
#include <assert.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/common/util.h"
#include "../src/quant/sequential.h"
#include "../src/reference/reference.h"

enum { FIT = 24, HELD = 8, TOKENS = 128 };

struct setup { struct model m; struct rows fit, held; unsigned *widths; struct expert_options options; float *original; };

// The last hidden states of the held-out rows.
static float *hidden(const struct setup *s, const struct reference *r)
{
    const size_t W = s->m.width;
    float *x = checked_malloc(HELD * TOKENS * W * sizeof(float));
    for (size_t k = 0; k < HELD; ++k) reference_embed(r, NULL, s->held.ids + k * TOKENS, TOKENS, x + k * TOKENS * W);
    for (unsigned l = 0; l < s->m.layers; ++l) {
        reference_blocks(&s->m, reference_layer(r, l), x, HELD, TOKENS, NULL);
        reference_release(r, l);
    }
    reference_final_norm(r, x, HELD * TOKENS);
    return x;
}

static double error(const struct setup *s, const struct quantized_model *q)
{
    float *x = hidden(s, &q->values);
    double e = 0, norm = 0;
    for (size_t i = 0; i < HELD * TOKENS * s->m.width; ++i) {
        const double d = x[i] - s->original[i];
        e += d * d, norm += (double)s->original[i] * s->original[i];
    }
    free(x);
    return sqrt(e / norm);
}

static struct quantized_model quantize(const struct setup *s, const char *mode, const char *cache, size_t budget)
{
    if (mode) assert(!setenv("MODELC_COMPENSATE", mode, 1));
    else assert(!unsetenv("MODELC_COMPENSATE"));
    memory_budget = budget, calibrate_cache = cache;
    struct reference r;
    struct quantized_model q;
    reference_map(&r, &s->m);
    quantize_model(&r, s->fit, s->widths, &q, NULL, s->m.experts ? &s->options : NULL);
    memory_budget = 0, calibrate_cache = NULL;
    return q;
}

static bool same(const struct quantized_model *a, const struct quantized_model *b)
{
    bool equal = a->count == b->count;
    for (size_t i = 0; equal && i < a->count; ++i)
        equal = a->packed_bytes[i] == b->packed_bytes[i] && !memcmp(a->packed[i], b->packed[i], a->packed_bytes[i]);
    return equal;
}

static unsigned records(const char *cache, bool remove)
{
    DIR *files = opendir(cache);
    unsigned count = 0;
    assert(files);
    for (struct dirent *e; (e = readdir(files));) {
        if (e->d_name[0] == '.') continue;
        ++count;
        if (remove) assert(!unlinkat(dirfd(files), e->d_name, 0));
    }
    closedir(files);
    return count;
}

// Two tokens reach at most 2 x top-k experts: the others' down matrices are rounded to nearest, not zeroed.
static void check_unseen_experts(struct setup *s)
{
    const struct model *m = &s->m;
    const size_t size = (size_t)m->expert_hidden * m->width;
    const struct rows fit = s->fit;
    s->fit = (struct rows){fit.ids, 1, 2};
    struct quantized_model q = quantize(s, "1", NULL, 0);
    struct reference r;
    reference_map(&r, m);
    float *a = checked_malloc(size * sizeof(float)), *b = checked_malloc(size * sizeof(float));
    for (unsigned e = 0; e < m->experts; ++e) {
        const float *w = reference_expert(m, reference_layer(&r, 0), e, 2, a).data;
        const float *v = reference_expert(m, reference_layer(&q.values, 0), e, 2, b).data;
        double error = 0, norm = 0;
        for (size_t i = 0; i < size; ++i) error += ((double)w[i] - v[i]) * ((double)w[i] - v[i]), norm += (double)w[i] * w[i];
        assert(error < 0.25 * norm);
    }
    s->fit = fit;
    free(a), free(b), reference_close(&r), quantized_model_free(&q);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    struct setup s = {0};
    model_open(&s.m, argv[1]);
    const size_t count = matrix_count(&s.m);
    static uint32_t ids[(FIT + HELD) * TOKENS];
    uint64_t state = 1;
    for (size_t t = 0; t < (FIT + HELD) * TOKENS; ++t) {  // a small vocabulary, so tokens repeat between the two sets
        state = state * 6364136223846793005u + 1442695040888963407u;
        ids[t] = (uint32_t)((state >> 33) % 512 * 37 % s.m.vocab);
    }
    s.fit = (struct rows){ids, FIT, TOKENS}, s.held = (struct rows){ids + FIT * TOKENS, HELD, TOKENS};
    s.widths = checked_malloc(count * sizeof(unsigned));
    for (size_t i = 0; i < count; ++i) s.widths[i] = i ? 2 : 4;
    s.options = (struct expert_options){.weighting = 1, .prior = 8, .focus = -1};
    struct reference r;
    reference_map(&r, &s.m);
    s.original = hidden(&s, &r);
    reference_close(&r);

    char cache[] = "build/compensate.XXXXXX";
    assert(mkdtemp(cache));
    struct quantized_model off = quantize(&s, NULL, cache, 0), zero = quantize(&s, "0", NULL, 0);
    assert(same(&off, &zero));
    const unsigned entries = records(cache, false);
    struct quantized_model on = quantize(&s, "1", cache, 0);
    assert(!same(&off, &on) && records(cache, false) == 2 * entries);
    const double before = error(&s, &off), after = error(&s, &on);
    printf("test_compensate: %s: held-out error of the last hidden states %.4f -> %.4f\n", argv[1], before, after);
    assert(after < before);
    struct quantized_model threads = quantize(&s, "1", NULL, (size_t)4 << 30), cached = quantize(&s, "1", cache, 0);
    assert(same(&on, &threads) && same(&on, &cached) && records(cache, false) == 2 * entries);

    // Another width in the last layer: the layers before it come from the cache, and the original catches up through them.
    s.widths[count - 1 - !s.m.tied_embeddings - (s.m.experts ? 3 : 0)] = 3;
    struct quantized_model fresh = quantize(&s, "1", NULL, 0), resumed = quantize(&s, "1", cache, 0);
    assert(!same(&on, &fresh) && same(&fresh, &resumed) && records(cache, false) == 2 * entries + 1);

    if (s.m.experts) check_unseen_experts(&s);
    struct quantized_model *all[] = {&off, &zero, &on, &threads, &cached, &fresh, &resumed};
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); ++i) quantized_model_free(all[i]);
    records(cache, true);
    assert(!rmdir(cache));
    free(s.widths), free(s.original), model_close(&s.m);
    puts("test_compensate: ok");
    return 0;
}
