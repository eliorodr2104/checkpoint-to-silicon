// Routing profile of a MoE model: per language and MoE layer, how often the reference routes to each expert over
// corpus text, and the share of routing events that the N most chosen experts of the layer take. That share is the
// hit rate of keeping those N resident, chosen on the same text (an upper bound for a static set).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../frontend/corpus.h"
#include "inkling.h"
#include "reference.h"

static int by_count(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x < y) - (x > y);
}

// counts: layers x experts. hit[j]: share of the layer's events taken by its best 1, 2, 4, ..., experts experts.
static void hit_rates(const uint64_t *counts, size_t E, double *hit, size_t n)
{
    uint64_t *sorted = checked_malloc(E * sizeof(*sorted)), total = 0, taken = 0;
    memcpy(sorted, counts, E * sizeof(*sorted));
    qsort(sorted, E, sizeof(*sorted), by_count);
    for (size_t e = 0; e < E; ++e) total += sorted[e];
    for (size_t j = 0, e = 0, best = 1; j < n; ++j, best = best * 2 < E ? best * 2 : E) {
        for (; e < best; ++e) taken += sorted[e];
        hit[j] = total ? (double)taken / total : 0;
    }
    free(sorted);
}

static void routing_inputs(const char *choices, const char *path, uint32_t *const ids[2], const size_t rows[2], size_t length,
                           char choices_hash[65], char rows_hash[65])
{
    FILE *f = fopen(path, "wx");
    check(f, "route: cannot create %s", path);
    for (size_t g = 0; g < 2; ++g)
        for (size_t row = 0; row < rows[g]; ++row) {
            fprintf(f, "%zu", length);
            for (size_t t = 0; t < length; ++t) fprintf(f, " %u", ids[g][row * length + t]);
            fputc('\n', f);
        }
    const bool ok = !ferror(f);
    check(fclose(f) == 0 && ok, "route: cannot write %s", path);
    sha256_file(choices, choices_hash);
    sha256_file(path, rows_hash);
}

static void end_profile(FILE *out, const char *ids, const char *choices_hash, const char *rows_hash)
{
    fputc('}', out);
    if (ids)
        fprintf(out, ", \"trace_inputs\": {\"encoding\": \"native-rows-v1\", \"choices_sha256\": \"%s\", "
                     "\"rows_sha256\": \"%s\"}", choices_hash, rows_hash);
    fputs("}\n", out);
}

void reference_routing(FILE *out, const struct reference *r, const char *corpora, const char *split, size_t tokens,
                       const char *trace_path, const char *trace_ids)
{
    if (r->inkling) {
        inkling_routing(out, r->inkling, corpora, split, tokens, trace_path, trace_ids);
        return;
    }
    const struct model *m = r->model;
    const size_t W = m->width, E = m->experts, K = m->experts_per_token, L = tokens < 512 ? tokens : 512;
    check(E && K && E <= 256, "route: %s has no experts (or more than 256)", m->directory);
    check(L, "route: no tokens");
    size_t n = 1;  // best-N sizes: 1, 2, 4, ..., E
    while ((size_t)1 << (n - 1) < E) ++n;
    fprintf(out, "{\"model\": \"%s\", \"split\": \"%s\", \"layers\": %u, \"experts\": %zu, \"experts_per_token\": %zu, "
                 "\"row_tokens\": %zu, \"best\": [", m->directory, split, m->layers, E, K, L);
    for (size_t j = 0; j < n; ++j) fprintf(out, "%s%zu", j ? ", " : "", (size_t)1 << j < E ? (size_t)1 << j : E);
    fputs("],\n \"languages\": {", out);
    // Both languages' rows in one layer-major sweep (each layer read once), counted per language.
    struct tokenizer *t = tokenizer_open(m->directory);
    static const char *const LANGUAGES[] = {"en", "it"};
    size_t rows[2], all = 0;
    uint32_t *ids[2];
    for (int g = 0; g < 2; ++g) {
        size_t count;
        ids[g] = corpus_tokens(t, corpora, LANGUAGES[g], split, &count);
        rows[g] = (tokens < count ? tokens : count) / L;  // consecutive rows from the start, each its own sequence
        check(rows[g], "route: corpus %s shorter than one row", LANGUAGES[g]);
        all += rows[g];
    }
    tokenizer_close(t);
    struct stream stream = stream_open(L * W * sizeof(float));
    unsigned *group = checked_malloc(all * sizeof(unsigned));
    float *x = checked_malloc(L * W * sizeof(float));
    for (size_t g = 0, row = 0; g < 2; ++g)
        for (size_t k = 0; k < rows[g]; ++k, ++row)
            reference_embed(r, NULL, ids[g] + k * L, L, x), stream_write(&stream, row, 1, x), group[row] = (unsigned)g;
    uint64_t *counts = calloc(2 * m->layers * E, sizeof(*counts));
    check(counts, "out of memory");
    uint8_t *trace = trace_path ? calloc(all * m->layers * L * K, 1) : NULL;
    check(!trace_path || trace, "out of memory");
    reference_sweep(r, &stream, all, L, counts, group, trace);
    if (trace) {
        FILE *f = fopen(trace_path, "wb");
        check(f && fwrite(trace, 1, all * m->layers * L * K, f) == all * m->layers * L * K && fclose(f) == 0, "route: cannot write %s", trace_path);
        free(trace);
    }
    stream_close(&stream);
    char choices_hash[65], rows_hash[65];
    if (trace_ids) routing_inputs(trace_path, trace_ids, ids, rows, L, choices_hash, rows_hash);
    double *hit = checked_malloc(n * sizeof(double)), *mean = checked_malloc(n * sizeof(double));
    for (int g = 0; g < 2; ++g) {
        const uint64_t *c = counts + (size_t)g * m->layers * E;
        fprintf(out, "%s\n  \"%s\": {\"tokens\": %zu, \"layers\": [", g ? "," : "", LANGUAGES[g], rows[g] * L);
        memset(mean, 0, n * sizeof(double));
        unsigned moe_layers = 0;
        for (unsigned l = 0; l < m->layers; ++l) {
            if (!model_find(m, ROLE_ROUTER, (int)l, -1)) continue;
            hit_rates(c + l * E, E, hit, n);
            fprintf(out, "%s\n   {\"layer\": %u, \"hit\": [", moe_layers++ ? "," : "", l);
            for (size_t j = 0; j < n; ++j) fprintf(out, "%s%.4f", j ? ", " : "", hit[j]), mean[j] += hit[j];
            fputs("], \"counts\": [", out);
            for (size_t e = 0; e < E; ++e) fprintf(out, "%s%llu", e ? ", " : "", (unsigned long long)c[l * E + e]);
            fputs("]}", out);
        }
        fputs("],\n   \"hit\": [", out);  // mean over MoE layers (each has the same number of events)
        for (size_t j = 0; j < n; ++j) fprintf(out, "%s%.4f", j ? ", " : "", mean[j] / moe_layers);
        fputs("]}", out);
        free(ids[g]);
    }
    end_profile(out, trace_ids, choices_hash, rows_hash);
    free(counts), free(group), free(x), free(hit), free(mean);
}

// Inkling: one layer-major sweep of both languages' rows through the 48 layer applications; counted per
// application, and per stored layer over its passes (the expert slots hold a stored layer's experts for every pass).
struct inkling_counts { uint64_t *counts; const unsigned *group; size_t L, E, K; FILE *trace; uint8_t *row; };

static void count_routes(void *context, const uint32_t *chosen, size_t T)
{
    const struct inkling_counts *c = context;
    for (size_t t = 0; t < T; ++t) {
        for (size_t j = 0; j < c->K; ++j) {
            uint32_t e = chosen[t * c->K + j];
            ++c->counts[(size_t)c->group[t / c->L] * c->E + e];
            if (c->trace) c->row[(t % c->L) * c->K + j] = (uint8_t)e;
        }
        if (c->trace && (t + 1) % c->L == 0)
            check(fwrite(c->row, c->K, c->L, c->trace) == c->L, "route: failed to write trace");
    }
}

static void routing_json(FILE *out, const char *kind, unsigned index, int pass, const uint64_t *counts, size_t E,
                         double *hit, size_t n, double *mean, bool first)
{
    hit_rates(counts, E, hit, n);
    fprintf(out, "%s\n   {\"%s\": %u, ", first ? "" : ",", kind, index);
    if (pass >= 0) fprintf(out, "\"pass\": %d, ", pass);
    fputs("\"hit\": [", out);
    for (size_t j = 0; j < n; ++j) fprintf(out, "%s%.4f", j ? ", " : "", hit[j]), mean[j] += hit[j];
    fputs("], \"counts\": [", out);
    for (size_t e = 0; e < E; ++e) fprintf(out, "%s%llu", e ? ", " : "", (unsigned long long)counts[e]);
    fputs("]}", out);
}

void inkling_routing(FILE *out, const struct inkling *k, const char *corpora, const char *split, size_t tokens,
                    const char *trace_path, const char *trace_ids)
{
    const struct model *m = k->model;
    const struct application *run = m->composition->run;
    const size_t E = m->experts, K = m->experts_per_token, L = tokens < 512 ? tokens : 512, A = inkling_applications(k);
    check(E && K && (!trace_path || E <= 256), "route: expected a routed model, up to 256 experts for a byte trace");
    check(L, "route: no tokens");
    size_t n = 1;
    while ((size_t)1 << (n - 1) < E) ++n;
    fprintf(out, "{\"model\": \"%s\", \"split\": \"%s\", \"experts\": %zu, \"experts_per_token\": %zu, "
                 "\"row_tokens\": %zu, \"trace_layout\": \"application-row-token-rank\", \"application_layers\": [",
            m->directory, split, E, K, L);
    for (unsigned a = 0; a < A; ++a) fprintf(out, "%s%u", a ? ", " : "", inkling_layer_of(k, a));
    fputs("], \"best\": [", out);
    for (size_t j = 0; j < n; ++j) fprintf(out, "%s%zu", j ? ", " : "", (size_t)1 << j < E ? (size_t)1 << j : E);
    fputs("],\n \"languages\": {", out);
    struct tokenizer *t = tokenizer_open(m->directory);
    static const char *const LANGUAGES[] = {"en", "it"};
    size_t rows[2], all = 0;
    uint32_t *ids[2];
    for (int g = 0; g < 2; ++g) {
        size_t count;
        ids[g] = corpus_tokens(t, corpora, LANGUAGES[g], split, &count);
        rows[g] = (tokens < count ? tokens : count) / L;
        check(rows[g], "route: corpus %s shorter than one row", LANGUAGES[g]);
        all += rows[g];
    }
    tokenizer_close(t);
    uint32_t *batch = checked_malloc(all * L * sizeof(uint32_t));
    unsigned *group = checked_malloc(all * sizeof(unsigned));
    for (size_t g = 0, row = 0; g < 2; ++g)
        for (size_t r = 0; r < rows[g]; ++r, ++row) memcpy(batch + row * L, ids[g] + r * L, L * sizeof(uint32_t)), group[row] = (unsigned)g;
    uint64_t *counts = calloc(2 * A * E, sizeof(*counts)), *step = calloc(2 * E, sizeof(*step));
    check(counts && step, "out of memory");
    FILE *trace = trace_path ? fopen(trace_path, "wb") : NULL;
    check(!trace_path || trace, "route: cannot open trace");
    struct inkling_counts c = {step, group, L, E, K, trace, trace ? checked_malloc(L * K) : NULL};
    const struct inkling_taps taps = {NULL, count_routes, &c};
    struct inkling_state s;
    inkling_begin(k, &s, batch, all, L);
    for (unsigned a = 0; a < A; ++a) {
        const unsigned l = inkling_layer_of(k, a);
        struct inkling_layer y;
        inkling_layer_open(k, l, &y);
        memset(step, 0, 2 * E * sizeof(*step));
        inkling_apply(k, &s, run + a, &y, &taps);
        inkling_layer_close(&y);
        model_drop_pages(m);
        for (int g = 0; g < 2; ++g) memcpy(counts + ((size_t)g * A + a) * E, step + g * E, E * sizeof(*step));
        fprintf(stderr, "route: application %u (layer %u)\n", a, l);
    }
    if (trace) check(fclose(trace) == 0, "route: failed to close trace");
    free(c.row);
    inkling_state_free(k, &s);
    char choices_hash[65], rows_hash[65];
    if (trace_ids) routing_inputs(trace_path, trace_ids, ids, rows, L, choices_hash, rows_hash);
    double *hit = checked_malloc(n * sizeof(double)), *mean = checked_malloc(n * sizeof(double));
    uint64_t *stored = checked_malloc(m->layers * E * sizeof(*stored));
    for (int g = 0; g < 2; ++g) {
        const uint64_t *cg = counts + (size_t)g * A * E;
        fprintf(out, "%s\n  \"%s\": {\"tokens\": %zu, \"applications\": [", g ? "," : "", LANGUAGES[g], rows[g] * L);
        memset(mean, 0, n * sizeof(double));
        memset(stored, 0, m->layers * E * sizeof(*stored));
        for (unsigned a = 0; a < A; ++a) {
            const unsigned l = run[a].layer;
            routing_json(out, "application", a, (int)run[a].pass - 1, cg + a * E, E, hit, n, mean, !a);
            for (size_t e = 0; e < E; ++e) stored[l * E + e] += cg[a * E + e];
        }
        fputs("],\n   \"hit\": [", out);
        for (size_t j = 0; j < n; ++j) fprintf(out, "%s%.4f", j ? ", " : "", mean[j] / A);
        fputs("],\n   \"layers\": [", out);
        memset(mean, 0, n * sizeof(double));
        for (unsigned l = 0; l < m->layers; ++l) routing_json(out, "layer", l, -1, stored + l * E, E, hit, n, mean, !l);
        fputs("],\n   \"layer_hit\": [", out);
        for (size_t j = 0; j < n; ++j) fprintf(out, "%s%.4f", j ? ", " : "", mean[j] / m->layers);
        fputs("]}", out);
        free(ids[g]);
    }
    end_profile(out, trace_ids, choices_hash, rows_hash);
    free(counts), free(step), free(group), free(batch), free(hit), free(mean), free(stored);
}
