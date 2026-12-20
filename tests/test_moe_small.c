// Test P0 (an expert pruned before routing) and T1 (ternary, base-3 in the expert file). On the tiny random
// qwen3_moe checkpoint, compare the C model and reference. Pruned experts take no calibration token, the
// proxy (per-expert output error times the layer's KL factor) predicts the probes, a model with pruned and ternary
// experts loses more than the all-4-bit one and about what the proxy says, and lower writes no extent for a pruned
// expert and the base-3 extent of a ternary one (unpacking to the codes the C model ran).
// Usage: test_moe_small TINY_QWEN3MOE_DIR
// For the standalone 30B measurement, measure MODEL OUT.json adds P0 and T1 to the baseline calibration, measures
// 3-bit on the probe layers, analyzes merges at four anchors and checks the KL proxy. The allocate command compares
// widths at fixed budgets with the baseline sensitivity table.
#include <assert.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/analysis/sensitivity.h"
#include "../src/common/json.h"
#include "../src/compile.h"
#include "../src/eval/eval.h"
#include "../src/frontend/corpus.h"
#include "../src/ir/composition.h"
#include "../src/lower/lower.h"
#include "../src/reference/inkling.h"

static double probe_of(const struct moe_sensitivity *t, const char *what)
{
    for (int i = 0; i < t->probes; ++i)
        if (strstr(t->probe[i].what, what)) {
            printf("test_moe_small: %s: KL %.4g measured, %.4g predicted\n", t->probe[i].what, t->probe[i].measured,
                   t->probe[i].predicted);
            return t->probe[i].measured / t->probe[i].predicted;
        }
    fail("no probe %s", what);
}

// C-model KL against the reference on the search panels (EN, IT), per token, quantized at widths.
static double model_kl(const struct model *m, struct moe_setup *moe, const unsigned *widths, struct quantized_model *q,
                       struct panels *panels)
{
    struct reference r;
    reference_map(&r, m);
    struct quality quality = {0};
    quality_score(&quality, panels, &r, NULL);
    quantize_model(&r, moe->calibration, widths, q, NULL, moe_options(moe, m, widths));
    quality_score(&quality, panels, NULL, &q->values);
    return (quality_kl(&quality, 0) + quality_kl(&quality, 1)) / 2;
}

static int tiny(const char *directory)
{
    setenv("MODELC_MOE_ROWS", "4", 1);
    setenv("MODELC_MOE_LOW", "3", 1);  // pruned and ternary offered, so measured on every layer
    struct model m;
    model_open(&m, directory);
    assert(m.experts == 8 && m.experts_per_token == 2);
    const size_t C = matrix_count(&m), E = m.experts, L = m.layers, F = m.expert_hidden, W = m.width;
    struct moe_setup moe;
    moe_setup_open(&moe, &m, "data/corpora", -1);
    struct reference r;
    reference_map(&r, &m);
    struct sensitivity s;
    moe_setup_measure(&moe, NULL, NULL, &r, &s);
    reference_close(&r);
    const struct moe_sensitivity *t = s.moe;
    // Ordering of the errors: pruned costs more than ternary, ternary more than 2 bits, ..., per expert.
    for (size_t i = 0; i < L * E; ++i) {
        const double *e = t->errors + i * EXPERT_WIDTHS;
        assert(e[0] > e[1] && e[1] > e[2] && e[2] > e[3] && e[3] > e[4] && e[4] > 0);
    }
    // The proxy against the probes (within 8% on the 30B cut; the tiny random model is noisier).
    const double pruned = probe_of(t, "coldest quarter pruned"), ternary = probe_of(t, "coldest quarter ternary");
    assert(pruned > 0.5 && pruned < 2 && ternary > 0.5 && ternary < 2);

    // Widths: matrices at 4; per layer its two coldest experts pruned, the next two ternary, the rest at 4.
    unsigned *rank = moe_ranks(t), *widths = checked_malloc(widths_count(&m) * sizeof(unsigned));
    unsigned *uniform = checked_malloc(widths_count(&m) * sizeof(unsigned));
    for (size_t i = 0; i < widths_count(&m); ++i) uniform[i] = widths[i] = 4;
    for (size_t i = 0; i < L * E; ++i)
        widths[C + i] = rank[i] >= E - 2 ? WIDTH_PRUNED : rank[i] >= E - 4 ? WIDTH_TERNARY : 4;
    struct panels panels;
    panels_open(&panels, directory, "data/corpora", (1u << LANGUAGES_PROSE) - 1);
    struct quantized_model q4, q;
    const double kl4 = model_kl(&m, &moe, uniform, &q4, &panels);
    quantized_model_free(&q4);
    const double kl = model_kl(&m, &moe, widths, &q, &panels);
    double predicted = 0, predicted4 = 0;
    for (size_t i = 0; i < L * E; ++i) {
        const double kappa = t->kappa[i / E];
        predicted += kappa * t->errors[i * EXPERT_WIDTHS + widths[C + i]], predicted4 += kappa * t->errors[i * EXPERT_WIDTHS + 4];
    }
    printf("test_moe_small: C-model KL %.4g (all experts at 4 bits %.4g): +%.4g against +%.4g predicted\n", kl, kl4,
           kl - kl4, predicted - predicted4);
    assert(kl > kl4 && (kl - kl4) / (predicted - predicted4) > 0.5 && (kl - kl4) / (predicted - predicted4) < 2);
    for (size_t i = 0; i < L * E; ++i) assert((widths[C + i] == WIDTH_PRUNED) == (q.expert_uses[i] == 0));

    // The pair table: measured, ordered along each matrix, and its prediction for a mixed plan against the C model's
    // KL, as for the scalar widths above.
    assert(moe_projection_supported(&m) && t->pairs);
    double pair_sum[EXPERT_PAIRS] = {0}, scalar_sum[EXPERT_WIDTHS] = {0}, mixed_predicted = 0;
    for (size_t i = 0; i < L * E; ++i) {
        for (unsigned p = 0; p < EXPERT_PAIRS; ++p) assert(isfinite(t->pairs[i * EXPERT_PAIRS + p]) && t->pairs[i * EXPERT_PAIRS + p] > 0);
        for (unsigned p = 0; p < EXPERT_PAIRS; ++p) pair_sum[p] += t->pairs[i * EXPERT_PAIRS + p];
        for (unsigned w = 0; w < EXPERT_WIDTHS; ++w) scalar_sum[w] += t->errors[i * EXPERT_WIDTHS + w];
        mixed_predicted += t->kappa[i / E] * (t->pairs[i * EXPERT_PAIRS + expert_pair_index(3, 4)] - t->errors[i * EXPERT_WIDTHS + 4]);
    }
    const double *sum = pair_sum;
    assert(sum[expert_pair_index(4, 2)] > sum[expert_pair_index(4, 3)] && sum[expert_pair_index(4, 3)] > scalar_sum[4]);
    assert(sum[expert_pair_index(2, 4)] > sum[expert_pair_index(3, 4)] && sum[expert_pair_index(3, 4)] > scalar_sum[4]);
    assert(sum[expert_pair_index(2, 3)] < scalar_sum[2] && sum[expert_pair_index(3, 2)] < scalar_sum[2]);
    unsigned *mixed = checked_malloc(widths_count(&m) * sizeof(unsigned));
    memcpy(mixed, uniform, widths_count(&m) * sizeof(unsigned));
    for (size_t i = 0; i < L * E; ++i) mixed[C + i] = expert_projection_v1(3, 4);
    struct quantized_model qm;
    const double klm = model_kl(&m, &moe, mixed, &qm, &panels);
    quantized_model_free(&qm);
    printf("test_moe_small: mixed gate/up 3 and down 4 bits: KL +%.4g against +%.4g predicted\n", klm - kl4, mixed_predicted);
    assert(klm > kl4 && (klm - kl4) / mixed_predicted > 0.4 && (klm - kl4) / mixed_predicted < 2.5);

    // Pairs with a ternary matrix lie between the ternary scalar and the other matrix's width, and one of them predicts
    // the C model's KL as the affine pair does (the same replay, one matrix at ternary).
    for (unsigned w = 2; w <= 4; ++w) {
        const unsigned up = expert_pair_index(WIDTH_TERNARY, w), down = expert_pair_index(w, WIDTH_TERNARY);
        assert(sum[up] < scalar_sum[WIDTH_TERNARY] && sum[up] > scalar_sum[w]);
        assert(sum[down] < scalar_sum[WIDTH_TERNARY] && sum[down] > scalar_sum[w]);
    }
    double ternary_predicted = 0;
    for (size_t i = 0; i < L * E; ++i) {
        mixed[C + i] = expert_projection_v1(WIDTH_TERNARY, 4);
        ternary_predicted += t->kappa[i / E] * (t->pairs[i * EXPERT_PAIRS + expert_pair_index(WIDTH_TERNARY, 4)] - t->errors[i * EXPERT_WIDTHS + 4]);
    }
    const double klt = model_kl(&m, &moe, mixed, &qm, &panels);
    quantized_model_free(&qm);
    printf("test_moe_small: ternary gate/up and down 4 bits: KL +%.4g against +%.4g predicted\n", klt - kl4, ternary_predicted);
    assert(klt > kl4 && (klt - kl4) / ternary_predicted > 0.4 && (klt - kl4) / ternary_predicted < 2.5);
    free(mixed);

    // Lower: the expected T1 extents first (lower frees the codes it writes).
    uint8_t **expected = calloc(L * E, sizeof(uint8_t *));
    const size_t extent = expert_file_bytes(&m, WIDTH_TERNARY);
    assert(extent == 2 * t1_bytes(F, W) + t1_bytes(W, F) && extent < expert_bytes(&m, 2) && expert_file_bytes(&m, WIDTH_PRUNED) == 0);
    for (size_t l = 0; l < L; ++l) {
        const uint8_t *codes = q.packed[1 + l * LAYER_MATRICES + 4];
        for (size_t e = 0; e < E; codes += expert_bytes(&m, widths[C + l * E + e]), ++e) {
            if (widths[C + l * E + e] != WIDTH_TERNARY) continue;
            uint8_t *x = expected[l * E + e] = checked_malloc(extent), *back = checked_malloc(expert_bytes(&m, 2));
            t1_pack(codes, F, W, x), t1_pack(codes + pack_bytes(F, W, 2), F, W, x + t1_bytes(F, W));
            t1_pack(codes + 2 * pack_bytes(F, W, 2), W, F, x + 2 * t1_bytes(F, W));
            t1_unpack(x, F, W, back), t1_unpack(x + t1_bytes(F, W), F, W, back + pack_bytes(F, W, 2));
            t1_unpack(x + 2 * t1_bytes(F, W), W, F, back + 2 * pack_bytes(F, W, 2));
            assert(!memcmp(back, codes, expert_bytes(&m, 2)));
            free(back);
        }
    }
    char dir[] = "build/moe-small.XXXXXX";
    assert(mkdtemp(dir));
    char *schedule = path_join(dir, "schedule.h"), *weights = path_join(dir, "weights.bin"), *experts = path_join(dir, "weights.bin.experts");
    lower(&q, schedule, weights, NULL);
    char *text = read_text(schedule, NULL), *table = strstr(text, "model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {");
    assert(table && strstr(text, "#define MODEL_EXPERT_LOW_WIDTHS 1"));
    size_t file_bytes;
    uint8_t *file = (uint8_t *)read_text(experts, &file_bytes);
    table = strchr(table, '\n');
    unsigned checked = 0;
    for (size_t l = 0; l < L; ++l)
        for (size_t e = 0; e < E; ++e) {
            size_t offset;
            unsigned width;
            table = strchr(table, '{') + (e == 0);  // a layer's row opens with "{{"
            assert(sscanf(table, "{%zu, %u}", &offset, &width) == 2);
            ++table;
            assert(width == widths[C + l * E + e]);
            if (width == WIDTH_PRUNED) assert(offset == 0);
            if (width != WIDTH_TERNARY) continue;
            assert(offset + extent <= file_bytes && !memcmp(file + offset, expected[l * E + e], extent));
            ++checked;
        }
    assert(checked == 2 * L);
    printf("test_moe_small: expert file %zu bytes: no extent for the %zu pruned experts, %u ternary extents of %zu bytes "
           "(2 bits: %zu) unpack to the C model's codes\n", file_bytes, 2 * L, checked, extent, expert_bytes(&m, 2));
    char *forward = path_join(dir, "forward.h");
    assert(!remove(forward) && !remove(schedule) && !remove(weights) && !remove(experts) && !rmdir(dir));
    free(forward);
    for (size_t i = 0; i < L * E; ++i) free(expected[i]);
    free(expected), free(text), free(file), free(schedule), free(weights), free(experts), free(rank), free(widths), free(uniform);
    panels_close(&panels);
    quantized_model_free(&q);
    sensitivity_free(&s);
    moe_setup_close(&moe);
    free((uint32_t *)moe.calibration.ids);
    model_close(&m);
    puts("test_moe_small: ok");
    return 0;
}

// ---- The 30B measurements ----

static void put(FILE *out, double x)
{
    if (isnan(x)) fputs("null", out);
    else fprintf(out, "%.9g", x);
}

static void put_array(FILE *out, const double *x, size_t n)
{
    fputc('[', out);
    for (size_t i = 0; i < n; ++i) fputs(i ? ", " : "", out), put(out, x[i]);
    fputc(']', out);
}

static unsigned env(const char *name, unsigned fallback)
{
    const char *v = getenv(name);
    return v && *v ? (unsigned)atoi(v) : fallback;
}

// Measure P0 and T1 per expert of every layer (MODELC_MOE_WIDTHS, default 3 = both), with MODELC_MOE_ROWS rows
// per language, weight^1 and prior MOE_PRIOR. Measure 3-bit at L/3 and 2L/3 to reproduce the baseline sensitivity
// sums, and analyze merges on layers 1, L/3, 2L/3, L - 1. Then run the
// probes, their KL on the held-out rows and their summed errors: on L/3 every expert at 3 bits, the coldest quarter
// pruned or ternary, the coldest half pruned (the rest at 3); on 2L/3 the first two. MODELC_LAYERS cuts the model.
static int measure(const char *directory, const char *out_path)
{
    struct model m;
    model_open(&m, directory);
    if (getenv("MODELC_LAYERS")) m.layers = env("MODELC_LAYERS", m.layers), composition_cut(m.composition, m.layers);
    const unsigned L = m.layers;
    const size_t E = m.experts, C = matrix_count(&m), WE = EXPERT_WIDTHS;
    memory_budget = (size_t)env("MODELC_MEMORY_MB", 0) << 20;
    struct rows held;
    uint8_t *language;
    size_t per_language[LANGUAGES];
    for (unsigned l = 0; l < LANGUAGES; ++l) per_language[l] = env("MODELC_MOE_ROWS", MOE_ROWS);
    struct rows c = moe_calibration(&m, "data/corpora", per_language, &held, &language);
    const unsigned probes[2] = {L / 3, 2 * L / 3}, merging[4] = {L > 1 ? 1 : 0, L / 3, 2 * L / 3, L - 1};
    unsigned *keep = calloc(L, sizeof(unsigned));
    keep[probes[1]] |= 1u << 3, keep[probes[0]] |= 1u << WIDTH_TERNARY | 1u << 3;  // (the codes stay in RAM: 0.66 GB)
    for (int i = 0; i < 4; ++i) keep[merging[i]] |= MERGE_ANALYSIS;
    uint8_t **kept = calloc(L * WE, sizeof(uint8_t *));
    double *errors = checked_malloc(L * E * WE * sizeof(double)), *residual = checked_malloc(L * sizeof(double));
    double *by_language = checked_malloc(L * E * WE * CORPUS_LANGUAGES * sizeof(double));
    double *merges = checked_malloc(L * E * MERGE_FIELDS * sizeof(double));
    for (size_t i = 0; i < L * E * MERGE_FIELDS; ++i) merges[i] = NAN;
    uint32_t *uses = calloc(L * E, sizeof(uint32_t));
    const struct expert_options o = {.weighting = 1, .prior = MOE_PRIOR, .language = language, .focus = -1,
                                     .widths = env("MODELC_MOE_WIDTHS", 3)};
    struct reference r;
    reference_map(&r, &m);
    const size_t T = held.length - 1;  // the reference's held-out top tokens first, before the measure's buffers
    uint32_t *top = checked_malloc(held.count * T * REFERENCE_TOP * sizeof(uint32_t));
    float *logp = checked_malloc(held.count * T * REFERENCE_TOP * sizeof(float));
    struct score *scores = checked_malloc(held.count * sizeof(struct score));
    reference_score_rows(&r, held.ids, held.count, held.length, scores, top, logp);
    fprintf(stderr, "measure: reference scored, footprint %.2f GB\n", memory_footprint() / 1e9);
    const double start = seconds();
    const struct expert_domains domains = {.language = language, .errors = by_language};
    measure_routed_experts(&r, c, &o, errors, NULL, NULL, uses, keep, kept, residual, NULL, &domains, merges);
    fprintf(stderr, "measure: %.0f s, footprint after %.2f GB\n", seconds() - start, memory_footprint() / 1e9);
    reference_close(&r);

    FILE *out = fopen(out_path, "w");
    check(out, "cannot write %s", out_path);
    fprintf(out, "{\"layers_measured\": %u, \"rows\": %zu, \"probes\": [", L, c.count);
    uint8_t **packed = calloc(C, sizeof(uint8_t *));
    unsigned *bits = checked_malloc(C * sizeof(unsigned)), *expert_bits = checked_malloc(L * E * sizeof(unsigned));
    for (size_t i = 0; i < C; ++i) bits[i] = 4;
    static const char *const what[4] = {"all experts at 3 bits", "coldest quarter pruned", "coldest quarter ternary",
                                        "coldest half pruned"};
    for (int p = 0, first = 1; p < 2; ++p) {
        const unsigned l = probes[p];
        if (p && probes[1] == probes[0]) break;
        uint32_t *order = checked_malloc(E * sizeof(uint32_t));  // by FP uses, coldest first (ties: lower id)
        for (size_t e = 0; e < E; ++e) order[e] = (uint32_t)e;
        for (size_t i = 1; i < E; ++i)
            for (size_t j = i; j > 0 && uses[l * E + order[j]] < uses[l * E + order[j - 1]]; --j) {
                const uint32_t x = order[j];
                order[j] = order[j - 1], order[j - 1] = x;
            }
        for (int k = 0; k < (p ? 2 : 4); ++k) {
            for (size_t i = 0; i < L * E; ++i) expert_bits[i] = 3;
            for (size_t i = 0; k && i < E / (k == 3 ? 2 : 4); ++i) expert_bits[l * E + order[i]] = k == 2 ? WIDTH_TERNARY : WIDTH_PRUNED;
            uint8_t *mixed = checked_malloc(layer_expert_bytes(&m, expert_bits + l * E, 0) + 1);
            double sum = 0;
            for (size_t e = 0, at = 0; e < E; ++e) {
                const unsigned b = expert_bits[l * E + e];
                const size_t bytes = expert_bytes(&m, b);
                if (bytes) memcpy(mixed + at, kept[l * WE + b] + e * bytes, bytes), at += bytes;
                sum += errors[(l * E + e) * WE + b];
            }
            const size_t slot = 1 + (size_t)l * LAYER_MATRICES + 4;
            packed[slot] = mixed, bits[slot] = 3;
            const double kl = moe_probe(&m, packed, bits, expert_bits, held, top, logp);
            packed[slot] = NULL, bits[slot] = 4;
            free(mixed);
            fprintf(stderr, "probe: layer %u, %s: KL %.6f nat, summed error %.6g (footprint %.2f GB)\n", l, what[k], kl, sum,
                    memory_footprint() / 1e9);
            fprintf(out, "%s\n  {\"layer\": %u, \"what\": \"%s\", \"measured\": %.9g, \"error_sum\": %.9g}", first ? "" : ",", l,
                    what[k], kl, sum);
            first = 0;
        }
        free(order);
    }
    fputs("],\n \"layers\": [", out);
    for (unsigned l = 0; l < L; ++l) {
        fprintf(out, "%s\n  {\"residual\": %.9g, \"uses\": [", l ? "," : "", residual[l]);
        for (size_t e = 0; e < E; ++e) fprintf(out, "%s%u", e ? ", " : "", uses[l * E + e]);
        fputs("],\n   \"errors\": ", out), put_array(out, errors + l * E * WE, E * WE);
        fputs(",\n   \"by_language\": ", out), put_array(out, by_language + l * E * WE * CORPUS_LANGUAGES, E * WE * CORPUS_LANGUAGES);
        fputs(",\n   \"merges\": ", out), put_array(out, merges + l * E * MERGE_FIELDS, E * MERGE_FIELDS);
        fputc('}', out);
    }
    fputs("]}\n", out);
    check(fclose(out) == 0, "cannot write %s", out_path);
    for (size_t i = 0; i < L * WE; ++i) scratch_unmap(kept[i], layer_expert_bytes(&m, NULL, (unsigned)(i % WE) + EXPERT_MIN_BITS));
    free(kept), free(keep), free(errors), free(residual), free(by_language), free(merges), free(uses), free(top), free(logp);
    free(scores), free(packed), free(bits), free(expert_bits), free(language), free((uint32_t *)c.ids), free((uint32_t *)held.ids);
    model_close(&m);
    return 0;
}

static const struct json *member(const struct json *o, const char *key)
{
    const struct json *v = json_get(o, key);
    check(v, "no \"%s\"", key);
    return v;
}

static double number(const struct json *v) { return v->type == JSON_NUMBER ? v->number : NAN; }

static int by_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Compare {2, 3, 4} bits alone, with P0, with T1, and with both. The baseline table supplies 2–4 bit errors, kappa,
// head and embedding. Report predicted KL and bytes at 12.6 GB and 10 GB, and the smallest budget at the baseline
// 12.6 GB KL. Per-panel errors use the measured P0/T1 language shares, also applying the T1 shares to 2–4 bit errors.
// An optional widths file records the 10 GB allocation for c2si lower. For layers outside a measured slice, estimate
// P0/T1 errors from the baseline 2-bit error times the MODELC_PROXY quantile (default 0.5) of the measured ratios.
// Apply the pooled T1 panel shares to those estimates.
static int allocate_mode(const char *directory, const char *m5_path, const char *measured_path, const char *widths_path)
{
    struct model m;
    model_open(&m, directory);
    const size_t E = m.experts, L = m.layers, C = matrix_count(&m), WE = EXPERT_WIDTHS, LANG = CORPUS_LANGUAGES;
    char *text_a = read_text(m5_path, NULL), *text_b = read_text(measured_path, NULL);
    const char *error = NULL;
    struct json *a = json_parse(text_a, &error), *b;
    check(a, "%s: %s", m5_path, error);
    check((b = json_parse(text_b, &error)), "%s: %s", measured_path, error);
    const struct json *la = member(a, "layers"), *lb = member(b, "layers");
    check(la->count == L && lb->count >= 1 && lb->count <= L, "allocate: tables of %zu and %zu layers for %zu", la->count,
          lb->count, L);
    const size_t measured = lb->count, na = member(la->items, "errors")->count / E;  // baseline table: widths 2-4
    double rho[2] = {0, 0}, pooled[CORPUS_LANGUAGES] = {0}, pooled_total = 0;
    if (measured < L) {  // the proxy for the layers not measured
        double *ratio = checked_malloc(2 * measured * E * sizeof(double));
        size_t n[2] = {0, 0};
        for (size_t l = 0; l < measured; ++l) {
            const struct json *ea = member(la->items + l, "errors"), *eb = member(lb->items + l, "errors");
            const struct json *lg = member(lb->items + l, "by_language");
            for (size_t e = 0; e < E; ++e) {
                const double two = number(ea->items + e * na + 2 - (WE - na));
                for (int k = 0; k < 2; ++k) {
                    const double v = number(eb->items + e * WE + k) / two;
                    if (isfinite(v)) ratio[k * measured * E + n[k]++] = v;
                }
                for (size_t g = 0; g < LANG; ++g) {
                    const double v = number(lg->items + (e * WE + WIDTH_TERNARY) * LANG + g);
                    if (isfinite(v)) pooled[g] += v, pooled_total += v;
                }
            }
        }
        const double q = getenv("MODELC_PROXY") ? atof(getenv("MODELC_PROXY")) : 0.5;
        for (int k = 0; k < 2; ++k) {
            double *r = ratio + k * measured * E;
            check(n[k], "allocate: no measured %s errors for the proxy", k ? "ternary" : "pruned");
            qsort(r, n[k], sizeof(double), by_double);
            rho[k] = r[(size_t)(q * (n[k] - 1))];
            printf("allocate: %s / 2-bit error on %zu measured experts: quartiles %.3f %.3f %.3f; proxy for layers %zu-%zu: "
                   "%.3f (quantile %.2f)\n", k ? "T1" : "P0", n[k], r[n[k] / 4], r[n[k] / 2], r[3 * n[k] / 4], measured, L - 1,
                   rho[k], q);
        }
        free(ratio);
    }
    struct sensitivity s = {0};
    s.count = C + L * E;
    struct moe_sensitivity *t = s.moe = calloc(1, sizeof(*t));
    t->model = &m, t->layers = (unsigned)L, t->experts = (unsigned)E;
    t->errors = checked_malloc(L * E * WE * sizeof(double)), t->kappa = checked_malloc(L * sizeof(double));
    t->uses = checked_malloc(L * E * sizeof(uint32_t));
    double *share = checked_malloc(L * E * LANG * sizeof(double)), *language = checked_malloc(L * E * WE * LANG * sizeof(double));
    for (int k = 0; k < 2; ++k)
        t->head_kl[k] = number(member(a, "head_kl")->items + k), t->embedding_kl[k] = number(member(a, "embedding_kl")->items + k);
    double worst = 0;  // compare these 3-bit errors with the baseline table
    for (size_t l = 0; l < L; ++l) {
        const struct json *x = la->items + l, *ea = member(x, "errors");
        t->kappa[l] = number(member(x, "kappa"));
        if (l >= measured) {  // proxy
            for (size_t e = 0; e < E; ++e) {
                t->uses[l * E + e] = (uint32_t)number(member(x, "uses")->items + e);
                double *w = t->errors + (l * E + e) * WE;
                for (unsigned k = 2; k < WE; ++k) w[k] = number(ea->items + e * na + k - (WE - na));
                w[WIDTH_PRUNED] = rho[0] * w[2], w[WIDTH_TERNARY] = rho[1] * w[2];
                for (size_t g = 0; g < LANG; ++g) {
                    share[(l * E + e) * LANG + g] = pooled_total > 0 ? pooled[g] / pooled_total : 1.0 / LANG;
                    for (unsigned k = 0; k < WE; ++k) language[((l * E + e) * WE + k) * LANG + g] = w[k] * share[(l * E + e) * LANG + g];
                }
            }
            continue;
        }
        const struct json *y = lb->items + l, *eb = member(y, "errors"), *lg = member(y, "by_language");
        for (size_t e = 0; e < E; ++e) {
            t->uses[l * E + e] = (uint32_t)number(member(x, "uses")->items + e);
            double *w = t->errors + (l * E + e) * WE;
            for (unsigned k = 0; k < WE; ++k) {
                w[k] = k >= 2 ? number(ea->items + e * na + k - (WE - na)) : number(eb->items + e * WE + k);
                const double mine = number(eb->items + e * WE + k);
                if (k >= 2 && !isnan(mine)) worst = fmax(worst, fabs(mine / w[k] - 1));
            }
            const double *from = NULL;  // the shares: T1's split, else P0's
            double split[CORPUS_LANGUAGES], total = 0;
            for (int src = WIDTH_TERNARY; src >= WIDTH_PRUNED && !from; --src) {
                total = 0;
                for (size_t g = 0; g < LANG; ++g) total += split[g] = number(lg->items + (e * WE + src) * LANG + g);
                if (!isnan(total) && total > 0) from = split;
            }
            for (size_t g = 0; g < LANG; ++g) share[(l * E + e) * LANG + g] = from ? split[g] / total : 1.0 / LANG;
            for (unsigned k = 0; k < WE; ++k)
                for (size_t g = 0; g < LANG; ++g)
                    language[((l * E + e) * WE + k) * LANG + g] = k < 2 ? number(lg->items + (e * WE + k) * LANG + g)
                                                                        : w[k] * share[(l * E + e) * LANG + g];
        }
    }
    printf("allocate: 3-bit errors against the baseline table: largest relative difference %.3g\n", worst);
    // MODELC_P0_SCALE: the pruned errors times this (the probes' measured / predicted KL against the 3-bit probe's).
    const double p0_scale = getenv("MODELC_P0_SCALE") ? atof(getenv("MODELC_P0_SCALE")) : 1;
    for (size_t i = 0; p0_scale != 1 && i < L * E; ++i) {
        t->errors[i * WE + WIDTH_PRUNED] *= p0_scale;
        for (size_t g = 0; g < LANG; ++g) language[(i * WE + WIDTH_PRUNED) * LANG + g] *= p0_scale;
    }
    if (p0_scale != 1) printf("allocate: pruned errors x%.3f\n", p0_scale);
    const double prefix = getenv("MODELC_MOE_PREFIX") ? atof(getenv("MODELC_MOE_PREFIX")) : 3.0 * (1 << 30);
    t->streamed = (unsigned)fmin(E, prefix / (L * moe_unit_bytes(&m, C, 3)));
    printf("allocate: ternary past rank %u of %zu per layer (prefix %.2f GiB), fixed bytes %.0f\n", t->streamed, E,
           prefix / (1 << 30), moe_fixed_bytes(&m));
    // Compare KL probes to estimates with the baseline kappa.
    const struct json *probes = member(b, "probes");
    for (size_t i = 0; i < probes->count; ++i) {
        const struct json *p = probes->items + i;
        const unsigned l = (unsigned)number(member(p, "layer"));
        const double kl = number(member(p, "measured")), predicted = t->kappa[l] * number(member(p, "error_sum"));
        printf("probe: layer %u, %-24s KL %.6f measured, %.6f predicted (x%.3f)\n", l, json_string(p, "what", ""), kl,
               predicted, predicted / kl);
    }
    // (31) merging on the layers that have the analysis, at equal bytes. (a) one expert for two: e's tokens served by its
    // partner c saves e's extent as P0 does, so it competes with P0's error. (b) c as a shared base plus a low-bit delta
    // for e: a 2-bit (ternary) delta costs Q2's (T1's) bytes with an error of about r x Q2's (T1's), r = |W_e - P W_c|^2
    // / |W_e|^2 (a grid's error scales with the energy it quantizes), so it beats them iff r < 0.95. The margin rule:
    // Build a candidate only below 0.95x the alternative’s error. Partners are taken as
    // kept at their width (a partner pruned itself would chain); count it when merging ever wins.
    for (size_t l = 0; l < measured; ++l) {
        const struct json *mg = member(lb->items + l, "merges");
        if (isnan(number(mg->items + 1))) continue;
        size_t wins_a = 0, wins_b = 0, n = 0;
        double *ratio_a = checked_malloc(3 * E * sizeof(double)), *rho = ratio_a + E, *r = rho + E;
        for (size_t e = 0; e < E; ++e) {
            const double *w = t->errors + (l * E + e) * WE, a = number(mg->items + e * MERGE_FIELDS + 2);
            if (isnan(a) || !(w[WIDTH_PRUNED] > 0)) continue;
            ratio_a[n] = a / w[WIDTH_PRUNED], rho[n] = number(mg->items + e * MERGE_FIELDS + 1);
            r[n] = number(mg->items + e * MERGE_FIELDS + 3);
            wins_a += ratio_a[n] < 0.95, wins_b += r[n] < 0.95, ++n;
        }
        if (n) {
            qsort(ratio_a, n, sizeof(double), by_double), qsort(rho, n, sizeof(double), by_double), qsort(r, n, sizeof(double), by_double);
            printf("merge: layer %zu, %zu experts: (a) merge / P0 error median %.3f (best %.3f), below 0.95 for %zu; rho^2 median %.3f "
                   "(best %.3f); (b) residual r median %.3f (best %.3f), below 0.95 for %zu\n", l, n, ratio_a[n / 2], ratio_a[0], wins_a,
                   rho[n / 2], rho[n - 1], r[n / 2], r[0], wins_b);
        }
        free(ratio_a);
    }
    static const char *const names[4] = {"{2,3,4}", "{P0,2,3,4}", "{T1,2,3,4}", "{P0,T1,2,3,4}"};
    double target = 0;
    for (unsigned offered = 0; offered < 4; ++offered) {
        t->offered = offered;
        const double budgets[2] = {12.6e9, 10e9};
        for (int k = 0; k < 2; ++k) {
            unsigned *widths = moe_allocate(&s, budgets[k] - moe_fixed_bytes(&m));
            double bytes = moe_fixed_bytes(&m), panel[CORPUS_LANGUAGES] = {0};
            unsigned count[5] = {0};
            for (size_t u = 0; u < s.count; ++u) {
                bytes += moe_unit_bytes(&m, u, widths[u]);
                if (u < C) continue;
                ++count[widths[u]];
                for (size_t g = 0; g < LANG; ++g)  // per token of that language: x languages
                    panel[g] += t->kappa[(u - C) / E] * LANG * language[((u - C) * WE + widths[u]) * LANG + g];
            }
            const double kl = moe_predicted(&s, widths);
            if (!offered && !k) target = kl;
            printf("%-14s %5.1f GB: %.3f GB, predicted KL %.5f; experts P0 %u, T1 %u, 2: %u, 3: %u, 4: %u; panels", names[offered],
                   budgets[k] / 1e9, bytes / 1e9, kl, count[0], count[1], count[2], count[3], count[4]);
            const double vocabulary = t->head_kl[widths[0] - 3] + t->embedding_kl[widths[C - 1] - 3];
            for (size_t g = 0; g < LANG; ++g) printf(" %s %.4f", language_names[g], panel[g] + vocabulary);
            printf("\n");
            if (widths_path && offered == 3 && k == 1) {
                FILE *out = fopen(widths_path, "w");
                check(out, "cannot write %s", widths_path);
                fputc('{', out);
                widths_json(out, &m, widths, &s);
                fputs("\n}\n", out);
                fclose(out);
            }
            free(widths);
        }
        double lo = moe_fixed_bytes(&m) + moe_min_bytes(&s), hi = 13e9;  // the smallest budget at the baseline predicted KL
        for (int i = 0; i < 40; ++i) {
            const double mid = (lo + hi) / 2;
            unsigned *widths = moe_allocate(&s, mid - moe_fixed_bytes(&m));
            if (moe_predicted(&s, widths) <= target) hi = mid;
            else lo = mid;
            free(widths);
        }
        printf("%-14s at the baseline predicted KL %.5f: %.3f GB\n", names[offered], target, hi / 1e9);
    }
    json_free(a), json_free(b), free(text_a), free(text_b), free(share), free(language);
    sensitivity_free(&s);
    model_close(&m);
    return 0;
}

static int calibration(char *tokenizer_directory)
{
    const char *names[LANGUAGES][2] = {
        {"wiki-train.txt", "wiki-valid.txt"}, {"it-train.conllu", "it-dev.conllu"}, {"code-train.txt", "code-valid.txt"},
        {"math-train.txt", "math-valid.txt"}, {"reasoning-train.txt", "reasoning-valid.txt"}
    };
    char directory[] = "build/calibration.XXXXXX";
    assert(mkdtemp(directory));
    for (unsigned l = 0; l < LANGUAGES; ++l)
        for (unsigned split = 0; split < 2; ++split) {
            char *path = path_join(directory, names[l][split]);
            FILE *f = fopen(path, "w");
            assert(f);
            const unsigned lines = l == 1 && !split ? 16000 : 256;  // leave free rows among Italian's train gate rows
            for (unsigned i = 0; i < lines; ++i)
                fprintf(f, "%s%s sample %05u: id, date and text.\n", l == 1 ? "# text = " : "", language_names[l], i);
            assert(!fclose(f));
            free(path);
        }

    struct composition c = {0};
    struct model m = {.directory = tokenizer_directory, .composition = &c};
    struct moe_setup baseline;
    setenv("MODELC_MOE_ROWS", "2", 1);
    unsetenv("MODELC_MOE_CALIBRATION_BOOST");
    moe_setup_open(&baseline, &m, directory, -1);
    assert(baseline.calibration.count == 2 * LANGUAGES && baseline.calibration.length == MOE_ROW && !baseline.boost_panel);
    const char *const option[] = {"code:2", "reasoning:3"};
    const unsigned selected[] = {2, 4};
    const size_t row_bytes = MOE_ROW * sizeof(uint32_t);
    for (unsigned k = 0; k < sizeof(option) / sizeof(*option); ++k) {
        const unsigned factor = k + 2;
        struct moe_setup boosted;
        setenv("MODELC_MOE_CALIBRATION_BOOST", option[k], 1);
        moe_setup_open(&boosted, &m, directory, -1);
        assert(boosted.boost_factor == factor && !strcmp(boosted.boost_panel, language_names[selected[k]]));
        assert(boosted.calibration.count == 2 * (LANGUAGES - 1 + factor) && boosted.calibration.length == MOE_ROW);
        assert(!memcmp(baseline.heldout.ids, boosted.heldout.ids, LANGUAGES * MOE_HELD * row_bytes));
        assert(boosted.options.focus == -1);
        size_t at = 0;
        for (unsigned l = 0; l < LANGUAGES; ++l) {
            const unsigned stride = l == selected[k] ? factor : 1;
            for (unsigned i = 0; i < 2 * stride; ++i) assert(boosted.language[at + i] == l);
            for (unsigned i = 0; i < 2; ++i)
                assert(!memcmp(baseline.calibration.ids + (2 * l + i) * MOE_ROW,
                               boosted.calibration.ids + (at + i * stride) * MOE_ROW, row_bytes));
            if (stride > 1)
                assert(memcmp(boosted.calibration.ids + at * MOE_ROW, boosted.calibration.ids + (at + 1) * MOE_ROW, row_bytes));
            at += 2 * stride;
        }
        free((void *)boosted.calibration.ids);
        moe_setup_close(&boosted);
    }
    free((void *)baseline.calibration.ids);
    moe_setup_close(&baseline);
    for (unsigned l = 0; l < LANGUAGES; ++l)
        for (unsigned split = 0; split < 2; ++split) {
            char *path = path_join(directory, names[l][split]);
            assert(!unlink(path));
            free(path);
        }
    assert(!rmdir(directory));
    puts("test_moe_small: selected train rows increased; baseline rows and held-out rows match bit for bit");
    return 0;
}

static int calibration_storage(const char *directory)
{
    enum { ROWS = 4, TOKENS = 48 };
    char cache[] = "build/calibration-storage.XXXXXX";
    assert(mkdtemp(cache));
    struct model m;
    model_open(&m, directory);
    assert(m.composition->loop.passes && m.composition->residual.kind != RESIDUAL_SUM);
    uint32_t ids[ROWS * TOKENS];
    for (size_t t = 0; t < ROWS * TOKENS; ++t) ids[t] = (uint32_t)((19 * t + 3) % m.vocab);
    const struct rows rows = {ids, ROWS, TOKENS};
    unsigned *widths = checked_malloc(matrix_count(&m) * sizeof(*widths));
    for (size_t i = 0; i < matrix_count(&m); ++i) widths[i] = 4;

    struct reference r;
    struct quantized_model baseline;
    const size_t budget = memory_budget;
    const char *saved_cache = calibrate_cache;
    memory_budget = 0, calibrate_cache = cache;
    reference_map(&r, &m);
    quantize_model(&r, rows, widths, &baseline, NULL, NULL);
    struct stat cold, warm;
    assert(!stat(cache, &cold));

    memory_budget = 512u << 10;  // force activation spill and bounded hashing of the tiny checkpoint
    for (unsigned cached = 0; cached < 2; ++cached) {
        calibrate_cache = cached ? cache : NULL;
        reference_map(&r, &m);
        struct inkling_state state;
        inkling_begin(r.inkling, &state, rows.ids, rows.count, rows.length);
        assert(state.carry.mapped_bytes == ROWS * TOKENS * m.width * sizeof(float));
        carry_free(&state.carry);
        struct quantized_model q;
        quantize_model(&r, rows, widths, &q, NULL, NULL);
        assert(q.count == baseline.count);
        for (size_t i = 0; i < q.count; ++i) {
            assert(q.packed_bytes[i] == baseline.packed_bytes[i]);
            assert(!memcmp(q.packed[i], baseline.packed[i], q.packed_bytes[i]));
        }
        assert(!memcmp(q.expert_uses, baseline.expert_uses, (size_t)m.layers * m.experts * sizeof(*q.expert_uses)));
        quantized_model_free(&q);
    }
    assert(!stat(cache, &warm) && cold.st_mtimespec.tv_sec == warm.st_mtimespec.tv_sec
           && cold.st_mtimespec.tv_nsec == warm.st_mtimespec.tv_nsec);
    quantized_model_free(&baseline);
    model_close(&m);
    free(widths);
    memory_budget = budget, calibrate_cache = saved_cache;

    DIR *files = opendir(cache);
    assert(files);
    unsigned entries = 0;
    for (struct dirent *entry; (entry = readdir(files));) {
        if (entry->d_name[0] == '.') continue;
        assert(!unlinkat(dirfd(files), entry->d_name, 0));
        ++entries;
    }
    assert(entries > 2 && !closedir(files) && !rmdir(cache));
    puts("test_moe_small: file-backed calibration and cache reload preserve packed weights and routing counts");
    return 0;
}

static int measurement_storage(const char *directory)
{
    enum { ROWS = 4, TOKENS = 48 };
    struct model m;
    model_open(&m, directory);
    struct reference r;
    reference_map(&r, &m);
    assert(r.inkling && m.composition->loop.passes > 1);
    uint32_t ids[ROWS * TOKENS];
    for (size_t t = 0; t < ROWS * TOKENS; ++t) ids[t] = (uint32_t)((19 * t + 3) % m.vocab);
    const struct rows c = {ids, ROWS, TOKENS};
    const size_t units = (size_t)m.layers * m.experts;
    unsigned *wanted = checked_malloc(m.layers * sizeof(*wanted));
    for (unsigned l = 0; l < m.layers; ++l) wanted[l] = 1u << WIDTH_PRUNED | 1u << WIDTH_TERNARY | 1u << 2 | 1u << 3 | 1u << 4;
    uint32_t *uses[2];
    double *errors[2], *pairs[2], *residual[2];
    for (unsigned turn = 0; turn < 2; ++turn) {
        memory_budget = turn ? 512u << 10 : 0;
        uses[turn] = calloc(units, sizeof(*uses[turn]));
        assert(uses[turn]);
        errors[turn] = checked_malloc(units * EXPERT_WIDTHS * sizeof(*errors[turn]));
        pairs[turn] = checked_malloc(units * EXPERT_PAIRS * sizeof(*pairs[turn]));
        residual[turn] = checked_malloc(m.layers * sizeof(*residual[turn]));
        measure_applied_experts(&r, c, wanted, errors[turn], pairs[turn], uses[turn], NULL, NULL, residual[turn], NULL, NULL, NULL);
    }
    assert(!memcmp(uses[0], uses[1], units * sizeof(*uses[0])));
    assert(!memcmp(errors[0], errors[1], units * EXPERT_WIDTHS * sizeof(*errors[0])));
    assert(!memcmp(residual[0], residual[1], m.layers * sizeof(*residual[0])));
    assert(!memcmp(pairs[0], pairs[1], units * EXPERT_PAIRS * sizeof(*pairs[0])));
    // The pairs lie between the scalar widths along each matrix, summed over the experts.
    double pair_sum[EXPERT_PAIRS] = {0}, scalar_sum[EXPERT_WIDTHS] = {0};
    for (size_t i = 0; i < units; ++i) {
        for (unsigned p = 0; p < EXPERT_PAIRS; ++p) assert(isfinite(pairs[0][i * EXPERT_PAIRS + p]) && pairs[0][i * EXPERT_PAIRS + p] >= 0);
        for (unsigned p = 0; p < EXPERT_PAIRS; ++p) pair_sum[p] += pairs[0][i * EXPERT_PAIRS + p];
        for (unsigned w = 1; w <= 4; ++w) scalar_sum[w] += errors[0][i * EXPERT_WIDTHS + w];
    }
    assert(pair_sum[expert_pair_index(4, 2)] > scalar_sum[4] && pair_sum[expert_pair_index(2, 4)] > scalar_sum[4]);
    assert(pair_sum[expert_pair_index(4, 2)] < scalar_sum[2] + scalar_sum[4] && pair_sum[expert_pair_index(2, 4)] < scalar_sum[2] + scalar_sum[4]);
    // A ternary projection with a 4-bit partner costs more error than all 4-bit, but less than both errors added.
    for (unsigned p = EXPERT_AFFINE_PAIRS; p < EXPERT_PAIRS; ++p) assert(expert_pair_ternary(p) && pair_sum[p] > scalar_sum[4]);
    assert(pair_sum[expert_pair_index(WIDTH_TERNARY, 4)] < scalar_sum[WIDTH_TERNARY] + scalar_sum[4]);
    assert(pair_sum[expert_pair_index(4, WIDTH_TERNARY)] < scalar_sum[WIDTH_TERNARY] + scalar_sum[4]);
    for (unsigned i = 0; i < 2; ++i) free(uses[i]), free(errors[i]), free(pairs[i]), free(residual[i]);
    free(wanted);
    reference_close(&r);
    model_close(&m);
    puts("test_moe_small: parked carry and reclaimed sensitivity scratch preserve pooled errors, residuals and routes");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2) return tiny(argv[1]);
    if (argc == 3 && !strcmp(argv[1], "calibration")) return calibration(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "calibration-storage")) return calibration_storage(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "measurement-storage")) return measurement_storage(argv[2]);
    if (argc == 4 && !strcmp(argv[1], "measure")) return measure(argv[2], argv[3]);
    if ((argc == 5 || argc == 6) && !strcmp(argv[1], "allocate")) return allocate_mode(argv[2], argv[3], argv[4], argc == 6 ? argv[5] : NULL);
    fputs("usage: test_moe_small TINY_QWEN3MOE_DIR\n"
          "       test_moe_small calibration TINY_TOKENIZER_DIR\n"
          "       test_moe_small calibration-storage TINY_INKLING_DIR\n"
          "       test_moe_small measurement-storage TINY_INKLING_DIR\n"
          "       test_moe_small measure MODEL_DIR OUT.json\n"
          "       test_moe_small allocate MODEL_DIR BASELINE.json MEASURED.json [WIDTHS.json]\n", stderr);
    return 2;
}
