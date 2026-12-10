#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/analysis/sensitivity.h"
#include "../src/compile.h"
#include "../src/eval/eval.h"
#include "../src/ir/composition.h"
#include "../src/quant/sequential.h"

static void check_proxy(const struct sensitivity *s, const unsigned *widths, const char *proxy)
{
    char *text = NULL;
    size_t size = 0;
    FILE *out = open_memstream(&text, &size);
    assert(out);
    moe_json(out, s, widths);
    assert(!fclose(out) && size);
    char field[128];
    snprintf(field, sizeof(field), "\"proxy\": \"%s\"", proxy);
    assert(strstr(text, field));
    free(text);
}

static double plan_bytes(const struct model *m, const unsigned *widths)
{
    double bytes = 0;
    for (size_t i = 0; i < widths_count(m); ++i) bytes += moe_unit_bytes(m, i, widths[i]);
    return bytes;
}

#include <sys/wait.h>

// The plan JSON of widths, in a string (the "bits" object is not needed here: a model with no matrices but the units).
static char *plan_text(const struct model *m, const unsigned *plan)
{
    char *text = NULL;
    size_t size = 0;
    FILE *out = open_memstream(&text, &size);
    assert(out);
    fputc('{', out);
    widths_json(out, m, plan, NULL);
    fputc('}', out);
    assert(!fclose(out));
    return text;
}

static char *write_plan(const char *text, char *path)
{
    const int fd = mkstemp(path);
    assert(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text) && !close(fd));
    return path;
}

static unsigned *read_text_widths(const struct model *m, const char *text)
{
    char path[] = "build/projection-plan.XXXXXX";
    unsigned *loaded = read_widths(m, write_plan(text, path));
    assert(!unlink(path));
    return loaded;
}

// Whether a plan text is refused (parse_widths fails and exits): in a child, with its message hidden.
static bool refused(const struct model *m, const char *text)
{
    char path[] = "build/projection-plan.XXXXXX";
    write_plan(text, path);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        assert(freopen("/dev/null", "w", stderr));
        free(read_widths(m, path));
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && !unlink(path));
    return !WIFEXITED(status) || WEXITSTATUS(status) != 0;
}

// Plan versions: an affine projection keeps version 1 and its counts; a ternary matrix in either position needs 2.
static void check_plan_versions(const struct model *m, const unsigned *baseline, size_t units, size_t core)
{
    unsigned plan[8];
    assert(units <= 8);
    memcpy(plan, baseline, units * sizeof(*plan));
    plan[core] = expert_projection_v1(2, 3), plan[core + 1] = expert_projection_v1(4, 2);
    char *affine = plan_text(m, plan);
    assert(strstr(affine, "\"expert_projection_version\": 1,") && strstr(affine, "\"projection_v1\": 2,"));
    assert(!strstr(affine, "projection_v2") && !strstr(affine, "\"expert_projection_version\": 2"));
    unsigned *back = read_text_widths(m, affine);
    assert(!memcmp(back, plan, units * sizeof(*plan)));
    free(back), free(affine);

    plan[core] = expert_projection_v1(WIDTH_TERNARY, 3), plan[core + 1] = expert_projection_v1(3, WIDTH_TERNARY);
    plan[core + 2] = expert_projection_v1(2, 3);
    char *ternary = plan_text(m, plan);
    assert(strstr(ternary, "\"expert_projection_version\": 2,") && strstr(ternary, "\"projection_v2\": 2, ")
           && strstr(ternary, "\"projection_v1\": 1, "));
    assert(strstr(ternary, "{\"gate\": 1, \"up\": 1, \"down\": 3}") && strstr(ternary, "{\"gate\": 3, \"up\": 3, \"down\": 1}"));
    back = read_text_widths(m, ternary);
    assert(!memcmp(back, plan, units * sizeof(*plan)));
    free(back);
    // The same plan under version 1 is refused, and so is a ternary pair with unequal gate and up.
    char *old = strdup(ternary), *at = strstr(old, "\"expert_projection_version\": 2");
    assert(at);
    at[strlen("\"expert_projection_version\": ")] = '1';
    assert(refused(m, old));
    char *unequal = strdup(ternary), *up = strstr(unequal, "\"up\": 1");
    assert(up);
    up[strlen("\"up\": ")] = '2';
    assert(refused(m, unequal));
    free(old), free(unequal), free(ternary);
}

static void check_projection_candidates(void)
{
    enum { CORE = 3, E = 4, UNITS = CORE + E };
    struct tensor stacked = {0};
    struct binding row[SLOT_COUNT] = {[SLOT_EXPERT_GATE_UP - SLOT_ROUTER] = {.tensor = &stacked}};
    struct binding *binding[1] = {row};
    unsigned kind[1] = {0};
    struct op moe_op = {.tech = TECH_MOE, .p.moe = {.score = SCORE_SIGMOID, .experts = E, .hidden = 512}};
    struct block block = {.ops = &moe_op, .count = 1};
    struct matrix_entry matrices[CORE] = {{.label = "head", .layer = -1},
        {.label = "0.experts", .layer = 0, .binding = row + SLOT_EXPERT_GATE_UP - SLOT_ROUTER},
        {.label = "embedding", .layer = -1}};
    struct composition c = {.checkpoint_layout = CHECKPOINT_LOOPED_TEXT_V1, .layers = 1, .matrix_count = CORE,
        .matrices = matrices, .block_of = kind, .blocks = &block, .block_count = 1, .bindings = binding};
    struct model m = {.layers = 1, .experts = E, .expert_hidden = 512, .width = 512, .vocab = 256, .composition = &c};
    double pooled[E * EXPERT_WIDTHS];
    struct moe_sensitivity moe = {.model = &m, .layers = 1, .experts = E, .errors = pooled};
    struct sensitivity s = {.count = UNITS, .moe = &moe};
    const unsigned baseline[UNITS] = {4,4,4,2,3,2,3};
    const double room = plan_bytes(&m, baseline);
    uint64_t routes[LANGUAGES * E];
    const size_t rows[LANGUAGES] = {2,2,2,2,2};
    double parts[E * EXPERT_WIDTHS * LANGUAGES];
    const double signal[LANGUAGES][E] = {{12, 1, 5, 2}, {12, 1, 5, 2}, {4, 3, 10, 1},
                                         {30, 2, 20, 1}, {30, 2, 20, 1}};
    for (size_t i = 0; i < E * EXPERT_WIDTHS; ++i) pooled[i] = i % EXPERT_WIDTHS == 2 ? 10 : 1;
    for (size_t i = 0; i < E * EXPERT_WIDTHS * LANGUAGES; ++i) parts[i] = NAN;
    for (unsigned g = 0; g < LANGUAGES; ++g)
        for (size_t e = 0; e < E; ++e) {
            routes[g * E + e] = g == 4 ? 1 : 32;
            parts[(e * EXPERT_WIDTHS + 2) * LANGUAGES + g] = signal[g][e] + 1;
            if (g != 3) parts[(e * EXPERT_WIDTHS + 3) * LANGUAGES + g] = 1;
        }
    struct moe_projection_candidate proposals[LANGUAGES];
    size_t expert_bytes;
    moe_domain_uses(&moe, rows, routes);
    assert(!moe_projection_candidates(&s, baseline, room, proposals, &expert_bytes));
    moe_domain_errors(&moe, rows, routes, parts);
    assert(!moe_projection_candidates(&s, baseline, room - 1, proposals, &expert_bytes));
    const size_t n = moe_projection_candidates(&s, baseline, room, proposals, &expert_bytes);
    assert(n == 2 && proposals[0].expert == 0 && proposals[0].trade == 1 && proposals[0].domains == 3);
    assert(proposals[1].expert == 2 && proposals[1].trade == 3 && proposals[1].domains == 4);
    assert(expert_bytes == 2 * (moe_unit_bytes(&m, CORE, 2) + moe_unit_bytes(&m, CORE, 3)));
    for (size_t i = 0; i < n; ++i) {
        unsigned plan[UNITS];
        memcpy(plan, baseline, sizeof(plan));
        plan[CORE + proposals[i].expert] = expert_projection_v1(2, 3);
        plan[CORE + proposals[i].trade] = expert_projection_v1(3, 2);
        assert(plan_bytes(&m, plan) == room);
        char path[] = "build/projection-plan.XXXXXX";
        int fd = mkstemp(path);
        assert(fd >= 0);
        FILE *out = fdopen(fd, "w");
        assert(out);
        fputc('{', out);
        widths_json(out, &m, plan, NULL);
        fputc('}', out);
        assert(!fclose(out));
        unsigned *loaded = read_widths(&m, path);
        assert(!memcmp(plan, loaded, sizeof(plan)));
        free(loaded);
        assert(!unlink(path));
    }
    check_plan_versions(&m, baseline, UNITS, CORE);

    m.width = 64, m.expert_hidden = moe_op.p.moe.hidden = 32;
    assert(moe_projection_candidates(&s, baseline, plan_bytes(&m, baseline), proposals, &expert_bytes) == 2);
    assert(proposals[0].expert == 0 && proposals[0].trade == SIZE_MAX);
    assert(proposals[1].expert == 2 && proposals[1].trade == SIZE_MAX);

    // The down-width exchange preserves the aligned bytes at this shape,
    // but neither the scalar nor projected extents have room for the layout record.
    m.width = 512, m.expert_hidden = moe_op.p.moe.hidden = 2816;
    const unsigned raised = expert_projection_v1(2, 3), lowered = expert_projection_v1(3, 2);
    assert(!expert_layout_padding(expert_file_bytes(&m, 2)) && !expert_layout_padding(expert_file_bytes(&m, 3)));
    assert(!expert_layout_padding(expert_file_bytes(&m, raised)) && !expert_layout_padding(expert_file_bytes(&m, lowered)));
    assert(moe_unit_bytes(&m, CORE, 2) + moe_unit_bytes(&m, CORE, 3)
           == moe_unit_bytes(&m, CORE, raised) + moe_unit_bytes(&m, CORE, lowered));
    assert(!moe_projection_candidates(&s, baseline, plan_bytes(&m, baseline), proposals, &expert_bytes));

    // At this real-sized geometry, exchanging 3- and 4-bit down projections adds one aligned page.
    m.width = 2304, m.expert_hidden = moe_op.p.moe.hidden = 1152;
    const unsigned unbalanced[UNITS] = {4,4,4,3,4,3,4};
    for (unsigned g = 0; g < 3; ++g)
        for (size_t e = 0; e < E; ++e) {
            parts[(e * EXPERT_WIDTHS + 3) * LANGUAGES + g] = signal[g][e] + 1;
            parts[(e * EXPERT_WIDTHS + 4) * LANGUAGES + g] = 1;
        }
    moe_domain_errors(&moe, rows, routes, parts);
    assert(!moe_projection_candidates(&s, unbalanced, plan_bytes(&m, unbalanced), proposals, &expert_bytes));
    moe_op.p.moe.score = SCORE_SOFTMAX;
    assert(!moe_projection_candidates(&s, baseline, plan_bytes(&m, baseline), proposals, &expert_bytes));
    free(moe.domains);
}

// Mixed gate/up and down widths: pair bytes, an allocation that takes a pair when down is the sensitive matrix, the
// domain evidence it needs, and the unchanged scalar path without the table.
static unsigned *pair_allocation(struct sensitivity *s, double budget, unsigned *plans)
{
    unsigned *widths = moe_allocate_candidates(s, budget, plans);
    assert(widths);
    return widths;
}

static void check_pairs(void)
{
    enum { CORE = 2, EXPERTS = 2, UNITS = CORE + EXPERTS };
    struct composition composition = {.matrix_count = CORE};
    struct model model = {.layers = 1, .experts = EXPERTS, .experts_per_token = 1, .expert_hidden = 512,
                          .width = 512, .vocab = 256, .composition = &composition};
    const unsigned mixed = expert_projection_v1(2, 3);
    const double two = moe_unit_bytes(&model, CORE, 2), three = moe_unit_bytes(&model, CORE, 3);
    const double pair = moe_unit_bytes(&model, CORE, mixed), raised = moe_unit_bytes(&model, CORE, expert_projection_v1(2, 4));
    // Two gate/up matrices at 2 bits and one down at 3: whole 16 KiB extents, between the scalars and below their mean.
    assert(pair == (double)((expert_file_bytes(&model, mixed) + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN));
    assert(two < pair && pair < three && pair < raised && 2 * pair < two + three);
    assert(moe_unit_bytes(&model, CORE, expert_projection_v1(3, 2)) < moe_unit_bytes(&model, CORE, expert_projection_v1(4, 2)));
    for (unsigned i = 0; i < EXPERT_PAIRS; ++i)
        assert(expert_pair_index(expert_pair_gate(i), expert_pair_down(i)) == i && expert_pair_gate(i) != expert_pair_down(i));

    // Per expert: scalar 2, 3, 4 and the six pairs. Down carries the error: raising only down from 2 to 3 bits recovers
    // most of what 3 bits everywhere does, raising only gate and up little.
    double kappa = 1;
    double errors[EXPERTS * EXPERT_WIDTHS] = {NAN, NAN, 1.0, 0.30, 0.28, NAN, NAN, 1.0, 0.30, 0.28};
    double pairs[EXPERTS * EXPERT_PAIRS], none[EXPERTS * EXPERT_PAIRS];
    const double one[EXPERT_PAIRS] = {0.34, 0.31, 0.90, 0.29, 0.80, 0.285, NAN, NAN, NAN, NAN, NAN, NAN};  // no ternary pair
    for (size_t i = 0; i < EXPERTS * EXPERT_PAIRS; ++i) pairs[i] = one[i % EXPERT_PAIRS], none[i] = NAN;
    uint32_t uses[EXPERTS] = {1000, 1000};
    struct moe_sensitivity moe = {.model = &model, .layers = 1, .experts = EXPERTS, .errors = errors, .uses = uses,
                                  .kappa = &kappa};
    struct sensitivity sensitivity = {.count = UNITS, .moe = &moe};
    const double core = moe_unit_bytes(&model, 0, 3) + moe_unit_bytes(&model, 1, 3);
    const double budget = core + 2 * pair;

    unsigned *scalar = moe_allocate(&sensitivity, budget);
    const unsigned expected_scalar[UNITS] = {3, 3, 2, 2};
    assert(!memcmp(scalar, expected_scalar, sizeof(expected_scalar)));
    const double scalar_kl = moe_predicted(&sensitivity, scalar);
    assert(scalar_kl == 2.0);

    // An unmeasured table, or none, leaves the scalar result exactly as it was.
    moe.pairs = none;
    unsigned *unmeasured = moe_allocate(&sensitivity, budget);
    assert(!memcmp(unmeasured, scalar, sizeof(expected_scalar)) && moe_predicted(&sensitivity, unmeasured) == scalar_kl);
    double lo, hi, lo_none, hi_none;
    moe_range(&sensitivity, &lo, &hi);
    moe.pairs = NULL;
    moe_range(&sensitivity, &lo_none, &hi_none);
    assert(lo == lo_none && hi == hi_none);

    // Measured pairs: both experts take (2,3), at fewer bytes and less predicted KL, and the KL is the pairs' errors.
    moe.pairs = pairs;
    unsigned *picked = pair_allocation(&sensitivity, budget, NULL);
    const unsigned expected_pairs[UNITS] = {3, 3, mixed, mixed};
    assert(!memcmp(picked, expected_pairs, sizeof(expected_pairs)));
    double bytes = 0;
    for (unsigned u = 0; u < UNITS; ++u) bytes += moe_unit_bytes(&model, u, picked[u]);
    assert(bytes <= budget && moe_predicted(&sensitivity, picked) == 2 * one[0] && 2 * one[0] < scalar_kl);
    assert(moe_min_bytes(&sensitivity) <= core + 2 * two);

    // What the plan says about the choice: no scalar width reaches that error in fewer bytes.
    char *text = NULL;
    size_t size = 0;
    FILE *out = open_memstream(&text, &size);
    assert(out);
    moe_projection_json(out, &sensitivity, picked);
    assert(!fclose(out) && size);
    assert(strstr(text, "\"projection_choices\"") && strstr(text, "\"gate_up\": 2, \"down\": 3"));
    assert(strstr(text, "\"scalar_at_equal_error\": {\"width\": 3,") && strstr(text, "\"scalar_at_equal_bytes\": {\"width\": 2,"));
    free(text);
    out = open_memstream(&text, &size);
    assert(out);
    moe_projection_json(out, &sensitivity, scalar);  // a scalar plan explains nothing
    assert(!fclose(out) && !size);
    free(text);

    // Domains that measured only scalar widths give no evidence for a pair: it is not offered.
    const size_t rows[LANGUAGES] = {2, 2, 2, 2, 2};
    uint64_t counts[LANGUAGES * EXPERTS];
    double parts[EXPERTS * EXPERT_WIDTHS * LANGUAGES], pair_parts[EXPERTS * EXPERT_PAIRS * LANGUAGES];
    for (unsigned g = 0; g < LANGUAGES; ++g)
        for (size_t e = 0; e < EXPERTS; ++e) counts[g * EXPERTS + e] = 200;
    for (size_t o = 0; o < EXPERTS * EXPERT_WIDTHS; ++o)
        for (unsigned g = 0; g < LANGUAGES; ++g) parts[o * LANGUAGES + g] = isnan(errors[o]) ? NAN : errors[o] / LANGUAGES;
    for (size_t o = 0; o < EXPERTS * EXPERT_PAIRS; ++o)
        for (unsigned g = 0; g < LANGUAGES; ++g) pair_parts[o * LANGUAGES + g] = pairs[o] / LANGUAGES;
    moe_domain_errors(&moe, rows, counts, parts);
    unsigned *no_evidence = pair_allocation(&sensitivity, budget, NULL);
    assert(!memcmp(no_evidence, scalar, sizeof(expected_scalar)));

    // With the domains' pair errors the pair is offered; it spreads evenly here, so the worst domain does not object.
    moe_domain_errors_pairs(&moe, rows, counts, parts, pair_parts);
    unsigned plans[(1 + LANGUAGES) * UNITS];
    unsigned *even = pair_allocation(&sensitivity, budget, plans);
    assert(!memcmp(even, expected_pairs, sizeof(expected_pairs)) && !memcmp(plans, expected_pairs, sizeof(expected_pairs)));
    out = open_memstream(&text, &size);
    assert(out);
    moe_projection_json(out, &sensitivity, even);
    assert(!fclose(out) && strstr(text, "\"worst_domain\"") && strstr(text, "\"name\": \"en\""));
    free(text);

    // Same pooled error, but code carries it: the pooled baseline is mixed, and the plan that serves the worst domain
    // better is the one kept.
    for (size_t o = 0; o < EXPERTS * EXPERT_PAIRS; ++o)
        for (unsigned g = 0; g < LANGUAGES; ++g) pair_parts[o * LANGUAGES + g] = pairs[o] * (g == 2 ? 0.96 : 0.01);
    moe_domain_errors_pairs(&moe, rows, counts, parts, pair_parts);
    unsigned *protected_plan = pair_allocation(&sensitivity, budget, plans);
    assert(!memcmp(plans, expected_pairs, sizeof(expected_pairs)));  // the pooled baseline
    assert(!memcmp(protected_plan, expected_scalar, sizeof(expected_scalar)));

    // A domain that routes to an expert with no measurement of a pair takes that pair away from the expert.
    for (unsigned g = 0; g < LANGUAGES; ++g) pair_parts[g] = NAN;  // expert 0, pair (2,3)
    moe_domain_errors_pairs(&moe, rows, counts, parts, pair_parts);
    unsigned *partial = pair_allocation(&sensitivity, budget, NULL);
    assert(partial[CORE] != mixed);

    free(moe.domains), moe.domains = NULL;
    free(scalar), free(unmeasured), free(picked), free(no_evidence), free(even), free(protected_plan), free(partial);
}

// Pairs with a ternary matrix: their bytes (base-3 for the ternary one, aligned extents), the pair table order, and an
// allocation that takes them only when ternary is offered, measured, and the expert is past the mapped prefix's ranks.
static void check_ternary_pairs(void)
{
    enum { CORE = 2, EXPERTS = 2, UNITS = CORE + EXPERTS };
    struct composition composition = {.matrix_count = CORE};
    struct model model = {.layers = 1, .experts = EXPERTS, .experts_per_token = 1, .expert_hidden = 512,
                          .width = 512, .vocab = 256, .composition = &composition};
    const unsigned up_t = expert_projection_v1(WIDTH_TERNARY, 3), down_t = expert_projection_v1(3, WIDTH_TERNARY);
    const double two = moe_unit_bytes(&model, CORE, 2), t13 = moe_unit_bytes(&model, CORE, up_t);
    // Gate and up ternary (58,368 bytes each, 16 KiB less than at 2 bits) and a 3-bit down: the extent of 2 bits here.
    assert(t13 == (double)((2 * t1_bytes(512, 512) + pack_bytes(512, 512, 3) + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN));
    assert(t13 == two && t13 < moe_unit_bytes(&model, CORE, expert_projection_v1(2, 3)));
    assert(moe_unit_bytes(&model, CORE, down_t) == (double)((expert_file_bytes(&model, down_t) + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN));
    assert(moe_unit_bytes(&model, CORE, expert_projection_v1(WIDTH_TERNARY, 2)) < moe_unit_bytes(&model, CORE, WIDTH_TERNARY) + two);
    assert(expert_file_bytes(&model, WIDTH_TERNARY) < expert_file_bytes(&model, down_t));
    // The table order keeps the six affine pairs where they were, then (1,2) (1,3) (1,4) (2,1) (3,1) (4,1).
    assert(EXPERT_PAIRS == 12 && expert_pair_index(2, 3) == 0 && expert_pair_index(4, 3) == 5);
    assert(expert_pair_index(1, 2) == 6 && expert_pair_index(1, 4) == 8 && expert_pair_index(2, 1) == 9 && expert_pair_index(4, 1) == 11);
    for (unsigned i = 0; i < EXPERT_PAIRS; ++i) assert(expert_pair_ternary(i) == (i >= EXPERT_AFFINE_PAIRS));

    double kappa = 1;
    double errors[EXPERTS * EXPERT_WIDTHS] = {NAN, 3.0, 1.0, 0.30, 0.28, NAN, 3.0, 1.0, 0.30, 0.28};
    double pairs[EXPERTS * EXPERT_PAIRS], affine_only[EXPERTS * EXPERT_PAIRS];
    // (2,3) (2,4) (3,2) (3,4) (4,2) (4,3), then (1,2) (1,3) (1,4) (2,1) (3,1) (4,1): a ternary gate and up with a 3-bit
    // down loses little, ternary down loses a lot.
    const double one[EXPERT_PAIRS] = {0.34, 0.31, 0.90, 0.29, 0.80, 0.285, 2.8, 0.6, 0.55, 2.9, 2.0, 1.9};
    for (size_t i = 0; i < EXPERTS * EXPERT_PAIRS; ++i)
        pairs[i] = one[i % EXPERT_PAIRS], affine_only[i] = i % EXPERT_PAIRS < EXPERT_AFFINE_PAIRS ? one[i % EXPERT_PAIRS] : NAN;
    uint32_t uses[EXPERTS] = {1000, 10};
    struct moe_sensitivity moe = {.model = &model, .layers = 1, .experts = EXPERTS, .errors = errors, .uses = uses,
                                  .kappa = &kappa, .pairs = pairs};
    struct sensitivity sensitivity = {.count = UNITS, .moe = &moe};
    const double core = moe_unit_bytes(&model, 0, 3) + moe_unit_bytes(&model, 1, 3), budget = core + 2 * two;
    const unsigned scalar2[UNITS] = {3, 3, 2, 2}, both[UNITS] = {3, 3, up_t, up_t}, cold[UNITS] = {3, 3, 2, up_t};

    // Not offered (the default), the ternary pairs do not exist: the plan is the affine table's, bytes and range too.
    unsigned *plan = moe_allocate(&sensitivity, budget), *reference;
    assert(!memcmp(plan, scalar2, sizeof(scalar2)) && moe_predicted(&sensitivity, plan) == 2.0);
    double lo, hi, lo_affine, hi_affine;
    moe_range(&sensitivity, &lo, &hi);
    moe.pairs = affine_only;
    reference = moe_allocate(&sensitivity, budget);
    moe_range(&sensitivity, &lo_affine, &hi_affine);
    assert(!memcmp(reference, plan, sizeof(scalar2)) && lo == lo_affine && hi == hi_affine);
    assert(moe_min_bytes(&sensitivity) == core + 2 * moe_unit_bytes(&model, CORE, 2));
    free(plan), free(reference);

    // Offered and measured: both experts take (1,3), the same bytes as 2 bits at 0.6 against 1.0 each.
    moe.offered = 1u << WIDTH_TERNARY, moe.pairs = pairs;
    plan = moe_allocate(&sensitivity, budget);
    assert(!memcmp(plan, both, sizeof(both)) && moe_predicted(&sensitivity, plan) == 2 * one[expert_pair_index(1, 3)]);
    double bytes = 0;
    for (unsigned u = 0; u < UNITS; ++u) bytes += moe_unit_bytes(&model, u, plan[u]);
    assert(bytes == budget);
    char *text = NULL;
    size_t size = 0;
    FILE *out = open_memstream(&text, &size);
    assert(out);
    moe_projection_json(out, &sensitivity, plan);
    assert(!fclose(out) && strstr(text, "\"gate_up\": 1, \"down\": 3") && strstr(text, "\"scalar_at_equal_error\": {\"width\": 3,"));
    assert(strstr(text, "\"scalar_at_equal_bytes\": {\"width\": 2,"));
    free(text), free(plan);

    // The ternary pairs not measured (NAN): nothing changes. A table without pairs cannot cost one.
    moe.pairs = affine_only;
    plan = moe_allocate(&sensitivity, budget);
    assert(!memcmp(plan, scalar2, sizeof(scalar2)));
    moe.pairs = NULL;
    assert(isnan(moe_predicted(&sensitivity, both)));
    moe.pairs = pairs;
    free(plan);

    // The mapped prefix holds the most used experts: expert 0 (1000 routes, rank 0) stays out of ternary pairs when one
    // rank is streamed, the colder expert 1 takes it.
    moe.streamed = 1;
    plan = moe_allocate(&sensitivity, budget);
    assert(!memcmp(plan, cold, sizeof(cold)) && moe_predicted(&sensitivity, plan) == errors[2] + one[expert_pair_index(1, 3)]);
    free(plan);
    moe.streamed = 0;

    // Domain evidence: a domain that routes to expert 0 without measuring (1,3) takes that pair away from it.
    const size_t rows[LANGUAGES] = {2, 2, 2, 2, 2};
    uint64_t counts[LANGUAGES * EXPERTS];
    double parts[EXPERTS * EXPERT_WIDTHS * LANGUAGES], pair_parts[EXPERTS * EXPERT_PAIRS * LANGUAGES];
    for (unsigned g = 0; g < LANGUAGES; ++g)
        for (size_t e = 0; e < EXPERTS; ++e) counts[g * EXPERTS + e] = 200;
    for (size_t o = 0; o < EXPERTS * EXPERT_WIDTHS; ++o)
        for (unsigned g = 0; g < LANGUAGES; ++g) parts[o * LANGUAGES + g] = isnan(errors[o]) ? NAN : errors[o] / LANGUAGES;
    for (size_t o = 0; o < EXPERTS * EXPERT_PAIRS; ++o)
        for (unsigned g = 0; g < LANGUAGES; ++g) pair_parts[o * LANGUAGES + g] = pairs[o] / LANGUAGES;
    moe_domain_errors_pairs(&moe, rows, counts, parts, pair_parts);
    plan = moe_allocate(&sensitivity, budget);
    assert(!memcmp(plan, both, sizeof(both)));
    free(plan);
    for (unsigned g = 0; g < LANGUAGES; ++g) pair_parts[expert_pair_index(1, 3) * LANGUAGES + g] = NAN;  // expert 0
    moe_domain_errors_pairs(&moe, rows, counts, parts, pair_parts);
    plan = moe_allocate(&sensitivity, budget);
    assert(plan[CORE] != up_t && plan[CORE + 1] == up_t);
    free(plan);
    free(moe.domains);
}

int main(void)
{
    check_projection_candidates();
    check_pairs();
    check_ternary_pairs();
    enum { CORE = 2, EXPERTS = 3, UNITS = CORE + EXPERTS };
    struct composition composition = {.matrix_count = CORE};
    struct model model = {.layers = 1, .experts = EXPERTS, .experts_per_token = 1, .expert_hidden = 512,
                          .width = 512, .vocab = 256, .composition = &composition};
    double kappa = 1;
    double errors[EXPERTS * EXPERT_WIDTHS] = {
        NAN, NAN, 1.0, 0.1, 0.1,
        NAN, NAN, 0.8, 0.1, 0.1,
        NAN, NAN, 0.0, 0.0, 0.0,
    };
    uint32_t uses[EXPERTS] = {288, 240, 1008};
    struct moe_sensitivity moe = {.model = &model, .layers = 1, .experts = EXPERTS, .errors = errors,
                                  .uses = uses, .kappa = &kappa};
    struct sensitivity sensitivity = {.count = UNITS, .moe = &moe};
    const double two = moe_unit_bytes(&model, CORE, 2), three = moe_unit_bytes(&model, CORE, 3);
    assert(three > two);
    const double budget = moe_unit_bytes(&model, 0, 3) + moe_unit_bytes(&model, 1, 3) + 2 * two + three;
    unsigned *baseline = moe_allocate(&sensitivity, budget);
    const unsigned expected_baseline[UNITS] = {3, 3, 3, 2, 2};
    assert(!memcmp(baseline, expected_baseline, sizeof(expected_baseline)));

    // Code has twice as many training rows. Equal per-token rates still yield the baseline byte-for-byte width plan.
    const size_t rows[LANGUAGES] = {2, 2, 4, 2, 2};
    uint64_t counts[LANGUAGES * EXPERTS];
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        uint64_t *domain = counts + g * EXPERTS;
        domain[0] = 24 * rows[g];
        domain[1] = 20 * rows[g];
        domain[2] = 84 * rows[g];
    }
    moe_domain_uses(&moe, rows, counts);
    unsigned *balanced = moe_allocate(&sensitivity, budget);
    assert(!memcmp(baseline, balanced, sizeof(expected_baseline)));
    check_proxy(&sensitivity, balanced, "routing-frequency-scaled-local-error");

    // Move expert 1's routing events toward one domain, keeping per-domain sample size and pooled total unchanged.
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        uint64_t *domain = counts + g * EXPERTS;
        domain[1] = g == 2 ? 240 : 0;
        domain[2] = 104 * rows[g] - domain[1];
    }
    moe_domain_uses(&moe, rows, counts);
    unsigned plans[(LANGUAGES + 1) * UNITS];
    unsigned *conditioned = moe_allocate_candidates(&sensitivity, budget, plans);
    assert(!memcmp(plans, baseline, sizeof(expected_baseline)));
    const unsigned expected_conditioned[UNITS] = {3, 3, 2, 3, 2};
    assert(!memcmp(conditioned, expected_conditioned, sizeof(expected_conditioned)));
    double actual = 0;
    for (unsigned u = 0; u < UNITS; ++u) actual += moe_unit_bytes(&model, u, conditioned[u]);
    assert(actual == budget);
    assert(!memcmp(plans + 3 * UNITS, expected_conditioned, sizeof(expected_conditioned)));
    for (size_t g = 0; g <= LANGUAGES; ++g) {
        const unsigned *plan = plans + g * UNITS;
        double bytes = 0;
        assert(!memcmp(plan, baseline, CORE * sizeof(*plan)));
        for (size_t u = 0; u < UNITS; ++u) bytes += moe_unit_bytes(&model, u, plan[u]);
        assert(bytes <= budget);
    }

    // Keep routing and the pooled errors fixed. Only the local error of expert 1 is concentrated in code.
    double parts[EXPERTS * EXPERT_WIDTHS * LANGUAGES];
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        counts[g * EXPERTS] = 24 * rows[g];
        counts[g * EXPERTS + 1] = 20 * rows[g];
        counts[g * EXPERTS + 2] = 84 * rows[g];
        for (size_t e = 0; e < EXPERTS * EXPERT_WIDTHS; ++e)
            parts[e * LANGUAGES + g] = errors[e] * (double)rows[g] / 12;
        parts[(EXPERT_WIDTHS + 2) * LANGUAGES + g] = g == 2 ? 0.72 : 0.02;
    }
    moe_domain_uses(&moe, rows, counts);
    unsigned *routing_only = moe_allocate(&sensitivity, budget);
    assert(!memcmp(routing_only, baseline, sizeof(expected_baseline)));
    moe_domain_errors(&moe, rows, counts, parts);
    unsigned *measured = moe_allocate_candidates(&sensitivity, budget, plans);
    assert(!memcmp(measured, expected_conditioned, sizeof(expected_conditioned)));
    actual = 0;
    for (unsigned u = 0; u < UNITS; ++u) actual += moe_unit_bytes(&model, u, measured[u]);
    assert(actual == budget);
    check_proxy(&sensitivity, measured, "domain-measured-local-error-with-routing-fallback");

    free(moe.domains);
    free(baseline), free(balanced), free(conditioned), free(routing_only), free(measured);
    puts("test_domain_alloc: exposure and opposed local errors at identical routing and bytes");
}
