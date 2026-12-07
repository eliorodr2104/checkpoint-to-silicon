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

int main(void)
{
    check_projection_candidates();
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
