#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/analysis/sensitivity.h"
#include "../src/eval/eval.h"
#include "../src/ir/composition.h"
#include "../src/quant/sequential.h"

int main(void)
{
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

    free(moe.domains);
    free(baseline), free(balanced), free(conditioned);
    puts("test_domain_alloc: exposure, cold experts and width transfer at identical bytes");
}
