#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/analysis/sensitivity.h"
#include "../src/quant/sequential.h"

int main(int argc, char **argv)
{
    check(argc == 3, "usage: test_bound_text_sensitivity QWEN4_TINY_CHECKPOINT EMPTY_SENSITIVITY_FILE");
    struct model m;
    model_open(&m, argv[1]);
    assert(m.composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && m.layers == 4 && m.experts == 4);
    enum { T = 8 };
    const uint32_t ids[] = {7, 13, 30, 12, 88, 52, 140, 271,
                            2, 45, 80, 146, 41, 58, 38, 35,
                            31, 51, 84, 31, 52, 172, 238, 31,
                            16, 48, 19, 53, 58, 31, 140, 271,
                            29, 61, 190, 18, 19, 52, 68, 23};
    const uint8_t groups[] = {0, 1, 2, 3, 4};
    const uint32_t audit[] = {19, 51, 37, 1, 23, 54, 68, 23,
                              9, 47, 12, 2, 60, 53, 12, 41};
    const struct rows calibration = {ids, sizeof(ids) / sizeof(*ids) / T, T};
    const struct rows held = {audit, sizeof(audit) / sizeof(*audit) / T, T};

    struct reference fp;
    reference_map(&fp, &m);
    struct score batch[2];
    reference_score_rows(&fp, held.ids, held.count, T, batch, NULL, NULL);
    for (size_t r = 0; r < held.count; ++r) {
        const struct score serial = reference_score(&fp, audit + r * T, T);
        assert(batch[r].nll == serial.nll && batch[r].tokens == serial.tokens && batch[r].hits == serial.hits);
    }

    char (*hash)[65] = checked_malloc(m.file_count * sizeof(*hash));
    for (size_t i = 0; i < m.file_count; ++i) sha256_mapped(m.files[i], hash[i]);
    struct sensitivity measured = {0}, reused = {0}, exposure = {0};
    const char (*identity)[65] = (const char (*)[65])hash;
    moe_sensitivity_cached(argv[2], identity, &fp, calibration, held, 1, 8, false, groups, false, false, &measured, NULL);
    moe_sensitivity_cached(argv[2], identity, &fp, calibration, held, 1, 8, false, groups, false, true, &reused, NULL);
    moe_sensitivity_cached(argv[2], identity, &fp, calibration, held, 1, 8, false, NULL, false, true, &exposure, NULL);
    assert(measured.moe->domains && reused.moe->domains && !exposure.moe->domains);
    moe_domain_profile(exposure.moe, &fp, calibration, groups, NULL, NULL);
    assert(exposure.moe->domains);

    struct sensitivity bounded = {0};
    memory_budget = (size_t)4 << 30;
    moe_sensitivity_cached(NULL, NULL, &fp, calibration, held, 1, 8, false, groups, false, false, &bounded, NULL);
    memory_budget = 0;
    const size_t count = (size_t)m.layers * m.experts;
    assert(!memcmp(measured.moe->errors, bounded.moe->errors, count * EXPERT_WIDTHS * sizeof(double)));
    assert(!memcmp(measured.moe->uses, bounded.moe->uses, count * sizeof(*measured.moe->uses)));
    assert(!memcmp(measured.moe->residual, bounded.moe->residual, m.layers * sizeof(double)));
    assert(!memcmp(measured.moe->head_kl, bounded.moe->head_kl, sizeof(measured.moe->head_kl)));
    assert(measured.moe->probes > 4 && measured.count == matrix_count(&m) + count);
    assert(!memcmp(measured.moe->errors, reused.moe->errors, count * EXPERT_WIDTHS * sizeof(double)));
    // The pair table: measured with the scalar widths, read back from the cache, and the same under a memory budget.
    assert(measured.moe->pairs && reused.moe->pairs && bounded.moe->pairs);
    assert(!memcmp(measured.moe->pairs, reused.moe->pairs, count * EXPERT_PAIRS * sizeof(double)));
    assert(!memcmp(measured.moe->pairs, bounded.moe->pairs, count * EXPERT_PAIRS * sizeof(double)));
    for (size_t j = 0; j < count * EXPERT_PAIRS; ++j) assert(isfinite(measured.moe->pairs[j]) && measured.moe->pairs[j] >= 0);
    assert(!memcmp(measured.moe->uses, reused.moe->uses, count * sizeof(*measured.moe->uses)));
    size_t routes = 0;
    for (size_t j = 0; j < count; ++j) {
        routes += measured.moe->uses[j];
        const double *e = measured.moe->errors + j * EXPERT_WIDTHS;
        for (size_t w = 0; w < EXPERT_WIDTHS; ++w) assert(isfinite(e[w]) && e[w] >= 0);
    }
    assert(routes == m.layers * m.experts_per_token * calibration.count * T);
    double lo, hi;
    moe_range(&measured, &lo, &hi);
    assert(hi >= lo);
    unsigned *plans = checked_malloc(6 * measured.count * sizeof(unsigned));
    unsigned *warm_plans = checked_malloc(6 * measured.count * sizeof(unsigned));
    unsigned *widths = moe_allocate_candidates(&measured, hi, plans);
    unsigned *warm_widths = moe_allocate_candidates(&reused, hi, warm_plans);
    assert(isfinite(moe_predicted(&measured, widths)));
    for (unsigned g = 0; g < 6; ++g)  // every option the plans hold is one the table prices
        assert(isfinite(moe_predicted(&measured, plans + g * measured.count)));
    assert(!memcmp(widths, warm_widths, measured.count * sizeof(*widths)));
    assert(!memcmp(plans, warm_plans, 6 * measured.count * sizeof(*plans)));
    free(plans), free(warm_plans), free(warm_widths);
    printf("bound sensitivity: %zu expert routes, %d KL probes, feasible budget %.0f-%.0f bytes\n",
           routes, measured.moe->probes, lo, hi);
    free(widths), free(hash), sensitivity_free(&measured), sensitivity_free(&reused);
    sensitivity_free(&exposure), sensitivity_free(&bounded);
    reference_close(&fp), model_close(&m);
}
