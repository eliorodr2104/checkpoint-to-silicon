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
                            31, 51, 84, 31, 52, 172, 238, 31};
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
    struct sensitivity measured = {0}, reused = {0};
    const char (*identity)[65] = (const char (*)[65])hash;
    moe_sensitivity_cached(argv[2], identity, &fp, calibration, held, 1, 8, false, NULL, false, false, &measured, NULL);
    moe_sensitivity_cached(argv[2], identity, &fp, calibration, held, 1, 8, false, NULL, false, true, &reused, NULL);

    const size_t count = (size_t)m.layers * m.experts;
    assert(measured.moe->probes > 4 && measured.count == matrix_count(&m) + count);
    assert(!memcmp(measured.moe->errors, reused.moe->errors, count * EXPERT_WIDTHS * sizeof(double)));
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
    unsigned *widths = moe_allocate(&measured, hi);
    assert(isfinite(moe_predicted(&measured, widths)));
    printf("bound sensitivity: %zu expert routes, %d KL probes, feasible budget %.0f-%.0f bytes\n",
           routes, measured.moe->probes, lo, hi);
    free(widths), free(hash), sensitivity_free(&measured), sensitivity_free(&reused);
    reference_close(&fp), model_close(&m);
}
