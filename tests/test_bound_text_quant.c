#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/quant/sequential.h"
#include "../src/reference/bound_text.h"

// Run on the 4-layer, 4-expert vendor-layout tiny checkpoint. The qualification harness supplies that fixture.
int main(int argc, char **argv)
{
    check(argc == 2 || argc == 3, "usage: test_bound_text_quant QWEN4_TINY_CHECKPOINT [EMPTY_CACHE_DIRECTORY]");
    if (argc == 3) calibrate_cache = argv[2];
    struct model m;
    model_open(&m, argv[1]);
    const struct composition *c = m.composition;
    assert(c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && c->width == 128 && c->layers == 4 && m.experts == 4);
    enum { T = 8 };
    const uint32_t ids[] = {7, 13, 30, 12, 88, 52, 140, 271,
                            2, 45, 80, 146, 41, 58, 38, 35,
                            31, 51, 84, 31, 52, 172, 238, 31};
    const uint32_t heldout[T] = {19, 51, 37, 1, 23, 54, 68, 23};
    const struct rows calibration = {ids, sizeof(ids) / sizeof(*ids) / T, T};
    const size_t count = matrix_count(&m), expert_count = (size_t)m.layers * m.experts;
    unsigned *widths = checked_malloc((count + expert_count) * sizeof(*widths));
    for (size_t i = 0; i < count; ++i) widths[i] = 4;
    for (size_t i = 0; i < expert_count; ++i) {
        const unsigned format[] = {WIDTH_PRUNED, WIDTH_TERNARY, expert_projection_v1(2, 3), 4};
        widths[count + i] = format[i % m.experts];
    }

    struct reference fp;
    reference_map(&fp, &m);
    const struct score teacher = reference_score(&fp, heldout, T);
    struct quantized_model q;
    const struct expert_options options = {.bits = widths + count, .weighting = 1, .prior = 8, .focus = -1};
    quantize_model(&fp, calibration, widths, &q, NULL, &options);
    assert(q.count == count && isfinite(teacher.nll));
    for (size_t i = 0; i < count; ++i) {
        assert(q.packed[i] && q.packed_bytes[i] == calibrate_codes_bytes(&m, &q, i));
        assert(q.packed_bytes[i] < c->matrices[i].binding->tensor->bytes);
    }
    const size_t layer_lengths[] = {6, 6, 6, 5};
    for (unsigned l = 0; l < m.layers; ++l) {
        assert(composition_matrix_begin(c, l + 1) - composition_matrix_begin(c, l) == layer_lengths[l]);
        unsigned uses = 0;
        for (unsigned e = 0; e < m.experts; ++e) {
            assert(e || q.expert_uses[l * m.experts + e] == 0);
            uses += q.expert_uses[l * m.experts + e];
        }
        assert(uses == calibration.count * T * m.experts_per_token);
    }

    // A fitted input projection differs from quantizing with an identity moment at the same width.
    const size_t qkv = composition_matrix_begin(c, 0);
    const struct tensor *source = c->matrices[qkv].binding->tensor;
    struct rotation rotation = rotation_make(m.width);
    double *identity = identity_moment(m.width);
    struct prepared nearest;
    quant_prepare(identity, m.width, &rotation, &nearest);
    uint8_t *codes = checked_malloc(q.packed_bytes[qkv]);
    quantize_rows(NULL, source, source->shape[0], m.width, &nearest, widths[qkv], NULL, codes, 1);
    assert(memcmp(codes, q.packed[qkv], q.packed_bytes[qkv]));
    free(codes), quant_prepared_free(&nearest), free(identity), rotation_free(&rotation);

    // Restore one matrix at a time to the checkpoint. Each packed projection and each expert collection must have
    // an observable effect on the hidden states. The packed head is instead observable in the next-token scores.
    float expected[T * 128], actual[T * 128];
    bound_text_reference_forward(&q.values, heldout, T, expected, NULL);
    for (size_t j = 0; j < T * 128; ++j) assert(isfinite(expected[j]));
    for (size_t i = 1; i < count; ++i) {
        uint8_t *saved = q.packed[i];
        q.packed[i] = NULL;
        bound_text_reference_forward(&q.values, heldout, T, actual, NULL);
        q.packed[i] = saved;
        assert(memcmp(actual, expected, sizeof(expected)));
    }
    const struct score compiled = reference_score(&q.values, heldout, T);
    uint8_t *head = q.packed[0];
    q.packed[0] = NULL;
    const struct score checkpoint_head = reference_score(&q.values, heldout, T);
    q.packed[0] = head;
    assert(compiled.tokens == T - 1 && isfinite(compiled.nll) && compiled.nll != checkpoint_head.nll);
    printf("bound decoder: %zu packed entries, %zu predictions, NLL %.6f teacher %.6f\n",
           count, compiled.tokens, compiled.nll / compiled.tokens, teacher.nll / teacher.tokens);
    if (calibrate_cache) for (unsigned strict = 0; strict <= 1; ++strict) {
        struct quantized_model reused;
        calibrate_cache_only = strict;
        reference_map(&fp, &m);
        quantize_model(&fp, calibration, widths, &reused, NULL, &options);
        for (size_t i = 0; i < count; ++i) {
            assert(reused.packed_bytes[i] == q.packed_bytes[i]);
            assert(!memcmp(reused.packed[i], q.packed[i], q.packed_bytes[i]));
        }
        assert(!memcmp(reused.expert_uses, q.expert_uses, expert_count * sizeof(*q.expert_uses)));
        const struct score warm = reference_score(&reused.values, heldout, T);
        assert(warm.nll == compiled.nll && warm.tokens == compiled.tokens && warm.hits == compiled.hits);
        quantized_model_free(&reused);
    }
    free(widths), quantized_model_free(&q), reference_close(&fp), model_close(&m);
}
