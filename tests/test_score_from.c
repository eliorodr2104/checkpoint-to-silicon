// reference_score_kl_from against reference_score_kl, bit for bit: the carries at layer FROM's input are computed here,
// layer by layer, and the rows scored from there.
// Usage: test_score_from MODEL_DIR (a mapped dense MoE, or a bound decoder)
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/common/util.h"
#include "../src/ir/model.h"
#include "../src/reference/bound_text.h"
#include "../src/reference/reference.h"

int main(int argc, char **argv)
{
    enum { ROWS = 5, L = 24, T = L - 1 };
    check(argc == 2, "usage: test_score_from MODEL_DIR");
    struct model m;
    model_open(&m, argv[1]);
    struct reference r;
    reference_map(&r, &m);
    const struct composition *c = m.composition;
    const bool bound = c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1;
    const size_t W = m.width, floats = T * W * (bound ? c->residual.streams : 1);
    uint32_t ids[ROWS][L], seed = 7;
    for (unsigned i = 0; i < ROWS * L; ++i) seed = seed * 1664525u + 1013904223u, ids[i / L][i % L] = (seed >> 8) % m.vocab;

    static uint32_t top[ROWS * T * REFERENCE_TOP];
    static float logp[ROWS * T * REFERENCE_TOP];
    struct score whole[ROWS], resumed[ROWS];
    reference_score_rows(&r, ids[0], ROWS, L, whole, top, logp);
    reference_score_kl(&r, ids[0], ROWS, L, whole, top, logp);

    const unsigned from = (bound ? c->run_count : m.layers) / 2;
    float *carry = checked_malloc(ROWS * floats * sizeof(float)), *merged = checked_malloc(T * W * sizeof(float));
    for (unsigned j = 0; j < ROWS; ++j) {
        if (bound) bound_text_embed(&r, ids[j], T, carry + j * floats, merged);
        else reference_embed(&r, NULL, ids[j], T, carry + j * floats);
    }
    for (unsigned l = 0; l < from; ++l) {
        if (bound) {
            struct bound_text_layer *layer = bound_text_layer_open(&r, c->run + l);
            for (unsigned j = 0; j < ROWS; ++j) bound_text_apply(layer, ids[j], T, carry + j * floats, NULL, false);
            bound_text_layer_close(layer);
        } else {  // all rows at once, as reference_sweep's batch here: a MoE's products keep their shape, so their bits
            reference_blocks(&m, reference_layer(&r, l), carry, ROWS, T, NULL);
            reference_release(&r, l);
        }
    }
    struct stream prefix = stream_open(floats * sizeof(float));
    stream_write(&prefix, 0, ROWS, carry);
    reference_score_kl_from(&r, (struct rows){ids[0], ROWS, L}, from, &prefix, resumed, top, logp);
    for (unsigned j = 0; j < ROWS; ++j)
        assert(!memcmp(&whole[j].nll, &resumed[j].nll, sizeof(double)) && !memcmp(&whole[j].kl, &resumed[j].kl, sizeof(double))
               && whole[j].hits == resumed[j].hits && whole[j].tokens == resumed[j].tokens);
    stream_close(&prefix);
    free(carry), free(merged);
    reference_close(&r);
    model_close(&m);
    printf("test_score_from: ok (%s decoder, from layer %u)\n", bound ? "bound" : "dense", from);
    return 0;
}
