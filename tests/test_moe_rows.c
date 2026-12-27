// The reference MoE's batched and parallel paths against its row-by-row serial one, bit for bit: gate-free experts on a
// routed input with a latent (tech_moe_rows fetches each expert once for all rows), and gated softcapped experts
// (sigmoid routing), each with one worker (no --memory budget) and with several.
// Usage: test_moe_rows
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/common/util.h"
#include "../src/reference/interpret.h"

enum { W = 64, E = 16, K = 3, F = 32, D = 32, ROWS = 5, L = 40, T = ROWS * L };

static float matrices[E][3 * F * W];

// gate | up | down (which 3, gated), or up (1) and down (2) of the two-matrix experts, straight from the store.
static struct matrix expert(const void *context, unsigned e, int which, float *into)
{
    (void)context;
    const size_t rows = which == 3 ? 2 * F : which == 1 ? F : D, columns = which == 2 ? F : which == 1 ? D : W;
    const size_t floats = which == 3 ? 3 * F * W : rows * columns;
    memcpy(into, matrices[e] + (which == 2 ? F * D : 0), floats * sizeof(float));
    return (struct matrix){into, rows, columns, false};
}

static uint32_t seed = 1;

static void fill(float *x, size_t n, float scale)
{
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = (float)((int32_t)(seed >> 12) - (1 << 19)) * 0x1p-19f * scale;
    }
}

int main(void)
{
    static float router[E * D], bias[E], down[D * W], up[W * D], norm[D], x[T * W], z[T * W];
    static float out[3][T * W];
    fill(&matrices[0][0], sizeof(matrices) / sizeof(float), 0.2f);
    fill(router, E * D, 0.5f), fill(bias, E, 0.1f), fill(down, D * W, 0.2f), fill(up, W * D, 0.2f);
    fill(norm, D, 1), fill(x, T * W, 1), fill(z, T * W, 1);
    struct matrix slot[SLOT_LATENT_UP - SLOT_ROUTER + 1] = {0};
#define M(s) slot[SLOT_##s - SLOT_ROUTER]
    M(ROUTER) = (struct matrix){router, E, W, false};
    M(ROUTER_BIAS) = (struct matrix){bias, E, 1, false};
    M(LATENT_DOWN) = (struct matrix){down, D, W, false};
    M(LATENT_NORM) = (struct matrix){norm, D, 1, false};
    M(LATENT_UP) = (struct matrix){up, W, D, false};
    const struct layer_weights weights = {.slot = slot, .expert = expert, .routed_input = z};
    const struct moe_p two = {.experts = E, .top_k = K, .hidden = F, .score = SCORE_SIGMOID, .renormalize = true,
                              .scale = 2.5f, .activation = ACT_RELU2_TANH, .clamp = 2, .latent = D, .eps = 1e-5f};
    for (size_t r = 0; r < T; r += L) {  // row by row, serial
        struct layer_weights one = weights;
        one.routed_input = z + r * W;
        tech_moe(&two, slot, &one, false, false, x + r * W, L, out[0] + r * W, NULL);
    }
    tech_moe_rows(&two, slot, &weights, false, false, x, T, L, out[1], NULL);
    memory_budget = (size_t)1 << 40;  // several experts at once
    tech_moe_rows(&two, slot, &weights, false, false, x, T, L, out[2], NULL);
    memory_budget = 0;
    assert(!memcmp(out[0], out[1], sizeof(out[0])) && !memcmp(out[0], out[2], sizeof(out[0])));

    static float wide[E * W];
    fill(wide, E * W, 0.5f);
    M(ROUTER) = (struct matrix){wide, E, W, false};
    const struct layer_weights gated = {.slot = slot, .expert = expert};
    const struct moe_p capped = {.experts = E, .top_k = K, .hidden = F, .score = SCORE_SIGMOID, .renormalize = true,
                                 .scale = 8, .gate_cap = 4, .up_cap = 25, .activation = ACT_SWIGLU};
    for (int vendor = 0; vendor < 2; ++vendor) {
        tech_moe(&capped, slot, &gated, vendor, false, x, T, out[0], NULL);
        memory_budget = (size_t)1 << 40;
        tech_moe(&capped, slot, &gated, vendor, false, x, T, out[1], NULL);
        memory_budget = 0;
        assert(!memcmp(out[0], out[1], sizeof(out[0])));
    }
    puts("test_moe_rows: ok");
    return 0;
}
