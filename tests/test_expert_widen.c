// Compare direct stacked expert widening with contiguous widening followed by the former row copies.
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "../src/frontend/nvfp4.h"

enum { W = 160, F = 96, E = 3 };
static uint8_t gu_values[E * 2 * F * W], gu_scales[E * 2 * F * W / 16];
static uint8_t down_values[E * W * F], down_scales[E * W * F / 16];
static float interleaved[2 * F * W], expected[3 * F * W], actual[3 * F * W];

static void fill(uint8_t *p, size_t count, unsigned low, unsigned span)
{
    static uint32_t seed = 0x9248u;
    for (size_t i = 0; i < count; ++i) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = (uint8_t)(low + (seed >> 16) % span);
    }
}

static void check_layout(bool nvfp4)
{
    const unsigned divisor = nvfp4 ? 2 : 1, block = nvfp4 ? 16 : 32;
    const enum dtype values = nvfp4 ? DTYPE_U8 : DTYPE_F8_E4M3, scales = nvfp4 ? DTYPE_F8_E4M3 : DTYPE_U8;
    float gu_amax[E] = {0.8f, 1.7f, 2.9f}, down_amax[E] = {2.1f, 0.6f, 1.4f}, denominator = 3.3f;
    struct tensor tensors[] = {
        {"model.llm.layers.1.mlp.experts.w13_weight", values, 3, {E, 2 * F, W / divisor}, gu_values, E * 2 * F * W / divisor},
        {"model.llm.layers.1.mlp.experts.w13_weight_scale", scales, 3, {E, 2 * F, W / block}, gu_scales, E * 2 * F * W / block},
        {"model.llm.layers.1.mlp.experts.w2_weight", values, 3, {E, W, F / divisor}, down_values, E * W * F / divisor},
        {"model.llm.layers.1.mlp.experts.w2_weight_scale", scales, 3, {E, W, F / block}, down_scales, E * W * F / block},
        {"model.llm.layers.1.mlp.experts.w13_weight_amax", DTYPE_F32, 1, {E}, (const uint8_t *)gu_amax, sizeof(gu_amax)},
        {"model.llm.layers.1.mlp.experts.w13_weight_outer_scale_denominator", DTYPE_F32, 1, {1}, (const uint8_t *)&denominator, sizeof(float)},
        {"model.llm.layers.1.mlp.experts.w2_weight_amax", DTYPE_F32, 1, {E}, (const uint8_t *)down_amax, sizeof(down_amax)},
        {"model.llm.layers.1.mlp.experts.w2_weight_outer_scale_denominator", DTYPE_F32, 1, {1}, (const uint8_t *)&denominator, sizeof(float)},
    };
    const struct model m = {.width = W, .expert_hidden = F, .experts = E, .tensors = tensors, .tensor_count = nvfp4 ? 8 : 4};
    fill(gu_values, sizeof(gu_values), 0, 256);
    fill(down_values, sizeof(down_values), 0, 256);
    fill(gu_scales, sizeof(gu_scales), nvfp4 ? 0 : 112, nvfp4 ? 254 : 34);
    fill(down_scales, sizeof(down_scales), nvfp4 ? 0 : 112, nvfp4 ? 254 : 34);
    for (unsigned e = 0; e < E; ++e) {
        const uint8_t *g = gu_values + e * 2 * F * W / divisor, *gs = gu_scales + e * 2 * F * W / block;
        const uint8_t *d = down_values + e * W * F / divisor, *ds = down_scales + e * W * F / block;
        if (nvfp4) {
            nvfp4_widen(g, gs, gu_amax[e] / denominator, 2 * F, W, interleaved);
            nvfp4_widen(d, ds, down_amax[e] / denominator, W, F, expected + 2 * F * W);
        } else {
            mxfp8_widen(g, gs, 2 * F, W, interleaved);
            mxfp8_widen(d, ds, W, F, expected + 2 * F * W);
        }
        for (size_t i = 0; i < F; ++i) {
            memcpy(expected + i * W, interleaved + 2 * i * W, W * sizeof(float));
            memcpy(expected + (F + i) * W, interleaved + (2 * i + 1) * W, W * sizeof(float));
        }
        memset(actual, 0x5a, sizeof(actual));
        stacked_expert(&m, 1, e, actual, actual + 2 * F * W);
        assert(!memcmp(actual, expected, sizeof(actual)));
    }
}

int main(void)
{
    check_layout(true);
    check_layout(false);
    printf("test_expert_widen: both formats match all expert bytes, %zu scratch bytes and %zu copy bytes removed per expert\n",
           sizeof(interleaved), 2 * sizeof(interleaved));
    return 0;
}
