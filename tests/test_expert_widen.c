// Compare direct stacked expert widening with contiguous widening followed by the former row copies.
#include <assert.h>
#include <stdbool.h>
#include <mach/mach.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../runtime/tech/e4m3_blocks.h"
#include "../src/frontend/nvfp4.h"
#include "../src/reference/interpret.h"

enum { W = 160, F = 96, E = 3 };
static uint8_t gu_values[E * 2 * F * W], gu_scales[E * 2 * F * W / 16];
static uint8_t down_values[E * W * F], down_scales[E * W * F / 16];
static float interleaved[2 * F * W], expected[3 * F * W], actual[3 * F * W];
static float reclaimed[E][3 * F * W];

static size_t resident(void)
{
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    assert(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS);
    return (size_t)info.resident_size;
}

static void reclaimable_scratch(void)
{
    const size_t page = (size_t)getpagesize(), bytes = 32u << 20;
    volatile uint8_t *scratch = scratch_map_reclaimable(bytes);
    for (size_t at = 0; at < bytes; at += page) scratch[at] = (uint8_t)(19 * (at / page) + 1);
    const size_t before = resident();
    scratch_drop((void *)scratch);
    const size_t after = resident();
    assert(before >= after + bytes / 2);
    for (size_t at = 0; at < bytes; at += page) assert(scratch[at] == (uint8_t)(19 * (at / page) + 1));
    scratch_unmap_reclaimable((void *)scratch);
    printf("test_expert_widen: remapped scratch retained contents and dropped %zu resident bytes\n", before - after);
}

static void reclaim_expert(void *model, unsigned worker, size_t item)
{
    (void)worker;
    stacked_expert_reclaim(model, 1, (unsigned)item, reclaimed[item], reclaimed[item] + 2 * F * W);
}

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
    struct model m = {.width = W, .expert_hidden = F, .experts = E, .tensors = tensors, .tensor_count = nvfp4 ? 8 : 4};
    fill(gu_values, sizeof(gu_values), 0, 256);
    fill(down_values, sizeof(down_values), 0, 256);
    fill(gu_scales, sizeof(gu_scales), nvfp4 ? 0 : 112, nvfp4 ? 254 : 34);
    fill(down_scales, sizeof(down_scales), nvfp4 ? 0 : 112, nvfp4 ? 254 : 34);
    struct stream file = stream_open(1);
    size_t bytes = 0;
    for (unsigned i = 0; i < 4; ++i) {
        stream_write(&file, bytes, tensors[i].bytes, tensors[i].data);
        bytes += tensors[i].bytes;
    }
    const void *map = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, file.fd, 0);
    assert(map != MAP_FAILED);
    struct mapped checkpoint = {map, bytes, file.fd};
    m.files = &checkpoint, m.file_count = 1;
    for (size_t at = 0, i = 0; i < 4; ++i) {
        tensors[i].data = checkpoint.data + at;
        at += tensors[i].bytes;
    }
    ordered_for(E, E, &m, reclaim_expert, NULL);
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
        assert(!memcmp(reclaimed[e], expected, sizeof(expected)));
    }
    assert(!munmap((void *)map, bytes));
    stream_close(&file);
}

// The block-scaled sources a companion scale tags (composition.h, enum source), on hand-computed blocks.
static void check_scaled_sources(void)
{
    uint8_t pairs[32], e8m0[2] = {128, 125}, e4m3[32];
    for (unsigned i = 0; i < 32; ++i) pairs[i] = (uint8_t)(i % 16 | (15 - i % 16) << 4), e4m3[i] = (uint8_t)(0x38 + i);
    const float scales[1] = {0.25f};
    uint16_t bf16[32];
    for (unsigned i = 0; i < 32; ++i) {
        const float v = 0.01f * (float)i - 0.1f;
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        bf16[i] = (uint16_t)(bits >> 16);
    }
    const struct tensor fp4 = {"w", DTYPE_U8, 2, {1, 32}, pairs, 32}, fp4_scale = {"w_scale", DTYPE_U8, 2, {1, 2}, e8m0, 2};
    const struct tensor fp8 = {"v", DTYPE_F8_E4M3, 2, {1, 32}, e4m3, 32};
    const struct tensor blocks = {"b", DTYPE_BF16, 2, {1, 32}, (const uint8_t *)bf16, 64};
    const struct tensor f32_scale = {"s", DTYPE_F32, 2, {1, 1}, (const uint8_t *)scales, 4};
    float out[64];
    reference_widen_binding(&(struct binding){.tensor = &fp4, .source = SRC_MXFP4, .scale = &fp4_scale}, 0, 0, 64, out);
    for (unsigned i = 0; i < 64; ++i) {
        const uint8_t pair = pairs[i / 2];
        assert(out[i] == E2M1[i % 2 ? pair >> 4 : pair & 15] * (i < 32 ? 2.0f : 0.25f));
    }
    static uint8_t every[128 * 6];  // all 256 byte pairs, twice, at the smallest, small, unit, large and largest scales
    uint8_t exponents[48];
    for (unsigned i = 0; i < sizeof(every); ++i) every[i] = (uint8_t)(i * 37 + i / 256);
    for (unsigned b = 0; b < 48; ++b) exponents[b] = (const uint8_t[]){0, 1, 100, 127, 200, 254}[b % 6];
    const struct tensor all = {"a", DTYPE_U8, 2, {1, 1536}, every, sizeof(every)}, all_scale = {"a_scale", DTYPE_U8, 2, {1, 48}, exponents, 48};
    static float wide[1536];
    reference_widen_binding(&(struct binding){.tensor = &all, .source = SRC_MXFP4, .scale = &all_scale}, 0, 0, 1536, wide);
    for (unsigned i = 0; i < 1536; ++i) {
        const uint8_t pair = every[i / 2];
        const float want = E2M1[i % 2 ? pair >> 4 : pair & 15] * ldexpf(1, (int)exponents[i / 32] - 127);
        assert(!memcmp(&want, wide + i, sizeof(want)));
    }
    reference_widen_binding(&(struct binding){.tensor = &fp8, .source = SRC_MXFP8, .scale = &f32_scale}, 0, 0, 32, out);
    for (unsigned i = 0; i < 32; ++i) assert(out[i] == fp8_e4m3(e4m3[i]) * 0.25f);
    reference_widen_binding(&(struct binding){.tensor = &blocks, .source = SRC_E4M3_BLOCKS, .scale = &f32_scale}, 0, 0, 32, out);
    for (unsigned i = 0; i < 32; ++i) {
        const uint32_t bits = (uint32_t)bf16[i] << 16;
        float v;
        memcpy(&v, &bits, sizeof(v));
        assert(out[i] == e4m3_round(v / 0.25f) * 0.25f && (i != 1 || out[i] != v));
    }
    float x[64];
    for (unsigned i = 0; i < 64; ++i) x[i] = 0.37f * (float)i - 5;
    float y[2], w[128] = {0};
    w[3] = 1, w[64 + 40] = 1;
    tech_linear(x, 1, &(struct matrix){w, 2, 64, true}, NULL, y);
    // Block 0 peaks at 5 (scale 2^-6), block 1 at 18.31 (scale 2^-4): each input is E4M3 at its block's scale.
    assert(y[0] == e4m3_round(x[3] * 64) / 64 && y[1] == e4m3_round(x[40] * 16) / 16 && y[1] != x[40]);
    printf("test_expert_widen: MXFP4, MXFP8 and E4M3-block sources and the rounded inputs of their products match\n");
}

// The NEON rounding of product inputs (the runtime's, which the reference's moe_quantize_input and tech_linear call)
// against its scalar definition: the same
// bits on random blocks over many magnitudes, on E4M3 midpoints and their neighbours, on blocks whose largest magnitude
// sits just below a power of two or in the saturated range (448, 512) of its scale, on tiny values and on zeros.
static void scalar_blocks(float *x, size_t n)  // the definition, value by value (minifloat.h)
{
    for (size_t b = 0; b < n; b += 32) {
        float top = 0;
        for (size_t i = b; i < b + 32; ++i) top = fmaxf(top, fabsf(x[i]));
        if (top == 0) continue;
        const int e = ilogbf(top);
        const float s = ldexpf(1, (e < -84 ? -84 : e) - 8);
        for (size_t i = b; i < b + 32; ++i) x[i] = e4m3_round(x[i] / s) * s;
    }
}

static void check_input_rounding(void)
{
    enum { N = 32 * 4096 };
    static float x[N], want[N], got[N];
    uint64_t state = 20261220;
    const float steps[] = {1, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f, 2};
    for (size_t b = 0; b < N / 32; ++b) {
        const int exponent = (int)(b % 61) - 40;  // block magnitudes from 2^-40 to 2^20
        for (size_t i = 0; i < 32; ++i) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            const float unit = (float)(state >> 40) / (float)(1u << 24) * 2 - 1;  // [-1, 1)
            float v = ldexpf(unit, exponent);
            const unsigned kind = (unsigned)(state >> 20) % 8;
            const float s = ldexpf(1, exponent - 9), m = steps[state >> 12 & 7];
            if (kind == 1) v = copysignf((m + 0.0625f) * ldexpf(1, (int)(state >> 8 & 7)) * s, unit);  // a midpoint
            if (kind == 2) v = nextafterf(v, 0);
            if (kind == 3) v = (state >> 16 & 1) ? 0.0f : -0.0f;
            if (kind == 4) v = ldexpf(unit, exponent - 20);  // far below the block's scale: subnormal E4M3 or zero
            x[b * 32 + i] = v;
        }
        if (b % 5 == 0) x[b * 32 + 7] = nextafterf(ldexpf(1, exponent), 0);  // largest just below a power of two
        if (b % 5 == 1) x[b * 32 + 9] = ldexpf(470, exponent - 9);           // saturates at 448 times its scale
        if (b % 97 == 0) memset(x + b * 32, 0, 32 * sizeof(float));
    }
    memcpy(want, x, sizeof(x)), memcpy(got, x, sizeof(x));
    scalar_blocks(want, N);
    moe_quantize_input(got, N / 32, 32, false);
    assert(!memcmp(want, got, sizeof(want)));
    float y[64];
    for (unsigned i = 0; i < 64; ++i) y[i] = 0.37f * (float)i - 5;
    memcpy(want, y, sizeof(y));
    scalar_blocks(want, 64);
    e4m3_blocks_round(y, 64);
    assert(!memcmp(want, y, sizeof(y)) && want[40] != 0.37f * 40 - 5);
    printf("test_expert_widen: NEON E4M3 block rounding equals the reference's on %d values\n", N);
}

int main(void)
{
    check_input_rounding();
    check_scaled_sources();
    reclaimable_scratch();
    check_layout(true);
    check_layout(false);
    printf("test_expert_widen: both formats match all expert bytes, %zu scratch bytes and %zu copy bytes removed per expert\n",
           sizeof(interleaved), 2 * sizeof(interleaved));
    return 0;
}
