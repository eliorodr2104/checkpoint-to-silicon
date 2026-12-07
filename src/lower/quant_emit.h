#pragma once

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Packed affine Q4, four output rows by one token on NEON/i8mm. Specialize at most the three dimensions of the
// lowered driver, keeping the ordinary kernel for every other width, weight layout, or activation plane.
struct q4_kernel_plan { size_t columns[3]; unsigned count; };

static struct q4_kernel_plan plan_q4(size_t width, size_t query, size_t hidden)
{
    struct q4_kernel_plan plan = {0};
    const char *enable = getenv("MODELC_EMIT_Q4");
    if (!enable || strcmp(enable, "1")) return plan;
    const size_t widths[] = {width, query, hidden};
    for (unsigned i = 0; i < 3; ++i) {
        const size_t n = widths[i];
        if (!n || n % 64) continue;
        if (i && n == width) continue;
        if (i == 2 && n == query) continue;
        plan.columns[plan.count++] = n;
    }
    return plan;
}

static void emit_q4_rows(FILE *out, size_t cols)
{
    const size_t groups = cols / 64;
    const size_t group_bytes = 8 + 32 * 4, tile_bytes = 8 + groups * group_bytes;
    fprintf(out, "static void emitted_q4_%zu(const unsigned char *base, const struct activations *in, unsigned t,\n"
                 "                          float *y, unsigned begin, unsigned end)\n"
                 "{\n"
                 "    const unsigned char *tile = base + (size_t)(begin / 4) * %zu;\n"
                 "    for (unsigned row = begin; row < end; row += 4, tile += %zu) {\n"
                 "        const float32x4_t units = tile_units(tile);\n"
                 "        float32x4_t acc = vdupq_n_f32(0);\n"
                 "        const unsigned char *group = tile + 8;\n"
                 "#pragma clang loop unroll(disable)\n"
                 "        for (unsigned g = 0; g < %zu; ++g, group += %zu) {\n"
                 "            int32x4_t lo = vdupq_n_s32(0), hi = lo;\n",
            cols, tile_bytes, tile_bytes, groups, group_bytes);
    for (unsigned u = 0; u < 2; ++u) {
        fprintf(out, "            const int8x16_t a%u = vld1q_s8(in->q[t] + 64 * g + %u);\n"
                     "            const int8x16_t b%u = vld1q_s8(in->q[t] + 64 * g + %u);\n",
                u, 16 * u, u, 32 + 16 * u);
        for (unsigned lane = 0; lane < 4; ++lane) {
            const unsigned k = 4 * u + lane;
            fprintf(out, "            const uint8x16_t w%u = vld1q_u8(group + %u);\n"
                         "            lo = vusdotq_laneq_s32(lo, vandq_u8(w%u, vdupq_n_u8(15)), a%u, %u);\n"
                         "            hi = vusdotq_laneq_s32(hi, vshrq_n_u8(w%u, 4), b%u, %u);\n",
                    k, 8 + 16 * k, k, u, lane, k, u, lane);
        }
    }
    // Each integer chain is bounded by 32*15*128. Only the integer grouping changes; keep the FP32 groups and epilogue.
    fputs("            const int32x4_t dot = vaddq_s32(lo, hi);\n"
          "            float32x4_t lows, scales;\n"
          "            tile_header(group, units, &lows, &scales);\n"
          "            acc = vfmaq_f32(acc, vcvtq_f32_s32(dot), vmulq_n_f32(scales, in->scale[t][g]));\n"
          "            acc = vfmaq_n_f32(acc, lows, in->sums[t][g]);\n"
          "            if (CENTERED_CORRECTION)\n"
          "                acc = vfmaq_n_f32(acc, vmulq_n_f32(scales, 7.5f), in->rest[t][g]);\n"
          "        }\n"
          "        vst1q_f32(y + row, acc);\n"
          "    }\n"
          "}\n\n", out);
}

// native.c includes this prefix after the packed-layout helpers. The late include emits the driver as usual.
static void emit_q4_forward(FILE *out, const struct q4_kernel_plan *plan)
{
    fputs("#ifdef C2SI_Q4_KERNELS_ONLY\n"
          "_Static_assert(QUANT_GROUP == 64, \"emitted Q4 group width\");\n\n", out);
    for (unsigned i = 0; i < plan->count; ++i) emit_q4_rows(out, plan->columns[i]);
    fputs("static bool emitted_q4_rows(const unsigned char *base, const struct activations *in, unsigned first,\n"
          "                            float *y, unsigned begin, unsigned end)\n"
          "{\n"
          "    switch (in->cols) {\n", out);
    for (unsigned i = 0; i < plan->count; ++i)
        fprintf(out, "    case %zu: emitted_q4_%zu(base, in, first, y, begin, end); return true;\n",
                plan->columns[i], plan->columns[i]);
    fputs("    default: return false;\n"
          "    }\n"
          "}\n"
          "#else\n", out);
}
