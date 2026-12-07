#pragma once

#include <stdio.h>

#include "kernel_plan.h"

static void emit_q4_rows(FILE *out, const struct kernel_tile *shape)
{
    const unsigned rows = shape->rows, header = 2 * rows;
    const size_t groups = shape->columns / EMITTED_Q4_GROUP;
    const size_t group_bytes = header + EMITTED_Q4_GROUP / 2 * rows, tile_bytes = header + groups * group_bytes;
    fprintf(out, "static void emitted_q4_%zu(const unsigned char *base, const struct activations *in, unsigned t,\n"
                 "                          float *y, unsigned begin, unsigned end)\n"
                 "{\n"
                 "    const unsigned char *tile = base + (size_t)(begin / %u) * %zu;\n"
                 "    for (unsigned row = begin; row < end; row += %u, tile += %zu) {\n"
                 "        const float32x4_t units = tile_units(tile);\n"
                 "        float32x4_t acc = vdupq_n_f32(0);\n"
                 "        const unsigned char *group = tile + %u;\n"
                 "#pragma clang loop unroll(disable)\n"
                 "        for (unsigned g = 0; g < %zu; ++g, group += %zu) {\n"
                 "            int32x4_t lo = vdupq_n_s32(0), hi = lo;\n",
            shape->columns, rows, tile_bytes, rows, tile_bytes, header, groups, group_bytes);
    for (unsigned u = 0; u < 2; ++u) {
        fprintf(out, "            const int8x16_t a%u = vld1q_s8(in->q[t] + 64 * g + %u);\n"
                     "            const int8x16_t b%u = vld1q_s8(in->q[t] + 64 * g + %u);\n",
                u, 16 * u, u, 32 + 16 * u);
        for (unsigned lane = 0; lane < 4; ++lane) {
            const unsigned k = 4 * u + lane;
            fprintf(out, "            const uint8x16_t w%u = vld1q_u8(group + %u);\n"
                         "            lo = vusdotq_laneq_s32(lo, vandq_u8(w%u, vdupq_n_u8(15)), a%u, %u);\n"
                         "            hi = vusdotq_laneq_s32(hi, vshrq_n_u8(w%u, 4), b%u, %u);\n",
                    k, header + 16 * k, k, u, lane, k, u, lane);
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
    fprintf(out, "#ifdef C2SI_Q4_KERNELS_ONLY\n"
                 "_Static_assert(QUANT_GROUP == %u, \"emitted Q4 group width\");\n\n", EMITTED_Q4_GROUP);
    for (unsigned i = 0; i < plan->count; ++i) emit_q4_rows(out, plan->tile + i);
    fputs("static bool emitted_q4_rows(const unsigned char *base, const struct activations *in, unsigned first,\n"
          "                            float *y, unsigned begin, unsigned end)\n"
          "{\n"
          "    switch (in->cols) {\n", out);
    for (unsigned i = 0; i < plan->count; ++i)
        fprintf(out, "    case %zu: emitted_q4_%zu(base, in, first, y, begin, end); return true;\n",
                plan->tile[i].columns, plan->tile[i].columns);
    fputs("    default: return false;\n"
          "    }\n"
          "}\n"
          "#else\n", out);
}
