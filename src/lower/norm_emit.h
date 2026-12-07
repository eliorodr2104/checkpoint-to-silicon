#pragma once

#include <stdio.h>

#include "kernel_plan.h"

// Emit a fixed-width NEON kernel with four independent accumulators per row.
// The two-row kernel shares scale loads while preserving the original reduction and multiply order.
static void emit_norm_kernel(FILE *out, size_t width, unsigned rows, enum rms_weights weights)
{
    const bool half = weights == RMS_WEIGHTS_F16;
    fprintf(out, "static void emitted_rms_%u(row_t *x, const %s *weight, float eps, row_t *y)\n{\n",
            rows, half ? "float16_t" : "float");
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned lane = 0; lane < 4; ++lane)
            fprintf(out, "    float32x4_t sum%u_%u = vdupq_n_f32(0);\n", r, lane);
    fprintf(out, "    for (unsigned i = 0; i < %zu; i += %u) {\n", width, EMITTED_RMS_COLUMNS);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned lane = 0; lane < 4; ++lane)
            fprintf(out, "        const float32x4_t x%u_%u = vld1q_f32(x[%u] + i + %u);\n"
                         "        sum%u_%u = vfmaq_f32(sum%u_%u, x%u_%u, x%u_%u);\n",
                    r, lane, r, 4 * lane, r, lane, r, lane, r, lane, r, lane);
    fputs("    }\n", out);
    for (unsigned r = 0; r < rows; ++r)
        fprintf(out, "    const float squares%u = vaddvq_f32(vaddq_f32(vaddq_f32(sum%u_0, sum%u_1), vaddq_f32(sum%u_2, sum%u_3)));\n"
                     "    const float inverse%u = 1.0f / sqrtf(squares%u / %zu.0f + eps);\n",
                r, r, r, r, r, r, r, width);
    fprintf(out, "    for (unsigned i = 0; i < %zu; i += 4) {\n        const float32x4_t scale = %s;\n",
            width, half ? "vcvt_f32_f16(vld1_f16(weight + i))" : "vld1q_f32(weight + i)");
    for (unsigned r = 0; r < rows; ++r)
        fprintf(out, half ? "        vst1q_f32(y[%u] + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x[%u] + i), inverse%u), scale));\n"
                          : "        vst1q_f32(y[%u] + i, vmulq_f32(scale, vmulq_n_f32(vld1q_f32(x[%u] + i), inverse%u)));\n",
                r, r, r);
    fputs("    }\n}\n\n", out);
}

static void emit_rms_norm(FILE *out, const struct rms_kernel_plan *plan)
{
    fputs("\n#if defined(__ARM_FEATURE_SME2)\n#define MODEL_EMITTED_RMS 1\n", out);
    fprintf(out, "_Static_assert(MODEL_WIDTH == %zu && MODEL_WIDTH %% %u == 0, \"emitted RMSNorm width\");\n\n",
            plan->tile.columns, EMITTED_RMS_COLUMNS);
    emit_norm_kernel(out, plan->tile.columns, 1, plan->weights);
    if (plan->weights == RMS_WEIGHTS_F16) {
        fputs("static void emitted_step_norm(const struct phase *p, unsigned t)\n"
              "{\n"
              "    (void)p;\n"
              "    step_add_residual(t);\n"
              "    emitted_rms_1(step.x + t, (const float16_t *)operand(step.norm), MODEL_NORM_EPS, step.normalized + t);\n"
              "}\n"
              "static void emitted_norm_tokens(unsigned T, bool add, size_t offset)\n"
              "{\n"
              "    norm_tokens_apply(T, add, offset, emitted_step_norm);\n"
              "}\n"
              "#else\n#define MODEL_EMITTED_RMS 0\n#define emitted_norm_tokens norm_tokens\n#endif\n\n", out);
        return;
    }

    emit_norm_kernel(out, plan->tile.columns, plan->tile.rows, plan->weights);
    fputs("static void emitted_norm_rows(row_t *x, size_t offset, float eps, unsigned T, row_t *y)\n"
          "{\n"
          "    if (offset == SIZE_MAX) {\n"
          "        norm_rows(x, offset, eps, T, y);\n"
          "        return;\n"
          "    }\n"
          "    const float *weight = vector_f32(offset);\n"
          "    unsigned t = 0;\n", out);
    const unsigned rows = plan->tile.rows;
    fprintf(out, "    for (; T - t >= %u; t += %u) emitted_rms_%u(x + t, weight, eps, y + t);\n", rows, rows, rows);
    fputs("    if (t < T) emitted_rms_1(x + t, weight, eps, y + t);\n"
          "}\n"
          "#else\n#define MODEL_EMITTED_RMS 0\n#define emitted_norm_rows norm_rows\n#endif\n\n", out);
}
