#pragma once

#include <stdio.h>

// Emit a fixed-width NEON kernel with four independent accumulators per row.
// The two-row kernel shares scale loads while preserving the original reduction and multiply order.
static void emit_norm_kernel(FILE *out, unsigned width, unsigned rows)
{
    fprintf(out, "static void emitted_rms_%u(row_t *x, const float *weight, float eps, row_t *y)\n{\n", rows);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned lane = 0; lane < 4; ++lane)
            fprintf(out, "    float32x4_t sum%u_%u = vdupq_n_f32(0);\n", r, lane);
    fprintf(out, "    for (unsigned i = 0; i < %u; i += 16) {\n", width);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned lane = 0; lane < 4; ++lane)
            fprintf(out, "        const float32x4_t x%u_%u = vld1q_f32(x[%u] + i + %u);\n"
                         "        sum%u_%u = vfmaq_f32(sum%u_%u, x%u_%u, x%u_%u);\n",
                    r, lane, r, 4 * lane, r, lane, r, lane, r, lane, r, lane);
    fputs("    }\n", out);
    for (unsigned r = 0; r < rows; ++r)
        fprintf(out, "    const float squares%u = vaddvq_f32(vaddq_f32(vaddq_f32(sum%u_0, sum%u_1), vaddq_f32(sum%u_2, sum%u_3)));\n"
                     "    const float inverse%u = 1.0f / sqrtf(squares%u / %u.0f + eps);\n",
                r, r, r, r, r, r, r, width);
    fprintf(out, "    for (unsigned i = 0; i < %u; i += 4) {\n        const float32x4_t scale = vld1q_f32(weight + i);\n", width);
    for (unsigned r = 0; r < rows; ++r)
        fprintf(out, "        vst1q_f32(y[%u] + i, vmulq_f32(scale, vmulq_n_f32(vld1q_f32(x[%u] + i), inverse%u)));\n", r, r, r);
    fputs("    }\n}\n\n", out);
}

static void emit_rms_norm(FILE *out, unsigned width)
{
    fputs("\n// Generated F32 weighted RMSNorm. The SME2 target uses a two-row NEON kernel for prefill.\n"
          "#if defined(__ARM_FEATURE_SME2)\n#define MODEL_EMITTED_RMS 1\n", out);
    fprintf(out, "_Static_assert(MODEL_WIDTH == %u && MODEL_WIDTH %% 16 == 0, \"emitted RMSNorm width\");\n\n", width);
    emit_norm_kernel(out, width, 1);
    emit_norm_kernel(out, width, 2);
    fputs("static void emitted_norm_rows(row_t *x, size_t offset, float eps, unsigned T, row_t *y)\n"
          "{\n"
          "    if (offset == SIZE_MAX) {\n"
          "        norm_rows(x, offset, eps, T, y);\n"
          "        return;\n"
          "    }\n"
          "    const float *weight = vector_f32(offset);\n"
          "    unsigned t = 0;\n"
          "    for (; t + 1 < T; t += 2) emitted_rms_2(x + t, weight, eps, y + t);\n"
          "    if (t < T) emitted_rms_1(x + t, weight, eps, y + t);\n"
          "}\n"
          "#else\n#define MODEL_EMITTED_RMS 0\n#define emitted_norm_rows norm_rows\n#endif\n\n", out);
}
