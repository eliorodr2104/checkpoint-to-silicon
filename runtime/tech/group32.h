#include "group32_kernel.h"

static void g32_packed_product(size_t offset, unsigned bits, unsigned rows, unsigned cols,
                               const int8_t *input, const float *scale, float *y, unsigned tokens)
{
    check(tokens && tokens <= 8 && cols && !(cols % 32), "invalid packed group32 batch");
    struct g32_job job = {weight_start + offset, input, scale, y, rows, cols, tokens, bits};
    span_run(g32_rows, &job, rows, 128);
}

static void g32_product(size_t offset, unsigned bits, unsigned rows, unsigned cols, const float *x, float *y, unsigned tokens)
{
    static struct scratch workspace;
    const unsigned groups = cols / 32;
    check(cols && !(cols % 32) && cols <= 131072 && (bits == 2 || bits == 3 || bits == 4 || bits == 8), "invalid group32 product");
    const unsigned batch = tokens < 8 ? tokens : 8;
    const size_t bytes = batch * (cols + groups * sizeof(float));
    float *scale = scratch_workspace(&workspace, bytes, 8 * (size_t)131072 * 9 / 8);
    int8_t *input = (int8_t *)(scale + batch * groups);
    for (unsigned first = 0; first < tokens; first += batch) {
        unsigned n = tokens - first < batch ? tokens - first : batch;
        g32_pack(x + (size_t)first * cols, n * groups, input, scale);
        g32_packed_product(offset, bits, rows, cols, input, scale, y + (size_t)first * rows, n);
    }
}

#if SME_PREFILL && MODEL_COMPACT_HYPER
// Match g32_pack's group scale and nearest-even codes, keeping the dequantized values in the shared FP32 transpose.
static void g32_transpose_task(const struct phase *p, unsigned unit)
{
    (void)p;
    const unsigned chunks = g32_chunks();
    const unsigned tile = unit / chunks, first = unit % chunks * G32_TRANSPOSE_COLS;
    const unsigned end = first + G32_TRANSPOSE_COLS < bf.cols ? first + G32_TRANSPOSE_COLS : bf.cols;
    float *out = bf.xt + (size_t)tile * bf.cols * 32;
    const float *x = bf.job[0].input;
    const unsigned start = tile * 32;
    for (unsigned c = first; c < end; c += 32) {
        for (unsigned r = 0; r < 32; r += 4) {
            float32x4_t v[8][4];
            for (unsigned j = 0; j < 4; ++j) {
                unsigned t = start + r + j;
                if (t >= bf.T) {
                    for (unsigned k = 0; k < 8; ++k) v[k][j] = vdupq_n_f32(0);
                    continue;
                }
                const float *a = x + (size_t)t * bf.cols + c;
                const float s = g32_scale(a), inv = 1 / s;
                for (unsigned k = 0; k < 8; ++k)
                    v[k][j] = vmulq_n_f32(vrndnq_f32(vmulq_n_f32(vld1q_f32(a + 4 * k), inv)), s);
            }
            for (unsigned k = 0; k < 8; ++k) {
                transpose4(v[k]);
                for (unsigned j = 0; j < 4; ++j) vst1q_f32(out + (c + 4 * k + j) * 32 + r, v[k][j]);
            }
        }
    }
}

// Decode four rows at a time straight into the worker's 32-row panel. All signed codes fit exactly in FP16.
static void g32_panel(float *panel, const struct bf16_job *m, unsigned r0, unsigned rows, unsigned bits)
{
    const unsigned groups = bf.cols / 32;
    const _Float16 *scales = (const _Float16 *)m->weight;
    const int8_t *codes = (const int8_t *)(scales + (size_t)m->rows * groups);
    if (rows < 32) memset(panel, 0, (size_t)bf.cols * 32 * sizeof(float));
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned r = 0; r < rows; r += 4) {
            int8x16_t a[4], b[4];
            float s[4];
            for (unsigned j = 0; j < 4; ++j) {
                if (r + j >= rows) {
                    a[j] = b[j] = vdupq_n_s8(0);
                    s[j] = 0;
                    continue;
                }
                const size_t at = (size_t)(r0 + r + j) * groups + g;
                g32_unpack(codes + at * (4 * bits), bits, a + j, b + j);
                s[j] = (float)scales[at];
            }
            for (unsigned k = 0; k < 4; ++k) {
                float32x4_t lo[4], hi[4];
                for (unsigned j = 0; j < 4; ++j) {
                    const int8x16_t v = k < 2 ? a[j] : b[j];
                    const float16x8_t f = vcvtq_f16_s16(k % 2 ? vmovl_high_s8(v) : vmovl_s8(vget_low_s8(v)));
                    lo[j] = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(f)), s[j]);
                    hi[j] = vmulq_n_f32(vcvt_high_f32_f16(f), s[j]);
                }
                transpose4(lo), transpose4(hi);
                float *out = panel + (32 * g + 8 * k) * 32 + r;
                for (unsigned j = 0; j < 4; ++j) {
                    vst1q_f32(out + j * 32, lo[j]);
                    vst1q_f32(out + (4 + j) * 32, hi[j]);
                }
            }
        }
}
#endif

#if MODEL_COMPACT_HYPER
static void g32_hyper_product(size_t offset, unsigned bits, unsigned rows, unsigned cols, const float *x, float *y, unsigned tokens,
                              bool sme, size_t inject_offset, unsigned streams, float *inject)
{
#if SME_PREFILL
    if (sme && tokens > 1) {
        check(cols && !(cols % 32) && cols <= 131072 && (bits == 4 || bits == 8), "invalid compact group32 product");
        const unsigned widths[] = {bits, 8};
        struct bf16_job jobs[2] = {{bf16_rows(offset), x, y, rows}};
        if (inject) jobs[1] = (struct bf16_job){bf16_rows(inject_offset), x, inject, streams};
        panel_multiply(inject ? 2 : 1, jobs, cols, tokens, widths);
        return;
    }
#else
    (void)sme;
#endif
    if (inject && tokens == 1) {
        // Down and injection see the same normalized row. Pack it once per decode read.
        int8_t input[MIX_CHANNELS];
        float scales[MIX_CHANNELS / 32];
        check(cols == MIX_CHANNELS, "invalid compact hyper input");
        g32_pack(x, MIX_CHANNELS / 32, input, scales);
        g32_packed_product(offset, bits, rows, cols, input, scales, y, 1);
        kscope_set(K_HYPER, 8);
        g32_packed_product(inject_offset, 8, streams, cols, input, scales, inject, 1);
    } else {
        g32_product(offset, bits, rows, cols, x, y, tokens);
        if (inject) {
            kscope_set(K_HYPER, 8);
            g32_product(inject_offset, 8, streams, cols, x, inject, tokens);
        }
    }
}
#endif
