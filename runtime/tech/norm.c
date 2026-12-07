// RMS norms (technology norm): over the width (FP16 weights) and per head (q/k norms). Included by native.c.

// The sum of squares in four accumulators of four lanes: other last bits than the C model's serial chain.
_Static_assert(MODEL_WIDTH % 16 == 0, "norm_half takes the width in steps of 16");
static void norm_half(const float *x, size_t offset, float *y)
{
    const float16_t *scale = (const float16_t *)operand(offset);
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (unsigned i = 0; i < MODEL_WIDTH; i += 16)
        for (unsigned k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(x + i + 4 * k), vld1q_f32(x + i + 4 * k));
    const float squares = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    const float inverse = 1.0f / sqrtf(squares / MODEL_WIDTH + MODEL_NORM_EPS);
    for (unsigned i = 0; i < MODEL_WIDTH; i += 4)
        vst1q_f32(y + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), inverse), vcvt_f32_f16(vld1_f16(scale + i))));
}

// RMS norm of each of `heads` heads of x with the FP16 weights at offset (q and k norms); none at SIZE_MAX.
static void head_norm(float *x, unsigned heads, size_t offset)
{
    if (offset == SIZE_MAX) return;
    const uint16_t *scale = operand(offset);
    for (unsigned h = 0; h < heads; ++h) {
        float *v = x + h * MODEL_HEAD_WIDTH, squares = 0;
        for (unsigned i = 0; i < MODEL_HEAD_WIDTH; ++i) squares += v[i] * v[i];
        float inverse = 1.0f / sqrtf(squares / MODEL_HEAD_WIDTH + MODEL_NORM_EPS);
        for (unsigned i = 0; i < MODEL_HEAD_WIDTH; ++i) v[i] = v[i] * inverse * fp16(scale[i]);
    }
}

// F32 vectors (lower's STORE_F32: a composition with block residuals keeps its vectors as FP32). n % 4 == 0.
static float dot_f32(const float *a, const float *b, unsigned n)
{
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    unsigned i = 0;
    for (; i + 16 <= n; i += 16)
        for (unsigned k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(a + i + 4 * k), vld1q_f32(b + i + 4 * k));
    for (; i < n; i += 4) s[0] = vfmaq_f32(s[0], vld1q_f32(a + i), vld1q_f32(b + i));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}

// RMS norm of n values, weighted by F32 weight (NULL: none).
static void rms_row(const float *x, unsigned n, float eps, const float *weight, float *y)
{
    const float inverse = 1.0f / sqrtf(dot_f32(x, x, n) / n + eps);
    for (unsigned i = 0; i < n; ++i) y[i] = weight ? weight[i] * (x[i] * inverse) : x[i] * inverse;
}

// A norm op over T rows of the width with F32 weights at offset (SIZE_MAX: none).
static void norm_rows(float (*x)[MODEL_WIDTH], size_t offset, float eps, unsigned T, float (*y)[MODEL_WIDTH])
{
    const float *weight = offset == SIZE_MAX ? NULL : vector_f32(offset);
    for (unsigned t = 0; t < T; ++t) rms_row(x[t], MODEL_WIDTH, eps, weight, y[t]);
}
