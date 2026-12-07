// Short causal convolutions (technology conv, and an attention's k/v convolutions): depthwise over the last taps
// positions, the earlier ones from a ring of the last CONV_RING positions' inputs (a state class: drafts rewind by
// position; a restart is possible within the ring, MODEL_RESTART_MARGIN). Included by native.c.
#ifndef MODEL_CONV_RING_SLOTS
#define MODEL_CONV_RING_SLOTS 16  // layout of older generated schedules
#endif
#define CONV_RING MODEL_CONV_RING_SLOTS  // generated forward.h uses this stride
_Static_assert(CONV_RING >= 4 - 1 + 8, "convolution ring: taps - 1 + a draft block");

// Callers only request taps inside the causal history, and output is separate from the input.
static const float *conv_input(const float *x, const float *ring, unsigned width, unsigned position, unsigned t, unsigned back)
{
    return t >= back ? x + (size_t)(t - back) * width : ring + (size_t)((position + t - back) % CONV_RING) * width;
}

#if MODEL_GPU_HYBRID_CONV
static bool conv_metal(const float *x, const float *ring, const float *fixed, const float *dynamic, unsigned channels,
                        unsigned head, unsigned taps, unsigned T, unsigned position, float *out)
{
    if (!hybrid_prefill || !(hybrid_ops & HYBRID_CONV) || T < 2) return false;
    const size_t offset = (uintptr_t)fixed - (uintptr_t)weight_start;
    if (!gpu_hybrid_conv(x, ring, CONV_RING, offset, dynamic, channels, head, taps, T, position, out)) return false;
    ++hybrid_conv_batches;
    return true;
}
#endif

// The static kind: x (T x C) with the ring (earlier positions), w: C x taps (the last tap on the current token),
// out = (sum + x) / sqrt(taps + 1).
static void convolve(const float *x, const float *ring, unsigned C, unsigned taps, unsigned T, unsigned position,
                     const float *w, float *out)
{
#if MODEL_GPU_HYBRID_CONV
    if (conv_metal(x, ring, w, NULL, C, 0, taps, T, position, out)) return;
#endif
    const float divisor = sqrtf(taps + 1.0f);
    for (unsigned t = 0; t < T; ++t) {
        const unsigned first = position + t < taps ? taps - 1 - (position + t) : 0;
        const float *current = x + (size_t)t * C;
        float *y = out + (size_t)t * C;
        unsigned c = 0;
        if (taps == 4) {
            const float *rows[4];
            for (unsigned j = first; j < 4; ++j) rows[j] = conv_input(x, ring, C, position, t, 3 - j);
            for (; c + 4 <= C; c += 4) {
                const float32x4x4_t weights = vld4q_f32(w + 4 * c);
                float32x4_t sum = vdupq_n_f32(0);
                for (unsigned j = first; j < 4; ++j)
                    sum = vaddq_f32(sum, vmulq_f32(weights.val[j], vld1q_f32(rows[j] + c)));
                vst1q_f32(y + c, vdivq_f32(vaddq_f32(sum, vld1q_f32(current + c)), vdupq_n_f32(divisor)));
            }
        }
        for (; c < C; ++c) {
            float sum = 0;
            for (unsigned j = first; j < taps; ++j)
                sum += w[c * taps + j] * conv_input(x, ring, C, position, t, taps - 1 - j)[c];
            y[c] = (sum + current[c]) / divisor;
        }
    }
}

// The block's inputs join the ring.
static void remember(const float *x, float *ring, unsigned C, unsigned T, unsigned position)
{
    for (unsigned t = T > CONV_RING ? T - CONV_RING : 0; t < T; ++t)
        memcpy(ring + (size_t)((position + t) % CONV_RING) * C, x + (size_t)t * C, C * sizeof(float));
}

// The dynamic kind (heads of head channels): tap j (distance j) weighs x[t - j] by fixed[j][c] + the token's weight of
// its head (dynamic: T x heads x taps), out = (sum + x) / sqrt(2 taps + 1).
static void convolve_dynamic(const float *x, const float *ring, unsigned heads, unsigned head, unsigned taps, unsigned T,
                             unsigned position, const float *fixed, const float *dynamic, float *out)
{
    const unsigned C = heads * head;
#if MODEL_GPU_HYBRID_CONV
    if (conv_metal(x, ring, fixed, dynamic, C, head, taps, T, position, out)) return;
#endif
    const float divisor = sqrtf(2 * taps + 1.0f);
    for (unsigned t = 0; t < T; ++t) {
        const unsigned live = taps < position + t + 1 ? taps : position + t + 1;
        const float *current = x + (size_t)t * C;
        float *y = out + (size_t)t * C;
        for (unsigned h = 0; h < heads; ++h) {
            const float *d = dynamic + ((size_t)t * heads + h) * taps;
            const unsigned end = (h + 1) * head;
            unsigned c = h * head;
            for (; c + 4 <= end; c += 4) {
                float32x4_t sum = vdupq_n_f32(0);
                for (unsigned j = 0; j < live; ++j) {
                    const float32x4_t w = vaddq_f32(vld1q_f32(fixed + (size_t)j * C + c), vdupq_n_f32(d[j]));
                    const float32x4_t v = vld1q_f32(conv_input(x, ring, C, position, t, j) + c);
                    sum = vaddq_f32(sum, vmulq_f32(v, w));
                }
                vst1q_f32(y + c, vdivq_f32(vaddq_f32(sum, vld1q_f32(current + c)), vdupq_n_f32(divisor)));
            }
            for (; c < end; ++c) {
                float sum = 0;
                for (unsigned j = 0; j < live; ++j)
                    sum += conv_input(x, ring, C, position, t, j)[c] * (fixed[(size_t)j * C + c] + d[j]);
                y[c] = (sum + current[c]) / divisor;
            }
        }
    }
}

// A conv op over T rows of the width: weights (F32, width x taps) at offset, its ring in ring.
static void conv_rows(float (*x)[MODEL_WIDTH], float *ring, size_t offset, unsigned taps, unsigned T, unsigned position,
                      float (*y)[MODEL_WIDTH])
{
    const uint64_t mark = detail_start();
    convolve(x[0], ring, MODEL_WIDTH, taps, T, position, vector_f32(offset), y[0]);
    remember(x[0], ring, MODEL_WIDTH, T, position);
    detail_end(DETAIL_CONV, mark);
}
