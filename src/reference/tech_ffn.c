// Feed-forward in FP32: down(SiLU(gate x) up x), or down(relu2(up x)) with a clamped squared ReLU.
#include <math.h>

#include "interpret.h"
#include "../../runtime/tech/expf.h"

struct silu_job { float *gate; const float *up; };

static void silu_elements(const void *context, size_t begin, size_t end)
{
    const struct silu_job *j = context;
    size_t i = begin;
    for (; i + 4 <= end; i += 4) {  // libm's expf four at a time (expf.h), then the same operations
        const float32x4_t g = vld1q_f32(j->gate + i);
        const float32x4_t s = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1), expf_libm(vnegq_f32(g))));
        vst1q_f32(j->gate + i, vmulq_f32(s, vld1q_f32(j->up + i)));
    }
    for (; i < end; ++i) j->gate[i] = j->gate[i] / (1 + expf(-j->gate[i])) * j->up[i];
}

void tech_silu(float *gate, const float *up, size_t count)
{
    parallel_for(count, 16384, &(struct silu_job){gate, up}, silu_elements);
}

void tech_relu2_tanh(float *x, size_t count, float clamp)
{
    for (size_t i = 0; i < count; ++i) {
        const float r = clamp * fmaxf(tanhf(x[i] / clamp), 0);
        x[i] = r * r;
    }
}

void tech_ffn(const struct ffn_p *p, const struct matrix *w, const float *x, size_t T, float *out,
              const struct interpret_taps *taps)
{
    const size_t F = p->hidden;
    float *gate = tech_scratch(SCRATCH_GATE, T * F), *up = tech_scratch(SCRATCH_UP, T * F);
    double blas = 0, t0 = seconds();
    if (p->activation == ACT_RELU2_TANH) {
        tech_linear(x, T, w + (SLOT_FFN_UP - SLOT_FFN_GATE), NULL, gate);
        tech_relu2_tanh(gate, T * F, p->clamp);
    } else {
        tech_linear(x, T, w + (SLOT_FFN_GATE - SLOT_FFN_GATE), NULL, gate);
        tech_linear(x, T, w + (SLOT_FFN_UP - SLOT_FFN_GATE), NULL, up);
    }
    blas += seconds() - t0;
    if (p->activation == ACT_SWIGLU) tech_silu(gate, up, T * F);
    if (taps && taps->tap) taps->tap(taps->context, TAP_DOWN, gate, T, F);
    t0 = seconds();
    tech_linear(gate, T, w + (SLOT_FFN_DOWN - SLOT_FFN_GATE), NULL, out);
    blas += seconds() - t0;
    timers[TIME_BLOCK_BLAS] += blas;
}
