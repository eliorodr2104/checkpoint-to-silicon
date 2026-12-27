#ifndef MODELC_KV_HEAD_FORMATS_H
#define MODELC_KV_HEAD_FORMATS_H

// int8, int8 keys and compact rotate a whole head with a power-of-two Hadamard.
// FP16, e4m3 and KIVI do not use that rotation.
#define KV_HEAD_FORMATS(width) ((((width) & ((width) - 1)) == 0) ? 0x3fu : 0x15u)

// Experimental codec only. Define the head width before inclusion, independently of format admission.
#ifdef KV_K8V4_WIDTH
#include <arm_neon.h>
#include <stddef.h>

enum { K8V4_ROWS = 128, K8V4_DIM = KV_K8V4_WIDTH };
_Static_assert(K8V4_DIM > 0 && K8V4_DIM % 16 == 0, "K8/V4 needs whole NEON tiles");

struct k8v4_group {
    struct {
        int8_t k[K8V4_DIM], v[K8V4_DIM / 2];
    } row[K8V4_ROWS];
    float ks[K8V4_DIM], vs[K8V4_ROWS];
};

static inline int8x8_t k8v4_round8(float32x4_t a, float32x4_t b)
{
    return vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(a)), vqmovn_s32(vcvtnq_s32_f32(b))));
}

// Close a group from the FP16 ring. Stride is measured in half elements, including other heads.
static inline void k8v4_keys(struct k8v4_group *g, const float16_t *keys, size_t stride)
{
    for (unsigned j = 0; j < K8V4_DIM; j += 8) {
        float16x8_t peak = vdupq_n_f16(0);
        for (unsigned i = 0; i < K8V4_ROWS; ++i)
            peak = vmaxq_f16(peak, vabsq_f16(vld1q_f16(keys + i * stride + j)));
        float32x4_t inv[2];
        for (unsigned h = 0; h < 2; ++h) {
            float32x4_t top = h ? vcvt_high_f32_f16(peak) : vcvt_f32_f16(vget_low_f16(peak));
            vst1q_f32(g->ks + j + 4 * h, vdivq_f32(top, vdupq_n_f32(127)));
            top = vbslq_f32(vceqzq_f32(top), vdupq_n_f32(1), top);
            inv[h] = vdivq_f32(vdupq_n_f32(127), top);
        }
        for (unsigned i = 0; i < K8V4_ROWS; ++i) {
            float16x8_t x = vld1q_f16(keys + i * stride + j);
            vst1_s8(g->row[i].k + j, k8v4_round8(vmulq_f32(vcvt_f32_f16(vget_low_f16(x)), inv[0]),
                                                 vmulq_f32(vcvt_high_f32_f16(x), inv[1])));
        }
    }
}

// Finite inputs in FP16 range. Each byte holds signed lanes j (low) and j+8 (high) within a 16-lane tile.
static inline void k8v4_value(struct k8v4_group *g, unsigned i, const float *v)
{
    float32x4_t peak = vdupq_n_f32(0);
    for (unsigned j = 0; j < K8V4_DIM; j += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(v + j)));
    const float top = vmaxvq_f32(peak), inv = top ? 7 / top : 0;
    g->vs[i] = top / 7;
    for (unsigned j = 0; j < K8V4_DIM; j += 16) {
        int8x8_t code[2];
        for (unsigned h = 0; h < 2; ++h) {
            const float *p = v + j + 8 * h;
            code[h] = k8v4_round8(vmulq_n_f32(vld1q_f32(p), inv), vmulq_n_f32(vld1q_f32(p + 4), inv));
        }
        vst1_s8(g->row[i].v + j / 2, vorr_s8(vand_s8(code[0], vdup_n_s8(15)), vshl_n_s8(code[1], 4)));
    }
}

static inline float32x4_t k8v4_widen(int16x4_t x)
{
    return vcvtq_f32_s32(vmovl_s16(x));
}

// Optional outputs allow attention to consume codes without materializing either row.
static inline float k8v4_dot(const struct k8v4_group *g, unsigned i, const float *query, float *key)
{
    float32x4_t sum = vdupq_n_f32(0);
    for (unsigned j = 0; j < K8V4_DIM; j += 8) {
        int16x8_t x = vmovl_s8(vld1_s8(g->row[i].k + j));
        for (unsigned h = 0; h < 2; ++h) {
            unsigned at = j + 4 * h;
            float32x4_t k = vmulq_f32(k8v4_widen(h ? vget_high_s16(x) : vget_low_s16(x)), vld1q_f32(g->ks + at));
            if (key) vst1q_f32(key + at, k);
            if (query) sum = vfmaq_f32(sum, k, vld1q_f32(query + at));
        }
    }
    return vaddvq_f32(sum);
}

static inline void k8v4_accumulate(const struct k8v4_group *g, unsigned i, float weight, float *out)
{
    const float scale = weight * g->vs[i];
    for (unsigned j = 0; j < K8V4_DIM; j += 16) {
        int8x8_t x = vld1_s8(g->row[i].v + j / 2);
        for (unsigned h = 0; h < 2; ++h) {
            int16x8_t v = vmovl_s8(vshr_n_s8(h ? x : vshl_n_s8(x, 4), 4));
            float *p = out + j + 8 * h;
            vst1q_f32(p, vfmaq_n_f32(vld1q_f32(p), k8v4_widen(vget_low_s16(v)), scale));
            vst1q_f32(p + 4, vfmaq_n_f32(vld1q_f32(p + 4), k8v4_widen(vget_high_s16(v)), scale));
        }
    }
}

static inline void k8v4_unpack(const struct k8v4_group *g, unsigned i, float *key, float *value)
{
    k8v4_dot(g, i, NULL, key);
    for (unsigned j = 0; j < K8V4_DIM; ++j) value[j] = 0;
    k8v4_accumulate(g, i, 1, value);
}
#endif
#endif
