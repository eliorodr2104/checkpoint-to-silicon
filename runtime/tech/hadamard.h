#pragma once

// Same butterflies on the same pairs as the scalar loop (a + b, a + (-b)), so the result is bit-identical.
// Strides 1 and 2 stay inside a vector: [x0 x1 x2 x3] -> [x1+x0, x0-x1, x3+x2, x2-x3] -> pairs at distance 2.
static void hadamard(float *v, unsigned n, unsigned block)
{
    if (block >= 8 && block % 8 == 0) {
        static const float odd[4] = {1, -1, 1, -1}, high[4] = {1, 1, -1, -1};
        const float32x4_t s1 = vld1q_f32(odd), s2 = vld1q_f32(high);
        for (unsigned i = 0; i < n; i += 4) {
            float32x4_t x = vld1q_f32(v + i);
            x = vaddq_f32(vrev64q_f32(x), vmulq_f32(x, s1));
            x = vaddq_f32(vextq_f32(x, x, 2), vmulq_f32(x, s2));
            vst1q_f32(v + i, x);
        }
        for (unsigned base = 0; base < n; base += block)
            for (unsigned h = 4; h < block; h <<= 1)
                for (unsigned i = base; i < base + block; i += 2 * h)
                    for (unsigned j = i; j < i + h; j += 4) {
                        float32x4_t a = vld1q_f32(v + j), b = vld1q_f32(v + j + h);
                        vst1q_f32(v + j, vaddq_f32(a, b));
                        vst1q_f32(v + j + h, vsubq_f32(a, b));
                    }
        return;
    }
    for (unsigned base = 0; base < n; base += block)
        for (unsigned h = 1; h < block; h <<= 1)
            for (unsigned i = base; i < base + block; i += 2 * h)
                for (unsigned j = i; j < i + h; ++j) {
                    float a = v[j], b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
}
