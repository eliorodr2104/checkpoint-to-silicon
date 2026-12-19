// Gated DeltaNet (Yang, Kautz, Hatamizadeh, arXiv 2412.06464), FP32 reference implementation for the sequence mixer.
// One layer application over T tokens: in-projections, causal depthwise convolution with SiLU on q|k|v,
// q and k L2-normalized (q also by 1/sqrt(dk)), beta = sigmoid(b), g = -exp(A_log) softplus(a + dt_bias), the gated
// delta rule per value head
//     S <- e^g S;  S <- S + k (beta (v - S^T k))^T;  o = S^T q          (S: [dk][dv], the vendor's layout)
// then a gated RMSNorm per value head, norm(o) w act(z), act sigmoid or SiLU, and the out-projection.
// Value head h reads query/key head h / (v_heads / qk_heads) (consecutive value heads share a key head).
// With several updates per token (a product of delta rules), each head has that many keys, values and betas: the decay
// applies once, before the first, and o reads the state after the last. gate_first: the norm reads o act(z) instead.
// Checked against a pure-Python transcription of transformers' torch_recurrent_gated_delta_rule (tools/check_tech.py).
#pragma once

#include <stdbool.h>

struct deltanet_shape {
    unsigned width, qk_heads, v_heads, dk, dv, taps;  // taps: the convolution's kernel
    float eps;                                        // the gated norm's (the L2 norm's is fixed at 1e-6)
    bool sigmoid_gate;                                // the gated norm's act: sigmoid (else SiLU)
    unsigned updates;                                 // per token and head (1: one)
    bool gate_first;
    bool head_norm;                                   // the norm has a weight per value head and column (else per column)
};

// As stored by the vendor, in FP32. Channels of the convolution: q (qk_heads dk) | k (qk_heads updates dk) |
// v (v_heads updates dv), each head's updates together.
struct deltanet_weights {
    const float *qkv;           // [channels][width]
    const float *z;             // [v_heads dv][width]
    const float *b, *a;         // [v_heads updates][width], [v_heads][width]
    const float *conv;          // [channels][taps], tap taps - 1 multiplies the current token
    const float *a_log, *dt_bias;  // [v_heads]
    const float *norm;          // [dv] or [v_heads dv] (head_norm), the gated norm's weight (plain, not 1 + w)
    const float *out;           // [width][v_heads dv]
};

static inline unsigned deltanet_channels(const struct deltanet_shape *s)
{
    return (1 + s->updates) * s->qk_heads * s->dk + s->updates * s->v_heads * s->dv;
}

// y[T][width] for x[T][width]. state [v_heads][dk][dv] and ring [taps - 1][channels] (the convolution inputs of the
// previous positions, oldest first) are read and updated in place; NULL starts from zeros and keeps nothing.
void reference_deltanet(const struct deltanet_shape *s, const struct deltanet_weights *w, const float *x, unsigned T,
                        float *state, float *ring, float *y);

struct interpret_taps;
// Also exposes the gated, normalized mixer product before the output projection.
void reference_deltanet_tapped(const struct deltanet_shape *s, const struct deltanet_weights *w, const float *x, unsigned T,
                               float *state, float *ring, float *y, const struct interpret_taps *taps);

// The parts, for the kernel tests. Convolution with SiLU: in, out [T][channels].
void reference_deltanet_conv(const struct deltanet_shape *s, const float *conv, const float *in, unsigned T, float *ring,
                             float *out);
// q, k in place in conv's output layout ([T][channels]): L2-normalized per head, q by 1/sqrt(dk) too; g [T][v_heads]
// from a [T][v_heads], beta [T][v_heads updates] from b.
void reference_deltanet_inputs(const struct deltanet_shape *s, const struct deltanet_weights *w, float *qkv, const float *a,
                               const float *b, unsigned T, float *g, float *beta);
// The recurrence over T tokens: q, k, v read from qkv [T][channels]; out [T][v_heads][dv]; state as above (not NULL).
void reference_deltanet_scan(const struct deltanet_shape *s, const float *qkv, const float *g, const float *beta,
                             unsigned T, float *state, float *out);
