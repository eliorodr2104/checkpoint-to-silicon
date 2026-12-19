// Gated DeltaNet run-time kernels. See src/reference/tech_deltanet.h for the reference arithmetic. The matrix
// products (in_proj_qkv, z, a, b and out_proj) are the driver's quantized products; these kernels do the rest.
// Layouts: qkv [T][channels] (q | k | v, channels = 2 qk_heads dk + v_heads dv); g, beta [T][v_heads]; out [T][v_heads][dv];
// the state S per value head [dk][dv] stored tiled, [dv / 32][dk][32] (each tile a contiguous 16 KB stream: decode
// measured ~1.5-2x faster than row-major [dk][dv] on one core), FP32 (or FP16, deltanet_step_half); the convolution
// weights [taps][channels] (the vendor's [channels][taps] transposed by lower) and its ring [ring][channels], position
// p in slot p % ring.
#pragma once

#include <stdbool.h>
#include <stddef.h>

struct deltanet_p {
    unsigned qk_heads, v_heads, dk, dv, taps, ring;  // dk, dv multiples of 32; ring >= taps - 1 (+ draft depth)
    float eps;                                        // the gated norm's
    bool sigmoid_gate;                                // the gated norm's act: sigmoid, else SiLU
    // updates > 1: per token one q and `updates` (k, v, beta) per head, [head][update][dim], the decay before the first
    // update and the output after the last; the input channels q | k | v are qk dk + updates (qk dk + v dv).
    unsigned updates;
    bool gate_first, head_norm, split;  // the norm of o act(z) (else act(z) after it); weights per value head; q, k, v
                                        // as three projections
};

// The convolution's channels (its ring's row): deltanet_width with one update.
static inline unsigned deltanet_conv_width(const struct deltanet_p *p)
{
    const unsigned u = p->updates > 1 ? p->updates : 1;
    return p->qk_heads * p->dk * (1 + u) + u * p->v_heads * p->dv;
}

// Causal depthwise convolution with SiLU of T tokens starting at `position`, reading earlier inputs from the ring and
// storing these into it.
static void deltanet_conv(const struct deltanet_p *p, const float *weight, float *ring, unsigned position, const float *in,
                          unsigned T, float *out);
// q, k L2-normalized in place (q also by 1/sqrt(dk)); g, beta from a, b [T][v_heads].
static void deltanet_inputs(const struct deltanet_p *p, const float *a_log, const float *dt_bias, float *qkv, const float *a,
                            const float *b, unsigned T, float *g, float *beta);
// One token, value heads [h0, h1): the decay, the delta update and the readout in one pass over the state per head.
static void deltanet_step(const struct deltanet_p *p, float *state, const float *qkv, const float *g, const float *beta,
                          float *out, unsigned h0, unsigned h1);
static void deltanet_step_half(const struct deltanet_p *p, __fp16 *state, const float *qkv, const float *g,
                               const float *beta, float *out, unsigned h0, unsigned h1);
// T tokens, value heads [h0, h1), chunks of DELTANET_CHUNK (the WY form). scratch: deltanet_scratch(p) floats.
#define DELTANET_CHUNK 64
#define DELTANET_TILE 32
static size_t deltanet_scratch(const struct deltanet_p *p);
static void deltanet_chunk(const struct deltanet_p *p, float *state, const float *qkv, const float *g, const float *beta,
                           unsigned T, float *out, unsigned h0, unsigned h1, float *scratch);
// The same with every product on the SME unit (FP32 FMOPA), for one thread per unit.
#ifndef DELTANET_SME
#ifdef __ARM_FEATURE_SME2
#define DELTANET_SME 1
#else
#define DELTANET_SME 0
#endif
#endif
#if DELTANET_SME
static void deltanet_chunk_sme(const struct deltanet_p *p, float *state, const float *qkv, const float *g, const float *beta,
                               unsigned T, float *out, unsigned h0, unsigned h1, float *scratch);
#endif
// The state between the vendor's layout [v_heads][dk][dv] and the tiled one (snapshots, tests).
static void deltanet_tile(const struct deltanet_p *p, const float *plain, float *tiled);
static void deltanet_untile(const struct deltanet_p *p, const float *tiled, float *plain);
// y [T][v_heads dv] = RMSNorm(o) weight act(z) per value head (z [T][v_heads dv]), or RMSNorm(o act(z)) weight with
// gate_first; weight [dv], or [v_heads][dv] with head_norm. y may be o.
static void deltanet_gated_norm(const struct deltanet_p *p, const float *weight, const float *o, const float *z, unsigned T,
                                float *y);
