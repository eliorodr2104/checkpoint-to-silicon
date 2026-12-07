// Gated hyper-connections, FP32 reference: the residual scheme (Zhu et al., arXiv
// 2409.19606, in the vendor's gated low-rank form). The carry is n streams of width W, H[n][W]; there is no stream
// mixing matrix. A sublayer's read and the following write:
//     Hn     = RMSNorm of each stream (weight [n W])
//     m      = sigmoid(up silu(down Hn / n))            down [rank][n W], up [n W][rank]
//     x      = (1 / n) sum_s m_s * Hn_s                 the sublayer's input (no other norm before it)
//     w_s    = 2 sigmoid(inject Hn / n)_s               inject [n][n W]
//     H_s   += w_s y                                    after the sublayer computed y from x
// The final merge is a read without inject (then the unembedding, no other norm). The prologue copies the embedding
// into every stream. Norm weights are multipliers: a vendor's (1 + w) is added by the loader.
// Checked against a pure-Python transcription of transformers' Qwen4MoeTextGatedResidual (tools/check_tech.py).
#pragma once

struct hyper_shape { unsigned streams, width, rank; float eps; };
struct hyper_weights { const float *norm, *down, *up, *inject; };  // inject NULL: the final merge

void reference_hyper_expand(const struct hyper_shape *s, const float *x, unsigned T, float *H);
// x[T][W] from H[T][n W]; weights[T][n] when w->inject (else unused, may be NULL).
void reference_hyper_read(const struct hyper_shape *s, const struct hyper_weights *w, const float *H, unsigned T, float *x,
                          float *weights);
void reference_hyper_write(const struct hyper_shape *s, float *H, const float *y, const float *weights, unsigned T);
