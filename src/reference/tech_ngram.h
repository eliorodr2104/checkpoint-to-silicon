// Hashed n-gram embedding injected into the residual streams, FP32 reference for
// Engram-style conditional memory. Per token t with ids c_0 = id_t, c_1, ..., c_{order-1} (earlier ids, or eos when
// an eos lies between: an n-gram never crosses an end of sequence, and the history starts with eos):
//     mixed_n = c_0 m_0 ^ c_1 m_1 ^ ... ^ c_{n-1} m_{n-1}                 n = 2 .. order, unsigned 64-bit, no overflow
//     row_h   = offset_h + mixed_n mod size_h                            heads_per heads per n, sizes distinct primes
//     e       = the heads' rows concatenated: [(order - 1) heads_per][row]
// and with key [n W][E], value [W][E] (E = the concatenated width), the streams H[n][W] get
//     kn_s = RMSNorm(key e)_s,  qn_s = RMSNorm(H_s),  v = value e
//     a_s  = <kn_s, qn_s> / sqrt(W);   a_s = sign(a_s) sqrt(max(|a_s|, 1e-6))
//     u_s  = sigmoid(a_s) v
//     H_s += u_s + SiLU(causal depthwise conv of RMSNorm(u)_s, kernel taps, dilation)     (channels n W, no bias)
// before the layer's first read. Norms are per stream of W with multiplier weights [n W] (a vendor's 1 + w is added
// by the loader). Checked against a pure-Python transcription of transformers' Qwen4MoeTextNGramEmbedding and
// Qwen4MoeTextPLELayer (tools/check_tech.py).
#pragma once

#include <stdint.h>

#define NGRAM_MAX_ORDER 4
#define NGRAM_MAX_HEADS 32

struct ngram_hash {
    unsigned order, heads_per;            // order: longest n-gram (3); heads per n-gram length (8)
    uint32_t eos;
    uint64_t multiplier[NGRAM_MAX_ORDER];
    uint64_t size[NGRAM_MAX_HEADS], offset[NGRAM_MAX_HEADS];
    uint64_t rows;                        // the table's rows: the sizes' sum padded to a multiple of `divisible`
};

// The vendor's constants (splitmix64 multipliers from seed + 10007 layer_index; head h of layer layer_index has the
// (layer_index heads + h + 1)-th prime >= base as its size).
void ngram_hash_setup(struct ngram_hash *h, unsigned order, unsigned heads_per, uint32_t eos, uint64_t vocab,
                      uint64_t base, uint64_t divisible, uint64_t seed, unsigned layer_index);
// The (order - 1) heads_per table rows of `id` after `context` ([order - 1]: c_1, c_2, ...), then context moves on.
void ngram_rows(const struct ngram_hash *h, uint32_t *context, uint32_t id, uint64_t *rows);
static inline void ngram_context_start(const struct ngram_hash *h, uint32_t *context)
{
    for (unsigned i = 0; i + 1 < h->order; ++i) context[i] = h->eos;
}

struct ngram_shape { unsigned streams, width, embed, taps, dilation; float eps; };  // embed: E
struct ngram_weights { const float *key, *value, *key_norm, *query_norm, *conv_norm, *conv; };  // conv [n W][taps]

// H[T][n W] += the injection for the gathered rows e[T][E]. ring [(taps - 1) dilation][n W]: the convolution inputs of
// the previous positions, oldest first, read and updated (NULL: zeros, kept nowhere).
void reference_ngram(const struct ngram_shape *s, const struct ngram_weights *w, float *H, const float *e, unsigned T,
                     float *ring);
