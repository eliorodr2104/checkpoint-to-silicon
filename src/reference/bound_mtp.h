// The checkpoint's draft head (multi-token prediction) in the reference's arithmetic: BF16 weights widened to FP32.
// Step on position t: the target's final hyper streams h_t and the token x_{t+1} after it give the hidden state that
// predicts x_{t+2}:
//     e   = RMSNorm(embed(x_{t+1})) (1 + w_e)                       h_s = RMSNorm(H_s) (1 + w_h), per stream s
//     H'_s = fc_hidden h_s + fc_embedding e                         one layer of the draft block on H' (attention
//     out  = final merge of H'' with the draft's own mixer           over the draft's own positions), then the head
#pragma once

#include <stdint.h>

struct reference;
struct bound_mtp;

// Fails when the composition has no draft head. variant: 0 is the checkpoint's reading; bit 0 norms the streams
// jointly over their concatenation, bit 1 uses the stored norm weights without the +1 (experiments only).
struct bound_mtp *bound_mtp_open(const struct reference *reference, unsigned variant);
void bound_mtp_close(struct bound_mtp *mtp);
// One sequence at positions 0..tokens-1: hidden (tokens x streams x width) the target's final streams, next (tokens) the
// token after each. streams (same shape as hidden, or NULL) gets the draft layer's output streams, merged (tokens x width,
// or NULL) the merged hidden state that the head reads.
void bound_mtp_forward(const struct bound_mtp *mtp, const uint32_t *next, unsigned tokens, const float *hidden,
                       float *streams, float *merged);
