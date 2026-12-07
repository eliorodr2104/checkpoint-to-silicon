// Inkling 2 DSpark reference primitives. BF16 arrays contain the raw 16-bit words.
#pragma once

#include <stddef.h>
#include <stdint.h>

// One target position. Softmax weights from one fuse_weight row mix the [taps][width] features in FP32, then RMSNorm.
void dspark_mix(const uint16_t *features, const uint16_t *fuse, const uint16_t *norm, size_t taps, size_t width,
                float eps, uint16_t *mixed);

// rnn_proj is [3 * rank][2 * rank + 2 * width], ordered state, previous embedding, draft hidden, mixed context.
// Precompute the FP32 projection of the two width-long rows and bias for one draft step.
void dspark_markov_context(const uint16_t *projection, const uint16_t *bias, const uint16_t *hidden, const uint16_t *mixed,
                           size_t rank, size_t width, float *context);
// Complete the projection and apply BF16 recurrence. State and next_state are distinct rank-long rows.
void dspark_markov_step(const uint16_t *projection, const float *context, const uint16_t *state, const uint16_t *previous,
                        size_t rank, size_t width, uint16_t *next_state, uint16_t *latent);
// With hidden_out already folded into the shared head, apply the BF16 correction and positive softcap to unpadded rows.
void dspark_markov_logits(const uint16_t *base, const uint16_t *folded, const uint16_t *bias, const uint16_t *latent,
                          size_t vocab, size_t rank, float cap, uint16_t *logits);
