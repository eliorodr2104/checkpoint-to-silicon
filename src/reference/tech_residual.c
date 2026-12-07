// Block attention residuals and the loop's message gates in FP32.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "interpret.h"

// Each query attends over the RMS-normed (eps 1e-6, no weight) states[0..n), keys and values alike, per position:
// out[i] (T x W) for query i.
void tech_attention_residual(const float *const *states, unsigned n, const float *queries, unsigned count, size_t T,
                             size_t W, float *const *out)
{
    float *normed = checked_malloc(n * W * sizeof(float)), *logit = checked_malloc(n * sizeof(float));
    const float scale = (float)(1 / sqrt((double)W));
    for (size_t t = 0; t < T; ++t) {
        for (unsigned i = 0; i < n; ++i) tech_rms_row(states[i] + t * W, NULL, W, 1e-6f, normed + i * W);
        for (unsigned q = 0; q < count; ++q) {
            float peak = -INFINITY, total = 0;
            for (unsigned i = 0; i < n; ++i) {
                float dot = 0;
                for (size_t c = 0; c < W; ++c) dot += queries[q * W + c] * normed[i * W + c];
                peak = fmaxf(peak, logit[i] = dot * scale);
            }
            for (unsigned i = 0; i < n; ++i) total += logit[i] = expf(logit[i] - peak);
            float *o = out[q] + t * W;
            memset(o, 0, W * sizeof(float));
            for (unsigned i = 0; i < n; ++i)
                for (size_t c = 0; c < W; ++c) o[c] += logit[i] / total * normed[i * W + c];
        }
    }
    free(normed), free(logit);
}

// (1 - tanh(forget g)) h + tanh(gain g) message, g = down [rms(h), rms(message)]; gate: down, forget, gain.
void tech_message_gate(const struct message_p *p, const struct matrix *gate, const float *h, const float *message,
                       size_t T, size_t W, float *out, bool reuse_workspace)
{
    float *both = checked_malloc(T * 2 * W * sizeof(float)), *down = checked_malloc(T * p->rank * sizeof(float));
    // The normed inputs are dead after the down projection, so forget and gain can reuse them.
    float *forget = reuse_workspace ? both : checked_malloc(T * W * sizeof(float));
    float *gain = reuse_workspace ? both + T * W : checked_malloc(T * W * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        tech_rms_row(h + t * W, NULL, W, p->eps, both + t * 2 * W);
        tech_rms_row(message + t * W, NULL, W, p->eps, both + t * 2 * W + W);
    }
    tech_linear(both, T, gate + 0, NULL, down);
    tech_linear(down, T, gate + 1, NULL, forget);
    tech_linear(down, T, gate + 2, NULL, gain);
    for (size_t i = 0; i < T * W; ++i) out[i] = (1 - tanhf(forget[i])) * h[i] + tanhf(gain[i]) * message[i];
    if (!reuse_workspace) free(forget), free(gain);
    free(both), free(down);
}
