#pragma once
#include "util.h"
#include <math.h>

enum { REFERENCE_TOP = 16 };

// Per position of a chunk of logits: the argmax and the NLL of the next token (its own sums only).
struct score_job {
    const float *logits;
    size_t V;
    const uint32_t *next;
    double *nll;
    size_t *best;
    uint32_t *top;
    float *logp;
    const uint32_t *ref_top;  // the reference's top tokens: kl gets each position's KL from it
    const float *ref_logp;
    double *kl;
    const bool *keep;
};

static inline void score_distributions(const void *context, size_t begin, size_t end)
{
    const struct score_job *j = context;
    const unsigned ranked = j->V < REFERENCE_TOP ? (unsigned)j->V : REFERENCE_TOP;
    for (size_t i = begin; i < end; ++i) {
        const float *row = j->logits + i * j->V;
        uint32_t *top = j->top ? j->top + i * REFERENCE_TOP : NULL;
        float value[REFERENCE_TOP];
        size_t best = 0;
        if (j->keep) {
            while (best < j->V && !j->keep[best]) ++best;
            check(best < j->V, "reference: empty kept vocabulary");
        }
        float maximum = row[best];
        if (top) {
            unsigned n = 0;
            for (size_t k = 0; k < j->V; ++k) {
                const float v = row[k];
                if ((!j->keep || j->keep[k]) && v > maximum) best = k, maximum = v;
                // Teacher ranks the full vocabulary. The strict insertion order keeps the lower id first on ties.
                if (n == REFERENCE_TOP && v <= value[n - 1]) continue;
                unsigned at = n < REFERENCE_TOP ? n++ : n - 1;
                for (; at && value[at - 1] < v; --at) value[at] = value[at - 1], top[at] = top[at - 1];
                value[at] = v, top[at] = (uint32_t)k;
            }
        } else {
            for (size_t k = best + 1; k < j->V; ++k)
                if ((!j->keep || j->keep[k]) && row[k] > maximum) best = k, maximum = row[k];
        }
        double total = 0;
        for (size_t k = 0; k < j->V; ++k)
            if (!j->keep || j->keep[k]) total += exp((double)row[k] - maximum);
        const double log_total = log(total);
        j->nll[i] = j->keep && !j->keep[j->next[i]] ? log((double)j->V) : maximum + log_total - row[j->next[i]];
        j->best[i] = best;
        if (j->ref_top) {  // as the runtime's score with MODEL_SCORE_TOP
            const uint32_t *ref_top = j->ref_top + i * REFERENCE_TOP;
            const float *ref_logp = j->ref_logp + i * REFERENCE_TOP;
            double kl = 0, p_in = 0, q_in = 0;
            for (unsigned k = 0; k < REFERENCE_TOP; ++k) {
                const uint32_t token = ref_top[k];
                if (j->keep && !j->keep[token]) continue;
                const double lp = ref_logp[k];
                if (k && token == ref_top[0] && lp == -INFINITY) continue;  // short-vocabulary padding
                const double p = exp(lp);
                const double log_q = row[token] - maximum - log_total;
                kl += p * (lp - log_q), p_in += p, q_in += exp(log_q);
            }
            if (p_in < 1) kl += (1 - p_in) * log((1 - p_in) / fmax(1 - q_in, 1e-12));
            j->kl[i] = kl;
        }
        if (top) {
            float *logp = j->logp + i * REFERENCE_TOP;
            for (unsigned m = 0; m < ranked; ++m) logp[m] = (float)(value[m] - maximum - log_total);
            for (unsigned m = ranked; m < REFERENCE_TOP; ++m) top[m] = top[0], logp[m] = -INFINITY;
        }
    }
}
