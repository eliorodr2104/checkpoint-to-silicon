#ifndef C2SI_QSA_H
#define C2SI_QSA_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { QSA_MASK_BITS = 16 };

// Every earlier position is contiguous and unpadded. Only a complete group becomes a candidate.
static inline bool qsa_pool_key(float *key, float *sum, const float *projected, unsigned dim, unsigned group,
                                unsigned position)
{
    const unsigned offset = position % group;
    for (unsigned j = 0; j < dim; ++j) sum[j] = offset ? sum[j] + projected[j] : projected[j];
    if (offset + 1 != group) return false;
    for (unsigned j = 0; j < dim; ++j) key[j] = sum[j] / group;
    return true;
}

struct qsa_rank { unsigned group; float score; };

static inline bool qsa_better(struct qsa_rank a, struct qsa_rank b)
{
    // Vendor topk leaves ties unspecified. Choose an earlier group reproducibly at the boundary.
    return a.score > b.score || (a.score == b.score && a.group < b.group);
}

static inline void qsa_mark_range(uint16_t *mask, unsigned start, unsigned end)
{
    while (start < end) {
        const unsigned bit = start % QSA_MASK_BITS;
        const unsigned take = end - start < QSA_MASK_BITS - bit ? end - start : QSA_MASK_BITS - bit;
        mask[start / QSA_MASK_BITS] |= (uint16_t)(((1u << take) - 1) << bit);
        start += take;
    }
}

// Lowest-ranked retained group at the root. The selection mask represents physical positions, not rank order.
// Scratch: floor(budget/group) ranks and ceil(end/16) mask words. Both are borrowed from the caller. weights: the
// query's per-head weights of the ReLU'd dots (any sign), NULL for 1.
static inline bool qsa_select_groups(const float *query, const float *weights, const float *keys, unsigned heads,
                                     unsigned dim, unsigned group, unsigned budget, unsigned end, struct qsa_rank *work,
                                     uint16_t *mask, float (*dot)(const float *, const float *, unsigned))
{
    memset(mask, 0, ((size_t)end + QSA_MASK_BITS - 1) / QSA_MASK_BITS * sizeof(*mask));
    const unsigned complete = end / group, limit = budget / group;
    if (complete <= limit) {
        qsa_mark_range(mask, 0, end);
        return true;
    }
    const float root = sqrtf((float)dim);
    for (unsigned g = 0; g < complete && limit; ++g) {
        float score = 0;
        const float *key = keys + (size_t)g * dim;
        for (unsigned h = 0; h < heads; ++h) {
            const float s = dot(query + (size_t)h * dim, key, dim);
            if (!isfinite(s)) return false;
            score += weights ? weights[h] * fmaxf(s, 0) : fmaxf(s, 0);
        }
        const struct qsa_rank candidate = {g, score / root};
        if (!isfinite(candidate.score)) return false;
        if (g < limit) {
            unsigned i = g;
            while (i) {
                const unsigned parent = (i - 1) / 2;
                if (!qsa_better(work[parent], candidate)) break;
                work[i] = work[parent];
                i = parent;
            }
            work[i] = candidate;
        } else if (qsa_better(candidate, work[0])) {
            unsigned i = 0;
            while (2 * i + 1 < limit) {
                unsigned child = 2 * i + 1;
                if (child + 1 < limit && qsa_better(work[child], work[child + 1])) ++child;
                if (!qsa_better(candidate, work[child])) break;
                work[i] = work[child];
                i = child;
            }
            work[i] = candidate;
        }
    }
    for (unsigned i = 0; i < limit; ++i) qsa_mark_range(mask, work[i].group * group, (work[i].group + 1) * group);
    qsa_mark_range(mask, complete * group, end);
    return true;
}

#endif
