// Approximate the union of cold routes for the anchor and d tentative rows.
// x is the fraction of calibration traffic already covered by the prefix and live slots.
// Above the last measured point, interpolate to zero transfers for complete residency.
static double draft_missing(const float bins[4][DRAFT_MAX + 2], double x, unsigned d)
{
    for (unsigned i = 1; i <= 4; ++i) {
        const double left = bins[i-1][0], right = i == 4 ? 1 : bins[i][0];
        if (x >= right || right <= left) continue;
        const double a = bins[i-1][d+1], b = i == 4 ? 0 : bins[i][d+1];
        return a + (b - a) * (x - left) / (right - left);
    }
    return 0;
}

struct draft_budget {
    const float (*fraction)[DRAFT_MAX + 1];
    const float (*profile)[4][DRAFT_MAX + 2];
    unsigned offered[DRAFT_MAX], kept[DRAFT_MAX], checks, limited;
    double anchor, block;
    double raw[DRAFT_MAX + 1], estimate[DRAFT_MAX + 1];
    double prior[DRAFT_MAX + 1], predicted[DRAFT_MAX + 1], observed[DRAFT_MAX + 1];
    double actual, unadjusted, absolute_error, raw_error;
    unsigned measured;
};

static void draft_cold_curve(struct draft_budget *b, unsigned depth)
{
    double cold[DRAFT_MAX + 1] = {0};
    for (unsigned d = 0; d <= depth; ++d) b->raw[d] = 0;
    for (unsigned j = 0; j < MODEL_EXPERT_COLLECTIONS; ++j) {
        const struct expert_collection *c = model_collections + j;
        if (!c->uses) continue;
        for (unsigned l = 0; l < c->layers; ++l) {
            const unsigned *uses = c->uses + (size_t)l * c->count;
            double total = 0, missing = 0, weighted = 0;
            for (unsigned e = 0; e < c->count; ++e) total += uses[e];
            if (!total) continue;
            for (unsigned e = 0; e < c->count; ++e) {
                if (!uses[e] || expert_resident(c, l, e)) continue;
                const struct weight w = expert_extent(c, l, e);
                if (!w.bits) continue;
                // MOE_K bounds the number selected by a visit on heterogeneous schedules.
                const double p = fmin(1.0, MOE_K * (double)uses[e] / total);
                const double size = expert_transfer_bytes(c, w), anchor = size * p;
                missing += uses[e];
                weighted += size * uses[e];
                double extra = anchor, bytes = 0;
                for (unsigned d = 0; d <= depth; ++d) {
                    // The trace measures novelty conditional on this layer, averaged over experts.
                    bytes = b->fraction ? fmin(size, bytes + anchor * b->fraction[l][d]) : bytes + extra;
                    b->raw[d] += bytes;
                    extra *= 1 - p;
                }
            }
            if (b->profile && missing)
                for (unsigned d = 0; d <= depth; ++d)
                    cold[d] += MOE_K * (weighted / missing) * draft_missing(b->profile[l], 1 - missing / total, d);
        }
    }
    for (unsigned d = 0; d <= depth; ++d) {
        const double prior = b->profile ? cold[d] : b->raw[d];
        // Shrink the correction towards one extra observation at the current residency.
        double adjusted = prior;
        if (b->profile && prior && b->predicted[d])
            adjusted *= (prior + b->observed[d]) / (prior + b->predicted[d]);
        b->estimate[d] = d && b->profile ? fmax(b->estimate[d-1], adjusted) : adjusted;
        b->prior[d] = prior;
    }
}

static void draft_measure(struct draft_budget *b, unsigned d, double actual)
{
    b->actual += actual;
    b->unadjusted += b->raw[d];
    b->block += b->estimate[d];
    b->anchor += b->estimate[0];
    b->absolute_error += fabs(b->estimate[d] - actual);
    b->raw_error += fabs(b->raw[d] - actual);
    b->observed[d] += actual;
    b->predicted[d] += b->prior[d];
    ++b->measured;
}

static void draft_observe(struct draft_budget *b, unsigned depth, unsigned accepted)
{
    for (unsigned i = 0; i < depth; ++i) {
        ++b->offered[i];
        b->kept[i] += i < accepted;
    }
}

static unsigned draft_budget_depth(struct draft_budget *b, unsigned depth)
{
    const double *cold = b->estimate;
    if (!cold[0]) return depth;
    double yield = 1;
    unsigned best = 0;
    for (unsigned d = 1; d <= depth; ++d) {
        unsigned i = d - 1;
        // Two probes per position before enforcing the per-emitted-token budget.
        if (b->offered[i] < 2) {
            if (best == i) best = d;
            break;
        }
        yield += (double)b->kept[i] / b->offered[i];
        if (cold[d] <= cold[0] * yield) best = d;
    }
    ++b->checks;
    b->limited += best < depth;
    return best;
}
