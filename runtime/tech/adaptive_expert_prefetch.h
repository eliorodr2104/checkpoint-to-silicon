#pragma once

#include <stdbool.h>
#include <stddef.h>

enum expert_prefetch_mode {
    EXPERT_PREFETCH_FULL, EXPERT_PREFETCH_REDUCED, EXPERT_PREFETCH_OFF, EXPERT_PREFETCH_MODES
};

// Experimental windows in resolved reads and eligible prefetch opportunities.
enum { EXPERT_PREFETCH_WINDOW = 32, EXPERT_PREFETCH_PROBE_AFTER = 128, EXPERT_PREFETCH_PRESSURE_RECOVERY = 64 };

struct expert_prefetch_policy {
    enum expert_prefetch_mode mode;
    unsigned useful, waste, pressure_hold, probe_after;
};

struct expert_prefetch_tuning {
    size_t min_bytes, end_bytes;
    unsigned slots, depth;
};

enum expert_prefetch_basis { EXPERT_PREFETCH_EXPLICIT, EXPERT_PREFETCH_TUNED, EXPERT_PREFETCH_UNMEASURED };

static bool expert_prefetch_tuned_budget(const struct expert_prefetch_tuning *t, size_t bytes)
{
    return bytes >= t->min_bytes && bytes < t->end_bytes;
}

static enum expert_prefetch_basis expert_prefetch_basis(const struct expert_prefetch_tuning *t, size_t bytes, unsigned slots,
                                                         bool explicit_depth)
{
    if (explicit_depth) return EXPERT_PREFETCH_EXPLICIT;
    return slots == t->slots && expert_prefetch_tuned_budget(t, bytes) ? EXPERT_PREFETCH_TUNED : EXPERT_PREFETCH_UNMEASURED;
}

static void expert_prefetch_rebase(struct expert_prefetch_policy *policy, enum expert_prefetch_basis basis)
{
    policy->mode = basis == EXPERT_PREFETCH_UNMEASURED ? EXPERT_PREFETCH_REDUCED : EXPERT_PREFETCH_FULL;
    policy->useful = policy->waste = policy->probe_after = 0;
}

static void expert_prefetch_observe(struct expert_prefetch_policy *policy, bool useful)
{
    if (policy->useful + policy->waste == EXPERT_PREFETCH_WINDOW) return;
    if (useful) ++policy->useful;
    else ++policy->waste;
}

static enum expert_prefetch_mode expert_prefetch_choose(struct expert_prefetch_policy *policy, bool warning, bool critical)
{
    if (warning || critical || policy->pressure_hold) {
        if (warning || critical) policy->pressure_hold = EXPERT_PREFETCH_PRESSURE_RECOVERY;
        else --policy->pressure_hold;
        policy->useful = policy->waste = 0;
        return critical || policy->mode == EXPERT_PREFETCH_OFF ? EXPERT_PREFETCH_OFF : EXPERT_PREFETCH_REDUCED;
    }

    if (policy->mode == EXPERT_PREFETCH_OFF) {
        if (policy->probe_after) {
            --policy->probe_after;
            return EXPERT_PREFETCH_OFF;
        }
        policy->mode = EXPERT_PREFETCH_REDUCED;
        policy->useful = policy->waste = 0;
    }
    if (policy->useful + policy->waste == EXPERT_PREFETCH_WINDOW) {
        if (policy->waste >= 2 * policy->useful) {
            if (policy->mode == EXPERT_PREFETCH_FULL) policy->mode = EXPERT_PREFETCH_REDUCED;
            else policy->mode = EXPERT_PREFETCH_OFF, policy->probe_after = EXPERT_PREFETCH_PROBE_AFTER;
        } else if (policy->useful >= 2 * policy->waste) policy->mode = EXPERT_PREFETCH_FULL;
        policy->useful = policy->waste = 0;
    }
    return policy->mode;
}

static unsigned expert_prefetch_cap(enum expert_prefetch_mode mode, unsigned normal)
{
    if (mode == EXPERT_PREFETCH_OFF) return 0;
    return mode == EXPERT_PREFETCH_REDUCED ? normal / 2 + normal % 2 : normal;
}
