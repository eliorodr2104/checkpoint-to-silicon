#pragma once

#include <stdbool.h>

enum expert_prefetch_mode {
    EXPERT_PREFETCH_FULL, EXPERT_PREFETCH_REDUCED, EXPERT_PREFETCH_OFF, EXPERT_PREFETCH_MODES
};

// Experimental windows in resolved reads and eligible prefetch opportunities.
enum { EXPERT_PREFETCH_WINDOW = 32, EXPERT_PREFETCH_PROBE_AFTER = 128, EXPERT_PREFETCH_PRESSURE_RECOVERY = 64 };

struct expert_prefetch_policy {
    enum expert_prefetch_mode mode;
    unsigned useful, waste, pressure_hold, probe_after;
};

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
