#pragma once

#include <stdbool.h>

// Admission of speculative expert reads (adaptive default), from decayed counts: equal observations give equal decisions.
// Read only when gain = p - (1 - p) c - q > 0, in service times (a demand miss costs about one, so a used read saves 1).
enum { SPEC_LAYERS = 64, SPEC_RANKS = 16, SPEC_DEMAND_INFLIGHT = 2, SPEC_PRIOR_WEIGHT = 4 };

// p: of the cold experts the router probe ranked `rank` for a layer, the share its next application used (scored when denied too).
// c: share of device time with a read in flight. q: share of speculative evictions demanded again within a cache turnover.
struct expert_speculation {
    double hits[SPEC_LAYERS][SPEC_RANKS], trials[SPEC_LAYERS][SPEC_RANKS];  // per layer class and rank, decay 31/32
    double rank_hits[SPEC_RANKS], rank_trials[SPEC_RANKS];                  // per rank, decay 63/64
    double displaced, regret;                                               // speculative evictions, and those missed again
    double contention;
};

static unsigned spec_rank(unsigned rank) { return rank < SPEC_RANKS ? rank : SPEC_RANKS - 1; }

static void expert_speculation_observe(struct expert_speculation *s, unsigned layer, unsigned rank, bool used)
{
    layer %= SPEC_LAYERS, rank = spec_rank(rank);
    s->hits[layer][rank] = s->hits[layer][rank] * (31. / 32) + used;
    s->trials[layer][rank] = s->trials[layer][rank] * (31. / 32) + 1;
    s->rank_hits[rank] = s->rank_hits[rank] * (63. / 64) + used;
    s->rank_trials[rank] = s->rank_trials[rank] * (63. / 64) + 1;
}

// The layer class's own record, pulled toward the rank's overall record (Beta(1,1) at the start) while it is short.
static double expert_speculation_precision(const struct expert_speculation *s, unsigned layer, unsigned rank)
{
    layer %= SPEC_LAYERS, rank = spec_rank(rank);
    const double overall = (s->rank_hits[rank] + 1) / (s->rank_trials[rank] + 2);
    return (s->hits[layer][rank] + SPEC_PRIOR_WEIGHT * overall) / (s->trials[layer][rank] + SPEC_PRIOR_WEIGHT);
}

// A speculative read evicted a demand-loaded expert (displaced); one of those experts was demanded again (regret).
static void expert_speculation_displace(struct expert_speculation *s)
{
    s->displaced = s->displaced * (63. / 64) + 1;
    s->regret *= 63. / 64;
}
static void expert_speculation_regret(struct expert_speculation *s) { s->regret += 1; }

static double expert_speculation_displacement(const struct expert_speculation *s)
{
    const double q = (s->regret + 1) / (s->displaced + 8);
    return q < 1 ? q : 1;
}

// share: the fraction of the last interval with a read in flight, clamped to [0, 1].
static void expert_speculation_busy(struct expert_speculation *s, double share)
{
    share = share < 0 ? 0 : share > 1 ? 1 : share;
    s->contention += (share - s->contention) / 16;
}

// victim_displaces: the slot it would take holds a demand-loaded expert (an empty slot or an unused speculative read costs nothing).
static double expert_speculation_gain(const struct expert_speculation *s, unsigned layer, unsigned rank, bool victim_displaces)
{
    const double p = expert_speculation_precision(s, layer, rank);
    // Floor: an unused read also holds the queue and memory bus while no demand collides, and the busy sample lags.
    const double c = s->contention > 1. / 8 ? s->contention : 1. / 8;
    return p - (1 - p) * c - (victim_displaces ? expert_speculation_displacement(s) : 0);
}
