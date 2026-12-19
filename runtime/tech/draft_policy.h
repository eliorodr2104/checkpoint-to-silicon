// Posterior conditional on the top-16 candidates. Recalibrate with verified prefixes only.
enum { DF_LOOKUP, DF_NEURAL, DF_BRANCH };
struct df_policy {
    bool confidence, suffix;
    unsigned tree, parallel, alternate;
    float probability[DRAFT_MAX];
    unsigned seen[4], kept[4], cuts, extensions, extended, suffix_kept;
    unsigned verified, branches, hits, reused, tree_kept, source, prefix;
    bool forked;
    unsigned alternative, child, pending_at, pending_id;
    double proposal, step[DRAFT_MAX+1];
    unsigned samples[DRAFT_MAX+1];
};

static unsigned df_bin(float probability)
{
    return probability >= .9f ? 3 : probability >= .65f ? 2 : probability >= .35f ? 1 : 0;
}

static unsigned df_depth(struct df_policy *p, const double *cost, unsigned n, bool probe)
{
    if (!p->confidence || probe) return n;
    double chain = 1, yield = 1, best = 1;
    unsigned depth = 0;
    for (unsigned i = 0; i < n; ++i) {
        const double prob = p->probability[i];
        const unsigned bin = df_bin(prob);
        chain *= (p->kept[bin] + 4*prob) / (p->seen[bin] + 4);
        yield += chain;
        double time = cost[i+1];
        if (p->step[0] > 0) {
            if (p->samples[i+1] >= 2) time = p->step[i+1] / p->step[0];
            time += p->proposal / p->step[0];
        }
        if (time > 0 && yield/time > best) best = yield/time, depth = i+1;
    }
    p->cuts += n-depth;
    return depth;
}

static void df_learn(struct df_policy *p, unsigned depth, unsigned accepted, double ms)
{
    unsigned samples = p->samples[depth];
    if (samples < 8) samples = ++p->samples[depth];
    p->step[depth] += (ms - p->step[depth])/samples;
    if (!depth) return;
    p->verified += depth;
    if (p->source == DF_BRANCH) {
        p->tree_kept += accepted;
        return;
    }
    if (p->source != DF_NEURAL) return;
    for (unsigned i = 0; i < depth && i < p->prefix && i <= accepted; ++i) {
        unsigned b = df_bin(p->probability[i]);
        ++p->seen[b];
        p->kept[b] += i < accepted;
    }
    if (accepted > p->prefix) p->suffix_kept += accepted-p->prefix;
}

// Only the verified alternative can activate its precomputed child, on the next step.
// A single live path avoids copying KV and recurrent state for rejected siblings.
static bool df_take_branch(struct df_policy *p, unsigned at, unsigned id, unsigned *out)
{
    if (!p->tree || !p->pending_at || p->pending_at != at || p->pending_id != id) return false;
    p->pending_at = 0;
    *out = p->child;
    ++p->reused;
    p->source = DF_BRANCH;
    return true;
}

// Compare equal units of work, including failed proposals. Schedule probes by output position.
struct df_window {
    unsigned plain, trials, useful, next_probe, pauses, probes, refreshed;
    double baseline, cost;
    bool predictive;
    double accepted_avg, trial_avg;
    double wasted;
    unsigned read_pauses, tail_cuts;
};

static bool df_try(struct df_window *w, unsigned produced)
{
    if (w->plain < 2 || produced < w->next_probe) return false;
    if (w->next_probe) {
        ++w->probes;
        w->next_probe = 0;
    }
    return true;
}

static unsigned df_read_depth(struct df_window *w, unsigned room, unsigned remaining)
{
    // The target already supplies the token after a fully accepted prefix.
    if (room && room == remaining) --room, ++w->tail_cuts;
    return room;
}

static void df_measure(struct df_window *w, unsigned produced, bool tried, unsigned accepted, double ms, double wasted)
{
    if (!tried) {
        ++w->plain;
        w->refreshed = produced;
        w->baseline += (ms - w->baseline) / (w->plain < 4 ? w->plain : 4);
        return;
    }
    if (w->predictive) {
        // Forecast accepted tokens per trial, including zero-yield attempts. A CPU
        // pause discards stale evidence so the next topic gets a fresh probe.
        const double alpha = w->trials ? .5 : 1;
        w->accepted_avg += alpha * (accepted - w->accepted_avg);
        w->trial_avg += alpha * (ms - w->trial_avg);
        w->wasted += alpha * (wasted - w->wasted);
        ++w->trials;
        if (w->trials < 2 || !w->baseline) return;
        const double required = w->trial_avg / (.97 * w->baseline) - 1;
        // A small speedup does not justify repeatedly fetching experts only for rejected rows.
        const bool costly = w->wasted > .10 && w->trial_avg >= .90 * w->baseline * (1 + w->accepted_avg);
        if (costly || (w->accepted_avg < required && (w->trials >= 3 || !w->accepted_avg))) {
            ++w->pauses;
            w->read_pauses += costly;
            w->next_probe = produced + accepted + (w->accepted_avg && !costly ? 9 : 17);
            w->trials = 0;
        } else if (produced + accepted - w->refreshed >= 24) {
            w->next_probe = produced + accepted + 2;
        }
        return;
    }
    w->cost += ms;
    w->useful += accepted + 1;
    if (++w->trials < 4) return;
    if (w->cost >= .97 * w->baseline * w->useful) {
        ++w->pauses;
        w->next_probe = produced + accepted + 13;
    } else if (produced + accepted - w->refreshed >= 24) {
        w->next_probe = produced + accepted + 2;
    }
    w->cost = 0;
    w->trials = w->useful = 0;
}
