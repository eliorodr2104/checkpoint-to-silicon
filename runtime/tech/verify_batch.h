// One entry per additional position, measured before any of the layer's reads are issued.
struct verify_batch {
    bool active, share, adaptive, meter_reads;
    uint64_t cold_total, rejected;
    unsigned kernel_steps[2];
    double elapsed, exposed;
    unsigned specialize, marginal;
    unsigned fixed[5], trials, limited, probes;
    uint64_t routes, unique, direct, cold[DRAFT_MAX+1], needed[DRAFT_MAX+1];
    unsigned samples[DRAFT_MAX+1], kept[DRAFT_MAX+1];
    double time[DRAFT_MAX+1], wait[DRAFT_MAX+1], bytes[DRAFT_MAX+1], draft[DRAFT_MAX+1];
};

// Each cold expert is counted at its first row. Later reuse cannot make a
// confirmed row's read speculative. The anchor at row zero is always retained.
static double verify_waste(struct verify_batch *v, unsigned accepted)
{
    uint64_t total = 0, rejected = 0;
    for (unsigned i = 0; i <= DRAFT_MAX; ++i) {
        total += v->cold[i];
        if (i > accepted) rejected += v->cold[i];
        v->cold[i] = 0;
    }
    v->cold_total += total;
    v->rejected += rejected;
    return total ? (double)rejected / total : 0;
}

// Use short spans when the pool covers a substantial share of the expert file and
// compute dominates. Hysteresis avoids switching every time one layer misses.
static unsigned verify_kernel(const struct verify_batch *v, size_t pool, size_t file)
{
    if (!file || pool <= file / 3) return 1;
    if (!v->elapsed || v->exposed <= v->elapsed / 4) return 2;
    return v->exposed >= v->elapsed / 3 ? 1 : v->specialize;
}

static void verify_kernel_time(struct verify_batch *v, double elapsed, double exposed)
{
    ++v->kernel_steps[v->specialize - 1];
    v->elapsed = .75 * v->elapsed + elapsed;
    v->exposed = .75 * v->exposed + exposed;
}

static bool verify_contiguous(const unsigned *rows, unsigned n)
{
    // route_lists_build emits strictly increasing token indices for an expert.
    return n && rows[n-1] - rows[0] == n-1;
}

static void verify_observe(struct verify_batch *v, unsigned d, unsigned accepted,
                           double elapsed, double wait, double draft)
{
    ++v->samples[d];
    v->time[d] += elapsed;
    v->wait[d] += wait;
    v->draft[d] += draft;
    for (unsigned i = 0; i <= d; ++i) {
        v->bytes[i] += v->cold[i];
        v->cold[i] = 0;
        ++v->needed[i];
        v->kept[i] += i <= accepted;
    }
}

// Probe the CPU and full depth periodically. Compare every prefix, including zero, before
// paying the draft cost. Price only exposed wait per cold byte, not the entire disk service.
static unsigned verify_depth(struct verify_batch *v, unsigned room, unsigned step, const double *prior, const double *live)
{
    if (!room) return 0;
    if (!v->samples[0] || step % 16 == 15) return 0;
    if (v->needed[room] < 2 || step % 16 == 0) {
        ++v->probes;
        return room;
    }
    double latency = 0, bytes = 0, proposal = 0;
    unsigned attempts = 0;
    for (unsigned d = 0; d <= DRAFT_MAX; ++d) {
        latency += v->wait[d];
        bytes += v->bytes[d];
        if (d) proposal += v->draft[d], attempts += v->samples[d];
    }
    const double base = (v->time[0] - v->wait[0]) / v->samples[0];
    const double rate = bytes > 0 ? latency / bytes : 0;
    double read = v->bytes[0] / v->needed[0], yield = 1;
    // A residency curve already prices the union. Do not add the historical misses again.
    double best = base + rate * (live ? live[0] : read);
    unsigned depth = 0;
    for (unsigned d = 1; d <= room; ++d) {
        read += v->bytes[d] / v->needed[d];
        yield += (double)v->kept[d] / v->needed[d];
        const double work = v->samples[d] ? (v->time[d]-v->wait[d]) / v->samples[d] : base * prior[d];
        const double cost = v->samples[d] ? v->draft[d] / v->samples[d] : proposal / attempts;
        const double per_token = (work + cost + rate * (live ? live[d] : read)) / yield;
        if (per_token < best) best = per_token, depth = d;
    }
    ++v->trials;
    v->limited += depth < room;
    return depth;
}
