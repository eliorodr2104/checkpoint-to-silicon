// Included after the generated forward and prefill. Save the mutable DeltaNet carries/rings, PLE
// history and incomplete QSA group sums. Positional K/V is recovered by the causal prefix.
struct forward_lookup_stats { unsigned trials, rejected, replays, declined, compact_crossings, repairs; double repair_ms; };
static bool draft_repair;
#ifdef MODEL_EXPERTS
#include "draft_residency.h"
#endif

static size_t trial_rows(float *base, unsigned T)
{
    size_t n = 0;
    for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) {
        const struct deltanet_p *p = &delta_trial[i].shape;
        delta_trial[i].rows = base ? base + n : NULL;
        n += (size_t)2 * T * (deltanet_width(p) + p->v_heads);
    }
#if MODEL_PLE_FORMAT
    _Static_assert(DRAFT_MAX + 1 <= NGRAM_PUBLISHED_TOKENS, "speculative PLE must fit one chunk");
    for (unsigned i = 0; i < MODEL_PLE_LAYERS; ++i) {
        ple_trial[i] = base ? base + n : NULL;
        n += (size_t)T * MODEL_HYPER_STREAMS * MODEL_WIDTH;
    }
#endif
#if MODEL_QSA
    for (unsigned i = 0; i < MODEL_KV_LAYERS; ++i) {
        if (!qsa_states[i].index) continue;
        qsa_trial[i] = base ? base + n : NULL;
        n += (size_t)T * qsa_states[i].index->dim;
    }
#endif
    return n * sizeof(float);
}

static void repair_trial(const unsigned *ids, unsigned position, unsigned T, unsigned kept)
{
    (void)ids;
    for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) delta_commit_rows(i, position, T, kept);
#if MODEL_PLE_FORMAT
    for (unsigned i = 0; i < MODEL_PLE_LAYERS; ++i) {
        struct ple_state *s = ple_state + i;
        const size_t width = MODEL_HYPER_STREAMS * MODEL_WIDTH, ring = s->bytes / (width * sizeof(float));
        uint64_t rows[NGRAM_MAX_HEADS];
        for (unsigned j = 0; j < kept; ++j) {
            ngram_hash_rows(&model_ple_layers[i].hash, s->context, ids + j, 1, rows);
            memcpy(s->ring + ((position + j) % ring) * width, ple_trial[i] + j * width, width * sizeof(float));
        }
        s->end = position + kept;
    }
#endif
    if (dr.open) dr.ring_end = position + kept;
    state_written = position + kept;
}

// A KV5 trial may span two groups. It cannot replace the half of the FP16 ring holding the
// current group's committed prefix. An older half it replaces already has complete INT8 keys.
_Static_assert(DRAFT_MAX + 1 <= KIVI_GROUP, "compact drafts must fit the current and next group");

static unsigned forward_lookup_formats(void)
{
#ifdef MODEL_EXPERTS
    for (unsigned c = 0; c < MODEL_EXPERT_COLLECTIONS; ++c) {
        const struct expert_collection *collection = model_collections + c;
        for (size_t e = 0, n = (size_t)collection->layers * collection->count; e < n; ++e)
            if (collection->table[e].bits & WEIGHT_TABLE) return 0;
    }
#endif
    for (unsigned p = 0; p < MODEL_PLAN; ++p)
        for (unsigned k = 0; k < model_plan[p].count; ++k)
            if (model_plan[p].weight[k].bits & WEIGHT_TABLE) return 0;
    return head.bits & WEIGHT_TABLE ? 0 : ACTIVE_KV_FORMATS & ((1u << KV_FP16) | (1u << KV_COMPACT));
}

static unsigned forward_lookup_depth(const struct compiled_model *model, const struct sampler *sampler, unsigned wanted)
{
    const char *cpu = SETTING("PREFILL"), *decode = SETTING("DECODE");
    if (!memory.bounded || sampler->temperature > 0 || !cpu || (strcmp(cpu, "neon") && strcmp(cpu, "cpu")) ||
        (decode && strcmp(decode, "cpu")) || generated_q4 || delta_direct_tokens < 2)
        return 0;
#if SME_PREFILL
    // Let long prompts use SME, keeping the anchor and verification rows on the same NEON path.
    if (use_sme) {
        if (sme_decode || sme_tokens <= 2) return 0;
        if (wanted + 1 >= sme_tokens) wanted = sme_tokens - 2;
    }
#endif
#ifdef MODEL_YARN_ORIGINAL
    if (yarn_on) return 0;
#endif
#if GPU_PREFILL
    if (gpu_decode) return 0;
#endif
#if MODEL_PLE_FORMAT
    if (ple_prefetch.queue) return 0;
#endif
#ifdef MODEL_EXPERTS
    if (tier.skip > 0) return 0;
#endif
    if (!(forward_lookup_formats() & (1u << model->format))) return 0;
    return wanted < delta_direct_tokens ? wanted : delta_direct_tokens - 1;
}

// A conservative bound on *additional* pages a NEON verification can touch. These are the per-block
// scratch buffers of the hyper driver, direct DeltaNet, PLE, the CPU attention paths and readout. Treat
// their full trial sizes as new even when prompt prefill has already reserved them.
static size_t forward_lookup_growth(unsigned end, unsigned T)
{
    const size_t channels = (size_t)MODEL_HYPER_STREAMS * MODEL_WIDTH;
    size_t bytes = page_bytes((size_t)T * (MODEL_HYPER_BUFFERS - 1) * MAX_2(MODEL_WIDTH, MODEL_HYPER_STREAMS) * sizeof(float))
                 + page_bytes(T * channels * sizeof(float))
                 + page_bytes(T * (2 * channels + MODEL_HYPER_RANK_MAX) * sizeof(float))
                 + page_bytes((size_t)T * MODEL_DELTANET_ROW_FLOATS * sizeof(float));
#if MODEL_PLE_FORMAT
    const size_t columns = (size_t)NGRAM_MAX_HEADS * MODEL_PLE_ROW_BYTES / sizeof(uint16_t);
    const size_t ple_row = NGRAM_MAX_HEADS * sizeof(uint64_t) + columns * (sizeof(float) + sizeof(uint16_t))
                         + (channels + MODEL_WIDTH) * sizeof(float);
    bytes += page_bytes(T * ple_row + 2 * channels * sizeof(float));
#endif
#if MODEL_MOE_SHARED_HIDDEN
    bytes += page_bytes((size_t)T * (2 * MODEL_MOE_SHARED_HIDDEN + MODEL_WIDTH + 1) * sizeof(float));
#endif
    // attention_span has a 512-position ceiling. Rounded smaller spans need at most eight chunks.
    const size_t chunks = MAX_2(8u, (end - 1) / 512 + 1);
    bytes += page_bytes((size_t)T * 2 * MODEL_Q * sizeof(float))
           + page_bytes(T * chunks * MODEL_KV_HEADS * sizeof(struct partial));
#if MODEL_QSA
    size_t ranks = 0, scores = 0;
    for (unsigned i = 0; i < MODEL_KV_LAYERS; ++i) {
        const struct qsa_state *s = qsa_states + i;
        if (!s->index) continue;
        const size_t groups = end / s->index->group, limit = s->index->budget / s->index->group;
        bytes += page_bytes(groups * s->index->dim * sizeof(float)) - page_bytes(qsa_key_bytes(s));
        if (groups > limit && limit > ranks) ranks = limit;
        if (groups > limit && qsa_pools(s->index, end, T) && groups > scores) scores = groups;
    }
    bytes += page_bytes((size_t)T * MODEL_QSA_MAX_ROWS * sizeof(float))
           + page_bytes((size_t)T * 8 * MODEL_KV_HEADS * sizeof(struct partial)) + page_bytes(T * scores * sizeof(float));
    if (ranks)
        bytes += page_bytes(T * ranks * sizeof(struct qsa_rank))
               + page_bytes((size_t)T * ((end + QSA_MASK_BITS - 1) / QSA_MASK_BITS) * sizeof(uint16_t));
#endif
    const size_t readout = ((size_t)MODEL_READOUT + 3) / 4;
    bytes += page_bytes(T * readout * sizeof(struct best));
    if (MODEL_READOUT % 4) bytes += page_bytes(T * readout * 4 * sizeof(float));
    return bytes;
}

// If a previous prompt never touched a state, or its cursor does not match the live prefix, a
// speculative pass cannot use it. Ordinary generation retains ownership in that case.
static size_t forward_lookup_state_bytes(unsigned position)
{
    size_t bytes = 0;
    for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) {
        const struct delta_state *s = delta_state + i;
        if (!s->storage || s->end != position) return 0;
        bytes += s->bytes;
    }
#if MODEL_PLE_FORMAT
    for (unsigned i = 0; i < MODEL_PLE_LAYERS; ++i) {
        const struct ple_state *s = ple_state + i;
        if (!s->ring || s->end != position) return 0;
        bytes += sizeof(s->context) + s->bytes;
    }
#endif
#if MODEL_QSA
    for (unsigned i = 0; i < MODEL_KV_LAYERS; ++i) {
        const struct qsa_state *s = qsa_states + i;
        if (!s->index) {
            if (qsa_enabled) return 0;
            continue;
        }
        if (s->end != position) return 0;
        bytes += (size_t)s->index->dim * sizeof(float);
    }
#endif
    return bytes;
}

static void forward_lookup_copy(unsigned char **data, void *state, size_t bytes, bool restore)
{
    if (restore) memcpy(state, *data, bytes);
    else memcpy(*data, state, bytes);
    *data += bytes;
}

static void forward_lookup_tail(unsigned char *copy, unsigned position, bool restore, unsigned kept)
{
    (void)copy, (void)position, (void)restore, (void)kept;
#if MODEL_PLE_FORMAT
    for (unsigned i = 0; i < MODEL_PLE_LAYERS; ++i) {
        struct ple_state *s = ple_state + i;
#if VERIFY_FORK
        if (!restore && verify_fork.active) verify_fork.ple[i] = copy;
#endif
        forward_lookup_copy(&copy, s->context, sizeof(s->context), restore);
        forward_lookup_copy(&copy, s->ring, s->bytes, restore);
        if (restore) s->end = position;
    }
#endif
#if MODEL_QSA
    for (unsigned i = 0; i < MODEL_KV_LAYERS; ++i) {
        struct qsa_state *s = qsa_states + i;
        if (!s->index) continue;
#if VERIFY_FORK
        if (!restore && verify_fork.active) verify_fork.qsa[i] = copy;
#endif
        forward_lookup_copy(&copy, s->sum, (size_t)s->index->dim * sizeof(float), restore);
        if (!restore) continue;
        const size_t after = page_bytes(qsa_key_bytes(s));
        s->end = position + kept;
        if (kept) memcpy(s->sum, qsa_trial[i] + (kept - 1) * s->index->dim, s->index->dim * sizeof(float));
        const size_t keep = page_bytes(qsa_key_bytes(s));
        if (after > keep) {
            release_pages((unsigned char *)s->keys + keep, after - keep);
            memory_uncharge(after - keep);
        }
    }
#endif
}

struct forward_lookup_deltas { unsigned char *at[MODEL_DELTANET_STATES]; bool restore; };

static void forward_lookup_delta_span(void *context, unsigned first, unsigned last)
{
    const struct forward_lookup_deltas *c = context;
    for (unsigned i = first; i < last; ++i) {
        unsigned char *copy = c->at[i];
        forward_lookup_copy(&copy, delta_state[i].storage, delta_state[i].bytes, c->restore);
    }
}

// The DeltaNet states are most of the bytes, and separate: the pool copies them from FORWARD_LOOKUP_POOL bytes on.
#define FORWARD_LOOKUP_POOL ((size_t)1 << 20)
static void forward_lookup_state(unsigned char *copy, unsigned position, bool restore, unsigned kept)
{
    struct forward_lookup_deltas deltas = {.restore = restore};
    const unsigned char *const base = copy;
    for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) {
        struct delta_state *s = delta_state + i;
#if VERIFY_FORK
        if (!restore && verify_fork.active) verify_fork.delta[i] = copy;
#endif
        deltas.at[i] = copy, copy += s->bytes;
        if (restore) s->end = position;
    }
    span_run(forward_lookup_delta_span, &deltas, MODEL_DELTANET_STATES, (size_t)(copy - base) >= FORWARD_LOOKUP_POOL ? 2 : UINT_MAX);
    forward_lookup_tail(copy, position, restore, kept);
}

static bool forward_lookup_fits(const struct compiled_model *model, unsigned position, unsigned T, size_t bytes)
{
    const unsigned end = position + T;
    const unsigned pressure = atomic_load_explicit(&memory.level, memory_order_relaxed);
    if (bytes > FORWARD_COPY_MAX || (pressure & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) ||
        (memory.simulate_at && kv_round_end(model, end) >= memory.simulate_at))
        return false;
    const size_t held = page_bytes(forward_copy.used), room = memory_room() + held;  // held: charged, and used again
    if (bytes < held) bytes = held;
    size_t growth = 0;
    if (kv_spill_enabled) {
        // All positional states have stored the prefix. A new group may also touch the first staging page.
        const unsigned prior_groups = (position + KIVI_GROUP - 1) / KIVI_GROUP;
        const size_t new_groups = (end + KIVI_GROUP - 1) / KIVI_GROUP - prior_groups;
        growth = kv_spill_append_growth(&kv_spill, new_groups * MODEL_KV_LAYERS);
    } else {
        const size_t kv = kv_resident_bytes(model, kv_round_end(model, end));
        if (kv > memory.kv) growth = kv - memory.kv;
    }
#if MODEL_DFLASH
    if (df.active && df.pipeline == 2) {
        const size_t stride = DF_L * 2 * DF_KV * (df.half ? sizeof(__fp16) : sizeof(float));
        const size_t kv = (position < DF_WINDOW ? position + 1 : DF_WINDOW) * stride;
        if (kv > df.cache.used) growth += page_bytes(kv) - page_bytes(df.cache.used);
        if (!df.workspace.used) growth += page_bytes(sizeof(struct df_workspace));
    }
#endif
    if (growth > room) return false;
    size_t minimum = forward_lookup_growth(end, T) + bytes;
    if (!history) minimum += page_bytes((size_t)MODEL_CONTEXT * sizeof(*history));
#ifdef MODEL_EXPERTS
    // A speculative block may borrow spare slots, but cannot shrink the mapped prefix or the slot floor.
    minimum += tier.prefix_bytes + (tier.count ? (size_t)MOE_K * MODEL_EXPERT_SLOT_BYTES : 0);
#endif
    return minimum <= room - growth;
}

static bool forward_lookup_trial(struct compiled_model *model, unsigned *ids, unsigned position, unsigned k,
                                 unsigned remaining, unsigned *accepted, unsigned *next, struct forward_lookup_stats *stats)
{
    const unsigned T = k + 1;
    const size_t state_bytes = forward_lookup_state_bytes(position);
    unsigned rows = T;
    const unsigned *input = ids;
    bool alternate = false;
#if VERIFY_FORK
    unsigned pair[6];
    // shortcut: the packed verifier supports two equal depth-two paths and dense KV.
    // Longer paths, spill, insufficient room and other formats keep lazy branching.
    if (policy.tree == 2 && policy.source == DF_NEURAL && policy.forked && k == 2 &&
        model->format == KV_FP16 && !kv_spill_enabled && !df.pipeline && DF_B >= 6 && BLOCK >= 6 &&
        position <= MODEL_CONTEXT - 6 && delta_direct_tokens >= 6
#if SME_PREFILL
        && (!use_sme || sme_tokens > 6)
#endif
#if MODEL_GPU_HYBRID
        && !hybrid_verifying
#endif
        && forward_lookup_fits(model, position, 6, page_bytes(state_bytes + 6u*MODEL_READOUT*sizeof(float)
                                                         + (draft_repair ? trial_rows(NULL, T) : 0)))) {
        memcpy(pair, ids, 3*sizeof(unsigned));
        pair[3] = ids[0], pair[4] = policy.alternative, pair[5] = policy.child;
        input = pair;
        rows = 6;
    }
#endif
    const size_t logit_bytes = (size_t)rows * MODEL_READOUT * sizeof(float);
    const size_t logit_offset = (state_bytes + sizeof(float) - 1) & ~(sizeof(float) - 1);
    const size_t extra = draft_repair ? trial_rows(NULL, T) : 0;
    const bool repair = extra && forward_lookup_fits(model, position, T, page_bytes(logit_offset + logit_bytes + extra));
    const size_t bytes = page_bytes(logit_offset + logit_bytes + (repair ? extra : 0));
    if (!state_bytes || !forward_lookup_fits(model, position, T, bytes)) {
        if (forward_copy.used) scratch_release(&forward_copy);
        ++stats->declined;
        return false;
    }
    // Kept from trial to trial: mapping it anew cost more than the copy (a zero-filled fault per page). memory_fit takes it
    // back between trials before an expert would lose its place, and a new context releases it with the other scratch.
    unsigned char *copy = scratch_workspace(&forward_copy, bytes, FORWARD_COPY_MAX);
    forward_copy_busy = true;
    ++stats->trials;
    if (model->format == KV_COMPACT && position % KIVI_GROUP + T > KIVI_GROUP) ++stats->compact_crossings;
#if VERIFY_FORK
    verify_fork.active = rows != T;
#endif
    forward_lookup_state(copy, position, false, 0);
    if (repair) trial_rows((float *)(copy + logit_offset + logit_bytes), T);
    const unsigned prior_kv = kv_valid;
    const size_t prior_charge = memory.kv;
    float *logits = (float *)(copy + logit_offset);
#if MODEL_GPU_HYBRID
    hybrid_prefill = hybrid_verifying && !metal_pressure();
#endif
#if MODEL_DFLASH
    verify_batch.active = df.active;
    if (verify_batch.active && verify_batch.specialize && k >= 2 && k <= 4 && rows == T)
        ++verify_batch.fixed[k];
#endif
    block_step(model, input, rows, position, logits, true);
#if MODEL_DFLASH
    verify_batch.active = false;
    // Packed siblings do not form a linear prefix. Exclude them from the read controller.
    if (verify_batch.meter_reads && rows != T) memset(verify_batch.cold, 0, sizeof(verify_batch.cold));
#endif
#if VERIFY_FORK
    if (verify_fork.active) {
        verify_fork.active = false;
        state_written = position + T;
        policy.forked = false;
        ++policy.parallel;
        policy.verified += 2;
        alternate = best_token(logits) == pair[4];
        if (alternate) {
            ++policy.hits;
            ++policy.alternate;
            memcpy(ids+1, pair+4, 2*sizeof(unsigned));
            logits += (size_t)3 * MODEL_READOUT;
        }
    }
#endif
#if MODEL_GPU_HYBRID
    hybrid_prefill = false;
#endif

    unsigned n = 0;
    bool terminal = false;
    for (; n < k;) {
        *next = best_token(logits + (size_t)n * MODEL_READOUT);
        if (*next != ids[n + 1]) {
            ++stats->rejected;
            break;
        }
        ++n;
        if ((terminal = n == remaining || end_token(*next))) break;
    }
    if (n == k && !terminal) *next = best_token(logits + (size_t)n * MODEL_READOUT);
    *accepted = n;

    // As in ordinary generation, never feed the final emitted ID when it hits EOS or the output limit.
    const unsigned committed = n + !terminal;
    // A selected sibling needs its own KV, taps and state. Rebuild only its committed prefix.
    const bool replay = alternate || (!repair && committed != T);
    if (committed != T || alternate) {
        const double start = milliseconds();
        forward_lookup_state(copy, position, true, replay ? 0 : committed);
        // KV5 keeps written capacity charged, including tentative disk records. On replay each row
        // uses only its causal values and the partial group's FP16 keys. Its INT8 keys are repacked
        // from the real rows on closure. Any tentative future group is overwritten before it is read.
        if (replay && model->format == KV_FP16 && kv_valid > prior_kv) {
            kv_advise(model, prior_kv, kv_valid, MADV_FREE_REUSABLE);
            if (kv_valid > kv_released) kv_released = kv_valid;
            kv_valid = prior_kv;
            memory.kv = prior_charge;
        }
        state_written = position;
        if (!replay) {
            repair_trial(ids, position, T, committed);
            ++stats->repairs;
            stats->repair_ms += milliseconds() - start;
        }
    }
    if (repair) trial_rows(NULL, T);
    argmax.logits = NULL;  // the readout's cached maxima refer to the temporary logits
    forward_copy_busy = false;
    if (replay) {
        ++stats->replays;
        if (alternate) {
            block_step(model, ids, committed, position, NULL, false);
            return true;
        }
        for (unsigned i = 0; i < committed; ++i)
            block_step(model, ids + i, 1, position + i, NULL, false);
    }
    return true;
}
