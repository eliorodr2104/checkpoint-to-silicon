// Included after the generated forward and prefill. Save the mutable DeltaNet carries/rings, PLE
// history and incomplete QSA group sums. Positional K/V is recovered by the causal prefix.
struct forward_lookup_stats { unsigned trials, rejected, replays, declined, compact_crossings; };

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
    if (!memory.bounded || sampler->temperature > 0 || !cpu || strcmp(cpu, "neon") ||
        (decode && strcmp(decode, "cpu")) || generated_q4 || delta_direct_tokens < 2)
        return 0;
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
    size_t ranks = 0;
    for (unsigned i = 0; i < MODEL_KV_LAYERS; ++i) {
        const struct qsa_state *s = qsa_states + i;
        if (!s->index) continue;
        const size_t groups = end / s->index->group, limit = s->index->budget / s->index->group;
        bytes += page_bytes(groups * s->index->dim * sizeof(float)) - page_bytes(qsa_key_bytes(s));
        if (groups > limit && limit > ranks) ranks = limit;
    }
    bytes += page_bytes((size_t)T * MODEL_QSA_MAX_ROWS * sizeof(float))
           + page_bytes((size_t)T * 8 * MODEL_KV_HEADS * sizeof(struct partial));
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

static void forward_lookup_state(unsigned char *copy, unsigned position, bool restore)
{
    for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) {
        struct delta_state *s = delta_state + i;
        forward_lookup_copy(&copy, s->storage, s->bytes, restore);
        if (restore) s->end = position;
    }
#if MODEL_PLE_FORMAT
    for (unsigned i = 0; i < MODEL_PLE_LAYERS; ++i) {
        struct ple_state *s = ple_state + i;
        forward_lookup_copy(&copy, s->context, sizeof(s->context), restore);
        forward_lookup_copy(&copy, s->ring, s->bytes, restore);
        if (restore) s->end = position;
    }
#endif
#if MODEL_QSA
    for (unsigned i = 0; i < MODEL_KV_LAYERS; ++i) {
        struct qsa_state *s = qsa_states + i;
        if (!s->index) continue;
        forward_lookup_copy(&copy, s->sum, (size_t)s->index->dim * sizeof(float), restore);
        if (!restore) continue;
        const size_t after = page_bytes(qsa_key_bytes(s));
        s->end = position;
        const size_t keep = page_bytes(qsa_key_bytes(s));
        if (after > keep) {
            release_pages((unsigned char *)s->keys + keep, after - keep);
            memory_uncharge(after - keep);
        }
    }
#endif
}

static bool forward_lookup_fits(const struct compiled_model *model, unsigned position, unsigned T, size_t bytes)
{
    const unsigned end = position + T;
    const unsigned pressure = atomic_load_explicit(&memory.level, memory_order_relaxed);
    if (bytes > (128u << 20) || (pressure & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) ||
        (memory.simulate_at && kv_round_end(model, end) >= memory.simulate_at))
        return false;
    const size_t room = memory_room();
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
    const size_t state_bytes = forward_lookup_state_bytes(position), logit_bytes = (size_t)T * MODEL_READOUT * sizeof(float);
    const size_t logit_offset = (state_bytes + sizeof(float) - 1) & ~(sizeof(float) - 1);
    const size_t bytes = page_bytes(logit_offset + logit_bytes);
    if (!state_bytes || !forward_lookup_fits(model, position, T, bytes)) {
        ++stats->declined;
        return false;
    }
    memory_charge(bytes);
    unsigned char *copy = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
                               VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1), 0);
    if (copy == MAP_FAILED) {
        memory_uncharge(bytes);
        ++stats->declined;
        return false;
    }
    ++stats->trials;
    if (model->format == KV_COMPACT && position % KIVI_GROUP + T > KIVI_GROUP) ++stats->compact_crossings;
    forward_lookup_state(copy, position, false);
    const unsigned prior_kv = kv_valid;
    const size_t prior_charge = memory.kv;
    float *logits = (float *)(copy + logit_offset);
    block_step(model, ids, T, position, logits, true);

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
    if (committed != T) {
        forward_lookup_state(copy, position, true);
        // KV5 keeps written capacity charged, including tentative disk records. On replay each row
        // uses only its causal values and the partial group's FP16 keys. Its INT8 keys are repacked
        // from the real rows on closure. Any tentative future group is overwritten before it is read.
        if (model->format == KV_FP16 && kv_valid > prior_kv) {
            kv_advise(model, prior_kv, kv_valid, MADV_FREE_REUSABLE);
            if (kv_valid > kv_released) kv_released = kv_valid;
            kv_valid = prior_kv;
            memory.kv = prior_charge;
        }
        state_written = position;
    }
    argmax.logits = NULL;  // the readout's cached maxima refer to the temporary logits
    check(!munmap(copy, bytes), "draft: could not release verification workspace");
    memory_uncharge(bytes);
    if (committed != T) {
        ++stats->replays;
        for (unsigned i = 0; i < committed; ++i)
            block_step(model, ids + i, 1, position + i, NULL, false);
    }
    return true;
}
