// Private unlinked checkpoints. Both refer to the same disk5 KV records.
struct turn_checkpoint {
    unsigned position, closed;
    struct kv_spill file;
};
static struct turn_checkpoint turn_cache = {.file.fd = -1}, turn_prefix = {.file.fd = -1};

static void turn_drop(struct turn_checkpoint *slot)
{
    if (slot->file.fd >= 0) close(slot->file.fd);
    slot->file.fd = -1;
    slot->position = 0;
}

// Only the recurrent float arrays are rounded. Keep PLE, QSA and the current KV group verbatim.
static bool turn_half(unsigned char *data, unsigned position, bool restore)
{
    for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) {
        struct delta_state *s = delta_state + i;
        __fp16 *half = (__fp16 *)data;
        const size_t n = s->bytes / sizeof(float);
        if (restore) {
            for (size_t j = 0; j < n; ++j) s->storage[j] = half[j];
            s->end = position;
        } else {
            for (size_t j = 0; j < n; ++j) {
                if (!(fabsf(s->storage[j]) <= 65504.f)) return false;
                half[j] = (__fp16)s->storage[j];
            }
        }
        data += n * sizeof(*half);
    }
    forward_lookup_tail(data, position, restore, 0);
    return true;
}

static bool turn_transfer(struct compiled_model *model, struct turn_checkpoint *slot, unsigned position,
                          bool restore, bool half)
{
    size_t state = forward_lookup_state_bytes(state_written);
    if (!state) return false;
    if (half)
        for (unsigned i = 0; i < MODEL_DELTANET_STATES; ++i) state -= delta_state[i].bytes / 2;
    const size_t bytes = state + COMPACT_RING + sizeof(compact_ring);
    struct kv_spill *file = &slot->file;
    if (restore && (position != slot->position || bytes != file->record_bytes)) return false;
    size_t minimum = page_bytes(bytes);
#ifdef MODEL_EXPERTS
    minimum += tier.prefix_bytes + (tier.count ? (size_t)MOE_K * MODEL_EXPERT_SLOT_BYTES : 0);
#endif
    if (memory_room() < minimum) return false;
    unsigned char *data = temporary_workspace(bytes);
    if (!data) {
        memory_uncharge(bytes);
        return false;
    }
    if (!restore) {
        file->record_bytes = bytes;
        memcpy(file->directory, kv_spill.directory, sizeof(file->directory));
        if (half) {
            if (!turn_half(data, position, false)) {
                temporary_workspace_free(data, bytes);
                return false;
            }
        } else forward_lookup_state(data, position, false, 0);
        memcpy(data + state, model->work->cache, COMPACT_RING);
        memcpy(data + state + COMPACT_RING, compact_ring, sizeof(compact_ring));
    }
    const bool ok = kv_spill_transfer(file, 0, data, !restore);
    if (ok && restore) {
        if (half) turn_half(data, position, true);
        else forward_lookup_state(data, position, true, 0);
        memcpy(model->work->cache, data + state, COMPACT_RING);
        memcpy(compact_ring, data + state + COMPACT_RING, sizeof(compact_ring));
        state_written = position;
    }
    temporary_workspace_free(data, bytes);
    if (ok && !restore) slot->position = position;
    return ok;
}

// A change of scan, packing or backend at the split can change the logits.
static unsigned turn_cut(unsigned prompt, unsigned prefix)
{
    if (!prefix || prefix < 2 || prompt < prefix + 2 || prompt > BLOCK || prompt > delta_direct_tokens ||
        compact_closed(0, prompt) > prefix) return 0;
#if SME_PREFILL
    if (use_sme) return 0;
#endif
#if MODEL_GPU_HYBRID
    if (hybrid_available) return 0;
#endif
    return prefix;
}

static unsigned turn_resume(struct compiled_model *model, const unsigned *ids, unsigned count, bool aligned, bool half)
{
    if (!cached || state_written != cached) return 0;
    unsigned common = common_prompt(ids, count, history, cached);
    if (!aligned && common == cached && common < count) return cached;
    const unsigned at = turn_cache.position;
    const bool same = count == at && last_request.prompt == at;
    if (!at || common < at || (aligned && (at % BLOCK || count == at) && !same) ||
        (count == at && getenv("MODEL_DUMP_LOGITS"))) {
        // The prefix checkpoint has no logits. Always re-evaluate at least one following token.
        const unsigned prefix = turn_prefix.position;
        if (!prefix || prefix > common || prefix >= count) return 0;
        return turn_transfer(model, &turn_prefix, prefix, true, half) ? prefix : 0;
    }
    return turn_transfer(model, &turn_cache, at, true, half) ? at : 0;
}
