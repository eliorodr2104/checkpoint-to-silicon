// Bench-only decode demand capture. Timestamps are mach_absolute_time ticks relative to one request.
enum demand_source { DEMAND_PREFIX, DEMAND_SLOT_READY, DEMAND_SLOT_BUSY, DEMAND_MISS };
struct demand_expert {
    size_t bytes;
    unsigned id;
    enum demand_source source;
    uint64_t issue, submit, read_start, read_end, ready, eligible, wait_start, wait_end, consume;
};
struct demand_moe {
    unsigned position, plan, layer, count;
    uint64_t mixer_enter, enter, route, exit;
    struct demand_expert expert[MOE_K];
#ifdef MODEL_EXPERT_SCHEDULE_V1
    const struct moe_c *config;
    const struct moe_w *weights;
    unsigned next_plan, early_count, early_ids[MOE_K];
    size_t cold_bytes[MOE_K];
    uint64_t early_start, early_end;
#endif
};
struct demand_kv {
    unsigned position, plan, state, group, budget, words;
    uint64_t enter, mask_ready, consume;
    bool dense;
};
static struct {
    FILE *file;
    struct demand_moe *visits, *visit;
    struct demand_kv *kv;
    uint16_t *masks;
    size_t moe_bytes, kv_bytes, mask_bytes;
    size_t visit_count, kv_count, stride;
    uint64_t origin, mixer_enter;
    unsigned position;
    bool decode, router_probe;
} demand_trace;

static uint64_t demand_tick(void) { return mach_absolute_time() - demand_trace.origin + 1; }

static void demand_open(const char *path, const unsigned *ids, unsigned count, unsigned prompt)
{
    check(count > prompt && count - prompt <= 16 && MODEL_EXPERT_COLLECTIONS == 1,
          "MODEL_BENCH_DEMAND_TRACE: requires 1 to 16 decode steps and one expert collection");
    check(tier.prefetch == 0 && tier.skip == 0 && !adaptive_experts.enabled, "MODEL_BENCH_DEMAND_TRACE: requires prefetch, skip and adaptation off");
    const size_t steps = count - prompt;
    demand_trace.router_probe = setting("BENCH_ROUTER_PROBE", 0, 1);
#ifndef MODEL_EXPERT_SCHEDULE_V1
    check(!demand_trace.router_probe, "MODEL_BENCH_ROUTER_PROBE: no compiled expert visit schedule");
#endif
    demand_trace.moe_bytes = steps * MODEL_PLAN * sizeof(struct demand_moe);
#if MODEL_QSA
    demand_trace.stride = ((size_t)count + 15) / 16;  // ATTENTION_TILE in tech/attention.c
    demand_trace.kv_bytes = steps * MODEL_KV_LAYERS * sizeof(struct demand_kv);
    demand_trace.mask_bytes = steps * MODEL_KV_LAYERS * demand_trace.stride * sizeof(uint16_t);
#endif
    check(demand_trace.moe_bytes + demand_trace.kv_bytes + demand_trace.mask_bytes <= (4 << 20),
          "MODEL_BENCH_DEMAND_TRACE: exceeds 4 MiB trace buffer");
    demand_trace.visits = temporary_workspace(demand_trace.moe_bytes);
#if MODEL_QSA
    demand_trace.kv = temporary_workspace(demand_trace.kv_bytes);
    demand_trace.masks = temporary_workspace(demand_trace.mask_bytes);
    check(demand_trace.kv && demand_trace.masks, "cannot allocate QSA trace buffers");
#endif
    check(demand_trace.visits, "cannot allocate expert trace buffer");
    demand_trace.file = fopen(path, "wbx");
    check(demand_trace.file, "cannot create demand trace");
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(ids, count * sizeof(*ids), hash);
    mach_timebase_info_data_t clock;
    check(mach_timebase_info(&clock) == KERN_SUCCESS && clock.denom, "cannot read clock timebase");
    fprintf(demand_trace.file, "{\"kind\":\"header\",\"schema\":\"c2si-demand-v1\",\"prompt_tokens\":%u,"
            "\"decode_tokens\":%zu,\"ticks_numer\":%u,\"ticks_denom\":%u,\"kv_tile_rows\":16,\"input_sha256\":\"",
            prompt, steps, clock.numer, clock.denom);
    for (unsigned j = 0; j < sizeof(hash); ++j) fprintf(demand_trace.file, "%02x", hash[j]);
    fputs("\"}\n", demand_trace.file);
    demand_trace.origin = mach_absolute_time();
}

static struct demand_expert *demand_for(unsigned id)
{
    if (__builtin_expect(demand_trace.visit != NULL, 0))
        for (unsigned i = 0; i < demand_trace.visit->count; ++i)
            if (demand_trace.visit->expert[i].id == id) return &demand_trace.visit->expert[i];
    return NULL;
}

static void demand_route(uint64_t entered, unsigned plan, unsigned layer, const unsigned *experts, unsigned count)
{
    check(count <= MOE_K && demand_trace.visit_count < demand_trace.moe_bytes / sizeof(struct demand_moe),
          "expert trace shape exceeded");
    struct demand_moe *visit = &demand_trace.visits[demand_trace.visit_count++];
    *visit = (struct demand_moe){.position = demand_trace.position, .plan = plan, .layer = layer,
                                  .count = count, .mixer_enter = demand_trace.mixer_enter, .enter = entered, .route = demand_tick()};
    demand_trace.mixer_enter = 0;
    for (unsigned i = 0; i < count; ++i) visit->expert[i].id = experts[i];
    demand_trace.visit = visit;
}

#if MODEL_QSA
static void demand_mask(unsigned position, unsigned plan, unsigned state, const struct qsa_c *index,
                        uint64_t enter, uint64_t ready, uint64_t consume, const uint16_t *mask, unsigned words)
{
    check(position == demand_trace.position && demand_trace.kv_count < demand_trace.kv_bytes / sizeof(struct demand_kv)
          && words <= demand_trace.stride, "QSA trace shape exceeded");
    const size_t at = demand_trace.kv_count++;
    demand_trace.kv[at] = (struct demand_kv){position, plan, state, index->group, index->budget, words,
                                            enter, ready, consume, !mask};
    if (mask) memcpy(demand_trace.masks + at * demand_trace.stride, mask, words * sizeof(*mask));
}
#endif

static void demand_close(void)
{
    FILE *f = demand_trace.file;
    for (size_t i = 0; i < demand_trace.visit_count; ++i) {
        const struct demand_moe *v = demand_trace.visits + i;
        fprintf(f, "{\"kind\":\"expert\",\"position\":%u,\"plan\":%u,\"layer\":%u,"
                "\"mixer_enter\":%llu,\"enter\":%llu,\"route\":%llu,\"exit\":%llu,\"experts\":[",
                v->position, v->plan, v->layer, v->mixer_enter, v->enter, v->route, v->exit);
        for (unsigned j = 0; j < v->count; ++j) {
            const struct demand_expert *d = v->expert + j;
            static const char *names[] = {"prefix", "slot_ready", "slot_busy", "miss"};
            fprintf(f, "%s{\"id\":%u,\"bytes\":%zu,\"source\":\"%s\",\"issue\":%llu,\"submit\":%llu,"
                    "\"read_start\":%llu,\"read_end\":%llu,\"ready\":%llu,\"eligible\":%llu,"
                    "\"wait_start\":%llu,\"wait_end\":%llu,\"consume\":%llu}",
                    j ? "," : "", d->id, d->bytes, names[d->source], d->issue, d->submit, d->read_start, d->read_end,
                    d->ready, d->eligible, d->wait_start, d->wait_end, d->consume);
        }
        fputc(']', f);
#ifdef MODEL_EXPERT_SCHEDULE_V1
        if (v->early_count) {
            fprintf(f, ",\"early_router\":{\"plan\":%u,\"start\":%llu,\"end\":%llu,\"candidates\":[",
                    v->next_plan, v->early_start, v->early_end);
            for (unsigned j = 0; j < v->early_count; ++j)
                fprintf(f, "%s[%u,%zu]", j ? "," : "", v->early_ids[j], v->cold_bytes[j]);
            fputs("]}", f);
        }
#endif
        fputs("}\n", f);
    }
    for (size_t i = 0; i < demand_trace.kv_count; ++i) {
        const struct demand_kv *v = demand_trace.kv + i;
        fprintf(f, "{\"kind\":\"kv\",\"position\":%u,\"plan\":%u,\"state\":%u,\"enter\":%llu,"
                "\"mask_ready\":%llu,\"consume\":%llu,\"group\":%u,\"budget\":%u,\"dense\":%s,\"tiles\":[",
                v->position, v->plan, v->state, v->enter, v->mask_ready, v->consume, v->group, v->budget, v->dense ? "true" : "false");
        bool comma = false;
        for (unsigned p = 0; !v->dense && p < v->words; ++p) {
            const unsigned bits = demand_trace.masks[i * demand_trace.stride + p];
            if (bits) fprintf(f, "%s[%u,%u]", comma ? "," : "", p, bits), comma = true;
        }
        fputs("]}\n", f);
    }
    fprintf(f, "{\"kind\":\"end\",\"complete\":true,\"expert_visits\":%zu,\"kv_visits\":%zu}\n",
            demand_trace.visit_count, demand_trace.kv_count);
    check(!ferror(f) && !fclose(f), "cannot seal demand trace");
    temporary_workspace_free(demand_trace.visits, demand_trace.moe_bytes);
#if MODEL_QSA
    temporary_workspace_free(demand_trace.kv, demand_trace.kv_bytes);
    temporary_workspace_free(demand_trace.masks, demand_trace.mask_bytes);
#endif
    memset(&demand_trace, 0, sizeof(demand_trace));
}
