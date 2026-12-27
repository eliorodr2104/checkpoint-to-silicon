// Exercise the expert-slot service and the MoE op with synthetic packed experts.
#include <assert.h>
#include <Block.h>
#include <dispatch/dispatch.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>

static int fixture_completion(pthread_cond_t *, pthread_mutex_t *);
static int fixture_wait_on_address(void *, uint64_t, size_t, os_sync_wait_on_address_flags_t);
static void fixture_dispatch_async(dispatch_queue_t, dispatch_block_t);

#define TEST_EXPERT_IO
#define MODEL_MOE_SHARED_HIDDEN 32
#define TUNE_EXPERT_BUDGET (2 * MODEL_EXPERT_SLOT_BYTES)
#define TUNE_EXPERT_BUDGET_LIMIT (3 * MODEL_EXPERT_SLOT_BYTES)
#define TUNE_EXPERT_SLOTS 2
#define TUNE_EXPERT_PREFETCH 1
#define os_sync_wait_on_address fixture_wait_on_address
#define pthread_cond_wait fixture_completion
#define dispatch_async fixture_dispatch_async
#define main runtime_main
#include "../runtime/native.c"
#undef main
#undef dispatch_async
#undef os_sync_wait_on_address
#undef pthread_cond_wait

enum { EXTENT = MODEL_EXPERT_SLOT_BYTES, TOKENS = 35 };
static const struct weight extents[] = {{0, 2, false}, {EXTENT, 2, false}, {0, 2, false}, {EXTENT, 2, false}};
static const struct expert_collection collection = {2, MODEL_EXPERTS, MODEL_WIDTH, 0, extents, NULL};
static const struct moe_c moe_fixture = {.experts = &collection, .top_k = 1, .renormalize = true};
static const struct moe_w router = {0, SIZE_MAX}, next = {2 * MODEL_WIDTH * sizeof(uint16_t), SIZE_MAX};
struct core_weights {
    uint16_t router[4][MODEL_WIDTH];
    uint16_t gate[MODEL_MOE_SHARED_HIDDEN][MODEL_WIDTH], up[MODEL_MOE_SHARED_HIDDEN][MODEL_WIDTH];
    uint16_t down[MODEL_WIDTH][MODEL_MOE_SHARED_HIDDEN], mix[MODEL_WIDTH];
    float bias[MODEL_EXPERTS];
};
static struct core_weights core __attribute__((used, section("__MODEL,__weights"))) = {
    .router = {{0x3c00}, {0xbc00}, {0xbc00}, {0x3c00}}, .mix = {0x4000}, .bias = {0, 0.25f},
};
static unsigned char packed[2 * EXTENT];
static long owner[2];
static uint64_t used[2], ghost[MODEL_EXPERT_ENTRIES];
static _Atomic uint32_t ready[2];
static bool fetched[2], fake_read;
static unsigned selected_waits;
static unsigned completion_wakes;
static int fixture_completion(pthread_cond_t *cond, pthread_mutex_t *lock)
{
    if (cond != &tier.completed || !fake_read) return pthread_cond_wait(cond, lock);
    assert(lock == &tier.lock && tier.waiting_any && completion_wakes < 2);
    // An unrelated wake comes first. Only the second slot ever completes.
    if (++completion_wakes == 2) atomic_store_explicit(ready + 1, 1, memory_order_release);
    return 0;
}

static void check_wait_any(void)
{
    const unsigned later[] = {0, 1};
    group.pending[0] = ready;
    group.pending[1] = ready + 1;
    atomic_store(ready, 0);
    atomic_store(ready + 1, 0);
    fake_read = true;
    const unsigned before = expert_stats.bypasses;
    expert_wait_any(later, 2);
    assert(completion_wakes == 2 && !tier.waiting_any && !atomic_load(ready));
    assert(expert_stats.bypasses == before + 1);
    // A completion between the initial scan and locking must not sleep.
    atomic_store(ready, 1);
    expert_wait_any(later, 2);
    assert(completion_wakes == 2 && expert_stats.bypasses == before + 1);
    fake_read = false;
}

static void check_coalesce(void)
{
    unsigned later[] = {0, 1}, waiting = 2;
    group.pending[0] = ready;
    group.pending[1] = ready + 1;
    group.first[0] = 0, group.first[1] = 1, group.first[2] = 2;
    atomic_store(ready, 0);
    atomic_store(ready + 1, 1);
    const unsigned before = expert_stats.windows;
    // Mode 2 alone never delays a singleton. A rescan appends without duplicating it.
    unsigned n = group_ready_batch(later, &waiting);
    assert(n == 1 && group.run[0] == 1 && waiting == 1 && later[0] == 0);
    atomic_store(ready, 1);
    assert(group_collect(later, &waiting, n) == 2 && !waiting);
    assert(group.run[0] == 1 && group.run[1] == 0);

    expert_coalesce_ns = 1000;
    waiting = 2;
    assert(group_ready_batch(later, &waiting) == 2 && !waiting);
    atomic_store(ready + 1, 0);
    group.first[1] = 2;
    waiting = 2;
    assert(group_ready_batch(later, &waiting) == 1 && waiting == 1);
    assert(expert_stats.windows == before);
    // Timeout must preserve the outstanding slot and account for the delay.
    later[0] = 0, waiting = 2;
    group.first[1] = 1;
    const uint64_t ns = expert_stats.coalesce_ns;
    assert(group_ready_batch(later, &waiting) == 1 && waiting == 1 && later[0] == 1);
    assert(expert_stats.windows == before + 1 && expert_stats.coalesce_ns >= ns + expert_coalesce_ns);
    atomic_store(ready + 1, 1);
    assert(group_ready_batch(later, &waiting) == 1 && !waiting && group.run[0] == 1);
    assert(expert_stats.windows == before + 1);
    expert_coalesce_ns = 0;
}

static bool hold_speculation;
static dispatch_block_t delayed_speculation;

static void fixture_dispatch_async(dispatch_queue_t queue, dispatch_block_t task)
{
    if (hold_speculation && queue == dispatch_get_global_queue(QOS_CLASS_UTILITY, 0)) {
        assert(!delayed_speculation);
        delayed_speculation = Block_copy(task);
    } else dispatch_async(queue, task);
}

static void finish_delayed_speculation(void)
{
    assert(delayed_speculation);
    delayed_speculation();
    Block_release(delayed_speculation);
    delayed_speculation = NULL;
}

static int fixture_wait_on_address(void *address, uint64_t value, size_t size, os_sync_wait_on_address_flags_t flags)
{
    if ((address != ready && address != ready + 1) || !fake_read)
        return os_sync_wait_on_address(address, value, size, flags);
    // The pinned read has no completion in this fixture until the caller has issued the miss.
    assert(address == ready + 1);
    ++selected_waits;
    atomic_store_explicit(ready + 1, 1, memory_order_release);
    return 0;
}

static void pack_fixture(void)
{
    const uint16_t units[4] = {0x3000, 0x3000, 0x3000, 0x3000};
    const size_t stride = quant_row_bytes(2, MODEL_WIDTH);
    assert(expert_size(&collection, 2) == EXTENT);
    for (unsigned e = 0; e < MODEL_EXPERTS; ++e)
        for (unsigned r = 0; r < 3 * MODEL_WIDTH; r += 4) {
            unsigned char *tile = packed + e * EXTENT + r * stride;
            memcpy(tile, units, sizeof(units));
            for (unsigned g = 0; g < MODEL_WIDTH / QUANT_GROUP; ++g) {
                unsigned char *group = tile + sizeof(units) + g * (8 + 64);
                memset(group, 1 + e, 4);
                memset(group + 8, 0x55 + g + e, 64);
            }
        }
}

static void reset_slots(unsigned slots, size_t prefix)
{
    tier.count = tier.active = slots;
    tier.prefix_bytes = prefix;
    tier.owner = owner, tier.used = used, tier.ready = ready, tier.fetched = fetched, tier.ghost = ghost;
    for (unsigned i = 0; i < MODEL_EXPERT_ENTRIES; ++i) tier.slot_of[i] = -1;
    for (unsigned s = 0; s < 2; ++s) {
        owner[s] = -1, used[s] = 0, fetched[s] = false;
        atomic_store(&ready[s], 1);
    }
}

static void compare(unsigned T)
{
    static row_t input[TOKENS], expected[TOKENS], resident[TOKENS], actual[TOKENS];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i)
            input[t][i] = (t & 1 ? -1.0f : 1.0f) * (1 + (int)(i % 7)) / 9;
    reset_slots(0, sizeof(packed));
    for (unsigned t = 0; t < T; ++t)
        moe_block(&moe_fixture, &router, NULL, 0, 0, input + t, 1, expected + t, hidden, up, 0);
    assert(expected[0][0] != 0);
    moe_block(&moe_fixture, &router, &router, 0, 0, input, T, resident, hidden, up, 0);
    assert(!memcmp(expected, resident, T * sizeof(*expected)));
    reset_slots(1, 0);
    const uint64_t reads = expert_stats.misses;
    moe_block(&moe_fixture, &router, &router, 0, 0, input, T, actual, hidden, up, 0);
    assert(!memcmp(expected, actual, T * sizeof(*expected)));
    assert(expert_stats.misses - reads == (T == 1 ? 1u : 2u));
    assert(!forecast.pending && !forecast.rows);
}

// The per-expert route lists are the scan's pairs in the scan's order (the scan is written out here), and a block with a BF16
// router (its selection in the pool from 16 tokens, tied scores included) gives the bytes of the selection on main alone and
// of the tokens run one at a time.
static void idle(const struct phase *phase, unsigned unit) { (void)phase, (void)unit; }

static void check_routes(void)
{
    enum { E = MODEL_EXPERTS };
    tasks(idle, 1);  // starts the pool (MODEL_THREADS=2), so span_run really splits the selection
    assert(workers);
    static struct route routes[TOKENS];
    static const unsigned lengths[] = {1, 2, 31, 32, 33, TOKENS};
    for (unsigned pattern = 0; pattern < 3; ++pattern)  // mixed, only the last expert (the others empty), only the first
        for (unsigned l = 0; l < sizeof(lengths) / sizeof(*lengths); ++l) {
            const unsigned T = lengths[l], K = MOE_K;
            unsigned tokens[E] = {0};
            for (unsigned t = 0; t < T; ++t)
                for (unsigned k = 0; k < K; ++k) {
                    routes[t].expert[k] = pattern == 1 ? E - 1 : pattern == 2 ? 0 : (t * 7 + k * 3 + t / 5) % E;
                    routes[t].weight[k] = 1.f / (1 + t + k);
                    ++tokens[routes[t].expert[k]];
                }
            route_lists_build(routes, T, K, tokens, E);
            for (unsigned e = 0; e < E; ++e) {
                const unsigned *token;
                const float *weight;
                const unsigned n = route_rows(e, &token, &weight);
                unsigned scanned = 0;  // every route in token order, then rank
                for (unsigned t = 0; t < T; ++t)
                    for (unsigned k = 0; k < K; ++k)
                        if (routes[t].expert[k] == e) {
                            assert(scanned < n && token[scanned] == t && weight[scanned] == routes[t].weight[k]);
                            ++scanned;
                        }
                assert(n == tokens[e] && scanned == n);
            }
        }
    float scores[19];  // the selection's search: the first of equal scores, in whole vectors and in the tail
    for (unsigned n = 1; n <= 19; ++n)
        for (unsigned seed = 0; seed < 200; ++seed) {
            for (unsigned e = 0; e < n; ++e) scores[e] = seed ? (float)((seed * 7 + e * e * 5 + e) % 6) - 3 : -INFINITY;
            unsigned best = 0;
            for (unsigned e = 1; e < n; ++e) if (scores[e] > scores[best]) best = e;
            assert(first_largest(scores, n) == best);
        }
    struct moe_c bf16 = moe_fixture;
    bf16.bf16_router = true;
    static row_t input[TOKENS], block[TOKENS], single[TOKENS];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i)
            input[t][i] = t % 4 == 3 && i == 0 ? 0 : (t & 1 ? -1.0f : 1.0f) * (1 + (int)((i + t) % 7)) / 9;  // t % 4 == 3: tied scores
    for (unsigned l = 0; l < sizeof(lengths) / sizeof(*lengths); ++l) {
        const unsigned T = lengths[l];
        reset_slots(0, sizeof(packed));
        moe_block(&bf16, &router, NULL, 0, 0, input, T, block, hidden, up, 0);
        for (unsigned t = 0; t < T; ++t) {  // one token at a time: its selection and its expert groups on main alone
            reset_slots(0, sizeof(packed));
            moe_block(&bf16, &router, NULL, 0, 0, input + t, 1, single + t, hidden, up, 0);
        }
        assert(!memcmp(block, single, T * sizeof(*block)));
    }
    puts("test_expert_io: route lists and pooled BF16 selection give the scan's bytes");
}

#if SME_PREFILL
// The layer's tokens prepared once and placed per expert (the fused SME path) give the bytes of every SME expert gathering
// and preparing its own rows (the panel path, MODEL_SME_FUSED=0; its integer sums are the fused path's), with both experts on SME (every token of the layer is in one of
// them) and with one on SME and one in the NEON group (its tokens fewer than sme_tokens, so only some rows are needed).
static void check_act_reuse(void)
{
    assert(sme_fused);
    static row_t input[TOKENS], reuse[TOKENS], again[TOKENS];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned i = 0; i < MODEL_WIDTH; ++i)
            input[t][i] = (t & 1 ? -1.0f : 1.0f) * (1 + (int)((i * 3 + t) % 11)) / 13;
    const bool was_sme = use_sme, was_fused = sme_fused;
    const unsigned was_tokens = sme_tokens;
    use_sme = true;
    for (unsigned half = 0; half < 2; ++half)  // both experts on SME; only the larger (T odd: (T + 1) / 2 tokens, the other T / 2)
        for (unsigned T = 33; T <= TOKENS; T += 2) {
            sme_tokens = half ? (T + 1) / 2 : 1;
            const uint64_t batches = sme_expert_batches;
            for (unsigned on = 0; on < 2; ++on) {
                sme_fused = on;
                reset_slots(0, sizeof(packed));
                moe_block(&moe_fixture, &router, NULL, 0, 0, input, T, on ? reuse : again, hidden, up, 0);
            }
            assert(sme_expert_batches > batches && !memcmp(reuse, again, T * sizeof(*reuse)));
        }
    use_sme = was_sme, sme_fused = was_fused, sme_tokens = was_tokens;
    puts("test_expert_io: SME experts on tokens prepared once per layer give the bytes of per-expert preparation");
}
#endif

static void shared_matrix(uint16_t *w, unsigned count, unsigned salt)
{
    for (unsigned j = 0; j < count; ++j) {
        const uint32_t bits = (j + 1) * 2654435761u ^ (salt + 1) * 1664525u;
        const float value = ((int)(bits >> 25) - 64) / 512.f;
        uint32_t f32;
        memcpy(&f32, &value, sizeof(f32));
        w[j] = (uint16_t)(f32 >> 16);
    }
}

static double shared_dot(const uint16_t *weight, const float *x, unsigned columns)
{
    double sum = 0;
    for (unsigned j = 0; j < columns; ++j) sum += bf16_float(weight[j]) * x[j];
    return sum;
}

static void check_shared(void)
{
    enum { ROWS = 7, WIDTH = MODEL_WIDTH, F = MODEL_MOE_SHARED_HIDDEN };
    const struct shared_moe_w shared = {offsetof(struct core_weights, gate), offsetof(struct core_weights, up),
                                        offsetof(struct core_weights, down), offsetof(struct core_weights, mix)};
    struct moe_c moe = moe_fixture;
    moe.shared_hidden = F;
    assert((const void *)&core == (const void *)weight_start);
    shared_matrix(core.gate[0], F * WIDTH, 1);
    shared_matrix(core.up[0], F * WIDTH, 2);
    shared_matrix(core.down[0], WIDTH * F, 3);
    static row_t input[ROWS], routed[ROWS], result[ROWS], streamed[ROWS];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    for (unsigned t = 0; t < ROWS; ++t)
        for (unsigned j = 0; j < WIDTH; ++j)
            input[t][j] = (t & 1 ? -1.f : 1.f) * ((int)((17 * j + 23 * t) % 97) - 48) / 48.f;
    reset_slots(0, sizeof(packed));
    moe_block(&moe, &router, NULL, 0, 0, input, ROWS, routed, hidden, up, 0);
    const size_t saved_fixed = memory.fixed;
    memory.bounded = true;
    memory.total = 8 * (1u << 20);
#if SME_PREFILL
    const bool was_sme = use_sme, was_shared = sme_shared;
    const unsigned was_tokens = sme_tokens;
    sme_tokens = 1;
#endif
    // MODEL_SME_SHARED is on by default: on SME (first), and (so that the last result is NEON's for the decode comparison below)
    // with the flag on and no SME, which is NEON dot products: the same oracle with the same tolerance.
    for (unsigned pass = 0; pass < (SME_PREFILL ? 2u : 1u); ++pass)
    for (unsigned gated = 0; gated < 2; ++gated) {
#if SME_PREFILL
        use_sme = pass == 0, sme_shared = true;
#endif
        const struct shared_moe_w w = {.gate = shared.gate, .up = shared.up, .down = shared.down,
                                       .mix = gated ? shared.mix : SIZE_MAX};
        memcpy(result, routed, sizeof(result));
        moe_add_shared(&moe, &w, input, ROWS, result);
        float error = 0, largest = 0;
        for (unsigned t = 0; t < ROWS; ++t) {
            float act[F];
            for (unsigned j = 0; j < F; ++j) {
                const double gate = shared_dot(core.gate[j], input[t], WIDTH);
                act[j] = (float)(gate / (1 + exp(-gate)) * shared_dot(core.up[j], input[t], WIDTH));
            }
            const double scale = gated ? 1 / (1 + exp(-shared_dot(core.mix, input[t], WIDTH))) : 1;
            for (unsigned j = 0; j < WIDTH; ++j) {
                const float contribution = (float)(scale * shared_dot(core.down[j], act, F));
                largest = fmaxf(largest, fabsf(contribution));
                error = fmaxf(error, fabsf(result[t][j] - (routed[t][j] + contribution)));
            }
        }
        assert(largest > .001f && error <= largest * .0001f + .000001f);
    }
#if SME_PREFILL
    {   // the last run, flag on without SME, has the bytes of the flag off (the gate is in both)
        const struct shared_moe_w w = {.gate = shared.gate, .up = shared.up, .down = shared.down, .mix = shared.mix};
        sme_shared = false;
        memcpy(streamed, routed, sizeof(streamed));
        moe_add_shared(&moe, &w, input, ROWS, streamed);
        assert(!memcmp(streamed, result, sizeof(result)));
    }
    use_sme = was_sme, sme_shared = was_shared, sme_tokens = was_tokens;
#endif
    // The last run used the gate. Decode with a single streamed slot and a different partition of the same tokens.
    // Armed before moe_block as the generated block does, so the shared branch may run while a read is in flight, and is added
    // last. The same bytes as computing it after moe_block (not armed: moe_add_shared prepares and computes it), in decode and in a block.
    for (unsigned overlap = 0; overlap < 2; ++overlap) {
        reset_slots(1, 0);
        memset(streamed, 0, sizeof(streamed));
        for (unsigned t = 0; t < ROWS; ++t) {
            if (overlap) moe_shared_arm(&moe, &shared, input + t, 1);
            moe_block(&moe, &router, NULL, 0, 0, input + t, 1, streamed + t, hidden, up, 0);
            moe_add_shared(&moe, &shared, input + t, 1, streamed + t);
        }
        assert(!memcmp(result, streamed, sizeof(result)));
        reset_slots(1, 0);
        memset(streamed, 0, sizeof(streamed));
        if (overlap) moe_shared_arm(&moe, &shared, input, ROWS);
        moe_block(&moe, &router, &router, 0, 0, input, ROWS, streamed, hidden, up, 0);
        moe_add_shared(&moe, &shared, input, ROWS, streamed);
        assert(!memcmp(result, streamed, sizeof(result)) && shared_job.state == SHARED_NONE);
    }
    // Compile both the freshly emitted visit and the retained one after link repair.
    for (unsigned fresh = 0; fresh < 2; ++fresh) {
        reset_slots(1, 0);
        const struct { struct moe_w router; struct shared_moe_w router_shared; } weights = {router, shared}, *w = &weights;
        const struct { const struct moe_w *next; unsigned next_layer, layer, plan; } run = {&router, 0, 0, 0}, *r = &run;
        row_t *b[4] = {NULL, input, NULL, streamed};
        float (*moe_hidden)[MODEL_HIDDEN] = hidden, (*moe_up)[MODEL_HIDDEN] = up;
        const unsigned T = ROWS;
#include "shared_driver.h"
        assert(!memcmp(result, streamed, sizeof(result)) && shared_job.state == SHARED_NONE);
    }
    {  // the early compute itself: only while a read is outstanding, once, and the result is added last
        static row_t late[ROWS], early[ROWS];
        _Atomic uint32_t flag = 1;
        memcpy(late, routed, sizeof(late)), memcpy(early, routed, sizeof(early));
        shared_job.state = SHARED_NONE;
        moe_add_shared(&moe, &shared, input, ROWS, late);
        moe_shared_arm(&moe, &shared, input, ROWS);
        shared_ahead(&flag), shared_ahead(NULL);  // in memory, or in the prefix: nothing to overlap
        assert(shared_job.state == SHARED_ARMED);
        atomic_store(&flag, 0);
        shared_ahead(&flag);
        assert(shared_job.state == SHARED_DONE);
        moe_add_shared(&moe, &shared, input, ROWS, early);
        assert(!memcmp(late, early, sizeof(late)) && shared_job.state == SHARED_NONE);
    }
    assert(memory.scratch == page_bytes((size_t)ROWS * (2 * F + WIDTH + 1) * sizeof(float)));
    scratch_release_all();
    assert(!memory.scratch);
    memory.bounded = false;
    memory.total = 0;
    memory.fixed = saved_fixed;
    puts("test_expert_io: shared BF16 expert agrees with the gated and ungated oracle and streamed decode");
}

static void check_wait(void)
{
    reset_slots(2, 0);
    assign_slot(0, &collection, 0, 1);  // the demand batch pins this inflight read
    assign_slot(1, &collection, 1, 0);  // an unrelated inflight prefetch can yield its slot
    atomic_store(&ready[0], 0);
    atomic_store(&ready[1], 0);
    fake_read = true;
    const unsigned experts[] = {0, 1};
    struct weight where[2];
    _Atomic uint32_t *pending[2];
    issue_experts(&collection, 0, experts, 2, where, pending, false);
    fake_read = false;
    assert(selected_waits == 1 && pending[0] == ready + 1 && pending[1] == ready);
    assert(!atomic_load(&ready[0]));
    expert_wait(pending[0]);
    assert(!memcmp(weight_base(where[0]), packed, EXTENT));
    atomic_store(&ready[0], 1);
    reset_slots(2, 0);
    const struct route routes[] = {{.expert = {0}}, {.expert = {1}}};
    const double decay = tier.decay;
    tier.decay = 0.95;
    tier.score[0] = tier.score[1] = 0;
    recent_uses(&collection, 0, routes, 2, 1);
    const double old = tier.score[0];
    assert(old > 0 && old < tier.score[1]);
    tier.score[0] = tier.score[1] = 0;
    recent_uses(&collection, 0, routes, 1, 1);
    recent_uses(&collection, 0, routes + 1, 1, 1);
    assert(tier.score[0] == old && tier.score[1] == 1);
    tier.score[0] = tier.score[1] = 0;
    tier.decay = decay;
    expert_pairs = true;
    expert_joined = 0;
    const unsigned reversed[] = {1, 0};
    assert(load_experts(&collection, 0, reversed, 2, where) == 2 && expert_joined == 1);
    assert(!memcmp(weight_base(where[0]), packed + EXTENT, EXTENT));
    assert(!memcmp(weight_base(where[1]), packed, EXTENT));
    expert_pairs = false;
    unsigned char head[16], tail[16];
    read_pair(tier.fd, EXTENT-16, head, 16, 10240, tail, 16);
    assert(!memcmp(head, packed+EXTENT-16, 16) && !memcmp(tail, packed+EXTENT+10240, 16));
}

static void check_dormant_forecast(void)
{
    static row_t input[1], resident[1], streamed[1];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1;
    reset_slots(2, sizeof(packed));
    tier.active = 0;
    tier.prefix = mmap(NULL, sizeof(packed), PROT_READ, MAP_SHARED, tier.fd, 0);
    assert(tier.prefix != MAP_FAILED);
    memory.bounded = true;
    memory.total = 3 * EXTENT;
    open_expert_forecasts();
    assert(forecast.history && !forecast.rows);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, resident, hidden, up, 0);
    assert(!forecast.rows && !memory.scratch && !tier.active && tier.prefix_bytes == sizeof(packed));

    memory.kv = 2 * EXTENT;
    const uint64_t before = atomic_load(&tier.busy_ticks);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, streamed, hidden, up, 0);
    const uint64_t after = atomic_load(&tier.busy_ticks);
    assert(after > before && !memcmp(resident, streamed, sizeof(resident)));
    assert(tier.active == 1 && !tier.prefix_bytes && !forecast.rows && !memory.scratch);

    memory.kv = 0;
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, streamed, hidden, up, 0);
    assert(forecast.rows && forecast.pending && tier.slot_of[1] >= 0);
    assert(memory.scratch == page_bytes(MODEL_PLAN * sizeof(*forecast.rows)) && !memcmp(resident, streamed, sizeof(resident)));
    expert_wait(tier.ready + tier.slot_of[1]);
    assert(atomic_load(&tier.busy_ticks) > after);
    free(forecast.rows);
    forecast.rows = forecast.pending = NULL;
    memory.scratch = memory.total = 0;
    memory.bounded = false;
    tier.prefix = packed;
}

static void check_pressure_and_rewind(void)
{
    static row_t input[1], before[1], after[1];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1;
    reset_slots(2, 0);
    open_expert_forecasts();
    const uint64_t predicted = expert_stats.prefetches;
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, before, hidden, up, 0);
    assert(expert_stats.prefetches == predicted + 1 && forecast.pending && tier.slot_of[1] >= 0);
    const unsigned slot = (unsigned)tier.slot_of[1];
    expert_wait(tier.ready + slot);
    assert(!memcmp(tier.slots + (size_t)slot * EXTENT, packed + EXTENT, EXTENT));

    kv_rewind(NULL, 0);  // there is no KV in this fixture, but forecast history must still clear
    assert(!forecast.pending && !forecast.rows[0].count && tier.slot_of[1] == (int)slot);
    memory.level = DISPATCH_MEMORYPRESSURE_WARN;
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, after, hidden, up, 0);
    assert(tier.active == 1 && expert_stats.prefetches == predicted + 1 && tier.slot_of[1] < 0);
    assert(!memcmp(before, after, sizeof(before)));
    memory.level = 0;
}

static void check_adaptive_timeline(void)
{
    struct expert_prefetch_policy policy = {0};
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_FULL);
    for (unsigned i = 0; i < EXPERT_PREFETCH_WINDOW; ++i) expert_prefetch_observe(&policy, false);
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_REDUCED);
    for (unsigned i = 0; i < EXPERT_PREFETCH_WINDOW; ++i) expert_prefetch_observe(&policy, false);
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_OFF);
    for (unsigned i = 0; i < EXPERT_PREFETCH_PROBE_AFTER; ++i)
        assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_OFF);
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_REDUCED);
    for (unsigned i = 0; i < EXPERT_PREFETCH_WINDOW; ++i) expert_prefetch_observe(&policy, true);
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_FULL);
    assert(expert_prefetch_choose(&policy, true, false) == EXPERT_PREFETCH_REDUCED);
    assert(expert_prefetch_choose(&policy, true, true) == EXPERT_PREFETCH_OFF);
    for (unsigned i = 0; i < EXPERT_PREFETCH_PRESSURE_RECOVERY; ++i)
        assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_REDUCED);
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_FULL);
    assert(expert_prefetch_cap(EXPERT_PREFETCH_REDUCED, 6) == 3 && expert_prefetch_cap(EXPERT_PREFETCH_REDUCED, 1) == 1);
    assert(expert_prefetch_basis(&expert_tuning, 2 * EXTENT, 2, true) == EXPERT_PREFETCH_EXPLICIT);
    assert(expert_prefetch_basis(&expert_tuning, 3 * EXTENT - 1, 2, false) == EXPERT_PREFETCH_TUNED);
    assert(expert_prefetch_basis(&expert_tuning, 3 * EXTENT, 2, false) == EXPERT_PREFETCH_UNMEASURED);
    assert(expert_prefetch_basis(&expert_tuning, 2 * EXTENT - 1, 2, false) == EXPERT_PREFETCH_UNMEASURED);
    assert(expert_prefetch_basis(&expert_tuning, 2 * EXTENT, 1, false) == EXPERT_PREFETCH_UNMEASURED);

    policy.useful = 8, policy.pressure_hold = 2;
    expert_prefetch_rebase(&policy, EXPERT_PREFETCH_UNMEASURED);
    assert(policy.mode == EXPERT_PREFETCH_REDUCED && !policy.useful && policy.pressure_hold == 2);

    // Predictions that never issue a read stop, and try again later; one read starts the count over.
    policy = (struct expert_prefetch_policy){.mode = EXPERT_PREFETCH_REDUCED};
    for (unsigned i = 1; i < 2 * EXPERT_PREFETCH_BARREN; ++i) expert_prefetch_issued(&policy, i == EXPERT_PREFETCH_BARREN);
    assert(policy.mode == EXPERT_PREFETCH_REDUCED);
    expert_prefetch_issued(&policy, false);
    for (unsigned i = 0; i < EXPERT_PREFETCH_BARREN_SKIP; ++i)
        assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_OFF);
    assert(expert_prefetch_choose(&policy, false, false) == EXPERT_PREFETCH_REDUCED);
}

static void check_adaptive_moe(void)
{
    static row_t input[2], expected[2], actual[1];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1, input[1][0] = -1;
    reset_slots(0, sizeof(packed));
    for (unsigned t = 0; t < 2; ++t)
        moe_block(&moe_fixture, &router, NULL, 0, 0, input + t, 1, expected + t, hidden, up, 0);

    assert(!adaptive_experts.metrics.mode[EXPERT_PREFETCH_FULL] && !adaptive_experts.metrics.useful
           && !adaptive_experts.metrics.waste);
    adaptive_experts.enabled = true;
    adaptive_experts.explicit_depth = true;
    reset_slots(2, 0);
    kv_rewind(NULL, 0);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, actual, hidden, up, 0);
    assert(!memcmp(expected[0], actual[0], sizeof(row_t)) && tier.slot_of[1] >= 0);
    assert(adaptive_experts.metrics.mode[EXPERT_PREFETCH_FULL] == 1);
    assert(!adaptive_experts.metrics.useful && !adaptive_experts.metrics.waste);
    expert_wait(tier.ready + tier.slot_of[1]);
    moe_block(&moe_fixture, &router, NULL, 0, 0, input + 1, 1, actual, hidden, up, 0);
    assert(!memcmp(expected[1], actual[0], sizeof(row_t)) && adaptive_experts.metrics.useful == 1);

    reset_slots(2, 0);
    kv_rewind(NULL, 0);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, actual, hidden, up, 0);
    assert(tier.slot_of[1] == 1);
    memory.level = DISPATCH_MEMORYPRESSURE_WARN;
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, actual, hidden, up, 0);
    assert(tier.active == 1 && tier.slot_of[1] < 0 && adaptive_experts.metrics.waste == 1);
    assert(!memcmp(expected[0], actual[0], sizeof(row_t)));

    reset_slots(2, EXTENT);  // the demand stays in the prefix, so pressure must suppress a possible prefetch
    kv_rewind(NULL, 0);
    memory.level = DISPATCH_MEMORYPRESSURE_CRITICAL;
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, actual, hidden, up, 0);
    assert(tier.slot_of[1] < 0 && adaptive_experts.metrics.mode[EXPERT_PREFETCH_OFF] == 1);
    assert(!memcmp(expected[0], actual[0], sizeof(row_t)));

    memory.level = 0;
    kv_rewind(NULL, 0);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, actual, hidden, up, 0);
    assert(tier.slot_of[1] >= 0 && adaptive_experts.metrics.mode[EXPERT_PREFETCH_REDUCED] == 1);
    assert(adaptive_experts.metrics.pressure == 2);
    expert_wait(tier.ready + tier.slot_of[1]);
    assert(!memcmp(expected[0], actual[0], sizeof(row_t)));
}

static void check_budget_prefetch(void)
{
    static row_t input[1], measured[1], unmeasured[1];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1;
    memset(&adaptive_experts, 0, sizeof(adaptive_experts));
    adaptive_experts.enabled = true;
    reset_slots(2, 0);
    kv_rewind(NULL, 0);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, measured, hidden, up, 0);
    assert(adaptive_experts.metrics.tuned == 1 && !adaptive_experts.metrics.unmeasured && adaptive_experts.depth == 1);
    assert(tier.slot_of[1] >= 0);
    expert_wait(tier.ready + tier.slot_of[1]);

    reset_slots(2, EXTENT);
    kv_rewind(NULL, 0);
    memory.bounded = true;
    memory.total = 4 * EXTENT;
    memory.scratch = EXTENT;  // already reserved forecast workspace in this fixture
    memory.kv = EXTENT;        // one fewer slot fits after KV growth
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, unmeasured, hidden, up, 0);
    assert(tier.active == 1 && adaptive_experts.effective_bytes == 2 * EXTENT);
    assert(adaptive_experts.metrics.unmeasured == 1 && adaptive_experts.metrics.mode[EXPERT_PREFETCH_REDUCED] == 2);
    assert(!memcmp(measured, unmeasured, sizeof(measured)) && tier.slot_of[1] >= 0);
    expert_wait(tier.ready + tier.slot_of[1]);
    memory.bounded = false;
    memory.total = memory.scratch = memory.kv = 0;
}

// One decode pair on the fixture: layer 0 (input 1: expert 0), whose router probe predicts expert 1 for its next
// application, then that application with input x. x = -1 routes expert 1 (the prediction holds), x = 1 expert 0.
static void speculation_pair(float x, row_t *first, row_t *second)
{
    static row_t input[2];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1, input[1][0] = x;
    reset_slots(2, 0);
    kv_rewind(NULL, 0);
    moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, first, hidden, up, 0);
    moe_block(&moe_fixture, &router, NULL, 0, 0, input + 1, 1, second, hidden, up, 0);
    expert_wait(ready), expert_wait(ready + 1);
}

static uint64_t speculation_rounds(float x, unsigned rounds, const row_t *expected)
{
    static row_t first[1], second[1];
    const uint64_t before = adaptive_experts.metrics.spec_issued;
    for (unsigned i = 0; i < rounds; ++i) {
        speculation_pair(x, first, second);
        assert(!memcmp(expected[0], first[0], sizeof(row_t)) && !memcmp(expected[x < 0 ? 1 : 0], second[0], sizeof(row_t)));
    }
    return adaptive_experts.metrics.spec_issued - before;
}

static void check_speculation(void)
{
    // The estimator: fresh Beta(1,1), then moves with its observations, and equal inputs give equal bytes.
    static struct expert_speculation a, b, s;
    assert(expert_speculation_precision(&a, 3, 0) == .5);
    uint32_t seed = 1;
    for (unsigned i = 0; i < 500; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const unsigned layer = seed >> 28, rank = (seed >> 24) & 7;
        const bool used = (seed >> 8) % 10 < (rank < 2 ? 9u : 1u);
        expert_speculation_observe(&a, layer, rank, used), expert_speculation_observe(&b, layer, rank, used);
        if (!(seed & 7)) expert_speculation_displace(&a), expert_speculation_displace(&b);
        expert_speculation_busy(&a, .5), expert_speculation_busy(&b, .5);
    }
    assert(!memcmp(&a, &b, sizeof(a)));
    assert(expert_speculation_precision(&a, 4, 0) > .75 && expert_speculation_precision(&a, 4, 5) < .25);
    assert(a.contention > .49 && a.contention <= .5);
    // At a busy device a rank read 10% of the time is denied and one read 90% of the time is kept; an idle one reads
    // anything above the floor, never a read that is almost never used.
    s.contention = .5;
    for (unsigned i = 0; i < 100; ++i)
        for (unsigned rank = 0; rank < 4; ++rank) expert_speculation_observe(&s, 0, rank, rank < 2 ? i % 10 != 0 : i % 10 == 0);
    assert(expert_speculation_gain(&s, 0, 0, false) > 0 && expert_speculation_gain(&s, 0, 3, false) < 0);
    assert(expert_speculation_gain(&s, 0, 0, true) > 0 && expert_speculation_displacement(&s) == .125);
    s.contention = 0;
    assert(expert_speculation_gain(&s, 0, 3, false) < 0);

    // The runtime on the fixture: the speculative reads fall to zero when the prediction is wrong, come back when it
    // holds, and the output equals the prefetch-off output either way.
    static row_t expected[2], first[1];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    static row_t input[2];
    input[0][0] = 1, input[1][0] = -1;
    reset_slots(0, sizeof(packed));
    for (unsigned t = 0; t < 2; ++t) moe_block(&moe_fixture, &router, NULL, 0, 0, input + t, 1, expected + t, hidden, up, 0);
    const bool history = forecast.history;
    forecast.history = false;
    memset(&adaptive_experts, 0, sizeof(adaptive_experts));
    adaptive_experts.enabled = true;
    assert(speculation_rounds(1, 40, expected) <= 5);  // wrong every time: a few reads while it learns, then none
    assert(speculation_rounds(1, 30, expected) == 0);
    assert(adaptive_experts.metrics.spec_denied_value >= 60 && !adaptive_experts.metrics.spec_used);
    assert(speculation_rounds(-1, 60, expected) >= 30);  // right every time: it reads ahead again
    const uint64_t used = adaptive_experts.metrics.spec_used;
    assert(speculation_rounds(-1, 20, expected) == 20 && adaptive_experts.metrics.spec_used == used + 20);

    // An explicit depth keeps reading whatever the precision was: a fixed ceiling, as before.
    memset(&adaptive_experts, 0, sizeof(adaptive_experts));
    adaptive_experts.enabled = adaptive_experts.explicit_depth = true;
    const uint64_t reads = expert_stats.prefetches;
    speculation_rounds(1, 40, expected);
    assert(expert_stats.prefetches - reads == 40 && !adaptive_experts.metrics.spec_issued);

    // Two reads in flight already: no speculative read, whatever the precision.
    memset(&adaptive_experts, 0, sizeof(adaptive_experts));
    adaptive_experts.enabled = true;
    tier.inflight = SPEC_DEMAND_INFLIGHT;
    assert(speculation_rounds(-1, 5, expected) == 0 && adaptive_experts.metrics.spec_denied_demand == 5);
    tier.inflight = 0;

    // A speculative read leaves a slot holding an expert used more than the candidate, and takes a less used one.
    const double decay = tier.decay, gain = tier.gain;
    tier.decay = .95, tier.gain = 1;
    memset(&adaptive_experts, 0, sizeof(adaptive_experts));
    adaptive_experts.enabled = true;
    for (unsigned lower = 0; lower < 2; ++lower) {
        reset_slots(2, 0);
        kv_rewind(NULL, 0);
        owner[1] = 3, tier.slot_of[3] = 1;  // slot 1 holds the other layer's expert 1
        memset(tier.score, 0, sizeof(tier.score));
        tier.score[3] = lower ? 1 : 10, tier.score[1] = 5;
        input[0][0] = 1;
        moe_block(&moe_fixture, &router, &next, 0, 0, input, 1, first, hidden, up, 0);
        expert_wait(ready), expert_wait(ready + 1);
        assert(!memcmp(expected[0], first[0], sizeof(row_t)));
        assert(adaptive_experts.metrics.spec_denied_protected == 1 && (tier.slot_of[1] >= 0) == (lower != 0));
        tier.slot_of[3] = -1;
    }
    tier.decay = decay, tier.gain = gain;
    memset(tier.score, 0, sizeof(tier.score));
    memset(&adaptive_experts, 0, sizeof(adaptive_experts));
    forecast.history = history;
    reset_slots(2, 0);
    kv_rewind(NULL, 0);
}

static void check_scheduler(void)
{
    static row_t input[1], expected[2], actual[1];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1;
    const struct moe_c successor = {.experts = &collection, .top_k = 1, .sigmoid = true, .bf16_router = true, .scale = 1};
    const struct moe_w successor_w = {0, offsetof(struct core_weights, bias)};
    adaptive_experts.enabled = forecast.history = false;
    kv_rewind(NULL, 0);
    reset_slots(0, sizeof(packed));
    moe_block(&moe_fixture, &router, NULL, 0, 0, input, 1, expected, hidden, up, 0);
    moe_block(&successor, &successor_w, NULL, 0, 1, input, 1, expected + 1, hidden, up, 1);

    assert(expert_visit_distance(1, 2) == 2 && expert_visit_distance(3, 1) == 1);
    assert(expert_prefetch_value(1, 10, 20, 2, 0) == 10);
    assert(expert_prefetch_value(1, 10, 9, 2, 0) == 4);   // partial overlap, positive value
    assert(expert_prefetch_value(1, 10, 2, 2, 0) == -10); // misses its deadline entirely
    assert(expert_prefetch_value(.5, 10, 20, 2, 1) == -1);
    // Equal-size candidates with a good deadline diverge only by route confidence.
    assert(expert_prefetch_value(.25, 10, 20, 2, 1) < 0 && expert_prefetch_value(.75, 10, 20, 2, 1) > 0);

    for (unsigned trial = 0; trial < 3; ++trial) {
        const unsigned cancel = trial == 1;
        const bool busy = trial == 2;
        reset_slots(2, EXTENT);
        expert_scheduler = (typeof(expert_scheduler)){.enabled = true, .decode = true, .samples = 8,
                                                      .ticks_per_byte = 1, .ticks_per_run = 1000000000};
        expert_scheduler.routes[1] = (typeof(expert_scheduler.routes[0])){
            .config = &successor, .weights = &successor_w, .source = cancel ? 1 : 0,
            .count = 1, .experts = {1}, .hits = {{4}, {4}}, .trials = {{4}, {4}}};
        forecast.history = true; // one run uses history, one falls through to the router
        hold_speculation = true;
        // An outstanding demand arrives before admission. This visit uses the mapped prefix.
        assert(!tier.inflight);
        if (busy) tier.inflight = 1;
        const uint64_t before = expert_stats.prefetches, consumed = expert_stats.prefetch_hits;
        const uint64_t bytes = expert_stats.bytes;
        moe_block(&moe_fixture, &router, &next, 1, 0, input, 1, actual, hidden, up, 0);
        assert(!memcmp(expected[0], actual[0], sizeof(row_t)));
        if (busy) {
            assert(expert_scheduler.metrics.denied_busy == 1 && !delayed_speculation &&
                   !expert_scheduler.job && !expert_scheduler.queued_slot && !expert_scheduler.metrics.read_bytes &&
                   expert_stats.bytes == bytes && expert_stats.prefetches == before);
            tier.inflight = 0;
            hold_speculation = false;
            kv_rewind(NULL, 0);
            continue;
        }
        assert(expert_scheduler.metrics.visits == 1 && expert_scheduler.metrics.considered == 1 &&
               delayed_speculation && expert_scheduler.queued_slot && !tier.inflight);
        assert(expert_scheduler.routes[1].method == !cancel && expert_scheduler.routes[1].predicted[0] == 1);
        if (!cancel) finish_delayed_speculation();
        // The second visit needs exactly the same bytes. With speculation still queued, its own demand
        // read must replace the reservation, complete first and never be overwritten by the old closure.
        moe_block(&successor, &successor_w, NULL, 0, 1, input, 1, actual, hidden, up, 1);
        assert(!memcmp(expected[1], actual[0], sizeof(row_t)));
        assert(expert_scheduler.metrics.cancelled_for_demand == cancel &&
               expert_scheduler.metrics.started == 1 - cancel && expert_stats.prefetches == before + 1 - cancel);
        assert(expert_scheduler.metrics.read_bytes == (1 - cancel) * EXTENT &&
               expert_stats.prefetch_hits == consumed + 1 - cancel);
        assert(expert_scheduler.routes[1].trials[!cancel][0] > 4);
        if (cancel) finish_delayed_speculation();
        hold_speculation = false;
        assert(!expert_scheduler.job && !expert_scheduler.queued_slot && !tier.inflight);
        const int slot = tier.slot_of[3];
        assert(slot >= 0 && !memcmp(tier.slots + slot * EXTENT, packed + EXTENT, EXTENT));
        kv_rewind(NULL, 0);
        assert(!expert_scheduler.previous && !expert_scheduler.routes[1].count);
    }

    reset_slots(2, 0);
    assign_slot(0, &collection, 0, 0);
    assign_slot(1, &collection, 1, 1);
    ++tier.stamp;
    tier.score[0] = 1, tier.score[3] = 2;
    expert_scheduler.decode = false;
    assert(victim_slot(&collection, true, true) == 0);
    expert_scheduler.decode = true;
    expert_scheduler.routes[2] = (typeof(expert_scheduler.routes[0])){.count = 1, .experts = {0}};
    struct route routed = {.expert = {0}};
    assert(expert_scheduler_begin(&moe_fixture, &router, 0, 0, 1, &routed));
    assert(expert_scheduler.next_group[0] == 3 && victim_slot(&collection, true, true) == 1 &&
           expert_scheduler.metrics.retained == 1);

    // Advance a shared group through the second visit and token wrap without rebuilding other cursors.
    memory.level = DISPATCH_MEMORYPRESSURE_WARN;
    expert_scheduler_end(&collection, input[0], 0);
    for (unsigned plan = 1; plan <= 3; ++plan) {
        assert(expert_scheduler_begin(&moe_fixture, &router, plan == 1, plan % 3, 1, &routed));
        assert(expert_scheduler.next_group[0] == (plan == 2 ? 1u : 3u) &&
               expert_scheduler.next_group[1] == 2);
        expert_scheduler_end(&collection, input[0], 0);
    }
    memory.level = 0;
    kv_rewind(NULL, 0);
    assert(victim_slot(&collection, true, true) == 0);
    expert_scheduler.enabled = expert_scheduler.decode = false;
}

static void check_decode_borrow(void)
{
    static struct scratch prefill_scratch;
    static row_t input[2], expected[4], actual[4];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    input[0][0] = 1, input[1][0] = -1;
    tier.prefetch = 0;
    memory.bounded = true;
    // The limit counts whole slots after the prefix and honors an explicit smaller slot ceiling.
    assert(expert_slot_limit(3 * EXTENT - 1, EXTENT, 2) == 1);
    assert(expert_slot_limit(3 * EXTENT, EXTENT, 1) == 1);
    assert(expert_slot_limit(3 * EXTENT, EXTENT, 2) == 2);

    memory.total = 2 * EXTENT;
    reset_slots(1, 0);
    memset(scratch_workspace(&prefill_scratch, EXTENT, EXTENT), 1, EXTENT);
    uint64_t before = expert_stats.misses;
    for (unsigned i = 0; i < 4; ++i)
        moe_block(&moe_fixture, &router, NULL, 0, 0, input + i % 2, 1, expected + i, hidden, up, 0);
    assert(expert_stats.misses - before == 4 && tier.active == 1);

    reset_slots(1, 0);
    expert_borrow.capacity = 1;    // risk-free no-op when the configured ceiling leaves no loan
    expert_borrow_begin();
    assert(tier.active == 1 && !expert_borrow.decode && !expert_borrow.metrics.scratch_bytes && memory.scratch == EXTENT);
    expert_borrow_end();

    expert_borrow.capacity = 2;
    expert_borrow_begin();
    assert(expert_borrow.decode && tier.active == 2 && !memory.scratch && expert_borrow.metrics.scratch_bytes == EXTENT);
    assert(expert_borrow.metrics.prefill_slots == 1 && expert_borrow.metrics.peak_slots == 2);
    before = expert_stats.misses;
    for (unsigned i = 0; i < 4; ++i)
        moe_block(&moe_fixture, &router, NULL, 0, 0, input + i % 2, 1, actual + i, hidden, up, 0);
    assert(!memcmp(expected, actual, sizeof(expected)));
    assert(expert_stats.misses - before == 2 && expert_borrow.metrics.uses == 2 && expert_borrow.metrics.ready_hits == 1);

    memory.level = DISPATCH_MEMORYPRESSURE_WARN;
    expert_fit();
    assert(tier.active == 1 && tier.slot_of[1] < 0 && expert_borrow.metrics.pressure_revoked == 1);
    memory.level = 0;
    expert_fit();
    assert(tier.active == 2);
    // KV growth needs the extra slot back even at normal pressure.
    memory.kv = EXTENT;
    memory_fit();
    assert(tier.active == 1 && expert_borrow.metrics.revoked == 2);
    memory.kv = 0;
    expert_borrow_end();
    assert(!expert_borrow.decode && tier.active == 1);
    memset(scratch_workspace(&prefill_scratch, EXTENT, EXTENT), 2, EXTENT);
    assert(tier.active == 1 && memory.scratch == EXTENT);
    expert_borrow_begin();
    assert(tier.active == 2 && expert_borrow.metrics.revoked == 0 && expert_borrow.metrics.ready_hits == 0);
    expert_borrow_end();
    assert(tier.active == 1 && expert_borrow.metrics.revoked == 1 && expert_borrow.metrics.pressure_revoked == 0);

    assert(scratches[scratch_count - 1] == &prefill_scratch && !munmap(prefill_scratch.base, prefill_scratch.bytes));
    --scratch_count;
    expert_borrow.capacity = 0;
    memory.bounded = false;
    memory.total = 0;
}

// Slots of different sizes: the offset table, how many fit, which slot may take which expert, and a read at a slot's offset.
static void check_compact_slots(void)
{
    struct expert_need need[12];
    unsigned total = 0;
    for (unsigned i = 0; i < 10; ++i) need[i] = (struct expert_need){(i + 1) * 16384, 10 - i};
    unsigned n = expert_need_merge(need, 10);
    static const unsigned kept[EXPERT_CLASSES] = {1, 2, 3, 4, 5, 6, 8, 10};  // the 9 and the 7 (fewest experts to widen) went up
    assert(n == EXPERT_CLASSES);
    for (unsigned i = 0; i < n; ++i) assert(need[i].bytes == kept[i] * 16384u), total += need[i].count;
    assert(total == 55 && expert_need_merge(need, 3) == 3);

    static const size_t offsets[] = {0, 2 * EXTENT, 3 * EXTENT, 5 * EXTENT};  // slots of 2, 1 and 2 extents
    static unsigned char classes[] = {1, 0, 1};
    unsigned char *const map = tier.slots, *const small = mmap(NULL, 3 * EXTENT, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    assert(small != MAP_FAILED);
    tier.slot_off = (size_t *)offsets, tier.slot_class = classes, tier.slot_n = 3, tier.slots = small;
    assert(slot_at(1) == 2 * EXTENT && slot_bytes(0) == 2 * EXTENT && slot_bytes(1) == EXTENT);
    assert(expert_slots_fit(2 * EXTENT - 1, 3) == 0 && expert_slots_fit(2 * EXTENT, 3) == 1 && expert_slots_fit(3 * EXTENT, 3) == 2);
    assert(expert_slots_fit(5 * EXTENT, 3) == 3 && expert_slots_fit(100 * EXTENT, 99) == 3 && expert_slots_fit(5 * EXTENT, 2) == 2);
    assert(expert_slot_limit(6 * EXTENT, EXTENT, 3) == 3 && expert_slot_limit(4 * EXTENT, EXTENT, 3) == 2 && expert_slot_limit(EXTENT, EXTENT, 3) == 0);

    // Two slots, the first of 2 extents (class 1), the second of 1 (class 0). A class 1 expert takes only the first.
    static const size_t two[] = {0, 2 * EXTENT, 3 * EXTENT};
    tier.slot_off = (size_t *)two, tier.slot_n = 2;
    reset_slots(2, 0);
    tier.entry_class[1] = 1, tier.entry_class[3] = 0;
    ++tier.stamp;
    assert(victim_slot_for(&collection, true, true, 1) == 0);
    assert(victim_slot_for(&collection, true, true, 0) == 1);  // both empty: the smaller slot
    assign_slot(0, &collection, 0, 1), assign_slot(1, &collection, 1, 1);
    ++tier.stamp;  // a new batch holds neither
    tier.score[1] = 5, tier.score[3] = 1;  // the small slot holds the less used expert
    assert(victim_slot_for(&collection, true, true, 0) == 1 && victim_slot_for(&collection, true, true, 1) == 0);
    tier.score[1] = 1, tier.score[3] = 5;
    assert(victim_slot_for(&collection, true, true, 0) == 0 && victim_slot_for(&collection, true, true, 1) == 0);
    tier.used[0] = tier.stamp;  // held by the batch: no slot is big enough for a class 1 expert
    assert(victim_slot_for(&collection, true, true, 1) < 0 && victim_slot_for(&collection, true, true, 0) == 1);
    tier.used[0] = 0;

    // A block pass that has not reached layer 1 keeps its expert over a more used one of layer 0; a token does not.
    tier.score[1] = 5, tier.score[3] = 1, tier.ahead = 2;
    assert(victim_slot_for(&collection, true, true, 0) == 0);
    tier.ahead = 0;
    assert(victim_slot_for(&collection, true, true, 0) == 1);

    // Reads land at the slot's offset, in a slot larger than the expert as well as in one of its size.
    for (unsigned s = 0; s < 2; ++s) {
        read_slot(s, &collection, extents[1], false, NULL);
        expert_wait(tier.ready + s);
        assert(!memcmp(tier.slots + two[s], packed + EXTENT, EXTENT));
    }
    // Growing and shrinking the active slots moves by the table's offsets.
    tier.count = 2, tier.active = 1;
    expert_fit();
    assert(tier.active == 2 && expert_effective_bytes() == tier.prefix_bytes + 3 * EXTENT);
    tier.count = 1;
    expert_fit();
    assert(tier.active == 1 && tier.slot_of[3] < 0 && tier.slot_of[1] == 0);

    // A cached later hit has reserved the sole wide slot. Issue two wide demands in order.
    reset_slots(2, 0);
    tier.entry_class[0] = 1;
    assign_slot(0, &collection, 0, 1);
    const unsigned both[] = {0, 1};
    struct weight where[2];
    assert(load_experts(&collection, 0, both, 2, where) == 1);
    assert(!memcmp(weight_base(where[0]), packed, EXTENT));
    assert(load_experts(&collection, 0, both+1, 1, where) == 1);
    assert(!memcmp(weight_base(where[0]), packed+EXTENT, EXTENT));

    tier.slot_off = NULL, tier.slot_class = NULL, tier.slot_n = 0, tier.slots = map;
    memset(tier.entry_class, 0, sizeof(tier.entry_class));
    assert(!munmap(small, 3 * EXTENT));
}

#ifndef TEST_METAL_GROUPS
int main(int argc, char **argv)
{
    assert(argc == 2 && !setenv("MODEL_THREADS", "2", 1) && !setenv("MODEL_PREFETCH_HISTORY", "1", 1));
    assert(last_rows(8, false, false, true) == 0);
    tier.skip = 0.1f;  // decode spares the cold experts the prompt left in RAM: the last MoE op keeps every row
    assert(last_rows(8, false, false, true) == 8 && last_rows(8, false, false, false) == 0);
    tier.skip = 0;
    tier.prefetch = 1;
    tier.prefix = packed;
    pack_fixture();
    char file[PATH_MAX];
    assert(snprintf(file, sizeof(file), "%s/experts.XXXXXX", argv[1]) < (int)sizeof(file));
    tier.fd = mkstemp(file);
    assert(tier.fd >= 0 && !unlink(file) && write(tier.fd, packed, sizeof(packed)) == sizeof(packed));
    tier.slots = mmap(NULL, sizeof(packed), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    assert(tier.slots != MAP_FAILED);
    check_shared();
    check_routes();
#if SME_PREFILL
    check_act_reuse();
#endif
    compare(1);
    compare(7);
    compare(TOKENS);
    expert_ready_first = 1;
    compare(1);
    compare(7);
    compare(TOKENS);
    check_wait_any();
    expert_ready_first = 2;
    check_coalesce();
    compare(1);
    compare(7);
    compare(TOKENS);
    expert_coalesce_ns = 4000;
    compare(1);
    compare(7);
    compare(TOKENS);
    expert_coalesce_ns = 0;
    expert_ready_first = 0;
    const size_t small = MODEL_EXPERT_FILE_BYTES / 4;
    assert(expert_slot_target(small, EXTENT, 0, "auto") == small);
    assert(expert_slot_target(small*3, EXTENT, 0, NULL) == small*3 && expert_slot_target(small*3, EXTENT, 0, "auto") == small*3);
    assert(expert_slot_target(small, EXTENT, 2, "auto") == 2*EXTENT);
    assert(expert_slot_target(small, EXTENT, 2, "1") == EXTENT);
    check_wait();
    check_dormant_forecast();
    check_pressure_and_rewind();
    check_adaptive_timeline();
    check_adaptive_moe();
    check_budget_prefetch();
    check_speculation();
    check_scheduler();
    check_decode_borrow();
    check_compact_slots();
    assert(!munmap(tier.slots, sizeof(packed)) && !close(tier.fd));
    puts("Expert reads: exact streamed output, priority, pressure, rewind, adaptive and deadline prefetch");
}
#endif
