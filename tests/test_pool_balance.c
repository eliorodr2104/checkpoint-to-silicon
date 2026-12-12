// MODEL_SME_BALANCE on the real pool with synthetic units, one worker thread 8 times slower than the rest: every unit of every
// phase runs exactly once, in the end game (fewer units than threads, equal threads, one slow one) no phase hangs, and the
// slow thread does leave units to the others. Timing is not asserted.
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { MAX_UNITS = 64 };
static _Atomic unsigned runs[MAX_UNITS];
static _Atomic unsigned next_id;
static unsigned slow_id, slowdown = 1;

static void work(const struct phase *p, unsigned u)
{
    static __thread int id = -2;  // -1: the main thread, which never leaves a phase early; 0..: the workers in order of arrival
    if (id == -2) id = pthread_main_np() ? -1 : (int)atomic_fetch_add(&next_id, 1);
    uint32_t v = u + 1;
    const unsigned rounds = (unsigned)id == slow_id ? 3000 * slowdown : 3000;
    for (unsigned i = 0; i < rounds; ++i) v ^= v << 13, v ^= v >> 17, v ^= v << 5;
    static volatile uint32_t sink;
    sink = v, (void)sink;
    (void)p;
    atomic_fetch_add_explicit(&runs[u], 1, memory_order_relaxed);
}

static void phases_of(unsigned units, unsigned count)
{
    for (unsigned n = 0; n < count; ++n) {
        for (unsigned u = 0; u < MAX_UNITS; ++u) atomic_store(&runs[u], 0);
        struct phase *p = next_phase();
        *p = (struct phase){.task = work, .first = {units}, .balance = true};
        run_pool(p);
        for (unsigned u = 0; u < MAX_UNITS; ++u) assert(atomic_load(&runs[u]) == (u < units));
    }
}

int main(void)
{
    alarm(60);
    (void)next_phase();
    sme_balance = true;
    slowdown = 1;
    phases_of(workers, 300);          // fewer units than threads, all equal
    phases_of(3, 300);
    slowdown = 8, slow_id = 0;
    const uint64_t before = atomic_load(&balance_leaves);
    for (unsigned units = 1; units <= MAX_UNITS; units += 7) phases_of(units, 60);
    assert(workers < 3 || atomic_load(&balance_leaves) > before);
    sme_balance = false;
    phases_of(24, 20);
    printf("test_pool_balance: %u threads, every unit ran once in every phase, %llu threads left units to others\n", workers + 1,
           (unsigned long long)(atomic_load(&balance_leaves) - before));
    return 0;
}
