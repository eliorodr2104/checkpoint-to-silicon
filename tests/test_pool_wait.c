// Check the real runtime pool with synthetic work and measure its dispatch tail across several idle gaps.
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>
#include <sys/resource.h>

enum { ROUNDS = 4096, UNITS = 4 * (POOL_MAX + 1) };
static struct { _Alignas(128) volatile uint64_t word; } result[UNITS];
static uint64_t duration[ROUNDS];

static void work(const struct phase *p, unsigned u)
{
    uint32_t v = p->position + u + 1;
    for (unsigned i = 0; i < 256; ++i) {
        v ^= v << 13;
        v ^= v >> 17;
        v ^= v << 5;
    }
    result[u].word = (uint64_t)p->position << 32 | v;
}

static void phase(unsigned stamp, unsigned units)
{
    struct phase *p = next_phase();
    *p = (struct phase){.task = work, .first = {units}, .position = stamp};
    run_pool(p);
}

static int by_duration(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static double cpu_ms(struct rusage r)
{
    return 1000.0 * (r.ru_utime.tv_sec + r.ru_stime.tv_sec) + 0.001 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec);
}

int main(void)
{
    alarm(15);
    mach_timebase_info_data_t base;
    mach_timebase_info(&base);
    (void)next_phase();
    const unsigned units = 4 * (workers + 1);
    const double us = (double)base.numer / base.denom / 1000;
    const unsigned gaps[] = {0, 5, 60};
    printf("test_pool_wait: %u threads, %s, %u units per dispatch\n", workers + 1, wfet_spin_ticks ? "WFET" : "yield", units);
    for (unsigned b = 0; b < sizeof(gaps) / sizeof(*gaps); ++b) {
        const uint64_t ticks = gaps[b] * 1000ULL * base.denom / base.numer;
        struct rusage start, end;
        assert(!getrusage(RUSAGE_SELF, &start));
        uint64_t taken = 0, worker_units = 0;
        for (unsigned i = 0; i < ROUNDS; ++i) {
            const uint64_t idle = mach_absolute_time();
            while (ticks && mach_absolute_time() - idle < ticks) __asm__ volatile("yield");
            const unsigned stamp = b * ROUNDS + i + 1;
            const uint64_t at = mach_absolute_time();
            phase(stamp, units);
            taken += duration[i] = mach_absolute_time() - at;
            const uint32_t generation = atomic_load(&ticket) >> 32;
            for (unsigned w = 1; w <= workers; ++w) {
                const uint64_t r = atomic_load_explicit(&ran[w].word, memory_order_relaxed);
                if ((uint32_t)(r >> 32) == generation) worker_units += (uint32_t)r;
            }
            for (unsigned u = 0; u < units; ++u) assert((result[u].word >> 32) == stamp);
        }
        assert(!getrusage(RUSAGE_SELF, &end));
        qsort(duration, ROUNDS, sizeof(*duration), by_duration);
        printf("gap %2u us | dispatch mean %.3f us, p95 %.3f us, p99 %.3f us | process CPU %.2f ms | worker units %.1f%%\n",
               gaps[b], taken * us / ROUNDS, duration[ROUNDS * 95 / 100 - 1] * us, duration[ROUNDS * 99 / 100 - 1] * us,
               cpu_ms(end) - cpu_ms(start), 100.0 * worker_units / (ROUNDS * units));
    }
    return 0;
}
