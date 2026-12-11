/* Build: xcrun clang -O2 -mcpu=native membw.c -o membw -pthread
 * Read-only DRAM bandwidth of the CPU (no sudo): membw [--mb N] [--seconds S] [--reps R] [--threads N] [--chunk-bytes B]
 * One region of N MiB (default and maximum 1024, far past the caches), filled with non-zero data so every page is
 * really resident, read by 1..N threads (N = the logical cores, or --threads) with NEON loads, 16 in flight per
 * iteration over 8 independent accumulators. Two modes per thread count:
 *   seq      each thread streams its own contiguous slice of the region, again and again (dense weights);
 *   chunked  each thread reads random chunk-aligned chunks of the region, a chunk at a time front to back (expert
 *            reads out of DRAM: the default chunk, 1,441,792 B = 88 pages of 16 KiB, is a 1.44 MB expert).
 * Each cell is the best of R runs of S seconds. Prints a table, then greppable lines:
 *   MEMBW mode=seq threads=4 gbps=93.1
 *   MEMBW_BEST mode=chunked gbps=88.0 threads=8
 *   MEMBW_CEILING gbps=94.7 mode=seq threads=7
 * The ceiling is the best cell over both modes: what the cores can read at most, not a model of the 120 GB/s the
 * DRAM would give on paper. Other load on the Mac lowers it; run it on a quiet machine. Threads run at
 * QOS_CLASS_USER_INTERACTIVE, as the runtime's pool does.
 */
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

enum { MAX_THREADS = 64, MAX_MIB = 1024, PAGE = 16384 };

static uint8_t *region;
static size_t region_bytes, chunk_bytes = 88 * PAGE;
static double seconds = 1.0;
static int reps = 3;
static mach_timebase_info_data_t timebase;

static double now_s(void)
{
    return (double)mach_absolute_time() * timebase.numer / timebase.denom / 1e9;
}

static void die(const char *message)
{
    fprintf(stderr, "membw: %s\n", message);
    exit(1);
}

/* Reads [p, p + n) front to back, n a multiple of 256: 16 independent 16-byte loads per iteration. */
static uint64_t read_span(const uint8_t *p, size_t n)
{
    uint64x2_t a[8] = {0};
    for (const uint8_t *end = p + n; p < end; p += 256)
        for (int i = 0; i < 8; ++i)
            a[i] = veorq_u64(a[i], veorq_u64(vld1q_u64((const uint64_t *)p + 4 * i), vld1q_u64((const uint64_t *)p + 4 * i + 2)));
    uint64x2_t s = a[0];
    for (int i = 1; i < 8; ++i) s = veorq_u64(s, a[i]);
    return vgetq_lane_u64(s, 0) ^ vgetq_lane_u64(s, 1);
}

struct worker {
    pthread_t thread;
    int index, threads;
    bool chunked;
    uint64_t bytes, sink, seed;
    double elapsed;
};
static _Atomic int ready, go, stop;

static uint64_t next_random(uint64_t *x)
{
    *x ^= *x << 13, *x ^= *x >> 7, *x ^= *x << 17;
    return *x;
}

static void *run(void *arg)
{
    struct worker *w = arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t slice = region_bytes / w->threads / 256 * 256, chunks = region_bytes / chunk_bytes;
    const uint8_t *mine = region + (size_t)w->index * slice;
    uint64_t sink = 0, bytes = 0, rng = w->seed;
    atomic_fetch_add(&ready, 1);
    while (!atomic_load_explicit(&go, memory_order_acquire)) __asm__ volatile("yield");
    const double start = now_s();
    if (w->chunked) {
        while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
            sink ^= read_span(region + next_random(&rng) % chunks * chunk_bytes, chunk_bytes);
            bytes += chunk_bytes;
        }
    } else {
        const size_t step = 1 << 20;  // the stop flag is looked at once per MiB
        while (!atomic_load_explicit(&stop, memory_order_relaxed))
            for (size_t at = 0; at + step <= slice && !atomic_load_explicit(&stop, memory_order_relaxed); at += step)
                sink ^= read_span(mine + at, step), bytes += step;
    }
    w->elapsed = now_s() - start, w->bytes = bytes, w->sink = sink;
    return NULL;
}

/* GB/s (1e9 bytes) of `threads` threads in one mode over `seconds`. */
static double measure(int threads, bool chunked, uint64_t *sink)
{
    struct worker w[MAX_THREADS] = {0};
    atomic_store(&ready, 0), atomic_store(&go, 0), atomic_store(&stop, 0);
    for (int i = 0; i < threads; ++i) {
        w[i] = (struct worker){.index = i, .threads = threads, .chunked = chunked, .seed = 0x9E3779B97F4A7C15ull * (i + 1)};
        if (pthread_create(&w[i].thread, NULL, run, &w[i])) die("cannot start a thread");
    }
    while (atomic_load(&ready) < threads) usleep(100);
    atomic_store_explicit(&go, 1, memory_order_release);
    usleep((useconds_t)(seconds * 1e6));
    atomic_store(&stop, 1);
    uint64_t bytes = 0;
    double longest = 0;
    for (int i = 0; i < threads; ++i) {
        pthread_join(w[i].thread, NULL);
        bytes += w[i].bytes, *sink ^= w[i].sink;
        if (w[i].elapsed > longest) longest = w[i].elapsed;
    }
    return longest > 0 ? (double)bytes / longest / 1e9 : 0;
}

static int cpu_count(void)
{
    int n = 0;
    size_t size = sizeof(n);
    if (sysctlbyname("hw.logicalcpu_max", &n, &size, NULL, 0) || n < 1) n = 1;
    return n < MAX_THREADS ? n : MAX_THREADS;
}

int main(int argc, char **argv)
{
    size_t mib = MAX_MIB;
    int max_threads = cpu_count();
    for (int i = 1; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) die("usage: membw [--mb N] [--seconds S] [--reps R] [--threads N] [--chunk-bytes B]");
        if (!strcmp(a, "--mb")) mib = (size_t)atol(v);
        else if (!strcmp(a, "--seconds")) seconds = atof(v);
        else if (!strcmp(a, "--reps")) reps = atoi(v);
        else if (!strcmp(a, "--threads")) max_threads = atoi(v);
        else if (!strcmp(a, "--chunk-bytes")) chunk_bytes = (size_t)atol(v) / 256 * 256;
        else die("usage: membw [--mb N] [--seconds S] [--reps R] [--threads N] [--chunk-bytes B]");
    }
    if (mib < 1 || mib > MAX_MIB) die("--mb must be 1..1024");
    if (max_threads < 1 || max_threads > MAX_THREADS || reps < 1 || seconds <= 0 || chunk_bytes < 256) die("invalid option");
    region_bytes = mib << 20;
    if (chunk_bytes > region_bytes) chunk_bytes = region_bytes / 256 * 256;
    mach_timebase_info(&timebase);
    region = mmap(NULL, region_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (region == MAP_FAILED) die("cannot map the region");
    /* Non-zero, incompressible data: untouched or zero pages would read as a shared page or compress. */
    uint64_t fill = 88172645463325252ull;
    for (size_t i = 0; i < region_bytes / 8; ++i) ((uint64_t *)region)[i] = next_random(&fill);
    printf("membw: %zu MiB region, chunk %zu B, up to %d threads, %.2f s x %d reps per cell (best of the reps)\n", mib,
           chunk_bytes, max_threads, seconds, reps);
    printf("%8s %12s %12s\n", "threads", "seq GB/s", "chunked GB/s");
    double ceiling = 0, best[2] = {0, 0};
    int ceiling_threads = 0, best_threads[2] = {0, 0};
    uint64_t sink = 0;
    double cells[MAX_THREADS + 1][2];
    for (int t = 1; t <= max_threads; ++t) {
        double *cell = cells[t];
        for (int mode = 0; mode < 2; ++mode) {
            cell[mode] = 0;
            for (int r = 0; r < reps; ++r) {
                const double g = measure(t, mode == 1, &sink);
                if (g > cell[mode]) cell[mode] = g;
            }
            if (cell[mode] > best[mode]) best[mode] = cell[mode], best_threads[mode] = t;
            if (cell[mode] > ceiling) ceiling = cell[mode], ceiling_threads = t;
        }
        printf("%8d %12.1f %12.1f\n", t, cell[0], cell[1]);
        fflush(stdout);
    }
    for (int t = 1; t <= max_threads; ++t)
        for (int mode = 0; mode < 2; ++mode) printf("MEMBW mode=%s threads=%d gbps=%.2f\n", mode ? "chunked" : "seq", t, cells[t][mode]);
    for (int mode = 0; mode < 2; ++mode)
        printf("MEMBW_BEST mode=%s gbps=%.2f threads=%d\n", mode ? "chunked" : "seq", best[mode], best_threads[mode]);
    printf("MEMBW_CEILING gbps=%.2f mode=%s threads=%d\n", ceiling, best[1] > best[0] ? "chunked" : "seq", ceiling_threads);
    printf("ceiling: %.1f GB/s (%s, %d threads); sink %llx\n", ceiling, best[1] > best[0] ? "chunked" : "seq", ceiling_threads,
           (unsigned long long)sink);
    munmap(region, region_bytes);
    return 0;
}
