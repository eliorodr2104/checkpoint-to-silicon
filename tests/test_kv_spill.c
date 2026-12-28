// Dirty eviction, bounded paging and byte identity of the production page store.
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../runtime/tech/kv_spill.h"

enum { PAGE_BYTES = 2 * 16384, PAGES = 4, STATES = 2, LONG_HISTORY_PAGES = 65536 };
static unsigned char expected[STATES][PAGES][PAGE_BYTES];

static void fill(unsigned epoch)
{
    uint32_t state = 0x7f4a7c15u ^ epoch;
    for (unsigned s = 0; s < STATES; ++s)
        for (unsigned page = 0; page < PAGES; ++page)
            for (unsigned col = 0; col < PAGE_BYTES; ++col) {
                state = state * 1664525u + 1013904223u;
                expected[s][page][col] = state >> 24;
            }
}

static void write_page(struct kv_spill *s, unsigned layer, unsigned page)
{
    struct kv_spill_lease lease;
    assert(kv_spill_write_acquire(s, layer, page, &lease));
    memcpy(lease.data, expected[layer][page], PAGE_BYTES);
    kv_spill_release(s, &lease);
}

static void write_layer(struct kv_spill *s, unsigned layer)
{
    for (unsigned page = 0; page < PAGES; ++page) write_page(s, layer, page);
}

static void read_page(struct kv_spill *s, unsigned layer, unsigned page)
{
    struct kv_spill_lease lease;
    assert(kv_spill_acquire(s, layer, page, &lease));
    assert(!memcmp(lease.data, expected[layer][page], PAGE_BYTES));
    kv_spill_release(s, &lease);
}

static void no_backing_name(const char *dir)
{
    DIR *d = opendir(dir);
    assert(d);
    for (struct dirent *e; (e = readdir(d));)
        assert(!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."));
    assert(!closedir(d));
}

static void check_default(const char *dir)
{
    struct kv_spill s = {0};
    struct rusage before, after;
    assert(KV_SPILL_DEFAULT_HOT == ((size_t)1 << 30));
    const size_t initial_bytes = kv_spill_open_bytes(STATES, LONG_HISTORY_PAGES, PAGE_BYTES, KV_SPILL_DEFAULT_HOT);
    assert(initial_bytes && initial_bytes < (size_t)(32 << 20));
    assert(!getrusage(RUSAGE_SELF, &before));
    assert(kv_spill_open(&s, dir, STATES, LONG_HISTORY_PAGES, PAGE_BYTES, KV_SPILL_DEFAULT_HOT));
    assert(kv_spill_memory_bytes(&s) == initial_bytes);
    fill(1);
    write_layer(&s, 0);
    write_page(&s, 1, 0);
    read_page(&s, 0, 0);
    read_page(&s, 0, 3);
    read_page(&s, 1, 0);
    assert(!getrusage(RUSAGE_SELF, &after));
    assert(kv_spill_hot_bytes(&s) == 5 * PAGE_BYTES);
    assert(kv_spill_memory_bytes(&s) >= 5 * PAGE_BYTES && kv_spill_memory_bytes(&s) < (size_t)(32 << 20));
    assert(s.fd == -1 && s.stats.write_ops == 0 && s.stats.read_ops == 0);
    assert(s.stats.write_bytes == 0 && s.stats.read_bytes == 0 && s.stats.evictions == 0);
    assert(after.ru_maxrss - before.ru_maxrss < (long)(32 << 20));
    no_backing_name(dir);
    kv_spill_close(&s);
}

static void check_small(const char *dir)
{
    struct kv_spill s = {0};
    assert(kv_spill_open(&s, dir, STATES, PAGES, PAGE_BYTES, 2 * PAGE_BYTES));
    const size_t initial = kv_spill_memory_bytes(&s);
    assert(!kv_spill_append_growth(&s, 0));
    assert(kv_spill_append_growth(&s, 2) == 2 * PAGE_BYTES);
    assert(kv_spill_append_growth(&s, 3) == 3 * PAGE_BYTES);
    fill(2);
    write_layer(&s, 0);
    write_layer(&s, 1);
    assert(kv_spill_memory_bytes(&s) == initial + 3 * PAGE_BYTES && !kv_spill_append_growth(&s, 4));
    struct kv_spill_lease held;
    assert(kv_spill_acquire(&s, 0, 0, &held));
    read_page(&s, 1, 1);
    read_page(&s, 0, 3);
    assert(!memcmp(held.data, expected[0][0], PAGE_BYTES));
    errno = 0;
    assert(!kv_spill_keep(&s, 1) && errno == EBUSY);
    assert(!kv_spill_reset(&s) && errno == EBUSY);
    kv_spill_release(&s, &held);
    read_page(&s, 1, 3);
    assert(kv_spill_hot_bytes(&s) <= 2 * PAGE_BYTES);
    assert(s.stats.evictions && s.stats.write_ops && s.stats.write_bytes >= PAGE_BYTES);
    assert(s.stats.misses && s.stats.read_ops && s.stats.read_bytes >= PAGE_BYTES);
    struct stat status;
    const int fd = s.fd;
    assert(fd >= 0 && !fstat(fd, &status) && status.st_size > 0);
    no_backing_name(dir);
    assert(!kv_spill_keep(&s, PAGES+1) && errno == EINVAL);
    assert(kv_spill_keep(&s, 2));
    assert(!s.stats.read_ops && !s.stats.write_ops);
    for (unsigned i = 0; i < STATES; ++i) {
        assert(!kv_spill_acquire(&s, i, 2, &held) && errno == EINVAL);
        read_page(&s, i, 1);
        expected[i][2][0] ^= 1;
        write_page(&s, i, 2);
        read_page(&s, i, 2);
        read_page(&s, i, 0);
    }
    assert(kv_spill_reset(&s));
    assert(s.fd == -1 && kv_spill_hot_bytes(&s) == 0);
    assert(s.stats.read_bytes == 0 && s.stats.write_bytes == 0);
    errno = 0;
    assert(fcntl(fd, F_GETFD) < 0 && errno == EBADF);
    fill(3);
    write_layer(&s, 0);
    write_layer(&s, 1);
    read_page(&s, 0, 0);
    read_page(&s, 1, 3);
    kv_spill_close(&s);
    no_backing_name(dir);
}

static void check_failures(const char *dir)
{
    struct kv_spill s = {0};
    struct kv_spill_lease lease;
    assert(kv_spill_open(&s, dir, STATES, PAGES, PAGE_BYTES, 2 * PAGE_BYTES));
    fill(4);
    write_page(&s, 0, 0);
    write_page(&s, 0, 1);
    int blocking[2];
    assert(!pipe(blocking));
    s.fd = blocking[1];  // ESPIPE on the first private dirty eviction.
    assert(!kv_spill_write_acquire(&s, 1, 0, &lease) && errno == ESPIPE);
    assert(s.ends[1] == 0 && !s.spilled && !s.stats.evictions);
    assert(kv_spill_hot_page(&s, 0, 0, &lease));
    assert(!memcmp(lease.data, expected[0][0], PAGE_BYTES));
    kv_spill_release(&s, &lease);
    assert(!close(blocking[0]) && !close(blocking[1]));
    s.fd = -1;
    write_page(&s, 1, 0);
    read_page(&s, 0, 0);  // the failed dirty write was retryable
    write_page(&s, 0, 2);
    write_page(&s, 0, 3);
    assert(s.fd >= 0 && s.stats.write_ops && !ftruncate(s.fd, 0));
    assert(!kv_spill_acquire(&s, 0, 0, &lease));
    kv_spill_close(&s);
    no_backing_name(dir);
}

// The scans of a decoder: SCAN_STATES states in a cycle, records a little short of whole disk pages.
enum { SCAN_STATES = 4, SCAN_PAGES = 24, SCAN_BYTES = 8000, SCAN_WORDS = SCAN_BYTES / 4, SCAN_STRIDE = 8192 };
static unsigned version[SCAN_STATES][SCAN_PAGES];

static uint32_t scan_word(unsigned state, unsigned page, unsigned i)
{
    return (state * SCAN_PAGES + page + 1) * 2654435761u ^ version[state][page] * 40503u ^ i * 1664525u;
}

static void scan_write(struct kv_spill *s, unsigned state, unsigned page)
{
    struct kv_spill_lease lease;
    ++version[state][page];
    assert(kv_spill_write_acquire(s, state, page, &lease));
    for (unsigned i = 0; i < SCAN_WORDS; ++i) ((uint32_t *)lease.data)[i] = scan_word(state, page, i);
    kv_spill_release(s, &lease);
}

static void scan_check(const void *data, unsigned state, unsigned page)
{
    for (unsigned i = 0; i < SCAN_WORDS; ++i) assert(((const uint32_t *)data)[i] == scan_word(state, page, i));
}

static struct scan { struct kv_spill *s; unsigned state, first, last; } scan;
static void *scan_reader(void *arg)
{
    const unsigned stripe = (unsigned)(uintptr_t)arg;
    for (unsigned page = scan.first + stripe; page < scan.last; page += 6) {
        struct kv_spill_lease lease;
        assert(kv_spill_hot_page(scan.s, scan.state, page, &lease) && !lease.slot);
        scan_check(lease.data, scan.state, page);
    }
    return NULL;
}

// What attention_scan does with a state: waves of at most `wave` pages, the next one read behind six lock-free readers.
static void scan_visit(struct kv_spill *s, unsigned state, unsigned pages, unsigned wave)
{
    for (unsigned first = 0; first < pages; first += wave) {
        const unsigned last = first + wave < pages ? first + wave : pages;
        assert(kv_spill_gather(s, state, first, last));
        if (last < pages) kv_spill_ahead(s, state, last, last + wave, first);
        scan = (struct scan){s, state, first, last};
        pthread_t reader[6];
        for (unsigned i = 0; i < 6; ++i) assert(!pthread_create(&reader[i], NULL, scan_reader, (void *)(uintptr_t)i));
        for (unsigned i = 0; i < 6; ++i) assert(!pthread_join(reader[i], NULL));
        struct kv_spill_lease lease;
        assert(last == pages || !s->spilled || !kv_spill_hot_page(s, state, last, &lease));  // never outside the range
    }
    kv_spill_ahead(s, (state + 1) % SCAN_STATES, 0, wave, 0);
}

static void check_scan(const char *dir)
{
    enum { SLOTS = 40, STEPS = 40 };
    struct kv_spill s = {0};
    for (unsigned mode = 0; mode < 3; ++mode) {  // a state fits; waves of half the arena; no reader threads
        const unsigned slots = mode == 1 ? 10 : SLOTS, wave = mode == 1 ? slots / 2 : SCAN_PAGES;
        assert(kv_spill_open(&s, dir, SCAN_STATES, SCAN_PAGES, SCAN_BYTES, slots * SCAN_STRIDE));
        assert(s.slots == slots && s.stride == SCAN_STRIDE);
        const size_t bound = kv_spill_memory_bytes(&s) + slots * SCAN_STRIDE + s.page_size;
        if (mode == 2) s.threads = KV_SPILL_THREADS;  // as if pthread_create had failed: the callers read by themselves
        unsigned pages = SCAN_PAGES - 4;
        for (unsigned state = 0; state < SCAN_STATES; ++state)
            for (unsigned page = 0; page < pages; ++page) scan_write(&s, state, page);
        uint64_t reads = 0;
        for (unsigned step = 0; step < STEPS; ++step) {
            // Every state's open page is written again before its scan; now and then a new one follows.
            const bool append = step % 10 == 9;
            for (unsigned state = 0; state < SCAN_STATES; ++state) {
                scan_write(&s, state, pages - 1);
                if (append) scan_write(&s, state, pages);
                scan_visit(&s, state, pages + append, wave);
            }
            pages += append;
            if (step == STEPS / 2) reads = kv_spill_snapshot(&s).read_ops;
            assert(kv_spill_memory_bytes(&s) <= bound);
        }
        const struct kv_spill_stats stats = kv_spill_snapshot(&s);
        const uint64_t cycle = SCAN_STATES * SCAN_PAGES, read = (stats.read_ops - reads) / (STEPS - STEPS / 2 - 1);
        // LRU reads every page of every cycle. What a cycle needs last stays: only the arena's lack is read,
        // (cycle - slots) / (states - 1) records per visit.
        if (mode != 1) assert(read < cycle * 7 / 8);
        assert(stats.read_bytes == stats.read_ops * SCAN_BYTES && stats.evictions >= stats.write_ops && stats.write_ops);
        for (unsigned state = 0; state < SCAN_STATES; ++state)  // leases after scans, in any order
            for (unsigned page = pages; page--;) {
                struct kv_spill_lease lease;
                assert(kv_spill_acquire(&s, state, page, &lease));
                scan_check(lease.data, state, page);
                kv_spill_release(&s, &lease);
            }
        if (mode == 2) s.threads = 0;
        kv_spill_close(&s);
        printf("KV spill: scans of %u records over %u slots%s read %llu a cycle, exact\n", (unsigned)cycle, slots,
               mode == 2 ? " without reader threads" : "", (unsigned long long)read);
    }
    no_backing_name(dir);
}

// A rewind, a new session or the end while records are still on their way.
static void check_in_flight(const char *dir)
{
    enum { SLOTS = 30 };
    struct kv_spill s = {0};
    for (unsigned round = 0; round < 60; ++round) {
        if (!s.arena) assert(kv_spill_open(&s, dir, SCAN_STATES, SCAN_PAGES, SCAN_BYTES, SLOTS * SCAN_STRIDE));
        for (unsigned state = 0; state < SCAN_STATES; ++state)
            for (unsigned page = 0; page < SCAN_PAGES; ++page) scan_write(&s, state, page);
        scan_visit(&s, round % SCAN_STATES, SCAN_PAGES, SCAN_PAGES);
        assert(s.spilled);
        if (round % 3 == 0) {
            const unsigned keep = 1 + round % (SCAN_PAGES - 1);
            assert(kv_spill_keep(&s, keep) && !s.ahead && !s.stats.read_ops);
            for (unsigned state = 0; state < SCAN_STATES; ++state) {
                struct kv_spill_lease lease;
                assert(!kv_spill_hot_page(&s, state, 0, &lease));
                assert(!kv_spill_acquire(&s, state, keep, &lease) && errno == EINVAL);
                scan_visit(&s, state, keep, SCAN_PAGES);  // the prefix, whether it was in RAM or not
            }
            for (unsigned state = 0; state < SCAN_STATES; ++state) {  // another suffix over the dropped one
                for (unsigned page = keep; page < SCAN_PAGES; ++page) scan_write(&s, state, page);
                scan_visit(&s, state, SCAN_PAGES, SCAN_PAGES);
            }
        }
        if (round % 3 == 2) kv_spill_close(&s);
        else assert(kv_spill_reset(&s) && s.fd < 0 && !s.ahead && !kv_spill_hot_bytes(&s) && !s.stats.read_ops);
    }
    assert(!s.arena);
    no_backing_name(dir);
}

static void check_scan_failures(const char *dir)
{
    enum { SLOTS = 30 };
    struct kv_spill s = {0};
    assert(kv_spill_open(&s, dir, SCAN_STATES, SCAN_PAGES, SCAN_BYTES, SLOTS * SCAN_STRIDE));
    for (unsigned state = 0; state < SCAN_STATES; ++state)
        for (unsigned page = 0; page < SCAN_PAGES; ++page) scan_write(&s, state, page);
    assert(!kv_spill_gather(&s, 0, 0, SCAN_PAGES + 1) && errno == EINVAL);
    assert(!kv_spill_gather(&s, 0, 3, 3) && errno == EINVAL);
    assert(!kv_spill_gather(&s, SCAN_STATES, 0, 1) && errno == EINVAL);
    struct kv_spill_lease lease;
    assert(kv_spill_acquire(&s, 0, 0, &lease));
    assert(!kv_spill_gather(&s, 0, 0, 1) && errno == EBUSY);
    kv_spill_release(&s, &lease);
    scan_visit(&s, 0, SCAN_PAGES, SCAN_PAGES);
    pthread_mutex_lock(&s.lock);
    while (s.ahead) pthread_cond_wait(&s.available, &s.lock);
    const uint64_t misses = s.stats.misses;
    pthread_mutex_unlock(&s.lock);
    assert(kv_spill_gather(&s, 1, 0, SCAN_PAGES) && s.stats.misses == misses);
    // The file loses its records: a read behind the caller's back fails at the next gather, and nothing dirty is lost.
    scan_write(&s, 1, SCAN_PAGES - 1);
    const int fd = s.fd;
    const int empty = open(dir, O_RDONLY | O_CLOEXEC);
    assert(empty >= 0);
    s.fd = empty;
    kv_spill_ahead(&s, 2, 0, SCAN_PAGES, 0);
    assert(!kv_spill_gather(&s, 2, 0, SCAN_PAGES) && errno == EIO);
    pthread_mutex_lock(&s.lock);
    kv_spill_settle(&s);
    pthread_mutex_unlock(&s.lock);
    s.fd = fd;
    assert(!close(empty));
    for (unsigned state = 0; state < SCAN_STATES; ++state) scan_visit(&s, state, SCAN_PAGES, SCAN_PAGES);
    kv_spill_close(&s);
    no_backing_name(dir);
}

// Leases of any page while a writer renews open pages and reads run ahead: the sparse masks beside a scan's threads.
static struct kv_spill mixed;
static atomic_bool mixed_stop;
static _Atomic unsigned mixed_reads;
static void *mixed_reader(void *arg)
{
    uint32_t seed = (uint32_t)(uintptr_t)arg + 1;
    while (!mixed_stop) {
        seed = seed * 1664525u + 1013904223u;
        const unsigned state = seed >> 24 & 3, page = (seed >> 8) % (SCAN_PAGES - 1);
        struct kv_spill_lease lease;
        assert(kv_spill_acquire(&mixed, state, page, &lease));
        scan_check(lease.data, state, page);
        kv_spill_release(&mixed, &lease);
        ++mixed_reads;
    }
    return NULL;
}

static void check_mixed(const char *dir)
{
    assert(kv_spill_open(&mixed, dir, SCAN_STATES, SCAN_PAGES, SCAN_BYTES, 20 * SCAN_STRIDE));
    for (unsigned state = 0; state < SCAN_STATES; ++state)
        for (unsigned page = 0; page < SCAN_PAGES; ++page) scan_write(&mixed, state, page);
    mixed.scanning = true;
    pthread_t reader[6];
    for (unsigned i = 0; i < 6; ++i) assert(!pthread_create(&reader[i], NULL, mixed_reader, (void *)(uintptr_t)i));
    for (unsigned i = 0; i < 2000; ++i) {
        kv_spill_ahead(&mixed, i % SCAN_STATES, i % 7, i % 7 + 12, 0);
        scan_write(&mixed, (i + 1) % SCAN_STATES, SCAN_PAGES - 1);
    }
    mixed_stop = true;
    for (unsigned i = 0; i < 6; ++i) assert(!pthread_join(reader[i], NULL));
    for (unsigned state = 0; state < SCAN_STATES; ++state)
        for (unsigned first = 0; first < SCAN_PAGES; first += 12) {
            assert(kv_spill_gather(&mixed, state, first, first + 12));
            struct kv_spill_lease lease;
            for (unsigned page = first; page < first + 12; ++page)
                assert(kv_spill_hot_page(&mixed, state, page, &lease)), scan_check(lease.data, state, page);
        }
    kv_spill_close(&mixed);
    no_backing_name(dir);
    printf("KV spill: 6 readers (%u leases), a writer and reads ahead, records exact\n", mixed_reads);
}

// Padding to disk pages is for large records: small ones would lose the budget to it.
static void check_stride(void)
{
    struct kv_spill s;
    static const size_t sizes[][2] = {{100, 100}, {4096, 4096}, {5000, 5000}, {61000, 61440}, {134144, 135168}};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i)
        assert(kv_spill_layout(&s, 1, 8, sizes[i][0], 8 * sizes[i][1]) && s.stride == sizes[i][1] && s.slots == 8);
    assert(kv_spill_layout(&s, 1, 8, 134144, 134144) && s.stride == 134144 && s.slots == 1);  // a budget of one record
    assert(!kv_spill_layout(&s, 1, 8, 134144, 134143) && errno == EINVAL);
    assert(!kv_spill_layout(&s, 1, 8, SIZE_MAX - 5, SIZE_MAX) && errno == EOVERFLOW);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    char directory[4096];
    const int n = snprintf(directory, sizeof(directory), "%s/kv-spill-XXXXXX", argv[1]);
    assert(n > 0 && n < (int)sizeof(directory));
    assert(mkdtemp(directory));
    check_stride();
    check_default(directory);
    check_small(directory);
    check_failures(directory);
    check_scan(directory);
    check_in_flight(directory);
    check_scan_failures(directory);
    check_mixed(directory);
    assert(!rmdir(directory));
    puts("KV spill: default resident bound, dirty eviction/readback, restart and read/write failure");
}
