// Dirty eviction, bounded paging and byte identity of the production page store.
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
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

int main(int argc, char **argv)
{
    assert(argc == 2);
    char directory[4096];
    const int n = snprintf(directory, sizeof(directory), "%s/kv-spill-XXXXXX", argv[1]);
    assert(n > 0 && n < (int)sizeof(directory));
    assert(mkdtemp(directory));
    check_default(directory);
    check_small(directory);
    check_failures(directory);
    assert(!rmdir(directory));
    puts("KV spill: default resident bound, dirty eviction/readback, restart and read/write failure");
}
