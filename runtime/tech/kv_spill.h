// Explicit storage for the existing compact KV group records. The private payload is capped by the hot arena (the charge
// keeps one staging record more as a reserve; records move directly between the file and their slots). The decoder owns
// the separate FP16 key ring.
// Backing files are never mapped. F_NOCACHE asks Darwin to avoid retaining their data in the shared file cache. Records
// start at multiples of KV_SPILL_ALIGN in the file and in RAM where that costs at most a 16th of them, so that a transfer
// goes straight between the two instead of through a bounce buffer.
//
// Two ways to read. A lease loads one record on demand and evicts the least recently used one (sparse masks, random
// access). A scan visits every record of a state, the states in a cycle: kv_spill_gather brings a range into RAM for
// lock-free reads, kv_spill_ahead starts reading the next range on the store's own threads, and both evict what the
// cycle needs last, which is what it has just read. LRU evicts what it needs next, so over a cycle larger than the arena
// it never hits.
#pragma once

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define KV_SPILL_DEFAULT_HOT ((size_t)1 << 30)
#define KV_SPILL_ALIGN 4096
enum { KV_SPILL_RUN = 8, KV_SPILL_THREADS = 3 };  // records in one read, threads reading ahead

struct kv_spill_stats {
    uint64_t read_ops, read_bytes, write_ops, write_bytes, hot_hits, misses;
    uint64_t read_ticks, write_ticks, evictions;  // ticks in monotonic nanoseconds, summed over the threads
    uint64_t wait_ticks;  // the scan's caller blocked in kv_spill_gather
};

struct kv_spill_lease {
    void *data;
    unsigned slot;  // zero: borrowed during the hot-only read phase, with no pin
};

struct kv_spill_slot {
    size_t page, target;  // target: the page a queued slot is to hold; until then it is indexed for both
    unsigned newer, older, pins, queued;  // queued: the slot after this one in the read queue
    bool dirty, writing, busy;  // busy: a thread moves its record to or from the file without the lock; others wait
};
#define KV_SPILL_NO_PAGE SIZE_MAX  // a slot whose load failed

struct kv_spill {
    int fd;  // backing file is opened on the first write to cold storage and immediately unlinked
    char directory[PATH_MAX];
    unsigned states, pages_per_state, slots, occupied, newest, oldest, leases, moving;  // moving: busy slots
    size_t record_bytes, stride, page_size, map_pages, metadata, arena_bytes, staging_offset;
    unsigned char *arena;
    unsigned *ends, *index; // last committed token per state, and page -> hot slot
    struct kv_spill_slot *hot; // slots 1..slots; zero is absent
    bool staging_live, spilled;  // staging_live: the staging record is charged (a reserve: records move in their slots)
    bool scanning;  // a scan has run since the reset: evictions follow the cycle
    unsigned scan_state, scan_first, scan_last;  // the gathered range
    unsigned queue, queue_last, ahead;  // slots to read, first and last, and how many are queued or being read
    unsigned threads;
    int error;  // of a queued read, reported by the next gather
    bool stop;
    pthread_t thread[KV_SPILL_THREADS];
    pthread_mutex_t lock;
    pthread_cond_t available, work;
    struct kv_spill_stats stats;
};

static inline bool kv_spill_error(int code)
{
    errno = code;
    return false;
}

static inline size_t kv_spill_round(const struct kv_spill *s, size_t n)
{
    return (n + s->page_size - 1) & ~(s->page_size - 1);
}

static inline size_t kv_spill_hot_bytes(const struct kv_spill *s)
{
    return (size_t)s->occupied * s->stride;
}

static inline size_t kv_spill_memory_bytes(const struct kv_spill *s)
{
    return s->metadata + kv_spill_round(s, kv_spill_hot_bytes(s))
           + (s->staging_live ? kv_spill_round(s, s->stride) : 0);
}

// Bound the charge for new records across all states, before any write can open the staging page.
static inline size_t kv_spill_append_growth(const struct kv_spill *s, size_t records)
{
    if (!s->arena) return errno = EINVAL, SIZE_MAX;
    const unsigned available = s->slots - s->occupied;
    const size_t added = records < available ? records : available;
    return kv_spill_round(s, (s->occupied + added) * s->stride) - kv_spill_round(s, kv_spill_hot_bytes(s))
           + (records > available && !s->staging_live ? kv_spill_round(s, s->stride) : 0);
}

// A single controller checks growth before opening a writable lease between attention passes.
static inline size_t kv_spill_write_growth(const struct kv_spill *s, unsigned state, unsigned page)
{
    if (!s->arena || state >= s->states || page >= s->pages_per_state || page > s->ends[state])
        return errno = EINVAL, SIZE_MAX;
    return kv_spill_append_growth(s, page == s->ends[state]);
}

static inline void *kv_spill_arena(size_t reserve)
{
    return mmap(NULL, reserve, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
}

static inline bool kv_spill_layout(struct kv_spill *s, unsigned states, unsigned pages_per_state,
                                   size_t record_bytes, size_t hot_bytes)
{
    *s = (struct kv_spill){.fd = -1};
    const long page = sysconf(_SC_PAGESIZE);
    const size_t pad = -record_bytes & (KV_SPILL_ALIGN - 1);
    const bool aligned = pad <= record_bytes / 16 && record_bytes <= SIZE_MAX - pad && record_bytes + pad <= hot_bytes;
    const size_t stride = record_bytes + (aligned ? pad : 0);
    if (!states || !pages_per_state || !record_bytes || page <= 0 || (page & (page - 1)) || hot_bytes < stride)
        return kv_spill_error(EINVAL);
    if (pages_per_state > SIZE_MAX / states) return kv_spill_error(EOVERFLOW);
    const size_t total = (size_t)pages_per_state * states;
    const size_t limit = hot_bytes / stride < total ? hot_bytes / stride : total;
    // The full bounded arena is virtual until the append controller writes a slot.
    if (total > INT64_MAX / stride || total > (SIZE_MAX - (size_t)page) / sizeof(*s->index) ||
        limit >= UINT_MAX || limit + 1 > SIZE_MAX / sizeof(*s->hot))
        return kv_spill_error(EOVERFLOW);
    s->page_size = (size_t)page;
    s->staging_offset = kv_spill_round(s, limit * stride);
    const size_t staging = kv_spill_round(s, stride);
    const size_t index = kv_spill_round(s, total * sizeof(*s->index));
    const size_t slots = kv_spill_round(s, (limit + 1) * sizeof(*s->hot));
    const size_t ledger = kv_spill_round(s, (size_t)states * sizeof(*s->ends));
    if (__builtin_add_overflow(s->staging_offset, staging, &s->arena_bytes) ||
        __builtin_add_overflow(index, slots, &s->metadata) ||
        __builtin_add_overflow(s->metadata, ledger, &s->metadata) || s->metadata > SIZE_MAX - s->arena_bytes)
        return kv_spill_error(EOVERFLOW);
    s->record_bytes = record_bytes, s->stride = stride, s->map_pages = total;
    s->states = states, s->pages_per_state = pages_per_state, s->slots = (unsigned)limit;
    return true;
}

static inline size_t kv_spill_open_bytes(unsigned states, unsigned pages_per_state, size_t record_bytes, size_t hot_bytes)
{
    struct kv_spill layout;
    return kv_spill_layout(&layout, states, pages_per_state, record_bytes, hot_bytes) ? layout.metadata : SIZE_MAX;
}

static inline bool kv_spill_open(struct kv_spill *s, const char *dir, unsigned states, unsigned pages_per_state,
                                 size_t record_bytes, size_t hot_bytes)
{
    if (!kv_spill_layout(s, states, pages_per_state, record_bytes, hot_bytes)) return false;
    if (!dir || !*dir) dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = "/tmp";
    if (strlen(dir) >= sizeof(s->directory)) return kv_spill_error(ENAMETOOLONG);
    strcpy(s->directory, dir);
    int error = ENOMEM;
    s->index = calloc(s->map_pages, sizeof(*s->index));
    s->hot = calloc((size_t)s->slots + 1, sizeof(*s->hot));
    s->ends = calloc(s->states, sizeof(*s->ends));
    if (!s->index || !s->hot || !s->ends) goto fail;
    s->arena = kv_spill_arena(s->arena_bytes);
    if (s->arena == MAP_FAILED) {
        s->arena = NULL;
        error = errno;
        goto fail;
    }
    error = pthread_mutex_init(&s->lock, NULL);
    if (error) goto fail;
    error = pthread_cond_init(&s->available, NULL);
    if (!error) {
        error = pthread_cond_init(&s->work, NULL);
        if (!error) return true;
        pthread_cond_destroy(&s->available);
    }
    pthread_mutex_destroy(&s->lock);
fail:
    if (s->arena) munmap(s->arena, s->arena_bytes);
    free(s->index), free(s->hot), free(s->ends);
    *s = (struct kv_spill){.fd = -1};
    return kv_spill_error(error);
}

static inline bool kv_spill_backing(struct kv_spill *s)
{
    if (s->fd >= 0) return true;
    const int dir = open(s->directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (dir < 0) return false;
    int error = EEXIST;
    for (unsigned attempt = 0; attempt < 8; ++attempt) {
        uint64_t nonce;
        arc4random_buf(&nonce, sizeof(nonce));
        char name[48];
        snprintf(name, sizeof(name), ".c2si-kv-%016" PRIx64, nonce);
        const int fd = openat(dir, name, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            error = errno;
            break;
        }
        if (unlinkat(dir, name, 0)
#ifdef F_NOCACHE
            || fcntl(fd, F_NOCACHE, 1)
#endif
        ) {
            error = errno;
            close(fd);
            break;
        }
        close(dir);
        s->fd = fd;
        return true;
    }
    close(dir);
    return kv_spill_error(error);
}

static inline uint64_t kv_spill_now(void)
{
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time)) return 0;
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (unsigned long)time.tv_nsec;
}

// `count` pieces of memory to or from consecutive bytes of an open backing file. Uses nothing of the store that changes
// while it is open, so it runs without the lock; kv_spill_count adds its time to the stats.
static inline bool kv_spill_io(int fd, struct iovec *part, int count, off_t at, bool write, uint64_t *ticks)
{
    const uint64_t start = kv_spill_now();
    while (count) {
        ssize_t n = write ? pwritev(fd, part, count, at) : preadv(fd, part, count, at);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (!n) return kv_spill_error(EIO);
        at += n;
        for (; count && (size_t)n >= part->iov_len; ++part, --count) n -= (ssize_t)part->iov_len;
        if (count) part->iov_base = (unsigned char *)part->iov_base + n, part->iov_len -= (size_t)n;
    }
    *ticks += kv_spill_now() - start;
    return true;
}

static inline void kv_spill_count(struct kv_spill *s, bool write, unsigned records, uint64_t ticks)
{
    // Logical payload bytes (record_bytes); disk I/O transfers padded stride-aligned records.
    const uint64_t bytes = (uint64_t)records * s->record_bytes;
    if (write) s->stats.write_ops += records, s->stats.write_bytes += bytes, s->stats.write_ticks += ticks;
    else s->stats.read_ops += records, s->stats.read_bytes += bytes, s->stats.read_ticks += ticks;
}

// For a store with a single user (the turn checkpoints).
static inline bool kv_spill_transfer(struct kv_spill *s, size_t page, void *tile, bool write)
{
    if (write ? !kv_spill_backing(s) : s->fd < 0) {
        if (!write) errno = EIO;
        return false;
    }
    uint64_t ticks = 0;
    struct iovec part = {tile, s->record_bytes};
    if (!kv_spill_io(s->fd, &part, 1, (off_t)(page * s->record_bytes), write, &ticks)) return false;
    kv_spill_count(s, write, 1, ticks);
    return true;
}

static inline unsigned char *kv_spill_slot_bytes(const struct kv_spill *s, unsigned slot)
{
    return s->arena + (size_t)(slot - 1) * s->stride;
}

static inline void kv_spill_remove(struct kv_spill *s, unsigned slot)
{
    struct kv_spill_slot *p = s->hot + slot;
    if (p->newer) s->hot[p->newer].older = p->older;
    else s->newest = p->older;
    if (p->older) s->hot[p->older].newer = p->newer;
    else s->oldest = p->newer;
}

static inline void kv_spill_touch(struct kv_spill *s, unsigned slot)
{
    if (s->newest) s->hot[s->newest].newer = slot;
    else s->oldest = slot;
    s->hot[slot].older = s->newest, s->hot[slot].newer = 0;
    s->newest = slot;
}

// An empty slot is the first to be reused.
static inline void kv_spill_free(struct kv_spill *s, unsigned slot)
{
    kv_spill_remove(s, slot);
    s->hot[slot] = (struct kv_spill_slot){.page = KV_SPILL_NO_PAGE};
    if (s->oldest) s->hot[s->oldest].older = slot;
    else s->newest = slot;
    s->hot[slot].newer = s->oldest;
    s->oldest = slot;
}

// Where the search for a victim stands: `step` states back in the cycle, at `page`.
struct kv_spill_cursor { unsigned step, page; };

static inline unsigned kv_spill_empty(const struct kv_spill *s)
{
    return s->oldest && s->hot[s->oldest].page == KV_SPILL_NO_PAGE && !s->hot[s->oldest].busy ? s->oldest : 0;
}

// The slot whose record a cycle over the states needs last, for a scan of `state` that has read its pages below `done`:
// those, then the other states' records, the state read last first. Every state keeps its open record, which the next
// step writes again. Pages in ascending order, so what is missing from a state is one run in the file. Zero: none.
static inline unsigned kv_spill_victim(struct kv_spill *s, unsigned state, unsigned done, struct kv_spill_cursor *at)
{
    const unsigned empty = kv_spill_empty(s);
    if (empty) return empty;
    for (; at->step < s->states; ++at->step, at->page = 0) {
        const unsigned from = (state + s->states - at->step) % s->states;
        const unsigned end = !at->step ? done : s->ends[from] ? s->ends[from] - 1 : 0;
        while (at->page < end) {
            const size_t id = (size_t)from * s->pages_per_state + at->page++;
            const unsigned slot = s->index[id];
            if (slot && s->hot[slot].page == id && !s->hot[slot].pins && !s->hot[slot].busy) return slot;
        }
    }
    return 0;
}

static inline bool kv_spill_step(struct kv_spill *s);

// Called with the lock held, and returns with it. The file is read and written without it: the victim's slot is busy and
// already indexed for the new page, so other threads use the other records, miss in parallel, and wait only for these two
// pages. A failed write leaves the victim as it was; after a failed read the victim is on disk and its slot empty.
// Waiters cannot hold another lease; the caller releases its previous record before requesting a new one.
static inline unsigned kv_spill_get(struct kv_spill *s, size_t page, bool fresh, bool writing)
{
    unsigned slot;
    for (;;) {
        slot = s->index[page];
        if (slot && !s->hot[slot].busy && !s->hot[slot].writing && (!writing || !s->hot[slot].pins)) {
            if (fresh) memset(kv_spill_slot_bytes(s, slot), 0, s->stride);
            kv_spill_remove(s, slot);
            kv_spill_touch(s, slot);
            return slot;
        }
        if (!slot) {
            if (!fresh && !s->spilled) return errno = EIO, 0;  // a cold page implies a full hot arena
            slot = kv_spill_empty(s);
            if (!slot && s->occupied < s->slots) {
                slot = ++s->occupied;
                memset(kv_spill_slot_bytes(s, slot), 0, s->stride);
                s->hot[slot] = (struct kv_spill_slot){.page = page};
                s->index[page] = slot;
                kv_spill_touch(s, slot);
                return slot;
            }
            if (!slot && s->scanning)
                slot = kv_spill_victim(s, (unsigned)(page / s->pages_per_state), 0, &(struct kv_spill_cursor){0});
            if (!slot)
                for (slot = s->oldest; slot && (s->hot[slot].pins || s->hot[slot].busy); slot = s->hot[slot].newer) {}
            if (slot) break;
        }
        if (kv_spill_step(s)) continue;  // the page may be queued, and no thread have started
        const int error = pthread_cond_wait(&s->available, &s->lock);
        if (error) return errno = error, 0;
    }

    struct kv_spill_slot *victim = &s->hot[slot];
    const size_t old = victim->page;
    const bool dirty = victim->dirty;
    unsigned char *data = kv_spill_slot_bytes(s, slot);
    if (dirty && !kv_spill_backing(s)) return 0;
    if (!fresh && s->fd < 0) return errno = EIO, 0;
    bool written = !dirty, loaded = fresh;
    if (dirty || !fresh) {
        const int fd = s->fd;
        const size_t stride = s->stride;
        uint64_t write_ticks = 0, read_ticks = 0;
        int error = 0;
        victim->busy = true, s->index[page] = slot, ++s->moving;
        kv_spill_remove(s, slot), kv_spill_touch(s, slot);  // off the end where empty slots are looked for
        pthread_mutex_unlock(&s->lock);
        // Checked before the write, which would extend a truncated file and leave the page to read as a hole of zeros.
        struct stat status;
        if (!fresh && (fstat(fd, &status) || (uint64_t)status.st_size < ((uint64_t)page + 1) * stride))
            written = false, error = EIO;
        else if (dirty) written = kv_spill_io(fd, &(struct iovec){data, stride}, 1, (off_t)(old * stride), true, &write_ticks);
        if (written && !fresh) loaded = kv_spill_io(fd, &(struct iovec){data, stride}, 1, (off_t)(page * stride), false, &read_ticks);
        if (!error && (!written || !loaded)) error = errno;
        pthread_mutex_lock(&s->lock);
        victim->busy = false, --s->moving;
        if (dirty && written) kv_spill_count(s, true, 1, write_ticks);
        if (written && !fresh && loaded) kv_spill_count(s, false, 1, read_ticks);
        pthread_cond_broadcast(&s->available);
        if (!written) return s->index[page] = 0, errno = error, 0;
        errno = error;
    }
    if (old != KV_SPILL_NO_PAGE) {
        s->index[old] = 0;
        s->staging_live = true;
        if (!s->spilled) s->spilled = true;  // the first eviction can occur only during store
        ++s->stats.evictions;
    }
    if (!loaded) return s->index[page] = 0, kv_spill_free(s, slot), 0;
    kv_spill_remove(s, slot);
    *victim = (struct kv_spill_slot){.page = page};
    s->index[page] = slot;
    kv_spill_touch(s, slot);
    if (fresh) memset(data, 0, s->stride);
    return slot;
}

// Moves the first queued slots whose pages follow one another in the file, victims out and records in. With the lock
// held, which it gives up for the transfers. False: nothing queued.
static inline bool kv_spill_step(struct kv_spill *s)
{
    unsigned slot[KV_SPILL_RUN], n = 0;
    struct { size_t old, page; bool dirty, written; } move[KV_SPILL_RUN];
    for (; n < KV_SPILL_RUN && s->queue; ++n) {
        const struct kv_spill_slot *p = &s->hot[s->queue];
        if (n && p->target != move[0].page + n) break;
        slot[n] = s->queue;
        move[n].old = p->page, move[n].page = p->target, move[n].dirty = p->dirty, move[n].written = !p->dirty;
        s->queue = p->queued;
    }
    if (!n) return false;
    const int fd = s->fd;
    const size_t stride = s->stride;
    pthread_mutex_unlock(&s->lock);
    struct iovec part[KV_SPILL_RUN];
    uint64_t write_ticks = 0, read_ticks = 0;
    unsigned wrote = 0;
    int error = 0;
    struct stat status;
    if (fstat(fd, &status) || (uint64_t)status.st_size < ((uint64_t)move[n - 1].page + 1) * stride) error = EIO;
    for (unsigned i = 0, m; i < n && !error; i += m) {
        m = 1;
        if (!move[i].dirty) continue;
        while (i + m < n && move[i + m].dirty && move[i + m].old == move[i].old + m) ++m;
        for (unsigned k = 0; k < m; ++k) part[k] = (struct iovec){kv_spill_slot_bytes(s, slot[i + k]), stride};
        if (!kv_spill_io(fd, part, (int)m, (off_t)(move[i].old * stride), true, &write_ticks)) error = errno;
        else for (unsigned k = 0; k < m; ++k) move[i + k].written = true, ++wrote;
    }
    for (unsigned k = 0; k < n; ++k) part[k] = (struct iovec){kv_spill_slot_bytes(s, slot[k]), stride};
    const bool loaded = !error && kv_spill_io(fd, part, (int)n, (off_t)(move[0].page * stride), false, &read_ticks);
    if (!error && !loaded) error = errno;
    pthread_mutex_lock(&s->lock);
    s->ahead -= n;
    if (error) s->error = error;
    if (wrote) kv_spill_count(s, true, wrote, write_ticks);
    if (loaded) kv_spill_count(s, false, n, read_ticks);
    for (unsigned i = 0; i < n; ++i) {
        struct kv_spill_slot *p = &s->hot[slot[i]];
        p->busy = false;
        if (!loaded) s->index[move[i].page] = 0;
        if (!move[i].written) continue;  // the victim stays
        if (move[i].old != KV_SPILL_NO_PAGE) s->index[move[i].old] = 0, ++s->stats.evictions;
        if (!loaded) {
            kv_spill_free(s, slot[i]);
            continue;
        }
        kv_spill_remove(s, slot[i]);
        *p = (struct kv_spill_slot){.page = move[i].page};
        kv_spill_touch(s, slot[i]);
    }
    pthread_cond_broadcast(&s->available);
    return true;
}

static inline void *kv_spill_reader(void *store)
{
    struct kv_spill *s = store;
    pthread_mutex_lock(&s->lock);
    while (!s->stop)
        if (!kv_spill_step(s)) pthread_cond_wait(&s->work, &s->lock);
    pthread_mutex_unlock(&s->lock);
    return NULL;
}

// Queues the absent pages among [first, last) of `state`, as far as there are victims. A scan that has read its pages
// below `done` gives those up. `need`: the range is waited for, so any record outside it goes, too.
static inline void kv_spill_queue(struct kv_spill *s, unsigned state, unsigned first, unsigned last, unsigned done, bool need)
{
    struct kv_spill_cursor at = {0};
    const size_t base = (size_t)state * s->pages_per_state;
    unsigned added = 0;
    for (unsigned page = first; page < last; ++page) {
        if (s->index[base + page]) continue;
        unsigned slot = kv_spill_victim(s, state, done, &at);
        if (!slot && need)
            for (slot = s->oldest; slot; slot = s->hot[slot].newer) {
                const struct kv_spill_slot *p = &s->hot[slot];
                if (!p->pins && !p->busy && (p->page < base + first || p->page >= base + last)) break;
            }
        if (!slot) break;
        kv_spill_remove(s, slot), kv_spill_touch(s, slot);  // off the end where empty slots are looked for
        s->hot[slot].busy = true, s->hot[slot].target = base + page, s->hot[slot].queued = 0;
        s->index[base + page] = slot;
        if (s->queue) s->hot[s->queue_last].queued = slot;
        else s->queue = slot;
        s->queue_last = slot;
        ++s->ahead, ++added;
    }
    // Without threads the gather reads by itself.
    for (; added && s->threads < KV_SPILL_THREADS; ++s->threads)
        if (pthread_create(&s->thread[s->threads], NULL, kv_spill_reader, s)) break;
    if (added > KV_SPILL_RUN) pthread_cond_broadcast(&s->work);
    else if (added) pthread_cond_signal(&s->work);
}

// Starts reading pages [first, last) of `state`, the next a scan visits. The caller is between two scans (done: 0), or
// about to read pages [done, first) of the same state, which stay. Only the records spilled so far matter: before the
// first eviction there is nothing to do.
static inline void kv_spill_ahead(struct kv_spill *s, unsigned state, unsigned first, unsigned last, unsigned done)
{
    if (!s->spilled || state >= s->states) return;
    pthread_mutex_lock(&s->lock);
    if (last > s->ends[state]) last = s->ends[state];
    if (last > first) kv_spill_queue(s, state, first, last, done, false);
    pthread_mutex_unlock(&s->lock);
}

// Pages [first, last) of `state` in RAM, at most the arena's slots. Until the next call on the store kv_spill_hot_page
// finds them without the lock. No lease may be held.
static inline bool kv_spill_gather(struct kv_spill *s, unsigned state, unsigned first, unsigned last)
{
    if (!s->arena || state >= s->states || first >= last || last - first > s->slots) return kv_spill_error(EINVAL);
    pthread_mutex_lock(&s->lock);
    int error = last > s->ends[state] ? EINVAL : s->leases ? EBUSY : 0;
    const unsigned *index = s->index + (size_t)state * s->pages_per_state;
    for (unsigned page = first; page < last && !error; ++page)
        if (index[page] && !s->hot[index[page]].busy) ++s->stats.hot_hits;
        else ++s->stats.misses;
    s->scanning = true;
    uint64_t start = 0;
    for (unsigned page = first; page < last && !error;) {
        if (index[page] && !s->hot[index[page]].busy) {
            ++page;
            continue;
        }
        if (!start) start = kv_spill_now();
        if (!index[page]) kv_spill_queue(s, state, first, last, first, true);
        if (s->error) error = s->error, s->error = 0;
        else if (!s->ahead) error = EBUSY;
        else if (!kv_spill_step(s)) error = pthread_cond_wait(&s->available, &s->lock);
    }
    if (start) s->stats.wait_ticks += kv_spill_now() - start;
    if (!error) s->scan_state = state, s->scan_first = first, s->scan_last = last;
    pthread_mutex_unlock(&s->lock);
    return !error || kv_spill_error(error);
}

// The store's threads can still be reading ahead.
static inline struct kv_spill_stats kv_spill_snapshot(struct kv_spill *s)
{
    pthread_mutex_lock(&s->lock);
    const struct kv_spill_stats stats = s->stats;
    pthread_mutex_unlock(&s->lock);
    return stats;
}

// With the lock held: reads that nobody will wait for finish first.
static inline void kv_spill_settle(struct kv_spill *s)
{
    while (s->ahead)
        if (!kv_spill_step(s)) pthread_cond_wait(&s->available, &s->lock);
    s->error = 0;
    s->scan_first = s->scan_last = 0;
}

// Published open groups can be written again as their remaining INT8 values and scales are produced.
// A new group becomes visible on release. The decoder supplies causality for individual rows within it.
static inline bool kv_spill_lease_page(struct kv_spill *s, unsigned state, unsigned page,
                                       struct kv_spill_lease *lease, bool writing)
{
    if (!s->arena || !lease || state >= s->states || page >= s->pages_per_state) return kv_spill_error(EINVAL);
    pthread_mutex_lock(&s->lock);
    if (page > s->ends[state] || (!writing && page == s->ends[state])) {
        pthread_mutex_unlock(&s->lock);
        return kv_spill_error(EINVAL);
    }
    const size_t id = (size_t)state * s->pages_per_state + page;
    if (!writing) {
        if (s->index[id]) ++s->stats.hot_hits;
        else ++s->stats.misses;
    }
    const unsigned slot = kv_spill_get(s, id, page == s->ends[state], writing);
    if (!slot) {
        const int error = errno;
        pthread_mutex_unlock(&s->lock);
        return kv_spill_error(error);
    }
    ++s->hot[slot].pins, ++s->leases;
    s->hot[slot].writing = writing;
    *lease = (struct kv_spill_lease){kv_spill_slot_bytes(s, slot), slot};
    pthread_mutex_unlock(&s->lock);
    return true;
}

static inline bool kv_spill_write_acquire(struct kv_spill *s, unsigned state, unsigned page,
                                          struct kv_spill_lease *lease)
{
    return kv_spill_lease_page(s, state, page, lease, true);
}

static inline bool kv_spill_acquire(struct kv_spill *s, unsigned state, unsigned page, struct kv_spill_lease *lease)
{
    return kv_spill_lease_page(s, state, page, lease, false);
}

// The decoder's hot-only read phase is quiescent with respect to appends and reset. Once a page has
// spilled, simultaneous readers use leases, except in the range last gathered.
static inline bool kv_spill_hot_page(const struct kv_spill *s, unsigned state, unsigned page,
                                     struct kv_spill_lease *lease)
{
    if (!s->arena || !lease || state >= s->states || page >= s->ends[state]) return false;
    if (s->spilled && (state != s->scan_state || page < s->scan_first || page >= s->scan_last)) return false;
    const unsigned slot = s->index[(size_t)state * s->pages_per_state + page];
    if (!slot) return false;
    *lease = (struct kv_spill_lease){kv_spill_slot_bytes(s, slot), 0};
    return true;
}

static inline void kv_spill_release(struct kv_spill *s, struct kv_spill_lease *lease)
{
    if (lease->slot) {
        pthread_mutex_lock(&s->lock);
        struct kv_spill_slot *slot = &s->hot[lease->slot];
        if (slot->writing) {
            const size_t layer = slot->page / s->pages_per_state, page = slot->page % s->pages_per_state;
            if (page == s->ends[layer]) ++s->ends[layer];
            slot->dirty = true, slot->writing = false;
        }
        --s->leases;
        if (!--slot->pins) pthread_cond_broadcast(&s->available);
        pthread_mutex_unlock(&s->lock);
    }
    *lease = (struct kv_spill_lease){0};
}

// Only the prefix is visible. Keep allocated slots charged until a full reset, those of dropped pages empty.
static inline bool kv_spill_keep(struct kv_spill *s, unsigned groups)
{
    if (!s->arena || !groups) return kv_spill_error(EINVAL);
    pthread_mutex_lock(&s->lock);
    kv_spill_settle(s);
    int error = s->leases || s->moving ? EBUSY : 0;
    for (unsigned i = 0; !error && i < s->states; ++i)
        if (s->ends[i] < groups) error = EINVAL;
    if (!error) {
        for (unsigned i = 0; i < s->states; ++i) s->ends[i] = groups;
        for (unsigned i = 1; i <= s->occupied; ++i)
            if (s->hot[i].page != KV_SPILL_NO_PAGE && s->hot[i].page % s->pages_per_state >= groups)
                s->index[s->hot[i].page] = 0, kv_spill_free(s, i);
        s->stats = (struct kv_spill_stats){0};
    }
    pthread_mutex_unlock(&s->lock);
    return !error || kv_spill_error(error);
}

// Reset is a request boundary, after workers are joined. Retain the small index and a fresh virtual reservation.
static inline bool kv_spill_reset(struct kv_spill *s)
{
    if (!s->arena) return kv_spill_error(EINVAL);
    pthread_mutex_lock(&s->lock);
    kv_spill_settle(s);
    if (s->leases || s->moving) {
        pthread_mutex_unlock(&s->lock);
        return kv_spill_error(EBUSY);
    }
    if (s->occupied) {
        void *fresh = kv_spill_arena(s->arena_bytes);
        if (fresh == MAP_FAILED || munmap(s->arena, s->arena_bytes)) {
            const int error = errno;
            if (fresh != MAP_FAILED) munmap(fresh, s->arena_bytes);
            pthread_mutex_unlock(&s->lock);
            return kv_spill_error(error);
        }
        s->arena = fresh;
        memset(s->index, 0, s->map_pages * sizeof(*s->index));
        memset(s->ends, 0, (size_t)s->states * sizeof(*s->ends));
        s->occupied = s->newest = s->oldest = 0;
        s->staging_live = s->spilled = s->scanning = false;
    }
    if (s->fd >= 0) close(s->fd);
    s->fd = -1;
    s->stats = (struct kv_spill_stats){0};
    pthread_mutex_unlock(&s->lock);
    return true;
}

static inline void kv_spill_close(struct kv_spill *s)
{
    if (!s->arena) return;
    pthread_mutex_lock(&s->lock);
    kv_spill_settle(s);
    s->stop = true;
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->lock);
    for (unsigned i = 0; i < s->threads; ++i) pthread_join(s->thread[i], NULL);
    if (s->fd >= 0) close(s->fd);
    munmap(s->arena, s->arena_bytes);
    free(s->index), free(s->hot), free(s->ends);
    pthread_cond_destroy(&s->work), pthread_cond_destroy(&s->available), pthread_mutex_destroy(&s->lock);
    *s = (struct kv_spill){.fd = -1};
}
