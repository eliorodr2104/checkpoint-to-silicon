// Explicit storage for the existing compact KV group records. The private payload is capped by the hot arena
// (the charge keeps one staging record more as a reserve; records move directly between the file and their slots). The decoder owns the separate FP16 key ring.
// Backing files are never mapped. F_NOCACHE asks Darwin to avoid retaining their data in the shared file cache.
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
#include <time.h>
#include <unistd.h>

#define KV_SPILL_DEFAULT_HOT ((size_t)1 << 30)

struct kv_spill_stats {
    uint64_t read_ops, read_bytes, write_ops, write_bytes, hot_hits, misses;
    uint64_t read_ticks, write_ticks, evictions;  // ticks in monotonic nanoseconds
};

struct kv_spill_lease {
    void *data;
    unsigned slot;  // zero: borrowed during the hot-only read phase, with no pin
};

struct kv_spill_slot {
    size_t page;
    unsigned newer, older, pins;
    bool dirty, writing, busy;  // busy: a thread moves its record to or from the file without the lock; others wait
};
#define KV_SPILL_NO_PAGE SIZE_MAX  // a slot whose load failed

struct kv_spill {
    int fd;  // backing file is opened on the first write to cold storage and immediately unlinked
    char directory[PATH_MAX];
    unsigned states, pages_per_state, slots, occupied, newest, oldest, leases, moving;  // moving: busy slots
    size_t record_bytes, page_size, map_pages, metadata, arena_bytes, staging_offset;
    unsigned char *arena;
    unsigned *ends, *index; // last committed token per state, and page -> hot slot
    struct kv_spill_slot *hot; // slots 1..slots; zero is absent
    bool staging_live, spilled;  // staging_live: the staging record is charged (a reserve: records move in their slots)
    pthread_mutex_t lock;
    pthread_cond_t available;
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
    return (size_t)s->occupied * s->record_bytes;
}

static inline size_t kv_spill_memory_bytes(const struct kv_spill *s)
{
    return s->metadata + kv_spill_round(s, kv_spill_hot_bytes(s))
           + (s->staging_live ? kv_spill_round(s, s->record_bytes) : 0);
}

// Bound the charge for new records across all states, before any write can open the staging page.
static inline size_t kv_spill_append_growth(const struct kv_spill *s, size_t records)
{
    if (!s->arena) return errno = EINVAL, SIZE_MAX;
    const unsigned available = s->slots - s->occupied;
    const size_t added = records < available ? records : available;
    return kv_spill_round(s, (s->occupied + added) * s->record_bytes) - kv_spill_round(s, kv_spill_hot_bytes(s))
           + (records > available && !s->staging_live ? kv_spill_round(s, s->record_bytes) : 0);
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
    if (!states || !pages_per_state || !record_bytes || page <= 0 || (page & (page - 1)) || hot_bytes < record_bytes)
        return kv_spill_error(EINVAL);
    if (pages_per_state > SIZE_MAX / states) return kv_spill_error(EOVERFLOW);
    const size_t total = (size_t)pages_per_state * states;
    const size_t limit = hot_bytes / record_bytes < total ? hot_bytes / record_bytes : total;
    // The full bounded arena is virtual until the append controller writes a slot.
    if (total > INT64_MAX / record_bytes || total > (SIZE_MAX - (size_t)page) / sizeof(*s->index) ||
        limit >= UINT_MAX || limit + 1 > SIZE_MAX / sizeof(*s->hot))
        return kv_spill_error(EOVERFLOW);
    s->page_size = (size_t)page;
    s->staging_offset = kv_spill_round(s, limit * record_bytes);
    const size_t staging = kv_spill_round(s, record_bytes);
    const size_t index = kv_spill_round(s, total * sizeof(*s->index));
    const size_t slots = kv_spill_round(s, (limit + 1) * sizeof(*s->hot));
    const size_t ledger = kv_spill_round(s, (size_t)states * sizeof(*s->ends));
    if (__builtin_add_overflow(s->staging_offset, staging, &s->arena_bytes) ||
        __builtin_add_overflow(index, slots, &s->metadata) ||
        __builtin_add_overflow(s->metadata, ledger, &s->metadata) || s->metadata > SIZE_MAX - s->arena_bytes)
        return kv_spill_error(EOVERFLOW);
    s->record_bytes = record_bytes, s->map_pages = total;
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
    if (!error) return true;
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

// The whole record at `page` of an open backing file. Uses nothing of the store that changes while it is open, so it
// runs without the lock; kv_spill_count adds its time to the stats.
static inline bool kv_spill_io(int fd, size_t record_bytes, size_t page, void *tile, bool write, uint64_t *ticks)
{
    unsigned char *p = tile;
    const uint64_t start = kv_spill_now();
    for (size_t done = 0; done < record_bytes;) {
        const off_t off = (off_t)(page * record_bytes + done);
        const size_t rest = record_bytes - done;
        const ssize_t n = write ? pwrite(fd, p + done, rest, off) : pread(fd, p + done, rest, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (!n) return kv_spill_error(EIO);
        done += (size_t)n;
    }
    *ticks = kv_spill_now() - start;
    return true;
}

static inline void kv_spill_count(struct kv_spill *s, bool write, uint64_t ticks)
{
    if (write) ++s->stats.write_ops, s->stats.write_bytes += s->record_bytes, s->stats.write_ticks += ticks;
    else ++s->stats.read_ops, s->stats.read_bytes += s->record_bytes, s->stats.read_ticks += ticks;
}

// For a store with a single user (the turn checkpoints).
static inline bool kv_spill_transfer(struct kv_spill *s, size_t page, void *tile, bool write)
{
    if (write ? !kv_spill_backing(s) : s->fd < 0) {
        if (!write) errno = EIO;
        return false;
    }
    uint64_t ticks;
    if (!kv_spill_io(s->fd, s->record_bytes, page, tile, write, &ticks)) return false;
    kv_spill_count(s, write, ticks);
    return true;
}

static inline unsigned char *kv_spill_slot_bytes(const struct kv_spill *s, unsigned slot)
{
    return s->arena + (size_t)(slot - 1) * s->record_bytes;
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
            if (fresh) memset(kv_spill_slot_bytes(s, slot), 0, s->record_bytes);
            kv_spill_remove(s, slot);
            kv_spill_touch(s, slot);
            return slot;
        }
        if (!slot) {
            if (s->occupied < s->slots) {
                if (!fresh) return errno = EIO, 0;  // a cold page implies a full hot arena
                slot = ++s->occupied;
                memset(kv_spill_slot_bytes(s, slot), 0, s->record_bytes);
                s->hot[slot] = (struct kv_spill_slot){.page = page};
                s->index[page] = slot;
                kv_spill_touch(s, slot);
                return slot;
            }
            for (slot = s->oldest; slot && (s->hot[slot].pins || s->hot[slot].busy); slot = s->hot[slot].newer) {}
            if (slot) break;
        }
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
        uint64_t write_ticks = 0, read_ticks = 0;
        int error = 0;
        victim->busy = true, s->index[page] = slot, ++s->moving;
        pthread_mutex_unlock(&s->lock);
        // Checked before the write, which would extend a truncated file and leave the page to read as a hole of zeros.
        struct stat status;
        if (!fresh && (fstat(fd, &status) || (uint64_t)status.st_size < ((uint64_t)page + 1) * s->record_bytes))
            written = false, error = EIO;
        else if (dirty) written = kv_spill_io(fd, s->record_bytes, old, data, true, &write_ticks);
        if (written && !fresh) loaded = kv_spill_io(fd, s->record_bytes, page, data, false, &read_ticks);
        if (!error && (!written || !loaded)) error = errno;
        pthread_mutex_lock(&s->lock);
        victim->busy = false, --s->moving;
        if (dirty && written) kv_spill_count(s, true, write_ticks);
        if (written && !fresh && loaded) kv_spill_count(s, false, read_ticks);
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
    kv_spill_remove(s, slot);
    *victim = (struct kv_spill_slot){.page = loaded ? page : KV_SPILL_NO_PAGE};
    s->index[page] = loaded ? slot : 0;
    kv_spill_touch(s, slot);
    if (fresh) memset(data, 0, s->record_bytes);
    return loaded ? slot : 0;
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
// spilled, all simultaneous readers use leases, even if a particular record is still in RAM.
static inline bool kv_spill_hot_page(const struct kv_spill *s, unsigned state, unsigned page,
                                     struct kv_spill_lease *lease)
{
    if (!s->arena || !lease || s->spilled || state >= s->states || page >= s->ends[state]) return false;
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

// Only the prefix is visible. Keep allocated slots charged until a full reset.
static inline bool kv_spill_keep(struct kv_spill *s, unsigned groups)
{
    if (!s->arena || !groups) return kv_spill_error(EINVAL);
    pthread_mutex_lock(&s->lock);
    int error = s->leases || s->moving ? EBUSY : 0;
    for (unsigned i = 0; !error && i < s->states; ++i)
        if (s->ends[i] < groups) error = EINVAL;
    if (!error) {
        for (unsigned i = 0; i < s->states; ++i) s->ends[i] = groups;
        for (unsigned i = 1; i <= s->occupied; ++i)
            if (s->hot[i].page % s->pages_per_state >= groups) s->hot[i].dirty = false;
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
        s->staging_live = s->spilled = false;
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
    if (s->fd >= 0) close(s->fd);
    munmap(s->arena, s->arena_bytes);
    free(s->index), free(s->hot), free(s->ends);
    pthread_cond_destroy(&s->available), pthread_mutex_destroy(&s->lock);
    *s = (struct kv_spill){.fd = -1};
}
