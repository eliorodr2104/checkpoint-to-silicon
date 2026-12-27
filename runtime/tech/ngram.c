// Hashed n-gram embedding run-time kernels and row service (ngram.h).
// Read rows with pread and F_NOCACHE on the global queue, as for streamed experts. Duplicate rows within a
// prompt are read once. ngram_cache_open adds a bounded cache of the rows read from one published table.
#include "ngram.h"
#include "ngram_compact.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "vmath.h"

static void ngram_hash_rows(const struct ngram_hash_p *h, uint32_t *context, const uint32_t *ids, unsigned T,
                            uint64_t *rows)
{
    const unsigned heads = (h->order - 1) * h->heads_per;
    for (unsigned t = 0; t < T; ++t) {
        const uint32_t id = ids[t];
        uint64_t mixed = (uint64_t)id * h->multiplier[0];
        for (unsigned n = 2; n <= h->order; ++n) {
            mixed ^= (uint64_t)context[n - 2] * h->multiplier[n - 1];
            for (unsigned i = 0; i < h->heads_per; ++i) {
                const unsigned head = (n - 2) * h->heads_per + i;
                rows[(size_t)t * heads + head] = h->offset[head] + mixed % h->size[head];
            }
        }
        for (unsigned i = h->order - 2; i > 0; --i) context[i] = id == h->eos ? h->eos : context[i - 1];
        context[0] = id;
    }
}

// Rows of one authenticated table kept across reads, as ngram_fetch_rows returns them: n-grams that come back, and the
// positions a rejected draft fetches again, skip the SSD, the SHA-256 and the decoding. Direct mapped, NGRAM_CACHE_BYTES of
// rows at most. A row enters only after its block's digest matched, so a hit gives the bytes of a read. The table's one
// batch in flight (its buffers) also serializes the cache. A caller opts in: without it every fetch authenticates again.
#define NGRAM_CACHE_BYTES ((size_t)4 << 20)
static struct ngram_cache {
    const struct ngram_table *table;
    unsigned shift;                          // 64 - log2(slots)
    size_t row_bytes, bytes;
    uint64_t *tag, hits;                     // tag: row + 1, 0 empty
    unsigned char *rows;
} ngram_cache;

static size_t ngram_cache_slot(uint64_t row) { return (size_t)((row * UINT64_C(0x9e3779b97f4a7c15)) >> ngram_cache.shift); }

static size_t ngram_cache_open(const struct ngram_table *t)  // the bytes it holds, 0: no cache
{
    if (ngram_cache.table || !t->digests) return 0;
    const size_t row = t->format == NGRAM_PLE_BF16 ? t->row_bytes : (size_t)t->row_bytes * 2;  // BF16, or decoded FP32
    unsigned bits = 0;
    while (bits < 20 && (row + sizeof(uint64_t)) << (bits + 1) <= NGRAM_CACHE_BYTES) ++bits;
    if (!bits) return 0;
    const size_t slots = (size_t)1 << bits, bytes = slots * (row + sizeof(uint64_t));
    uint64_t *tag = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (tag == MAP_FAILED) return 0;
    ngram_cache = (struct ngram_cache){t, 64 - bits, row, bytes, tag, 0, (unsigned char *)(tag + slots)};
    return bytes;
}

static bool ngram_open_parts_batched(struct ngram_table *t, const struct ngram_part *parts, unsigned count,
                                     unsigned row_bytes, unsigned align, unsigned round, unsigned format)
{
    memset(t, 0, sizeof(*t));
    size_t block_bytes;
    const bool mixed = format == NGRAM_PLE_MIXED;
    if (!parts || !count || !ngram_record_bytes(mixed ? NGRAM_PLE_INT4 : format, row_bytes) || !align || align % 4096 || !round ||
        (format == NGRAM_PLE_BF16 ? align % row_bytes != 0 : align != NGRAM_FILE_BLOCK) ||
        round > NGRAM_ROUND || __builtin_mul_overflow((size_t)round, (size_t)align, &block_bytes)) return false;
    t->extents = calloc(count, sizeof(*t->extents));
    if (!t->extents) return false;
    for (unsigned i = 0; i < count; ++i) {
        const struct ngram_part *part = &parts[i];
        if (!part->path || part->offset < 0 || !part->rows || part->rows > UINT64_MAX - t->rows)
            return ngram_close(t), false;
        unsigned prior = 0;
        while (prior < i && strcmp(parts[prior].path, part->path)) ++prior;
        const bool owns_fd = prior == i;
        const int fd = owns_fd ? open(part->path, O_RDONLY | O_NONBLOCK | O_CLOEXEC) : t->extents[prior].fd;
        if (fd < 0) return ngram_close(t), false;
        t->extents[t->extent_count++] = (struct ngram_extent){.fd = fd, .owns_fd = owns_fd, .offset = part->offset, .first = t->rows,
                                                                 .end = t->rows + part->rows};
        struct stat st;
        // A mixed extent is at least as large as an all-ternary one; its exact size comes from its width map.
        const uint64_t bytes = ngram_extent_bytes(mixed ? NGRAM_PLE_TERNARY : format, part->rows, row_bytes);
        // This bound keeps row offsets and read sizes representable before converting to off_t.
        if (!bytes || fstat(fd, &st) || !S_ISREG(st.st_mode) || part->offset > st.st_size ||
            bytes > (uint64_t)(st.st_size - part->offset) || (owns_fd && fcntl(fd, F_NOCACHE, 1)))
            return ngram_close(t), false;
        t->rows += part->rows;
    }
    t->row_bytes = row_bytes, t->align = align, t->round = round, t->format = format;
    void *blocks = mmap(NULL, block_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (blocks == MAP_FAILED) return ngram_close(t), false;
    t->blocks = blocks;
    t->entries = malloc((size_t)round * sizeof(*t->entries)), t->reads = malloc((size_t)round * sizeof(*t->reads));
    t->got = malloc((size_t)round * sizeof(*t->got));
    t->group = dispatch_group_create();
    if (!t->entries || !t->reads || !t->got || !t->group) return ngram_close(t), false;
    return true;
}

static bool ngram_open_parts(struct ngram_table *t, const struct ngram_part *parts, unsigned count, unsigned row_bytes,
                             unsigned align)
{
    return ngram_open_parts_batched(t, parts, count, row_bytes, align, NGRAM_ROUND, NGRAM_PLE_BF16);
}

// Read one authenticated block of a mixed extent's width map.
static bool ngram_mixed_read_block(const struct ngram_table *t, const struct ngram_extent *e, uint64_t payload,
                                   uint64_t block, unsigned char *buffer)
{
    const uint64_t at = (uint64_t)e->offset + block * NGRAM_FILE_BLOCK;
    unsigned char hash[NGRAM_DIGEST_BYTES], tag[NGRAM_COMPACT_TAG_BYTES];
    if (at > payload - NGRAM_FILE_BLOCK || !ngram_read_all(e->fd, buffer, NGRAM_FILE_BLOCK, (off_t)at)) return false;
    CC_SHA256(buffer, NGRAM_FILE_BLOCK, hash);
    ngram_compact_block_tag(NGRAM_PLE_MIXED, t->row_bytes / sizeof(uint16_t), tag);
    return !memcmp(hash, t->digests + (size_t)(at / NGRAM_FILE_BLOCK) * NGRAM_DIGEST_BYTES, sizeof(hash)) &&
           !memcmp(buffer + NGRAM_FILE_BLOCK - sizeof(tag), tag, sizeof(tag));
}

static uint32_t ngram_le32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

// Load and validate a mixed extent's width map. Returns the extent's size in blocks, or 0.
static uint64_t ngram_mixed_load(const struct ngram_table *t, struct ngram_extent *e, uint64_t payload)
{
    unsigned char block[NGRAM_FILE_BLOCK];
    const uint64_t rows = e->end - e->first, room = NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES;
    if (!ngram_mixed_read_block(t, e, payload, 0, block) || memcmp(block, "PLMX", 4)) return 0;
    const uint64_t group_rows = ngram_le32(block + 4), groups = ngram_le32(block + 8);
    if (!group_rows || !groups || groups > rows || groups != rows / group_rows + (rows % group_rows != 0)) return 0;
    const uint64_t header = ngram_mixed_header_blocks(groups);
    e->group_format = malloc(groups), e->group_block = malloc(groups * sizeof(*e->group_block));
    if (!e->group_format || !e->group_block) return 0;
    for (uint64_t b = 0, at = 0; b < header; ++b) {
        if (b && !ngram_mixed_read_block(t, e, payload, b, block)) return 0;
        const unsigned skip = b ? 0 : NGRAM_MIXED_HEADER_BYTES;
        const uint64_t n = groups - at < room - skip ? groups - at : room - skip;
        memcpy(e->group_format + at, block + skip, n);
        for (uint64_t i = skip + n; i < room; ++i)  // the unused tail stays zero
            if (block[i]) return 0;
        at += n;
    }
    e->group_rows = (unsigned)group_rows;
    return ngram_mixed_layout(e->group_format, groups, rows, e->group_rows, t->row_bytes, e->group_block);
}

static bool ngram_open_published_format(struct ngram_table *t, const struct ngram_part *parts, unsigned count,
                                       unsigned row_bytes, unsigned round, uint64_t payload,
                                       const unsigned char expected[NGRAM_DIGEST_BYTES], unsigned format)
{
    const size_t index = ngram_index_bytes(payload);
    if (!index || !ngram_open_parts_batched(t, parts, count, row_bytes, NGRAM_FILE_BLOCK, round, format)) return false;
    const int fd = t->extents[0].fd;
    if (!ngram_file_size(fd, payload, index)) return ngram_close(t), false;
    t->digests = malloc(index);
    // The whole index is checked against the receipt digest before any width map is read through it.
    if (!t->digests || !ngram_read_index(fd, payload, index, expected, t->digests)) return ngram_close(t), false;
    uint64_t end = 0;
    for (unsigned i = 0; i < count; ++i) {
        struct ngram_extent *e = &t->extents[i];
        const uint64_t bytes = format == NGRAM_PLE_MIXED
            ? ((uint64_t)e->offset == end && end < payload ? ngram_mixed_load(t, e, payload) * NGRAM_FILE_BLOCK : 0)
            : ngram_extent_bytes(format, e->end - e->first, row_bytes);
        if (e->fd != fd || (uint64_t)e->offset != end || end >= payload || !bytes || bytes > payload - end)
            return ngram_close(t), false;
        end += (bytes + NGRAM_FILE_BLOCK - 1) / NGRAM_FILE_BLOCK * NGRAM_FILE_BLOCK;
    }
    if (end != payload) return ngram_close(t), false;
    return true;
}

static bool ngram_open_published(struct ngram_table *t, const struct ngram_part *parts, unsigned count, unsigned row_bytes,
                                 unsigned round, uint64_t payload, const unsigned char expected[NGRAM_DIGEST_BYTES])
{
    return ngram_open_published_format(t, parts, count, row_bytes, round, payload, expected, NGRAM_PLE_BF16);
}

static bool ngram_open(struct ngram_table *t, const char *path, off_t base, uint64_t rows, unsigned row_bytes,
                       unsigned align)
{
    const struct ngram_part part = {path, base, rows};
    return ngram_open_parts(t, &part, 1, row_bytes, align);
}

static void ngram_close(struct ngram_table *t)
{
    if (t->group) {
        dispatch_group_wait(t->group, DISPATCH_TIME_FOREVER);
#if !OS_OBJECT_USE_OBJC
        dispatch_release(t->group);
#endif
    }
    if (ngram_cache.table == t) {
        munmap(ngram_cache.tag, ngram_cache.bytes);
        memset(&ngram_cache, 0, sizeof(ngram_cache));
    }
    if (t->blocks) munmap(t->blocks, (size_t)t->round * t->align);
    for (unsigned i = 0; i < t->extent_count; ++i)
        if (t->extents[i].owns_fd) close(t->extents[i].fd);
    for (unsigned i = 0; i < t->extent_count; ++i) free(t->extents[i].group_format), free(t->extents[i].group_block);
    free(t->digests), free(t->extents), free(t->entries), free(t->reads), free(t->got), free(t->pending);
    memset(t, 0, sizeof(*t));
}

static int entry_order(const void *a, const void *b)
{
    const uint64_t x = ((const struct ngram_entry *)a)->row, y = ((const struct ngram_entry *)b)->row;
    return (x > y) - (x < y);
}

static bool ngram_fetch_rows(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out, bool compact,
                             bool background)
{
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (!t->extent_count || compact != (t->format != NGRAM_PLE_BF16)) return false;
    const bool mixed = t->format == NGRAM_PLE_MIXED;
    const unsigned record = ngram_record_bytes(mixed ? NGRAM_PLE_INT4 : t->format, t->row_bytes);  // mixed: per group below
    const unsigned slots = (t->align - (compact ? NGRAM_COMPACT_TAG_BYTES : 0)) / record;
    const unsigned width = t->row_bytes / sizeof(uint16_t);
    const size_t out_bytes = compact ? (size_t)width * sizeof(float) : t->row_bytes;
    if ((size_t)n > SIZE_MAX / out_bytes) return false;
    const bool cached = ngram_cache.table == t;
    for (unsigned r0 = 0; r0 < n;) {
        const unsigned batch = n - r0 < t->round ? n - r0 : t->round;
        struct ngram_entry *e = t->entries;
        unsigned m = 0;
        for (unsigned i = 0; i < batch; ++i) {
            const uint64_t row = rows[r0 + i];
            if (row >= t->rows) return false;
            const size_t slot = cached ? ngram_cache_slot(row) : 0;
            if (cached && ngram_cache.tag[slot] == row + 1) {
                memcpy((unsigned char *)out + (size_t)(r0 + i) * out_bytes, ngram_cache.rows + slot * out_bytes, out_bytes);
                ++ngram_cache.hits;
            } else e[m++] = (struct ngram_entry){.row = row, .index = r0 + i};
        }
        qsort(e, m, sizeof(*e), entry_order);
        unsigned blocks = 0, extent_index = 0;
        uint64_t previous_block = UINT64_MAX;
        for (unsigned i = 0; i < m; ++i) {
            while (e[i].row >= t->extents[extent_index].end) {
                ++extent_index;
                previous_block = UINT64_MAX;
            }
            const struct ngram_extent *extent = &t->extents[extent_index];
            const uint64_t row = e[i].row - extent->first;
            unsigned format = t->format, rec = record, per = slots;
            uint64_t block = row / slots, within = row % slots;
            if (mixed) {
                // A group's rows fill its own blocks at its own width. The map was authenticated at open.
                const uint64_t g = row / extent->group_rows;
                format = extent->group_format[g];
                rec = ngram_record_bytes(format, t->row_bytes);
                per = (t->align - NGRAM_COMPACT_TAG_BYTES) / rec;
                const uint64_t local = row - g * extent->group_rows;
                block = extent->group_block[g] + local / per, within = local % per;
            }
            if (block != previous_block) {
                const uint64_t start = block * t->align;
                const uint64_t available = compact ? t->align : (extent->end - extent->first) * t->row_bytes - start;
                t->reads[blocks++] = (struct ngram_read){extent->fd, extent->offset + (off_t)start,
                    available < t->align ? (unsigned)available : t->align, format};
                previous_block = block;
            }
            e[i].slot = blocks - 1;
            e[i].offset = (unsigned)within * rec;
            e[i].format = format;
        }
        unsigned char *buffer = t->blocks;
        const unsigned align = t->align;
        const struct ngram_read *reads = t->reads;
        ssize_t *got = t->got;
        const unsigned char *digests = t->digests;
        void (^read_block)(size_t) = ^(size_t i) {
            const struct ngram_read *read = &reads[i];
            do got[i] = pread(read->fd, buffer + i * align, read->bytes, read->offset);
            while (got[i] < 0 && errno == EINTR);
            if (digests && got[i] == read->bytes) {
                unsigned char hash[NGRAM_DIGEST_BYTES];
                CC_SHA256(buffer + i * align, read->bytes, hash);
                const size_t block = (size_t)read->offset / NGRAM_FILE_BLOCK;
                if (memcmp(hash, digests + block * NGRAM_DIGEST_BYTES, sizeof(hash))) got[i] = -1;
            }
        };
        // One background read at a time leaves the urgent expert and PLE queues free.
        if (background)
            for (unsigned i = 0; i < blocks; ++i) read_block(i);
        else dispatch_apply(blocks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), read_block);
        for (unsigned i = 0; i < blocks; ++i) {
            if (got[i] != reads[i].bytes) return false;
            if (compact) {
                unsigned char tag[NGRAM_COMPACT_TAG_BYTES];
                ngram_compact_block_tag(reads[i].format, width, tag);
                if (memcmp(buffer + (size_t)(i + 1) * align - sizeof(tag), tag, sizeof(tag))) return false;
            }
            ++t->stats.reads, t->stats.bytes += reads[i].bytes;
        }
        for (unsigned i = 0; i < m; ++i) {
            const unsigned char *source = t->blocks + (size_t)e[i].slot * t->align + e[i].offset;
            unsigned char *dest = (unsigned char *)out + (size_t)e[i].index * out_bytes;
            if (compact) {
                if (!ngram_unpack_row(source, e[i].format, width, (float *)dest)) return false;
            } else memcpy(dest, source, out_bytes);
            if (cached) {
                const size_t slot = ngram_cache_slot(e[i].row);
                ngram_cache.tag[slot] = e[i].row + 1;
                memcpy(ngram_cache.rows + slot * out_bytes, dest, out_bytes);
            }
        }
        r0 += batch;
    }
    t->stats.rows += n, t->stats.ms += (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6;
    return true;
}

static bool ngram_fetch(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out)
{
    return ngram_fetch_rows(t, rows, n, out, false, false);
}

static bool ngram_fetch_compact(struct ngram_table *t, const uint64_t *rows, unsigned n, float *out)
{
    return ngram_fetch_rows(t, rows, n, out, true, false);
}

static void ngram_fetch_start(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out, bool compact)
{
    dispatch_group_wait(t->group, DISPATCH_TIME_FOREVER);  // one batch in flight: it owns the buffers
    free(t->pending);
    t->pending = malloc((size_t)n * sizeof(*rows));
    if (!t->pending) {
        t->failed = 1;
        return;
    }
    memcpy(t->pending, rows, (size_t)n * sizeof(*rows));
    dispatch_group_async(t->group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        if (!ngram_fetch_rows(t, t->pending, n, out, compact, false)) t->failed = 1;
    });
}

static void ngram_fetch_async(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out)
{
    ngram_fetch_start(t, rows, n, out, false);
}

static void ngram_fetch_compact_async(struct ngram_table *t, const uint64_t *rows, unsigned n, float *out)
{
    ngram_fetch_start(t, rows, n, out, true);
}

static bool ngram_wait(struct ngram_table *t)
{
    dispatch_group_wait(t->group, DISPATCH_TIME_FOREVER);
    const bool ok = !t->failed;
    t->failed = 0;
    return ok;
}

static void ngram_widen(const uint16_t *bf16, size_t count, float *out)
{
    size_t i = 0;
    for (; count - i >= 8; i += 8) {
        const uint16x8_t v = vld1q_u16(bf16 + i);
        vst1q_f32(out + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
        vst1q_f32(out + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)));
    }
    for (; i < count; ++i) {
        const uint32_t bits = (uint32_t)bf16[i] << 16;
        memcpy(out + i, &bits, sizeof(bits));
    }
}

static void ngram_mix(const struct ngram_p *p, const float *key_norm, const float *query_norm, const float *conv_norm,
                      const float *conv, float *ring, unsigned position, const float *key, const float *value, unsigned T,
                      float *H, float *scratch)
{
    const unsigned n = p->streams, W = p->width, N = n * W, back = (p->taps - 1) * p->dilation;
    float *kn = scratch, *u = scratch + N;
    const float root = 1 / sqrtf((float)W);
    for (unsigned t = 0; t < T; ++t) {
        const unsigned at = position + t;
        float *h = H + (size_t)t * N, *un = ring + (size_t)(at % p->ring) * N;
        const float *v = value + (size_t)t * W;
        for (unsigned s = 0; s < n; ++s) {
            tech_rms(key + (size_t)t * N + s * W, W, key_norm + s * W, p->eps, kn + s * W);
            tech_rms(h + s * W, W, query_norm + s * W, p->eps, u + s * W);  // qn, overwritten by u below
            float a = tech_dot(kn + s * W, u + s * W, W) * root;
            a = (float)((a > 0) - (a < 0)) * sqrtf(fmaxf(fabsf(a), 1e-6f));
            const float gate = 1 / (1 + expf(-a));
            for (unsigned i = 0; i < W; i += 4) vst1q_f32(u + s * W + i, vmulq_n_f32(vld1q_f32(v + i), gate));
            tech_rms(u + s * W, W, conv_norm + s * W, p->eps, un + s * W);
        }
        for (unsigned c = 0; c < N; c += 4) {
            float32x4_t y = vmulq_f32(vld1q_f32(conv + (size_t)(p->taps - 1) * N + c), vld1q_f32(un + c));
            for (unsigned j = 0; j + 1 < p->taps; ++j) {
                const unsigned distance = back - j * p->dilation;
                if (at < distance) continue;
                y = vfmaq_f32(y, vld1q_f32(conv + (size_t)j * N + c), vld1q_f32(ring + (size_t)((at - distance) % p->ring) * N + c));
            }
            vst1q_f32(h + c, vaddq_f32(vaddq_f32(vld1q_f32(h + c), vld1q_f32(u + c)), tech_silu(y)));
        }
    }
}
