// Hashed n-gram embedding run-time kernels and row service (ngram.h).
// Read rows with pread and F_NOCACHE on the global queue, as for streamed experts. Duplicate rows within a
// prompt are read once. The service does not keep a persistent row cache.
#include "ngram.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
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

static bool ngram_open(struct ngram_table *t, const char *path, off_t base, uint64_t rows, unsigned row_bytes,
                       unsigned align)
{
    memset(t, 0, sizeof(*t));
    t->fd = -1;
    if (!row_bytes || align % row_bytes || align % 4096 || base % align) return false;
    t->fd = open(path, O_RDONLY);
    if (t->fd < 0 || fcntl(t->fd, F_NOCACHE, 1) || lseek(t->fd, 0, SEEK_END) < base + (off_t)(rows * row_bytes)) {
        if (t->fd >= 0) close(t->fd);
        t->fd = -1;
        return false;
    }
    t->base = base, t->rows = rows, t->row_bytes = row_bytes, t->align = align;
    void *blocks = mmap(NULL, (size_t)NGRAM_ROUND * align, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    t->entries = malloc(NGRAM_ROUND * sizeof(*t->entries)), t->block_of = malloc(NGRAM_ROUND * sizeof(*t->block_of));
    t->got = malloc(NGRAM_ROUND * sizeof(*t->got));
    t->group = dispatch_group_create();
    if (blocks == MAP_FAILED || !t->entries || !t->block_of || !t->got) return ngram_close(t), false;
    t->blocks = blocks;
    return true;
}

static void ngram_close(struct ngram_table *t)
{
    if (t->group) dispatch_group_wait(t->group, DISPATCH_TIME_FOREVER);
    if (t->blocks) munmap(t->blocks, (size_t)NGRAM_ROUND * t->align);
    if (t->fd >= 0) close(t->fd);
    free(t->entries), free(t->block_of), free(t->got), free(t->pending);
    memset(t, 0, sizeof(*t));
    t->fd = -1;
}

static int entry_order(const void *a, const void *b)
{
    const uint64_t x = ((const struct ngram_entry *)a)->row, y = ((const struct ngram_entry *)b)->row;
    return (x > y) - (x < y);
}

static bool ngram_fetch(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out)
{
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (unsigned r0 = 0; r0 < n; r0 += NGRAM_ROUND) {
        const unsigned m = n - r0 < NGRAM_ROUND ? n - r0 : NGRAM_ROUND;
        struct ngram_entry *e = t->entries;
        for (unsigned i = 0; i < m; ++i) {
            if (rows[r0 + i] >= t->rows) return false;
            e[i] = (struct ngram_entry){rows[r0 + i], r0 + i, 0};
        }
        qsort(e, m, sizeof(*e), entry_order);
        unsigned blocks = 0;
        for (unsigned i = 0; i < m; ++i) {
            const uint64_t block = ((uint64_t)t->base + e[i].row * t->row_bytes) / t->align;
            if (!blocks || t->block_of[blocks - 1] != block) t->block_of[blocks++] = block;
            e[i].slot = blocks - 1;
        }
        // The blocks are 16 KB-page aligned buffers; reads past the end of the file come back short (checked below).
        unsigned char *buffer = t->blocks;
        const int fd = t->fd;
        const unsigned align = t->align;
        uint64_t *block_of = t->block_of;
        ssize_t *got = t->got;
        dispatch_apply(blocks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            got[i] = pread(fd, buffer + i * align, align, (off_t)(block_of[i] * align));
        });
        for (unsigned i = 0; i < m; ++i) {
            const uint64_t at = (uint64_t)t->base + e[i].row * t->row_bytes - t->block_of[e[i].slot] * t->align;
            if (t->got[e[i].slot] < (ssize_t)(at + t->row_bytes)) return false;
            memcpy((unsigned char *)out + (size_t)e[i].index * t->row_bytes, t->blocks + (size_t)e[i].slot * t->align + at,
                   t->row_bytes);
        }
        t->stats.reads += blocks, t->stats.bytes += (uint64_t)blocks * t->align;
    }
    t->stats.rows += n, t->stats.ms += (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6;
    return true;
}

static void ngram_fetch_async(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out)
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
        if (!ngram_fetch(t, t->pending, n, out)) t->failed = 1;
    });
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
    for (size_t i = 0; i < count; i += 8) {
        const uint16x8_t v = vld1q_u16(bf16 + i);
        vst1q_f32(out + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
        vst1q_f32(out + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)));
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
