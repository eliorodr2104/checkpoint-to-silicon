// Hashed n-gram embedding run-time kernels and the table's row service. See src/reference/tech_ngram.h
// for the reference arithmetic. Per token: ngram_hash_rows (16 row ids from the id and its context), the row
// service reads those rows from the table file, ngram_widen (BF16 rows to FP32), the driver's products key and value,
// then ngram_mix adds the injection to the streams. The ids of a prompt are known before the forward starts, so the
// driver issues ngram_fetch_async for them first and waits only at the injecting layer; in decode the next token's
// rows are read while the layers before it run.
#pragma once

#include <dispatch/dispatch.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/types.h>

#define NGRAM_MAX_ORDER 4
#define NGRAM_MAX_HEADS 32
struct ngram_hash_p {
    unsigned order, heads_per;
    uint32_t eos;
    uint64_t multiplier[NGRAM_MAX_ORDER], size[NGRAM_MAX_HEADS], offset[NGRAM_MAX_HEADS];
};
// rows [T][(order - 1) heads_per]; context [order - 1] (start: all eos) moves on with each id.
static void ngram_hash_rows(const struct ngram_hash_p *h, uint32_t *context, const uint32_t *ids, unsigned T,
                            uint64_t *rows);

// The row service: rows of row_bytes at `base` (a multiple of align) in a file read with pread and F_NOCACHE in blocks
// of `align` bytes (a multiple of row_bytes and of the device's 4 KB; buffers page-aligned): a batch of rows is sorted,
// rows sharing a block cost one read, the reads run on the global concurrent queue (the SSD wants queue depth), at most
// NGRAM_ROUND rows per round.
#define NGRAM_ROUND 4096
struct ngram_table {
    int fd;
    off_t base;
    uint64_t rows;
    unsigned row_bytes, align;
    unsigned char *blocks;                   // NGRAM_ROUND blocks of align bytes
    struct ngram_entry { uint64_t row; uint32_t index, slot; } *entries;
    uint64_t *block_of;                      // per slot: the block read into it
    ssize_t *got;                            // per slot: the bytes read
    dispatch_group_t group;                  // ngram_fetch_async
    uint64_t *pending;                       // its copy of the row ids
    _Atomic int failed;
    struct { uint64_t rows, reads, bytes; double ms; } stats;
};
static bool ngram_open(struct ngram_table *t, const char *path, off_t base, uint64_t rows, unsigned row_bytes,
                       unsigned align);
static bool ngram_fetch(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out);  // out [n][row_bytes]
static void ngram_fetch_async(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out);
static bool ngram_wait(struct ngram_table *t);  // false: a read failed
static void ngram_close(struct ngram_table *t);

static void ngram_widen(const uint16_t *bf16, size_t count, float *out);

// The injection: H [T][streams width] += u + SiLU(dilated causal conv of RMSNorm(u)), from key [T][streams width] and
// value [T][width] (the products of the gathered rows). conv [taps][streams width]; ring [ring][streams width] holds
// RMSNorm(u) by position (ring > (taps - 1) dilation). scratch: 2 streams width floats.
struct ngram_p { unsigned streams, width, taps, dilation, ring; float eps; };
static void ngram_mix(const struct ngram_p *p, const float *key_norm, const float *query_norm, const float *conv_norm,
                      const float *conv, float *ring, unsigned position, const float *key, const float *value, unsigned T,
                      float *H, float *scratch);
