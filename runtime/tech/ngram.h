// Hashed n-gram embedding run-time kernels and the table's row service. See src/reference/tech_ngram.h
// for the reference arithmetic. Per token: ngram_hash_rows (16 row ids from the id and its context), the row
// service reads those rows from the table file, ngram_widen (BF16 rows to FP32), the driver's products key and value,
// then ngram_mix adds the injection to the streams. An accepted token determines its row IDs before the forward.
// The optional driver starts one layer ahead during accepted one-token decode.
#pragma once

#include <dispatch/dispatch.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/types.h>

#include "ngram_hash.h"

// rows [T][(order - 1) heads_per]; context [order - 1] moves on with each validated vocabulary id.
static void ngram_hash_rows(const struct ngram_hash_p *h, uint32_t *context, const uint32_t *ids, unsigned T,
                            uint64_t *rows);

// The row service concatenates consecutive logical row ranges without copying their files and opens each pathname
// once. Read blocks are aligned relative to each extent, and a final partial block stops at its boundary. `align`
// is a multiple of row_bytes and 4096. Rows sharing a block cost one pread per round of at most NGRAM_ROUND rows.
#define NGRAM_ROUND 4096
struct ngram_part { const char *path; off_t offset; uint64_t rows; };
struct ngram_table {
    struct ngram_extent {
        int fd;
        bool owns_fd;
        off_t offset;
        uint64_t first, end;
        unsigned group_rows;                 // mixed tables only: rows per group, each group's format and first block
        unsigned char *group_format;
        uint32_t *group_block;
    } *extents;
    unsigned extent_count;
    uint64_t rows;
    unsigned row_bytes, align, round, format;
    unsigned char *digests;                  // authenticated block index, only for published tables
    unsigned char *blocks;                   // round blocks of align bytes
    struct ngram_entry { uint64_t row; uint32_t index, slot, offset; unsigned format; } *entries;
    struct ngram_read { int fd; off_t offset; unsigned bytes, format; } *reads;
    ssize_t *got;                            // per slot: the bytes read
    dispatch_group_t group;                  // ngram_fetch_async
    uint64_t *pending;                       // its copy of the row ids
    _Atomic int failed;
    struct { uint64_t rows, reads, bytes; double ms; } stats;
};
static bool ngram_open_parts(struct ngram_table *t, const struct ngram_part *parts, unsigned count, unsigned row_bytes,
                             unsigned align);
static bool ngram_open(struct ngram_table *t, const char *path, off_t base, uint64_t rows, unsigned row_bytes,
                       unsigned align);
static bool ngram_fetch(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out);  // out [n][row_bytes]
static void ngram_fetch_async(struct ngram_table *t, const uint64_t *rows, unsigned n, void *out);
static void ngram_fetch_compact_async(struct ngram_table *t, const uint64_t *rows, unsigned n, float *out);  // out [n][row_bytes / 2]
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
