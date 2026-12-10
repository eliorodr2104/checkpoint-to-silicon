// The PLE sidecar stores layer extents at block boundaries, then one SHA-256 per block.
// An authenticated index permits reading only the table blocks selected by the token hashes.
#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define NGRAM_FILE_BLOCK 16384
#define NGRAM_DIGEST_BYTES CC_SHA256_DIGEST_LENGTH
#define NGRAM_PUBLISHED_ROUND 64
#define NGRAM_PUBLISHED_TOKENS 16
#define NGRAM_PLE_BF16 1
#define NGRAM_PLE_INT8 2
#define NGRAM_PLE_INT4 3
#define NGRAM_PLE_INT6 4
// A mixed extent stores a width map, then groups of rows. Every group has one row format below and fills whole blocks.
#define NGRAM_PLE_MIXED 5
// Row formats only a mixed extent offers: 3-bit signed samples, and five base-3 digits (trits) per byte.
#define NGRAM_PLE_INT3 6
#define NGRAM_PLE_TERNARY 7
#define NGRAM_MIXED_HEADER_BYTES 12
#define NGRAM_COMPACT_MAX_WIDTH 128
#define NGRAM_COMPACT_TAG_BYTES 4

static inline unsigned ngram_packed_bits(unsigned format)
{
    switch (format) {
    case NGRAM_PLE_INT8: return 8;
    case NGRAM_PLE_INT6: return 6;
    case NGRAM_PLE_INT4: return 4;
    case NGRAM_PLE_INT3: return 3;
    default: return 0;
    }
}

// A mixed extent's row formats in order of increasing record size (and, for a plan, of rising precision).
#define NGRAM_MIXED_LADDER 5
static inline unsigned ngram_mixed_ladder(unsigned i)
{
    static const unsigned char ladder[NGRAM_MIXED_LADDER] = {NGRAM_PLE_TERNARY, NGRAM_PLE_INT3, NGRAM_PLE_INT4,
                                                             NGRAM_PLE_INT6, NGRAM_PLE_INT8};
    return i < NGRAM_MIXED_LADDER ? ladder[i] : 0;
}

static inline unsigned ngram_format_from_bits(unsigned bits)
{
    switch (bits) {
    case 8: return NGRAM_PLE_INT8;
    case 6: return NGRAM_PLE_INT6;
    case 4: return NGRAM_PLE_INT4;
    default: return 0;
    }
}

// The compact formats store a two-byte FP16 scale followed by signed samples (LSB first) or, for ternary, trit bytes.
static inline unsigned ngram_record_bytes(unsigned format, unsigned row_bytes)
{
    if (format == NGRAM_PLE_BF16) return row_bytes;
    const unsigned bits = ngram_packed_bits(format);
    if ((!bits && format != NGRAM_PLE_TERNARY) || !row_bytes || row_bytes > NGRAM_COMPACT_MAX_WIDTH * sizeof(uint16_t) ||
        row_bytes % (4 * sizeof(uint16_t))) return 0;
    const unsigned count = row_bytes / sizeof(uint16_t);
    return 2 + (bits ? (count * bits + 7) / 8 : (count + 4) / 5);
}

// Mixed extent: block 0 starts with "PLMX", the group row count and the group count (LE32 each), then one format byte
// per group, spilling into later blocks that each end with the compact tag. Group g then starts at block first[g].
static inline uint64_t ngram_mixed_header_blocks(uint64_t groups)
{
    const uint64_t room = NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES;
    return (NGRAM_MIXED_HEADER_BYTES + groups + room - 1) / room;
}

static inline bool ngram_mixed_format_ok(unsigned format)
{
    for (unsigned i = 0; i < NGRAM_MIXED_LADDER; ++i)
        if (format == ngram_mixed_ladder(i)) return true;
    return false;
}

// Returns the extent's block count, or 0 for an invalid width map, geometry or a count beyond 32 bits.
// first (optional) receives each group's first block, header included.
static inline uint64_t ngram_mixed_layout(const unsigned char *formats, uint64_t groups, uint64_t rows,
                                          unsigned group_rows, unsigned row_bytes, uint32_t *first)
{
    if (!groups || !group_rows || groups != rows / group_rows + (rows % group_rows != 0)) return 0;
    uint64_t blocks = ngram_mixed_header_blocks(groups);
    for (uint64_t g = 0; g < groups; ++g) {
        const unsigned record = ngram_mixed_format_ok(formats[g]) ? ngram_record_bytes(formats[g], row_bytes) : 0;
        if (!record || blocks > UINT32_MAX) return 0;
        const uint64_t slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / record;
        const uint64_t n = g + 1 == groups && rows % group_rows ? rows % group_rows : group_rows;
        if (first) first[g] = (uint32_t)blocks;
        blocks += (n + slots - 1) / slots;
    }
    return blocks <= UINT32_MAX ? blocks : 0;
}

static inline uint64_t ngram_extent_bytes(unsigned format, uint64_t rows, unsigned row_bytes)
{
    const unsigned record = ngram_record_bytes(format, row_bytes);
    if (!record) return 0;
    if (format == NGRAM_PLE_BF16) return rows <= INT64_MAX / record ? rows * record : 0;
    const unsigned slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / record;
    const uint64_t blocks = rows / slots + (rows % slots != 0);
    return blocks <= INT64_MAX / NGRAM_FILE_BLOCK ? blocks * NGRAM_FILE_BLOCK : 0;
}

static inline size_t ngram_index_bytes(uint64_t payload)
{
    if (!payload || payload % NGRAM_FILE_BLOCK || payload > INT64_MAX) return 0;
    const uint64_t bytes = payload / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES;
    return bytes <= SIZE_MAX && bytes <= INT64_MAX - payload ? (size_t)bytes : 0;
}

static inline bool ngram_read_all(int fd, void *memory, size_t length, off_t at)
{
    unsigned char *p = memory;
    while (length) {
        const ssize_t got = pread(fd, p, length, at);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        p += got, at += got, length -= (size_t)got;
    }
    return true;
}

static inline bool ngram_file_size(int fd, uint64_t payload, size_t index)
{
    struct stat status;
    return index && !fstat(fd, &status) && S_ISREG(status.st_mode) && status.st_size == (off_t)(payload + index);
}

static inline bool ngram_read_index(int fd, uint64_t payload, size_t index,
                                    const unsigned char expected[NGRAM_DIGEST_BYTES], unsigned char *digests)
{
    if (!ngram_file_size(fd, payload, index)) return false;
    // The digest index is sequential. The smaller payload block size serves random row lookups.
    const size_t window = index < (1u << 20) ? index : (1u << 20);
    unsigned char digest[NGRAM_DIGEST_BYTES];
    unsigned char *scratch = digests ? NULL : malloc(window);
    if (!digests && !scratch) return false;
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    for (size_t at = 0; at < index;) {
        const size_t chunk = index - at < window ? index - at : window;
        unsigned char *next = digests ? digests + at : scratch;
        if (!ngram_read_all(fd, next, chunk, (off_t)(payload + at))) {
            free(scratch);
            return false;
        }
        CC_SHA256_Update(&hash, next, (CC_LONG)chunk);
        at += chunk;
    }
    free(scratch);
    CC_SHA256_Final(digest, &hash);
    return !memcmp(expected, digest, sizeof(digest));
}

static inline bool ngram_decode_digest(const char *hex, unsigned char digest[NGRAM_DIGEST_BYTES])
{
    for (unsigned i = 0; i < NGRAM_DIGEST_BYTES; ++i) {
        const char *digits = "0123456789abcdef";
        const char *hi = *hex ? strchr(digits, *hex++) : NULL;
        const char *lo = *hex ? strchr(digits, *hex++) : NULL;
        if (!hi || !lo) return false;
        digest[i] = (unsigned char)((hi - digits) * 16 + (lo - digits));
    }
    return true;
}
