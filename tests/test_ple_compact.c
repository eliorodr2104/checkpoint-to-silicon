#include "../runtime/tech/ngram.c"
#include "../src/frontend/ple.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>

enum { WIDTH = 128, FIRST = 260, SECOND = 5, RAW_BYTES = WIDTH * sizeof(uint16_t) };

// Keep the arithmetic oracle independent of both packing and unpacking.
static float value(unsigned row, unsigned i)
{
    if (!row) return 0;
    const int signed_row = (int)(row % 13 + 1);
    if (!i) return -127.f / signed_row;
    return (float)((int)((i * (row + 3)) % 253) - 126) / signed_row;
}

static float widen_source(uint16_t value)
{
    const uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static float expect(const uint16_t *row, unsigned i, unsigned bits)
{
    const double limit = (1u << (bits - 1)) - 1;
    const double peak = fabs(widen_source(row[0]));
    if (!peak) return 0;
    const float scale = (float)(_Float16)(peak / limit);
    const double source = widen_source(row[i]);
    const double magnitude = fmin(limit, nearbyint(fabs(source / scale)));
    return (float)copysign(magnitude, source) * scale;
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    char source_path[PATH_MAX];
    assert(snprintf(source_path, sizeof(source_path), "%s/ple-source.XXXXXX", argv[1]) < (int)sizeof(source_path));
    int fd = mkstemp(source_path);
    assert(fd >= 0);
    const uint64_t tail = (FIRST * RAW_BYTES + NGRAM_FILE_BLOCK - 1) / NGRAM_FILE_BLOCK * NGRAM_FILE_BLOCK;
    struct ple_bundle_layer layers[] = {{1, 0, FIRST}, {3, tail, SECOND}};
    struct ple_bundle source = {.payload = tail + NGRAM_FILE_BLOCK, .row_bytes = RAW_BYTES,
        .layer_count = 2, .format = NGRAM_PLE_BF16, .layers = layers};
    source.bytes = source.payload + ngram_index_bytes(source.payload);
    assert(!ftruncate(fd, (off_t)source.bytes));
    uint16_t input[FIRST + SECOND][WIDTH];
    for (unsigned row = 0; row < FIRST + SECOND; ++row)
        for (unsigned i = 0; i < WIDTH; ++i) input[row][i] = bfloat16_bits(value(row, i));
    assert(pwrite(fd, input, FIRST * RAW_BYTES, 0) == FIRST * RAW_BYTES);
    assert(pwrite(fd, input + FIRST, SECOND * RAW_BYTES, tail) == SECOND * RAW_BYTES);
    unsigned char indexes[6 * NGRAM_DIGEST_BYTES];
    unsigned char buffer[NGRAM_FILE_BLOCK];
    for (off_t at = 0; at < (off_t)source.payload; at += NGRAM_FILE_BLOCK) {
        const uint64_t end = (uint64_t)at < tail ? FIRST * RAW_BYTES : tail + SECOND * RAW_BYTES;
        const unsigned n = end - at < NGRAM_FILE_BLOCK ? (unsigned)(end - at) : NGRAM_FILE_BLOCK;
        assert(ngram_read_all(fd, buffer, n, at));
        CC_SHA256(buffer, n, indexes + at / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES);
    }
    const size_t index_bytes = ngram_index_bytes(source.payload);
    assert(index_bytes == sizeof(indexes) && pwrite(fd, indexes, index_bytes, source.payload) == (ssize_t)index_bytes);
    CC_SHA256(indexes, (CC_LONG)index_bytes, source.digest);
    struct ngram_table table;
    const struct ngram_part original[] = {{source_path, 0, FIRST}, {source_path, tail, SECOND}};
    assert(ngram_open_published(&table, original, 2, RAW_BYTES, 3, source.payload, source.digest));
    const uint64_t raw_row = FIRST;
    uint16_t raw[WIDTH];
    assert(ngram_fetch(&table, &raw_row, 1, raw) && !memcmp(raw, input[FIRST], sizeof(raw)));
    ngram_close(&table);
    const unsigned widths[] = {4, 6, 8}, slots[] = {248, 167, 126};
    for (unsigned k = 0; k < sizeof(widths) / sizeof(*widths); ++k) {
        const unsigned bits = widths[k], boundary = slots[k];
        const unsigned format = ngram_format_from_bits(bits);
        const float peak = ((1u << (bits - 1)) - 1) * 0.5f;
        const float ties[] = {peak, 0.25f, 0.75f, 1.25f, -0.25f, -0.75f, -1.25f, -peak};
        const float rounded[] = {peak, 0, 1, 1, 0, -1, -1, -peak};
        uint16_t tied[8];
        unsigned char encoded[2 + 8];
        float actual_ties[8];
        for (unsigned i = 0; i < 8; ++i) tied[i] = bfloat16_bits(ties[i]);
        assert(!ngram_pack_row(tied, format, 0, encoded) && !ngram_pack_row(tied, format, 5, encoded));
        assert(!ngram_pack_row(tied, format, 132, encoded) && !ngram_unpack_row(encoded, format, 132, actual_ties));
        assert(!ngram_unpack_row(encoded, format, 0, actual_ties) && !ngram_unpack_row(encoded, format, 5, actual_ties));
        assert(ngram_pack_row(tied, format, 8, encoded) && ngram_unpack_row(encoded, format, 8, actual_ties));
        for (unsigned i = 0; i < 8; ++i) assert(actual_ties[i] == rounded[i]);
        char path[PATH_MAX], digest[65], actual[65];
        assert(snprintf(path, sizeof(path), "%s.q%u", source_path, bits) < (int)sizeof(path));
        const struct ple_bundle target = compact_ple_bundle(&source, fd, path, bits, digest);
        sha256_file(path, actual);
        assert(!strcmp(digest, actual) && target.layers[1].offset == (uint64_t)(FIRST / boundary + 1) * NGRAM_FILE_BLOCK);
        const struct ngram_part parts[] = {{path, 0, FIRST}, {path, target.layers[1].offset, SECOND}};
        assert(ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target.payload, target.digest, target.format));
        const uint64_t rows[] = {FIRST, boundary, boundary - 1, 0, FIRST + SECOND - 1, boundary};
        float output[sizeof(rows) / sizeof(*rows)][WIDTH];
        assert(ngram_fetch_compact(&table, rows, sizeof(rows) / sizeof(*rows), output[0]));
        assert(table.stats.rows == sizeof(rows) / sizeof(*rows));
        for (size_t r = 0; r < sizeof(rows) / sizeof(*rows); ++r)
            for (unsigned i = 0; i < WIDTH; ++i) assert(output[r][i] == expect(input[rows[r]], i, bits));
        const uint64_t beyond = FIRST + SECOND;
        assert(!ngram_fetch_compact(&table, &beyond, 1, output[0]));
        if (bits != 8) {  // INT4 and INT6 have the same physical extent sizes on this fixture.
            struct ngram_table wrong;
            const unsigned other = bits == 4 ? NGRAM_PLE_INT6 : NGRAM_PLE_INT4;
            assert(ngram_open_published_format(&wrong, parts, 2, RAW_BYTES, 3, target.payload, target.digest, other));
            assert(!ngram_fetch_compact(&wrong, rows, 1, output[0]));
            ngram_close(&wrong);
        }
        const int corrupt = open(path, O_WRONLY);
        const unsigned char changed = 0xFF;
        assert(corrupt >= 0 && pwrite(corrupt, &changed, 1, NGRAM_FILE_BLOCK + 1) == 1 && !close(corrupt));
        assert(!ngram_fetch_compact(&table, rows + 1, 1, output[0]));
        ngram_close(&table);
        free(target.layers);
        assert(!unlink(path));
    }
    assert(!close(fd) && !unlink(source_path));
    puts("INT4, INT6 and INT8 PLE: ties-to-even, independent row oracle, block boundaries, wrong codec and corrupt-block rejection");
}
