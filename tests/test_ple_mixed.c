// Mixed-width PLE tables: planner, writer, runtime row service and integrity on a small synthetic BF16 table.
#include "../runtime/tech/ngram.c"
#include "../src/common/util.h"
#include "../src/frontend/ple.h"
#include "../src/reference/ple_bundle.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <sys/wait.h>

// A group of 992 rows is 4.0 INT4, 5.9 INT6 or 7.9 INT8 blocks, so group padding stays small.
enum { WIDTH = 128, FIRST = 6 * 992 + 400, SECOND = 2 * 992 + 500, ROWS = FIRST + SECOND, GROUP = 992, RAW_BYTES = WIDTH * sizeof(uint16_t) };

// What the previous release wrote for the uniform tables of this fixture (INT4, INT6, INT8).
static const char *const UNIFORM_SHA256[3] = {
    "9f64335a2798ece88c7d0088592154b57596f996e8b39feded528bb634477beb",
    "56bf82a013254c4b81dcc6b26c682e07dadc62237d161d443f7e7cc63d677beb",
    "77c3c0ca2291f7aa95be19b545b151bd85d52b21f38b0c2fdf1ecbeef0b12edf"};

static uint32_t mix(uint32_t x)
{
    x ^= x >> 16, x *= 0x7feb352dU, x ^= x >> 15, x *= 0x846ca68bU, x ^= x >> 16;
    return x;
}

// Flat rows, except every third group has three large outliers that make the narrow widths lose more.
static float value(unsigned row, unsigned i)
{
    const float x = (float)(mix(row * 977u + i * 131u + 7u) % 2001u) / 1000.f - 1.f;
    return (row / GROUP) % 3 == 0 && (i == 3 || i == 40 || i == 99) ? (x < 0 ? -10.f : 10.f) : x;
}

static float widen(uint16_t v)
{
    const uint32_t bits = (uint32_t)v << 16;
    float r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}

// An oracle independent of the packing code: the row's peak sets an FP16 scale and values round half to even.
static float expect(const uint16_t *row, unsigned i, unsigned bits)
{
    const double limit = (1u << (bits - 1)) - 1;
    double peak = 0;
    for (unsigned k = 0; k < WIDTH; ++k) peak = fmax(peak, fabs(widen(row[k])));
    if (!peak) return 0;
    const float scale = (float)(_Float16)(peak / limit);
    const double source = widen(row[i]);
    return (float)copysign(fmin(limit, nearbyint(fabs(source / scale))), source) * scale;
}

struct fixture {
    uint16_t (*rows)[WIDTH];
    struct ple_bundle source;
    int fd;
    char path[PATH_MAX];
    uint64_t tail;
};

static void make_source(struct fixture *f, const char *directory)
{
    assert(snprintf(f->path, sizeof(f->path), "%s/ple-mixed.XXXXXX", directory) < (int)sizeof(f->path));
    f->fd = mkstemp(f->path);
    assert(f->fd >= 0);
    f->tail = (FIRST * (uint64_t)RAW_BYTES + NGRAM_FILE_BLOCK - 1) / NGRAM_FILE_BLOCK * NGRAM_FILE_BLOCK;
    const uint64_t second = (SECOND * (uint64_t)RAW_BYTES + NGRAM_FILE_BLOCK - 1) / NGRAM_FILE_BLOCK * NGRAM_FILE_BLOCK;
    struct ple_bundle_layer *layers = malloc(2 * sizeof(*layers));
    layers[0] = (struct ple_bundle_layer){1, 0, FIRST}, layers[1] = (struct ple_bundle_layer){3, f->tail, SECOND};
    f->source = (struct ple_bundle){.payload = f->tail + second, .row_bytes = RAW_BYTES, .layer_count = 2,
                                    .format = NGRAM_PLE_BF16, .layers = layers};
    f->source.bytes = f->source.payload + ngram_index_bytes(f->source.payload);
    assert(!ftruncate(f->fd, (off_t)f->source.bytes));
    f->rows = malloc(ROWS * sizeof(*f->rows));
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned i = 0; i < WIDTH; ++i) f->rows[r][i] = bfloat16_bits(value(r, i));
    assert(pwrite(f->fd, f->rows, FIRST * RAW_BYTES, 0) == FIRST * RAW_BYTES);
    assert(pwrite(f->fd, f->rows + FIRST, SECOND * RAW_BYTES, (off_t)f->tail) == SECOND * RAW_BYTES);
    const size_t index_bytes = ngram_index_bytes(f->source.payload);
    unsigned char *indexes = malloc(index_bytes), buffer[NGRAM_FILE_BLOCK];
    for (uint64_t at = 0; at < f->source.payload; at += NGRAM_FILE_BLOCK) {
        const uint64_t end = at < f->tail ? FIRST * (uint64_t)RAW_BYTES : f->tail + SECOND * (uint64_t)RAW_BYTES;
        const unsigned n = end - at < NGRAM_FILE_BLOCK ? (unsigned)(end - at) : NGRAM_FILE_BLOCK;
        assert(ngram_read_all(f->fd, buffer, n, (off_t)at));
        CC_SHA256(buffer, n, indexes + at / NGRAM_FILE_BLOCK * NGRAM_DIGEST_BYTES);
    }
    assert(pwrite(f->fd, indexes, index_bytes, (off_t)f->source.payload) == (ssize_t)index_bytes);
    CC_SHA256(indexes, (CC_LONG)index_bytes, f->source.digest);
    free(indexes);
}

// The first three groups of layer 1 are hot, 20 touches per row. Layer 3 is never touched.
static uint64_t *hot_touches(void *context, const struct ple_bundle_layer *layer, size_t *count)
{
    (void)context;
    *count = layer->layer == 1 ? 3 * GROUP * 20 : 0;
    uint64_t *rows = malloc(*count * sizeof(*rows) + 1);
    for (size_t i = 0; i < *count; ++i) rows[i] = i / 20;
    return rows;
}

static unsigned bits_of(unsigned char format) { return ngram_packed_bits(format); }

static struct ngram_part part_of(const char *path, const struct ple_bundle *b, unsigned l)
{
    return (struct ngram_part){path, (off_t)b->layers[l].offset, l ? SECOND : FIRST};
}

// Bytes of the finished sidecar's payload implied by the plan: headers plus every group's whole blocks.
static double plan_bytes(const struct ple_mixed_plan *plan)
{
    double bytes = 0;
    for (unsigned l = 0; l < plan->layer_count; ++l) {
        const struct ple_mixed_layer *layer = plan->layers + l;
        bytes += (double)ngram_mixed_header_blocks(layer->groups) * NGRAM_FILE_BLOCK;
        for (uint64_t g = 0; g < layer->groups; ++g) {
            const uint64_t n = layer->rows - g * plan->group_rows < plan->group_rows ? layer->rows - g * plan->group_rows
                                                                                       : plan->group_rows;
            const unsigned record = ngram_record_bytes(layer->format[g], RAW_BYTES), slots = (NGRAM_FILE_BLOCK - 4) / record;
            bytes += (double)((n + slots - 1) / slots) * NGRAM_FILE_BLOCK;
        }
    }
    return bytes;
}

static void fill(struct ple_mixed_plan *plan, unsigned char format)
{
    for (unsigned l = 0; l < plan->layer_count; ++l) memset(plan->layers[l].format, format, plan->layers[l].groups);
}

static bool same_plan(const struct ple_mixed_plan *a, const struct ple_mixed_plan *b)
{
    for (unsigned l = 0; l < a->layer_count; ++l)
        if (memcmp(a->layers[l].format, b->layers[l].format, a->layers[l].groups)) return false;
    return a->error_plan == b->error_plan && a->error_int4 == b->error_int4 && a->error_int8 == b->error_int8;
}

static int exits_with_failure(void (*body)(void *), void *argument)
{
    fflush(NULL);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        freopen("/dev/null", "w", stderr);
        body(argument);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}

struct plan_call { const struct ple_bundle *source; int fd; double bits; unsigned group; };
static void make_plan_call(void *context)
{
    const struct plan_call *c = context;
    struct ple_mixed_plan plan;
    ple_mixed_plan_make(&plan, c->source, c->fd, c->bits, c->group, NULL, NULL);
}

static int by_value(const void *a, const void *b)
{
    return (*(const uint64_t *)a > *(const uint64_t *)b) - (*(const uint64_t *)a < *(const uint64_t *)b);
}

static void flip(const char *path, off_t at)
{
    const int fd = open(path, O_RDWR);
    unsigned char byte;
    assert(fd >= 0 && pread(fd, &byte, 1, at) == 1);
    byte ^= 0xFF;
    assert(pwrite(fd, &byte, 1, at) == 1 && !close(fd));
}

int main(int argc, char **argv)
{
    assert(argc == 2 || argc == 3);
    struct fixture f;
    make_source(&f, argv[1]);
    const unsigned widths[3] = {4, 6, 8};
    char uniform_path[3][PATH_MAX];
    struct ple_bundle uniform[3];

    // 1. Uniform tables are unchanged byte for byte.
    for (unsigned k = 0; k < 3; ++k) {
        char digest[65], actual[65];
        assert(snprintf(uniform_path[k], sizeof(uniform_path[k]), "%s.u%u", f.path, widths[k]) < PATH_MAX);
        uniform[k] = compact_ple_bundle(&f.source, f.fd, uniform_path[k], widths[k], digest);
        sha256_file(uniform_path[k], actual);
        assert(!strcmp(digest, actual));
        if (argc == 3) printf("UNIFORM %u %s\n", widths[k], actual);
        else assert(!strcmp(actual, UNIFORM_SHA256[k]));
    }
    if (argc == 3) return 0;

    // 2. The budget rule. At 16 bits every group takes INT8; the all-INT4 size is the floor.
    struct ple_mixed_plan top;
    ple_mixed_plan_make(&top, &f.source, f.fd, 16, GROUP, NULL, NULL);
    for (unsigned l = 0; l < 2; ++l)
        for (uint64_t g = 0; g < top.layers[l].groups; ++g) assert(top.layers[l].format[g] == NGRAM_PLE_INT8);
    assert(top.error_plan == top.error_int8 && top.error_int8 < top.error_int4 && top.layers[0].groups == 7 && top.layers[1].groups == 3);
    const double values = (double)ROWS * WIDTH, ceiling = plan_bytes(&top) * 8 / values;
    fill(&top, NGRAM_PLE_INT4);
    const double floor_bits = plan_bytes(&top) * 8 / values;
    assert(floor_bits > 4 && floor_bits < 4.6 && ceiling > 8);
    struct plan_call low = {&f.source, f.fd, floor_bits * 0.999, GROUP};
    assert(exits_with_failure(make_plan_call, &low));  // below the all-INT4 size
    struct plan_call group_zero = {&f.source, f.fd, 6, 0};
    assert(exits_with_failure(make_plan_call, &group_zero));
    ple_mixed_plan_free(&top);

    struct ple_mixed_plan sweep[2][14];  // uniform importance, then the hot-row touches
    for (unsigned mode = 0; mode < 2; ++mode) {
        for (unsigned k = 0; k < 14; ++k) {
            const double budget = (floor_bits + (ceiling - floor_bits) * k / 13) * 1.0000001;
            struct ple_mixed_plan *p = &sweep[mode][k];
            ple_mixed_plan_make(p, &f.source, f.fd, budget, GROUP, mode ? hot_touches : NULL, NULL);
            assert(plan_bytes(p) <= budget / 8 * values);
            if (!k) continue;
            const struct ple_mixed_plan *before = &sweep[mode][k - 1];
            assert(p->error_plan <= before->error_plan && plan_bytes(p) >= plan_bytes(before));
            for (unsigned l = 0; l < 2; ++l)
                for (uint64_t g = 0; g < p->layers[l].groups; ++g)
                    assert(bits_of(p->layers[l].format[g]) >= bits_of(before->layers[l].format[g]));
        }
        assert(sweep[mode][0].error_plan <= sweep[mode][0].error_int4 && sweep[mode][13].error_plan == sweep[mode][13].error_int8);
        assert(sweep[mode][0].error_plan > sweep[mode][13].error_plan);
        assert(sweep[mode][5].groups_by_format[0] + sweep[mode][5].groups_by_format[1] + sweep[mode][5].groups_by_format[2] == 10);
    }
    // The error of INT4 is the same weighted average a width-by-width tally gives, so the uniform plans bracket it.
    assert(sweep[0][0].error_int4 == sweep[0][13].error_int4 && sweep[1][0].touches == 3 * GROUP * 20 && !sweep[0][0].touches);

    // Importance: group 1 of layer 1 is flat but hot, group 3 is cold with outliers. Uniform importance upgrades the
    // outlier groups first. Twenty touches per row turn the hot group's weight above them.
    unsigned hot_wins = 0;
    for (unsigned k = 1; k < 13; ++k) {
        const struct ple_mixed_plan *u = &sweep[0][k], *h = &sweep[1][k];
        if (bits_of(h->layers[0].format[1]) > bits_of(u->layers[0].format[1])) ++hot_wins;
        assert(bits_of(h->layers[0].format[1]) >= bits_of(h->layers[0].format[4]));  // hot flat group over cold flat group
    }
    assert(hot_wins > 0);

    // 3. Determinism: the same inputs give the same plan and the same bytes.
    const struct ple_mixed_plan *plan = &sweep[1][6];
    struct ple_mixed_plan again;
    ple_mixed_plan_make(&again, &f.source, f.fd, plan->budget_bits, GROUP, hot_touches, NULL);
    assert(same_plan(plan, &again));
    unsigned count[3] = {0};
    for (unsigned l = 0; l < 2; ++l)
        for (uint64_t g = 0; g < plan->layers[l].groups; ++g) ++count[(bits_of(plan->layers[l].format[g]) - 4) / 2];
    assert(count[0] && count[1] + count[2]);  // a genuinely mixed table
    char mixed_path[2][PATH_MAX], digest[2][65], actual[65];
    struct ple_bundle target[2];
    for (unsigned i = 0; i < 2; ++i) {
        assert(snprintf(mixed_path[i], sizeof(mixed_path[i]), "%s.m%u", f.path, i) < PATH_MAX);
        target[i] = compact_ple_bundle_mixed(&f.source, f.fd, mixed_path[i], i ? &again : plan, digest[i]);
    }
    sha256_file(mixed_path[0], actual);
    assert(!strcmp(digest[0], digest[1]) && !strcmp(digest[0], actual) && !memcmp(target[0].digest, target[1].digest, 32));
    assert(target[0].format == NGRAM_PLE_MIXED && target[0].layers[1].offset > 0 &&
           target[0].bytes == (size_t)plan_bytes(plan) + ngram_index_bytes(target[0].payload) &&
           target[0].payload == (uint64_t)plan_bytes(plan) && target[0].bytes < uniform[2].bytes && target[0].bytes > uniform[0].bytes);

    // 4. The runtime row service decodes every row exactly as the codec oracle says for its group's width, and
    // identically to the uniform table of that width.
    struct ngram_table table, ordinary[3];
    const struct ngram_part parts[] = {part_of(mixed_path[0], &target[0], 0), part_of(mixed_path[0], &target[0], 1)};
    assert(ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target[0].payload, target[0].digest, NGRAM_PLE_MIXED));
    uint64_t *rows = malloc(ROWS * sizeof(*rows));
    for (unsigned r = 0; r < ROWS; ++r) rows[r] = ((uint64_t)r * 7919u) % ROWS;  // every row, scattered
    float *out = malloc((size_t)ROWS * WIDTH * sizeof(*out)), *reference[3];
    assert(ngram_fetch_compact(&table, rows, ROWS, out) && table.stats.rows == ROWS);
    for (unsigned k = 0; k < 3; ++k) {
        const struct ngram_part up[] = {part_of(uniform_path[k], &uniform[k], 0), part_of(uniform_path[k], &uniform[k], 1)};
        assert(ngram_open_published_format(&ordinary[k], up, 2, RAW_BYTES, 3, uniform[k].payload, uniform[k].digest,
                                           ngram_format_from_bits(widths[k])));
        reference[k] = malloc((size_t)ROWS * WIDTH * sizeof(float));
        assert(ngram_fetch_compact(&ordinary[k], rows, ROWS, reference[k]));
        ngram_close(&ordinary[k]);
    }
    unsigned seen[3] = {0};
    for (unsigned k = 0; k < ROWS; ++k) {
        const unsigned r = (unsigned)rows[k], l = r >= FIRST, local = l ? r - FIRST : r;
        const unsigned bits = bits_of(plan->layers[l].format[local / GROUP]), w = (bits - 4) / 2;
        ++seen[w];
        for (unsigned i = 0; i < WIDTH; ++i) assert(out[(size_t)k * WIDTH + i] == expect(f.rows[r], i, bits));
        assert(!memcmp(out + (size_t)k * WIDTH, reference[w] + (size_t)k * WIDTH, WIDTH * sizeof(float)));
    }
    assert(seen[0] && seen[1] + seen[2]);
    const uint64_t beyond = ROWS;
    assert(!ngram_fetch_compact(&table, &beyond, 1, out));
    for (unsigned k = 0; k < 3; ++k) free(reference[k]);
    free(out), free(rows);

    // 5. Integrity: the width map and every data block are authenticated by the sealed index.
    const struct ngram_extent *e = &table.extents[0];
    assert(ngram_mixed_header_blocks(6) == 1 && e->group_rows == GROUP && e->group_block[0] == 1 && e->group_format[0] == plan->layers[0].format[0]);
    const uint64_t first_block_row = 0, other_row = GROUP;  // group 0's first data block; group 1's first data block
    ngram_close(&table);
    flip(mixed_path[0], (off_t)target[0].layers[0].offset + NGRAM_FILE_BLOCK + 5);  // inside group 0's first block
    assert(ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target[0].payload, target[0].digest, NGRAM_PLE_MIXED));
    float one[WIDTH];
    assert(!ngram_fetch_compact(&table, &first_block_row, 1, one) && ngram_fetch_compact(&table, &other_row, 1, one));
    ngram_close(&table);
    flip(mixed_path[0], (off_t)target[0].layers[0].offset + NGRAM_FILE_BLOCK + 5);
    flip(mixed_path[0], (off_t)target[0].layers[0].offset + 13);  // the width map
    assert(!ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target[0].payload, target[0].digest, NGRAM_PLE_MIXED));
    flip(mixed_path[0], (off_t)target[0].layers[0].offset + 13);
    flip(mixed_path[0], (off_t)target[0].payload + 3);  // the index itself
    assert(!ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target[0].payload, target[0].digest, NGRAM_PLE_MIXED));
    flip(mixed_path[0], (off_t)target[0].payload + 3);
    assert(ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target[0].payload, target[0].digest, NGRAM_PLE_MIXED));
    ngram_close(&table);
    // A uniform table is not a mixed one, and a mixed one is not a uniform one.
    const struct ngram_part wrong[] = {part_of(uniform_path[0], &uniform[0], 0), part_of(uniform_path[0], &uniform[0], 1)};
    assert(!ngram_open_published_format(&table, wrong, 2, RAW_BYTES, 3, uniform[0].payload, uniform[0].digest, NGRAM_PLE_MIXED));
    assert(!ngram_open_published_format(&table, parts, 2, RAW_BYTES, 3, target[0].payload, target[0].digest, NGRAM_PLE_INT4));
    // An invalid width byte or a group count that does not tile the rows has no layout.
    unsigned char formats[3] = {NGRAM_PLE_INT4, 0xFF, NGRAM_PLE_INT8};
    assert(!ngram_mixed_layout(formats, 3, 2500, 1000, RAW_BYTES, NULL));
    formats[1] = NGRAM_PLE_BF16;
    assert(!ngram_mixed_layout(formats, 3, 2500, 1000, RAW_BYTES, NULL));
    formats[1] = NGRAM_PLE_INT6;
    uint32_t first[3];
    assert(ngram_mixed_layout(formats, 3, 2500, 1000, RAW_BYTES, first) == 1 + 5 + 6 + 4 && first[0] == 1 && first[1] == 6 && first[2] == 12);
    assert(!ngram_mixed_layout(formats, 3, 3500, 1000, RAW_BYTES, NULL) && !ngram_mixed_layout(formats, 2, 2500, 1000, RAW_BYTES, NULL));

    // 6. Calibration touches: the hash rows of the IDs, sorted, against a direct evaluation of the row formula.
    struct ngram_hash_p hash = {.order = 2, .heads_per = 2, .eos = 0, .multiplier = {31, 17}, .size = {101, 103}, .offset = {0, 101}};
    uint32_t id_values[6] = {5, 9, 5, 0, 7, 7};
    struct ple_ids ids = {id_values, 2, 3};
    uint64_t expected[12];
    for (unsigned r = 0, n = 0; r < 2; ++r)
        for (unsigned t = 0; t < 3; ++t) {
            const uint64_t id = id_values[r * 3 + t], context = t ? id_values[r * 3 + t - 1] : hash.eos;
            const uint64_t mixed = id * 31 ^ context * 17;
            expected[n++] = mixed % 101, expected[n++] = 101 + mixed % 103;
        }
    qsort(expected, 12, sizeof(*expected), by_value);
    size_t touched;
    uint64_t *rows_touched = ple_hash_touches(&hash, &ids, &touched);
    assert(touched == 12 && !memcmp(rows_touched, expected, sizeof(expected)));
    free(rows_touched);
    char ids_path[PATH_MAX], ids_hash[65], pin[65];
    assert(snprintf(ids_path, sizeof(ids_path), "%s.ids", f.path) < PATH_MAX);
    FILE *file = fopen(ids_path, "w");
    assert(file && fputs("3 5 9 5\n3 0 7 7\n", file) >= 0 && !fclose(file));
    sha256_file(ids_path, pin);
    sha256_bytes((const uint8_t *)id_values, sizeof(id_values), ids_hash);
    struct ple_ids read = ple_ids_read(ids_path, pin, 10, ids_hash);
    assert(read.count == 2 && read.length == 3 && !memcmp(read.ids, id_values, sizeof(id_values)));
    free(read.ids);
    assert(!unlink(ids_path));

    for (unsigned i = 0; i < 2; ++i) {
        assert(!unlink(mixed_path[i]));
        free(target[i].layers);
    }
    for (unsigned k = 0; k < 3; ++k) {
        assert(!unlink(uniform_path[k]));
        free(uniform[k].layers);
    }
    for (unsigned m = 0; m < 2; ++m)
        for (unsigned k = 0; k < 14; ++k) ple_mixed_plan_free(&sweep[m][k]);
    ple_mixed_plan_free(&again);
    free(f.rows), free(f.source.layers);
    assert(!close(f.fd) && !unlink(f.path));
    puts("mixed PLE: monotone budget rule, hot-row importance, deterministic bytes, exact runtime rows for every group width, "
         "authenticated width map and blocks, uniform tables unchanged");
    return 0;
}
