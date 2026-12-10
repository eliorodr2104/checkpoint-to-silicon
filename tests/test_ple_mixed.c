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
// The low-width checks use groups of 981 rows: 2, 3, 4, 6 and 8 whole blocks at ternary, INT3, INT4, INT6 and INT8.
enum { LOW_GROUP = 981, WIDTH = 128, FIRST = 6 * 992 + 400, SECOND = 2 * 992 + 500, ROWS = FIRST + SECOND, GROUP = 992, RAW_BYTES = WIDTH * sizeof(uint16_t) };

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

// What the previous release wrote for the 4/6/8 mixed tables of the budget sweep: [0][3], [1][6] and [1][11].
static const char *const MIXED_SHA256[3] = {
    "3bf0dcf33bbd67d42750ad35a831a21a643d1b26a43aec7f8b3062c5beb47ef4",
    "f747f27f9c6137519f55251ced1288065d17db139446fd05ddd656d87a5bbe24",
    "5f3850270520595c0eb052aa2b9501d6264c7aed10d5ee855e562fd73a7b43a7"};

static float widen(uint16_t v)
{
    const uint32_t bits = (uint32_t)v << 16;
    float r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}

// An oracle independent of the packing code: the row's peak sets an FP16 scale and values round half to even.
static float expect_n(const uint16_t *row, unsigned count, unsigned i, unsigned bits)
{
    const double limit = (1u << (bits - 1)) - 1;
    double peak = 0;
    for (unsigned k = 0; k < count; ++k) peak = fmax(peak, fabs(widen(row[k])));
    if (!peak) return 0;
    const float scale = (float)(_Float16)fmax(peak / limit, 0x1p-24);  // the codec never stores a scale below the smallest FP16
    const double source = widen(row[i]);
    return (float)copysign(fmin(limit, nearbyint(fabs(source / scale))), source) * scale;
}

static float expect(const uint16_t *row, unsigned i, unsigned bits) { return expect_n(row, WIDTH, i, bits); }

// The ternary row, written independently: four rounds of "scale = mean |x| over the values above scale / 2" from the
// mean, an FP16 scale, then round(|x| / scale) half to even into {0, 1}.
static void ternary_expect(const uint16_t *row, unsigned count, float *out)
{
    double mean = 0, peak = 0, s;
    for (unsigned k = 0; k < count; ++k) mean += fabs(widen(row[k])), peak = fmax(peak, fabs(widen(row[k])));
    s = mean / count;
    for (unsigned round = 0; round < 4; ++round) {
        double sum = 0;
        unsigned n = 0;
        for (unsigned k = 0; k < count; ++k)
            if (fabs(widen(row[k])) > s / 2) sum += fabs(widen(row[k])), ++n;
        if (n) s = sum / n;
    }
    const float scale = peak ? (float)(_Float16)fmax(s, 0x1p-24) : 0;
    for (unsigned i = 0; i < count; ++i) {
        const double x = widen(row[i]);
        out[i] = scale ? (float)copysign(nearbyint(fmin(1, fabs(x / scale))), x) * scale : 0;
    }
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

// Place on the ladder: 0 ternary, 1 INT3, 2 INT4, 3 INT6, 4 INT8. A larger rank is a wider format.
static unsigned rank_of(unsigned char format)
{
    for (unsigned i = 0; i < NGRAM_MIXED_LADDER; ++i)
        if (ngram_mixed_ladder(i) == format) return i;
    assert(!"not a mixed row format");
    return 0;
}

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

// Run body in a child. True when it exited with failure and its stderr contains needle.
static bool fails_with(void (*body)(void *), void *argument, const char *log, const char *needle)
{
    fflush(NULL);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        freopen(log, "w", stderr);
        body(argument);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    char text[512] = {0};
    FILE *file = fopen(log, "r");
    assert(file);
    fread(text, 1, sizeof(text) - 1, file);
    fclose(file);
    return WIFEXITED(status) && WEXITSTATUS(status) != 0 && strstr(text, needle);
}

struct plan_from_call { struct plan_call base; unsigned min_format; };
static void make_plan_from_call(void *context)
{
    const struct plan_from_call *c = context;
    struct ple_mixed_plan plan;
    ple_mixed_plan_make_from(&plan, c->base.source, c->base.fd, c->base.bits, c->base.group, c->min_format, NULL, NULL);
}

static void flip(const char *path, off_t at)
{
    const int fd = open(path, O_RDWR);
    unsigned char byte;
    assert(fd >= 0 && pread(fd, &byte, 1, at) == 1);
    byte ^= 0xFF;
    assert(pwrite(fd, &byte, 1, at) == 1 && !close(fd));
}

// INT3 and ternary rows against independent oracles, and the codec's rejections.
static void codec_checks(const struct fixture *f)
{
    static const unsigned formats[] = {NGRAM_PLE_INT3, NGRAM_PLE_INT4, NGRAM_PLE_INT6, NGRAM_PLE_INT8, NGRAM_PLE_TERNARY};
    assert(ngram_record_bytes(NGRAM_PLE_INT3, RAW_BYTES) == 2 + 48 && ngram_record_bytes(NGRAM_PLE_TERNARY, RAW_BYTES) == 2 + 26);
    assert(ngram_record_bytes(NGRAM_PLE_INT4, RAW_BYTES) == 66 && ngram_record_bytes(NGRAM_PLE_INT6, RAW_BYTES) == 98 &&
           ngram_record_bytes(NGRAM_PLE_INT8, RAW_BYTES) == 130);
    assert(ngram_record_bytes(NGRAM_PLE_INT3, 24) == 2 + 5 && ngram_record_bytes(NGRAM_PLE_TERNARY, 24) == 2 + 3 &&
           ngram_record_bytes(NGRAM_PLE_INT3, 8) == 2 + 2 && ngram_record_bytes(NGRAM_PLE_TERNARY, 8) == 2 + 1);
    assert(!ngram_record_bytes(NGRAM_PLE_TERNARY, 12) && !ngram_record_bytes(NGRAM_PLE_INT3, 2 * (NGRAM_COMPACT_MAX_WIDTH + 4)));
    assert(!ngram_record_bytes(NGRAM_PLE_MIXED, RAW_BYTES) && !ngram_mixed_format_ok(NGRAM_PLE_MIXED) &&
           !ngram_mixed_format_ok(NGRAM_PLE_BF16) && ngram_mixed_format_ok(NGRAM_PLE_INT3) && ngram_mixed_format_ok(NGRAM_PLE_TERNARY));
    assert(!ngram_format_from_bits(3) && !ngram_format_from_bits(2));  // the uniform --ple-bits values are unchanged

    // Rows: random, zero, one large outlier, tiny, rounding ties, negative only, constant, sparse spikes.
    uint16_t rows[8][WIDTH];
    for (unsigned i = 0; i < WIDTH; ++i) {
        rows[0][i] = f->rows[5][i];
        rows[1][i] = 0;
        rows[2][i] = bfloat16_bits(i == 9 ? 1000.f : 0.01f * (float)(i % 7) - 0.03f);
        rows[3][i] = bfloat16_bits(1e-6f * (float)((int)(i % 5) - 2));
        rows[4][i] = bfloat16_bits(i == 0 ? 3.f : (i % 6 == 1 ? 0.5f : i % 6 == 2 ? 1.5f : i % 6 == 3 ? 2.5f : -0.5f * (float)(i % 6)));
        rows[5][i] = bfloat16_bits(-1.f - 0.01f * (float)i);
        rows[6][i] = bfloat16_bits(0.7f);
        rows[7][i] = bfloat16_bits(i % 31 == 0 ? 5.f : 0.f);
    }
    for (unsigned r = 0; r < 8; ++r)
        for (unsigned count = 4; count <= WIDTH; count = count == 4 ? 12 : count == 12 ? 40 : count == 40 ? WIDTH : WIDTH + 1)
            for (unsigned k = 0; k < sizeof(formats) / sizeof(*formats); ++k) {
                const unsigned format = formats[k], record = ngram_record_bytes(format, count * 2);
                unsigned char encoded[2 + NGRAM_COMPACT_MAX_WIDTH + 8], again[sizeof(encoded)];
                float decoded[WIDTH], expected[WIDTH];
                memset(encoded, 0xA5, sizeof(encoded));
                assert(record && ngram_pack_row(rows[r], format, count, encoded) && ngram_unpack_row(encoded, format, count, decoded));
                for (unsigned i = record; i < sizeof(encoded); ++i) assert(encoded[i] == 0xA5);  // nothing past the record
                assert(ngram_pack_row(rows[r], format, count, again) && !memcmp(encoded, again, record));
                if (format == NGRAM_PLE_TERNARY) ternary_expect(rows[r], count, expected);
                else
                    for (unsigned i = 0; i < count; ++i) expected[i] = expect_n(rows[r], count, i, ngram_packed_bits(format));
                for (unsigned i = 0; i < count; ++i) assert(decoded[i] == expected[i]);
                if (format != NGRAM_PLE_TERNARY) continue;
                _Float16 stored;
                memcpy(&stored, encoded, sizeof(stored));
                for (unsigned i = 0; i < count; ++i) assert(decoded[i] == 0 || fabsf(decoded[i]) == (float)stored);
                for (unsigned b = 2; b < record; ++b) assert(encoded[b] <= 242);
                if (count == WIDTH) assert(encoded[record - 1] / 27 == 1 * 3 + 1);  // two unused digits of 1 above 3 real ones
            }

    // Rejections: non-finite values, a peak the FP16 scale cannot hold, a trit byte above 242 and a bad scale.
    uint16_t bad[WIDTH];
    unsigned char encoded[2 + NGRAM_COMPACT_MAX_WIDTH];
    float out[WIDTH];
    memcpy(bad, rows[0], sizeof(bad));
    for (unsigned k = 0; k < 5; ++k) {
        bad[5] = 0x7FC0;
        assert(!ngram_pack_row(bad, formats[k], WIDTH, encoded));
        bad[5] = 0x7F80;
        assert(!ngram_pack_row(bad, formats[k], WIDTH, encoded));
        bad[5] = rows[0][5];
        assert(ngram_pack_row(bad, formats[k], WIDTH, encoded));
        assert(!ngram_pack_row(bad, formats[k], 6, encoded) && !ngram_pack_row(bad, formats[k], 0, encoded));
    }
    bad[0] = bfloat16_bits(70000.f);
    assert(!ngram_pack_row(bad, NGRAM_PLE_TERNARY, WIDTH, encoded));
    bad[0] = bfloat16_bits(3.f * 65504.f + 70000.f);
    assert(!ngram_pack_row(bad, NGRAM_PLE_INT3, WIDTH, encoded));
    assert(ngram_pack_row(rows[0], NGRAM_PLE_TERNARY, WIDTH, encoded));
    encoded[2 + 7] = 243;
    assert(!ngram_unpack_row(encoded, NGRAM_PLE_TERNARY, WIDTH, out));
    encoded[2 + 7] = 242;
    assert(ngram_unpack_row(encoded, NGRAM_PLE_TERNARY, WIDTH, out));
    for (unsigned k = 0; k < 5; ++k) {
        assert(ngram_pack_row(rows[0], formats[k], WIDTH, encoded));
        encoded[1] |= 0x80;  // a negative scale
        assert(!ngram_unpack_row(encoded, formats[k], WIDTH, out));
        encoded[0] = 0, encoded[1] = 0x7C;  // an infinite scale
        assert(!ngram_unpack_row(encoded, formats[k], WIDTH, out));
    }

    // Error rises as the width falls: INT8 < INT6 < INT4 < INT3 < ternary, summed over every fixture row.
    double error[NGRAM_MIXED_LADDER] = {0}, norm = 0;
    for (unsigned r = 0; r < ROWS; ++r) {
        float decoded[WIDTH];
        for (unsigned i = 0; i < WIDTH; ++i) norm += (double)widen(f->rows[r][i]) * widen(f->rows[r][i]);
        for (unsigned k = 0; k < NGRAM_MIXED_LADDER; ++k) {
            assert(ngram_pack_row(f->rows[r], ngram_mixed_ladder(k), WIDTH, encoded) &&
                   ngram_unpack_row(encoded, ngram_mixed_ladder(k), WIDTH, decoded));
            for (unsigned i = 0; i < WIDTH; ++i) error[k] += ((double)widen(f->rows[r][i]) - decoded[i]) * ((double)widen(f->rows[r][i]) - decoded[i]);
        }
    }
    assert(error[4] < error[3] && error[3] < error[2] && error[2] < error[1] && error[1] < error[0] && error[0] < norm);
}

struct low_open { const struct ple_bundle *table; const char *path; };
static bool open_mixed(struct ngram_table *t, const struct low_open *o)
{
    const struct ngram_part parts[] = {part_of(o->path, o->table, 0), part_of(o->path, o->table, 1)};
    return ngram_open_published_format(t, parts, 2, RAW_BYTES, 3, o->table->payload, o->table->digest, NGRAM_PLE_MIXED);
}

// Plans, tables and the row service with the low widths on offer.
static void low_width_checks(struct fixture *f)
{
    const unsigned mins[2] = {NGRAM_PLE_TERNARY, NGRAM_PLE_INT3};
    const double values = (double)ROWS * WIDTH;
    struct ple_mixed_plan top;
    ple_mixed_plan_make_from(&top, &f->source, f->fd, 16, LOW_GROUP, NGRAM_PLE_TERNARY, NULL, NULL);
    for (unsigned l = 0; l < 2; ++l)
        for (uint64_t g = 0; g < top.layers[l].groups; ++g) assert(top.layers[l].format[g] == NGRAM_PLE_INT8);
    const double ceiling = plan_bytes(&top) * 8 / values;
    double floors[3];
    for (unsigned m = 0; m < 3; ++m) {
        fill(&top, m < 2 ? mins[m] : NGRAM_PLE_INT4);
        floors[m] = plan_bytes(&top) * 8 / values;
    }
    assert(floors[0] > 1.6 && floors[0] < floors[1] && floors[1] < floors[2] && floors[1] < 4 && floors[2] > 4);
    ple_mixed_plan_free(&top);

    // The floor and the error message. A budget below 4 bits needs a low width on offer.
    char log[PATH_MAX];
    assert(snprintf(log, sizeof(log), "%s.log", f->path) < PATH_MAX);
    struct plan_from_call under[] = {{{&f->source, f->fd, floors[0] * 0.999, LOW_GROUP}, NGRAM_PLE_TERNARY},
                                     {{&f->source, f->fd, floors[1] * 0.999, LOW_GROUP}, NGRAM_PLE_INT3},
                                     {{&f->source, f->fd, 3.5, LOW_GROUP}, NGRAM_PLE_INT4},
                                     {{&f->source, f->fd, 8, LOW_GROUP}, NGRAM_PLE_INT6}};
    assert(fails_with(make_plan_from_call, &under[0], log, "below the all-ternary size"));
    assert(fails_with(make_plan_from_call, &under[1], log, "below the all-INT3 size"));
    assert(fails_with(make_plan_from_call, &under[2], log, "below the all-INT4 size"));
    assert(fails_with(make_plan_from_call, &under[3], log, "lowest width"));
    struct plan_from_call fits = {{&f->source, f->fd, floors[0] * 1.0001, LOW_GROUP}, NGRAM_PLE_TERNARY};
    make_plan_from_call(&fits);
    assert(!unlink(log));

    // The same hull rule over every offered width: monotone in the budget, within it, deterministic.
    struct ple_mixed_plan sweep[2][2][14];  // floor, importance, budget
    for (unsigned m = 0; m < 2; ++m)
        for (unsigned mode = 0; mode < 2; ++mode) {
            bool below_four = false;
            for (unsigned k = 0; k < 14; ++k) {
                const double budget = (floors[m] + (ceiling - floors[m]) * k / 13) * 1.0000001;
                struct ple_mixed_plan *p = &sweep[m][mode][k];
                ple_mixed_plan_make_from(p, &f->source, f->fd, budget, LOW_GROUP, mins[m], mode ? hot_touches : NULL, NULL);
                assert(p->min_format == mins[m] && plan_bytes(p) <= budget / 8 * values);
                uint64_t tally = 0;
                for (unsigned w = 0; w < NGRAM_MIXED_LADDER; ++w) {
                    tally += p->groups_by_format[w];
                    assert(w >= rank_of(mins[m]) || !p->groups_by_format[w]);
                }
                assert(tally == 10);
                if (budget < 4 && p->groups_by_format[rank_of(mins[m])] && tally > p->groups_by_format[rank_of(mins[m])])
                    below_four = true;  // a genuine mix of widths with a mean under 4 bits
                if (!k) {  // a few upgrades that cost no extra block are free, so not all ten stay at the floor
                    assert(p->groups_by_format[rank_of(mins[m])] >= 8 && p->error_plan <= p->error_floor);
                    continue;
                }
                const struct ple_mixed_plan *before = &sweep[m][mode][k - 1];
                assert(p->error_plan <= before->error_plan && plan_bytes(p) >= plan_bytes(before));
                for (unsigned l = 0; l < 2; ++l)
                    for (uint64_t g = 0; g < p->layers[l].groups; ++g)
                        assert(rank_of(p->layers[l].format[g]) >= rank_of(before->layers[l].format[g]));
            }
            assert(below_four && sweep[m][mode][13].groups_by_format[4] == 10 &&
                   sweep[m][mode][13].error_plan == sweep[m][mode][13].error_int8);
            assert(sweep[m][mode][0].error_floor > sweep[m][mode][0].error_int4 &&
                   sweep[m][mode][0].error_int4 > sweep[m][mode][0].error_int8);
        }
    struct ple_mixed_plan again;
    ple_mixed_plan_make_from(&again, &f->source, f->fd, sweep[0][1][5].budget_bits, LOW_GROUP, NGRAM_PLE_TERNARY, hot_touches, NULL);
    assert(same_plan(&again, &sweep[0][1][5]) && again.error_floor == sweep[0][1][5].error_floor);
    ple_mixed_plan_free(&again);
    for (unsigned m = 0; m < 2; ++m)
        for (unsigned mode = 0; mode < 2; ++mode)
            for (unsigned k = 0; k < 14; ++k) ple_mixed_plan_free(&sweep[m][mode][k]);

    // A table with a group at every width, written twice: the row service gives each row exactly the oracle's
    // decode of its group's format, which is also what the compiler's own pack and unpack give.
    struct ple_mixed_plan all;
    ple_mixed_plan_make_from(&all, &f->source, f->fd, 16, LOW_GROUP, NGRAM_PLE_TERNARY, NULL, NULL);
    for (unsigned l = 0; l < 2; ++l)
        for (uint64_t g = 0; g < all.layers[l].groups; ++g) all.layers[l].format[g] = (unsigned char)ngram_mixed_ladder((l * 3 + g) % 5);
    char path[2][PATH_MAX], digest[2][65], actual[65];
    struct ple_bundle target[2];
    for (unsigned i = 0; i < 2; ++i) {
        assert(snprintf(path[i], sizeof(path[i]), "%s.low%u", f->path, i) < PATH_MAX);
        target[i] = compact_ple_bundle_mixed(&f->source, f->fd, path[i], &all, digest[i]);
    }
    sha256_file(path[0], actual);
    assert(!strcmp(digest[0], digest[1]) && !strcmp(digest[0], actual) && !memcmp(target[0].digest, target[1].digest, 32));
    assert(target[0].payload == (uint64_t)plan_bytes(&all) && target[0].bytes == target[0].payload + ngram_index_bytes(target[0].payload));
    struct low_open o = {&target[0], path[0]};
    struct ngram_table table;
    assert(open_mixed(&table, &o));
    uint64_t *rows = malloc(ROWS * sizeof(*rows));
    float *out = malloc((size_t)ROWS * WIDTH * sizeof(*out));
    for (unsigned r = 0; r < ROWS; ++r) rows[r] = ((uint64_t)r * 7919u) % ROWS;
    assert(ngram_fetch_compact(&table, rows, ROWS, out) && table.stats.rows == ROWS);
    unsigned seen[NGRAM_MIXED_LADDER] = {0};
    for (unsigned k = 0; k < ROWS; ++k) {
        const unsigned r = (unsigned)rows[k], l = r >= FIRST, local = l ? r - FIRST : r, format = all.layers[l].format[local / LOW_GROUP];
        float reference[WIDTH], direct[WIDTH];
        unsigned char encoded[2 + NGRAM_COMPACT_MAX_WIDTH];
        assert(ngram_pack_row(f->rows[r], format, WIDTH, encoded) && ngram_unpack_row(encoded, format, WIDTH, direct));
        if (format == NGRAM_PLE_TERNARY) ternary_expect(f->rows[r], WIDTH, reference);
        else
            for (unsigned i = 0; i < WIDTH; ++i) reference[i] = expect(f->rows[r], i, ngram_packed_bits(format));
        ++seen[rank_of((unsigned char)format)];
        for (unsigned i = 0; i < WIDTH; ++i) assert(out[(size_t)k * WIDTH + i] == reference[i] && reference[i] == direct[i]);
    }
    for (unsigned w = 0; w < NGRAM_MIXED_LADDER; ++w) assert(seen[w]);
    ngram_close(&table);
    free(rows), free(out);

    // Integrity: the width map, the index and every data block, at the new widths.
    const off_t base = (off_t)target[0].layers[0].offset;
    flip(path[0], base + 13);
    assert(!open_mixed(&table, &o));
    flip(path[0], base + 13);
    flip(path[0], base + NGRAM_FILE_BLOCK + 3);  // group 0 is ternary, its record bytes
    assert(open_mixed(&table, &o));
    float one[WIDTH];
    const uint64_t first_row = 0, other_row = LOW_GROUP;  // group 1 is INT3
    assert(!ngram_fetch_compact(&table, &first_row, 1, one) && ngram_fetch_compact(&table, &other_row, 1, one));
    ngram_close(&table);
    flip(path[0], base + NGRAM_FILE_BLOCK + 3);
    flip(path[0], base + 3 * NGRAM_FILE_BLOCK + 16360);  // group 1's first block, past its 327 INT3 records
    assert(open_mixed(&table, &o) && ngram_fetch_compact(&table, &first_row, 1, one) &&
           !ngram_fetch_compact(&table, &other_row, 1, one));
    ngram_close(&table);
    flip(path[0], base + 3 * NGRAM_FILE_BLOCK + 16360);
    flip(path[0], (off_t)target[0].payload + 7);
    assert(!open_mixed(&table, &o));
    flip(path[0], (off_t)target[0].payload + 7);
    assert(open_mixed(&table, &o) && ngram_fetch_compact(&table, &first_row, 1, one));
    ngram_close(&table);

    // An all-ternary table is smaller than the smallest table the earlier widths allow, and still opens.
    for (unsigned l = 0; l < 2; ++l) memset(all.layers[l].format, NGRAM_PLE_TERNARY, all.layers[l].groups);
    char tern_path[PATH_MAX], tern_digest[65];
    assert(snprintf(tern_path, sizeof(tern_path), "%s.tern", f->path) < PATH_MAX);
    struct ple_bundle tern = compact_ple_bundle_mixed(&f->source, f->fd, tern_path, &all, tern_digest);
    const double ternary_bytes = plan_bytes(&all);
    fill(&all, NGRAM_PLE_INT4);
    assert(ternary_bytes < plan_bytes(&all) && tern.payload == (uint64_t)ternary_bytes);
    struct low_open ot = {&tern, tern_path};
    assert(open_mixed(&table, &ot));
    float row[WIDTH], reference[WIDTH];
    const uint64_t last = ROWS - 1;
    assert(ngram_fetch_compact(&table, &last, 1, row));
    ternary_expect(f->rows[last], WIDTH, reference);
    for (unsigned i = 0; i < WIDTH; ++i) assert(row[i] == reference[i]);
    ngram_close(&table);

    assert(!unlink(tern_path) && !unlink(path[0]) && !unlink(path[1]));
    free(tern.layers), free(target[0].layers), free(target[1].layers);
    ple_mixed_plan_free(&all);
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
                    assert(rank_of(p->layers[l].format[g]) >= rank_of(before->layers[l].format[g]));
        }
        assert(sweep[mode][0].error_plan <= sweep[mode][0].error_int4 && sweep[mode][13].error_plan == sweep[mode][13].error_int8);
        assert(sweep[mode][0].error_plan > sweep[mode][13].error_plan);
        uint64_t tally = 0;
        for (unsigned w = 0; w < NGRAM_MIXED_LADDER; ++w) tally += sweep[mode][5].groups_by_format[w];
        assert(tally == 10 && !sweep[mode][5].groups_by_format[0] && !sweep[mode][5].groups_by_format[1]);  // INT4 is the floor
        assert(sweep[mode][5].error_floor == sweep[mode][5].error_int4 && sweep[mode][5].min_format == NGRAM_PLE_INT4);
    }
    // The error of INT4 is the same weighted average a width-by-width tally gives, so the uniform plans bracket it.
    assert(sweep[0][0].error_int4 == sweep[0][13].error_int4 && sweep[1][0].touches == 3 * GROUP * 20 && !sweep[0][0].touches);

    // Importance: group 1 of layer 1 is flat but hot, group 3 is cold with outliers. Uniform importance upgrades the
    // outlier groups first. Twenty touches per row turn the hot group's weight above them.
    unsigned hot_wins = 0;
    for (unsigned k = 1; k < 13; ++k) {
        const struct ple_mixed_plan *u = &sweep[0][k], *h = &sweep[1][k];
        if (rank_of(h->layers[0].format[1]) > rank_of(u->layers[0].format[1])) ++hot_wins;
        assert(rank_of(h->layers[0].format[1]) >= rank_of(h->layers[0].format[4]));  // hot flat group over cold flat group
    }
    assert(hot_wins > 0);

    // 3. Determinism: the same inputs give the same plan and the same bytes.
    const struct ple_mixed_plan *plan = &sweep[1][6];
    struct ple_mixed_plan again;
    ple_mixed_plan_make(&again, &f.source, f.fd, plan->budget_bits, GROUP, hot_touches, NULL);
    assert(same_plan(plan, &again));
    unsigned count[3] = {0};
    for (unsigned l = 0; l < 2; ++l)
        for (uint64_t g = 0; g < plan->layers[l].groups; ++g) ++count[rank_of(plan->layers[l].format[g]) - 2];
    assert(count[0] && count[1] + count[2]);  // a genuinely mixed table
    char mixed_path[2][PATH_MAX], digest[2][65], actual[65];
    struct ple_bundle target[2];
    for (unsigned i = 0; i < 2; ++i) {
        assert(snprintf(mixed_path[i], sizeof(mixed_path[i]), "%s.m%u", f.path, i) < PATH_MAX);
        target[i] = compact_ple_bundle_mixed(&f.source, f.fd, mixed_path[i], i ? &again : plan, digest[i]);
    }
    sha256_file(mixed_path[0], actual);
    assert(!strcmp(actual, MIXED_SHA256[1]));  // the previous release wrote the same 4/6/8 mixed table
    for (unsigned e = 0; e < 2; ++e) {  // two more plans of the sweep
        char extra[PATH_MAX], extra_digest[65], extra_actual[65];
        assert(snprintf(extra, sizeof(extra), "%s.x%u", f.path, e) < PATH_MAX);
        struct ple_bundle t = compact_ple_bundle_mixed(&f.source, f.fd, extra, e ? &sweep[1][11] : &sweep[0][3], extra_digest);
        sha256_file(extra, extra_actual);
        assert(!strcmp(extra_actual, extra_digest) && !strcmp(extra_actual, MIXED_SHA256[e ? 2 : 0]));
        assert(!unlink(extra));
        free(t.layers);
    }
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
        const unsigned bits = bits_of(plan->layers[l].format[local / GROUP]), w = (bits - 4) / 2;  // INT4, INT6 or INT8 only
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

    codec_checks(&f);
    low_width_checks(&f);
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
    puts("mixed PLE: monotone budget rule, hot-row importance, deterministic bytes, exact runtime rows for every group width "
         "(ternary, INT3, INT4, INT6, INT8), budgets below 4 bits, authenticated width map and blocks, uniform and 4/6/8 mixed tables unchanged");
    return 0;
}
