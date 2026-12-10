// Mixed-width PLE planning: choose a row format (ternary, INT3, INT4, INT6 or INT8) for each group of rows from measured
// error and calibration use.
#include "ple.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../../runtime/tech/ngram_compact.h"
#include "../common/util.h"

#pragma STDC FP_CONTRACT OFF

// Formats are indexed by their place on the ladder (ternary, INT3, INT4, INT6, INT8). A plan offers those from its minimum up.
enum { FORMATS = NGRAM_MIXED_LADDER, INT4_AT = 2, INT8_AT = FORMATS - 1 };
#define format_of(f) ngram_mixed_ladder(f)

// An untouched row weighs as one touch, so calibration never drives a group below the uniform-importance floor.
static const double PRIOR = 1;

// One candidate upgrade of a group along its lower convex hull of (bytes, weighted error).
struct step {
    double slope;
    uint64_t bytes;
    uint64_t group;
    unsigned from, to;
};

// Highest error reduction per byte first. Ties follow the group order, then the step order within a group.
static int step_order(const void *p, const void *q)
{
    const struct step *a = p, *b = q;
    if (a->slope != b->slope) return a->slope > b->slope ? -1 : 1;
    if (a->group != b->group) return a->group < b->group ? -1 : 1;
    return (a->from > b->from) - (a->from < b->from);
}

static double slope(double from_bytes, double from_error, double to_bytes, double to_error)
{
    return to_bytes > from_bytes ? (from_error - to_error) / (to_bytes - from_bytes) : INFINITY;
}

// Relative squared reconstruction error of one BF16 row at each offered width, from the sidecar codec itself.
static void row_errors(const uint16_t *row, unsigned width, unsigned lowest, double error[FORMATS])
{
    float x[NGRAM_COMPACT_MAX_WIDTH], y[NGRAM_COMPACT_MAX_WIDTH];
    unsigned char encoded[2 + NGRAM_COMPACT_MAX_WIDTH];
    double norm = 0;
    for (unsigned i = 0; i < width; ++i) {
        const uint32_t bits = (uint32_t)row[i] << 16;
        memcpy(x + i, &bits, sizeof(bits));
        norm += (double)x[i] * x[i];
    }
    for (unsigned f = lowest; f < FORMATS; ++f) {
        check(ngram_pack_row(row, format_of(f), width, encoded) && ngram_unpack_row(encoded, format_of(f), width, y),
              "PLE mixed: a table row cannot be represented in the sidecar codec of format %u", format_of(f));
        double sum = 0;
        for (unsigned i = 0; i < width; ++i) sum += ((double)x[i] - y[i]) * ((double)x[i] - y[i]);
        error[f] = norm ? sum / norm : 0;
    }
}

static uint64_t group_bytes(unsigned format, uint64_t rows, unsigned row_bytes)
{
    const unsigned record = ngram_record_bytes(format, row_bytes);
    const uint64_t slots = (NGRAM_FILE_BLOCK - NGRAM_COMPACT_TAG_BYTES) / record;
    return (rows + slots - 1) / slots * NGRAM_FILE_BLOCK;
}

static const char *format_name(unsigned format)
{
    return format == NGRAM_PLE_TERNARY ? "ternary" : format == NGRAM_PLE_INT3 ? "INT3" : format == NGRAM_PLE_INT4 ? "INT4"
         : format == NGRAM_PLE_INT6 ? "INT6" : "INT8";
}

void ple_mixed_plan_make(struct ple_mixed_plan *plan, const struct ple_bundle *source, int fd, double budget_bits,
                         unsigned group_rows, ple_touch_fn touch, void *context)
{
    ple_mixed_plan_make_from(plan, source, fd, budget_bits, group_rows, NGRAM_PLE_INT4, touch, context);
}

void ple_mixed_plan_make_from(struct ple_mixed_plan *plan, const struct ple_bundle *source, int fd, double budget_bits,
                              unsigned group_rows, unsigned min_format, ple_touch_fn touch, void *context)
{
    const unsigned row_bytes = source->row_bytes, width = row_bytes / sizeof(uint16_t);
    unsigned lowest = 0;
    while (lowest <= INT4_AT && format_of(lowest) != min_format) ++lowest;
    check(lowest <= INT4_AT, "PLE mixed: the lowest width must be ternary, 3 or 4");
    check(source->format == NGRAM_PLE_BF16 && source->layer_count && ngram_record_bytes(NGRAM_PLE_INT4, row_bytes) &&
          group_rows >= 1 && group_rows <= PLE_MIXED_GROUP_ROWS_MAX && isfinite(budget_bits) && budget_bits > 0,
          "PLE mixed: needs a sealed BF16 source with rows of 4 to 128 values in groups of four, and 1 to %d rows per group",
          PLE_MIXED_GROUP_ROWS_MAX);
    *plan = (struct ple_mixed_plan){.group_rows = group_rows, .layer_count = source->layer_count, .budget_bits = budget_bits,
                                    .prior = PRIOR, .min_format = min_format};
    plan->layers = checked_malloc(source->layer_count * sizeof(*plan->layers));
    uint64_t groups = 0, values = 0;
    for (unsigned l = 0; l < source->layer_count; ++l) {
        const uint64_t rows = source->layers[l].rows, n = rows / group_rows + (rows % group_rows != 0);
        plan->layers[l] = (struct ple_mixed_layer){rows, n, checked_malloc(n)};
        memset(plan->layers[l].format, min_format, n);
        groups += n, values += rows * width;
    }
    double (*error)[FORMATS] = checked_malloc(groups * sizeof(*error));
    uint16_t *rows = checked_malloc((size_t)group_rows * row_bytes);
    double total_weight = 0;
    uint64_t at = 0, floor_bytes = 0;
    for (unsigned l = 0; l < source->layer_count; ++l) {
        const struct ple_mixed_layer *layer = plan->layers + l;
        size_t count = 0;
        uint64_t *touched = touch ? touch(context, source->layers + l, &count) : NULL;
        plan->touches += count;
        size_t next = 0;
        floor_bytes += ngram_mixed_header_blocks(layer->groups) * NGRAM_FILE_BLOCK;
        for (uint64_t g = 0; g < layer->groups; ++g, ++at) {
            const uint64_t first = g * group_rows, n = layer->rows - first < group_rows ? layer->rows - first : group_rows;
            check(ngram_read_all(fd, rows, (size_t)n * row_bytes, (off_t)(source->layers[l].offset + first * row_bytes)),
                  "PLE mixed: cannot read layer %u of the BF16 bundle", source->layers[l].layer);
            memset(error[at], 0, sizeof(*error));
            for (uint64_t r = 0; r < n; ++r) {
                double touches = 0;
                while (next < count && touched[next] < first + r) ++next;
                while (next < count && touched[next] == first + r) ++next, ++touches;
                const double weight = touches + PRIOR;
                double row[FORMATS];
                row_errors(rows + r * width, width, lowest, row);
                for (unsigned f = lowest; f < FORMATS; ++f) error[at][f] += weight * row[f];
                total_weight += weight;
            }
            floor_bytes += group_bytes(min_format, n, row_bytes);
        }
        free(touched);
    }
    free(rows);

    // Upgrades along each group's lower convex hull, taken in order of error reduction per byte while the budget lasts.
    // The accepted steps form a prefix of one fixed order, so a larger budget extends the set and never raises the error.
    struct step *steps = checked_malloc(groups * (FORMATS - 1) * sizeof(*steps));
    size_t step_count = 0;
    at = 0;
    for (unsigned l = 0; l < source->layer_count; ++l) {
        for (uint64_t g = 0; g < plan->layers[l].groups; ++g, ++at) {
            const uint64_t n = plan->layers[l].rows - g * group_rows < group_rows ? plan->layers[l].rows - g * group_rows
                                                                                  : group_rows;
            unsigned hull[FORMATS] = {lowest}, size = 1;
            double bytes[FORMATS] = {0};
            for (unsigned f = lowest; f < FORMATS; ++f) bytes[f] = (double)group_bytes(format_of(f), n, row_bytes);
            for (unsigned f = lowest + 1; f < FORMATS; ++f) {
                if (!(error[at][f] < error[at][hull[size - 1]])) continue;
                while (size >= 2 && slope(bytes[hull[size - 2]], error[at][hull[size - 2]], bytes[hull[size - 1]], error[at][hull[size - 1]]) <=
                                    slope(bytes[hull[size - 1]], error[at][hull[size - 1]], bytes[f], error[at][f])) --size;
                hull[size++] = f;
            }
            for (unsigned k = 1; k < size; ++k) {
                const unsigned a = hull[k - 1], b = hull[k];
                steps[step_count++] = (struct step){slope(bytes[a], error[at][a], bytes[b], error[at][b]),
                                                    (uint64_t)(bytes[b] - bytes[a]), at, a, b};
            }
        }
    }
    qsort(steps, step_count, sizeof(*steps), step_order);
    const double limit = budget_bits / 8 * (double)values;
    check((double)floor_bytes <= limit, "PLE mixed: budget %.4g bits per value is below the all-%s size of %.4g bits",
          budget_bits, format_name(min_format), (double)floor_bytes * 8 / (double)values);
    uint64_t used = floor_bytes;
    unsigned char *choice = checked_malloc(groups);
    memset(choice, (int)lowest, groups);
    for (size_t i = 0; i < step_count && (double)(used + steps[i].bytes) <= limit; ++i)
        choice[steps[i].group] = (unsigned char)steps[i].to, used += steps[i].bytes;

    at = 0;
    for (unsigned l = 0; l < source->layer_count; ++l)
        for (uint64_t g = 0; g < plan->layers[l].groups; ++g, ++at) {
            plan->layers[l].format[g] = (unsigned char)format_of(choice[at]);
            ++plan->groups_by_format[choice[at]];
            plan->error_floor += error[at][lowest], plan->error_int4 += error[at][INT4_AT];
            plan->error_int8 += error[at][INT8_AT], plan->error_plan += error[at][choice[at]];
        }
    plan->error_floor /= total_weight, plan->error_int4 /= total_weight, plan->error_int8 /= total_weight;
    plan->error_plan /= total_weight;
    free(choice), free(steps), free(error);
}

void ple_mixed_plan_free(struct ple_mixed_plan *plan)
{
    for (unsigned l = 0; l < plan->layer_count; ++l) free(plan->layers[l].format);
    free(plan->layers);
    *plan = (struct ple_mixed_plan){0};
}

struct ple_ids ple_ids_read(const char *path, const char *sha256, unsigned vocab, const char *rows_sha256)
{
    char digest[65];
    sha256_file(path, digest);
    check(!strcmp(digest, sha256), "PLE mixed: calibration IDs %s do not match their SHA-256 pin", path);
    char *text = read_text(path, NULL), *cursor = text, *end;
    struct ple_ids ids = {0};
    size_t capacity = 0, total = 0;
    for (;;) {
        const unsigned long long length = strtoull(cursor, &end, 10);
        if (end == cursor) break;
        check(length && (!ids.count || length == ids.length) && length <= SIZE_MAX / sizeof(*ids.ids) / 2,
              "PLE mixed: calibration rows must be non-empty and equally long");
        if (total + length > capacity) {
            capacity = (total + length) * 2;
            ids.ids = checked_realloc(ids.ids, capacity * sizeof(*ids.ids));
        }
        for (unsigned long long i = 0; i < length; ++i, ++total) {
            cursor = end;
            const unsigned long long id = strtoull(cursor, &end, 10);
            check(end != cursor && id < vocab, "PLE mixed: invalid calibration token ID");
            ids.ids[total] = (uint32_t)id;
        }
        ids.length = length, ++ids.count, cursor = end;
    }
    while (*cursor == ' ' || *cursor == '\n' || *cursor == '\t' || *cursor == '\r') ++cursor;
    check(!*cursor && ids.count, "PLE mixed: calibration IDs must be COUNT ID... rows");
    sha256_bytes((const uint8_t *)ids.ids, total * sizeof(*ids.ids), digest);
    check(!strcmp(digest, rows_sha256), "PLE mixed: calibration IDs differ from the rows the stages were calibrated on");
    free(text);
    return ids;
}
