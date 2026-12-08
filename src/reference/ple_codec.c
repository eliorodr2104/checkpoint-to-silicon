#include "ple_codec.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"

#pragma STDC FP_CONTRACT OFF

static unsigned code_bits(const struct ple_codec *c)
{
    return c->kind == PLE_CODEC_CODEBOOK3 ? 3 : c->kind == PLE_CODEC_CODEBOOK4 ? 4 : 0;
}

size_t ple_codec_row_bytes(const struct ple_codec *c)
{
    const unsigned n = c->row_values, g = c->group_values;
    if (!n || n > PLE_CODEC_MAX_ROW || !g || n % g) return 0;
    if (c->kind == PLE_CODEC_TERNARY) return 2 * (n / g) + (n + 4) / 5;
    const unsigned b = code_bits(c);
    if (!b || g != n) return 0;
    for (unsigned i = 0; i < (1u << b); ++i)
        if (c->levels[i] < -127 || (i && c->levels[i - 1] >= c->levels[i])) return 0;
    return 2 + (n * b + 7) / 8;
}

static bool hex_digest(const char *text, size_t count)
{
    return count == 64 && strspn(text, "0123456789abcdef") == count;
}

static const char *plan_field(const struct json *record, const char *key)
{
    const struct json *field = json_get(record, key);
    check(field && field->type == JSON_STRING && strlen(field->string) == field->count,
          "PLE preview: invalid plan field %s", key);
    return field->string;
}

static unsigned plan_width(const struct json *record, const char *key)
{
    const double n = json_number(record, key, -1);
    check(n > 0 && n <= PLE_CODEC_MAX_ROW && (unsigned)n == n, "PLE preview: invalid %s", key);
    return (unsigned)n;
}

void ple_codec_plan_read(struct ple_codec *codec, const char *path, const char *sha256, unsigned row_values)
{
    char text[4096], actual[65];
    struct stat status;
    check(hex_digest(sha256, strlen(sha256)), "PLE preview: invalid SHA-256 pin");
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && status.st_size > 0 && (uint64_t)status.st_size < sizeof(text),
          "PLE preview: expected a small regular plan file");
    size_t read_bytes = 0, size = (size_t)status.st_size;
    while (read_bytes < size) {
        const ssize_t n = read(fd, text + read_bytes, size - read_bytes);
        if (n < 0 && errno == EINTR) continue;
        check(n > 0, "PLE preview: short plan read");
        read_bytes += (size_t)n;
    }
    ssize_t extra;
    do extra = read(fd, text + size, 1); while (extra < 0 && errno == EINTR);
    check(!extra && !close(fd) && !memchr(text, '\0', size), "PLE preview: invalid plan extent");
    sha256_bytes((const uint8_t *)text, size, actual);
    check(!strcmp(actual, sha256), "PLE preview: plan SHA-256 mismatch");
    text[size] = '\0';
    const char *error = NULL;
    struct json *record = json_parse(text, &error);
    check(record && record->type == JSON_OBJECT, "PLE preview: malformed plan: %s", error ? error : "expected object");
    check(!strcmp(plan_field(record, "format"), "c2si-ple-codec-v1"), "PLE preview: unsupported plan format");
    const char *name = plan_field(record, "codec");
    struct ple_codec c = {.row_values = plan_width(record, "row_values"), .group_values = plan_width(record, "group_values")};
    if (!strcmp(name, "codebook3")) c.kind = PLE_CODEC_CODEBOOK3;
    else if (!strcmp(name, "codebook4")) c.kind = PLE_CODEC_CODEBOOK4;
    else if (!strcmp(name, "ternary")) c.kind = PLE_CODEC_TERNARY;
    else check(false, "PLE preview: unsupported codec %s", name);
    const unsigned bits = code_bits(&c);
    if (bits) {
        const char *training = plan_field(record, "training_sha256");
        const struct json *levels = json_get(record, "levels");
        check(record->count == 6 && hex_digest(training, strlen(training)) && levels && levels->type == JSON_ARRAY &&
              levels->count == (1u << bits), "PLE preview: invalid codebook or training pin");
        for (unsigned i = 0; i < levels->count; ++i) {
            const struct json *value = levels->items + i;
            check(value->type == JSON_NUMBER && value->number >= -127 && value->number <= 127 &&
                  (int)value->number == value->number, "PLE preview: codebook levels must be signed integers in [-127,127]");
            c.levels[i] = (int8_t)value->number;
        }
    } else {
        check(record->count == 4, "PLE preview: unexpected ternary plan fields");
    }
    check(c.row_values == row_values && ple_codec_row_bytes(&c), "PLE preview: plan does not match the row geometry or sorted levels");
    json_free(record);
    *codec = c;
}

static double widen_bf16(uint16_t source)
{
    const uint32_t bits = (uint32_t)source << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

static _Float16 positive_unit(double value)
{
    return (_Float16)fmin(fmax(value, 0x1p-24), 65504.);
}

static void store_unit(uint8_t *dest, _Float16 unit)
{
    uint16_t bits;
    memcpy(&bits, &unit, sizeof(bits));
    dest[0] = (uint8_t)bits, dest[1] = (uint8_t)(bits >> 8);
}

static bool load_unit(const uint8_t *source, float *unit)
{
    const uint16_t bits = (uint16_t)source[0] | (uint16_t)source[1] << 8;
    _Float16 value;
    memcpy(&value, &bits, sizeof(value));
    *unit = (float)value;
    return (bits & 0x8000) == 0 && isfinite(*unit);
}

struct magnitude { double value; unsigned column; };

static int magnitude_order(const void *p, const void *q)
{
    const struct magnitude *a = p, *b = q;
    if (a->value != b->value) return a->value > b->value ? -1 : 1;
    return (a->column > b->column) - (a->column < b->column);
}

static void encode_ternary(const struct ple_codec *c, const double *values, uint8_t *out)
{
    const unsigned group = c->group_values, scales = c->row_values / group;
    uint8_t *digits = out + 2 * scales;
    const unsigned power[5] = {1, 3, 9, 27, 81};
    struct magnitude ordered[PLE_CODEC_MAX_ROW];
    for (unsigned at = 0; at < c->row_values; at += group) {
        for (unsigned i = 0; i < group; ++i) ordered[i] = (struct magnitude){fabs(values[at + i]), at + i};
        qsort(ordered, group, sizeof(*ordered), magnitude_order);
        double sum = 0, gain = 0;
        unsigned kept = 0;
        _Float16 unit = 0;
        for (unsigned k = 1; k <= group; ++k) {
            sum += ordered[k - 1].value;
            const _Float16 trial = (_Float16)fmin(sum / k, 65504.);
            const double level = trial, better = level * (2 * sum - k * level);
            if (better > gain) gain = better, kept = k, unit = trial;
        }
        store_unit(out + 2 * (at / group), unit);
        for (unsigned k = 0; k < kept; ++k) {
            const unsigned i = ordered[k].column;
            digits[i / 5] += (uint8_t)(power[i % 5] * (values[i] < 0 ? 2 : 1));
        }
    }
}

static unsigned nearest(double value, const int8_t *levels, unsigned count)
{
    unsigned lo = 0, hi = count - 1;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (value <= (levels[mid] + levels[mid + 1]) * 0.5) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

// Keep the low-order part of each sum for the FP16 refit and for consistent ties.
struct precision_sum { double high, low; };

static void accumulate(struct precision_sum *sum, double value)
{
    const double next = sum->high + value;
    sum->low += fabs(sum->high) >= fabs(value) ? (sum->high - next) + value : (value - next) + sum->high;
    sum->high = next;
}

static void encode_codebook(const struct ple_codec *c, const double *values, double peak, uint8_t *out)
{
    if (!peak) return;
    const unsigned bits = code_bits(c), count = 1u << bits;
    const int span = abs(c->levels[0]) > abs(c->levels[count - 1]) ? abs(c->levels[0]) : abs(c->levels[count - 1]);
    const double starts[] = {0.55, 0.75, 1.0, 1.25};
    uint8_t best[PLE_CODEC_MAX_ROW], codes[PLE_CODEC_MAX_ROW];
    _Float16 unit = 0;
    double error = INFINITY;
    for (unsigned s = 0; s < sizeof(starts) / sizeof(*starts); ++s) {
        _Float16 trial = positive_unit(starts[s] * peak / span);
        for (unsigned fit = 0; fit <= 6; ++fit) {
            const double scale = trial;
            struct precision_sum sq = {0}, dot = {0};
            unsigned square = 0;
            for (unsigned i = 0; i < c->row_values; ++i) {
                const unsigned code = nearest(values[i] / scale, c->levels, count);
                const int level = c->levels[code];
                const double difference = values[i] - scale * level;
                codes[i] = (uint8_t)code;
                accumulate(&sq, difference * difference);
                accumulate(&dot, values[i] * level);
                square += (unsigned)(level * level);
            }
            const double candidate = sq.high + sq.low;
            if (candidate < error) {
                error = candidate, unit = trial;
                memcpy(best, codes, c->row_values);
            }
            if (!square) break;
            const _Float16 next = positive_unit((dot.high + dot.low) / square);
            if (next == trial) break;
            trial = next;
        }
    }
    store_unit(out, unit);
    uint8_t *packed = out + 2;
    unsigned pending = 0, n = 0;
    for (unsigned i = 0; i < c->row_values; ++i) {
        pending |= (unsigned)best[i] << n, n += bits;
        if (n >= 8) *packed++ = (uint8_t)pending, pending >>= 8, n -= 8;
    }
    if (n) *packed = (uint8_t)pending;
}

bool ple_codec_encode(const struct ple_codec *c, const uint16_t *bf16, uint8_t *packed)
{
    const size_t size = ple_codec_row_bytes(c);
    if (!size) return false;
    double values[PLE_CODEC_MAX_ROW], peak = 0;
    for (unsigned i = 0; i < c->row_values; ++i) {
        const double value = widen_bf16(bf16[i]);
        if (!isfinite(value)) return false;
        values[i] = value, peak = fmax(peak, fabs(value));
    }
    memset(packed, 0, size);
    if (c->kind == PLE_CODEC_TERNARY) encode_ternary(c, values, packed);
    else encode_codebook(c, values, peak, packed);
    return true;
}

static bool decode_ternary(const struct ple_codec *c, const uint8_t *packed, float *values)
{
    const unsigned g = c->group_values, groups = c->row_values / g;
    const uint8_t *digits = packed + 2 * groups;
    float unit = 0;
    unsigned digit = 0;
    for (unsigned i = 0; i < c->row_values; ++i) {
        if (i % g == 0 && !load_unit(packed + 2 * (i / g), &unit)) return false;
        if (i % 5 == 0 && (digit = digits[i / 5]) >= 243) return false;
        const unsigned trit = digit % 3;
        digit /= 3;
        if (!unit && trit) return false;
        values[i] = trit == 2 ? -unit : trit == 1 ? unit : 0.f;
    }
    return !digit;
}

static bool decode_codebook(const struct ple_codec *c, const uint8_t *packed, float *values)
{
    float unit;
    if (!load_unit(packed, &unit)) return false;
    const unsigned bits = code_bits(c), mask = (1u << bits) - 1;
    packed += 2;
    unsigned pending = 0, n = 0;
    for (unsigned i = 0; i < c->row_values; ++i) {
        if (n < bits) pending |= (unsigned)*packed++ << n, n += 8;
        const unsigned code = pending & mask;
        pending >>= bits, n -= bits;
        if (!unit && code) return false;
        values[i] = unit ? unit * c->levels[code] : 0.f;
    }
    return !pending;
}

bool ple_codec_decode(const struct ple_codec *c, const uint8_t *packed, float *values)
{
    if (!ple_codec_row_bytes(c)) return false;
    return c->kind == PLE_CODEC_TERNARY ? decode_ternary(c, packed, values) : decode_codebook(c, packed, values);
}

bool ple_codec_preview(const struct ple_codec *c, const uint16_t *bf16, float *values)
{
    uint8_t packed[3 * PLE_CODEC_MAX_ROW];
    return ple_codec_encode(c, bf16, packed) && ple_codec_decode(c, packed, values);
}
