#include "stage_reader.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <libkern/OSByteOrder.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../compile.h"
#include "../eval/eval.h"
#include "../frontend/safetensors.h"

const char *stage_pin_path(const char *text, char sha[65])
{
    check(strspn(text, "0123456789abcdef") == 64 && text[64] == ':' && text[65] == '/',
          "stage codes: expected SHA256:/absolute/path");
    memcpy(sha, text, 64);
    sha[64] = '\0';
    return text + 65;
}

bool stage_json_matches(const struct json *record, const char *field, const char *expected)
{
    const struct json *value = json_get(record, field);
    return value && value->type == JSON_STRING && value->count == strlen(expected) &&
           !memcmp(value->string, expected, value->count);
}

const char *stage_digest(const struct json *record, const char *name)
{
    const char *hex = json_string(record, name, "");
    check(strlen(hex) == 64 && strspn(hex, "0123456789abcdef") == 64 && stage_json_matches(record, name, hex),
          "stage codes: invalid %s", name);
    return hex;
}

size_t stage_size(const struct json *record, const char *name)
{
    const double n = json_number(record, name, -1);
    check(n >= 0 && n < (double)SIZE_MAX && floor(n) == n, "stage codes: invalid %s", name);
    return (size_t)n;
}

static void hash_widths(CC_SHA256_CTX *sha, const unsigned *widths, size_t count)
{
    uint32_t words[256];
    const size_t chunk = sizeof(words) / sizeof(*words);
    for (size_t at = 0; at < count;) {
        const size_t n = count - at < chunk ? count - at : chunk;
        for (size_t i = 0; i < n; ++i) words[i] = OSSwapHostToLittleInt32(widths[at + i]);
        CC_SHA256_Update(sha, words, (CC_LONG)(n * sizeof(*words)));
        at += n;
    }
}

void stage_prefix_digest(const struct model *m, const unsigned *widths, size_t next, char hex[65])
{
    const struct composition *c = m->composition;
    const size_t count = matrix_count(m);
    check(!c->tied && count >= 2 && next <= (size_t)m->layers + 1,
          "stage codes: invalid geometry for a packed calibration prefix");
    const bool head = next == (size_t)m->layers + 1;
    const size_t matrices = head ? 0 : composition_matrix_begin(c, (unsigned)next) - 1;
    const size_t experts = head ? 0 : next * m->experts;
    const char domain[] = "c2si-stage-width-prefix-v1";
    const uint64_t shape[] = {OSSwapHostToLittleInt64(next), OSSwapHostToLittleInt64(matrices),
                              OSSwapHostToLittleInt64(experts)};
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    CC_SHA256_Update(&sha, domain, sizeof(domain));
    CC_SHA256_Update(&sha, shape, sizeof(shape));
    hash_widths(&sha, widths + (head ? 0 : count - 1), 1);
    hash_widths(&sha, widths + 1, matrices);
    hash_widths(&sha, widths + count, experts);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &sha);
    for (size_t i = 0; i < sizeof(digest); ++i) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
}

bool stage_plan_matches(const struct json *record, const char *widths_sha, const char *prefix_sha)
{
    const char *record_plan = stage_digest(record, "widths_sha256");
    return json_get(record, "calibration_prefix_sha256") ?
        stage_json_matches(record, "calibration_prefix_sha256", prefix_sha) : !strcmp(record_plan, widths_sha);
}

void stage_file_open(struct stage_file *stage, const char *path, const char *digest, size_t bytes)
{
    struct stat status;
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && bytes && (uint64_t)status.st_size == bytes,
          "stage codes: unexpected file length or type for %s", path);
    stage->proof = file_hash_record(fd, digest);
    check(!fstat(fd, &status) && (uint64_t)status.st_size == bytes, "stage codes: input changed before verification: %s", path);
    const uint8_t *data = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    check(data != MAP_FAILED, "stage codes: cannot map %s", path);
    stage->file = (struct mapped){data, bytes, fd};
    char actual[65];
    sha256_mapped(stage->file, actual);
    check(!strcmp(actual, digest) && sha256_fd_cached(fd, actual, stage->proof),
          "stage codes: SHA-256 mismatch or changed input %s", path);
}

void stage_file_close(struct stage_file *stage)
{
    char actual[65];
    check(sha256_fd_cached(stage->file.fd, actual, stage->proof) && sha256_file_cached(stage->path, actual, stage->proof),
          "stage codes: input changed during use: %s", stage->path);
    unmap_file(stage->file);
    file_hash_free(stage->proof);
    free(stage->path);
}

static void stage_identity(const struct model *m, const char *manifest, const unsigned *widths, struct stage_cohort *c,
                           const struct json *record, size_t next, struct stage_file *file, const char *ple_pin)
{
    const bool embed = !next, head = next == (size_t)m->layers + 1;
    const bool stage = embed || head ? !json_get(record, "layer") && stage_json_matches(record, "stage", head ? "head" : "embed") :
                                       !json_get(record, "stage") && json_number(record, "layer", -1) == (double)(next - 1);
    check(stage && json_number(record, "schema", -1) == 1 && stage_json_matches(record, "kind", "packed-calibration"),
          "stage codes: expected staged embed, decoder layers, and head in composition order");
    if (!c->rows) {
        memcpy(c->ids, stage_digest(record, "ids_sha256"), sizeof(c->ids));
        c->rows = stage_size(record, "rows"), c->tokens = stage_size(record, "tokens");
        size_t row;
        check(c->rows && c->tokens && c->tokens <= m->context && c->rows <= UINT32_MAX / c->tokens &&
              !__builtin_mul_overflow(c->tokens * (size_t)m->width,
                                     m->composition->residual.streams * sizeof(float), &row) &&
              row && !__builtin_mul_overflow(row, c->rows, &c->carry_bytes),
              "stage codes: invalid calibration geometry");
        const double weighting = json_number(record, "weighting", -1);
        c->prior = json_number(record, "prior", -1);
        check(weighting >= 0 && weighting <= 2 && floor(weighting) == weighting &&
              c->prior >= 0 && c->prior <= UINT32_MAX && floor(c->prior) == c->prior, "stage codes: invalid expert fitting policy");
        c->weighting = (unsigned)weighting;
    }
    char prefix[65];
    stage_prefix_digest(m, widths, next, prefix);
    check(stage_plan_matches(record, c->widths, prefix), "stage codes: stage plan or calibration prefix differs");
    check(stage_json_matches(record, "manifest_sha256", manifest) &&
          stage_json_matches(record, "reference_id", c->producer) && stage_json_matches(record, "reference_settings_sha256", c->settings) &&
          stage_json_matches(record, "ids_sha256", c->ids) && stage_size(record, "rows") == c->rows && stage_size(record, "tokens") == c->tokens &&
          json_number(record, "weighting", -1) == c->weighting && json_number(record, "prior", -1) == c->prior,
          "stage codes: stage source, reference, calibration rows or fitting policy differs");
    const char *expected_variant = quant_factor_variant();
    const char *got_variant = json_string(record, "quantizer_variant", "");
    check(expected_variant ? !strcmp(got_variant, expected_variant) : !got_variant[0],
          "stage codes: stage used a different quantizer variant");
    if (head) {
        stage_digest(record, "bf16_carry_input_sha256");
        check(stage_size(record, "bf16_carry_input_bytes") == c->carry_bytes &&
              stage_size(record, "carry_bytes") == 0 && stage_json_matches(record, "carry_sha256", ""),
              "stage codes: invalid original BF16 head carry geometry");
    } else {
        check(stage_size(record, "carry_bytes") == c->carry_bytes, "stage codes: invalid packed carry geometry");
        stage_digest(record, "carry_sha256");
    }
    if (embed) check(stage_json_matches(record, "previous_receipt_sha256", ""), "stage codes: unexpected embedding predecessor");
    else memcpy(file->previous, stage_digest(record, "previous_receipt_sha256"), sizeof(file->previous));
    if (json_get(record, "ple_receipt_sha256"))
        check(!embed && !head && m->composition->ngram_layer &&
              m->composition->ngram_layer[next - 1] && ple_pin && stage_json_matches(record, "ple_receipt_sha256", ple_pin),
              "stage codes: calibrated PLE receipt differs from the requested bundle");
}

static void stage_codes(const struct json *record, struct stage_file *stage, struct quantized_model *q,
                        struct mapped *source, size_t next, const struct stage_cohort *cohort)
{
    const struct model *m = q->values.model;
    const struct composition *c = m->composition;
    const bool layer = next && next <= m->layers;
    const struct json *codes = json_get(record, "codes"), *uses = json_get(record, "expert_uses");
    check(codes && codes->type == JSON_ARRAY && uses && uses->type == JSON_ARRAY && uses->count == (layer ? m->experts : 0),
          "stage codes: stage lacks matrix spans or expert routing counts");
    if (layer) {
        size_t used = 0;
        const struct op *moe;
        check(calibrate_collection(c, (unsigned)next - 1, &moe) != SIZE_MAX, "stage codes: missing routed expert collection");
        for (unsigned e = 0; e < m->experts; ++e) {
            const struct json *n = uses->items + e;
            const size_t expert = (next - 1) * m->experts + e;
            check(n->type == JSON_NUMBER && n->number >= 0 && n->number <= (double)(cohort->rows * cohort->tokens) &&
                  floor(n->number) == n->number && (!n->number || q->expert_bits[expert] != WIDTH_PRUNED),
                  "stage codes: invalid per-expert calibration count");
            q->expert_uses[expert] = (uint32_t)n->number, used += q->expert_uses[expert];
        }
        check(used == cohort->rows * cohort->tokens * moe->p.moe.top_k, "stage codes: incomplete calibration routing counts");
    }
    const size_t first = layer ? composition_matrix_begin(c, (unsigned)next - 1) : next ? 0 : q->count - 1;
    const size_t end = layer ? composition_matrix_begin(c, (unsigned)next) : first + 1;
    const size_t page = (size_t)getpagesize();
    size_t at = 0, entries = 0;
    for (size_t i = first; i < end; ++i) {
        const size_t bytes = calibrate_codes_bytes(m, q, i);
        if (!bytes) continue;
        check(entries < codes->count && bytes <= SIZE_MAX - page + 1 && at <= stage->file.size &&
              bytes <= stage->file.size - at, "stage codes: missing or truncated packed span for %s", c->matrices[i].label);
        const struct json *span = codes->items + entries++;
        check(stage_json_matches(span, "matrix", c->matrices[i].label) && stage_size(span, "offset") == at &&
              stage_size(span, "bytes") == bytes && !q->packed[i], "stage codes: invalid packed span for %s", c->matrices[i].label);
        q->packed[i] = (uint8_t *)stage->file.data + at;
        q->packed_bytes[i] = bytes;
        source[i] = stage->file;
        const size_t padded = (bytes + page - 1) / page * page;
        check(padded <= stage->file.size - at, "stage codes: truncated packed code padding");
        at += padded;
    }
    check(at == stage->file.size && entries == codes->count, "stage codes: extra packed spans or trailing data");
}

void stage_reader_init(struct stage_reader *reader, const struct model *m, const char *manifest, const char *widths_pin)
{
    *reader = (struct stage_reader){.manifest = manifest};
    struct stage_cohort *cohort = &reader->cohort;
    check(local_reference_id(cohort->producer) && reference_settings_id(cohort->settings),
          "stage codes: cannot identify the local reference");
    const char *widths = stage_pin_path(widths_pin, cohort->widths);
    struct json *plan = read_pinned_json(widths, cohort->widths, NULL);
    struct quantized_model *q = &reader->q;
    *q = (struct quantized_model){.count = matrix_count(m), .bits = parse_widths(m, plan, widths)};
    reference_map(&q->values, m);
    json_free(plan);
    const size_t experts = (size_t)m->layers * m->experts;
    reader->source = calloc(q->count, sizeof(*reader->source));
    q->packed_source = reader->source;
    q->packed = calloc(q->count, sizeof(*q->packed)), q->packed_bytes = calloc(q->count, sizeof(*q->packed_bytes));
    q->expert_uses = calloc(experts, sizeof(*q->expert_uses));
    q->expert_bits = checked_malloc(experts * sizeof(*q->expert_bits));
    memcpy(q->expert_bits, q->bits + q->count, experts * sizeof(*q->expert_bits));
    check(q->packed && q->packed_bytes && q->expert_uses && reader->source, "out of memory");
    q->values.packed = q->packed, q->values.bits = q->bits, q->values.expert_bits = q->expert_bits;
    q->values.code_owner = q;
}

void stage_reader_open(struct stage_reader *reader, struct stage_file *file, size_t next, const char *pin, const char *ple_pin)
{
    const struct model *m = reader->q.values.model;
    check(next <= (size_t)m->layers + 1, "stage codes: packed stage outside the composition");
    *file = (struct stage_file){0};
    const char *receipt = stage_pin_path(pin, file->receipt);
    struct json *record = read_pinned_json(receipt, file->receipt, NULL);
    stage_identity(m, reader->manifest, reader->q.bits, &reader->cohort, record, next, file, ple_pin);
    file->path = path_sibling(receipt, "codes.bin");
    stage_file_open(file, file->path, stage_digest(record, "codes_sha256"), stage_size(record, "codes_file_bytes"));
    stage_codes(record, file, &reader->q, reader->source, next, &reader->cohort);
    json_free(record);
}

void stage_reader_free(struct stage_reader *reader)
{
    quantized_model_free(&reader->q);
    free(reader->source);
}
