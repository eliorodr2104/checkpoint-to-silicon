#include "gate_detached.h"

#include "../common/json.h"
#include "../common/util.h"
#include "../frontend/tokenizer.h"

#include <errno.h>
#include <fcntl.h>
#include <libkern/OSByteOrder.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <unistd.h>

static const char hex_digits[] = "0123456789abcdef";
static const char *const native_files[] = {"binary", "experts", "ple"};
static char *directory, *executable;

static int regular_file(const char *path, struct stat *st)
{
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    check(fd >= 0 && !fstat(fd, st) && S_ISREG(st->st_mode) && st->st_size >= 0,
          "gate: expected a regular file at %s", path);
    return fd;
}

static char *read_checked(const char *path, const char *expected, size_t limit, size_t *bytes)
{
    struct stat st;
    const int fd = regular_file(path, &st);
    check((uint64_t)st.st_size <= limit, "gate: %s is larger than the record limit", path);
    *bytes = (size_t)st.st_size;
    char *data = checked_malloc(*bytes + 1);
    FILE *file = fdopen(fd, "rb");
    check(file && fread(data, 1, *bytes, file) == *bytes && fgetc(file) == EOF && !ferror(file) && !fclose(file),
          "gate: cannot read %s", path);
    data[*bytes] = '\0';
    char actual[65];
    sha256_bytes((const uint8_t *)data, *bytes, actual);
    check(!memcmp(actual, expected, 64), "gate: SHA-256 mismatch for %s", path);
    return data;
}

static char *read_pinned(const char *pin, size_t limit, size_t *bytes)
{
    check(strspn(pin, hex_digits) == 64 && pin[64] == ':' && pin[65] == '/',
          "gate: expected a SHA256:/absolute/path pin");
    return read_checked(pin + 65, pin, limit, bytes);
}

static struct json *record_json(const char *data, size_t bytes, const char *label)
{
    check(!memchr(data, '\0', bytes), "gate: NUL inside %s", label);
    const char *error;
    struct json *record = json_parse(data, &error);
    check(record && record->type == JSON_OBJECT, "gate: invalid %s: %s", label, error ? error : "expected an object");
    return record;
}

static const char *digest_field(const struct json *object, const char *field, bool required)
{
    const struct json *value = json_get(object, field);
    const char *hex = json_string(object, field, "");
    if (!required && !*hex && (!value || (value->type == JSON_STRING && !value->count))) return "";
    check(value && value->type == JSON_STRING && value->count == 64 && strspn(hex, hex_digits) == 64,
          "gate: missing or invalid %s digest", field);
    return hex;
}

static void check_checkpoint(const struct json *teacher, const struct json *hashes)
{
    const struct json *original = json_get(teacher, "checkpoint_sha256"), *built = json_get(hashes, "checkpoint");
    check(original && built && original->type == JSON_ARRAY && built->type == JSON_ARRAY &&
          original->count && original->count == built->count, "gate: checkpoint shard count mismatch");
    for (size_t i = 0; i < original->count; ++i) {
        const struct json *a = original->items + i, *b = built->items + i;
        check(a->type == JSON_STRING && b->type == JSON_STRING && a->count == 64 && b->count == 64 &&
              strspn(a->string, hex_digits) == 64 && !memcmp(a->string, b->string, 64),
              "gate: ordered checkpoint shard %zu differs", i + 1);
    }
    check(!strcmp(digest_field(teacher, "config_sha256", true), digest_field(hashes, "config.json", true)) &&
          !strcmp(digest_field(teacher, "index_sha256", false), digest_field(hashes, "checkpoint_index", false)) &&
          !strcmp(digest_field(teacher, "tokenizer_json_sha256", true), digest_field(hashes, "tokenizer.json", true)),
          "gate: source config, checkpoint index or tokenizer differs");
}

static void check_domains(const struct json *report, unsigned mask)
{
    const struct json *names = json_get(report, "languages");
    check(names && names->type == JSON_ARRAY && names->count == (size_t)__builtin_popcount(mask),
          "gate: candidate's served domains differ from the teacher");
    for (unsigned lang = 0, i = 0; lang < LANGUAGES; ++lang)
        if (mask >> lang & 1) {
            const struct json *name = names->items + i++;
            check(name->type == JSON_STRING && name->count == strlen(language_names[lang]) &&
                  !strcmp(name->string, language_names[lang]), "gate: candidate's ordered served domains differ");
        }
}

static char *with_suffix(const char *binary, const char *suffix)
{
    char *path = checked_malloc(strlen(binary) + strlen(suffix) + 2);
    sprintf(path, "%s.%s", binary, suffix);
    return path;
}

static void check_metadata_file(const char *binary, const char *name, const char *digest)
{
    char *path = with_suffix(binary, name);
    size_t bytes;
    free(read_checked(path, digest, 64u << 20, &bytes));
    free(path);
}

static void check_tokenizer(const char *binary, const struct json *hashes, const struct json *teacher, const struct json *codec)
{
    const char *fingerprint = digest_field(codec, "fingerprint_sha256", codec != NULL);
    const char *corpus = json_string(codec, "corpus", "");
    const bool ordinary = !strcmp(corpus, "ordinary");
    check(!strcmp(fingerprint, digest_field(teacher, "tokenizer_fingerprint_sha256", false)) &&
          (*fingerprint ? ordinary || !strcmp(corpus, "legacy") : !*corpus), "gate: tokenizer codec differs");
    char digests[TOKENIZER_ASSETS][65] = {{0}};
    for (unsigned i = 0; i < TOKENIZER_ASSETS; ++i) {
        const char *name = tokenizer_asset_names[i], *digest = digest_field(hashes, name, i == TOKENIZER_JSON);
        if (*digest) {
            check_metadata_file(binary, name, digest);
            memcpy(digests[i], digest, 65);
        }
    }
    if (*fingerprint) {
        char actual[65];
        tokenizer_fingerprint(ordinary, (const char (*)[65])digests, actual);
        check(!strcmp(actual, fingerprint), "gate: tokenizer assets do not match the codec fingerprint");
        check_metadata_file(binary, "config.json", digest_field(hashes, "config.json", true));
        const char *generation = digest_field(hashes, "generation_config.json", false);
        if (*generation) check_metadata_file(binary, "generation_config.json", generation);
    }
}

static struct json *teacher_header(const char **payload, size_t *bytes)
{
    uint32_t length;
    check(*bytes >= sizeof(length), "gate: truncated teacher record");
    memcpy(&length, *payload, sizeof(length));
    length = OSSwapLittleToHostInt32(length);
    check(length && length <= 1u << 20 && length <= *bytes - sizeof(length), "gate: invalid teacher header length");
    char *text = checked_malloc((size_t)length + 1);
    memcpy(text, *payload + sizeof(length), length);
    text[length] = '\0';
    struct json *teacher = record_json(text, length, "teacher header");
    free(text);
    *payload += sizeof(length) + length;
    *bytes -= sizeof(length) + length;
    return teacher;
}

static void load_gate(struct gate *g, struct panels *p, const char *payload, size_t bytes, unsigned mask, unsigned readout)
{
    const size_t ids_bytes = (size_t)GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t);
    const size_t block = ids_bytes + 2 * sizeof(g->tokens[0]) + sizeof(g->top[0]) + sizeof(g->logp[0]);
    check(bytes == block * (size_t)__builtin_popcount(mask), "gate: incomplete or extra teacher data");
    memset(g, 0, sizeof(*g));
    memset(p, 0, sizeof(*p));
    p->mask = g->mask = mask;
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(mask >> lang & 1)) continue;
        p->gate[lang] = checked_malloc(ids_bytes);
        memcpy(p->gate[lang], payload, ids_bytes);
        payload += ids_bytes;
        for (size_t i = 0; i < ids_bytes / sizeof(uint32_t); ++i)
            check(p->gate[lang][i] < readout, "gate: out-of-range teacher input ID for %s", language_names[lang]);
        for (unsigned row = 0; row < GATE_ROWS; ++row) {
            double *nll = &g->nll[lang][row][GATE_REFERENCE];
            memcpy(nll, payload, sizeof(*nll));
            check(isfinite(*nll) && *nll >= 0, "gate: invalid teacher NLL");
            payload += sizeof(*nll);
        }
        memcpy(g->tokens[lang], payload, sizeof(g->tokens[lang]));
        payload += sizeof(g->tokens[lang]);
        memcpy(g->top[lang], payload, sizeof(g->top[lang]));
        payload += sizeof(g->top[lang]);
        memcpy(g->logp[lang], payload, sizeof(g->logp[lang]));
        payload += sizeof(g->logp[lang]);
        for (unsigned row = 0; row < GATE_ROWS; ++row) {
            check(g->tokens[lang][row] == PANEL_LENGTH - 1, "gate: invalid teacher token count");
            for (unsigned t = 0; t < PANEL_LENGTH - 1; ++t)
                for (unsigned k = 0; k < REFERENCE_TOP; ++k)
                    check(g->top[lang][row][t][k] < readout && g->logp[lang][row][t][k] <= 0,
                          "gate: invalid teacher top-token distribution");
        }
    }
}

static void clone_checked(const char *from, const char *to, const char *digest, double expected_bytes)
{
    struct stat st;
    const int fd = regular_file(from, &st);
    check(st.st_size > 0 && (!expected_bytes || (double)st.st_size == expected_bytes),
          "gate: candidate file size mismatch for %s", from);
    const int cloned = fclonefileat(fd, AT_FDCWD, to, 0), error = errno;
    close(fd);
    check(cloned == 0, "gate: cannot clone %s into MODELC_TMPDIR on the same APFS volume: %s", from, strerror(error));
    char actual[65];
    sha256_file(to, actual);
    check(!strcmp(actual, digest), "gate: SHA-256 mismatch for %s", from);
}

void gate_detached_close(void)
{
    if (!directory) return;
    const char *names[] = {"model", "model.experts", "model.ple"};
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        char *path = path_join(directory, names[i]);
        unlink(path);
        free(path);
    }
    rmdir(directory);
    free(executable), free(directory);
    executable = directory = NULL;
}

static void check_runtime(const char *binary, const struct json *report, const struct json *binding,
                          const struct json *hashes, unsigned readout)
{
    check(!directory, "gate: a detached candidate is already open");
    char *scratch = realpath(compiler_tmpdir(), NULL);
    check(scratch, "gate: cannot resolve compiler scratch directory");
    directory = path_join(scratch, "modelc-detached-gate-XXXXXX");
    free(scratch);
    check(mkdtemp(directory), "gate: cannot stage private candidate in %s", directory);
    check(atexit(gate_detached_close) == 0, "gate: cannot register candidate cleanup");
    executable = path_join(directory, "model");
    clone_checked(binary, executable, digest_field(hashes, "binary", true), 0);
    char *text;
    run_program((const char *const[]){executable, "info", NULL}, NULL, &text);
    struct json *info = record_json(text, strlen(text), "candidate info");
    const struct json *search = json_get(report, "search_cohort"), *vocab = json_get(report, "vocabulary");
    const double context = json_number(info, "context_limit", 0);
    check(context >= PANEL_LENGTH && context <= UINT32_MAX && floor(context) == context &&
          context == json_number(binding, "context_limit", -1),
          "gate: candidate context does not match the report or cover the full rows");
    check(json_number(info, "vocab_size", 0) == readout && json_number(info, "readout_rows", 0) > 0 &&
          json_number(info, "readout_rows", 0) <= readout &&
          json_number(info, "readout_rows", 0) == json_number(vocab, "readout_rows", -1) &&
          json_number(search, "version", 0) == SEARCH_COHORT_VERSION &&
          !strcmp(digest_field(info, "readout_mask_sha256", true), digest_field(search, "readout_mask_sha256", true)),
          "gate: candidate effective readout mask does not match the report");
    const double sizes[] = {json_number(info, "expert_file_bytes", -1), json_number(info, "ple_file_bytes", 0)};
    check(sizes[1] == json_number(report, "ple_file_bytes", 0), "gate: candidate PLE size does not match the report");
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        const char *name = native_files[i + 1];
        check(sizes[i] >= 0 && isfinite(sizes[i]) && floor(sizes[i]) == sizes[i], "gate: invalid %s size in candidate", name);
        const char *digest = digest_field(hashes, name, sizes[i] > 0);
        check((*digest != 0) == (sizes[i] > 0), "gate: unexpected %s sidecar digest", name);
        if (sizes[i] > 0) {
            char *from = with_suffix(binary, name), *to = with_suffix(executable, name);
            clone_checked(from, to, digest, sizes[i]);
            free(from), free(to);
        }
    }
    json_free(info);
    free(text);
}

const char *gate_detached_open(struct gate *g, struct panels *p, const char *teacher_pin, const char *report_pin, const char *binary)
{
    const char *parity = getenv("MODELC_GATE_PARITY");
    check(!getenv("MODEL_EXPERT_FILE") && !getenv("QWEN_EXPERT_FILE") && !getenv("MODEL_SCORE_VARIANTS") &&
          !getenv("QWEN_SCORE_VARIANTS") && (!parity || strcmp(parity, "1")) && !getenv("MODELC_REFERENCE_CACHE_FROM"),
          "gate: detached mode requires the attested expert file and the full gate protocol");
    size_t bytes, teacher_bytes;
    char *report_data = read_pinned(report_pin, 64u << 20, &bytes);
    struct json *report = record_json(report_data, bytes, "candidate report");
    free(report_data);
    char *teacher_data = read_pinned(teacher_pin, 32u << 20, &teacher_bytes);
    const char *payload = teacher_data;
    struct json *teacher = teacher_header(&payload, &teacher_bytes);
    const struct json *binding = json_get(report, "gate_binding"), *hashes = json_get(report, "sha256");
    check(binding && json_number(binding, "version", 0) == 1,
          "gate: candidate report has no supported gate binding");
    check(!strcmp(json_string(teacher, "format", ""), "c2si-gate-teacher-v1") &&
          json_number(teacher, "prefill_rows", 0) == GATE_ROWS && json_number(binding, "prefill_rows", 0) == GATE_ROWS &&
          json_number(teacher, "decode_rows", 0) == DECODE_ROWS && json_number(binding, "decode_rows", 0) == DECODE_ROWS &&
          json_number(teacher, "tokens_per_row", 0) == PANEL_LENGTH && json_number(binding, "tokens_per_row", 0) == PANEL_LENGTH &&
          json_number(teacher, "reference_top", 0) == REFERENCE_TOP && json_number(binding, "reference_top", 0) == REFERENCE_TOP,
          "gate: incompatible teacher/candidate gate protocol");
    digest_field(teacher, "reference_id", true);
    digest_field(teacher, "reference_key", true);
    const double mask = json_number(teacher, "domain_mask", 0), readout = json_number(teacher, "source_readout", 0);
    const double vocabulary = json_number(teacher, "vocabulary", 0), batch = json_number(teacher, "reference_batch_rows", 0);
    check(mask > 0 && mask < (1u << LANGUAGES) && floor(mask) == mask && mask == json_number(binding, "domain_mask", 0) &&
          readout >= 1 && readout <= vocabulary && vocabulary <= UINT32_MAX && floor(readout) == readout &&
          floor(vocabulary) == vocabulary && readout == json_number(binding, "source_readout", 0) &&
          vocabulary == json_number(json_get(report, "vocabulary"), "tokens", 0) &&
          batch >= 1 && batch <= GATE_ROWS && floor(batch) == batch,
          "gate: invalid or mismatched domain mask, vocabulary or reference batch");
    check_domains(report, (unsigned)mask);
    check_checkpoint(teacher, hashes);
    check_tokenizer(binary, hashes, teacher, json_get(report, "tokenizer"));
    load_gate(g, p, payload, teacher_bytes, (unsigned)mask, (unsigned)readout);
    free(teacher_data);
    struct workload_cohorts cohorts;
    workload_cohort_hash(p, (struct rows){0}, NULL, &cohorts);
    check(!strcmp(cohorts.gate, digest_field(teacher, "gate_ids_sha256", true)), "gate: teacher rows do not match the cohort digest");
    const struct json *workload = json_get(report, "workload_cohorts"), *built = json_get(workload, "gate_ids_sha256");
    check(json_number(workload, "version", 0) == WORKLOAD_COHORT_VERSION && built &&
          (built->type == JSON_NULL || (json_number(workload, "gate_rows_per_domain", 0) == GATE_ROWS &&
           json_number(workload, "gate_tokens_per_row", 0) == PANEL_LENGTH &&
           !strcmp(cohorts.gate, digest_field(workload, "gate_ids_sha256", true)))),
          "gate: candidate report's gate cohort differs from the teacher");
    check_runtime(binary, report, binding, hashes, (unsigned)readout);
    json_free(teacher), json_free(report);
    return executable;
}
