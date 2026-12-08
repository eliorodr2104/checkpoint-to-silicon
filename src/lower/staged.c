#include "staged.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../compile.h"
#include "../eval/eval.h"
#include "../frontend/ple.h"
#include "../frontend/safetensors.h"
#include "../reference/ple_bundle.h"
#include "lower.h"

static const char *const output_names[] = {"schedule.h", "forward.h", "weights.bin", "weights.bin.experts", "weights.bin.ple",
                                          "receipt.json"};
static char *pending_lower;

static void discard_lower(void)
{
    if (!pending_lower) return;
    for (size_t i = 0; i < sizeof(output_names) / sizeof(*output_names); ++i) {
        char *path = path_join(pending_lower, output_names[i]);
        unlink(path);
        free(path);
    }
    rmdir(pending_lower);
    free(pending_lower), pending_lower = NULL;
}

static const char *pinned_path(const char *text, char sha[65])
{
    check(strspn(text, "0123456789abcdef") == 64 && text[64] == ':' && text[65] == '/',
          "lower-stages: expected SHA256:/absolute/path");
    memcpy(sha, text, 64);
    sha[64] = '\0';
    return text + 65;
}

static bool same_field(const struct json *record, const char *field, const char *expected)
{
    const struct json *value = json_get(record, field);
    return value && value->type == JSON_STRING && value->count == strlen(expected) &&
           !memcmp(value->string, expected, value->count);
}

static const char *digest_field(const struct json *record, const char *name)
{
    const char *hex = json_string(record, name, "");
    check(strlen(hex) == 64 && strspn(hex, "0123456789abcdef") == 64 && same_field(record, name, hex),
          "lower-stages: invalid %s", name);
    return hex;
}

static size_t size_field(const struct json *record, const char *name)
{
    const double n = json_number(record, name, -1);
    check(n >= 0 && n < (double)SIZE_MAX && floor(n) == n, "lower-stages: invalid %s", name);
    return (size_t)n;
}

struct mapped_stage {
    char receipt[65], *path;
    struct file_hash *proof;
    struct mapped file;
};

static void open_stage(struct mapped_stage *stage, const char *path, const char *digest, size_t bytes)
{
    struct stat status;
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && bytes && (uint64_t)status.st_size == bytes,
          "lower-stages: unexpected file length or type for %s", path);
    stage->proof = file_hash_record(fd, digest);
    check(!fstat(fd, &status) && (uint64_t)status.st_size == bytes, "lower-stages: input changed before verification: %s", path);
    const uint8_t *data = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    check(data != MAP_FAILED, "lower-stages: cannot map %s", path);
    stage->file = (struct mapped){data, bytes, fd};
    char actual[65];
    sha256_mapped(stage->file, actual);
    check(!strcmp(actual, digest) && sha256_fd_cached(fd, actual, stage->proof),
          "lower-stages: SHA-256 mismatch or changed input %s", path);
}

static void retire_stage(struct mapped_stage *stage)
{
    char actual[65];
    check(sha256_fd_cached(stage->file.fd, actual, stage->proof) && sha256_file_cached(stage->path, actual, stage->proof),
          "lower-stages: input changed while writing the native payload: %s", stage->path);
    unmap_file(stage->file);
    file_hash_free(stage->proof);
    free(stage->path);
}

struct staged_cohort {
    char widths[65], producer[65], settings[65], ids[65];
    size_t rows, tokens, carry_bytes;
    unsigned weighting;
    double prior;
};

static void stage_identity(const struct staged_lower_request *r, struct staged_cohort *c, const struct json *record,
                           size_t next, const char *previous)
{
    const bool embed = !next, head = next == (size_t)r->model->layers + 1;
    const bool stage = embed || head ? !json_get(record, "layer") && same_field(record, "stage", head ? "head" : "embed") :
                                       !json_get(record, "stage") && json_number(record, "layer", -1) == (double)(next - 1);
    check(stage && json_number(record, "schema", -1) == 1 && same_field(record, "kind", "packed-calibration"),
          "lower-stages: expected staged embed, decoder layers, and head in composition order");
    if (embed) {
        memcpy(c->ids, digest_field(record, "ids_sha256"), sizeof(c->ids));
        c->rows = size_field(record, "rows"), c->tokens = size_field(record, "tokens");
        size_t row;
        check(c->rows && c->tokens && c->tokens <= r->model->context && c->rows <= UINT32_MAX / c->tokens &&
              !__builtin_mul_overflow(c->tokens * (size_t)r->model->width,
                                     r->model->composition->residual.streams * sizeof(float), &row) &&
              row && !__builtin_mul_overflow(row, c->rows, &c->carry_bytes),
              "lower-stages: invalid calibration geometry");
        const double weighting = json_number(record, "weighting", -1);
        c->prior = json_number(record, "prior", -1);
        check(weighting >= 0 && weighting <= 2 && floor(weighting) == weighting &&
              c->prior >= 0 && c->prior <= UINT32_MAX && floor(c->prior) == c->prior, "lower-stages: invalid expert fitting policy");
        c->weighting = (unsigned)weighting;
    }
    check(same_field(record, "manifest_sha256", r->manifest) && same_field(record, "widths_sha256", c->widths) &&
          same_field(record, "reference_id", c->producer) && same_field(record, "reference_settings_sha256", c->settings) &&
          same_field(record, "ids_sha256", c->ids) && size_field(record, "rows") == c->rows && size_field(record, "tokens") == c->tokens &&
          json_number(record, "weighting", -1) == c->weighting && json_number(record, "prior", -1) == c->prior,
          "lower-stages: stage source, plan, reference, calibration rows or fitting policy differs");
    if (head) {
        digest_field(record, "previous_receipt_sha256");  // the head links to the independently verified BF16 chain
        digest_field(record, "bf16_carry_input_sha256");
        check(size_field(record, "bf16_carry_input_bytes") == c->carry_bytes &&
              size_field(record, "carry_bytes") == 0 && same_field(record, "carry_sha256", ""),
              "lower-stages: invalid original BF16 head carry geometry");
    } else {
        check(same_field(record, "previous_receipt_sha256", previous) && size_field(record, "carry_bytes") == c->carry_bytes,
              "lower-stages: broken packed calibration chain");
        digest_field(record, "carry_sha256");
    }
    if (json_get(record, "ple_receipt_sha256"))
        check(!embed && !head && r->model->composition->ngram_layer &&
              r->model->composition->ngram_layer[next - 1] && r->options->published_ple &&
              same_field(record, "ple_receipt_sha256", r->options->ple_receipt_pin),
              "lower-stages: calibrated PLE receipt differs from the bundle to publish");
}

static void stage_codes(const struct json *record, struct mapped_stage *stage, struct quantized_model *q,
                        struct mapped *source, size_t next, const struct staged_cohort *cohort)
{
    const struct model *m = q->values.model;
    const struct composition *c = m->composition;
    const bool layer = next && next <= m->layers;
    const struct json *codes = json_get(record, "codes"), *uses = json_get(record, "expert_uses");
    check(codes && codes->type == JSON_ARRAY && uses && uses->type == JSON_ARRAY && uses->count == (layer ? m->experts : 0),
          "lower-stages: stage lacks matrix spans or expert routing counts");
    if (layer) {
        size_t used = 0;
        const struct op *moe;
        check(calibrate_collection(c, (unsigned)next - 1, &moe) != SIZE_MAX, "lower-stages: missing routed expert collection");
        for (unsigned e = 0; e < m->experts; ++e) {
            const struct json *n = uses->items + e;
            const size_t expert = (next - 1) * m->experts + e;
            check(n->type == JSON_NUMBER && n->number >= 0 && n->number <= (double)(cohort->rows * cohort->tokens) &&
                  floor(n->number) == n->number && (!n->number || q->expert_bits[expert] != WIDTH_PRUNED),
                  "lower-stages: invalid per-expert calibration count");
            q->expert_uses[expert] = (uint32_t)n->number, used += q->expert_uses[expert];
        }
        check(used == cohort->rows * cohort->tokens * moe->p.moe.top_k, "lower-stages: incomplete calibration routing counts");
    }
    const size_t first = layer ? composition_matrix_begin(c, (unsigned)next - 1) : next ? 0 : q->count - 1;
    const size_t end = layer ? composition_matrix_begin(c, (unsigned)next) : first + 1;
    const size_t page = (size_t)getpagesize();
    size_t at = 0, entries = 0;
    for (size_t i = first; i < end; ++i) {
        const size_t bytes = calibrate_codes_bytes(m, q, i);
        if (!bytes) continue;
        check(entries < codes->count && bytes <= SIZE_MAX - page + 1 && at <= stage->file.size &&
              bytes <= stage->file.size - at, "lower-stages: missing or truncated packed span for %s", c->matrices[i].label);
        const struct json *span = codes->items + entries++;
        check(same_field(span, "matrix", c->matrices[i].label) && size_field(span, "offset") == at &&
              size_field(span, "bytes") == bytes && !q->packed[i], "lower-stages: invalid packed span for %s", c->matrices[i].label);
        q->packed[i] = (uint8_t *)stage->file.data + at;
        q->packed_bytes[i] = bytes;
        source[i] = stage->file;
        const size_t padded = (bytes + page - 1) / page * page;
        check(padded <= stage->file.size - at, "lower-stages: truncated packed code padding");
        at += padded;
    }
    check(at == stage->file.size && entries == codes->count, "lower-stages: extra packed spans or trailing data");
}

static struct ple_bundle_reader *stage_ple(const struct staged_lower_request *request, const char *path, char digest[65])
{
    const struct pinned_layer_options *o = request->options;
    if (!o->published_ple) return NULL;
    struct json *receipt = read_pinned_json(o->ple_receipt, o->ple_receipt_pin, NULL);
    check(same_field(receipt, "event", "bundle") && same_field(receipt, "source_manifest_sha256", request->manifest),
          "lower-stages: expected a progressive PLE publication receipt from the pinned source");
    struct mapped_stage source = {.path = checked_strdup(o->ple_bundle)};
    memcpy(digest, digest_field(receipt, "file_sha256"), 65);
    open_stage(&source, source.path, digest, size_field(receipt, "file_bytes"));
    check(!fclonefileat(source.file.fd, AT_FDCWD, path, 0),
          "lower-stages: PLE bundle and output must support APFS cloning on the same volume: %s", strerror(errno));
    check(!chmod(path, 0600), "lower-stages: cannot set permissions on the published PLE clone");
    retire_stage(&source);
    json_free(receipt);
    return ple_bundle_reader_open(request->model->ple, path, o->ple_receipt, o->ple_receipt_pin, request->manifest);
}

static void publish_lower(const struct staged_lower_request *r, const struct staged_cohort *cohort,
                          const struct mapped_stage *stages, size_t count, const char *ple_digest)
{
    char *text = NULL;
    size_t length;
    FILE *record = open_memstream(&text, &length);
    check(record, "lower-stages: cannot write receipt");
    fprintf(record, "{\"format\":\"c2si-lower-stages-v1\",\"manifest_sha256\":\"%s\",\"widths_sha256\":\"%s\","
                    "\"reference_id\":\"%s\",\"reference_settings_sha256\":\"%s\",\"ids_sha256\":\"%s\","
                    "\"rows\":%zu,\"tokens\":%zu,\"weighting\":%u,\"prior\":%.0f,"
                    "\"readout\":{\"kind\":\"full\",\"rows\":%u,\"vocabulary\":%u},\"stages\":[",
            r->manifest, cohort->widths, cohort->producer, cohort->settings, cohort->ids, cohort->rows, cohort->tokens,
            cohort->weighting, cohort->prior, r->model->composition->readout, r->model->vocab);
    for (size_t i = 0; i < count; ++i) fprintf(record, "%s\"%s\"", i ? "," : "", stages[i].receipt);
    uint64_t retained = 0;
    for (size_t i = 0; i < count; ++i) retained += stages[i].file.size;
    fprintf(record, "],\"retained_stage_code_bytes\":%llu,\"files\":{", (unsigned long long)retained);
    for (unsigned i = 0; i < (r->model->ple ? 5u : 4u); ++i) {
        char *path = path_join(pending_lower, output_names[i]);
        struct mapped output = map_file(path);
        char digest[65];
        if (i == 4 && *ple_digest) memcpy(digest, ple_digest, sizeof(digest));  // exact clone from the verified descriptor
        else sha256_mapped(output, digest);
        const int fd = open(path, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
        check(fd >= 0 && !fsync(fd) && !close(fd), "lower-stages: cannot sync %s", path);
        fprintf(record, "%s\"%s\":{\"sha256\":\"%s\",\"bytes\":%zu}", i ? "," : "", output_names[i], digest, output.size);
        unmap_file(output), free(path);
    }
    fputs("}}\n", record);
    check(!ferror(record) && !fclose(record), "lower-stages: cannot finish receipt");
    char *path = path_join(pending_lower, "receipt.json");
    FILE *file = fopen(path, "wx");
    check(file && fwrite(text, 1, length, file) == length && !fflush(file) && !fsync(fileno(file)) && !fclose(file),
          "lower-stages: cannot save receipt");
    const int staged_fd = open(pending_lower, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    check(staged_fd >= 0 && !fsync(staged_fd) && !close(staged_fd), "lower-stages: cannot sync staged directory");
    char *parent = path_sibling(r->output, ".");
    const int parent_fd = open(parent, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    check(parent_fd >= 0, "lower-stages: cannot open output parent directory");
    check(!renamex_np(pending_lower, r->output, RENAME_EXCL), "lower-stages: cannot publish %s", r->output);
    free(parent), free(path), free(pending_lower), pending_lower = NULL;
    check(!fsync(parent_fd) && !close(parent_fd), "lower-stages: published %s but could not sync its parent directory", r->output);
    check(fwrite(text, 1, length, stdout) == length && !fflush(stdout), "lower-stages: cannot return receipt");
    free(text);
}

void write_staged_lower(const struct staged_lower_request *r)
{
    const struct model *m = r->model;
    check(m->experts && m->composition->residual.kind == RESIDUAL_HYPER && !m->composition->tied,
          "lower-stages: expected a bound hyper decoder with separate readout and routed experts");
    check(!getenv("MODELC_ROPE_SCALING"), "lower-stages: the original reference requires MODELC_ROPE_SCALING to be unset");
    compile_options_check(m, &(struct compile_options){0});
    struct stat status;
    check(lstat(r->output, &status) && errno == ENOENT, "lower-stages: output must be a new directory");
    struct staged_cohort cohort = {0};
    check(local_reference_id(cohort.producer) && reference_settings_id(cohort.settings),
          "lower-stages: cannot identify the local reference");
    const char *widths = pinned_path(r->widths, cohort.widths);
    struct json *plan = read_pinned_json(widths, cohort.widths, NULL);
    struct quantized_model q = {.values = {.model = m, .mapped = true}, .count = matrix_count(m), .bits = parse_widths(m, plan, widths)};
    json_free(plan);
    const size_t experts = (size_t)m->layers * m->experts, count = (size_t)m->layers + 2;
    struct mapped *sources = calloc(q.count, sizeof(*sources));
    struct mapped_stage *stages = calloc(count, sizeof(*stages));
    q.packed_source = sources;
    q.packed = calloc(q.count, sizeof(*q.packed)), q.packed_bytes = calloc(q.count, sizeof(*q.packed_bytes));
    q.expert_uses = calloc(experts, sizeof(*q.expert_uses));
    q.expert_bits = checked_malloc(experts * sizeof(*q.expert_bits));
    memcpy(q.expert_bits, q.bits + q.count, experts * sizeof(*q.expert_bits));
    check(q.packed && q.packed_bytes && q.expert_uses && sources && stages, "out of memory");
    for (size_t a = 0; a < count; ++a) {
        char line[PATH_MAX + 67];
        check(fgets(line, sizeof(line), stdin), "lower-stages: expected %zu pinned calibration receipts", count);
        char *end = strchr(line, '\n');
        check(end, "lower-stages: expected one complete pinned receipt path per line");
        *end = '\0';
        const char *path = pinned_path(line, stages[a].receipt);
        struct json *record = read_pinned_json(path, stages[a].receipt, NULL);
        stage_identity(r, &cohort, record, a, a ? stages[a - 1].receipt : "");
        stages[a].path = path_sibling(path, "codes.bin");
        open_stage(stages + a, stages[a].path, digest_field(record, "codes_sha256"), size_field(record, "codes_file_bytes"));
        stage_codes(record, stages + a, &q, sources, a, &cohort);
        json_free(record);
    }
    check(fgetc(stdin) == EOF && !ferror(stdin), "lower-stages: extra calibration receipt");
    for (size_t i = 0; i < q.count; ++i)
        check(q.packed[i] || !calibrate_codes_bytes(m, &q, i), "lower-stages: missing packed matrix %s", m->composition->matrices[i].label);
    check(!atexit(discard_lower), "lower-stages: cannot register cleanup");
    pending_lower = checked_malloc(strlen(r->output) + sizeof(".part.XXXXXX"));
    sprintf(pending_lower, "%s.part.XXXXXX", r->output);
    check(mkdtemp(pending_lower), "lower-stages: cannot stage %s", r->output);

    char *schedule = path_join(pending_lower, "schedule.h"), *weights = path_join(pending_lower, "weights.bin");
    char *ple_path = path_join(pending_lower, "weights.bin.ple");
    char ple_digest[65] = {0};
    struct ple_bundle_reader *ple = stage_ple(r, ple_path, ple_digest);
    lower_staged_payload(&q, schedule, weights, ple_bundle_reader_layout(ple));
    ple_bundle_reader_close(ple);
    quantized_model_free(&q);
    for (size_t i = 0; i < count; ++i) retire_stage(stages + i);
    for (size_t i = 0; i < r->fragment_count; ++i) {
        char digest[65];
        check(sha256_file_cached(r->fragments[3 * i + 2], digest, r->proofs[i]), "lower-stages: original fragment changed during output");
    }
    publish_lower(r, &cohort, stages, count, ple_digest);
    free(stages), free(sources), free(schedule), free(weights), free(ple_path);
}
