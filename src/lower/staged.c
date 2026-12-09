#include "staged.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../compile.h"
#include "../eval/eval.h"
#include "../frontend/ple.h"
#include "../frontend/safetensors.h"
#include "../reference/ple_bundle.h"
#include "../quant/stage_reader.h"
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

static struct ple_bundle_reader *stage_ple(const struct staged_lower_request *request, const char *path, char digest[65],
                                           struct ple_bundle *compact)
{
    const struct pinned_layer_options *o = request->options;
    if (!o->published_ple) return NULL;
    struct json *receipt = read_pinned_json(o->ple_receipt, o->ple_receipt_pin, NULL);
    check(stage_json_matches(receipt, "event", "bundle") && stage_json_matches(receipt, "source_manifest_sha256", request->manifest),
          "lower-stages: expected a progressive PLE publication receipt from the pinned source");
    struct stage_file source = {.path = checked_strdup(o->ple_bundle)};
    memcpy(digest, stage_digest(receipt, "file_sha256"), 65);
    stage_file_open(&source, source.path, digest, stage_size(receipt, "file_bytes"));
    struct ple_bundle_reader *reader;
    if (o->ple_bits) {
        reader = ple_bundle_reader_open(request->model->ple, o->ple_bundle, o->ple_receipt, o->ple_receipt_pin, request->manifest);
        *compact = compact_ple_bundle(ple_bundle_reader_layout(reader), source.file.fd, path, o->ple_bits, digest);
        ple_bundle_reader_close(reader);
        reader = NULL;
    } else {
        check(!fclonefileat(source.file.fd, AT_FDCWD, path, 0),
              "lower-stages: PLE bundle and output must support APFS cloning on the same volume: %s", strerror(errno));
        check(!chmod(path, 0600), "lower-stages: cannot set permissions on the published PLE clone");
        reader = ple_bundle_reader_open(request->model->ple, path, o->ple_receipt, o->ple_receipt_pin, request->manifest);
    }
    stage_file_close(&source);
    json_free(receipt);
    return reader;
}

static void publish_lower(const struct staged_lower_request *r, const struct stage_cohort *cohort,
                          const struct stage_file *stages, size_t count, const char *ple_digest)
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
        if (i == 4 && *ple_digest) memcpy(digest, ple_digest, sizeof(digest));  // recorded during verified clone or compact export
        else sha256_mapped(output, digest);
        const int fd = open(path, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
        check(fd >= 0 && !fsync(fd) && !close(fd), "lower-stages: cannot sync %s", path);
        fprintf(record, "%s\"%s\":{\"sha256\":\"%s\",\"bytes\":%zu}", i ? "," : "", output_names[i], digest, output.size);
        unmap_file(output), free(path);
    }
    fputs("}", record);
    if (r->model->composition->indexed_attention)
        fprintf(record, ",\"qsa_context\":%u", r->model->context);
    if (r->options->ple_bits)
        fprintf(record, ",\"ple_bits\":%u,\"bf16_ple_receipt_sha256\":\"%s\"",
                r->options->ple_bits, r->options->ple_receipt_pin);
    fputs("}\n", record);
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
    struct stage_reader reader;
    stage_reader_init(&reader, m, r->manifest, r->widths);
    const struct quantized_model *q = &reader.q;
    const size_t count = (size_t)m->layers + 2;
    struct stage_file *stages = calloc(count, sizeof(*stages));
    check(stages, "out of memory");
    for (size_t a = 0; a < count; ++a) {
        char line[PATH_MAX + 67];
        check(fgets(line, sizeof(line), stdin), "lower-stages: expected %zu pinned calibration receipts", count);
        char *end = strchr(line, '\n');
        check(end, "lower-stages: expected one complete pinned receipt path per line");
        *end = '\0';
        stage_reader_open(&reader, stages + a, a, line, r->options->ple_receipt_pin);
        if (a && a <= m->layers) check(!strcmp(stages[a].previous, stages[a - 1].receipt), "lower-stages: broken packed calibration chain");
    }
    check(fgetc(stdin) == EOF && !ferror(stdin), "lower-stages: extra calibration receipt");
    for (size_t i = 0; i < q->count; ++i)
        check(q->packed[i] || !calibrate_codes_bytes(m, q, i), "lower-stages: missing packed matrix %s", m->composition->matrices[i].label);
    check(!atexit(discard_lower), "lower-stages: cannot register cleanup");
    pending_lower = checked_malloc(strlen(r->output) + sizeof(".part.XXXXXX"));
    sprintf(pending_lower, "%s.part.XXXXXX", r->output);
    check(mkdtemp(pending_lower), "lower-stages: cannot stage %s", r->output);

    char *schedule = path_join(pending_lower, "schedule.h"), *weights = path_join(pending_lower, "weights.bin");
    char *ple_path = path_join(pending_lower, "weights.bin.ple");
    char ple_digest[65] = {0};
    struct ple_bundle compact = {0};
    struct ple_bundle_reader *ple = stage_ple(r, ple_path, ple_digest, &compact);
    lower_staged_payload(q, schedule, weights, compact.format ? &compact : ple_bundle_reader_layout(ple));
    free(compact.layers);
    ple_bundle_reader_close(ple);
    stage_reader_free(&reader);
    for (size_t i = 0; i < count; ++i) stage_file_close(stages + i);
    for (size_t i = 0; i < r->fragment_count; ++i) {
        char digest[65];
        check(sha256_file_cached(r->fragments[3 * i + 2], digest, r->proofs[i]), "lower-stages: original fragment changed during output");
    }
    publish_lower(r, &reader.cohort, stages, count, ple_digest);
    free(stages), free(schedule), free(weights), free(ple_path);
}
