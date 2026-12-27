#include "layer_stage.h"
#include "stage_reader.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../compile.h"
#include "../frontend/safetensors.h"
#include "../eval/eval.h"
#include "../reference/layer_source.h"

static char *pending_stage;

static void discard_stage(void)
{
    if (!pending_stage) return;
    const char *files[] = {"carry.f32", "codes.bin", "receipt.json"};
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); ++i) {
        char *path = path_join(pending_stage, files[i]);
        unlink(path);
        free(path);
    }
    rmdir(pending_stage);
    free(pending_stage), pending_stage = NULL;
}

static const char *pinned_path(const char *argument, char pin[65])
{
    check(strspn(argument, "0123456789abcdef") == 64 && argument[64] == ':' && argument[65] == '/',
          "quantize-layer: expected SHA256:/absolute/path");
    memcpy(pin, argument, 64);
    pin[64] = '\0';
    return argument + 65;
}

struct stage_identity {
    char plan[65], prefix[65], previous[65], ids[65], producer[65], settings[65], input_sha[65];
    struct expert_options policy;
    size_t carry_bytes, row_bytes;
};

static struct file_hash *open_stage_input(const struct layer_stage_request *request, struct stage_identity *id,
                                         const unsigned *widths, const char *receipt, struct stream *in, char **path)
{
    struct json *record = read_pinned_json(receipt, id->previous, NULL);
    const char *expected = json_string(record, "carry_sha256", "");
    if (request->head) {
        check(stage_json_matches(record, "kind", "bf16-calibration"),
              "quantize-layer: head requires the final BF16 calibration receipt from apply-layer --calibrate");
        const struct reference_carry_identity identity = {
            .model = request->model, .rows = &request->rows, .manifest = request->manifest_pin, .producer = id->producer,
            .settings = id->settings, .ids = id->ids, .bytes = id->carry_bytes,
            .next_layer = request->model->layers
        };
        require_reference_carry(record, &identity);
    } else {
        const unsigned layer = request->application->layer;
        const bool follows = layer ? json_number(record, "layer", -1) == layer - 1 && !json_get(record, "stage") :
                                     stage_json_matches(record, "stage", "embed") && !json_get(record, "layer");
        check(follows && json_number(record, "schema", -1) == 1 && stage_json_matches(record, "kind", "packed-calibration"),
              "quantize-layer: requires the preceding packed calibration carry receipt");
        char prefix[65];
        stage_prefix_digest(request->model, widths, layer, prefix);
        check(stage_plan_matches(record, id->plan, prefix),
              "quantize-layer: previous stage plan or calibration prefix differs");
        check(stage_json_matches(record, "manifest_sha256", request->manifest_pin) &&
              stage_json_matches(record, "reference_id", id->producer) && stage_json_matches(record, "ids_sha256", id->ids),
              "quantize-layer: previous stage differs in source, reference or ordered calibration IDs");
        check(stage_json_matches(record, "reference_settings_sha256", id->settings),
              "quantize-layer: previous stage used different reference settings");
        const char *expected_variant = quant_factor_variant();
        const char *got_variant = json_string(record, "quantizer_variant", "");
        check(expected_variant ? !strcmp(got_variant, expected_variant) : !got_variant[0],
              "quantize-layer: previous stage used a different quantizer variant");
        check(json_number(record, "rows", -1) == (double)request->rows.count &&
              json_number(record, "tokens", -1) == (double)request->rows.length &&
              json_number(record, "carry_bytes", -1) == (double)id->carry_bytes &&
              json_number(record, "weighting", -1) == id->policy.weighting && json_number(record, "prior", -1) == id->policy.prior,
              "quantize-layer: previous stage differs in calibration shape or expert fitting policy");
    }
    check(strlen(expected) == 64 && strspn(expected, "0123456789abcdef") == 64,
          "quantize-layer: invalid incoming carry digest");
    memcpy(id->input_sha, expected, sizeof(id->input_sha));
    *path = path_sibling(receipt, "carry.f32");
    struct stat status;
    check(!stat(*path, &status) && S_ISREG(status.st_mode) && (uint64_t)status.st_size == id->carry_bytes,
          "quantize-layer: invalid incoming carry size");
    char actual[65];
    struct file_hash *proof = NULL;
    sha256_file_reuse(*path, actual, &proof);
    check(!strcmp(actual, expected), "quantize-layer: SHA-256 mismatch for incoming carry");
    in->fd = open(*path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    check(in->fd >= 0 && !fstat(in->fd, &status) && (uint64_t)status.st_size == id->carry_bytes &&
          sha256_fd_cached(in->fd, actual, proof),
          "quantize-layer: incoming carry changed before reuse");
    in->row_bytes = id->row_bytes;
    json_free(record);
    return proof;
}

static void emit_stage_record(FILE *out, const struct layer_stage_request *request, const struct stage_identity *id,
                              const struct quantized_model *q, const char *codes_sha, const char *carry_sha,
                              const struct stat *codes, const struct stat *carry)
{
    struct rusage usage;
    check(!getrusage(RUSAGE_SELF, &usage), "quantize-layer: cannot measure process memory");
    const struct application *a = request->application;
    const struct model *m = request->model;
    uint64_t fragment_bytes = 0, fragment_allocated = 0;
    for (size_t i = 0; i < m->file_count; ++i) {
        struct stat source;
        check(!fstat(m->files[i].fd, &source), "quantize-layer: cannot account for a source fragment");
        fragment_bytes += (uint64_t)source.st_size;
        fragment_allocated += (uint64_t)source.st_blocks * 512;
    }
    if (a) fprintf(out, "{\"layer\":%u,", a->layer);
    else fprintf(out, "{\"stage\":\"%s\",", request->head ? "head" : "embed");
    fprintf(out, "\"schema\":1,\"kind\":\"packed-calibration\",\"manifest_sha256\":\"%s\",\"widths_sha256\":\"%s\","
                 "\"calibration_prefix_sha256\":\"%s\","
                 "\"reference_id\":\"%s\",\"reference_settings_sha256\":\"%s\",\"ids_sha256\":\"%s\",\"previous_receipt_sha256\":\"%s\","
                 "\"rows\":%zu,\"tokens\":%zu,\"weighting\":%u,\"prior\":%.0f,\"memory_budget_bytes\":%zu,"
                 "\"carry_sha256\":\"%s\",\"carry_bytes\":%zu,\"carry_allocated_bytes\":%" PRIu64 ","
                 "\"codes_sha256\":\"%s\",\"codes_file_bytes\":%zu,\"codes_allocated_bytes\":%" PRIu64 ","
                 "\"fragment_file_bytes\":%" PRIu64 ",\"fragment_allocated_bytes\":%" PRIu64 ","
                 "\"process_peak_rss_bytes\":%ld,\"codes\":[",
            request->manifest_pin, id->plan, id->prefix, id->producer, id->settings, id->ids, id->previous,
            request->rows.count, request->rows.length,
            id->policy.weighting, id->policy.prior, memory_budget, carry_sha, (size_t)carry->st_size, (uint64_t)carry->st_blocks * 512,
            codes_sha, q->codes_bytes, (uint64_t)codes->st_blocks * 512,
            fragment_bytes, fragment_allocated, usage.ru_maxrss);
    bool first = true;
    for (size_t i = 0; i < q->count; ++i) {
        if (!q->packed_bytes[i]) continue;
        fprintf(out, "%s{\"matrix\":\"%s\",\"offset\":%zu,\"bytes\":%zu}", first ? "" : ",",
                m->composition->matrices[i].label, q->codes_offset[i], q->packed_bytes[i]);
        first = false;
    }
    fputs("],\"expert_uses\":[", out);
    if (a)
        for (unsigned e = 0; e < m->experts; ++e)
            fprintf(out, "%s%u", e ? "," : "", q->expert_uses[(size_t)a->layer * m->experts + e]);
    fputc(']', out);
    if (request->head)
        fprintf(out, ",\"bf16_carry_input_sha256\":\"%s\",\"bf16_carry_input_bytes\":%zu", id->input_sha, id->carry_bytes);
    if (request->ple) fprintf(out, ",\"ple_receipt_sha256\":\"%s\"", request->ple_pin);
    if (quant_factor_variant()) fprintf(out, ",\"quantizer_variant\":\"%s\"", quant_factor_variant());
    fputs("}\n", out);
}

void write_layer_stage(const struct layer_stage_request *request)
{
    const struct model *m = request->model;
    struct stage_identity id = {.policy = moe_calibration_policy()};
    compile_options_check(m, &(struct compile_options){0});
    check(!request->head || !getenv("MODELC_ROPE_SCALING"),
          "quantize-layer: original BF16 head calibration requires MODELC_ROPE_SCALING to be unset");
    check(!__builtin_mul_overflow(request->rows.length * (size_t)m->width, m->composition->residual.streams * sizeof(float),
                                  &id.row_bytes) && !__builtin_mul_overflow(id.row_bytes, request->rows.count, &id.carry_bytes),
          "quantize-layer: carry size overflows");
    sha256_bytes((const uint8_t *)request->rows.ids, request->rows.count * request->rows.length * sizeof(uint32_t), id.ids);
    check(local_reference_id(id.producer), "quantize-layer: cannot identify the reference producer");
    check(reference_settings_id(id.settings), "quantize-layer: cannot identify the reference settings");
    const char *plan = pinned_path(request->plan, id.plan);
    struct json *root = read_pinned_json(plan, id.plan, NULL);
    unsigned *widths = parse_widths(m, root, plan);
    json_free(root);
    id.policy.bits = widths + matrix_count(m);
    const size_t next = request->head ? (size_t)m->layers + 1 : request->application ? (size_t)request->application->layer + 1 : 0;
    stage_prefix_digest(m, widths, next, id.prefix);

    struct stream in = {.fd = -1};
    char *incoming = NULL;
    struct file_hash *proof = NULL;
    if (request->application || request->head) {
        const char *receipt = pinned_path(request->previous, id.previous);
        proof = open_stage_input(request, &id, widths, receipt, &in, &incoming);
    } else check(!strcmp(request->previous, "-"), "quantize-layer: embed requires '-' for the previous stage");

    struct stat codes_status, carry_status = {0};
    const char *output = request->output;
    check(lstat(output, &codes_status) && errno == ENOENT, "quantize-layer: output must be a new directory");
    check(!atexit(discard_stage), "quantize-layer: cannot register staging cleanup");
    char *directory = checked_malloc(strlen(output) + sizeof(".part.XXXXXX"));
    sprintf(directory, "%s.part.XXXXXX", output);
    check(mkdtemp(directory), "quantize-layer: cannot stage %s", output);
    pending_stage = directory;
    char *codes_path = path_join(directory, "codes.bin"), *carry_path = path_join(directory, "carry.f32");
    const int codes_fd = open(codes_path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    struct stream out = {.fd = -1, .row_bytes = id.row_bytes};
    if (!request->head) out.fd = open(carry_path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    check(codes_fd >= 0 && (request->head || out.fd >= 0), "quantize-layer: cannot create stage files");
    struct quantized_model q;
    const struct bound_calibration_stage stage = {m, request->application, request->rows, widths, &id.policy, &in,
                                                   request->head ? NULL : &out, request->ple, codes_fd, request->head};
    quantize_bound_stage(&stage, &q);
    check(!msync(q.codes, q.codes_bytes, MS_SYNC) && !fsync(codes_fd) && !fstat(codes_fd, &codes_status),
          "quantize-layer: cannot seal the staged codes");
    char codes_sha[65], carry_sha[65] = {0}, hex[65];
    sha256_file(codes_path, codes_sha);
    if (!request->head) {
        check(!fsync(out.fd) && !fstat(out.fd, &carry_status) && (uint64_t)carry_status.st_size == id.carry_bytes,
              "quantize-layer: cannot seal the staged carry");
        stream_close(&out);
        sha256_file(carry_path, carry_sha);
    }
    if (proof) {
        check(sha256_fd_cached(in.fd, hex, proof) && sha256_file_cached(incoming, hex, proof),
              "quantize-layer: incoming carry changed during calibration");
        stream_close(&in), file_hash_free(proof), free(incoming);
    }
    for (size_t i = 0; i < request->fragment_count; ++i)
        check(sha256_file_cached(request->fragments[3 * i + 2], hex, request->proofs[i]),
              "quantize-layer: source fragment changed during calibration");

    char *record = NULL;
    size_t bytes = 0;
    FILE *text = open_memstream(&record, &bytes);
    check(text, "quantize-layer: cannot write receipt");
    emit_stage_record(text, request, &id, &q, codes_sha, carry_sha, &codes_status, &carry_status);
    check(!ferror(text) && !fclose(text), "quantize-layer: cannot finish receipt");
    char *receipt = path_join(directory, "receipt.json");
    FILE *file = fopen(receipt, "wb");
    check(file && fwrite(record, 1, bytes, file) == bytes && !fflush(file) && !fsync(fileno(file)) && !fclose(file),
          "quantize-layer: cannot save receipt");
    quantized_model_free(&q);
    check(!renamex_np(directory, output, RENAME_EXCL), "quantize-layer: cannot publish %s", output);
    free(directory), pending_stage = NULL;
    check(fwrite(record, 1, bytes, stdout) == bytes && !fflush(stdout), "quantize-layer: cannot return receipt");
    free(record), free(receipt), free(codes_path), free(carry_path), free(widths);
}
