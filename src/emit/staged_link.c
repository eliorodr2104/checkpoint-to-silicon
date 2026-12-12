// Link only the authenticated staged package and publish a standalone candidate for the existing gate.
#include "staged_link.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <mach-o/loader.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../eval/eval.h"
#include "../frontend/recipes.h"
#include "../frontend/safetensors.h"
#include "../frontend/tokenizer.h"
#include "../ir/composition.h"
#include "../lower/expert_schedule.h"
#include "../lower/lower.h"
#include "link.h"

enum { SCHEDULE, FORWARD, CORE, EXPERTS, PLE, LINK_INPUTS };
static const char *const inputs[LINK_INPUTS] = {"schedule.h", "forward.h", "weights.bin", "weights.bin.experts", "weights.bin.ple"};
static const char *const deploy[] = {"model", "model.experts", "model.ple", "model.json", "model.config.json",
                                     "model.generation_config.json", "model.tokenizer.json",
                                     "model.tokenizer_config.json", "model.chat_template.jinja"};
static char *pending;

struct artifact {
    uint64_t bytes;
    char sha[65];
    struct file_hash *proof;
};

static void discard_link(void)
{
    if (!pending) return;
    char *snapshot = path_join(pending, "inputs");
    for (unsigned i = 0; i < LINK_INPUTS; ++i) {
        char *path = path_join(snapshot, inputs[i]);
        unlink(path);
        free(path);
    }
    rmdir(snapshot);
    free(snapshot);
    for (size_t i = 0; i < sizeof(deploy) / sizeof(*deploy); ++i) {
        char *path = path_join(pending, deploy[i]);
        unlink(path);
        free(path);
    }
    rmdir(pending);
}

static const char *digest_field(const struct json *record, const char *key)
{
    const struct json *digest = json_get(record, key);
    check(digest && digest->type == JSON_STRING && digest->count == 64 &&
          strspn(digest->string, "0123456789abcdef") == 64, "link-staged: invalid %s digest", key);
    return digest->string;
}

static uint64_t file_bytes(const struct json *record)
{
    const double n = json_number(record, "bytes", -1);
    check(n > 0 && n < 9007199254740992. && (uint64_t)n == n, "link-staged: invalid input byte count");
    return (uint64_t)n;
}

static void read_at(int fd, void *target, size_t length, uint64_t at)
{
    char *p = target;
    while (length) {
        const ssize_t got = pread(fd, p, length, (off_t)at);
        if (got < 0 && errno == EINTR) continue;
        check(got > 0, "link-staged: cannot read a verified artifact");
        p += got, length -= (size_t)got, at += (uint64_t)got;
    }
}

static struct section_64 embedded_core(int fd, uint64_t size)
{
    struct mach_header_64 header;
    read_at(fd, &header, sizeof(header), 0);
    check(header.magic == MH_MAGIC_64 && header.cputype == CPU_TYPE_ARM64 && header.filetype == MH_EXECUTE &&
          header.sizeofcmds <= size - sizeof(header), "link-staged: invalid executable");
    const uint64_t end = sizeof(header) + (uint64_t)header.sizeofcmds;
    struct section_64 result = {0};
    uint64_t at = sizeof(header);
    for (uint32_t i = 0; i < header.ncmds; ++i) {
        struct load_command command;
        check(at <= end && sizeof(command) <= end - at, "link-staged: truncated executable load commands");
        read_at(fd, &command, sizeof(command), at);
        check(command.cmdsize >= sizeof(command) && command.cmdsize <= end - at, "link-staged: invalid load command");
        if (command.cmd == LC_SEGMENT_64) {
            struct segment_command_64 segment;
            check(command.cmdsize >= sizeof(segment), "link-staged: invalid segment");
            read_at(fd, &segment, sizeof(segment), at);
            check(segment.nsects <= (command.cmdsize - sizeof(segment)) / sizeof(struct section_64),
                  "link-staged: invalid segment section count");
            if (!strncmp(segment.segname, "__MODEL", sizeof(segment.segname))) {
                for (uint32_t j = 0; j < segment.nsects; ++j) {
                    struct section_64 section;
                    read_at(fd, &section, sizeof(section), at + sizeof(segment) + (uint64_t)j * sizeof(section));
                    if (strncmp(section.sectname, "__weights", sizeof(section.sectname))) continue;
                    check(!result.size, "link-staged: repeated embedded core");
                    result = section;
                }
            }
        }
        at += command.cmdsize;
    }
    check(at == end && result.size && result.offset <= size && result.size <= size - result.offset,
          "link-staged: missing or invalid embedded core");
    return result;
}

static void finish_hash(CC_SHA256_CTX *hash, char sha[65])
{
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(bytes, hash);
    for (unsigned i = 0; i < sizeof(bytes); ++i) snprintf(sha + 2 * i, 3, "%02x", bytes[i]);
}

static struct artifact hash_artifact_range(const char *path, const char *expected, uint64_t length,
                                            const struct artifact *core, bool embedded)
{
    struct stat status;
    const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && status.st_size > 0,
          "link-staged: expected a regular artifact %s", path);
    struct artifact file = {.bytes = (uint64_t)status.st_size};
    check(!length || file.bytes == length, "link-staged: %s has a different byte count", path);
    (void)fcntl(fd, F_NOCACHE, 1);
    const char empty[65] = {0};
    struct file_hash *version = file_hash_record(fd, expected ? expected : empty);
    struct section_64 section = {0};
    if (core) {
        if (embedded) {
            check(file.bytes >= sizeof(struct mach_header_64), "link-staged: truncated executable");
            section = embedded_core(fd, file.bytes);
            check(section.size == core->bytes, "link-staged: embedded core byte count differs");
        } else {
            check(core->bytes < file.bytes, "link-staged: missing QSA addendum");
            section.size = core->bytes;
        }
    }
    enum { CHUNK = 1 << 20 };
    unsigned char *buffer = checked_malloc(CHUNK);
    CC_SHA256_CTX hash, core_hash;
    CC_SHA256_Init(&hash), CC_SHA256_Init(&core_hash);
    for (uint64_t at = 0; at < file.bytes;) {
        const size_t n = file.bytes - at < CHUNK ? (size_t)(file.bytes - at) : CHUNK;
        read_at(fd, buffer, n, at);
        CC_SHA256_Update(&hash, buffer, (CC_LONG)n);
        if (core) {
            const uint64_t begin = at > section.offset ? at : section.offset;
            const uint64_t core_end = section.offset + section.size;
            const uint64_t end = at + n < core_end ? at + n : core_end;
            if (begin < end) CC_SHA256_Update(&core_hash, buffer + (begin - at), (CC_LONG)(end - begin));
        }
        at += n;
    }
    finish_hash(&hash, file.sha);
    char checked[65];
    check(sha256_fd_cached(fd, checked, version), "link-staged: %s changed during hashing", path);
    check(!expected || !strcmp(file.sha, expected), "link-staged: %s differs from its pinned digest", path);
    if (core) {
        finish_hash(&core_hash, checked);
        check(!strcmp(checked, core->sha), "link-staged: preserved bytes differ from the original artifact");
    }
    file.proof = file_hash_record(fd, file.sha);
    file_hash_free(version);
    free(buffer);
    check(!close(fd), "link-staged: cannot close %s", path);
    return file;
}

static struct artifact hash_artifact(const char *path, const char *expected, uint64_t length, const struct artifact *core)
{
    return hash_artifact_range(path, expected, length, core, true);
}

static size_t append_qsa_weight(struct payload *payload, const struct tensor *t, bool norm)
{
    check(t && t->data && t->dtype == DTYPE_BF16, "link-staged: missing pinned BF16 QSA tensor");
    if (!norm) return append(payload, t->data, t->bytes);
    const size_t count = (size_t)t->shape[0];
    float *offset = checked_malloc(count * sizeof(*offset));
    for (size_t i = 0; i < count; ++i) {
        uint16_t bits;
        memcpy(&bits, t->data + 2 * i, sizeof(bits));
        const uint32_t wide = (uint32_t)bits << 16;
        float value;
        memcpy(&value, &wide, sizeof(value));
        offset[i] = 1.f + value;
    }
    const size_t position = append(payload, offset, count * sizeof(*offset));
    free(offset);
    return position;
}

// The original driver's positional and recurrent state counters grow independently, in application order.
static void upgrade_qsa(const struct composition *c, char *const paths[LINK_INPUTS], struct artifact artifacts[LINK_INPUTS])
{
    check(c->indexed_attention && c->residual.kind == RESIDUAL_HYPER && c->run_count == c->layers && !c->loop.passes,
          "link-staged: QSA upgrade needs an independently applied bound text schedule");
    char *forward = read_text(paths[FORWARD], NULL);
    static const char run_header[] = "static const struct run_entry model_run[MODEL_RUN] = {\n";
    const char *line = strstr(forward, run_header);
    check(line && !strstr(forward, "attention_block_indexed("), "link-staged: expected a legacy general driver");
    line += sizeof(run_header) - 1;

    FILE *core = fopen(paths[CORE], "ab"), *schedule = fopen(paths[SCHEDULE], "a");
    check(core && schedule, "link-staged: cannot stage QSA addendum");
    (void)fcntl(fileno(core), F_NOCACHE, 1);
    struct payload payload = {core, (size_t)artifacts[CORE].bytes};
    fprintf(schedule, "\n#ifdef MODEL_QSA\n#error Expected original unindexed schedule\n#endif\n"
                      "_Static_assert(MODEL_LAYERS == %u && MODEL_WIDTH == %u, \"QSA source geometry differs\");\n"
                      "#undef MODEL_CONTEXT\n#define MODEL_CONTEXT %u\n"
                      "#define MODEL_QSA 1\n#define MODEL_QSA_HAS_ADDENDUM 1\n"
                      "#undef MODEL_GPU\n#undef MODEL_GPU_HYBRID\n#undef MODEL_GPU_LACKS\n"
                      "#undef MODEL_GPU_HYBRID_RESIDUAL\n#undef MODEL_GPU_HYBRID_MESSAGE\n#undef MODEL_GPU_HYBRID_CONV\n"
                      "#undef MODEL_GPU_HYBRID_EXPERT\n#undef MODEL_GPU_HYBRID_ATTENTION\n"
                      "#undef MODEL_METAL_PLAN_VERSION\n#undef MODEL_METAL_CPU_FALLBACK\n#undef MODEL_METAL_HAS_FULL_DRIVER\n"
                      "#undef MODEL_METAL_HAS_OPS\n#undef MODEL_METAL_OP_MASK\n",
            c->layers, c->width, c->context);
    emit_indexed_gpu_rule(schedule, c);
    fputs("static const struct qsa_c model_qsa_addendum[MODEL_KV_LAYERS] = {\n", schedule);

    unsigned positional = 0, recurrent = 0, rows[RECIPE_BLOCKS] = {0};
    uint64_t plan = 0;
    bool schedule_compatible = true;
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct application *visit = c->run + a;
        const struct block *k = c->blocks + visit->block;
        const struct op *attention = NULL;
        bool delta = false;
        unsigned phases = 0;
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            phases += general_plan_entries(o);
            if (o->tech == TECH_ATTENTION) {
                check(!attention && o->p.attention.index_heads && !o->p.attention.window,
                      "link-staged: unsupported QSA state geometry");
                attention = o;
            }
            if (o->tech == TECH_DELTANET) {
                check(!delta, "link-staged: multiple recurrent states in one legacy block");
                delta = true;
            }
        }
        check((attention != NULL) != delta && visit->block < RECIPE_BLOCKS && visit->layer == a && !visit->control,
              "link-staged: legacy block must have one mixer");
        unsigned block, row, layer, control, state, saved_plan;
        int end = 0;
        const int fields = sscanf(line, " { %u , %u , %u , %u , %u , %u ,%n",
                                  &block, &row, &layer, &control, &state, &saved_plan, &end);
        const unsigned expected_state = attention ? positional : recurrent++;
        check(fields >= 5 && block == visit->block && row == rows[block]++ &&
              layer == visit->layer && control == visit->control && state == expected_state,
              "link-staged: legacy driver state differs at application %u", a);
        const char *line_end = strchr(line, '\n');
        check(line_end, "link-staged: truncated legacy driver");
        if (fields != 6 || !end || line + end > line_end || saved_plan != plan) schedule_compatible = false;
        plan += phases;
        line = line_end + 1;
        if (!attention) continue;
        size_t offsets[3];
        for (enum slot s = SLOT_QSA_QK; s <= SLOT_QSA_K_NORM; ++s) {
            const struct binding *b = op_binding(c, attention, (int)layer, s);
            offsets[s - SLOT_QSA_QK] = append_qsa_weight(&payload, b->tensor, s != SLOT_QSA_QK);
        }
        const struct attention_p *p = &attention->p.attention;
        fprintf(schedule, "    [%u] = {%u, %u, %u, %u, %zu, %zu, %zu},\n",
                positional++, p->index_heads, p->index_dim, p->index_group, p->index_budget, offsets[0], offsets[1], offsets[2]);
    }
    check(!strncmp(line, "};", 2) && positional, "link-staged: unexpected extra states in legacy driver");
    fprintf(schedule, "};\n_Static_assert(MODEL_KV_LAYERS == %u, \"QSA KV state count differs\");\n"
                      "#undef OPERAND_BYTES\n#define OPERAND_BYTES %zu\n", positional, payload.position);
    if (schedule_compatible) {
        fputs("#ifndef MODEL_EXPERT_SCHEDULE_V1\n", schedule);
        emit_expert_schedule(schedule, c, general_plan_entries);
        fputs("#endif\n", schedule);
    }
    check(!ferror(schedule) && !fclose(schedule) && !fclose(core), "link-staged: cannot finish QSA addendum");
    free(forward);
    struct artifact original_core = artifacts[CORE], original_schedule = artifacts[SCHEDULE];
    artifacts[CORE] = hash_artifact_range(paths[CORE], NULL, payload.position, &original_core, false);
    artifacts[SCHEDULE] = hash_artifact_range(paths[SCHEDULE], NULL, 0, &original_schedule, false);
    file_hash_free(original_core.proof), file_hash_free(original_schedule.proof);
}

static void validate_exported_assets(const struct staged_link_request *r, const char *directory)
{
    const char *const files[] = {"model.config.json", "model.tokenizer.json", "model.generation_config.json"};
    const char *const pins[] = {r->source->config, r->source->tokenizer, r->generation};
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); ++i) {
        char *path = path_join(directory, files[i]);
        if (pins[i]) {
            struct artifact file = hash_artifact(path, pins[i], 0, NULL);
            file_hash_free(file.proof);
        } else {
            struct stat status;
            check(lstat(path, &status) && errno == ENOENT, "link-staged: unexpected saved model metadata");
        }
        free(path);
    }
}

static void candidate_report(const struct staged_link_request *r, const char *lower, const char *binary,
                             const struct artifact *artifacts, const struct artifact *executable,
                             const struct artifact *experts, const char *ple, size_t ple_bytes,
                             const struct artifact *base, char pin[65])
{
    char *text = NULL, readout_mask[65];
    size_t bytes = 0;
    FILE *out = open_memstream(&text, &bytes);
    check(out, "link-staged: cannot stage a gate candidate report");
    const struct model *m = r->model;
    const uint32_t readout = m->composition->readout;
    readout_mask_sha256(NULL, readout, readout_mask);
    fprintf(out, "{\"format\":\"c2si-staged-candidate-v1\",\"source_manifest_sha256\":\"%s\","
                 "\"lower_receipt_sha256\":\"%s\",\"verification\":{\"mode\":\"artifact-binding\"},"
                 "\"vocabulary\":{\"tokens\":%u,\"readout_rows\":%u},\"ple_file_bytes\":%zu,"
                 "\"search_cohort\":{\"version\":%d,\"ids_sha256\":null,\"readout_mask_sha256\":\"%s\"},"
                 "\"workload_cohorts\":{\"version\":%d,\"gate_ids_sha256\":null},\"languages\":[",
            r->manifest, lower, m->vocab, readout, ple_bytes, SEARCH_COHORT_VERSION, readout_mask,
            WORKLOAD_COHORT_VERSION);
    bool first = true;
    for (unsigned i = 0; i < LANGUAGES; ++i) if (r->domains >> i & 1) {
        fprintf(out, "%s\"%s\"", first ? "" : ",", language_names[i]);
        first = false;
    }
    fputc(']', out);
    if (m->tokenizer_source) {
        fputs(",\"tokenizer\":", out);
        tokenizer_profile_json(out, &m->tokenizer_source->profile);
    }
    if (m->composition->indexed_attention) {
        fprintf(out, ",\"qsa\":{\"context_limit\":%u", m->context);
        if (r->qsa_weights)
            fprintf(out, ",\"weight_receipt_sha256\":\"%s\",\"retained_core_sha256\":\"%s\",\"retained_core_bytes\":%" PRIu64,
                    r->qsa_weights, base->sha, base->bytes);
        fputc('}', out);
    }
    const long before_binding = ftell(out);
    gate_binding_json(out, m, binary, r->domains, readout, readout_mask);
    check(before_binding >= 0 && ftell(out) > before_binding, "link-staged: linked executable omitted gate metadata");
    fprintf(out, ",\"sha256\":{\"binary\":\"%s\",\"payload\":\"%s\",\"experts\":\"%s\","
                 "\"checkpoint_index\":\"%s\",\"checkpoint\":[",
            executable->sha, artifacts[CORE].sha, experts->sha, r->source->index);
    for (size_t i = 0; i < r->source->files; ++i)
        fprintf(out, "%s\"%s\"", i ? "," : "", r->source->checkpoint[i]);
    fputc(']', out);
    if (ple) fprintf(out, ",\"ple\":\"%s\"", ple);
    model_metadata_bundle(out, m, binary);
    fputs("}}\n", out);
    check(!ferror(out) && !fclose(out), "link-staged: cannot finish the gate candidate report");
    validate_exported_assets(r, pending);
    char *path = path_join(pending, "model.json");
    FILE *report = fopen(path, "wx");
    check(report && fwrite(text, 1, bytes, report) == bytes && !fflush(report) && !fsync(fileno(report)) && !fclose(report),
          "link-staged: cannot publish the gate candidate report");
    sha256_bytes((const uint8_t *)text, bytes, pin);
    free(text), free(path);
}

static void sync_package(const char *directory)
{
    for (size_t i = 0; i < sizeof(deploy) / sizeof(*deploy); ++i) {
        char *path = path_join(directory, deploy[i]);
        const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd >= 0) check(!fsync(fd) && !close(fd), "link-staged: cannot sync %s", path);
        else check(errno == ENOENT, "link-staged: cannot open %s", path);
        free(path);
    }
    const int fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    check(fd >= 0 && !fsync(fd) && !close(fd), "link-staged: cannot sync candidate directory");
}

void link_staged_package(const struct staged_link_request *r)
{
    char lower[65] = {0};
    check(strspn(r->lower, "0123456789abcdef") == 64 && r->lower[64] == ':' && r->lower[65] == '/',
          "link-staged: expected a SHA256:/absolute/path lower receipt pin");
    memcpy(lower, r->lower, 64);
    const char *record = r->lower + 65;
    struct json *sealed = read_pinned_json(record, lower, NULL);
    const struct json *readout = json_get(sealed, "readout"), *files = json_get(sealed, "files");
    const struct model *m = r->model;
    check(!strcmp(json_string(sealed, "format", ""), "c2si-lower-stages-v1") &&
          !strcmp(digest_field(sealed, "manifest_sha256"), r->manifest) &&
          !strcmp(json_string(readout, "kind", ""), "full") &&
          json_number(readout, "rows", -1) == m->composition->readout &&
          json_number(readout, "vocabulary", -1) == m->vocab &&
          files && files->type == JSON_OBJECT && files->count == (m->ple ? LINK_INPUTS : PLE),
          "link-staged: lower receipt source or readout does not match the pinned layout");
    const double indexed_context = json_number(sealed, "qsa_context", 0);
    check(r->qsa_weights ? m->composition->indexed_attention && !indexed_context
                         : indexed_context == (m->composition->indexed_attention ? m->context : 0),
          "link-staged: sparse attention setting differs from the lowered layout");
    struct stat status;
    check(lstat(r->output, &status) && errno == ENOENT, "link-staged: output directory must be new");
    check(!atexit(discard_link), "link-staged: cannot register candidate cleanup");
    pending = checked_malloc(strlen(r->output) + sizeof(".part.XXXXXX"));
    sprintf(pending, "%s.part.XXXXXX", r->output);
    check(mkdtemp(pending), "link-staged: cannot stage candidate directory");
    char *snapshot = path_join(pending, "inputs"), *binary = path_join(pending, "model");
    check(!mkdir(snapshot, 0700), "link-staged: cannot stage input snapshots");
    struct artifact artifacts[LINK_INPUTS] = {0};
    char *paths[LINK_INPUTS] = {0};
    for (unsigned i = 0; i < files->count; ++i) {
        const struct json *file = json_get(files, inputs[i]);
        char *source = path_sibling(record, inputs[i]);
        paths[i] = path_join(snapshot, inputs[i]);
        check(!clonefile(source, paths[i], CLONE_NOFOLLOW), "link-staged: cannot clone %s: %s", source, strerror(errno));
        artifacts[i] = hash_artifact(paths[i], digest_field(file, "sha256"), file_bytes(file), NULL);
        free(source);
    }

    const struct artifact base = artifacts[CORE];
    if (r->qsa_weights) upgrade_qsa(m->composition, paths, artifacts);
    struct runtime runtime;
    runtime_build(&runtime, paths[SCHEDULE], r->cpu);
    struct file_hash *published_ple = runtime_link_attested(&runtime, paths[SCHEDULE], paths[CORE], binary, artifacts[PLE].proof);
    runtime_free(&runtime);
    for (unsigned i = 0; i < files->count; ++i) {
        char actual[65];
        check(sha256_file_cached(paths[i], actual, artifacts[i].proof), "link-staged: an authenticated input changed during link");
        file_hash_free(artifacts[i].proof);
        check(!unlink(paths[i]), "link-staged: cannot release an input snapshot");
        free(paths[i]);
    }
    check(!rmdir(snapshot), "link-staged: cannot release the input snapshot directory");
    free(snapshot);

    struct artifact executable = hash_artifact(binary, NULL, 0, artifacts + CORE);
    char *expert_path = path_join(pending, "model.experts"), *ple_path = path_join(pending, "model.ple");
    struct artifact experts = hash_artifact(expert_path, artifacts[EXPERTS].sha, artifacts[EXPERTS].bytes, NULL);
    char ple[65], pin[65];
    check((published_ple != NULL) == (m->ple != NULL), "link-staged: linked PLE presence differs from the lowered layout");
    if (published_ple)
        check(sha256_file_cached(ple_path, ple, published_ple) && !strcmp(ple, artifacts[PLE].sha),
              "link-staged: published PLE does not match the lowered bundle");
    candidate_report(r, lower, binary, artifacts, &executable, &experts,
                     published_ple ? ple : NULL, (size_t)artifacts[PLE].bytes, &base, pin);
    sync_package(pending);
    check(sha256_file_cached(binary, executable.sha, executable.proof) && sha256_file_cached(expert_path, experts.sha, experts.proof) &&
          (!published_ple || sha256_file_cached(ple_path, ple, published_ple)), "link-staged: output changed before publication");
    char *parent = path_sibling(r->output, ".");
    const int published = open(parent, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    check(published >= 0, "link-staged: cannot open candidate output parent");
    check(!renamex_np(pending, r->output, RENAME_EXCL), "link-staged: cannot publish the candidate directory");
    free(pending), pending = NULL;
    check(!fsync(published) && !close(published), "link-staged: published candidate but could not sync its parent");
    free(parent);
    file_hash_free(executable.proof), file_hash_free(experts.proof), file_hash_free(published_ple);
    free(binary), free(expert_path), free(ple_path);
    json_free(sealed);
    printf("{\"candidate_report_sha256\":\"%s\"}\n", pin);
    check(!ferror(stdout) && !fflush(stdout), "link-staged: cannot acknowledge the candidate report");
}
