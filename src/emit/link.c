// Emit: the runtime, a lowered schedule (schedule.h) and the weight payload become one Mach-O, linked by the system
// clang. The payload lands in a read-only __MODEL,__weights section; the Metal prefill kernels, built for the model's
// dimensions, in __TEXT,__metallib.
#include "link.h"
#include "metal_selection.h"
#include "shared_driver.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <removefile.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../lower/quant_emit.h"
#include "../../runtime/tech/ngram_sidecar.h"

// The linker reads runtime sources from RUNTIME_DIR, set by the Makefile. Keep that source tree available
// when invoking the compiler.
#ifndef RUNTIME_DIR
#error "RUNTIME_DIR must name the runtime sources"
#endif

static void write_file(const char *path, const char *text, size_t size)
{
    FILE *file = fopen(path, "wb");
    check(file && fwrite(text, 1, size, file) == size && fclose(file) == 0, "cannot write %s", path);
}

static bool schedule_dimension(const char *text, const char *name, size_t maximum, size_t *dimension)
{
    char define[64];
    const size_t length = (size_t)snprintf(define, sizeof(define), "#define %s ", name);
    bool found = false;
    for (const char *line = text; line;) {
        if (!strncmp(line, define, length)) {
            const char *value = line + length;
            if (found || *value < '0' || *value > '9') return false;
            char *end;
            errno = 0;
            const unsigned long n = strtoul(value, &end, 10);
            while (*end == ' ' || *end == '\t' || *end == '\r') ++end;
            if (errno || !n || n > maximum || (*end && *end != '\n')) return false;
            *dimension = (size_t)n;
            found = true;
        }
        line = strchr(line, '\n');
        if (line) ++line;
    }
    return found;
}

static void copy_forward(const char *schedule_copy, const char *schedule, const char *path, const char *driver, size_t size)
{
    struct q4_kernel_plan q4 = {0};
    if (kernel_emission_enabled("MODELC_EMIT_Q4")) {
        const bool marker = strstr(schedule, "MODEL_EMITTED_Q4") != NULL;
        const bool prefix = driver && strstr(driver, "C2SI_Q4_KERNELS_ONLY");
        size_t width, query, hidden;
        if (marker != prefix) fputs("link: kept existing driver with unmatched emitted Q4 markers\n", stderr);
        else if (!marker) {
            if (!driver || !strstr(driver, "static void block_step(")
                || !schedule_dimension(schedule, "MODEL_WIDTH", UINT_MAX, &width)
                || !schedule_dimension(schedule, "MODEL_Q", UINT_MAX, &query)
                || !schedule_dimension(schedule, "MODEL_HIDDEN", UINT_MAX, &hidden)) {
                fputs("link: retained Q4 emission skipped for unrecognized schedule or driver\n", stderr);
            } else {
                q4 = plan_q4(width, query, hidden);
                if (!q4.count) fputs("link: retained Q4 emission has no eligible column widths\n", stderr);
            }
        }
    }
    if (!driver) return;
    FILE *generated = fopen(path, "wb");
    check(generated, "cannot write %s", path);
    if (q4.count) emit_q4_forward(generated, &q4);
    check(copy_shared_driver(generated, driver, size) && (!q4.count || fputs("\n#endif\n", generated) >= 0)
          && fclose(generated) == 0, "cannot write %s", path);
    if (!q4.count) return;
    FILE *settings = fopen(schedule_copy, "ab");
    check(settings && fputs("\n#define MODEL_EMITTED_Q4 1\n", settings) >= 0 && fclose(settings) == 0,
          "cannot write %s", schedule_copy);
    fprintf(stderr, "link: emitted retained Q4 kernels for %u column widths\n", q4.count);
}

// The runtime's flags, shared by the object of metal.m and the link of native.c.
#define RUNTIME_FLAGS(mcpu) "xcrun", "clang", "-arch", "arm64", mcpu, "-O3", "-fblocks", "-ffp-contract=off", "-Wall", \
    "-Wextra", "-Werror", "-Wno-unused-function", "-DGPU_PREFILL=1", "-fobjc-arc"

static char *mapped_dir, *mapped_header, *mapped_binary;

static void mapped_cleanup(void)
{
    if (!mapped_dir) return;
    unlink(mapped_header);
    unlink(mapped_binary);
    rmdir(mapped_dir);
    temp_dir_forget(mapped_dir);
    free(mapped_header);
    free(mapped_binary);
    free(mapped_dir);
    mapped_dir = NULL;
}

void link_mapped_text(const char *output, const char *schedule, size_t length, const char *payload)
{
    check(!file_exists(output), "link: output exists: %s", output);
    mapped_dir = path_sibling(output, ".mapped-XXXXXX");
    check(mkdtemp(mapped_dir), "link: cannot stage mapped binary: %s", strerror(errno));
    mapped_header = path_join(mapped_dir, "mapped_schedule.h");
    mapped_binary = path_join(mapped_dir, "decoder");
    check(!atexit(mapped_cleanup), "link: cannot register cleanup");
    temp_dir_remove_on_signal(mapped_dir);
    write_file(mapped_header, schedule, length);
    struct runtime runtime;
    runtime_build(&runtime, mapped_header, "native");
    runtime.storage = MAPPED_WEIGHTS;
    runtime_link_attested(&runtime, mapped_header, payload, mapped_binary, NULL);
    runtime_free(&runtime);
    char *hot = NULL;
    if (payload) {
        hot = checked_malloc(strlen(output)+5);
        sprintf(hot, "%s.hot", output);
        check(!link(payload, hot), "link: cannot publish %s: %s", hot, strerror(errno));
    }
    if (link(mapped_binary, output)) {
        int error = errno;
        if (hot) unlink(hot);
        fail("link: cannot publish %s: %s", output, strerror(error));
    }
    free(hot);
    mapped_cleanup();
}

static char *metal_compiler(void)
{
    const char *configured = getenv("MODELC_METAL");
    char *tool;
    if (configured && *configured) tool = checked_strdup(configured);
    else {
        run_program((const char *const[]){"xcrun", "--find", "metal", NULL}, NULL, &tool);
        const size_t length = strlen(tool);
        if (length && tool[length - 1] == '\n') tool[length - 1] = '\0';
    }
    struct stat status;
    check(tool[0] == '/' && !strchr(tool, '\n') && !stat(tool, &status) && S_ISREG(status.st_mode) && !access(tool, X_OK),
          "link: expected an executable Metal compiler from xcrun --find metal or MODELC_METAL");
    return tool;
}

static char *pending_runtime;

static void discard_runtime(void)
{
    if (!pending_runtime) return;
    removefile(pending_runtime, NULL, REMOVEFILE_RECURSIVE);
    temp_dir_forget(pending_runtime);
    pending_runtime = NULL;
}

void runtime_build(struct runtime *r, const char *schedule, const char *cpu)
{
    r->storage = EMBEDDED_WEIGHTS;
    // The oldest macOS the runtime builds for (os_sync_wait_on_address, 14.4); unset, a decoder requires the build
    // Mac's own release. An already set MACOSX_DEPLOYMENT_TARGET wins. xcrun clang and metal both read it.
    check(!setenv("MACOSX_DEPLOYMENT_TARGET", "14.4", 0), "link: cannot set MACOSX_DEPLOYMENT_TARGET");
    const char *base = compiler_tmpdir();
    r->scratch = path_join(base, "modelc.XXXXXX");
    check(!pending_runtime && !atexit(discard_runtime), "link: cannot register runtime cleanup");
    check(mkdtemp(r->scratch), "mkdtemp: %s", strerror(errno));
    pending_runtime = r->scratch;
    temp_dir_remove_on_signal(r->scratch);
    r->metallib = path_join(r->scratch, "prefill.metallib"), r->metal_object = path_join(r->scratch, "metal.o");
    snprintf(r->mcpu, sizeof(r->mcpu), "-mcpu=%s", cpu);

    // The Metal kernels need only the schedule's MODEL_* constants.
    size_t size;
    char *text = read_text(schedule, &size), *defines = checked_malloc(size + 1);
    size_t used = 0;
    for (char *line = text; *line;) {
        char *end = strchr(line, '\n');
        size_t length = end ? (size_t)(end - line) + 1 : strlen(line);
        if (!strncmp(line, "#define MODEL_", 14)) memcpy(defines + used, line, length), used += length;
        line += length;
    }
    const char *enable_hybrid = getenv("MODELC_METAL_HYBRID");
    const struct metal_selection selection = metal_selection(text, enable_hybrid && !strcmp(enable_hybrid, "1"));
    const bool dense = selection.dense, hybrid = selection.hybrid;
    if (!dense && !hybrid) {
        free(r->metallib), free(r->metal_object), free(defines), free(text);
        r->metallib = r->metal_object = NULL;
        return;
    }
    char *dims = path_join(r->scratch, "model_dims.h");
    // Operation kernels have a dynamic ABI. Never replay superseded definitions into their compilation.
    write_file(dims, defines, dense ? used : 0);
    free(defines);
    free(text);

    const double start = seconds();
    char *compiler = metal_compiler();
    const char *metal[11] = {compiler, "-O3", "-std=metal3.1"};
    size_t option = 3;
    if (!dense) {
        metal[option++] = "-fno-fast-math";
        metal[option++] = "-ffp-contract=off";
    }
    metal[option++] = "-include";
    metal[option++] = dims;
    metal[option++] = dense ? RUNTIME_DIR "/prefill.metal" : RUNTIME_DIR "/metal_ops.metal";
    metal[option++] = "-o";
    metal[option] = r->metallib;
    run_program(metal, NULL, NULL);
    const char *arch = getenv("MODELC_METAL_ARCH");
    if (arch && *arch) {
        const char *pack[] = {"/bin/sh", RUNTIME_DIR "/metal_archive.sh", r->metallib, r->metallib, arch, compiler, dense ? "fast" : "precise", NULL};
        run_program(pack, NULL, NULL);
    }
    free(compiler);
    const double metal_seconds = seconds() - start;
    const char *object[] = {RUNTIME_FLAGS(r->mcpu), arch && *arch ? "-DMODELC_METAL_ARCHIVE=1" : "-DMODELC_METAL_ARCHIVE=0",
                            "-c", RUNTIME_DIR "/metal.m", "-o", r->metal_object, NULL};
    run_program(object, NULL, NULL);
    fprintf(stderr, "time: runtime: metal %.1f s, metal.m %.1f s\n", metal_seconds, seconds() - start - metal_seconds);
    unlink(dims);
    free(dims);
}

static bool ple_link_digest(const char *schedule, size_t *payload, unsigned char digest[NGRAM_DIGEST_BYTES])
{
    if (!strstr(schedule, "#define MODEL_PLE_FORMAT ")) return false;
    const char prefix[] = "#define MODEL_PLE_INDEX_SHA256 \"";
    const char *hex = strstr(schedule, prefix);
    if (hex) hex += sizeof(prefix) - 1;
    const char *end = hex ? strchr(hex, '"') : NULL;
    size_t format;
    size_t row_bytes;
    check(schedule_dimension(schedule, "MODEL_PLE_FORMAT", UINT_MAX, &format) &&
          (format == NGRAM_PLE_BF16 ||
           ((ngram_packed_bits((unsigned)format) || format == NGRAM_PLE_MIXED) &&
            schedule_dimension(schedule, "MODEL_PLE_ROW_BYTES", UINT_MAX, &row_bytes) &&
            ngram_record_bytes(format == NGRAM_PLE_MIXED ? NGRAM_PLE_INT4 : (unsigned)format, (unsigned)row_bytes))) &&
          schedule_dimension(schedule, "MODEL_PLE_PAYLOAD_BYTES", SIZE_MAX, payload) && ngram_index_bytes(*payload) &&
          end && end - hex == 2 * NGRAM_DIGEST_BYTES && ngram_decode_digest(hex, digest),
          "link: invalid PLE bundle descriptor");
    return true;
}

static struct file_hash *link_ple(const char *weights, const char *output, size_t payload,
                                 const unsigned char digest[NGRAM_DIGEST_BYTES], const struct file_hash *exported)
{
    char *source = checked_malloc(strlen(weights) + sizeof(".ple")), *dest = checked_malloc(strlen(output) + sizeof(".ple"));
    sprintf(source, "%s.ple", weights), sprintf(dest, "%s.ple", output);
    const int fd = open(source, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat input, existing;
    check(fd >= 0 && !fstat(fd, &input) && S_ISREG(input.st_mode), "link: missing regular PLE sidecar %s", source);
    char file_hex[65];
    check(!exported || sha256_fd_cached(fd, file_hex, exported), "link: PLE sidecar %s changed after export", source);
    const size_t index = ngram_index_bytes(payload);
    const bool same = !stat(dest, &existing) && input.st_dev == existing.st_dev && input.st_ino == existing.st_ino;
    struct file_hash *published_hash = NULL;
    if (same) {
        check(ngram_read_index(fd, payload, index, digest, NULL), "link: PLE index does not match the schedule");
        if (exported) {
            check(sha256_fd_cached(fd, file_hex, exported), "link: PLE sidecar %s changed during link", source);
            published_hash = file_hash_record(fd, file_hex);
        }
    } else {
        char *directory = path_sibling(dest, ".ple-link.XXXXXX");
        check(mkdtemp(directory), "link: cannot stage PLE sidecar for %s: %s", output, strerror(errno));
        char *staging = path_join(directory, "sidecar");
        const int cloned = fclonefileat(fd, AT_FDCWD, staging, 0), clone_error = errno;
        const int copy = cloned ? -1 : open(staging, O_RDONLY | O_CLOEXEC);
        const bool valid = copy >= 0 && ngram_read_index(copy, payload, index, digest, NULL);
        const bool unchanged = !exported || sha256_fd_cached(fd, file_hex, exported);
        const bool published = valid && unchanged && !rename(staging, dest);
        if (published && exported) published_hash = file_hash_record(copy, file_hex);
        if (copy >= 0) close(copy);
        unlink(staging), rmdir(directory);
        free(staging), free(directory);
        check(!cloned, "link: cannot clone %s to %s: %s", source, dest, strerror(clone_error));
        check(unchanged, "link: PLE sidecar %s changed during link", source);
        check(published, "link: cannot publish %s (index mismatch or rename failed)", dest);
    }
    close(fd);
    free(source), free(dest);
    return published_hash;
}

struct file_hash *runtime_link_attested(const struct runtime *r, const char *schedule, const char *weights,
                                       const char *output, const struct file_hash *ple_source)
{
    // native.c includes "schedule.h" and lower's driver "forward.h" (next to the schedule, when lower generated one):
    // copies in a directory of their own.
    char *include = path_join(r->scratch, "include"), *schedule_copy, *forward = path_sibling(schedule, "forward.h");
    check(mkdir(include, 0700) == 0, "mkdir %s: %s", include, strerror(errno));
    const bool mapped = r->storage == MAPPED_WEIGHTS;
    check(!mapped || (!r->metal_object && !ple_source), "link: invalid sidecars for a mapped schedule");
    schedule_copy = path_join(include, mapped ? "mapped_schedule.h" : "schedule.h");
    char *forward_copy = path_join(include, "forward.h");
    size_t size, forward_size = 0;
    char *text = read_text(schedule, &size);
    const bool dspark = strstr(text, "#define MODEL_DSPARK 1\n") != NULL;
    size_t ple_payload = 0;
    unsigned char ple_digest[NGRAM_DIGEST_BYTES];
    const bool ple = ple_link_digest(text, &ple_payload, ple_digest);
    check(!ple_source || ple, "link: missing descriptor for exported PLE sidecar");
    char *driver = file_exists(forward) ? read_text(forward, &forward_size) : NULL;
    write_file(schedule_copy, text, size);
    copy_forward(schedule_copy, text, forward_copy, driver, forward_size);
    free(driver), free(text);

    const double start = seconds();
    const char *clang[] = {
        RUNTIME_FLAGS(r->mcpu), "-DGPU_HYBRID=1", "-Wl,-dead_strip", "-Wl,-segprot,__MODEL,r--,r--", "-I", include,
        "-Xlinker", "-sectcreate", "-Xlinker", "__MODEL", "-Xlinker", "__weights", "-Xlinker", weights,
        "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__metallib", "-Xlinker", r->metallib,
        RUNTIME_DIR "/native.c", r->metal_object, "-framework", "Metal", "-framework", "Foundation", "-o", output, NULL};
    const char *cpu_only[] = {
        RUNTIME_FLAGS(r->mcpu), "-Wl,-dead_strip", "-Wl,-segprot,__MODEL,r--,r--", "-I", include,
        "-Xlinker", "-sectcreate", "-Xlinker", "__MODEL", "-Xlinker", "__weights", "-Xlinker", weights,
        RUNTIME_DIR "/native.c", "-o", output, NULL};
    const char *dspark_sources[] = {
        RUNTIME_DIR "/../src/common/json.c", RUNTIME_DIR "/../src/common/util.c", RUNTIME_DIR "/../src/frontend/dspark.c",
        RUNTIME_DIR "/../src/frontend/safetensors.c", RUNTIME_DIR "/../src/common/table.c", RUNTIME_DIR "/../src/reference/dspark_block.c",
        RUNTIME_DIR "/../src/reference/dspark_head.c", RUNTIME_DIR "/../src/reference/tech_dspark.c", "-framework", "Accelerate", NULL};
    const char *external[] = {RUNTIME_FLAGS(r->mcpu), "-I", include, RUNTIME_DIR "/mapped.c",
                          RUNTIME_DIR "/../src/common/util.c", RUNTIME_DIR "/../src/common/json.c",
                          RUNTIME_DIR "/../src/common/table.c", RUNTIME_DIR "/../src/frontend/tokenizer.c",
                          "-framework", "CoreFoundation", "-framework", "Accelerate", "-o", output, NULL};
    const char *const *base = mapped ? external : r->metal_object ? clang : cpu_only;
    char *manifest = path_join(r->scratch, "prefill.metallib.manifest");
    const char *variants[] = {"-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__mtlvariants", "-Xlinker", manifest};
    const char *command[sizeof(clang) / sizeof(*clang) + sizeof(dspark_sources) / sizeof(*dspark_sources)
                        + sizeof(variants) / sizeof(*variants)];
    size_t used = 0;
    while (base[used]) command[used] = base[used], ++used;
    if (r->metal_object && file_exists(manifest)) {
        memcpy(command + used, variants, sizeof variants);
        used += sizeof variants / sizeof(*variants);
    }
    command[used] = NULL;
    if (dspark) memcpy(command + used, dspark_sources, sizeof(dspark_sources));
    run_program(command, NULL, NULL);
    free(manifest);
    fprintf(stderr, "time: link: %.1f s\n", seconds() - start);
    unlink(schedule_copy);
    unlink(forward_copy);
    rmdir(include);
    free(schedule_copy), free(include), free(forward), free(forward_copy);

    struct file_hash *ple_hash = NULL;
    if (!mapped) {
        // A MoE payload's expert file (lower: WEIGHTS.experts) goes next to the binary as OUTPUT.experts, an APFS clone.
        char *experts = checked_malloc(strlen(weights) + sizeof(".experts")), *copy = checked_malloc(strlen(output) + sizeof(".experts"));
        strcat(strcpy(experts, weights), ".experts"), strcat(strcpy(copy, output), ".experts");
        if (!access(experts, F_OK)) {
            char *dir = path_sibling(copy, ".experts-link.XXXXXX"), *staging = NULL;
            int failed = !mkdtemp(dir);
            if (!failed) staging = path_join(dir, "experts"), failed = clonefile(experts, staging, 0) || rename(staging, copy);
            const int error = errno;
            if (failed) unlink(output);  // the new binary would take the old experts: same size, other weights
            if (staging) unlink(staging), rmdir(dir);
            free(staging), free(dir);
            check(!failed, "cannot publish %s to %s: %s", experts, copy, strerror(error));
        } else {
            check(errno == ENOENT, "cannot inspect %s: %s", experts, strerror(errno));
            check(!unlink(copy) || errno == ENOENT, "cannot remove stale %s: %s", copy, strerror(errno));
        }
        free(experts), free(copy);
        ple_hash = ple ? link_ple(weights, output, ple_payload, ple_digest, ple_source) : NULL;
    }

    // A source decoder references shards directly and has no compact payload yet.
    struct mapped payload = weights ? map_file(weights) : (struct mapped){0};
    char *info_text;
    char *program = program_path(output);
    const char *info[] = {program, "info", NULL};
    run_program(info, NULL, &info_text);
    free(program);
    const char *error = NULL;
    struct json *info_json = json_parse(info_text, &error);
    check(info_json, "%s info: %s", output, error);
    const char *field = mapped ? "hot_bytes" : "weights_bytes";
    check(json_number(info_json, field, -1) == (double)payload.size,
          "%s reports %.0f weight bytes, the payload has %zu", output, json_number(info_json, field, -1), payload.size);
    if (mapped) fputs(info_text, stdout);
    json_free(info_json);
    free(info_text);
    if (weights) unmap_file(payload);
    return ple_hash;
}

void runtime_link(const struct runtime *r, const char *schedule, const char *weights, const char *output)
{
    runtime_link_attested(r, schedule, weights, output, NULL);
}

void runtime_free(struct runtime *r)
{
    discard_runtime();
    free(r->metallib), free(r->metal_object), free(r->scratch);
    memset(r, 0, sizeof(*r));
}

void emit_binary(const char *schedule, const char *weights, const char *output, const char *cpu)
{
    struct runtime r;
    runtime_build(&r, schedule, cpu);
    runtime_link(&r, schedule, weights, output);
    runtime_free(&r);
}
