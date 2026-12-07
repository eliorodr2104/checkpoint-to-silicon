// Emit: the runtime, a lowered schedule (schedule.h) and the weight payload become one Mach-O, linked by the system
// clang. The payload lands in a read-only __MODEL,__weights section; the Metal prefill kernels, built for the model's
// dimensions, in __TEXT,__metallib.
#include "link.h"

#include <errno.h>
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

// The runtime's flags, shared by the object of metal.m and the link of native.c.
#define RUNTIME_FLAGS(mcpu) "xcrun", "clang", "-arch", "arm64", mcpu, "-O3", "-fblocks", "-ffp-contract=off", "-Wall", \
    "-Wextra", "-Werror", "-Wno-unused-function", "-DGPU_PREFILL=1", "-fobjc-arc"

void runtime_build(struct runtime *r, const char *schedule, const char *cpu)
{
    const char *base = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    r->scratch = path_join(base, "modelc.XXXXXX");
    check(mkdtemp(r->scratch), "mkdtemp: %s", strerror(errno));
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
    const bool dense = strstr(text, "#define MODEL_GPU 1") != NULL;
    const char *enable_hybrid = getenv("MODELC_METAL_HYBRID");
    const bool hybrid = enable_hybrid && !strcmp(enable_hybrid, "1") && strstr(text, "#define MODEL_GPU_HYBRID 1");
    if (!dense && !hybrid) {
        free(r->metallib), free(r->metal_object), free(defines), free(text);
        r->metallib = r->metal_object = NULL;
        return;
    }
    char *dims = path_join(r->scratch, "model_dims.h");
    write_file(dims, defines, used);
    free(defines);
    free(text);

    const double start = seconds();
    const char *metal[12] = {"xcrun", "metal", "-O3", "-std=metal3.1"};
    size_t option = 4;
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
        const char *pack[] = {"/bin/sh", RUNTIME_DIR "/metal_archive.sh", r->metallib, r->metallib, arch, NULL};
        run_program(pack, NULL, NULL);
    }
    const double metal_seconds = seconds() - start;
    const char *object[] = {RUNTIME_FLAGS(r->mcpu), arch && *arch ? "-DMODELC_METAL_ARCHIVE=1" : "-DMODELC_METAL_ARCHIVE=0",
                            "-c", RUNTIME_DIR "/metal.m", "-o", r->metal_object, NULL};
    run_program(object, NULL, NULL);
    fprintf(stderr, "time: runtime: metal %.1f s, metal.m %.1f s\n", metal_seconds, seconds() - start - metal_seconds);
    unlink(dims);
    free(dims);
}

void runtime_link(const struct runtime *r, const char *schedule, const char *weights, const char *output)
{
    // native.c includes "schedule.h" and lower's driver "forward.h" (next to the schedule, when lower generated one):
    // copies in a directory of their own.
    char *include = path_join(r->scratch, "include"), *schedule_copy, *forward = path_sibling(schedule, "forward.h");
    check(mkdir(include, 0700) == 0, "mkdir %s: %s", include, strerror(errno));
    schedule_copy = path_join(include, "schedule.h");
    char *forward_copy = path_join(include, "forward.h");
    size_t size;
    char *text = read_text(schedule, &size);
    const bool dspark = strstr(text, "#define MODEL_DSPARK 1\n") != NULL;
    write_file(schedule_copy, text, size);
    free(text);
    if (file_exists(forward)) {
        text = read_text(forward, &size);
        write_file(forward_copy, text, size);
        free(text);
    }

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
        RUNTIME_DIR "/../src/frontend/safetensors.c", RUNTIME_DIR "/../src/reference/dspark_block.c",
        RUNTIME_DIR "/../src/reference/dspark_head.c", RUNTIME_DIR "/../src/reference/tech_dspark.c", "-framework", "Accelerate", NULL};
    const char *const *base = r->metal_object ? clang : cpu_only;
    if (dspark) {
        const char *command[sizeof(clang) / sizeof(*clang) + sizeof(dspark_sources) / sizeof(*dspark_sources)];
        size_t used = 0;
        while (base[used]) command[used] = base[used], ++used;
        memcpy(command + used, dspark_sources, sizeof(dspark_sources));
        run_program(command, NULL, NULL);
    } else run_program(base, NULL, NULL);
    fprintf(stderr, "time: link: %.1f s\n", seconds() - start);
    unlink(schedule_copy);
    unlink(forward_copy);
    rmdir(include);
    free(schedule_copy), free(include), free(forward), free(forward_copy);

    // A MoE payload's expert file (lower: WEIGHTS.experts) goes next to the binary as OUTPUT.experts, an APFS clone.
    char *experts = checked_malloc(strlen(weights) + sizeof(".experts")), *copy = checked_malloc(strlen(output) + sizeof(".experts"));
    strcat(strcpy(experts, weights), ".experts"), strcat(strcpy(copy, output), ".experts");
    remove(copy);
    check(access(experts, F_OK) || clonefile(experts, copy, 0) == 0, "cannot clone %s to %s: %s", experts, copy, strerror(errno));
    free(experts), free(copy);

    // The binary must report exactly the payload it embeds.
    struct mapped payload = map_file(weights);
    char *info_text;
    const char *info[] = {output, "info", NULL};
    run_program(info, NULL, &info_text);
    const char *error = NULL;
    struct json *info_json = json_parse(info_text, &error);
    check(info_json, "%s info: %s", output, error);
    check((size_t)json_number(info_json, "weights_bytes", -1) == payload.size,
          "%s embeds %.0f weight bytes, the payload has %zu", output, json_number(info_json, "weights_bytes", -1),
          payload.size);
    json_free(info_json);
    free(info_text);
    unmap_file(payload);
}

void runtime_free(struct runtime *r)
{
    if (r->metal_object) unlink(r->metallib), unlink(r->metal_object);
    rmdir(r->scratch);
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
