// Link only the authenticated staged package and publish a standalone candidate for the existing gate.
#include "staged_link.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <mach-o/loader.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include "../quant/quant.h"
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
#include "dflash.h"
#include "draft_pack.h"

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

static void emit_draft_routes(FILE *schedule, const char *pin, const char *lower, unsigned layers)
{
    check(strspn(pin, "0123456789abcdef") == 64 && pin[64] == ':' && pin[65] == '/',
          "--draft-routes: expected SHA256:/absolute/path");
    char sha[65] = {0};
    memcpy(sha, pin, 64);
    struct json *record = read_pinned_json(pin + 65, sha, NULL);
    const struct json *rows = json_get(record, "new_counts");
    const bool conditional = !strcmp(json_string(record, "format", ""), "draft-routes-v2");
    check((conditional || !strcmp(json_string(record, "format", ""), "draft-routes-v1")) &&
          !strcmp(digest_field(record, "lower_sha256"), lower) &&
          rows && rows->type == JSON_ARRAY && rows->count == layers,
          "--draft-routes: incompatible calibration or lower receipt");
    fprintf(schedule, "#define MODEL_DRAFT_ROUTES 1\n"
                      "_Static_assert(MODEL_EXPERT_COLLECTIONS == 1 && MODEL_LAYERS == %u, \"route shape\");\n"
                      "static const float draft_new_fraction[][8] = {\n", layers);
    for (unsigned l = 0; l < layers; ++l) {
        const struct json *row = rows->items + l;
        check(row->type == JSON_ARRAY && row->count == 8, "--draft-routes: invalid depth");
        fputs("    {", schedule);
        double previous = 4294967295.0;
        for (unsigned d = 0; d < 8; ++d) {
            const struct json *n = row->items + d;
            check(n->type == JSON_NUMBER && n->number >= (d ? 0 : 1) && n->number <= previous &&
                  floor(n->number) == n->number, "--draft-routes: invalid counts");
            fprintf(schedule, "%.9ef,", n->number / row->items[0].number);
            previous = n->number;
        }
        fputs("},\n", schedule);
    }
    fputs("};\n", schedule);
    if (conditional) {
        const struct json *cold = json_get(record, "cold");
        check(cold && cold->type == JSON_ARRAY && cold->count == layers, "--draft-routes: invalid cold profile");
        fputs("#define MODEL_DRAFT_COLD 1\nstatic const float draft_cold_profile[][4][9] = {\n", schedule);
        for (unsigned l = 0; l < layers; ++l) {
            const struct json *bins = cold->items + l;
            check(bins->type == JSON_ARRAY && bins->count == 4, "--draft-routes: invalid history bins");
            fputs("    {", schedule);
            for (unsigned i = 0; i < 4; ++i) {
                const struct json *row = bins->items + i;
                check(row->type == JSON_ARRAY && row->count == 9, "--draft-routes: invalid conditional depth");
                fputs("{", schedule);
                for (unsigned j = 0; j < 9; ++j) {
                    const struct json *n = row->items + j;
                    const double prev = j > 1 ? row->items[j-1].number : 0;
                    check(n->type == JSON_NUMBER && n->number >= prev && n->number <= prev + 1.0000001 &&
                          (j || n->number <= 1) && (i || j || !n->number) &&
                          (!i || (j ? n->number <= row[-1].items[j].number : n->number >= row[-1].items[0].number)),
                          "--draft-routes: invalid coverage or demand");
                    fprintf(schedule, "%.9ef,", n->number);
                }
                fputs("},", schedule);
            }
            fputs("},\n", schedule);
        }
        fputs("};\n", schedule);
    }
    json_free(record);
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

#include "draft_vocab.h"

// Estimate Q4 error on evenly spaced groups before choosing the width.
static unsigned hyper_bits(const float *w, size_t n)
{
    double norm = 0, error = 0;
    for (size_t g = 0; g < n / 32; g += 31) {
        const float *v = w + g * 32;
        float peak = 0;
        for (unsigned j = 0; j < 32; ++j) peak = fmaxf(peak, fabsf(v[j]));
        const float scale = peak ? fmaxf(peak / 7, 0x1p-24f) : 1;
        for (unsigned j = 0; j < 32; ++j) {
            double diff = v[j] - scale * nearbyintf(v[j] / scale);
            norm += (double)v[j] * v[j];
            error += diff * diff;
        }
    }
    return error <= norm * 0.0121 ? 4 : 8; // 11% relative RMS, experimental
}

static unsigned hyper_geometry(const struct composition *c, unsigned *reads)
{
    const size_t channels = (size_t)c->width * c->residual.streams;
    unsigned expected = 0, rank = 0;
    check(c->residual.kind == RESIDUAL_HYPER && channels && channels <= 131072 && !(channels % 32),
          "mixed hyper: incompatible streams");
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *k = c->blocks + c->run[a].block;
        for (unsigned i = 0; i < k->count; ++i) {
            if (k->ops[i].tech != TECH_HYPER_READ) continue;
            const unsigned r = k->ops[i].p.hyper.rank;
            check(r && r <= 8192 && !(r % 32) && (!rank || rank == r), "mixed hyper: expected a uniform group-aligned rank");
            rank = r;
            ++expected;
        }
    }
    check(expected, "mixed hyper: no intermediate reads");
    *reads = expected;
    return rank;
}

// The width of the shared experts to pack, and how many matrix triples the schedule must hold.
static unsigned shared_geometry(const struct composition *c, size_t channels, unsigned *experts)
{
    unsigned hidden = 0;
    *experts = 0;
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *k = c->blocks + c->run[a].block;
        for (unsigned i = 0; i < k->count; ++i) {
            if (k->ops[i].tech != TECH_MOE || !k->ops[i].p.moe.shared_hidden) continue;
            const unsigned f = k->ops[i].p.moe.shared_hidden;
            // The runtime packs its inputs in the hyper reads' workspace, so they may not be wider than those.
            check(!(f % 32) && !(c->width % 32) && f <= channels && (!hidden || hidden == f),
                  "compact shared: expected a uniform group-aligned width");
            hidden = f;
            ++*experts;
        }
    }
    check(hidden, "compact shared: no shared experts");
    return hidden;
}

static void widen_hyper(float *w, const uint16_t *raw, size_t n)
{
    for (size_t j = 0; j < n; ++j) {
        uint32_t word = (uint32_t)raw[j] << 16;
        memcpy(w + j, &word, sizeof(word));
    }
}

static void emit_mixed_hyper(const struct composition *c, const char *path, struct payload *payload, FILE *schedule)
{
    const size_t channels = (size_t)c->width * c->residual.streams, original = payload->position;
    unsigned expected, seen = 0, q4 = 0;
    const unsigned rank = hyper_geometry(c, &expected);
    const size_t n = channels * rank;
    float *w = checked_malloc(n * sizeof(*w));
    uint16_t *raw = checked_malloc(n * sizeof(*raw));
    char *text = read_text(path, NULL);
    fprintf(schedule, "\n#define MODEL_MIXED_HYPER 1\n#define MIX_RANK %u\n#define MIX_CHANNELS %zu\n"
                      "static const struct mixed_projection {size_t source, down, up; unsigned db, ub;} mixed_rows[]={\n", rank, channels);
    // shortcut: staged v1 has no tensor directory. Accept only the contiguous norm/down/up/inject
    // layout emitted by hyper_weights. Require exact coverage until the receipt carries offsets.
    for (const char *p = text; (p = strchr(p, '{')); ++p) {
        size_t norm, down, up, inject;
        int end = 0;
        if (sscanf(p, "{%zu, %zu, %zu, %zu}%n", &norm, &down, &up, &inject, &end) != 4 || !end ||
            !(norm < down && down < up && up < inject && inject < original) ||
            down - norm != channels * 4 || up - down != n * 2 || inject - up != n * 2) continue;
        check(++seen <= expected, "mixed hyper: ambiguous offsets");
        unsigned bits[2];
        fprintf(schedule, "{%zu,", down);
        for (unsigned i = 0; i < 2; ++i) {
            read_at(fileno(payload->file), raw, n * 2, i ? up : down);
            widen_hyper(w, raw, n);
            bits[i] = hyper_bits(w, n);
            q4 += bits[i] == 4;
            size_t bytes;
            void *packed = draft_quantize(w, i ? channels : rank, i ? rank : channels, bits[i], &bytes);
            fprintf(schedule, "%zu,", append(payload, packed, bytes));
            free(packed);
        }
        fprintf(schedule, "%u,%u},\n", bits[0], bits[1]);
    }
    check(seen == expected, "mixed hyper: expected %u reads, found %u", expected, seen);
    fputs("};\n", schedule);
    fprintf(stderr, "mixed hyper: %u Q4 and %u Q8 matrices, %zu added bytes\n", q4, 2 * seen - q4, payload->position - original);
    free(text), free(raw), free(w);
}

// shortcut: v1 has no tensor directory. Read only the general driver's typed initializers,
// never numbers in macros, shapes, PLE descriptors or the separate expert address space.
struct core_ref {
    char *digits;
    size_t offset;
    enum { KEEP, DOWN, UP, INJECT, SHARED_IN, SHARED_OUT } product;
};

struct core_refs { struct core_ref *v; size_t n, capacity; };

static char *core_offset(struct core_refs *refs, char *p, unsigned product)
{
    if (product == KEEP && !strncmp(p, "SIZE_MAX", 8)) return p + 8;
    char *end;
    size_t offset = strtoull(p, &end, 10);
    check(*p >= '0' && *p <= '9' && (*p != '0' || end == p + 1) && (*end == ',' || *end == '}'),
          "compact hyper: invalid operand");
    if (refs->n == refs->capacity) {
        refs->capacity = refs->capacity ? 2 * refs->capacity : 256;
        refs->v = checked_realloc(refs->v, refs->capacity * sizeof(*refs->v));
    }
    refs->v[refs->n++] = (struct core_ref){p, offset, product};
    return end;
}

static char *hyper_offsets(struct core_refs *refs, char *p, size_t channels, unsigned rank, bool final)
{
    const size_t first = refs->n;
    check(*p == '{' && p[1] >= '0' && p[1] <= '9', "compact hyper: missing norm");
    p = core_offset(refs, p + 1, KEEP);
    for (unsigned j = DOWN; j <= (final ? UP : INJECT); ++j) {
        check(!strncmp(p, ", ", 2), "compact hyper: missing projection");
        p = core_offset(refs, p + 2, j);
        check(refs->v[first + j].offset == refs->v[first].offset + channels * (4 + 2 * (j - 1) * rank),
              "compact hyper: noncontiguous projection");
    }
    if (final) {
        check(!strncmp(p, ", SIZE_MAX", 10), "compact hyper: unexpected final injection");
        p += 10;
    }
    check(*p == '}', "compact hyper: malformed read");
    return p + 1;
}

// {gate, up, down, mix}: three BF16 matrices of one size, back to back. The mixing row stays BF16.
static char *shared_offsets(struct core_refs *refs, char *p, size_t elements)
{
    const size_t first = refs->n;
    check(*p == '{', "compact shared: missing expert");
    for (unsigned j = 0; j < 3; ++j) {
        p = core_offset(refs, p + 1, j < 2 ? SHARED_IN : SHARED_OUT);
        check(refs->v[first + j].offset == refs->v[first].offset + 2 * j * elements && !strncmp(p, ", ", 2),
              "compact shared: noncontiguous projection");
        ++p;
    }
    p = core_offset(refs, p + 1, KEEP);
    check(*p == '}', "compact shared: malformed expert");
    return p + 1;
}

static char *core_weight(struct core_refs *refs, char *p)
{
    check(*p == '{', "compact hyper: missing matrix");
    p = core_offset(refs, p + 1, KEEP);
    int n = 0;
    sscanf(p, ", %*u%n", &n);
    check(n, "compact hyper: invalid matrix width");
    p += n;
    if (!strncmp(p, ", true", 6)) p += 6;
    check(*p == '}', "compact hyper: invalid matrix");
    return p + 1;
}

// A weight is {offset, bits[, true]}. Other fields are bare offsets, except the QSA shape and epsilon.
static char *core_fields(struct core_refs *refs, char *p, bool qsa)
{
    check(*p++ == '{', "compact hyper: invalid field list");
    if (qsa) {
        int n = 0;
        sscanf(p, "%*u, %*u, %*u, %*u, %n", &n);
        check(n, "compact hyper: invalid index geometry");
        p += n;
    }
    for (unsigned i = 0;; ++i) {
        if (qsa && i == 7) {
            char *end;
            strtof(p, &end);
            check(end != p && !strncmp(end, "f}", 2), "compact hyper: invalid index epsilon");
            return end + 2;
        }
        p = *p == '{' ? core_weight(refs, p) : core_offset(refs, p, KEEP);
        if (*p == '}') return p + 1;
        check(!strncmp(p, ", ", 2), "compact hyper: invalid fields");
        p += 2;
    }
}

static int by_core_offset(const void *a, const void *b)
{
    const struct core_ref *x = a, *y = b;
    return (x->offset > y->offset) - (x->offset < y->offset);
}

static struct core_refs hyper_directory(char *text, size_t channels, unsigned rank, unsigned expected,
                                        size_t shared_elements, unsigned experts)
{
    struct core_refs refs = {0};
    char *p = strstr(text, "static const struct weight embedding = ");
    check(p && (p = strchr(p, '{')), "compact hyper: missing embedding");
    p = core_weight(&refs, p);
    check(!strncmp(p, ", head = ", 9), "compact hyper: missing head");
    p = core_weight(&refs, p + 9);
    p = strstr(p, "static const struct hyper_w final_merge = ");
    check(p && (p = strchr(p, '{')), "compact hyper: missing final merge");
    p = hyper_offsets(&refs, p, channels, rank, true);
    unsigned reads = 0, shared = 0;
    while ((p = strchr(p, '\n')) && !strncmp(++p, "struct block_", 13)) {
        const char *fields = strchr(p, '{');
        check(fields && (p = strstr(p, " = {\n")), "compact hyper: missing block table");
        p += 5;
        while (!strncmp(p, "    {", 5)) {
            p += 5;
            const char *type = fields + 1;
            while (strncmp(type, " };", 3)) {
                if (!strncmp(type, " struct hyper_w ", 16)) {
                    p = hyper_offsets(&refs, p, channels, rank, false);
                    ++reads;
                } else if (shared_elements && !strncmp(type, " struct shared_moe_w ", 21)) {
                    p = shared_offsets(&refs, p, shared_elements);
                    ++shared;
                } else if (!strncmp(type, " size_t ", 8)) p = core_offset(&refs, p, KEEP);
                else p = core_fields(&refs, p, !strncmp(type, " struct qsa_c ", 14));
                type = strchr(type, ';');
                check(type, "compact hyper: invalid block declaration");
                if (strncmp(++type, " };", 3)) {
                    check(!strncmp(p, ", ", 2), "compact hyper: missing block field");
                    p += 2;
                }
            }
            check(!strncmp(p, "},\n", 3), "compact hyper: malformed block row");
            p += 3;
        }
        check(!strncmp(p, "};\n", 3), "compact hyper: malformed block table");
    }
    check(shared == experts, "compact shared: expected %u experts, found %u", experts, shared);
    check(reads == expected && p && !strncmp(p, "#define MODEL_PLAN ", 19) &&
          (p = strstr(p, "static const struct ahead model_plan[MODEL_PLAN] = {\n")),
          "compact hyper: incomplete reads or prefetch plan");
    p = strchr(p, '\n') + 1;
    while (!strncmp(p, "    {", 5)) {
        if (!strncmp(p, "    {0},\n", 9)) { p += 9; continue; }
        char *weights = strstr(p, "{{"), *end = strchr(p, '\n');
        check(weights && end && weights < end && core_fields(&refs, weights, false) < end, "compact hyper: invalid plan");
        p = end + 1;
    }
    check(!strncmp(p, "};\n", 3), "compact hyper: truncated plan");
    qsort(refs.v, refs.n, sizeof(*refs.v), by_core_offset);
    return refs;
}

// Rewrite only the private snapshot. The write cursor never passes unread input. Authenticate
// both streams, including every untouched byte, before allowing any QSA or draft addendum.
static void compact_hyper(const struct composition *c, char **paths, struct artifact *artifacts, bool shared)
{
    unsigned reads, experts = 0;
    const unsigned rank = hyper_geometry(c, &reads), streams = c->residual.streams;
    const size_t channels = (size_t)c->width * streams, width = c->width;
    const size_t hidden = shared ? shared_geometry(c, channels, &experts) : 0;
    const size_t shape[][2] = {[DOWN] = {rank, channels}, [UP] = {channels, rank}, [INJECT] = {streams, channels},
                               [SHARED_IN] = {hidden, width}, [SHARED_OUT] = {width, hidden}};
    check(c->epilogue_count && c->epilogue->tech == TECH_HYPER_READ && c->epilogue->p.hyper.rank == rank,
          "compact hyper: incompatible final merge");
    size_t length;
    char *text = read_text(paths[SCHEDULE], &length), sha[65];
    sha256_bytes((uint8_t *)text, length, sha);
    check(!strcmp(sha, artifacts[SCHEDULE].sha) && strlen(text) == length, "compact hyper: schedule changed");
    struct core_refs refs = hyper_directory(text, channels, rank, reads, hidden * width, experts);
    const size_t original = artifacts[CORE].bytes;
    FILE *core = fopen(paths[CORE], "r+b");
    char *extra = NULL;
    size_t extra_bytes;
    FILE *table = open_memstream(&extra, &extra_bytes);
    check(core && table, "compact hyper: cannot open snapshot");
    // moe.c comes before group32.h, so the schedule declares the kernel its shared experts call.
    if (shared) fputs("\n#define MODEL_COMPACT_SHARED 1\nstatic void g32_product(size_t offset, unsigned bits, unsigned rows, "
                      "unsigned cols, const float *x, float *y, unsigned tokens);", table);
    fprintf(table, "\n#define MODEL_COMPACT_HYPER 1\n#define MODEL_MIXED_HYPER 1\n#define MIX_RANK %u\n#define MIX_CHANNELS %zu\n"
                   "static const struct mixed_projection {size_t source, down, up; unsigned db, ub;} mixed_rows[]={\n", rank, channels);
    CC_SHA256_CTX source, target;
    CC_SHA256_Init(&source), CC_SHA256_Init(&target);
    size_t at = 0, out = 0, down = 0, shared_saved = 0;
    unsigned db = 0, q4 = 0;
    enum { CHUNK = 1 << 20 };
    size_t capacity = CHUNK;
    uint16_t *raw = checked_malloc(capacity);
    for (size_t i = 0; i <= refs.n; ++i) {
        struct core_ref *ref = refs.v + i;
        size_t offset = i == refs.n ? original : ref->offset;
        check(offset >= at && (i == refs.n || (offset < original &&
              (!ref->product || !i || offset != refs.v[i-1].offset))), "compact hyper: overlapping or invalid operand");
        while (at < offset) {
            size_t n = offset - at < CHUNK ? offset - at : CHUNK;
            read_at(fileno(core), raw, n, at);
            CC_SHA256_Update(&source, raw, (CC_LONG)n);
            CC_SHA256_Update(&target, raw, (CC_LONG)n);
            check(fwrite(raw, 1, n, core) == n, "compact hyper: copy failed");
            at += n, out += n;
        }
        if (i == refs.n) break;
        // Offsets can only shrink. Keep each replacement inside the original decimal field.
        char digits[32];
        const int width = (int)strspn(ref->digits, "0123456789");
        check(snprintf(digits, sizeof(digits), "%*zu", width, out) == width && width < (int)sizeof(digits),
              "compact hyper: invalid offset width");
        memcpy(ref->digits, digits, width);
        if (!ref->product) continue;
        const size_t rows = shape[ref->product][0], cols = shape[ref->product][1], count = rows * cols;
        check(count * 2 <= original - at && count <= UINT32_MAX / 2 && !(out % 4), "compact hyper: invalid projection extent");
        if (count * 2 > capacity) {
            capacity = count * 2;
            raw = checked_realloc(raw, capacity);
        }
        read_at(fileno(core), raw, count * 2, at);
        CC_SHA256_Update(&source, raw, (CC_LONG)(count * 2));
        float *w = checked_malloc(count * sizeof(*w));
        widen_hyper(w, raw, count);
        unsigned bits = ref->product >= INJECT ? 8 : hyper_bits(w, count);
        q4 += bits == 4;
        size_t bytes;
        void *packed = draft_quantize(w, rows, cols, bits, &bytes);
        free(w);
        if (ref->product == DOWN) down = out, db = bits;
        if (ref->product == UP) fprintf(table, "{%zu,%zu,%zu,%u,%u},\n", down, down, out, db, bits);
        check(bytes < count * 2 && !(bytes % 4) && fwrite(packed, 1, bytes, core) == bytes, "compact hyper: pack failed");
        CC_SHA256_Update(&target, packed, (CC_LONG)bytes);
        free(packed);
        if (ref->product >= SHARED_IN) shared_saved += count * 2 - bytes;
        at += count * 2, out += bytes;
    }
    free(raw), free(refs.v);
    finish_hash(&source, sha);
    check(!strcmp(sha, artifacts[CORE].sha) && !fflush(core) && !ftruncate(fileno(core), out) && !fclose(core),
          "compact hyper: source changed or rewrite failed");
    finish_hash(&target, sha);
    file_hash_free(artifacts[CORE].proof);
    artifacts[CORE] = hash_artifact(paths[CORE], sha, out, NULL);
    fprintf(table, "};\n#undef OPERAND_BYTES\n#define OPERAND_BYTES %zu\n", out);
    check(!ferror(table) && !fclose(table), "compact hyper: cannot finish projection table");
    text = checked_realloc(text, length + extra_bytes);
    memcpy(text + length, extra, extra_bytes);
    free(extra);
    length += extra_bytes;
    sha256_bytes((uint8_t *)text, length, sha);
    FILE *schedule = fopen(paths[SCHEDULE], "wb");
    check(schedule && fwrite(text, 1, length, schedule) == length && !fclose(schedule), "compact hyper: cannot write schedule");
    free(text);
    file_hash_free(artifacts[SCHEDULE].proof);
    artifacts[SCHEDULE] = hash_artifact(paths[SCHEDULE], sha, length, NULL);
    fprintf(stderr, "compact hyper: %u Q4 and %u Q8 matrices, %zu saved bytes\n", q4, 3 * reads + 2 - q4,
            original - out - shared_saved);
    if (shared) fprintf(stderr, "compact shared: %u Q8 matrices, %zu saved bytes\n", 3 * experts, shared_saved);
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
        fprintf(schedule, "    [%u] = {%u, %u, %u, %u, %zu, %zu, %zu, {0, 0}, SIZE_MAX, SIZE_MAX, SIZE_MAX, 0},\n",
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
                             const struct artifact *base, const char *df_config, size_t df_bytes, unsigned groups, unsigned q3, bool compact, bool shared, char pin[65])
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
    if (r->expert_order) fprintf(out, ",\"expert_order_sha256\":\"%.64s\"", r->expert_order);
    if (r->draft_routes) fprintf(out, ",\"draft_routes_sha256\":\"%.64s\"", r->draft_routes);
    if (groups) fprintf(out, ",\"head_layout\":{\"groups\":%u,\"q3_after\":%u}", groups, q3);
    if (compact) fputs(",\"hyper\":\"compact-g32-v1\"", out);
    else if (r->mixed_hyper) fputs(",\"hyper\":\"mixed-g32-v1\"", out);
    if (shared) fputs(",\"shared_expert\":\"compact-q8g32-v1\"", out);
    if (r->dflash && r->compact == 1)
        fprintf(out, ",\"dflash\":{\"checkpoint_sha256\":\"%.64s\",\"config_sha256\":\"%s\","
                     "\"format\":\"mixed-g32-v1\",\"embedded_bytes\":%zu,\"shared_readout\":true,\"shared_embedding\":true}",
                r->dflash, df_config, df_bytes);
    else if (r->dflash)
        fprintf(out, ",\"dflash\":{\"checkpoint_sha256\":\"%.64s\",\"config_sha256\":\"%s\","
                     "\"ffn_bits\":%u,\"codebook_bits\":%u,\"embedded_bytes\":%zu,\"shared_readout\":true,\"shared_embedding\":true}",
                r->dflash, df_config, r->compact ? r->compact : 4, r->compact ? 4 : 8, df_bytes);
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

static bool compact_setting(const char *name, bool allowed, const char *needs)
{
    const char *mode = getenv(name);
    const bool on = mode && !strcmp(mode, "1");
    check(!mode || !strcmp(mode, "0") || (on && allowed), "%s: expected 0 or 1 with %s", name, needs);
    return on;
}

void link_staged_package(const struct staged_link_request *r)
{
    const bool compact = compact_setting("MODELC_HYPER_COMPACT", r->mixed_hyper, "--hyper mixed");
    const bool shared = compact_setting("MODELC_SHARED_COMPACT", compact, "MODELC_HYPER_COMPACT=1");
    if (shared) {  // a runtime without the packed kernel would read the Q8 bytes as BF16
        char *kernel = read_text(RUNTIME_DIR "/tech/moe.c", NULL);
        check(strstr(kernel, "MODEL_COMPACT_SHARED"), "MODELC_SHARED_COMPACT: the runtime has no packed shared expert");
        free(kernel);
    }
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

    if (r->expert_order) {
        reorder_staged_experts(m->composition, paths[EXPERTS], paths[SCHEDULE], r->expert_order, artifacts[EXPERTS].bytes);
        file_hash_free(artifacts[EXPERTS].proof);
        file_hash_free(artifacts[SCHEDULE].proof);
        artifacts[EXPERTS] = hash_artifact(paths[EXPERTS], NULL, artifacts[EXPERTS].bytes, NULL);
        artifacts[SCHEDULE] = hash_artifact(paths[SCHEDULE], NULL, 0, NULL);
    }
    struct draft_layout layout = {0};
    if (r->draft_routes) layout = layout_readout(m->composition, r->draft_routes, lower, paths, &artifacts[CORE]);
    if (compact) compact_hyper(m->composition, paths, artifacts, shared);
    const struct artifact base = artifacts[CORE];
    if (r->qsa_weights) upgrade_qsa(m->composition, paths, artifacts);
    char df_config[65] = {0};
    size_t before_df = artifacts[CORE].bytes;
    if (r->dflash || (r->mixed_hyper && !compact)) {
        FILE *core = fopen(paths[CORE], "a+b"), *schedule = fopen(paths[SCHEDULE], "a");
        check(core && schedule, "link-staged: cannot open draft addendum");
        struct payload payload = {core, before_df};
        if (r->mixed_hyper && !compact) emit_mixed_hyper(m->composition, paths[SCHEDULE], &payload, schedule);
        before_df = payload.position;
        if (r->draft_routes) emit_draft_routes(schedule, r->draft_routes, lower, m->composition->layers);
        emit_head_layout(schedule, &payload, m->composition, layout);
        if (r->dflash) emit_dflash(m->composition, r->dflash, &payload, schedule, df_config, r->compact);
        fprintf(schedule, "#undef OPERAND_BYTES\n#define OPERAND_BYTES %zu\n", payload.position);
        check(!ferror(schedule) && !fclose(schedule) && !fclose(core), "link-staged: cannot finish drafter");
        for (unsigned i = 0; i <= CORE; ++i) {
            if (i == FORWARD) continue;
            struct artifact old = artifacts[i];
            artifacts[i] = hash_artifact_range(paths[i], NULL, i == CORE ? payload.position : 0, &old, false);
            file_hash_free(old.proof);
        }
    }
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
                     published_ple ? ple : NULL, (size_t)artifacts[PLE].bytes, &base, df_config, artifacts[CORE].bytes - before_df, layout.groups, layout.q3, compact, shared, pin);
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
