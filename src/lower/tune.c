#include "tune.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <fts.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../eval/bench.h"

static const unsigned LENGTHS[TUNE_LENGTHS] = {8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024};
static const unsigned STEPS[TUNE_STEPS] = {1, 2, 3, 4, 5, 6, 7, 8};  // the runtime's DRAFT_MAX + 1
enum { REPEATS = 3, NEVER = 257 };  // NEVER: above the runtime's 256-token block, the SME path is never taken

// The constants of enum KNOB_*: the runtime's env setting (MODEL_<env>, NULL: compile-time only), its schedule.h
// define (the env value times scale) and its default, which the A/B runs keep unless a candidate wins.
static const struct knob { const char *env, *define; unsigned scale, fallback; } KNOBS[TUNE_KNOBS] = {
    [KNOB_UNIT] = {"UNIT_BYTES", "UNIT_BYTES", 1, 16384},
    [KNOB_PREFETCH] = {"PREFETCH_KB", "PREFETCH_BYTES", 1024, 4096},
    [KNOB_SMALL] = {"SMALL_KB", "SMALL_BYTES", 1024, 0},
    [KNOB_ATTEND] = {"ATTEND_MAIN", "ATTEND_MAIN", 1, 0},
    [KNOB_SPIN] = {"SPIN_US", "SPIN_NS", 1000, 20},
    [KNOB_SME_WIDE] = {"SME_WIDE", "SME_WIDE", 1, 2048},
    [KNOB_SME_INT16] = {"SME_INT16", "SME_INT16", 1, 15},
    [KNOB_GPU_GROUPS] = {"GPU_GROUPS", "TUNE_GPU_GROUPS", 1, 48},
    [KNOB_GPU_SHORT] = {"GPU_SHORT", "TUNE_GPU_SHORT", 1, 96},
    [KNOB_GPU_SPLIT] = {"GPU_SPLIT", "TUNE_GPU_SPLIT", 1, 0},
    [KNOB_GPU_STAGING] = {"GPU_STAGING", "TUNE_GPU_STAGING", 1, 0},
    [KNOB_KV] = {"KV", "KV_FORMAT", 1, 0},
    [KNOB_KIVI_FROM] = {"KIVI_FROM", "KIVI_FROM", 1, 1024},
    [KNOB_EXPERT_PREFETCH] = {"PREFETCH", "TUNE_EXPERT_PREFETCH", 1, 0},
    [KNOB_EXPERT_SLOTS] = {"SLOTS", "TUNE_EXPERT_SLOTS", 1, 0},
};

// The A/B discipline: each candidate runs against the current choice in the order A B B A, ROUNDS times, with both
// processes resident; it replaces the choice only beyond NOISE (3%), so noise keeps the default. Quality: score rows
// of QUALITY_TOKENS per language (16 x 512 for the SME path: paired SE ~0.001 nat on the 0.5B).
enum { ROUNDS = 1, CANDIDATES = 4, QUALITY_TOKENS = 8192, LONG_CONTEXT = 4096 };

static unsigned tune_languages(const struct panels *p)
{
    const unsigned prose = p->mask & ((1u << LANGUAGES_PROSE) - 1);
    return prose ? prose : 1u << __builtin_ctz(p->mask);
}
enum { SWEEP_MOST = 5, EXPERT_BUDGET_STEP = 256 << 20 };
static const double NOISE = 0.03;
static const double CLEAR = 0.15;  // both B runs this much slower than the first A: the last A is skipped (clearly_slower)

enum { POOL_KNOBS = KNOB_SME_WIDE };
static const unsigned POOL_VALUES[POOL_KNOBS][3] = {
    [KNOB_UNIT] = {16384, 8192, 32768}, [KNOB_PREFETCH] = {4096, 2048, 8192}, [KNOB_SMALL] = {0, 1024},
    [KNOB_ATTEND] = {0, 512}, [KNOB_SPIN] = {20, 5, 50},
};
static const int POOL_COUNTS[POOL_KNOBS] = {3, 3, 2, 2, 3};

struct expert_grid {
    unsigned prefetch[2], slots[3];  // baseline first; 0 slots[0] means no stream to compare
    size_t core_bytes;
};

static void digest_hex(CC_SHA256_CTX *digest, char hex[65])
{
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(bytes, digest);
    for (size_t i = 0; i < sizeof(bytes); ++i) snprintf(hex + 2 * i, 3, "%02x", bytes[i]);
}

static int source_order(const FTSENT **a, const FTSENT **b)
{
    return strcmp((*a)->fts_name, (*b)->fts_name);
}

static bool runtime_id_at(const char *directory, char id[65])
{
    char *source = checked_strdup(directory);
    char *roots[] = {source, NULL};
    FTS *tree = fts_open(roots, FTS_LOGICAL | FTS_NOCHDIR, source_order);
    if (!tree) {
        free(source);
        return false;
    }
    CC_SHA256_CTX digest;
    CC_SHA256_Init(&digest);
    bool ok = true;
    for (FTSENT *entry; ok;) {
        errno = 0;
        if (!(entry = fts_read(tree))) {
            ok = errno == 0;
            break;
        }
        if (entry->fts_info == FTS_D || entry->fts_info == FTS_DP) continue;
        if (entry->fts_info != FTS_F) {
            ok = false;
            break;
        }
        FILE *file = fopen(entry->fts_path, "rb");
        if (!file) {
            ok = false;
            break;
        }
        CC_SHA256_CTX contents;
        CC_SHA256_Init(&contents);
        unsigned char buffer[16384];
        for (size_t n; (n = fread(buffer, 1, sizeof(buffer), file));)
            CC_SHA256_Update(&contents, buffer, (CC_LONG)n);
        ok = !ferror(file);
        fclose(file);
        char hash[65];
        digest_hex(&contents, hash);
        CC_SHA256_Update(&digest, entry->fts_path, entry->fts_pathlen + 1);
        CC_SHA256_Update(&digest, hash, 64);
    }
    fts_close(tree);
    free(source);
    if (ok) digest_hex(&digest, id);
    return ok;
}

bool tuning_runtime_id(char id[65])
{
    return runtime_id_at(RUNTIME_DIR, id);
}

static bool same_runtime(const struct tune_inputs *r)
{
    char id[65];
    return r && r->runtime_id && tuning_runtime_id(id) && !strcmp(id, r->runtime_id);
}

static void hash_file(CC_SHA256_CTX *digest, const char *path)
{
    char hash[65];
    sha256_file(path, hash);
    CC_SHA256_Update(digest, hash, 64);
}

// The key keeps everything that can move a timing or a choice, whole. Not narrowed, on purpose: the compiler executable
// (it holds the search itself, the link flags and struct tuning's layout, which a complete record is a copy of), all of
// runtime/ (linked into the measured binary) and the OS build (scheduler, Metal driver). Only the host name is replaced,
// by the hardware UUID: it follows the network, so moving a laptop threw hours of tuning away.
static bool sweep_cache_id(const struct tune_inputs *r, const struct target *target, const struct panels *p,
                           const struct tuning *t, unsigned formats, bool experts, char id[65])
{
    // score inherits caller overrides. A measured pool size overrides MODEL_THREADS for every scored candidate.
    extern char **environ;
    for (char **entry = environ; *entry; ++entry)
        if ((!strncmp(*entry, "MODEL_", 6) || !strncmp(*entry, "QWEN_", 5))
            && strcmp(*entry, "MODEL_QSA=0") && strcmp(*entry, "MODEL_QSA=1")
            && !(t->threads && !strncmp(*entry, "MODEL_THREADS=", 14))
            && !(t->native_memory_limit && (!strncmp(*entry, "MODEL_MEMORY=", 13)
                                          || !strncmp(*entry, "QWEN_MEMORY=", 12)))) return false;
    struct utsname host = {0};
    char compiler[PATH_MAX];
    uint32_t length = sizeof(compiler);
    if (!r || !r->runtime_id || uname(&host) || _NSGetExecutablePath(compiler, &length)) return false;
    uuid_t hardware;
    if (gethostuuid(hardware, &(const struct timespec){.tv_sec = 5})) return false;
    memset(host.nodename, 0, sizeof(host.nodename));
    memcpy(host.nodename, hardware, sizeof(hardware));
    unsigned active;
    size_t cpu_size = sizeof(active);
    if (sysctlbyname("hw.activecpu", &active, &cpu_size, NULL, 0) || cpu_size != sizeof(active) || !active) return false;

    CC_SHA256_CTX digest;
    CC_SHA256_Init(&digest);
    static const char version[] = "modelc tune sweeps v9";
    CC_SHA256_Update(&digest, version, sizeof(version));
    CC_SHA256_Update(&digest, r->runtime_id, 64);
    if (r->metallib) {
        // The same staged library is embedded in the starter and final links. Key on its bytes, not the tool path.
        struct stat library;
        if (stat(r->metallib, &library) || !S_ISREG(library.st_mode) || library.st_size <= 0 || access(r->metallib, R_OK)) return false;
        CC_SHA256_Update(&digest, "linked-metallib", sizeof("linked-metallib"));
        hash_file(&digest, r->metallib);
    }
    CC_SHA256_Update(&digest, &host, sizeof(host));
    // The host profile's identities and capabilities, without the noisy measured rates.
    CC_SHA256_Update(&digest, target, offsetof(struct target, smopa));
    const int priority[] = {getpriority(PRIO_PROCESS, 0), getpriority(PRIO_DARWIN_PROCESS, 0)};
    CC_SHA256_Update(&digest, priority, sizeof(priority));
    CC_SHA256_Update(&digest, &active, sizeof(active));
    const char *cap = getenv("MODELC_THREADS");
    if (!cap) cap = "";
    CC_SHA256_Update(&digest, cap, (CC_LONG)strlen(cap) + 1);
    const char *metal_arch = getenv("MODELC_METAL_ARCH"), *pool_wait = getenv("MODEL_POOL_WFET");
    if (metal_arch && *metal_arch) {
        CC_SHA256_Update(&digest, "metal-arch", sizeof("metal-arch"));
        CC_SHA256_Update(&digest, metal_arch, (CC_LONG)strlen(metal_arch) + 1);
    }
    const char *qsa = getenv("MODEL_QSA");
    if (qsa && !strcmp(qsa, "1")) CC_SHA256_Update(&digest, "qsa", sizeof("qsa"));
    const char *hybrid = getenv("MODELC_METAL_HYBRID");
    if (hybrid && !strcmp(hybrid, "1")) CC_SHA256_Update(&digest, "metal-hybrid", sizeof("metal-hybrid"));
    if (pool_wait && !strcmp(pool_wait, "1")) CC_SHA256_Update(&digest, "wfet", sizeof("wfet"));
    CC_SHA256_Update(&digest, &t->expert_budget, sizeof(t->expert_budget));
    CC_SHA256_Update(&digest, &memory_budget, sizeof(memory_budget));
    CC_SHA256_Update(&digest, &t->native_memory, sizeof(t->native_memory));
    CC_SHA256_Update(&digest, &t->native_memory_limit, sizeof(t->native_memory_limit));
    CC_SHA256_Update(&digest, &t->serial_abba, sizeof(t->serial_abba));
    CC_SHA256_Update(&digest, &t->threads, sizeof(t->threads));
    CC_SHA256_Update(&digest, &t->sme_units, sizeof(t->sme_units));
    CC_SHA256_Update(&digest, t->knobs, sizeof(t->knobs));
    CC_SHA256_Update(&digest, &formats, sizeof(formats));
    CC_SHA256_Update(&digest, &experts, sizeof(experts));
    char *tool;
    run_program((const char *const[]){"xcrun", "clang", "--version", NULL}, NULL, &tool);
    CC_SHA256_Update(&digest, tool, (CC_LONG)strlen(tool) + 1);
    free(tool);
    run_program((const char *const[]){"xcrun", "-sdk", "macosx", "--show-sdk-build-version", NULL}, NULL, &tool);  // the default SDK can be a CLT one xcodebuild cannot read
    CC_SHA256_Update(&digest, tool, (CC_LONG)strlen(tool) + 1);
    free(tool);
    hash_file(&digest, compiler);
    // The generated driver and schedule identify the composition, widths and KV state. The sweep's quality
    // decisions also depend on the exact payload, experts and score rows, even at the same shape.
    hash_file(&digest, r->schedule);
    char *forward = path_sibling(r->schedule, "forward.h");
    if (file_exists(forward)) hash_file(&digest, forward);
    free(forward);
    if (r->payload_hash) {
        char hash[65];
        sha256_file_reuse(r->weights, hash, r->payload_hash);
        CC_SHA256_Update(&digest, hash, 64);
    } else hash_file(&digest, r->weights);
    if (experts) {
        char *side = checked_malloc(strlen(r->weights) + sizeof(".experts"));
        strcat(strcpy(side, r->weights), ".experts");
        if (r->experts_hash) {
            char hash[65];
            sha256_file_reuse(side, hash, r->experts_hash);
            CC_SHA256_Update(&digest, hash, 64);
        } else hash_file(&digest, side);
        free(side);
    }
    const unsigned languages = tune_languages(p);
    CC_SHA256_Update(&digest, &p->mask, sizeof(p->mask));
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (languages >> lang & 1) CC_SHA256_Update(&digest, p->ids[lang], QUALITY_TOKENS * sizeof(uint32_t));
    digest_hex(&digest, id);
    return true;
}

static bool read_sweep_cache(const char *path, const char *id, unsigned formats, const struct expert_grid *expert,
                             struct tuning *t, int *receipt)
{
    const int fd = open(path, (receipt ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat status;
    char text[512];
    const ssize_t size = fstat(fd, &status) == 0 && S_ISREG(status.st_mode) && status.st_size < (off_t)sizeof(text)
                         ? read(fd, text, sizeof(text)) : -1;
    if (size <= 0 || size >= (ssize_t)sizeof(text) || memchr(text, 0, (size_t)size)) {
        close(fd);
        return false;
    }
    text[size] = 0;
    const char *error = NULL;
    struct json *record = json_parse(text, &error);
    const struct json *key = json_get(record, "key"), *kv = json_get(record, "kv");
    const struct json *wide = json_get(record, "sme_wide"), *mask = json_get(record, "sme_int16");
    const struct json *prefetch = json_get(record, "expert_prefetch"), *slots = json_get(record, "expert_slots");
    const struct json *measured = json_get(record, "expert_measured");
    const struct json *units = json_get(record, "units"), *threads = json_get(record, "threads"), *pool = json_get(record, "pool");
    const bool streamed = measured && measured->type == JSON_BOOL && measured->boolean;
    bool valid = key && key->type == JSON_STRING && key->count == 64 && !memcmp(key->string, id, 64)
                 && units && units->type == JSON_NUMBER && (units->number == 1 || units->number == 2)
                 && threads && threads->type == JSON_NUMBER && threads->number >= 0 && threads->number <= 64
                 && trunc(threads->number) == threads->number
                 && pool && pool->type == JSON_ARRAY && pool->count == POOL_KNOBS
                 && kv && kv->type == JSON_NUMBER && kv->number >= 0 && kv->number <= 5 && trunc(kv->number) == kv->number
                 && kv->number != 2 && (formats >> (unsigned)kv->number & 1)
                 && wide && wide->type == JSON_NUMBER
                 && (wide->number == 1024 || wide->number == 2048 || wide->number == 3072 || wide->number == 4096)
                 && mask && mask->type == JSON_NUMBER && mask->number >= 0 && mask->number <= 15
                 && trunc(mask->number) == mask->number
                 && measured && measured->type == JSON_BOOL && (!streamed || (expert && expert->slots[0]))
                 && prefetch && prefetch->type == JSON_NUMBER && slots && slots->type == JSON_NUMBER
                 && (prefetch->number == 0 || (streamed && prefetch->number == expert->prefetch[0]))
                 && (slots->number == 0 || (streamed && (slots->number == expert->slots[1] || slots->number == expert->slots[2])));
    for (int k = 0; valid && k < POOL_KNOBS; ++k) {
        const struct json *choice = pool->items + k;
        bool allowed = false;
        if (choice->type == JSON_NUMBER)
            for (int i = 0; i < POOL_COUNTS[k]; ++i) allowed |= choice->number == POOL_VALUES[k][i];
        valid = allowed;
    }
    if (valid) {
        t->threads = (unsigned)threads->number, t->sme_units = (unsigned)units->number;
        for (int k = 0; k < POOL_KNOBS; ++k) t->knobs[k] = (unsigned)pool->items[k].number;
        t->knobs[KNOB_KV] = (unsigned)kv->number;
        t->knobs[KNOB_SME_WIDE] = (unsigned)wide->number;
        t->knobs[KNOB_SME_INT16] = (unsigned)mask->number;
        t->expert_tuned = streamed;
        t->knobs[KNOB_EXPERT_PREFETCH] = (unsigned)prefetch->number;
        t->knobs[KNOB_EXPERT_SLOTS] = (unsigned)slots->number;
    }
    json_free(record);
    if (valid && receipt) *receipt = fd;
    else close(fd);
    return valid;
}

static void write_sweep_cache(const char *path, const char *id, const struct tuning *t, int *provisional)
{
    char *temporary = checked_malloc(strlen(path) + sizeof(".XXXXXX"));
    strcat(strcpy(temporary, path), ".XXXXXX");
    const int fd = mkstemp(temporary);
    if (fd >= 0) {
        const bool written = dprintf(fd, "{\"key\":\"%s\",\"units\":%u,\"threads\":%u,\"pool\":[%u,%u,%u,%u,%u],"
                        "\"kv\":%u,\"sme_wide\":%u,\"sme_int16\":%u,\"expert_measured\":%s,"
                        "\"expert_prefetch\":%u,\"expert_slots\":%u}\n",
                    id, t->sme_units, t->threads, t->knobs[KNOB_UNIT], t->knobs[KNOB_PREFETCH], t->knobs[KNOB_SMALL],
                    t->knobs[KNOB_ATTEND], t->knobs[KNOB_SPIN],
                    t->knobs[KNOB_KV], t->knobs[KNOB_SME_WIDE], t->knobs[KNOB_SME_INT16], t->expert_tuned ? "true" : "false",
                    t->knobs[KNOB_EXPERT_PREFETCH], t->knobs[KNOB_EXPERT_SLOTS]) > 0;
        if (provisional && written && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 && !renamex_np(temporary, path, RENAME_EXCL)) {
            // A stopped tune can resume here. Until native validation, retain the exact inode and leave any existing receipt alone.
            *provisional = fd;
        } else if (!provisional && written) {
            if (close(fd) == 0) rename(temporary, path);
        } else {
            close(fd);
        }
        unlink(temporary);
    }
    free(temporary);
}

static struct tune_cache open_tune_cache(const struct tune_inputs *r, const struct target *target, const struct panels *p,
                                         const struct tuning *t, unsigned formats, bool experts, const char *directory)
{
    struct tune_cache cache = {.sweep_fd = -1, .complete_fd = -1};
    if (same_runtime(r) && sweep_cache_id(r, target, p, t, formats, experts, cache.id)) {
        char name[sizeof("tune-.complete.bin") + 64];
        snprintf(name, sizeof(name), "tune-%s.json", cache.id);
        cache.sweeps = path_join(directory, name);
        snprintf(name, sizeof(name), "tune-%s.complete.bin", cache.id);
        cache.complete = path_join(directory, name);
    }
    return cache;
}

// A native snapshot belongs to the exact compiler executable in the key. struct tuning contains only values.
struct complete_tune {
    char key[64], sha[64];
    struct {
        struct tuning tuning;
        unsigned gpu;
    } payload;
};

static bool read_complete_tune(const struct tune_cache *cache, bool gpu, bool expert, struct tuning *t, int *receipt)
{
    if (!cache->complete) return false;
    const int fd = open(cache->complete, (receipt ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat status;
    struct complete_tune record;
    const bool whole = !fstat(fd, &status) && S_ISREG(status.st_mode) && status.st_size == (off_t)sizeof(record)
                       && read(fd, &record, sizeof(record)) == (ssize_t)sizeof(record);
    if (!whole || memcmp(record.key, cache->id, 64)) {
        close(fd);
        return false;
    }
    char sha[65];
    sha256_bytes((const uint8_t *)&record.payload, sizeof(record.payload), sha);
    if (memcmp(record.sha, sha, 64) || record.payload.gpu != gpu || !record.payload.tuning.measured
        || record.payload.tuning.expert_tuned != expert) {
        close(fd);
        return false;
    }
    *t = record.payload.tuning;
    t->complete_cached = t->sweeps_cached = true;
    t->cached_seconds = t->seconds;
    if (receipt) *receipt = fd;
    else close(fd);
    return true;
}

static void write_complete_tune(const struct tune_cache *cache, bool gpu, const struct tuning *t)
{
    struct complete_tune record = {0};
    memcpy(record.key, cache->id, 64);
    record.payload.tuning = *t, record.payload.gpu = gpu;
    char sha[65];
    sha256_bytes((const uint8_t *)&record.payload, sizeof(record.payload), sha);
    memcpy(record.sha, sha, 64);
    char *temporary = checked_malloc(strlen(cache->complete) + sizeof(".XXXXXX"));
    strcat(strcpy(temporary, cache->complete), ".XXXXXX");
    const int fd = mkstemp(temporary);
    if (fd >= 0) {
        const bool whole = write(fd, &record, sizeof(record)) == (ssize_t)sizeof(record);
        if (close(fd) == 0 && whole) rename(temporary, cache->complete);
        unlink(temporary);
    }
    free(temporary);
}

void tuning_finish_cache(struct tune_cache *cache, const struct tuning *t, bool agrees, const char *runtime_id)
{
    const int used[] = {cache->sweep_fd, cache->complete_fd};
    for (size_t i = 0; i < sizeof(used) / sizeof(*used); ++i) {
        if (used[i] < 0) continue;
        // A concurrent compiler can replace the pathname. Invalidate the rejected file through its open descriptor.
        if (!agrees && ftruncate(used[i], 0)) fprintf(stderr, "tune: cannot invalidate rejected receipt: %s\n", strerror(errno));
        close(used[i]);
    }
    char id[65];
    if (agrees && runtime_id && (cache->save_sweeps || cache->save_complete) && tuning_runtime_id(id) && !strcmp(id, runtime_id)) {
        if (cache->save_sweeps) write_sweep_cache(cache->sweeps, cache->id, t, NULL);
        if (cache->save_complete) write_complete_tune(cache, cache->initial_gpu, t);
    }
    free(cache->sweeps), free(cache->complete);
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

void tuning_defaults(struct tuning *t, bool sme2)
{
    memset(t, 0, sizeof(*t));
    t->sme_tokens = t->sme_tokens_eco = 32, t->sme_units = sme2 ? 2 : 1, t->threads = 0;
    // Speed: the GPU from 96 tokens (48 in serve). Eco: with SME never, its ~40% less energy; without, as speed.
    t->gpu_tokens = 96, t->gpu_tokens_serve = 48;
    t->gpu_tokens_eco = sme2 ? 0 : 96, t->gpu_tokens_eco_serve = sme2 ? 0 : 48;
    t->split_share = 0.6;
    for (int k = 0; k < TUNE_KNOBS; ++k) t->knobs[k] = KNOBS[k].fallback;
}

// A knob's setting. The runtime takes any MODEL_PREFETCH as an explicit depth and then reads every expert it predicts,
// even with MODEL_ADAPTIVE_PLAN=1; a shipped binary sets neither and reads only those worth it. So the full depth, the
// starter binary's default, is measured by leaving MODEL_PREFETCH out. 0 turns read-ahead off either way.
static void knob_setting(char text[48], int knob, unsigned value)
{
    if (knob == KNOB_EXPERT_PREFETCH && value) snprintf(text, 48, "MODEL_ADAPTIVE_PLAN=1");
    else snprintf(text, 48, "MODEL_%s=%u", KNOBS[knob].env, value);
}

// The runtime's environment for a measurement: extra (NULL-terminated, or NULL), then the choices made so far that
// extra does not set.
struct environment { char text[TUNE_KNOBS + 4][48]; const char *list[TUNE_KNOBS + 10]; };

static const char *const *environment_limit(struct environment *e, const struct tuning *t, const char *const *extra, size_t limit)
{
    int n = 0, used = 0;
    for (; extra && extra[n]; ++n) e->list[n] = extra[n];
    const int given = n;
    for (int k = 0; k < TUNE_KNOBS + 4; ++k) {
        if ((k == KNOB_EXPERT_PREFETCH || k == KNOB_EXPERT_SLOTS) &&
            (!t->expert_tuned || (k == KNOB_EXPERT_SLOTS && !t->knobs[k]))) continue;
        if (k < TUNE_KNOBS && KNOBS[k].env) knob_setting(e->text[used], k, t->knobs[k]);
        else if (k == TUNE_KNOBS && t->threads) snprintf(e->text[used], 48, "MODEL_THREADS=%u", t->threads);
        else if (k == TUNE_KNOBS + 1) snprintf(e->text[used], 48, "MODEL_SME_UNITS=%u", t->sme_units);
        else if (k == TUNE_KNOBS + 2 && t->expert_budget) snprintf(e->text[used], 48, "MODEL_BUDGET=%zu", t->expert_budget);
        else if (k == TUNE_KNOBS + 3 && limit) snprintf(e->text[used], 48, "MODEL_MEMORY=%zuK", limit / 1024);
        else continue;
        const size_t name = strcspn(e->text[used], "=") + 1;
        bool set = false;
        for (int i = 0; i < given; ++i) set |= !strncmp(e->list[i], e->text[used], name);
        if (!set) e->list[n++] = e->text[used++];
    }
    e->list[n] = NULL;
    return e->list;
}

static size_t child_memory(const struct tuning *t, size_t room)
{
    const size_t inherited = t->native_memory_limit;
    if (inherited && (!room || inherited < room)) room = inherited;
    return room / 1024 * 1024;
}

static const char *const *environment(struct environment *e, const struct tuning *t, const char *const *extra)
{
    return environment_limit(e, t, extra, child_memory(t, t->native_memory));
}

static size_t comparison_memory(const struct tuning *t)
{
    return child_memory(t, t->serial_abba ? t->native_memory : t->native_memory / 2);
}

// Prefill time and energy (process + GPU) at the first `lengths` lengths (best of REPEATS, of one past one block), and
// the process start-up beyond the first request's own time and energy.
static double prefill_curve(const char *binary, const struct tuning *t, const char *const *settings, const uint32_t *ids,
                            bool gpu, int lengths, double *ms, double *joules, double *startup_joules)
{
    struct environment e;
    struct server s;
    const double start = now_ms();
    server_open(&s, binary, environment(&e, t, settings));
    const struct measurement first = server_bench(&s, ids, LENGTHS[0] + 1, LENGTHS[0]);
    const double startup = now_ms() - start - first.prefill_ms - first.decode_ms;
    *startup_joules = server_joules(&s) - first.joules;
    s.gpu_energy = gpu;
    for (int i = 0; i < lengths; ++i) {
        const int repeats = t->expert_budget || LENGTHS[i] > 256 ? 1 : REPEATS;
        const struct measurement m = server_best(&s, ids, LENGTHS[i] + 1, LENGTHS[i], repeats);
        ms[i] = m.prefill_ms, joules[i] = m.joules + (isnan(m.gpu_joules) ? 0 : m.gpu_joules);
    }
    server_close(&s);
    return startup;
}

// The fewest tokens from which `faster` beats `slower` at every measured length (plus `extra` for faster); past the
// last length both grow linearly, so the crossover is extrapolated from it. never when faster never wins.
static unsigned crossover(const double *faster, const double *slower, double extra, unsigned never)
{
    int first = TUNE_LENGTHS;
    while (first > 0 && faster[first - 1] + extra < slower[first - 1]) --first;
    if (first < TUNE_LENGTHS) return LENGTHS[first];
    const int last = TUNE_LENGTHS - 1;
    const double saving = (slower[last] - faster[last]) / LENGTHS[last];  // per token
    if (saving <= 0) return never;
    const double tokens = ceil(extra / saving);
    return tokens > 1 << 20 ? never : (unsigned)tokens;
}

// The fewest tokens from which a split pass (plus `extra`) beats `best` at every one of the first `most` lengths up
// from it, 0 when it loses at the last of them.
static unsigned split_from(const double *split, const double *best, double extra, int most)
{
    int first = most;
    while (first > 0 && split[first - 1] + extra < (1 - NOISE) * best[first - 1]) --first;  // wins beyond noise
    return first < most ? LENGTHS[first] : 0;
}

static struct measurement one(const char *binary, const char *const *settings, const uint32_t *ids, unsigned count,
                              unsigned prompt, int repeats)
{
    struct server s;
    server_open(&s, binary, settings);
    const struct measurement m = server_best(&s, ids, count, prompt, repeats);
    server_close(&s);
    return m;
}

static bool verify_repetitions(struct server *s, const uint32_t *ids, unsigned count, unsigned prompt, unsigned step,
                               bool keeps, int repeats, double *cost)
{
    struct measurement best = {0};
    for (int i = 0; i < repeats; ++i) {
        const struct measurement m = server_verify(s, ids, count, prompt, step);
        if (m.verify_reusable != keeps || m.reused_tokens != (keeps ? prompt : 0)) return false;
        if (!i || m.prefill_ms + m.decode_ms < best.prefill_ms + best.decode_ms) best = m;
    }
    check(best.decode_steps, "tune: empty draft verification measurement");
    *cost = best.decode_ms / best.decode_steps;
    return true;
}

// Every depth in one process; how many were measured, all or none. A runtime that keeps the prompt warms each depth up on
// the same suffix. One that cannot (streamed experts, compact KV, recurrent state) prefills it again on every request, as
// a process of its own would, and that prefill leaves the same state before every depth: it is at least one 256-token
// block, after which an expert use from the depth before weighs 0.95^256 in the eviction. The request before is then
// the warm-up. A change between the two within the curve invalidates it.
static unsigned verify_curve(const char *binary, const struct tuning *t, const uint32_t *ids, unsigned count,
                             unsigned prompt, int repeats, double *cost, const char **status)
{
    struct environment e;
    struct server s;
    server_open(&s, binary, environment(&e, t, NULL));
    const bool keeps = server_verify(&s, ids, count, prompt, STEPS[0]).verify_reusable;
    unsigned finished = 0;
    for (; finished < TUNE_STEPS; ++finished) {
        if (keeps && finished) {
            const struct measurement warm = server_verify(&s, ids, count, prompt, STEPS[finished]);
            if (!warm.verify_reusable || warm.reused_tokens != prompt) break;
        }
        if (!verify_repetitions(&s, ids, count, prompt, STEPS[finished], keeps, repeats, cost + finished)) break;
    }
    server_close(&s);
    *status = finished < TUNE_STEPS ? "independent sessions (prompt reuse changed)"
              : keeps ? "one session with an identical prompt" : "one session, a new prefill per depth";
    return finished == TUNE_STEPS ? finished : 0;
}

// run_program looks a name without a slash up on PATH, where the binary just linked in this directory is not.
static char *local_program(const char *binary)
{
    return strchr(binary, '/') ? checked_strdup(binary) : path_join(".", binary);
}

// What the binary declares (its info): whether it has a GPU path, the KV formats its attention keeps (bit f: format
// f; FP16 alone for a binary from before the field) and its expert file's size (0: no experts).
static bool binary_info(const char *binary, unsigned *kv_formats, double *expert_file_bytes)
{
    char *text, *program = local_program(binary);
    const char *error = NULL;
    run_program((const char *const[]){program, "info", NULL}, NULL, &text);
    free(program);
    struct json *info = json_parse(text, &error);
    check(info, "%s info: %s", binary, error);
    const bool gpu = json_bool(info, "gpu", false);
    *kv_formats = (unsigned)json_number(info, "kv_formats", 1);
    *expert_file_bytes = json_number(info, "expert_file_bytes", 0);
    json_free(info), free(text);
    return gpu;
}

static double available_memory(void)
{
    vm_statistics64_data_t s;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &n) != KERN_SUCCESS) return 0;
    return ((double)s.free_count + s.inactive_count + s.purgeable_count + s.speculative_count) * vm_kernel_page_size;
}

// After the core and workspace reserve, use the child cap or half the available system memory.
// 0 keeps the runtime's default when the whole expert file fits.
static size_t expert_budget(double core_bytes, double file_bytes, size_t child_memory)
{
    if (!file_bytes) return 0;
    const double available = child_memory ? (double)child_memory : available_memory() / 2;
    if (!available) return 0;
    const double reserve = child_memory ? fmin((double)(1ULL << 30), (double)child_memory / 4) : (double)(1ULL << 30);
    const double each = available - core_bytes - reserve;
    if (each >= file_bytes) return 0;
    // Measure at a stable cap while still leaving room for both servers.
    return each >= EXPERT_BUDGET_STEP ? (size_t)each / EXPERT_BUDGET_STEP * EXPERT_BUDGET_STEP : each > 1 ? (size_t)each : 1;
}

// What an A/B run measures. DECODE: ms and joules per token of teacher-forced decode after 16 tokens; MEDIUM and LONG:
// 16 greedy steps after 1,024 and LONG_CONTEXT, reusing the prompt after the first request (MODEL_DRAFT=0); SME: a
// 512-token prefill; GPU: the geometric mean of GPU prefill times at 16-512 tokens (energy not compared: the GPU
// counter needs ~1 s to settle).
enum trial { DECODE, EXPERT_DECODE, MEDIUM, LONG, LONG_EXACT, SME, GPU };
struct sample { double ms, joules; };
// requests, prefill_tokens: what the context trials cost. For a caller that only needs to know that a candidate lost,
// not by how much: early skips the last A (clearly_slower), and carry keeps the A server a serial comparison ends on
// for the next one, whose A must have the same settings; the caller closes it.
struct trial_work { unsigned requests, prefill_tokens; bool early; struct server *carry; };

static struct sample trial_run(struct server *s, enum trial trial, const uint32_t *ids, struct trial_work *work)
{
    static const unsigned GPU_LENGTHS[] = {16, 32, 64, 128, 512};
    struct measurement m;
    switch (trial) {
    case DECODE:
        m = server_bench(s, ids, 16 + 64, 16);
        if (s->memory_failed) return (struct sample){0};
        return (struct sample){m.decode_ms / m.decode_steps, m.joules / m.decode_steps};
    case EXPERT_DECODE:
        m = server_bench(s, ids, 16 + 16, 16);
        if (s->memory_failed) return (struct sample){0};
        return (struct sample){m.decode_ms / m.decode_steps, m.joules / m.decode_steps};
    case MEDIUM:
    case LONG_EXACT:
    case LONG: {
        const unsigned prompt = trial == MEDIUM ? 1024 : LONG_CONTEXT;
        m = server_generate(s, ids, prompt, 17);
        if (s->memory_failed) return (struct sample){0};
        ++work->requests;
        work->prefill_tokens += prompt - m.reused_tokens;
        if (!m.decode_steps) {  // the first greedy token was a stop token
            m = server_bench(s, ids, prompt + 16, prompt);
            if (s->memory_failed) return (struct sample){0};
            ++work->requests;
            work->prefill_tokens += prompt - m.reused_tokens;
        }
        return (struct sample){m.decode_ms / m.decode_steps, m.joules / (m.decode_steps + 1)};
    }
    case SME:
        m = server_bench(s, ids, 513, 512);
        return (struct sample){m.prefill_ms, m.joules};
    case GPU: {
        double logs = 0;
        for (size_t i = 0; i < sizeof(GPU_LENGTHS) / sizeof(*GPU_LENGTHS); ++i) {
            m = server_bench(s, ids, GPU_LENGTHS[i] + 1, GPU_LENGTHS[i]);
            if (s->memory_failed) return (struct sample){0};
            logs += log(m.prefill_ms);
        }
        return (struct sample){exp(logs / (sizeof(GPU_LENGTHS) / sizeof(*GPU_LENGTHS))), 0};
    }
    }
    return (struct sample){0, 0};
}

// After A B B: whether b lost whatever the last A reads. With both B runs 1.15 a or more, it would have to read over
// 1.23 a to bring (b1 + b2) / (a + a2) under 1 + NOISE. Only a loss ends early: a candidate is taken on all four runs.
static bool clearly_slower(double a, const double b[2])
{
    return ROUNDS == 1 && fmin(b[0], b[1]) >= (1 + CLEAR) * a;
}

// The ratios of b to a from their sums over runs[side] runs.
static void trial_ratios(const struct sample sum[2], const unsigned runs[2], double *time, double *energy)
{
    const double scale = (double)runs[0] / runs[1];
    *time = sum[1].ms / sum[0].ms * scale, *energy = sum[0].joules > 0 ? sum[1].joules / sum[0].joules * scale : 1;
}

// b against a, A B B A order after one warm-up each: time and energy ratios.
static bool abba(struct server *a, struct server *b, enum trial trial, const uint32_t *ids, bool early, double *time,
                 double *energy, struct trial_work *work)
{
    trial_run(a, trial, ids, work);
    if (a->memory_failed) return false;
    trial_run(b, trial, ids, work);
    if (b->memory_failed) return false;
    struct sample sum[2] = {{0, 0}, {0, 0}};
    unsigned runs[2] = {0, 0};
    double slow[2];
    for (int i = 0; i < 4 * ROUNDS; ++i) {
        const int side = i % 4 == 1 || i % 4 == 2;
        struct server *s = side ? b : a;
        const struct sample x = trial_run(s, trial, ids, work);
        if (s->memory_failed) return false;
        sum[side].ms += x.ms, sum[side].joules += x.joules, ++runs[side];
        if (side) slow[i % 4 - 1] = x.ms;
        if (early && i == 2 && clearly_slower(sum[0].ms, slow)) break;
    }
    trial_ratios(sum, runs, time, energy);
    return true;
}

// Recreate the same per-side request history on a reopen. Warm-up and replay are outside the measured A B B A samples.
static void abba_serial(const char *binary, const char *const *const settings[2], enum trial trial,
                        const uint32_t *ids, bool early, double *time, double *energy, struct trial_work *work)
{
    struct server s = {0}, *carry = work ? work->carry : NULL;
    struct sample sum[2] = {{0, 0}, {0, 0}};
    unsigned seen[2] = {0, 0}, active = 2;
    double slow[2];
    if (carry && carry->pid) {  // still on A: one warm-up, like the server a paired sweep keeps
        s = *carry, *carry = (struct server){0}, active = 0;
        trial_run(&s, trial, ids, work);
    }
    for (unsigned i = 0; i < 4 * ROUNDS; ++i) {
        const unsigned side = i % 4 == 1 || i % 4 == 2;
        if (side != active) {
            server_close(&s);
            server_open(&s, binary, settings[side]);
            for (unsigned replay = 0; replay <= seen[side]; ++replay) trial_run(&s, trial, ids, work);
            active = side;
        }
        const struct sample x = trial_run(&s, trial, ids, work);
        sum[side].ms += x.ms, sum[side].joules += x.joules, ++seen[side];
        if (side) slow[i % 4 - 1] = x.ms;
        if (early && i == 2 && clearly_slower(sum[0].ms, slow)) break;
    }
    if (carry && active == 0) *carry = s;
    else server_close(&s);
    trial_ratios(sum, seen, time, energy);
}

static bool compare_trials(const char *binary, const struct tuning *t, struct server *kept,
                           const char *const *a_settings, const char *const *b_settings, enum trial trial,
                           const uint32_t *ids, bool medium_first, double *time, double *energy, struct trial_work *work)
{
    // The parent may have touched more pages since the tune's cache key was selected.
    if (!t->serial_abba && memory_budget && comparison_memory(t) > native_memory_room() / 2) return false;
    struct server local = {0}, b = {0}, *a = kept->pid ? kept : &local;
    const char *const *settings[] = {a_settings, b_settings};
    if (!t->serial_abba) {
        if (!a->pid) {
            server_open(a, binary, a_settings);
            a->retry_memory = t->native_memory != 0;
        }
        server_open(&b, binary, b_settings);
        b.retry_memory = t->native_memory != 0;
    }
    const bool contexts = trial == LONG || trial == LONG_EXACT;
    const enum trial order[] = {medium_first ? MEDIUM : trial, medium_first ? trial : MEDIUM};
    bool ok = true;
    double medium, medium_energy;
    for (unsigned i = 0; ok && i < (contexts ? 2u : 1u); ++i) {
        const bool shorter = contexts && order[i] == MEDIUM;
        double *m = shorter ? &medium : time, *j = shorter ? &medium_energy : energy;
        // Two contexts give the geometric mean of their ratios: only a second one can settle it, once the first is no gain
        // (then the mean is at least sqrt(1.15), a loss).
        const bool early = work && work->early && (!contexts || (i && (order[0] == MEDIUM ? medium : *time) >= 1));
        if (t->serial_abba) abba_serial(binary, settings, order[i], ids, early, m, j, work);
        else ok = abba(a, &b, order[i], ids, early, m, j, work);
    }
    server_close(&b);
    server_close(&local);
    if (ok && contexts) *time = sqrt(*time * medium);
    return ok;
}

struct score_work { unsigned calls; size_t positions; double elapsed; };

static void report_score_work(const char *sweep, const struct score_work *cost)
{
    fprintf(stderr, "tune: %s quality: %u score calls, %zu next-token positions, %.2f s in score processes\n",
            sweep, cost->calls, cost->positions, cost->elapsed);
}

// Per-row NLL of the binary's `score` with settings, rows of length tokens (at most 64) from the start of each
// language's test split; returns the row count.
static unsigned score_rows(const char *binary, const char *const *settings, const struct panels *p, unsigned length,
                           const char *work, double *nll, struct score_work *cost)
{
    const unsigned per_language = QUALITY_TOKENS / length < 64 ? QUALITY_TOKENS / length : 64;
    const unsigned languages = tune_languages(p);
    const unsigned rows = per_language * (unsigned)__builtin_popcount(languages);
    FILE *f = fopen(work, "w");
    check(f, "tune: cannot write %s", work);
    for (int lang = 0; lang < LANGUAGES; ++lang)
        for (unsigned k = 0; (languages >> lang & 1) && k < per_language; ++k) {
            fprintf(f, "%u", length);
            for (unsigned i = 0; i < length; ++i) fprintf(f, " %u", p->ids[lang][k * length + i]);
            fputc('\n', f);
        }
    check(fclose(f) == 0, "tune: cannot write %s", work);
    char names[TUNE_KNOBS + 8][48], *previous[TUNE_KNOBS + 8];
    int n = 0;
    for (; settings[n]; ++n) {
        const size_t name = strcspn(settings[n], "=");
        snprintf(names[n], sizeof(names[n]), "%.*s", (int)name, settings[n]);
        const char *value = getenv(names[n]);
        previous[n] = value ? checked_strdup(value) : NULL;
        setenv(names[n], settings[n] + name + 1, 1);
    }
    char *output, *program = local_program(binary);
    const double start = cost ? seconds() : 0;
    run_program((const char *const[]){program, "score", NULL}, work, &output);
    free(program);
    if (cost) {
        cost->elapsed += seconds() - start;
        cost->positions += (size_t)rows * (length - 1);
        ++cost->calls;
    }
    for (int i = 0; i < n; ++i) {
        if (previous[i]) setenv(names[i], previous[i], 1), free(previous[i]);
        else unsetenv(names[i]);
    }
    remove(work);
    const char *line = output;
    for (unsigned k = 0; k < rows; ++k) {
        check(line && sscanf(line, "ROW %lf", nll + k) == 1, "tune: %s score printed \"%.60s\"", binary, line ? line : "");
        line = strchr(line, '\n');
        line = line ? line + 1 : NULL;
    }
    free(output);
    return rows;
}

// NLL change per token of b against a over paired rows: -1 better, 1 worse beyond one standard error, 0 within it. A
// score that is not finite on either side is worse, with a NAN change: no comparison may read it as neutral.
static int quality_change(const double *a, const double *b, unsigned rows, unsigned length, double *change)
{
    double mean = 0, squares = 0;
    for (unsigned k = 0; k < rows; ++k) mean += (b[k] - a[k]) / (length - 1);
    mean /= rows;
    for (unsigned k = 0; k < rows; ++k) squares += pow((b[k] - a[k]) / (length - 1) - mean, 2);
    const double error = rows > 1 ? sqrt(squares / (rows - 1) / rows) : 0;
    if (!isfinite(mean) || !isfinite(error)) {
        *change = NAN;
        return 1;
    }
    *change = mean;
    return mean > error ? 1 : mean < -error ? -1 : 0;
}

static bool kv_quality_agrees(const double *baseline, const double *candidate, unsigned rows,
                              unsigned languages, unsigned length)
{
    const unsigned per_language = rows / languages;
    for (unsigned first = 0; first < rows; first += per_language) {
        double change;
        quality_change(baseline + first, candidate + first, per_language, length, &change);
        if (!isfinite(change) || fabs(change) > NATIVE_NLL_TOLERANCE) return false;
    }
    return true;
}

// The winner among candidates 1..n-1 against 0: the fastest beyond noise that is not worse on the second measure
// (energy, or NLL), else the best on the second measure that is not slower beyond noise; 0 keeps the default.
static int choose(int n, const double *time, const double *second, const int *verdict)
{
    int best = 0;
    for (int c = 1; c < n; ++c)
        if (time[c] < 1 - NOISE && verdict[c] <= 0 && (!best || time[c] < time[best])) best = c;
    for (int c = 1; c < n && !best; ++c)
        if (time[c] < 1 + NOISE && verdict[c] < 0 && (!best || second[c] < second[best])) best = c;
    return best;
}

// A scored winner ends the search once every candidate that could outrank it on time has been tried.
static int next_quality_candidate(int n, const double *time, unsigned scored)
{
    int next = 0;
    for (int c = 1; c < n; ++c)
        if (!(scored >> c & 1) && time[c] < 1 - NOISE && (!next || time[c] < time[next])) next = c;
    if (next) return next;
    for (int c = 1; c < n; ++c)
        if (!(scored >> c & 1) && time[c] < 1 + NOISE) return c;
    return 0;
}

static bool quality_wins(double time, int verdict)
{
    return time < 1 - NOISE ? verdict <= 0 : verdict < 0;
}

static void append(struct tuning *t, const char *format, ...)
{
    const size_t used = strlen(t->sweeps);
    va_list list;
    va_start(list, format);
    vsnprintf(t->sweeps + used, sizeof(t->sweeps) - used, format, list);
    va_end(list);
}

static void report(struct tuning *t, const char *name, int n, const unsigned *values, const double *time,
                   const double *second, const char *measure, int chosen)
{
    append(t, "%s\"%s\": {\"values\": [", *t->sweeps ? ",\n    " : "", name);
    for (int c = 0; c < n; ++c) append(t, "%s%u", c ? ", " : "", values[c]);
    append(t, "], \"time\": [");
    for (int c = 0; c < n; ++c) append(t, "%s%.3f", c ? ", " : "", time[c]);
    append(t, "], \"%s\": [", measure);
    for (int c = 0; c < n; ++c) append(t, isnan(second[c]) ? "%snull" : "%s%.5f", c ? ", " : "", second[c]);  // null: not scored
    append(t, "], \"chosen\": %u}", values[chosen]);
}

// One constant with an env setting: values[0] is the current choice, the others run against it. quality: compare
// the NLL of score rows of quality tokens instead of energy. paths: settings for both (NULL-terminated, or NULL).
static bool sweep(struct tuning *t, const char *binary, int knob, const unsigned *values, int n, enum trial trial,
                  const char *const *paths, const struct panels *p, unsigned quality, const char *work)
{
    char setting[SWEEP_MOST][48];
    const char *extra[SWEEP_MOST][5] = {{NULL}};
    struct environment e, baseline;
    struct server a = {0};
    struct trial_work kv = {.early = true, .carry = &a};
    double time[SWEEP_MOST] = {1}, second[SWEEP_MOST] = {quality ? 0 : 1}, nll[2][2 * 64];
    int verdict[SWEEP_MOST] = {0};
    for (int c = 0; c < n; ++c) {
        knob_setting(setting[c], knob, values[c]);
        extra[c][0] = setting[c];
        for (int i = 0; paths && paths[i]; ++i) extra[c][i + 1] = paths[i];
    }
    const size_t cap = comparison_memory(t);
    const char *const *a_settings = environment_limit(&baseline, t, extra[0], cap);
    if (!cap) server_open(&a, binary, a_settings);
    for (int c = 1; c < n; ++c) {
        const char *const *b_settings = environment_limit(&e, t, extra[c], cap);
        const uint32_t *ids = p->ids[__builtin_ctz(p->mask)];
        // Alternate the contexts when switching lengths always starts a fresh prompt.
        const bool medium_first = trial == LONG_EXACT && c % 2 == 0;
        if (!compare_trials(binary, t, &a, a_settings, b_settings, trial, ids, medium_first, time + c, second + c, &kv)) {
            server_close(&a);
            return false;
        }
        verdict[c] = quality ? 1 : second[c] < 1 - NOISE ? -1 : second[c] > 1 + NOISE;
        if (quality) second[c] = NAN;
    }
    server_close(&a);
    if (kv.requests) fprintf(stderr, "tune: KV decode trials: %u requests, %u fresh prefill tokens\n", kv.requests, kv.prefill_tokens);
    if (quality) {
        unsigned rows = 0, scored = 0;
        struct score_work cost = {0}, *score_cost = knob == KNOB_KV ? &cost : NULL;
        for (int c; (c = next_quality_candidate(n, time, scored));) {
            if (!rows) rows = score_rows(binary, environment(&e, t, extra[0]), p, quality, work, nll[0], score_cost);
            score_rows(binary, environment(&e, t, extra[c]), p, quality, work, nll[1], score_cost);
            verdict[c] = quality_change(nll[0], nll[1], rows, quality, second + c);
            if (knob == KNOB_KV &&
                !kv_quality_agrees(nll[0], nll[1], rows, (unsigned)__builtin_popcount(tune_languages(p)), quality))
                verdict[c] = 1;
            if (quality_wins(time[c], verdict[c])) break;
            scored |= 1u << c;
        }
        if (score_cost) report_score_work("KV", score_cost);
    }
    const int chosen = choose(n, time, second, verdict);
    t->knobs[knob] = values[chosen];
    report(t, KNOBS[knob].env, n, values, time, second, quality ? "nll_change" : "energy", chosen);
    return true;
}

static unsigned schedule_value(const char *text, const char *name)
{
    char key[64];
    snprintf(key, sizeof(key), "#define %s ", name);
    const char *at = strstr(text, key);
    return at ? (unsigned)strtoul(at + strlen(key), NULL, 10) : 0;
}

static struct expert_grid expert_candidates(size_t budget, double file, unsigned slot_bytes, unsigned entries, unsigned top)
{
    struct expert_grid grid = {0};
    if (budget < EXPERT_BUDGET_STEP || budget >= file || !slot_bytes || !top) return grid;
    const size_t slots = budget / slot_bytes;
    if (slots / 4 < top || slots / 2 >= entries) return grid;
    // The first value is the runtime's untuned default (native.c TUNE_EXPERT_SLOT_SHARE quarters of the budget).
    const size_t share = budget / 4 * 3 / slot_bytes;
    grid.slots[0] = (unsigned)(share > entries ? entries : share), grid.slots[1] = (unsigned)(slots / 2), grid.slots[2] = (unsigned)(slots / 4);
    // No depth between: only MODEL_PREFETCH could set it, and that drops the filter the shipped binary runs (knob_setting).
    grid.prefetch[0] = top, grid.prefetch[1] = 0;
    return grid;
}

// The runtime's spans of an input of cols columns under SME_WIDE wide: the fewest equal spans of whole groups.
static unsigned spans_of(unsigned cols, unsigned wide)
{
    unsigned spans = (cols + wide - 1) / wide;
    while (cols % (spans * 64)) ++spans;
    return spans;
}

// A and B use the same executable with different span and input-precision settings.
struct sme_sweep {
    const char *binary;
    struct server a;
    struct score_work score;
    double base[2 * QUALITY_TOKENS / 512];
    unsigned rows;
    const char *const *base_settings, *const *neon_settings;
    double neon_allowance;
};

static const char *const on_sme[] = {"MODEL_PREFILL=cpu", NULL};

static bool sme_trial(struct sme_sweep *w, const struct tuning *t, const struct panels *p,
                      const char *const *baseline, double *time)
{
    struct environment e;
    double energy;
    const char *const *candidate = environment_limit(&e, t, on_sme, comparison_memory(t));
    struct trial_work work = {.early = true};  // no carry: candidates are scored between trials, with all the memory
    return compare_trials(w->binary, t, &w->a, baseline, candidate, SME, p->ids[__builtin_ctz(p->mask)], false, time, &energy, &work);
}

static int sme_quality(struct sme_sweep *w, const struct tuning *t, const struct panels *p, const char *work,
                       double time, double *rows, double *nll)
{
    *nll = NAN;
    if (time >= 1 + NOISE) return 1;  // slower: cannot win, not scored
    struct environment e;
    if (!w->rows) w->rows = score_rows(w->binary, w->base_settings, p, 512, work, w->base, &w->score);
    check(score_rows(w->binary, environment(&e, t, on_sme), p, 512, work, rows, &w->score) == w->rows,
          "tune: SME candidate and baseline scored different numbers of rows");
    return quality_change(w->base, rows, w->rows, 512, nll);
}

static int sme_int8_verdict(struct sme_sweep *w, const struct panels *p, const char *work, int verdict, double nll)
{
    if (verdict <= 0 || isnan(nll)) return verdict;
    if (isnan(w->neon_allowance)) {
        double rows[sizeof(w->base) / sizeof(*w->base)], change;
        check(score_rows(w->binary, w->neon_settings, p, 512, work, rows, &w->score) == w->rows,
              "tune: NEON and SME baseline scored different numbers of rows");
        quality_change(w->base, rows, w->rows, 512, &change);
        w->neon_allowance = fmax(change, 0);
    }
    return nll <= w->neon_allowance ? 0 : verdict;
}

static int sme_int8_quality(struct sme_sweep *w, const struct tuning *t, const struct panels *p, const char *work,
                            double time, double *nll)
{
    double rows[sizeof(w->base) / sizeof(*w->base)];
    const int verdict = sme_quality(w, t, p, work, time, rows, nll);
    return sme_int8_verdict(w, p, work, verdict, *nll);
}

// SME_WIDE: inputs wider take spans of it, which also set the int16 levels (span * levels^2 < 2^31). From 1024 to
// 4096 (levels 1448 to 724; one span of 4864 doubled the KL on the 0.5B); candidates that give the same spans on
// this model's inputs as an earlier one are skipped. Then SME_INT16: each input in int8 alone, and those that do not
// worsen the NLL together (the worst by NLL out until they pass), against all int16.
static bool sweep_sme(struct tuning *t, const char *binary, const struct tune_inputs *r, const struct panels *p, const char *work)
{
    static const unsigned WIDE[CANDIDATES] = {0, 1024, 3072, 4096};  // 0: the current value
    enum { INPUTS = 4, ALL = (1 << INPUTS) - 1 };
    if (t->sweeps_cached) return true;
    struct sme_sweep w = {.binary = binary, .neon_allowance = NAN};
    char *schedule = read_text(r->schedule, NULL);
    const unsigned widths[] = {schedule_value(schedule, "MODEL_WIDTH"), schedule_value(schedule, "MODEL_HIDDEN"),
                               schedule_value(schedule, "MODEL_Q")};
    free(schedule);
    struct environment e, baseline;
    const size_t cap = comparison_memory(t);
    const char *const *a_settings = environment_limit(&baseline, t, on_sme, cap);
    if (!cap) server_open(&w.a, binary, a_settings);
    w.base_settings = environment(&e, t, on_sme);  // capture the original settings before timing changes the knobs

    unsigned wide[CANDIDATES], n = 0;
    double time[CANDIDATES + INPUTS] = {1}, nll[CANDIDATES + INPUTS] = {0};
    int verdict[CANDIDATES + INPUTS] = {0};
    for (int c = 0; c < CANDIDATES; ++c) {
        const unsigned v = c ? WIDE[c] : t->knobs[KNOB_SME_WIDE];
        bool same = false;
        for (unsigned d = 0; d < n && !same; ++d) {
            same = true;
            for (int i = 0; i < 3; ++i) same &= spans_of(widths[i], v) == spans_of(widths[i], wide[d]);
        }
        if (same) continue;
        if (n) {
            t->knobs[KNOB_SME_WIDE] = v;
            if (!sme_trial(&w, t, p, a_settings, time + n)) return false;
            nll[n] = NAN, verdict[n] = 1;
        }
        wide[n++] = v;
    }
    // Score timed candidates in rank order until one passes.
    double span_rows[CANDIDATES][sizeof(w.base) / sizeof(*w.base)];
    unsigned scored = 0;
    for (int c; (c = next_quality_candidate((int)n, time, scored));) {
        t->knobs[KNOB_SME_WIDE] = wide[c];
        verdict[c] = sme_quality(&w, t, p, work, time[c], span_rows[c], nll + c);
        scored |= 1u << c;
        if (quality_wins(time[c], verdict[c])) break;
    }
    int best = choose((int)n, time, nll, verdict);
    t->knobs[KNOB_SME_WIDE] = wide[best];
    report(t, "SME_WIDE", (int)n, wide, time, nll, "nll_change", best);
    if (best) {  // the new SME_WIDE is the reference for the inputs
        server_close(&w.a);
        a_settings = environment_limit(&baseline, t, on_sme, cap);
        if (!cap) server_open(&w.a, binary, a_settings);
        // The span winner was scored with these same weights, rows and runtime settings.
        check(scored >> best & 1, "tune: unscored SME span selected");
        memcpy(w.base, span_rows[best], w.rows * sizeof(*w.base));
    }

    // Masks tried: all int16, then each input in int8, then the passing ones together. An int8 input passes when the
    // NLL does not rise beyond one standard error, or not beyond the NEON path's own change on the same rows (decided
    // 2026-12-06: no CPU path errs more than NEON).
    struct environment neon;
    w.neon_settings = environment(&neon, t, (const char *const[]){"MODEL_PREFILL=neon", NULL});
    unsigned mask[1 + 2 * INPUTS] = {ALL}, tried = 1, passing = 0;
    for (unsigned i = 0; i < INPUTS; ++i, ++tried) {
        mask[tried] = ALL & ~(1u << i);
        t->knobs[KNOB_SME_INT16] = mask[tried];
        if (!sme_trial(&w, t, p, a_settings, time + tried)) return false;
        // A single input without a speedup cannot join a combination.
        if (time[tried] >= 1) {
            nll[tried] = NAN, verdict[tried] = 1;
            continue;
        }
        verdict[tried] = sme_int8_quality(&w, t, p, work, time[tried], nll + tried);
        if (verdict[tried] <= 0 && time[tried] < 1) passing |= 1u << i;
    }
    while (__builtin_popcount(passing) > 1) {
        mask[tried] = ALL & ~passing;
        t->knobs[KNOB_SME_INT16] = mask[tried];
        if (!sme_trial(&w, t, p, a_settings, time + tried)) return false;
        verdict[tried] = sme_int8_quality(&w, t, p, work, time[tried], nll + tried);
        if (verdict[tried++] <= 0) break;
        unsigned worst = 0;  // the passing input whose own NLL change was the largest
        for (unsigned i = 0; i < INPUTS; ++i)
            if (passing >> i & 1 && (!(passing >> worst & 1) || nll[1 + i] > nll[1 + worst])) worst = i;
        passing &= ~(1u << worst);
    }
    int chosen = choose((int)tried, time, nll, verdict);
    if (!chosen || time[chosen] >= 1 - NOISE) {
        // A winner beyond the noise margin takes precedence over every deferred input. Otherwise let choose
        // consider all the usual quality improvements within the margin, in their original order.
        for (unsigned c = 1; c <= INPUTS; ++c)
            if (time[c] >= 1 && time[c] < 1 + NOISE) {
                t->knobs[KNOB_SME_INT16] = mask[c];
                verdict[c] = sme_int8_quality(&w, t, p, work, time[c], nll + c);
            }
        chosen = choose((int)tried, time, nll, verdict);
    }
    server_close(&w.a);
    t->knobs[KNOB_SME_INT16] = mask[chosen];
    append(t, "%s\"sme_int8_allowance_nat\": ", *t->sweeps ? ",\n    " : "");
    // null when no decision needed NEON, or the measured allowance has no finite JSON representation.
    if (isfinite(w.neon_allowance)) append(t, "%.5f", w.neon_allowance);
    else append(t, "null");
    report(t, "SME_INT16", (int)tried, mask, time, nll, "nll_change", chosen);
    report_score_work("SME", &w.score);
    return true;
}

static bool tune_pool(const char *binary, const struct target *target, const struct panels *p, struct tuning *t, const char *work)
{
    const uint32_t *ids = p->ids[__builtin_ctz(p->mask)];
    const int repeats = t->expert_budget ? 1 : REPEATS;
    double mark = seconds();
    struct environment e;
    // The E cluster's SME unit on the same panels: kept when it is faster without costing energy.
    if (target->sme2 && thread_cap() == SIZE_MAX) {
        for (int u = 0; u < 2; ++u) {
            const char *units[] = {u ? "MODEL_SME_UNITS=2" : "MODEL_SME_UNITS=1", NULL};
            const struct measurement m = one(binary, environment(&e, t, units), ids, 513, 512, repeats);
            t->units_ms[u] = m.prefill_ms, t->units_joules[u] = m.joules;
        }
        t->sme_units = t->units_ms[1] < t->units_ms[0] && t->units_joules[1] <= 1.02 * t->units_joules[0] ? 2 : 1;
    }

    // Decode threads: from the P cores to all cores. The fastest wins; within 2% of it, the lowest energy.
    const unsigned all = target->p_cores + target->e_cores;
    const bool pinned = getenv("MODEL_THREADS") != NULL;
    const unsigned most = t->threads ? t->threads : all;
    const unsigned first = pinned || target->p_cores > most ? most : target->p_cores;
    int best = 0;
    for (int i = 0; i < TUNE_THREAD_COUNTS; ++i) {
        t->thread_counts[i] = first + ((most - first) * (unsigned)i + TUNE_THREAD_COUNTS - 2) / (TUNE_THREAD_COUNTS - 1);
        if (i && t->thread_counts[i] == t->thread_counts[i - 1]) {
            t->decode_ms[i] = t->decode_ms[i - 1], t->decode_mj[i] = t->decode_mj[i - 1];
            continue;
        }
        char setting[32];
        snprintf(setting, sizeof(setting), "MODEL_THREADS=%u", t->thread_counts[i]);
        const char *settings[] = {setting, NULL};
        const struct measurement m = one(binary, environment(&e, t, settings), ids, 8 + 192, 8, repeats);
        t->decode_ms[i] = m.decode_ms / m.decode_steps, t->decode_mj[i] = 1e3 * m.joules / m.decode_steps;
    }
    double fastest = t->decode_ms[0];
    for (int i = 1; i < TUNE_THREAD_COUNTS; ++i) fastest = fmin(fastest, t->decode_ms[i]);
    for (int i = 0; i < TUNE_THREAD_COUNTS; ++i)
        if (t->decode_ms[i] <= 1.02 * fastest && (t->decode_ms[best] > 1.02 * fastest || t->decode_mj[i] < t->decode_mj[best]))
            best = i;
    t->threads = !pinned && thread_cap() == SIZE_MAX && t->thread_counts[best] == all ? 0 : t->thread_counts[best];
    fprintf(stderr, "time: tune: units and threads %.1f s\n", seconds() - mark), mark = seconds();

    for (int k = 0; k < POOL_KNOBS; ++k)
        if (!sweep(t, binary, k, POOL_VALUES[k], POOL_COUNTS[k], DECODE, NULL, p, 0, work)) return false;
    fprintf(stderr, "time: tune: pool %.1f s\n", seconds() - mark);
    return true;
}

static bool matching_pool(const struct tuning *start, const struct tuning *saved, bool measure_pool)
{
    const size_t cap = thread_cap();
    return (cap == SIZE_MAX || (saved->threads && saved->threads <= cap && saved->sme_units == 1))
           && ((measure_pool && !getenv("MODEL_THREADS")) || saved->threads == start->threads)
           && (measure_pool || saved->sme_units == start->sme_units);
}

static bool tune_kernel_sweeps(const char *binary, const struct target *target, const struct panels *p, const struct tune_inputs *inputs,
                              struct tuning *t, unsigned kv_formats, const struct expert_grid *expert,
                              bool measure_pool, bool *gpu, const char *work, struct tune_cache *cache)
{
    struct tuning saved = *t;
    if (cache->sweeps && read_sweep_cache(cache->sweeps, cache->id, kv_formats, expert, &saved, &cache->sweep_fd)) {
        if (matching_pool(t, &saved, measure_pool)) {
            *t = saved;
            t->sweeps_cached = true;
            fprintf(stderr, "tune: reused %s sweep choices from %s\n",
                    t->expert_tuned ? "pool, kernel and expert streaming" : "pool and kernel", cache->sweeps);
        } else {
            close(cache->sweep_fd);
            cache->sweep_fd = -1;
        }
    }
    if (measure_pool && !t->sweeps_cached && !tune_pool(binary, target, p, t, work)) return false;
    double mark = seconds();

    // Measure decode at 1,024 and 4,096 positions, and score surviving formats on 4,096-token NEON rows. KIVI
    // uses its int8 keys from 1,024 positions in this sweep. Compact and KIVI preserve the GPU path; int8 rows
    // do not. e4m3 was slower than FP16 and +0.047 nat on the 0.5B.
    unsigned formats[SWEEP_MOST], kv_count = 0;
    for (unsigned f = 0; f <= 5; ++f)
        if (f != 2 && kv_formats >> f & 1) formats[kv_count++] = f;
    if (target->sme2 && kv_count > 1) {
        if (!t->sweeps_cached) {
            // Lower emits this margin only when the runtime can retain an exact prompt beyond the ordinary prefix.
            char *schedule = inputs ? read_text(inputs->schedule, NULL) : NULL;
            const bool exact = schedule && strstr(schedule, "\n#define MODEL_PREFIX_RESTART_MARGIN ");
            free(schedule);
            const char *reuse = !exact ? NULL : t->expert_budget ? "MODEL_REUSE=exact" : "MODEL_REUSE=exact-block";
            const char *long_rows[] = {"MODEL_DRAFT=0", "MODEL_PREFILL=neon", reuse, NULL};
            if (!sweep(t, binary, KNOB_KV, formats, (int)kv_count, exact ? LONG_EXACT : LONG, long_rows, p, LONG_CONTEXT, work))
                return false;
        }
        *gpu &= t->knobs[KNOB_KV] == 0 || t->knobs[KNOB_KV] >= 4;
        fprintf(stderr, "time: tune: KV format %.1f s\n", seconds() - mark), mark = seconds();
    }
    if (target->sme2 && inputs) {
        if (!sweep_sme(t, binary, inputs, p, work)) return false;
        fprintf(stderr, "time: tune: SME spans and int8 inputs %.1f s\n", seconds() - mark), mark = seconds();
    }
    bool measured_experts = false;
    if (expert && expert->slots[0] && !t->expert_tuned && !t->native_memory &&
        available_memory() < 2 * ((double)expert->core_bytes + t->expert_budget + (1ULL << 30))) {
        fprintf(stderr, "tune: skipped expert streaming comparisons because the two servers no longer fit the memory budget\n");
    } else if (expert && expert->slots[0] && !t->expert_tuned) {
        // The budgets and prefix+slot total match on both sides. One ABBA per candidate, from a short
        // teacher-forced decode on the first served test split, with the baseline prefill setting held fixed.
        const char *path[] = {"MODEL_PREFILL=neon", NULL};
        measured_experts = t->expert_tuned = true;
        t->knobs[KNOB_EXPERT_PREFETCH] = expert->prefetch[0], t->knobs[KNOB_EXPERT_SLOTS] = expert->slots[0];
        if (!sweep(t, binary, KNOB_EXPERT_PREFETCH, expert->prefetch, 2, EXPERT_DECODE, path, p, 0, work)
            || !sweep(t, binary, KNOB_EXPERT_SLOTS, expert->slots, 3, EXPERT_DECODE, path, p, 0, work)) return false;
        if (t->knobs[KNOB_EXPERT_SLOTS] == expert->slots[0]) t->knobs[KNOB_EXPERT_SLOTS] = 0;
        fprintf(stderr, "time: tune: streamed experts %.1f s at %.2f GiB of expert bytes per server\n",
                seconds() - mark, t->expert_budget / 1073741824.0);
    }
    cache->save_sweeps = cache->sweeps && (!t->sweeps_cached || measured_experts) && same_runtime(inputs);
    if (cache->save_sweeps && cache->sweep_fd < 0)
        write_sweep_cache(cache->sweeps, cache->id, t, &cache->sweep_fd);
    return true;
}

static bool tune_attempt(const char *binary, const struct target *target, const struct panels *p, const struct tune_inputs *inputs,
                         struct tuning *t, struct tune_cache *cache, bool serial)
{
    const uint32_t *ids = p->ids[__builtin_ctz(p->mask)];
    const unsigned languages = tune_languages(p);
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (languages >> lang & 1) check(p->count[lang] >= QUALITY_TOKENS, "tune: needs %d %s tokens", QUALITY_TOKENS, language_names[lang]);
    const double start = seconds();
    double mark = start;
    tuning_defaults(t, target->sme2);
    const unsigned all = target->p_cores + target->e_cores;
    const size_t cap = thread_cap();
    const char *threads = getenv("MODEL_THREADS");
    if (threads) {
        char *end;
        const unsigned long count = strtoul(threads, &end, 10);
        check(count && count <= 64 && count <= cap && !*end,
              "tune: MODEL_THREADS must be between 1 and 64 and within MODELC_THREADS");
        t->threads = (unsigned)count;
    } else if (cap != SIZE_MAX) {
        t->threads = cap < all ? (unsigned)cap : all;
    }
    if (cap != SIZE_MAX) {
        const char *units = getenv("MODEL_SME_UNITS");
        check(!units || !strcmp(units, "1"), "tune: MODELC_THREADS requires at most one SME unit");
        t->sme_units = 1;  // the second SME unit has a dedicated worker outside the runtime pool
    }
    t->measured = true;
    memcpy(t->lengths, LENGTHS, sizeof(LENGTHS));
    const size_t length = strlen(binary) + 16;
    char *work = checked_malloc(length);
    snprintf(work, length, "%s.tune-rows", binary);
    unsigned kv_formats;
    double expert_file;
    bool gpu = binary_info(binary, &kv_formats, &expert_file);
    const bool initial_gpu = gpu;
    struct stat core;  // the payload the binary maps (or the binary itself)
    check(stat(inputs ? inputs->weights : binary, &core) == 0, "tune: cannot stat %s", inputs ? inputs->weights : binary);
    const size_t room = native_memory_room();
    // Footprint fluctuates with allocator pages. Reuse an allowance small enough for either build's footprint.
    const size_t quantum = room >= (512ULL << 20) ? 16ULL << 20 : room >= (64ULL << 20) ? 1ULL << 20 : 1024;
    t->native_memory = room / quantum * quantum;
    t->native_memory_limit = native_memory_limit();
    check(!t->native_memory_limit || t->native_memory_limit >= 1024, "tune: inherited MODEL_MEMORY is below 1 KiB");
    t->serial_abba = serial || (t->native_memory && comparison_memory(t) <= (size_t)core.st_size);
    t->expert_budget = expert_budget((double)core.st_size, expert_file, comparison_memory(t));
    if (t->native_memory) fprintf(stderr, "tune: --memory leaves %zu bytes for native work, %zu bytes per server in %s A/B trials\n",
                                  t->native_memory, comparison_memory(t), t->serial_abba ? "serial" : "paired");
    if (t->expert_budget) fprintf(stderr, "tune: expert budget %.2f GiB per server\n", t->expert_budget / 1073741824.0);
    const int repeats = t->expert_budget ? 1 : REPEATS;

    struct expert_grid expert = {0};
    if (inputs && t->expert_budget && t->expert_budget < expert_file) {
        char *schedule = read_text(inputs->schedule, NULL);
        expert = expert_candidates(t->expert_budget, expert_file, schedule_value(schedule, "MODEL_EXPERT_SLOT_BYTES"),
                                   schedule_value(schedule, "MODEL_EXPERT_ENTRIES"), schedule_value(schedule, "MODEL_EXPERTS_PER_TOKEN"));
        expert.core_bytes = (size_t)core.st_size;
        free(schedule);
    }
    *cache = (struct tune_cache){.sweep_fd = -1, .complete_fd = -1};
    if (target->sme2 || expert.slots[0]) {
        mkdir(RUNTIME_DIR "/../build", 0755), mkdir(RUNTIME_DIR "/../build/cache", 0755);
        *cache = open_tune_cache(inputs, target, p, t, kv_formats, expert_file > 0, RUNTIME_DIR "/../build/cache");
        cache->initial_gpu = initial_gpu;
        struct tuning saved = *t;
        if (read_complete_tune(cache, initial_gpu, expert.slots[0] != 0, &saved, &cache->complete_fd)) {
            if (matching_pool(t, &saved, true)) {
                struct tuning partial = saved;
                if (read_sweep_cache(cache->sweeps, cache->id, kv_formats, &expert, &partial, &cache->sweep_fd)
                    && (partial.threads != saved.threads || partial.sme_units != saved.sme_units
                        || partial.expert_tuned != saved.expert_tuned || memcmp(partial.knobs, saved.knobs, sizeof(saved.knobs)))) {
                    close(cache->sweep_fd);
                    cache->sweep_fd = -1;
                }
                *t = saved;
                t->seconds = seconds() - start;
                fprintf(stderr, "time: tune: %.1f s, reused complete tuning from %s\n", t->seconds, cache->complete);
                free(work);
                return true;
            }
            close(cache->complete_fd);
            cache->complete_fd = -1;
        }
        if (!tune_kernel_sweeps(binary, target, p, inputs, t, kv_formats, &expert, true, &gpu, work, cache)) goto budget_retry;
    } else if (!tune_pool(binary, target, p, t, work)) goto budget_retry;
    mark = seconds();
    // The Metal tile constants on GPU prefill; split-K moves the NLL, so it is scored on 32-token passes.
    if (gpu) {
        const char *on_gpu[] = {"MODEL_PREFILL=gpu", NULL};
        if (!sweep(t, binary, KNOB_GPU_GROUPS, (const unsigned[]){48, 32, 64}, 3, GPU, on_gpu, p, 0, work)
            || !sweep(t, binary, KNOB_GPU_SHORT, (const unsigned[]){96, 64, 128}, 3, GPU, on_gpu, p, 0, work)
            || !sweep(t, binary, KNOB_GPU_SPLIT, (const unsigned[]){0, 1}, 2, GPU, on_gpu, p, 33, work)
            || !sweep(t, binary, KNOB_GPU_STAGING, (const unsigned[]){0, 2}, 2, GPU, on_gpu, p, 0, work)) goto budget_retry;
        fprintf(stderr, "time: tune: Metal tiles %.1f s\n", seconds() - mark), mark = seconds();
    }

    // Prefill paths over prompt length, time and energy: NEON (USDOT), SME, Metal. The GPU pays the weight mapping
    // once per process (start-up beyond NEON's), so one request needs more tokens than serve to win. Models the Metal
    // kernels do not cover (info says so) have no GPU path: thresholds 0. The CPU side is SME from its crossover.
    double neon_startup_j, sme_startup_j, gpu_startup_j, cpu_ms[TUNE_LENGTHS], cpu_j[TUNE_LENGTHS];
    const double neon_startup = prefill_curve(binary, t, (const char *[]){"MODEL_PREFILL=neon", NULL}, ids, false,
                                              TUNE_LENGTHS, t->neon_ms, t->neon_j, &neon_startup_j);
    t->sme_tokens = t->sme_tokens_eco = NEVER;
    if (target->sme2) {
        prefill_curve(binary, t, (const char *[]){"MODEL_PREFILL=cpu", "MODEL_SME_TOKENS=1", NULL}, ids, false,
                      TUNE_LENGTHS, t->sme_ms, t->sme_j, &sme_startup_j);
        t->sme_tokens = crossover(t->sme_ms, t->neon_ms, 0, NEVER);
        t->sme_tokens_eco = crossover(t->sme_j, t->neon_j, 0, NEVER);
    }
    for (int i = 0; i < TUNE_LENGTHS; ++i) {
        cpu_ms[i] = target->sme2 && LENGTHS[i] >= t->sme_tokens ? t->sme_ms[i] : t->neon_ms[i];
        cpu_j[i] = target->sme2 && LENGTHS[i] >= t->sme_tokens_eco ? t->sme_j[i] : t->neon_j[i];
    }
    t->gpu_tokens = t->gpu_tokens_serve = t->gpu_tokens_eco = t->gpu_tokens_eco_serve = 0;
    if (gpu) {
        t->gpu_mapping_ms = fmax(0, prefill_curve(binary, t, (const char *[]){"MODEL_PREFILL=gpu", NULL}, ids, true,
                                                  TUNE_LENGTHS, t->gpu_ms, t->gpu_j, &gpu_startup_j) - neon_startup);
        t->gpu_mapping_j = fmax(0, gpu_startup_j - neon_startup_j);
        t->gpu_tokens_serve = crossover(t->gpu_ms, cpu_ms, 0, 0);
        t->gpu_tokens = crossover(t->gpu_ms, cpu_ms, t->gpu_mapping_ms, 0);
        t->gpu_tokens_eco_serve = crossover(t->gpu_j, cpu_j, 0, 0);
        t->gpu_tokens_eco = crossover(t->gpu_j, cpu_j, t->gpu_mapping_j, 0);
    }
    // The CPU (SME from its crossover) and the GPU on one pass: the GPU's share that is fastest at 512 tokens, then its
    // curve up to 512 tokens, the runtime's longest split pass (one GPU pass). Like the GPU it pays the weight mapping
    // once per process. It is taken from the length where it beats the better single unit (time for speed, energy for
    // eco) at every longer one up to 512; 0 when it loses at 512.
    t->split_tokens = t->split_tokens_serve = t->split_tokens_eco = t->split_tokens_eco_serve = 0;
    if (gpu) {
        static const double SHARES[TUNE_SHARES] = {0.5, 0.6, 0.7, 0.8};
        char share[32];
        struct environment e;
        double fastest = INFINITY;
        for (int i = 0; i < TUNE_SHARES; ++i) {
            snprintf(share, sizeof(share), "MODEL_GPU_SHARE=%.2f", SHARES[i]);
            const char *split[] = {"MODEL_PREFILL=split", share, NULL};
            t->shares[i] = SHARES[i], t->share_ms[i] = one(binary, environment(&e, t, split), ids, 513, 512, repeats).prefill_ms;
            if (t->share_ms[i] < fastest) t->split_share = SHARES[i], fastest = t->share_ms[i];
        }
        snprintf(share, sizeof(share), "MODEL_GPU_SHARE=%.2f", t->split_share);
        int most = 0;  // lengths up to 512
        while (most < TUNE_LENGTHS && LENGTHS[most] <= 512) ++most;
        double split_startup_j, fast[TUNE_LENGTHS], fast_one[TUNE_LENGTHS], low[TUNE_LENGTHS], low_one[TUNE_LENGTHS];
        prefill_curve(binary, t, (const char *[]){"MODEL_PREFILL=split", share, NULL}, ids, true, most, t->split_ms,
                      t->split_j, &split_startup_j);
        for (int i = 0; i < most; ++i) {
            fast[i] = fmin(cpu_ms[i], t->gpu_ms[i]), fast_one[i] = fmin(cpu_ms[i], t->gpu_ms[i] + t->gpu_mapping_ms);
            low[i] = fmin(cpu_j[i], t->gpu_j[i]), low_one[i] = fmin(cpu_j[i], t->gpu_j[i] + t->gpu_mapping_j);
        }
        t->split_tokens_serve = split_from(t->split_ms, fast, 0, most);
        t->split_tokens = split_from(t->split_ms, fast_one, t->gpu_mapping_ms, most);
        t->split_tokens_eco_serve = split_from(t->split_j, low, 0, most);
        t->split_tokens_eco = split_from(t->split_j, low_one, t->gpu_mapping_j, most);
    }
    fprintf(stderr, "time: tune: prefill curves %.1f s\n", seconds() - mark), mark = seconds();

    // Cost of a pass of K tokens (K - 1 drafts verified) against one decode token, after 256 and after LONG_CONTEXT
    // tokens: the runtime picks the draft depth per step from them, interpolated at its position (TUNE_VERIFY_COST,
    // TUNE_VERIFY_COST_LONG). Made non-decreasing, so noise cannot offer a deeper draft for free.
    const double verify_start = seconds();
    struct environment e;
    memcpy(t->steps, STEPS, sizeof(STEPS));
    for (int c = 0; c < 2; ++c) {
        const unsigned prompt = c ? LONG_CONTEXT : 256;
        double *cost = c ? t->verify_cost_long : t->verify_cost;
        const char *status;
        const unsigned finished = verify_curve(binary, t, ids, prompt + 128, prompt, repeats, cost, &status);
        fprintf(stderr, "tune: draft verification at %u tokens: %s\n", prompt, status);
        for (unsigned i = finished; i < TUNE_STEPS; ++i) {
            char setting[32];
            snprintf(setting, sizeof(setting), "MODEL_BENCH_STEP=%u", STEPS[i]);
            const struct measurement m = one(binary, environment(&e, t, (const char *[]){setting, NULL}), ids, prompt + 128,
                                             prompt, repeats);
            cost[i] = m.decode_ms / m.decode_steps;
        }
        for (int i = TUNE_STEPS - 1; i >= 0; --i) cost[i] /= cost[0];
        for (int i = 1; i < TUNE_STEPS; ++i) cost[i] = fmax(cost[i], cost[i - 1]);
    }
    fprintf(stderr, "time: tune: draft verification costs %.1f s\n", seconds() - verify_start);
    free(work);
    t->seconds = seconds() - start;
    cache->save_complete = cache->complete && (!expert.slots[0] || t->expert_tuned);
    fprintf(stderr, "time: tune: %.1f s\n", t->seconds);
    return true;

budget_retry:
    free(work);
    tuning_finish_cache(cache, t, true, NULL);  // close any receipts for the abandoned paired attempt
    return false;
}

void tune(const char *binary, const struct target *target, const struct panels *p, const struct tune_inputs *inputs,
          struct tuning *t, struct tune_cache *cache)
{
    if (tune_attempt(binary, target, p, inputs, t, cache, false)) return;
    fprintf(stderr, "tune: two native servers exceed --memory; restarting with one server at a time\n");
    check(tune_attempt(binary, target, p, inputs, t, cache, true), "tune: one native server exceeds --memory");
}

void tuning_defines(FILE *out, const struct tuning *t)
{
    fprintf(out, "#define TUNE_SME_TOKENS %u\n#define TUNE_SME_TOKENS_ECO %u\n#define TUNE_SME_UNITS %u\n#define TUNE_THREADS %u\n"
                 "#define TUNE_GPU_TOKENS %u\n#define TUNE_GPU_TOKENS_SERVE %u\n#define TUNE_GPU_TOKENS_ECO %u\n"
                 "#define TUNE_GPU_TOKENS_ECO_SERVE %u\n#define TUNE_PREFER %d\n",
            t->sme_tokens, t->sme_tokens_eco, t->sme_units, t->threads, t->gpu_tokens, t->gpu_tokens_serve,
            t->gpu_tokens_eco, t->gpu_tokens_eco_serve, t->speed);
    fprintf(out, "#define TUNE_SPLIT_TOKENS %u\n#define TUNE_SPLIT_TOKENS_SERVE %u\n#define TUNE_SPLIT_TOKENS_ECO %u\n"
                 "#define TUNE_SPLIT_TOKENS_ECO_SERVE %u\n#define TUNE_SPLIT_SHARE %.2f\n",
            t->split_tokens, t->split_tokens_serve, t->split_tokens_eco, t->split_tokens_eco_serve, t->split_share);
    // Unmeasured, the runtime's own defaults stand; so do the KV format's when the sweep kept FP16 (the attention
    // technology's default state: KIVI from 8,192 positions on SME, FP16 below).
    for (int k = 0; t->measured && k < KNOB_EXPERT_PREFETCH; ++k)
        if (t->knobs[KNOB_KV] || (k != KNOB_KV && k != KNOB_KIVI_FROM))
            fprintf(out, "#define %s %u\n", KNOBS[k].define, t->knobs[k] * KNOBS[k].scale);
    if (t->expert_tuned)
        fprintf(out, "#define TUNE_EXPERT_BUDGET %zuULL\n#define TUNE_EXPERT_BUDGET_LIMIT %zuULL\n"
                     "#define TUNE_EXPERT_PREFETCH %u\n#define TUNE_EXPERT_SLOTS %u\n",
                t->expert_budget, t->expert_budget + EXPERT_BUDGET_STEP, t->knobs[KNOB_EXPERT_PREFETCH], t->knobs[KNOB_EXPERT_SLOTS]);
    for (int i = 0; t->measured && i < TUNE_STEPS; ++i)
        fprintf(out, "%s%.3f%s", i ? ", " : "#define TUNE_VERIFY_COST ", t->verify_cost[i], i + 1 < TUNE_STEPS ? "" : "\n");
    for (int i = 0; t->measured && i < TUNE_STEPS; ++i)
        fprintf(out, "%s%.3f%s", i ? ", " : "#define TUNE_VERIFY_COST_LONG ", t->verify_cost_long[i], i + 1 < TUNE_STEPS ? "" : "\n");
    if (t->measured) fprintf(out, "#define TUNE_VERIFY_LONG %u\n", (unsigned)LONG_CONTEXT);
}

static void row(FILE *out, const char *name, const double *values, int count, const char *format)
{
    fprintf(out, "\"%s\": [", name);
    for (int i = 0; i < count; ++i) fputs(i ? ", " : "", out), fprintf(out, format, values[i]);
    fputc(']', out);
}

void tuning_json(FILE *out, const struct tuning *t)
{
    fprintf(out, "{\"measured\": %s, \"prefer\": \"%s\", \"sme_tokens\": %u, \"sme_tokens_eco\": %u, \"sme_units\": %u, "
                 "\"threads\": %u, \"gpu_tokens\": %u, \"gpu_tokens_serve\": %u, \"gpu_tokens_eco\": %u, "
                 "\"gpu_tokens_eco_serve\": %u, \"split_tokens\": %u, \"split_tokens_serve\": %u, \"split_tokens_eco\": %u, "
                 "\"split_tokens_eco_serve\": %u, \"split_share\": %.2f, \"expert_budget_bytes\": %zu, \"constants\": {",
            t->measured ? "true" : "false", t->speed ? "speed" : "eco", t->sme_tokens, t->sme_tokens_eco, t->sme_units,
            t->threads, t->gpu_tokens, t->gpu_tokens_serve, t->gpu_tokens_eco, t->gpu_tokens_eco_serve, t->split_tokens,
            t->split_tokens_serve, t->split_tokens_eco, t->split_tokens_eco_serve, t->split_share, t->expert_budget);
    for (int k = 0; k < (t->expert_tuned ? TUNE_KNOBS : KNOB_EXPERT_PREFETCH); ++k)
        fprintf(out, "%s\"%s\": %u", k ? ", " : "", KNOBS[k].define, t->knobs[k] * KNOBS[k].scale);
    fputc('}', out);
    if (!t->measured) {
        fputc('}', out);
        return;
    }
    double values[TUNE_LENGTHS];
    for (int i = 0; i < TUNE_LENGTHS; ++i) values[i] = t->lengths[i];
    const char *cached = t->sweeps_cached ? "true" : "false";
    fprintf(out, ",\n  \"seconds\": %.1f, \"pool_sweeps_cached\": %s, \"kv_sme_sweeps_cached\": %s, "
                 "\"expert_streaming_tuned\": %s, \"complete_cache_hit\": %s",
            t->seconds, cached, cached, t->expert_tuned ? "true" : "false", t->complete_cached ? "true" : "false");
    if (t->complete_cached) fprintf(out, ", \"cached_measurement_seconds\": %.1f", t->cached_seconds);
    if (t->native_memory) fprintf(out, ", \"native_memory_bytes\": %zu, \"serial_abba\": %s", t->native_memory,
                                  t->serial_abba ? "true" : "false");
    fputs(", \"prefill\": {", out);
    row(out, "tokens", values, TUNE_LENGTHS, "%.0f"), fputs(", ", out);
    row(out, "neon_ms", t->neon_ms, TUNE_LENGTHS, "%.2f"), fputs(", ", out);
    row(out, "sme_ms", t->sme_ms, TUNE_LENGTHS, "%.2f"), fputs(", ", out);
    row(out, "gpu_ms", t->gpu_ms, TUNE_LENGTHS, "%.2f"), fputs(",\n    ", out);
    row(out, "neon_j", t->neon_j, TUNE_LENGTHS, "%.4f"), fputs(", ", out);
    row(out, "sme_j", t->sme_j, TUNE_LENGTHS, "%.4f"), fputs(", ", out);
    row(out, "gpu_j", t->gpu_j, TUNE_LENGTHS, "%.4f"), fputs(",\n    ", out);
    row(out, "split_ms", t->split_ms, TUNE_LENGTHS, "%.2f"), fputs(", ", out);
    row(out, "split_j", t->split_j, TUNE_LENGTHS, "%.4f"), fputs(", ", out);
    row(out, "split_shares", t->shares, TUNE_SHARES, "%.2f"), fputs(", ", out);
    row(out, "split_share_ms_512", t->share_ms, TUNE_SHARES, "%.2f");
    fprintf(out, ", \"gpu_mapping_ms\": %.1f, \"gpu_mapping_j\": %.3f, \"energy\": \"process (CPU, SME) plus GPU "
                 "(IOReport, whole system), joules\"},\n  ", t->gpu_mapping_ms, t->gpu_mapping_j);
    if (t->sweeps_cached) {
        fputs("\"sme_units_512\": {\"cached\": true},\n  \"decode\": {\"cached\": true}", out);
    } else {
        fprintf(out, "\"sme_units_512\": {\"ms\": [%.1f, %.1f], \"joules\": [%.3f, %.3f]},\n  \"decode\": {",
                t->units_ms[0], t->units_ms[1], t->units_joules[0], t->units_joules[1]);
        for (int i = 0; i < TUNE_THREAD_COUNTS; ++i) values[i] = t->thread_counts[i];
        row(out, "threads", values, TUNE_THREAD_COUNTS, "%.0f"), fputs(", ", out);
        row(out, "ms_per_token", t->decode_ms, TUNE_THREAD_COUNTS, "%.3f"), fputs(", ", out);
        row(out, "mj_per_token", t->decode_mj, TUNE_THREAD_COUNTS, "%.1f");
        fputc('}', out);
    }
    for (int i = 0; i < TUNE_STEPS; ++i) values[i] = t->steps[i];
    fputs(",\n  \"verify\": {", out);
    row(out, "tokens", values, TUNE_STEPS, "%.0f"), fputs(", ", out);
    row(out, "cost", t->verify_cost, TUNE_STEPS, "%.2f"), fputs(", ", out);
    row(out, "cost_long", t->verify_cost_long, TUNE_STEPS, "%.2f");
    fprintf(out, "},\n  \"sweeps\": {\"rule\": \"A B B A x %d against the current value; a candidate wins beyond %.0f%% "
                 "time, or on energy or NLL (one paired SE) within it; the last A is skipped once both B runs are %.0f%% "
                 "slower\"", ROUNDS, NOISE * 100, CLEAR * 100);
    if (*t->sweeps) fprintf(out, ",\n    %s", t->sweeps);
    fputs("}}", out);
}
