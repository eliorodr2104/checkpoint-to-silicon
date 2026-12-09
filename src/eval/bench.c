#include "bench.h"

#include <CoreFoundation/CoreFoundation.h>
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <math.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"

extern char **environ;

size_t native_memory_room(void)
{
    if (!memory_budget) return 0;
    const size_t parent = memory_footprint();
    check(parent, "--memory: cannot measure compiler footprint before launching native work");
    // Leave room for the parent's request and result buffers while the native child runs.
    const size_t io = 1u << 20;
    check(parent < memory_budget && memory_budget - parent >= io + 1024,
          "--memory: compiler footprint %zu bytes leaves no room for a native child within %zu bytes", parent, memory_budget);
    return (memory_budget - parent - io) / 1024 * 1024;
}

size_t native_memory_limit(void)
{
    const char *limit = getenv("MODEL_MEMORY");
    if (!limit) limit = getenv("QWEN_MEMORY");
    if (limit) {
        char *suffix;
        const double value = strtod(limit, &suffix);
        const int letter = *suffix >= 'a' && *suffix <= 'z' ? *suffix - 'a' + 'A' : *suffix;
        const char *units = "KMG", *unit = letter ? strchr(units, letter) : NULL;
        const char *rest = unit ? suffix + 1 : suffix;
        const double bytes = value * (unit ? (double)(1ULL << (10 * (unit - units + 1))) : 1ULL << 30);
        check(bytes >= 1 && bytes < (double)SIZE_MAX && (!*suffix || unit)
              && (!*rest || !strcmp(rest, "B") || !strcmp(rest, "iB")), "invalid inherited MODEL_MEMORY: %s", limit);
        return (size_t)bytes;
    }
    return 0;
}

bool native_memory_setting(char out[48])
{
    size_t room = native_memory_room();
    if (!room) return false;
    const size_t limit = native_memory_limit();
    if (limit && limit < room) room = limit;
    check(room >= 1024, "--memory: native child allowance is only %zu bytes", room);
    snprintf(out, 48, "MODEL_MEMORY=%zuK", room / 1024);
    return true;
}

void server_open(struct server *s, const char *binary, const char *const *settings)
{
    size_t count = 0, extra = 0;
    while (environ[count]) ++count;
    while (settings && settings[extra]) ++extra;
    const char **env = checked_malloc((count + extra + 1) * sizeof(*env));
    // Keep the scorer's pinned QSA mode even though the timing server filters runtime overrides.
    bool qsa_given = false;
    for (size_t i = 0; i < extra; ++i) qsa_given |= !strncmp(settings[i], "MODEL_QSA=", sizeof("MODEL_QSA=") - 1);
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        const char *entry = environ[i];
        if ((strncmp(entry, "MODEL_", 6) && strncmp(entry, "QWEN_", 5)) ||
            (!qsa_given && (!strcmp(entry, "MODEL_QSA=0") || !strcmp(entry, "MODEL_QSA=1"))))
            env[used++] = entry;
    }
    for (size_t i = 0; i < extra; ++i) env[used++] = settings[i];
    env[used] = NULL;

    int to[2], from[2];
    check(pipe(to) == 0 && pipe(from) == 0, "pipe: %s", strerror(errno));
    check(fcntl(to[1], F_SETFD, FD_CLOEXEC) == 0 && fcntl(from[0], F_SETFD, FD_CLOEXEC) == 0
          && fcntl(to[1], F_SETNOSIGPIPE, 1) == 0, "server pipe: %s", strerror(errno));
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, to[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions, from[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, to[1]);
    posix_spawn_file_actions_addclose(&actions, from[0]);
    const char *argv[] = {binary, "serve", NULL};
    const int error = posix_spawn(&s->pid, binary, &actions, NULL, (char *const *)argv, (char *const *)env);
    posix_spawn_file_actions_destroy(&actions);
    free(env);
    check(error == 0, "cannot run %s: %s", binary, strerror(error));
    close(to[0]), close(from[1]);
    s->in = to[1], s->out = from[0];
    s->used = 0, s->capacity = 1 << 16, s->buffer = checked_malloc(s->capacity), s->gpu_energy = false;
    s->retry_memory = s->memory_failed = false;
}

void server_close(struct server *s)
{
    if (!s->pid) return;
    close(s->in);
    int status;
    check(waitpid(s->pid, &status, 0) == s->pid, "waitpid: %s", strerror(errno));
    close(s->out);
    free(s->buffer);
    s->pid = 0;
    // Must match the runtime's exit status for a workspace or expert floor past MODEL_MEMORY.
    if (s->retry_memory && WIFEXITED(status) && WEXITSTATUS(status) == 75) {
        s->memory_failed = true;
        return;
    }
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "serve exited with status %d", status);
}

static double energy(pid_t pid)
{
    struct rusage_info_v6 r;
    return proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)&r) == 0 ? r.ri_energy_nj * 1e-9 : NAN;
}

// libIOReport (private, no header): the "Energy Model" channels count energy per block of the chip, without privileges.
typedef struct IOReportSubscription *IOReportSubscriptionRef;
CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t, uint64_t, uint64_t);
IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef channels, CFMutableDictionaryRef *subscribed,
                                                   uint64_t, CFTypeRef);
CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef subscription, CFMutableDictionaryRef channels, CFTypeRef);
CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef before, CFDictionaryRef after, CFTypeRef);
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel, int32_t);

static IOReportSubscriptionRef gpu_subscription;
static CFMutableDictionaryRef gpu_channels;

// A sample of the energy channels, or NULL where IOReport has none.
static CFDictionaryRef gpu_sample(void)
{
    if (!gpu_channels) {
        CFDictionaryRef group = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
        if (!group) return NULL;
        gpu_channels = CFDictionaryCreateMutableCopy(NULL, 0, group);
        CFRelease(group);
        CFMutableDictionaryRef subscribed = NULL;
        gpu_subscription = IOReportCreateSubscription(NULL, gpu_channels, &subscribed, 0, NULL);
        if (subscribed) CFRelease(subscribed);
    }
    return gpu_subscription ? IOReportCreateSamples(gpu_subscription, gpu_channels, NULL) : NULL;
}

// GPU energy between two samples (whole system: the GPU runs nothing else during a bench), joules; NAN without samples.
static double gpu_joules(CFDictionaryRef before, CFDictionaryRef after)
{
    if (!before || !after) return NAN;
    CFDictionaryRef delta = IOReportCreateSamplesDelta(before, after, NULL);
    CFRelease(before), CFRelease(after);
    if (!delta) return NAN;
    CFArrayRef channels = CFDictionaryGetValue(delta, CFSTR("IOReportChannels"));
    double joules = NAN;
    for (CFIndex i = 0; channels && i < CFArrayGetCount(channels); ++i) {
        CFDictionaryRef c = CFArrayGetValueAtIndex(channels, i);
        CFStringRef name = IOReportChannelGetChannelName(c), unit = IOReportChannelGetUnitLabel(c);
        if (!name || !unit || !CFEqual(name, CFSTR("GPU Energy"))) continue;
        const double scale = CFEqual(unit, CFSTR("mJ")) ? 1e-3 : CFEqual(unit, CFSTR("uJ")) ? 1e-6 : 1e-9;
        joules = (isnan(joules) ? 0 : joules) + scale * (double)IOReportSimpleGetIntegerValue(c, 0);
    }
    CFRelease(delta);
    return joules;
}

// A sample taken once the GPU counter has settled: it publishes in steps of ~10 ms and lags the work, so a sample
// taken right after a request misses part of it. Settled: under 15 mJ (0.5 W) in 30 ms, waiting at most ~1 s.
static CFDictionaryRef gpu_settled(void)
{
    CFDictionaryRef last = gpu_sample();
    for (int i = 0; last && i < 30; ++i) {
        usleep(30000);
        CFDictionaryRef now = gpu_sample();
        if (!now) break;
        CFRetain(last), CFRetain(now);
        const double joules = gpu_joules(last, now);  // releases the extra references
        CFRelease(last);
        last = now;
        if (!(joules >= 0.015)) break;
    }
    return last;
}

// The next line starting with "METRICS ", as JSON.
static struct json *metrics(struct server *s)
{
    for (;;) {
        char *end = memchr(s->buffer, '\n', s->used);
        if (end) {
            *end = '\0';
            struct json *found = NULL;
            if (!strncmp(s->buffer, "METRICS ", 8)) {
                const char *error = NULL;
                found = json_parse(s->buffer + 8, &error);
                check(found, "serve METRICS: %s", error);
            }
            const size_t line = (size_t)(end - s->buffer) + 1;
            memmove(s->buffer, end + 1, s->used - line);
            s->used -= line;
            if (found) return found;
            continue;
        }
        if (s->used + 1 == s->capacity) s->buffer = checked_realloc(s->buffer, s->capacity *= 2);
        const ssize_t got = read(s->out, s->buffer + s->used, s->capacity - s->used - 1);
        if (!got) {
            server_close(s);
            check(s->memory_failed, "serve stopped before its METRICS line");
            return NULL;
        }
        if (got < 0 && errno == EINTR) continue;
        check(got > 0, "serve METRICS: %s", strerror(errno));
        s->used += (size_t)got;
    }
}

// Sends "word limit count ids..." and reads the METRICS line; energy as for bench.
static struct measurement request(struct server *s, const char *word, unsigned limit, unsigned step,
                                  const uint32_t *ids, unsigned count)
{
    size_t capacity = 48 + (size_t)count * 11, used = 0;
    char *text = checked_malloc(capacity);
    used += (size_t)snprintf(text, capacity, "%s %u", word, limit);
    if (step) used += (size_t)snprintf(text + used, capacity - used, " %u", step);
    used += (size_t)snprintf(text + used, capacity - used, " %u", count);
    for (unsigned i = 0; i < count; ++i) used += (size_t)snprintf(text + used, capacity - used, " %u", ids[i]);
    text[used++] = '\n';
    CFDictionaryRef gpu_before = s->gpu_energy ? gpu_settled() : NULL;
    const double before = energy(s->pid);
    for (size_t sent = 0; sent < used;) {
        const ssize_t wrote = write(s->in, text + sent, used - sent);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote < 0 && errno == EPIPE) {
            free(text);
            server_close(s);
            check(s->memory_failed, "serve closed its input before the request");
            return (struct measurement){0};
        }
        check(wrote > 0, "cannot write to serve: %s", strerror(errno));
        sent += (size_t)wrote;
    }
    free(text);
    struct json *j = metrics(s);
    if (!j) return (struct measurement){0};
    const double after = energy(s->pid);
    check(isfinite(before) && isfinite(after), "serve: cannot measure process energy");
    struct measurement m = {json_number(j, "prefill_ms", 0), json_number(j, "decode_ms", 0), after - before,
                            s->gpu_energy ? gpu_joules(gpu_before, gpu_settled()) : NAN,
                            (unsigned)json_number(j, "decode_steps", 0), (unsigned)json_number(j, "accepted_drafts", 0),
                            (unsigned)json_number(j, "reused_tokens", 0), json_bool(j, "verify_reusable", false)};
    json_free(j);
    return m;
}

struct measurement server_bench(struct server *s, const uint32_t *ids, unsigned count, unsigned prompt)
{
    check(prompt && prompt < count, "bench: %u prompt tokens of %u", prompt, count);
    return request(s, "bench", prompt, 0, ids, count);
}

struct measurement server_verify(struct server *s, const uint32_t *ids, unsigned count, unsigned prompt, unsigned step)
{
    check(prompt && prompt < count && step, "verify: invalid prompt or step");
    return request(s, "verify", prompt, step, ids, count);
}

struct measurement server_generate(struct server *s, const uint32_t *ids, unsigned prompt, unsigned limit)
{
    return request(s, "generate", limit, 0, ids, prompt);
}

double server_joules(const struct server *s)
{
    const double joules = energy(s->pid);
    check(isfinite(joules), "serve: cannot measure process energy");
    return joules;
}

struct measurement server_best(struct server *s, const uint32_t *ids, unsigned count, unsigned prompt, int repeats)
{
    server_bench(s, ids, count, prompt);
    struct measurement best = {0};
    for (int i = 0; i < repeats; ++i) {
        const struct measurement m = server_bench(s, ids, count, prompt);
        if (!i || m.prefill_ms + m.decode_ms < best.prefill_ms + best.decode_ms) best = m;
    }
    return best;
}

void performance_measure(const char *binary, const uint32_t *ids, size_t count, struct performance *p)
{
    static const unsigned PROMPTS[PERFORMANCE_PROMPTS] = {128, 512, 1024};
    check(count > 128 + PERFORMANCE_DECODE && count > 1024, "performance: needs more than 1024 tokens");
    struct server s;
    char memory[48];
    const char *settings[] = {native_memory_setting(memory) ? memory : NULL, NULL};
    server_open(&s, binary, settings);
    s.gpu_energy = true;
    struct measurement short_prompt = {0};
    for (int i = 0; i < PERFORMANCE_PROMPTS; ++i) {
        const struct measurement m = server_best(&s, ids, PROMPTS[i] + 1, PROMPTS[i], 3);
        p->prompts[i] = PROMPTS[i];
        p->prefill_tps[i] = PROMPTS[i] / (m.prefill_ms * 1e-3), p->prefill_mj[i] = 1e3 * m.joules / PROMPTS[i];
        p->prefill_gpu_mj[i] = 1e3 * m.gpu_joules / PROMPTS[i];
        if (!i) short_prompt = m;
    }
    // Decode energy: the request minus the same prompt's prefill-only request.
    const struct measurement m = server_best(&s, ids, 128 + PERFORMANCE_DECODE, 128, 3);
    p->decode_tps = m.decode_steps / (m.decode_ms * 1e-3);
    p->decode_mj = 1e3 * (m.joules - short_prompt.joules) / m.decode_steps;
    p->decode_gpu_mj = 1e3 * (m.gpu_joules - short_prompt.gpu_joules) / m.decode_steps;
    server_close(&s);
}

void performance_json(FILE *out, const struct performance *p)
{
    fputs("{\"prefill\": [", out);
    for (int i = 0; i < PERFORMANCE_PROMPTS; ++i)
        fprintf(out, "%s{\"tokens\": %u, \"tokens_per_second\": %.0f, \"mj_per_token\": %.2f, \"gpu_mj_per_token\": %.2f}",
                i ? ", " : "", p->prompts[i], p->prefill_tps[i], p->prefill_mj[i], isnan(p->prefill_gpu_mj[i]) ? -1 : p->prefill_gpu_mj[i]);
    fprintf(out, "],\n  \"decode\": {\"prompt\": 128, \"tokens\": %d, \"tokens_per_second\": %.1f, \"mj_per_token\": %.1f,"
                 " \"gpu_mj_per_token\": %.2f, \"drafts\": \"none (teacher-forced)\"},\n  \"energy\": \"mj_per_token: the process\'s"
                 " CPU and SME (ri_energy_nj); gpu_mj_per_token: the GPU, whole system (IOReport Energy Model; -1: not available)\"}",
            PERFORMANCE_DECODE, p->decode_tps, p->decode_mj, isnan(p->decode_gpu_mj) ? -1 : p->decode_gpu_mj);
}
