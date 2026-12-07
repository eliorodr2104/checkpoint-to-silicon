// Exercise the gate's row selection and quality fallback with a score-compatible test executable.
#include <assert.h>
#include <dirent.h>
#include <mach-o/loader.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/common/json.h"
#include "../src/eval/eval.h"

extern char **environ;

static char *pin_producer(const char *binary)
{
    char *absolute = realpath(binary, NULL);
    assert(absolute);
    char digest[65];
    sha256_file(absolute, digest);
    char *pinned = checked_malloc(66 + strlen(absolute));
    sprintf(pinned, "%s:%s", digest, absolute);
    free(absolute);
    return pinned;
}

static void check_cache_refusal(const char *binary, const char *directory, const char *pinned, const char *kind,
                                const char *expected)
{
    assert(!setenv("MODELC_REFERENCE_CACHE_FROM", pinned, 1));
    int diagnostic[2];
    assert(!pipe(diagnostic));
    posix_spawn_file_actions_t actions;
    assert(!posix_spawn_file_actions_init(&actions));
    assert(!posix_spawn_file_actions_adddup2(&actions, diagnostic[1], STDERR_FILENO));
    assert(!posix_spawn_file_actions_addclose(&actions, diagnostic[0]));
    char *const argv[] = {(char *)binary, "reference-cache", (char *)directory, (char *)kind, NULL};
    pid_t pid;
    assert(!posix_spawn(&pid, binary, &actions, NULL, argv, environ));
    assert(!posix_spawn_file_actions_destroy(&actions) && !close(diagnostic[1]));
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 1);
    char output[1024];
    const ssize_t size = read(diagnostic[0], output, sizeof(output) - 1);
    assert(size > 0 && !close(diagnostic[0]));
    output[size] = '\0';
    assert(strstr(output, expected));
    assert(!unsetenv("MODELC_REFERENCE_CACHE_FROM"));
}

static void test_search_cache(const char *binary, char *directory, const char *probe)
{
    char temporary[] = "build/search.XXXXXX";
    if (!directory) directory = mkdtemp(temporary);
    assert(directory);
    char *config = path_join(directory, "config.json");
    FILE *f;
    if (!probe) {
        f = fopen(config, "w");
        assert(f && fputs("{}", f) >= 0 && !fclose(f));
    }
    struct composition c = {.width = 1, .vocab = REFERENCE_TOP, .readout = REFERENCE_TOP};
    struct model m = {.directory = directory, .width = 1, .vocab = REFERENCE_TOP, .norm_eps = 1e-5f, .composition = &c};
    float embedding[REFERENCE_TOP] = {1}, head[REFERENCE_TOP] = {0}, norm = 1;
    struct reference r = {.model = &m, .embedding = embedding, .head = {head, REFERENCE_TOP, 1}, .final_norm = &norm};
    char checkpoint[1][65] = {{0}};
    struct panels p = {.mask = 1, .ids = {calloc(PANEL_LENGTH, sizeof(uint32_t))}, .count = {PANEL_LENGTH}};
    assert(p.ids[0]);
    struct quality baseline = {0}, warm = {0}, recovered = {0};
    if (probe) {
        if (!strcmp(probe, "gate")) {
            struct gate *g = calloc(1, sizeof(*g));
            p.gate[0] = calloc((size_t)GATE_ROWS * PANEL_LENGTH, sizeof(uint32_t));
            assert(g && p.gate[0]);
            gate_reference(g, &p, &r, (const char (*)[65])checkpoint, directory);
            free(g);
        } else quality_reference_cached(&baseline, &p, &r, (const char (*)[65])checkpoint, directory);
        panels_close(&p);
        free(config);
        return;
    }
    quality_reference_cached(&baseline, &p, &r, (const char (*)[65])checkpoint, directory);
    const uint32_t first = p.top[0];
    const float probability = p.logp[0];
    head[1] = 4;
    quality_reference_cached(&warm, &p, &r, (const char (*)[65])checkpoint, directory);
    assert(warm.nll[0][0][0] == baseline.nll[0][0][0] && warm.tokens[0][0] == baseline.tokens[0][0]);
    assert(p.top[0] == first && p.logp[0] == probability);
    char *pinned = pin_producer(binary);
    assert(!setenv("MODELC_REFERENCE_CACHE_FROM", pinned, 1));
    quality_reference_cached(&warm, &p, &r, (const char (*)[65])checkpoint, directory);
    assert(warm.nll[0][0][0] == baseline.nll[0][0][0] && p.top[0] == first);
    assert(!unsetenv("MODELC_REFERENCE_CACHE_FROM"));
    const char first_hex = pinned[0];
    pinned[0] = first_hex == '0' ? '1' : '0';
    check_cache_refusal(binary, directory, pinned, "search", "SHA-256 mismatch");
    pinned[0] = first_hex;
    char *truncated = path_join(directory, "truncated");
    struct mach_header_64 header;
    f = fopen(binary, "rb");
    assert(f && fread(&header, sizeof(header), 1, f) == 1 && !fclose(f));
    f = fopen(truncated, "wb");
    assert(f && fwrite(&header, sizeof(header), 1, f) == 1 && !fclose(f));
    char *short_pin = pin_producer(truncated);
    check_cache_refusal(binary, directory, short_pin, "search", "invalid arm64 Mach-O");
    assert(!unlink(truncated));
    free(truncated), free(short_pin);
    DIR *dir = opendir(directory);
    assert(dir);
    for (struct dirent *entry; (entry = readdir(dir));)
        if (!strncmp(entry->d_name, "search-", 7)) {
            char *path = path_join(directory, entry->d_name);
            f = fopen(path, "w");  // simulate a damaged cache entry
            assert(f && !fclose(f));
            check_cache_refusal(binary, directory, pinned, "search", "pinned search record missing or invalid");
            f = fopen(path, "rb");
            assert(f && fgetc(f) == EOF && !fclose(f));
            quality_reference_cached(&recovered, &p, &r, (const char (*)[65])checkpoint, directory);
            assert(recovered.nll[0][0][0] > baseline.nll[0][0][0] && p.top[0] == 1);
            assert(!unlink(path));
            check_cache_refusal(binary, directory, pinned, "search", "pinned search record missing or invalid");
            assert(access(path, F_OK) != 0);
            free(path);
            break;
        }
    assert(recovered.tokens[0][0] == baseline.tokens[0][0]);
    struct gate *g = calloc(1, sizeof(*g));
    p.gate[0] = calloc((size_t)GATE_ROWS * PANEL_LENGTH, sizeof(uint32_t));
    assert(g && p.gate[0]);
    assert(gate_sample_reference(g, &p, &r, (const char (*)[65])checkpoint, directory) == 1);
    const double sample_nll = g->nll[0][0][GATE_REFERENCE];
    char sample_top[65], sample_logp[65], full_top[65], full_logp[65];
    sha256_bytes((const uint8_t *)g->top[0][0], sizeof(g->top[0][0]), sample_top);
    sha256_bytes((const uint8_t *)g->logp[0][0], sizeof(g->logp[0][0]), sample_logp);
    assert(g->tokens[0][0] == PANEL_LENGTH - 1 && g->tokens[0][1] == 0);
    rewinddir(dir);
    for (struct dirent *entry; (entry = readdir(dir));)
        assert(strncmp(entry->d_name, "gate-", 5));
    gate_reference(g, &p, &r, (const char (*)[65])checkpoint, directory);
    const double original_nll = g->nll[0][0][0];
    sha256_bytes((const uint8_t *)g->top[0][0], sizeof(g->top[0][0]), full_top);
    sha256_bytes((const uint8_t *)g->logp[0][0], sizeof(g->logp[0][0]), full_logp);
    assert(sample_nll == original_nll && !strcmp(sample_top, full_top) && !strcmp(sample_logp, full_logp));
    head[1] = 0;
    assert(!setenv("MODELC_REFERENCE_CACHE_FROM", pinned, 1));
    assert(gate_sample_reference(g, &p, &r, (const char (*)[65])checkpoint, directory) == 0);
    assert(g->nll[0][0][0] == original_nll);
    assert(!unsetenv("MODELC_REFERENCE_CACHE_FROM"));
    rewinddir(dir);
    for (struct dirent *entry; (entry = readdir(dir));)
        if (!strncmp(entry->d_name, "gate-", 5)) {
            char *path = path_join(directory, entry->d_name);
            f = fopen(path, "r+b");
            assert(f && !fseek(f, -1, SEEK_END) && fputc('!', f) != EOF && !fclose(f));
            check_cache_refusal(binary, directory, pinned, "gate", "pinned gate record missing or invalid");
            assert(gate_sample_reference(g, &p, &r, (const char (*)[65])checkpoint, directory) == 1);
            assert(g->nll[0][0][GATE_REFERENCE] < original_nll);
            f = fopen(path, "rb");
            assert(f && !fseek(f, -1, SEEK_END) && fgetc(f) == '!' && !fclose(f));
            gate_reference(g, &p, &r, (const char (*)[65])checkpoint, directory);
            assert(g->nll[0][0][0] < original_nll);
            assert(!unlink(path));
            check_cache_refusal(binary, directory, pinned, "gate", "pinned gate record missing or invalid");
            assert(access(path, F_OK) != 0);
            free(path);
            break;
        }
    free(g);
    closedir(dir);
    assert(!unlink(config) && !rmdir(directory));
    free(config), free(pinned);
    panels_close(&p);
}

static uint32_t top_id(unsigned row, unsigned token, unsigned rank) { return row + token * REFERENCE_TOP + rank; }
static float top_logp(unsigned row, unsigned token, unsigned rank) { return (float)(top_id(row, token, rank) + 1) / -1024.0f; }

static int fake_score(void)
{
    const char *memory = getenv("MODEL_MEMORY");
    unsigned long long kib = 0;
    char unit = 0, trailing = 0;
    assert(memory && sscanf(memory, "%llu%c%c", &kib, &unit, &trailing) == 2 &&
           unit == 'K' && kib > 0 && kib <= 96 * 1024);
    const char *path = getenv("MODEL_SCORE_TOP"), *group_size = getenv("MODELC_SCORE_GROUP_ROWS");
    const char *step = getenv("MODEL_SCORE_STEP"), *mismatch = getenv("MODELC_TEST_MISMATCH");
    const unsigned group = group_size ? (unsigned)atoi(group_size) : 0;
    FILE *top = path ? fopen(path, "rb") : NULL;
    if (path) {
        uint32_t entries;
        assert(top && fread(&entries, sizeof(entries), 1, top) == 1 && entries == REFERENCE_TOP);
    }
    unsigned n, rows = 0, groups = 0, tokens = 0, loss = 0;
    while (scanf("%u", &n) == 1) {
        unsigned first;
        assert(n == PANEL_LENGTH && scanf("%u", &first) == 1);
        for (unsigned j = 1; j < n; ++j) {
            unsigned id;
            assert(scanf("%u", &id) == 1 && id == first + j);
        }
        if (top)
            for (unsigned t = 0; t + 1 < n; ++t) {
                uint32_t ids[REFERENCE_TOP];
                float logp[REFERENCE_TOP];
                assert(fread(ids, sizeof(*ids), REFERENCE_TOP, top) == REFERENCE_TOP);
                assert(fread(logp, sizeof(*logp), REFERENCE_TOP, top) == REFERENCE_TOP);
                for (unsigned j = 0; j < REFERENCE_TOP; ++j)
                    assert(ids[j] == top_id(first, t, j) && logp[j] == top_logp(first, t, j));
            }
        const unsigned delta = step && mismatch && first == (unsigned)atoi(mismatch);
        if (top) printf("ROW %u %u %.12f %u\n", first + delta, n - 1, first / 128.0, first % n);
        else printf("ROW %u %u\n", first + delta, n - 1);
        loss += first + delta, tokens += n - 1, ++rows;
        if (group && rows % group == 0) {
            printf("SCORE %.12f %u 0\n", (double)loss / tokens, tokens);
            tokens = loss = 0, ++groups;
        }
    }
    if (top) assert(fgetc(top) == EOF && !fclose(top));
    if (group) assert(rows && rows % group == 0);
    else printf("SCORE %.12f %u 0\n", (double)loss / tokens, tokens), ++groups;
    FILE *calls = fopen(getenv("MODELC_TEST_SCORE_CALLS"), "a");
    assert(calls && fprintf(calls, "%u %u %u %u\n", group, rows, groups, step != NULL) > 0 && !fclose(calls));
    return 0;
}

enum { SERVED = 3, MASK = (1 << 0) | (1 << 2) | (1 << 4) };

static void check_batch(FILE *calls, unsigned count, unsigned expect_rows, bool grouped, bool decode)
{
    for (unsigned i = 0; i < (grouped ? 1 : count); ++i) {
        unsigned group, rows, groups, step;
        assert(fscanf(calls, "%u %u %u %u", &group, &rows, &groups, &step) == 4);
        assert(group == (grouped ? expect_rows : 0) && groups == (grouped ? count : 1));
        assert(rows == groups * expect_rows && step == (unsigned)decode);
    }
}

static void check_calls(const char *path, unsigned count, unsigned rows, unsigned extra, bool grouped, bool decode)
{
    FILE *calls = fopen(path, "r");
    assert(calls);
    check_batch(calls, count, rows, grouped, decode);
    if (extra) check_batch(calls, count, extra, grouped, decode);
    unsigned unexpected;
    assert(fscanf(calls, "%u", &unexpected) == EOF && !fclose(calls));
    calls = fopen(path, "w");
    assert(calls && !fclose(calls));
}

static void test_gate_batches(const char *binary, const char *work, const char *calls)
{
    static struct gate baseline, grouped;
    static uint32_t ids[LANGUAGES][GATE_ROWS][PANEL_LENGTH];
    struct panels p = {.mask = MASK};
    baseline.mask = MASK;
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(MASK >> lang & 1)) continue;
        p.gate[lang] = ids[lang][0];
        for (unsigned k = 0; k < GATE_ROWS; ++k) {
            const unsigned tag = lang * 100 + k;
            baseline.tokens[lang][k] = PANEL_LENGTH - 1;
            for (unsigned t = 0; t < PANEL_LENGTH; ++t) ids[lang][k][t] = tag + t;
            for (unsigned t = 0; t + 1 < PANEL_LENGTH; ++t)
                for (unsigned j = 0; j < REFERENCE_TOP; ++j)
                    baseline.top[lang][k][t][j] = top_id(tag, t, j), baseline.logp[lang][k][t][j] = top_logp(tag, t, j);
        }
    }
    grouped = baseline;
    setenv("MODELC_GATE_PARITY", "1", 1);
    setenv("MODEL_SCORE_STEP", "caller", 1);
    setenv("QWEN_SCORE_STEP", "legacy", 1);
    setenv("MODEL_SCORE_TOP", "caller.top", 1);
    setenv("MODELC_SCORE_GROUP_ROWS", "999", 1);
    unsetenv("MODELC_TEST_MISMATCH");
    unsetenv("MODEL_SKIP");
    unsetenv("QWEN_SKIP");
    gate_native(&baseline, &p, binary, work, GATE_PREFILL, false);
    check_calls(calls, SERVED, GATE_ROWS, 0, false, false);
    gate_native(&grouped, &p, binary, work, GATE_PREFILL, true);
    check_calls(calls, SERVED, GATE_ROWS, 0, true, false);
    assert(!memcmp(&grouped, &baseline, sizeof(grouped)));

    for (unsigned test = 0; test < 3; ++test) {
        if (test == 1) setenv("MODELC_TEST_MISMATCH", "401", 1);
        if (test == 2) unsetenv("MODELC_GATE_PARITY");
        const unsigned rows = test == 2 ? DECODE_ROWS : 2, extra = test == 1 ? DECODE_ROWS - rows : 0;
        gate_native(&baseline, &p, binary, work, GATE_DECODE, false);
        check_calls(calls, SERVED, rows, extra, false, true);
        gate_native(&grouped, &p, binary, work, GATE_DECODE, true);
        check_calls(calls, SERVED, rows, extra, true, true);
        assert(grouped.decode_rows == rows + extra && !memcmp(&grouped, &baseline, sizeof(grouped)));
    }
    assert(grouped.nll[4][1][GATE_DECODE] == 402 && grouped.nll[4][DECODE_ROWS - 1][GATE_DECODE] == 400 + DECODE_ROWS - 1);
    setenv("QWEN_SKIP", "0.1", 1);
    gate_native(&grouped, &p, binary, work, GATE_DECODE, true);
    check_calls(calls, SERVED, DECODE_ROWS, 0, false, true);
    unsetenv("QWEN_SKIP");

    // Sample the identical first held-out rows. A prefill/decode mismatch does not
    // promote the sample to the full gate even with the legacy parity shortcut set.
    setenv("MODELC_GATE_PARITY", "1", 1);
    setenv("MODELC_TEST_MISMATCH", "400", 1);
    const double later = grouped.nll[4][1][GATE_DECODE];
    gate_sample_native(&grouped, &p, binary, work, GATE_PREFILL);
    check_calls(calls, SERVED, 1, 0, true, false);
    gate_sample_native(&grouped, &p, binary, work, GATE_DECODE);
    check_calls(calls, SERVED, 1, 0, true, true);
    assert(grouped.nll[4][0][GATE_PREFILL] == 400 && grouped.nll[4][0][GATE_DECODE] == 401);
    assert(grouped.nll[4][1][GATE_DECODE] == later);
    char *text = NULL;
    size_t length;
    FILE *sample_json = open_memstream(&text, &length);
    assert(sample_json && fputc('{', sample_json) != EOF);
    gate_sample_json(sample_json, &grouped, (const double[LANGUAGES]){.05, .05, .05, .05, .05});
    assert(fputc('}', sample_json) != EOF && !fclose(sample_json));
    const char *error = NULL;
    struct json *record = json_parse(text, &error);
    assert(record && !json_get(record, "gate"));
    const struct json *sample = json_get(record, "gate_sample");
    const struct json *prefill = json_get(sample, "prefill"), *decode = json_get(sample, "decode");
    assert(json_number(prefill, "rows", 0) == 1 && json_number(decode, "rows", 0) == 1);
    assert(json_bool(json_get(prefill, "en"), "within_limit", false));
    assert(!json_bool(json_get(decode, "reasoning"), "within_limit", true));
    assert(!json_get(json_get(decode, "reasoning"), "standard_error_nat"));
    json_free(record), free(text);
    unsetenv("MODELC_GATE_PARITY");
    assert(!strcmp(getenv("MODEL_SCORE_STEP"), "caller") && !strcmp(getenv("QWEN_SCORE_STEP"), "legacy"));
    assert(!strcmp(getenv("MODEL_SCORE_TOP"), "caller.top") && !strcmp(getenv("MODELC_SCORE_GROUP_ROWS"), "999"));
    unsetenv("MODEL_SCORE_TOP");
    unsetenv("QWEN_SCORE_STEP");
    unsetenv("MODELC_TEST_MISMATCH");
}

static void test_sample_teacher(const char *directory)
{
    struct model model;
    model_open(&model, directory);
    struct reference reference;
    reference_map(&reference, &model);
    assert(reference.inkling && reference_score_batch(&reference, PANEL_LENGTH - 1) == 8);
    struct panels p = {.mask = MASK};
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(MASK >> lang & 1)) continue;
        p.gate[lang] = checked_malloc((size_t)GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t));
        for (size_t i = 0; i < (size_t)GATE_ROWS * PANEL_LENGTH; ++i)
            p.gate[lang][i] = (uint32_t)(31 * i + lang * (i % 7 + 11)) % model.composition->readout;
    }
    struct gate *full = checked_malloc(sizeof(*full)), *sample = checked_malloc(sizeof(*sample));
    gate_reference(full, &p, &reference, NULL, NULL);
    assert(gate_sample_reference(sample, &p, &reference, NULL, NULL) == 8);
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(MASK >> lang & 1)) continue;
        assert(full->nll[lang][0][GATE_REFERENCE] == sample->nll[lang][0][GATE_REFERENCE]);
        assert(full->tokens[lang][0] == sample->tokens[lang][0] && sample->tokens[lang][1] == 0);
        assert(!memcmp(full->top[lang][0], sample->top[lang][0], sizeof(sample->top[lang][0])));
        assert(!memcmp(full->logp[lang][0], sample->logp[lang][0], sizeof(sample->logp[lang][0])));
    }
    free(sample), free(full);
    panels_close(&p);
    reference_close(&reference), model_close(&model);
    puts("test_gate: the tiny Inkling sample teacher matches the full teacher byte for byte");
}

static void test_native_quality(const char *binary, const char *work, const char *calls)
{
    enum { ROWS = PANELS * PANEL_ROWS };
    static uint32_t ids[LANGUAGES][ROWS][PANEL_LENGTH];
    struct panels p = {.mask = MASK};
    struct quality baseline = {.mask = MASK}, grouped, separate;
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(MASK >> lang & 1)) continue;
        p.ids[lang] = ids[lang][0], p.count[lang] = ROWS * PANEL_LENGTH;
        for (unsigned k = 0; k < ROWS; ++k)
            for (unsigned t = 0; t < PANEL_LENGTH; ++t) ids[lang][k][t] = lang * 100 + k + t;
        for (unsigned panel = 0; panel < PANELS; ++panel) baseline.tokens[panel][lang] = PANEL_ROWS * (PANEL_LENGTH - 1);
    }
    native_quality(&grouped, &baseline, &p, binary, work);
    check_calls(calls, SERVED * PANELS, PANEL_ROWS, 0, true, true);
    setenv("MODEL_SKIP", "0.1", 1);
    native_quality(&separate, &baseline, &p, binary, work);
    check_calls(calls, SERVED * PANELS, PANEL_ROWS, 0, false, true);
    assert(!memcmp(grouped.nll, separate.nll, sizeof(grouped.nll)));
    unsetenv("MODEL_SKIP");
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "score")) return fake_score();
    if (argc == 3 && !strcmp(argv[1], "sample-teacher")) {
        test_sample_teacher(argv[2]);
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "reference-cache")) {
        test_search_cache(argv[0], argv[2], argv[3]);
        return 0;
    }
    char work[] = "build/gate.XXXXXX", calls[] = "build/gate-calls.XXXXXX";
    const int fd = mkstemp(work), log = mkstemp(calls);
    assert(fd >= 0 && log >= 0 && !close(fd) && !close(log));
    setenv("MODELC_TEST_SCORE_CALLS", calls, 1);
    memory_budget = 512u << 20;
    unsetenv("MODEL_MEMORY");
    setenv("QWEN_MEMORY", "96M", 1);
    test_gate_batches(argv[0], work, calls);
    test_native_quality(argv[0], work, calls);
    memory_budget = 0;
    assert(!unlink(calls));
    unsetenv("MODELC_REFERENCE_CACHE_FROM");
    test_search_cache(argv[0], NULL, NULL);
    puts("test_gate: identical panel scores and ordered sidecars, with grouped processes for full, sample and fallback");
    return 0;
}
