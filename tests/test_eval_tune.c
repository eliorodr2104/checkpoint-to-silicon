// The gate's paired decode check and the tuner's warm servers, early rejections and nonfinite scores, on fake binaries.
// build/test_eval_tune runs from the repository root. The tuner's private helpers come from its source; its public names
// are renamed so that the generic test rule, which links tune.o too, still applies.
#define tuning_runtime_id included_runtime_id
#define tune included_tune
#define tuning_finish_cache included_finish_cache
#define tuning_defaults included_defaults
#define tuning_defines included_defines
#define tuning_json included_json
#include "../src/lower/tune.c"

#include <assert.h>
#include <sys/wait.h>
#include "../src/ir/composition.h"

enum { MASK = (1 << 0) | (1 << 2) };

static void put(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    assert(f && fputs(text, f) >= 0 && !fclose(f) && !chmod(path, 0700));
}

// A scorer whose decode NLL per token differs from prefill's by row k's entry in TEST_DELTAS. A row's first ID is k.
static int fake_score(void)
{
    double delta[DECODE_ROWS] = {0};
    const char *at = getenv("TEST_DELTAS");
    for (unsigned k = 0; k < DECODE_ROWS; ++k) delta[k] = strtod(at, (char **)&at);
    const bool decode = getenv("MODEL_SCORE_STEP") != NULL;
    const char *size = getenv("MODELC_SCORE_GROUP_ROWS");
    const unsigned group = size ? (unsigned)atoi(size) : 0;
    unsigned n, rows = 0;
    while (scanf("%u", &n) == 1) {
        unsigned k, id;
        assert(scanf("%u", &k) == 1);
        for (unsigned i = 1; i < n; ++i) assert(scanf("%u", &id) == 1);
        printf("ROW %.12f %u 0.5 7\n", (2.01 + (decode ? delta[k] : 0)) * (n - 1), n - 1);
        if (group && !(++rows % group)) printf("SCORE 2 %u 0\n", group * (n - 1));
    }
    return 0;
}

static size_t gate_rows(struct gate *g, const struct panels *p, const char *binary, const char *deltas, const char *percent)
{
    assert(!setenv("TEST_DELTAS", deltas, 1));
    const double limit = percent ? log1p(atof(percent) / 100) : 0;
    if (percent) assert(!setenv("MODELC_GATE_PAIRED", "1", 1));
    else assert(!unsetenv("MODELC_GATE_PAIRED"));
    g->decode_rows = 0;
    gate_native(g, p, binary, "eval-tune.rows", GATE_PREFILL, true, limit);
    gate_native(g, p, binary, "eval-tune.rows", GATE_DECODE, true, limit);
    return g->decode_rows;
}

static void check_gate(const char *binary)
{
    static struct gate g;
    struct panels p = {.mask = MASK};
    g.mask = MASK;
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(MASK >> lang & 1)) continue;
        p.gate[lang] = calloc((size_t)GATE_ROWS * PANEL_LENGTH, sizeof(uint32_t));
        assert(p.gate[lang]);
        for (unsigned k = 0; k < GATE_ROWS; ++k) {
            p.gate[lang][k * PANEL_LENGTH] = k;
            g.tokens[lang][k] = PANEL_LENGTH - 1, g.nll[lang][k][GATE_REFERENCE] = 2.0 * (PANEL_LENGTH - 1);
        }
    }
    // Prefill reads 0.01 nat over the reference; 5% is 0.0488.
    const char *close = "1e-4 -1e-4 2e-4 0 1e-4 -1e-4 2e-4 0 0 0 0 0 0 0 0 0";
    const char *noisy = "1e-2 -1e-2 1e-2 -1e-2 1e-2 -1e-2 1e-2 -1e-2 0 0 0 0 0 0 0 0";
    const char *noisier = "2e-2 -2e-2 2e-2 -2e-2 2e-2 -2e-2 2e-2 -2e-2 0 0 0 0 0 0 0 0";
    const char *apart = "3e-2 3e-2 3e-2 3e-2 3e-2 3e-2 3e-2 3e-2 0 0 0 0 0 0 0 0";
    assert(!unsetenv("MODELC_GATE_PARITY"));
    assert(gate_rows(&g, &p, binary, close, NULL) == DECODE_ROWS);  // the default
    assert(gate_rows(&g, &p, binary, close, "5") == DECODE_ROWS);   // not without MODELC_GATE_PARITY=1
    assert(!setenv("MODELC_GATE_PARITY", "1", 1));
    assert(gate_rows(&g, &p, binary, close, NULL) == DECODE_ROWS);  // bit-exact parity stays strict
    assert(gate_rows(&g, &p, binary, "0", NULL) == 2);
    assert(gate_rows(&g, &p, binary, close, "5") == 4);
    double error;
    assert(fabs(gate_gap(&g, 0, GATE_DECODE, &error) - 0.01005) < 1e-9);
    assert(gate_rows(&g, &p, binary, noisy, "5") == 8);
    assert(gate_rows(&g, &p, binary, noisier, "5") == DECODE_ROWS);
    assert(gate_rows(&g, &p, binary, apart, "5") == DECODE_ROWS);   // steady, but the paths disagree
    assert(gate_rows(&g, &p, binary, close, "1.01") == DECODE_ROWS);  // 0.01005 nat: on the limit
    assert(gate_rows(&g, &p, binary, "0", "0.5") == DECODE_ROWS);   // over it: the failing verdict rests on every row
    assert(!setenv("MODEL_SKIP", "0.1", 1));
    assert(gate_rows(&g, &p, binary, close, "5") == DECODE_ROWS);   // a row depends on the ones before it
    assert(!unsetenv("MODEL_SKIP"));
    assert(!unsetenv("MODELC_GATE_PARITY") && !unsetenv("MODELC_GATE_PAIRED"));
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) free(p.gate[lang]);
}

// An export must learn that its tokenizer is missing before the teacher is scored, and knows tekken.json.
static void check_export_tokenizer(void)
{
    static struct gate g;
    struct composition c = {.width = 1, .vocab = REFERENCE_TOP, .readout = REFERENCE_TOP};
    struct model m = {.directory = ".", .width = 1, .vocab = REFERENCE_TOP, .file_count = 1, .norm_eps = 1e-5f, .experts = 1,
                      .composition = &c};
    float embedding[REFERENCE_TOP] = {1, 1}, head[REFERENCE_TOP] = {0, 4}, norm = 1;
    struct reference r = {.model = &m, .embedding = embedding, .head = {head, REFERENCE_TOP, 1, false}, .final_norm = &norm,
                          .mapped = true};
    const char checkpoint[1][65] = {{0}};
    struct panels p = {.mask = 1, .gate = {calloc((size_t)GATE_ROWS * PANEL_LENGTH, sizeof(uint32_t))}};
    assert(p.gate[0]);
    fflush(NULL);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        gate_reference(&g, &p, &r, checkpoint, NULL);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
    put("tekken.json", "{\"tekken\":1}"), put("config.json", "{}");
    gate_reference(&g, &p, &r, checkpoint, NULL);
    char digest[65], expected[65];
    gate_teacher_export("teacher.bin", &g, &p, &r, checkpoint, digest);
    sha256_file("tekken.json", expected);
    FILE *f = fopen("teacher.bin", "rb");
    char manifest[4096] = "";
    assert(f && fread(manifest, 1, sizeof(manifest) - 1, f) > 4 && !fclose(f));
    const char *field = strstr(manifest + 4, "\"tokenizer_json_sha256\":\"");
    assert(field && !strncmp(field + strlen("\"tokenizer_json_sha256\":\""), expected, 64));
    assert(!unlink("teacher.bin") && !unlink("tekken.json") && !unlink("config.json"));
    free(p.gate[0]);
}

static void check_quality(void)
{
    const double base[] = {60, 60, 60, 60};
    double change;
    for (unsigned bad = 0; bad < 3; ++bad) {
        const double value = bad == 0 ? NAN : bad == 1 ? INFINITY : -INFINITY;
        const double candidate[] = {59, 59, value, 59};
        assert(quality_change(base, candidate, 4, 11, &change) == 1 && isnan(change));
        assert(quality_change(candidate, base, 4, 11, &change) == 1 && isnan(change));
        // The fastest candidate cannot win with it, and it loses to a slower sound one.
        assert(choose(2, (const double[]){1, .5}, (const double[]){0, change}, (const int[]){0, 1}) == 0);
    }
    assert(quality_change(base, base, 4, 11, &change) == 0 && change == 0);
}

static char *calls(void)
{
    char *text = read_text("server.calls", NULL);
    assert(!unlink("server.calls"));
    return text;
}

static void expect_calls(const char *expected)
{
    char *text = calls();
    if (strcmp(text, expected)) fprintf(stderr, "calls \"%s\", expected \"%s\"\n", text, expected);
    assert(!strcmp(text, expected));
    free(text);
}

// One letter per request, "|" per process.
static void check_servers(void)
{
    put("server", "#!/bin/sh\n"
        "case \"$1\" in\n"
        "info) echo '{\"gpu\":false,\"kv_formats\":33,\"expert_file_bytes\":7}'; exit ;;\n"
        "score) while read -r row; do echo 'ROW 511 511'; done; exit ;;\n"
        "esac\n"
        "printf '|' >> server.calls\n"
        "n=0\n"
        "while read -r command limit rest; do\n"
        "  n=$((n + 1)); ms=${MODEL_TEST_MS:-100}\n"
        "  if [ \"$command\" = verify ]; then\n"
        "    printf '%s' \"${rest%% *}\" >> server.calls\n"
        "    reusable=${MODEL_TEST_KEEPS:-false}; reused=0\n"
        "    [ $reusable = false ] || [ $n = 1 ] || reused=$limit\n"
        "    [ \"$MODEL_TEST_FLIPS\" != $n ] || reusable=true\n"
        "    printf 'METRICS {\"prefill_ms\":1,\"decode_ms\":%s00,\"decode_steps\":10,\"reused_tokens\":%s,\"verify_reusable\":%s}\\n'"
        " \"${rest%% *}\" $reused $reusable\n"
        "  else\n"
        "    printf '%s' \"$MODEL_TEST_SIDE\" >> server.calls\n"
        "    printf 'METRICS {\"prefill_ms\":%s,\"decode_ms\":%s,\"decode_steps\":1}\\n' $ms $ms\n"
        "  fi\n"
        "done\n");
    static uint32_t ids[QUALITY_TOKENS];
    // A name without a slash, as in `compile -o server`.
    unsigned formats;
    double bytes, nll[2 * 64];
    assert(!binary_info("server", &formats, &bytes) && formats == 33 && bytes == 7);
    const struct panels p = {.mask = 1, .ids = {ids}, .count = {QUALITY_TOKENS}};
    const char *const none[] = {NULL};
    assert(score_rows("server", none, &p, 512, "server.rows", nll, NULL) == 16 && nll[15] == 511);

    struct tuning t = {0};
    double cost[TUNE_STEPS];
    const char *status;
    // The settings of a curve come from the tuning alone: a wrapper sets the fixture's.
    const char *const wrapped[] = {"", "MODEL_TEST_KEEPS=true ", "MODEL_TEST_FLIPS=5 "};
    const char *const expected[] = {"|112345678", "|1122334455667788", "|11234"};
    for (unsigned i = 0; i < 3; ++i) {
        char text[96];
        snprintf(text, sizeof(text), "#!/bin/sh\n%sexec ./server \"$@\"\n", wrapped[i]);
        put("curve", text);
        const unsigned finished = verify_curve("./curve", &t, ids, 8, 4, 1, cost, &status);
        assert(finished == (i == 2 ? 0 : TUNE_STEPS));
        expect_calls(expected[i]);
        for (unsigned k = 0; k < finished; ++k) assert(cost[k] == 10 * STEPS[k]);
    }
    assert(!unlink("curve"));

    const char *const a[] = {"MODEL_TEST_SIDE=a", "MODEL_TEST_MS=100", NULL};
    const char *const slower[] = {"MODEL_TEST_SIDE=b", "MODEL_TEST_MS=115", NULL};
    const char *const near[] = {"MODEL_TEST_SIDE=c", "MODEL_TEST_MS=114", NULL};
    const char *const faster[] = {"MODEL_TEST_SIDE=d", "MODEL_TEST_MS=50", NULL};
    const struct { const char *const *b; double time; const char *paired, *serial, *carried; } cases[] = {
        // paired: a and b open, a warm-up each, then a b b (a). serial: a, b, and a again with its history replayed.
        {slower, 1.15, "||abab" "b", "|aa|bbb", "|aa|bbb"},
        {near, 1.14, "||acac" "ca", "|aa|ccc|aaa", "|aa|ccc|aaa"},
        {faster, .5, "||adad" "da", "|aa|ddd|aaa", "aa|ddd|aaa"},  // the server left on a by the case before
    };
    struct server carried = {0}, unused = {0};
    double time, energy;
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        struct trial_work work = {.early = true};
        t.serial_abba = false;
        assert(compare_trials("./server", &t, &unused, a, cases[i].b, SME, ids, false, &time, &energy, &work));
        assert(fabs(time - cases[i].time) < 1e-12);
        char *text = calls();  // the two processes start in either order
        unsigned opens = 0, requests = 0;
        for (const char *c = text; *c; ++c) opens += *c == '|', requests += *c != '|';
        assert(opens == 2 && requests == strlen(cases[i].paired) - 2);
        free(text);
        t.serial_abba = true;
        assert(compare_trials("./server", &t, &unused, a, cases[i].b, SME, ids, false, &time, &energy, &work));
        assert(fabs(time - cases[i].time) < 1e-12);
        expect_calls(cases[i].serial);
        work.carry = &carried;
        assert(compare_trials("./server", &t, &unused, a, cases[i].b, SME, ids, false, &time, &energy, &work));
        assert(fabs(time - cases[i].time) < 1e-12 && (carried.pid != 0) == (i > 0));
        expect_calls(cases[i].carried);
    }
    server_close(&carried);
    // Without the caller's leave the ratio keeps its four runs.
    assert(compare_trials("./server", &t, &unused, a, slower, SME, ids, false, &time, &energy, NULL));
    expect_calls("|aa|bbb|aaa");
    // Two contexts: only the second can end early, and only once the first is no gain.
    struct trial_work work = {.early = true};
    assert(compare_trials("./server", &t, &unused, a, slower, LONG, ids, false, &time, &energy, &work));
    assert(fabs(time - 1.15) < 1e-12);
    expect_calls("|aa|bbb|aaa|aa|bbb");
    assert(!unlink("server") && !file_exists("server.rows"));
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "score")) return fake_score();
    char *self = realpath(argv[0], NULL);
    char directory[] = "build/eval-tune.XXXXXX";
    assert(self && mkdtemp(directory) && !chdir(directory));
    assert(!symlink(self, "scorer"));
    for (const char *const *name = (const char *const[]){"MODEL_THREADS", "MODEL_MEMORY", "QWEN_MEMORY", "MODEL_SKIP", "QWEN_SKIP", NULL};
         *name; ++name) unsetenv(*name);
    check_gate("scorer");
    check_export_tokenizer();
    check_quality();
    check_servers();
    assert(!unlink("scorer") && !chdir("../..") && !rmdir(directory));
    free(self);
    puts("test_eval_tune: paired decode rows, early export refusal, nonfinite scores and warm servers");
    return 0;
}
