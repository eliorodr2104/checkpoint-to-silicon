// Include private cache helpers so tests exercise the production protocol without adding a public test API.
#include "../src/lower/tune.c"

#include <assert.h>
#include <sys/sysctl.h>

static void put(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    assert(f && fputs(text, f) >= 0 && fclose(f) == 0);
}

static void clean_environment(void)
{
    extern char **environ;
    for (size_t i = 0; environ[i];) {
        const char *setting = environ[i];
        if (strncmp(setting, "MODEL_", 6) && strncmp(setting, "QWEN_", 5)) {
            ++i;
            continue;
        }
        char *name = strndup(setting, strcspn(setting, "="));
        assert(name && unsetenv(name) == 0);
        free(name);
    }
}

static void check_kv_fidelity(void)
{
    const double base[] = {60, 60, 60, 60};
    const double large_gain[] = {59.4, 59.4, 60, 60};
    const double cancelled[] = {59.4, 59.4, 60.6, 60.6};
    const double acceptable[] = {59.85, 59.85, 59.85, 59.85};
    double change;
    assert(quality_change(base, large_gain, 4, 11, &change) < 0);
    assert(!kv_quality_agrees(base, large_gain, 4, 2, 11));
    assert(!kv_quality_agrees(base, cancelled, 4, 2, 11));
    assert(kv_quality_agrees(base, acceptable, 4, 2, 11));
    const double time[] = {1, .877, .935};
    assert(next_quality_candidate(3, time, 0) == 1);
    assert(next_quality_candidate(3, time, 1u << 1) == 2);
}

static void check_sme_allowance(const char *directory)
{
    char *binary = path_join(directory, "score-fixture"), *work = path_join(directory, "sme-rows");
    char *calls = path_join(directory, "score-fixture.calls");
    put(binary, "#!/bin/sh\n"
                "[ \"$1\" = score ] && [ \"$MODEL_PREFILL\" = neon ] && [ \"$MODEL_SME_INT16\" = 15 ] || exit 1\n"
                "printf x >> \"$0.calls\"\n"
                "while read -r row; do echo 'ROW 511'; done\n");
    assert(chmod(binary, 0700) == 0);
    uint32_t ids[QUALITY_TOKENS] = {0};
    const struct panels p = {.mask = 1, .ids = {ids}, .count = {QUALITY_TOKENS}};
    const char *const settings[] = {"MODEL_PREFILL=neon", "MODEL_SME_INT16=15", NULL};
    struct sme_sweep w = {.binary = binary, .rows = QUALITY_TOKENS / 512, .neon_settings = settings, .neon_allowance = NAN};
    assert(sme_int8_verdict(&w, &p, work, 0, .5) == 0);
    assert(sme_int8_verdict(&w, &p, work, 1, NAN) == 1);
    assert(isnan(w.neon_allowance) && !file_exists(calls) && !w.score.calls && !w.score.positions);
    assert(sme_int8_verdict(&w, &p, work, 1, 1) == 0 && w.neon_allowance == 1);
    assert(sme_int8_verdict(&w, &p, work, 1, 1.5) == 1);
    char *count = read_text(calls, NULL);
    assert(!strcmp(count, "x"));
    w.neon_allowance = INFINITY;
    assert(sme_int8_verdict(&w, &p, work, 1, INFINITY) == 0);
    assert(w.score.calls == 1 && w.score.positions == (size_t)w.rows * 511);
    assert(unlink(binary) == 0 && unlink(calls) == 0 && !file_exists(work));
    free(count), free(calls), free(work), free(binary);
}

struct sme_fixture { unsigned mask, ms, loss; bool scored; };

static void check_sme_deferred(const char *directory, const struct sme_fixture *cases, unsigned count,
                               unsigned expected, unsigned saved)
{
    char *binary = path_join(directory, "sme-fixture"), *schedule = path_join(directory, "sme-schedule");
    char *work = path_join(directory, "sme-rows"), *calls = path_join(directory, "sme-fixture.calls");
    char *bench = path_join(directory, "sme-fixture.bench");
    put(calls, "");
    put(schedule, "#define MODEL_WIDTH 64\n#define MODEL_HIDDEN 64\n#define MODEL_Q 64\n");
    FILE *f = fopen(binary, "w");
    assert(f);
    fputs("#!/bin/sh\ncase \"$MODEL_SME_INT16\" in\n", f);
    for (unsigned c = 0; c < count; ++c)
        fprintf(f, "%u) ms=%u; loss=%u ;;\n", cases[c].mask, cases[c].ms, cases[c].loss);
    fputs("*) exit 1 ;;\nesac\n"
          "case \"$1\" in\n"
          "serve) while read -r command limit count rest; do\n"
          "  [ \"$command $limit $count\" = 'bench 512 513' ] || exit 1\n"
          "  printf x >> \"$0.bench\"\n"
          "  printf 'METRICS {\"prefill_ms\":%s}\\n' \"$ms\"\n"
          "done ;;\n"
          "score) printf x >> \"$0.calls\"\n"
          "  [ \"$MODEL_PREFILL\" != neon ] || loss=1022\n"
          "  while read -r row; do printf 'ROW %s 511\\n' \"$loss\"; done ;;\n"
          "*) exit 1 ;;\nesac\n", f);
    assert(fclose(f) == 0 && chmod(binary, 0700) == 0);

    uint32_t ids[QUALITY_TOKENS] = {0};
    const struct panels p = {.mask = 1, .ids = {ids}, .count = {QUALITY_TOKENS}};
    struct tuning t;
    tuning_defaults(&t, true);
    assert(sweep_sme(&t, binary, &(struct tune_inputs){.schedule = schedule}, &p, work));

    char report_text[sizeof(t.sweeps) + 3];
    snprintf(report_text, sizeof(report_text), "{%s}", t.sweeps);
    struct json *report = json_parse(report_text, NULL);
    const struct json *sweep = json_get(report, "SME_INT16");
    const struct json *masks = json_get(sweep, "values"), *changes = json_get(sweep, "nll_change");
    assert(masks && masks->type == JSON_ARRAY && masks->count == count);
    assert(changes && changes->type == JSON_ARRAY && changes->count == count);
    double time[8], nll[8];
    int verdict[8];
    assert(count <= sizeof(time) / sizeof(*time));
    unsigned eager_calls = 1;  // the SME baseline, with the NEON reference counted below if needed
    bool neon = false;
    for (unsigned c = 0; c < count; ++c) {
        time[c] = (double)cases[c].ms / cases[0].ms;
        nll[c] = ((double)cases[c].loss - cases[0].loss) / 511;
        verdict[c] = time[c] >= 1 + NOISE || nll[c] > 0 ? 1 : nll[c] < 0 ? -1 : 0;
        eager_calls += c && time[c] < 1 + NOISE;
        neon |= time[c] < 1 + NOISE && nll[c] > 0;
        assert(masks->items[c].number == cases[c].mask);
        assert(changes->items[c].type == (cases[c].scored ? JSON_NUMBER : JSON_NULL));
    }
    const unsigned eager = cases[choose((int)count, time, nll, verdict)].mask;
    assert(eager == expected && t.knobs[KNOB_SME_INT16] == eager && json_number(sweep, "chosen", 0) == eager);
    char *scored = read_text(calls, NULL), *timed = read_text(bench, NULL);
    assert(strlen(scored) + saved == eager_calls + neon);
    assert(strlen(timed) == (count - 1) * (2 + 4 * ROUNDS));
    assert(unlink(binary) == 0 && unlink(calls) == 0 && unlink(schedule) == 0 && !file_exists(work));
    assert(unlink(bench) == 0);
    free(scored), free(timed), json_free(report);
    free(binary), free(bench), free(calls), free(work), free(schedule);
}

static void check_shared_memory(const char *directory)
{
    char setting[48];
    assert(!native_memory_setting(setting));
    memory_budget = memory_footprint() + (64u << 20);
    assert(native_memory_setting(setting) && !strncmp(setting, "MODEL_MEMORY=", 13));
    assert(setenv("QWEN_MEMORY", "16M", 1) == 0);
    assert(native_memory_setting(setting) && !strcmp(setting, "MODEL_MEMORY=16384K"));
    assert(setenv("MODEL_MEMORY", "8M", 1) == 0);
    assert(native_memory_setting(setting) && !strcmp(setting, "MODEL_MEMORY=8192K"));
    assert(unsetenv("MODEL_MEMORY") == 0 && unsetenv("QWEN_MEMORY") == 0);
    memory_budget = 0;

    char *binary = path_join(directory, "memory-fixture"), *log = path_join(directory, "memory-fixture.calls");
    put(binary, "#!/bin/sh\n"
                "[ \"$1\" = serve ] || exit 1\n"
                "case \"$MODEL_MEMORY\" in\n"
                "32768K) [ \"$MODEL_TEST_SIDE\" != b ] || exit 75 ;;\n"
                "65536K) mkdir \"$0.live\" || exit 1\n"
                "        trap 'rmdir \"$0.live\"' 0 ;;\n"
                "*) exit 1 ;;\nesac\n"
                "factor=2; [ \"$MODEL_TEST_SIDE\" != a ] || factor=1\n"
                "n=0\n"
                "while read -r request; do\n"
                "  n=$((n + 1))\n"
                "  printf '%s%s' \"$MODEL_TEST_SIDE\" \"$n\" >> \"$0.calls\"\n"
                "  printf 'METRICS {\"prefill_ms\":%d}\\n' \"$((n * factor))\"\n"
                "done\n");
    assert(chmod(binary, 0700) == 0);
    uint32_t ids[513] = {0};
    struct tuning t = {.native_memory = 64u << 20};
    struct server kept = {0};
    const char *const left[] = {"MODEL_TEST_SIDE=a", NULL}, *const right[] = {"MODEL_TEST_SIDE=b", NULL};
    const char *const passing[] = {"MODEL_TEST_SIDE=c", NULL};
    struct environment a, b;
    t.native_memory_limit = 16u << 20;
    assert(comparison_memory(&t) == t.native_memory_limit && child_memory(&t, t.native_memory) == t.native_memory_limit);
    t.native_memory_limit = 0;
    size_t cap = comparison_memory(&t);
    assert(cap * 2 == t.native_memory);
    double time, energy;
    assert(compare_trials(binary, &t, &kept, environment_limit(&a, &t, left, cap), environment_limit(&b, &t, passing, cap),
                          SME, ids, false, &time, &energy, NULL) && time == 2);
    char *calls = read_text(log, NULL);
    assert(!strcmp(calls, "a1c1a2c2c3a3"));
    free(calls);
    assert(unlink(log) == 0);

    assert(!compare_trials(binary, &t, &kept, environment_limit(&a, &t, left, cap), environment_limit(&b, &t, right, cap),
                           SME, ids, false, &time, &energy, NULL));
    assert(unlink(log) == 0);
    t.serial_abba = true;
    cap = comparison_memory(&t);
    assert(compare_trials(binary, &t, &kept, environment_limit(&a, &t, left, cap), environment_limit(&b, &t, right, cap),
                          SME, ids, false, &time, &energy, NULL) && time == 2);
    calls = read_text(log, NULL);
    assert(!strcmp(calls, "a1a2b1b2b3a1a2a3"));
    free(calls);
    assert(unlink(binary) == 0 && unlink(log) == 0);
    free(binary), free(log);
}

static void check_qsa_server(const char *directory)
{
    char *binary = path_join(directory, "qsa-fixture"), *calls = path_join(directory, "qsa-fixture.calls");
    put(binary, "#!/bin/sh\n"
                "[ \"$1\" = serve ] || exit 1\n"
                "printf '%s' \"$MODEL_QSA\" >> \"$0.calls\"\n");
    assert(!chmod(binary, 0700));
    assert(!setenv("MODEL_QSA", "1", 1));
    struct server server = {0};
    server_open(&server, binary, NULL);
    server_close(&server);
    server_open(&server, binary, (const char *const[]){"MODEL_QSA=0", NULL});
    server_close(&server);
    assert(!unsetenv("MODEL_QSA"));
    char *output = read_text(calls, NULL);
    assert(!strcmp(output, "10"));
    assert(!unlink(binary) && !unlink(calls));
    free(output), free(calls), free(binary);
}

static void check_payload_digest(const char *directory)
{
    char *payload = path_join(directory, "payload"), *replacement = path_join(directory, "replacement");
    char original[65], actual[65], expected[65];
    struct file_hash *previous = NULL;
    put(payload, "payload one");
    sha256_file(payload, expected);
    assert(!sha256_file_cached(payload, actual, previous));
    assert(!sha256_file_reuse(payload, original, &previous) && !strcmp(original, expected));
    assert(sha256_file_cached(payload, actual, previous) && !strcmp(actual, original));
    assert(sha256_file_reuse(payload, actual, &previous) && !strcmp(actual, original));

    put(replacement, "payload two");
    assert(rename(replacement, payload) == 0);
    assert(!sha256_file_cached(payload, actual, previous));
    sha256_file(payload, expected);
    assert(!sha256_file_reuse(payload, actual, &previous) && !strcmp(actual, expected) && strcmp(actual, original));

    int fd = open(payload, O_RDWR);
    struct stat status;
    assert(fd >= 0 && fstat(fd, &status) == 0);
    const struct timespec timestamp[] = {status.st_atimespec, status.st_mtimespec};
    assert(pwrite(fd, "new", 3, 8) == 3 && futimens(fd, timestamp) == 0 && close(fd) == 0);
    assert(!sha256_file_cached(payload, actual, previous));
    sha256_file(payload, expected);
    assert(!sha256_file_reuse(payload, actual, &previous) && !strcmp(actual, expected));
    assert(sha256_file_reuse(payload, actual, &previous) && !strcmp(actual, expected));

    file_hash_free(previous);
    assert(unlink(payload) == 0);
    free(replacement), free(payload);
}

static void check_protocol(const char *directory)
{
    check_kv_fidelity();
    check_shared_memory(directory);
    check_sme_allowance(directory);
    // The first group fails quality, and the next is a strong winner. Mask 7 needs no score.
    check_sme_deferred(directory, (const struct sme_fixture[]){
        {15, 1000, 1022, true}, {14, 950, 511, true}, {13, 990, 1022, true}, {11, 960, 511, true},
        {7, 1020, 511, false}, {8, 900, 1533, true}, {10, 930, 1022, true},
    }, 7, 10, 1);
    // Neither speed boundary is inclusive. A time ratio of 1 can still win on NLL in original candidate order.
    check_sme_deferred(directory, (const struct sme_fixture[]){
        {15, 1000, 1022, true}, {14, 1000, 1010, true}, {13, 1029, 1000, true}, {11, 1030, 995, false},
        {7, 970, 1022, true},
    }, 5, 14, 0);
    // No alternative qualifies for quality scoring; an eager baseline would run in vain.
    check_sme_deferred(directory, (const struct sme_fixture[]){
        {15, 1000, 1022, true}, {14, 1100, 1010, false}, {13, 1100, 1000, false},
        {11, 1100, 995, false}, {7, 1100, 1022, false},
    }, 5, 15, 1);
    check_payload_digest(directory);
    check_qsa_server(directory);
    char *source = path_join(directory, "runtime");
    assert(mkdir(source, 0700) == 0);
    char *native = path_join(source, "native.c"), *schedule = path_join(directory, "schedule.h");
    char *weights = path_join(directory, "weights.bin"), *experts = path_join(directory, "weights.bin.experts");
    char *cache = path_join(directory, "tune.json");
    put(native, "// source one\n");
    put(schedule, "#define MODEL_KV 128\n");
    put(weights, "weights one");
    put(experts, "experts one");

    char runtime_id[65], key[65], other[65];
    assert(runtime_id_at(source, runtime_id));
    struct file_hash *payload_hash = NULL, *experts_hash = NULL;
    struct tune_inputs inputs = {.schedule = schedule, .weights = weights, .runtime_id = runtime_id};
    const struct target target = {.name = "test", .cpu = "apple-m4", .sme2 = true, .p_cores = 4, .e_cores = 6};
    uint32_t ids[QUALITY_TOKENS] = {0};
    struct panels panels = {.mask = 1, .ids = {ids}, .count = {QUALITY_TOKENS}};
    const unsigned formats = 1 | (1 << 5);
    struct tuning base, stored, loaded;
    const char *cap = getenv("MODELC_THREADS");
    char *original_cap = cap ? checked_strdup(cap) : NULL;
    assert(setenv("MODELC_THREADS", "4", 1) == 0);
    tuning_defaults(&base, true);
    base.threads = 2;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, key));
    assert(!setenv("MODEL_QSA", "0", 1));
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && !strcmp(key, other));
    assert(!setenv("MODEL_QSA", "1", 1));
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    assert(!setenv("MODEL_QSA", "2", 1));
    assert(!sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other));
    assert(!unsetenv("MODEL_QSA"));
    inputs.payload_hash = &payload_hash;
    inputs.experts_hash = &experts_hash;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && !strcmp(key, other));
    char expert_expected[65];
    sha256_file(experts, expert_expected);
    assert(sha256_file_cached(experts, other, experts_hash) && !strcmp(expert_expected, other));
    assert(!read_sweep_cache(cache, key, formats, NULL, &base, NULL));
    base.native_memory = 1u << 28;
    char paired[65];
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, paired) && strcmp(key, paired));
    base.serial_abba = true;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(paired, other));
    base.native_memory = 0, base.serial_abba = false;

    const char *hybrid = getenv("MODELC_METAL_HYBRID");
    char *original_hybrid = hybrid ? checked_strdup(hybrid) : NULL;
    setenv("MODELC_METAL_HYBRID", hybrid && !strcmp(hybrid, "1") ? "0" : "1", 1);
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    if (original_hybrid) setenv("MODELC_METAL_HYBRID", original_hybrid, 1);
    else unsetenv("MODELC_METAL_HYBRID");
    free(original_hybrid);

    stored = base, loaded = base;
    stored.threads = 6, stored.sme_units = 1;
    stored.knobs[KNOB_UNIT] = 8192, stored.knobs[KNOB_SPIN] = 50;
    stored.knobs[KNOB_KV] = 5, stored.knobs[KNOB_SME_WIDE] = 3072, stored.knobs[KNOB_SME_INT16] = 11;
    write_sweep_cache(cache, key, &stored, NULL);
    assert(read_sweep_cache(cache, key, formats, NULL, &loaded, NULL));
    assert(!memcmp(stored.knobs, loaded.knobs, sizeof(stored.knobs)));
    assert(loaded.threads == 6 && loaded.sme_units == 1);
    assert(!read_sweep_cache(cache, key, 1, NULL, &loaded, NULL));

    // The override is harmless for CPU builds. For Metal builds only the embedded library's content matters.
    char source_id[65], override_id[65], metal_key[65];
    const char *metal = getenv("MODELC_METAL");
    char *original_metal = metal ? checked_strdup(metal) : NULL;
    assert(tuning_runtime_id(source_id) && setenv("MODELC_METAL", "/fixture/metal", 1) == 0);
    assert(tuning_runtime_id(override_id) && !strcmp(source_id, override_id));
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && !strcmp(key, other));
    char *library = path_join(directory, "first.metallib"), *sibling = path_join(directory, "second.metallib");
    put(library, "compiled shader one");
    put(sibling, "compiled shader one");
    inputs.metallib = library;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, metal_key) && strcmp(key, metal_key));
    assert(!read_sweep_cache(cache, metal_key, formats, NULL, &loaded, NULL));
    write_sweep_cache(cache, metal_key, &stored, NULL);
    inputs.metallib = sibling;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && !strcmp(metal_key, other));
    assert(read_sweep_cache(cache, other, formats, NULL, &loaded, NULL));
    put(sibling, "compiled shader two");
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(metal_key, other));
    assert(!read_sweep_cache(cache, other, formats, NULL, &loaded, NULL));
    put(sibling, "");
    assert(!sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other));
    assert(unlink(sibling) == 0 && !sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other));
    assert(unlink(library) == 0);
    inputs.metallib = NULL;
    if (original_metal) assert(setenv("MODELC_METAL", original_metal, 1) == 0);
    else assert(unsetenv("MODELC_METAL") == 0);
    free(original_metal), free(library), free(sibling);
    write_sweep_cache(cache, key, &stored, NULL);

    // Same-size changes within the linked inputs cannot reuse the previous choices.
    put(weights, "weights two");
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    assert(!read_sweep_cache(cache, other, formats, NULL, &loaded, NULL));
    put(weights, "weights one");
    put(experts, "experts two");
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    put(experts, "experts one");
    put(schedule, "#define MODEL_KV 256\n");
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    put(schedule, "#define MODEL_KV 128\n");
    ids[QUALITY_TOKENS - 1] = 1;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    ids[QUALITY_TOKENS - 1] = 0;
    put(native, "// source two\n");
    assert(runtime_id_at(source, runtime_id));
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    put(native, "// source one\n");
    assert(runtime_id_at(source, runtime_id));

    // Score children receive the measured thread count. Other inherited overrides may change their results.
    assert(setenv("MODEL_THREADS", "4", 1) == 0);
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && !strcmp(key, other));
    assert(setenv("MODEL_KV", "4", 1) == 0);
    assert(!sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other));
    assert(unsetenv("MODEL_KV") == 0 && unsetenv("MODEL_THREADS") == 0);
    assert(setenv("MODELC_THREADS", "3", 1) == 0);
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    assert(setenv("MODELC_THREADS", "4", 1) == 0);
    base.knobs[KNOB_SPIN] = 50;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));
    base.knobs[KNOB_SPIN] = KNOBS[KNOB_SPIN].fallback;
    base.expert_budget = 256 << 20;
    assert(sweep_cache_id(&inputs, &target, &panels, &base, formats, true, other) && strcmp(key, other));

    put(cache, "{\"key\":");
    assert(!read_sweep_cache(cache, key, formats, NULL, &loaded, NULL));
    stored.knobs[KNOB_SME_INT16] = 16;
    write_sweep_cache(cache, key, &stored, NULL);
    assert(!read_sweep_cache(cache, key, formats, NULL, &loaded, NULL) && loaded.knobs[KNOB_SME_INT16] == 11);
    stored.knobs[KNOB_SME_INT16] = 11, stored.knobs[KNOB_UNIT] = 65536;
    write_sweep_cache(cache, key, &stored, NULL);
    assert(!read_sweep_cache(cache, key, formats, NULL, &loaded, NULL) && loaded.knobs[KNOB_UNIT] == 8192);
    stored.knobs[KNOB_UNIT] = 8192;

    // A cached result can preserve the kernel choices while the expert comparison is pending.
    const struct expert_grid expert = expert_candidates(2ULL << 30, (double)(10ULL << 30), 4 << 20, 3072, 8);
    assert(expert.slots[0] == 512 && expert.slots[1] == 256 && expert.slots[2] == 128);
    assert(expert.prefetch[0] == 8 && expert.prefetch[1] == 0);
    assert(!expert_candidates(2ULL << 30, (double)(1ULL << 30), 4 << 20, 3072, 8).slots[0]);
    stored.knobs[KNOB_SME_INT16] = 11;
    write_sweep_cache(cache, key, &stored, NULL);
    assert(read_sweep_cache(cache, key, formats, &expert, &loaded, NULL) && !loaded.expert_tuned);
    stored.expert_tuned = true;
    stored.knobs[KNOB_EXPERT_PREFETCH] = 4, stored.knobs[KNOB_EXPERT_SLOTS] = 256;
    write_sweep_cache(cache, key, &stored, NULL);
    assert(!read_sweep_cache(cache, key, formats, &expert, &loaded, NULL));  // no sweep measures a depth between
    stored.knobs[KNOB_EXPERT_PREFETCH] = 8;
    write_sweep_cache(cache, key, &stored, NULL);
    assert(read_sweep_cache(cache, key, formats, &expert, &loaded, NULL) && loaded.expert_tuned);
    assert(!memcmp(stored.knobs, loaded.knobs, sizeof(stored.knobs)));
    assert(!read_sweep_cache(cache, key, formats, NULL, &loaded, NULL));
    loaded.expert_budget = 2ULL << 30, loaded.measured = true;
    char *defines = NULL;
    size_t size = 0;
    FILE *text = open_memstream(&defines, &size);
    assert(text);
    tuning_defines(text, &loaded);
    assert(fclose(text) == 0);
    assert(strstr(defines, "#define TUNE_EXPERT_PREFETCH 8\n") && strstr(defines, "#define TUNE_EXPERT_SLOTS 256\n"));
    assert(strstr(defines, "#define TUNE_EXPERT_BUDGET 2147483648ULL\n"));
    assert(strstr(defines, "#define TUNE_EXPERT_BUDGET_LIMIT 2415919104ULL\n"));
    free(defines);
    struct environment env;
    const char *const *settings = environment(&env, &loaded, NULL);
    bool dense_prefetch = false, adaptive = false, explicit_depth = false, expert_slots = false, sme_wide = false, sme_mask = false;
    for (size_t i = 0; settings[i]; ++i) {
        dense_prefetch |= !strcmp(settings[i], "MODEL_PREFETCH_KB=4096");
        adaptive |= !strcmp(settings[i], "MODEL_ADAPTIVE_PLAN=1");
        explicit_depth |= !strncmp(settings[i], "MODEL_PREFETCH=", 15);
        expert_slots |= !strcmp(settings[i], "MODEL_SLOTS=256");
        sme_wide |= !strcmp(settings[i], "MODEL_SME_WIDE=3072");
        sme_mask |= !strcmp(settings[i], "MODEL_SME_INT16=11");
    }
    assert(dense_prefetch && adaptive && !explicit_depth && expert_slots && sme_wide && sme_mask);
    // Read-ahead off: explicit, both as the choice and as a candidate against the full depth.
    struct tuning off = loaded;
    off.knobs[KNOB_EXPERT_PREFETCH] = 0;
    char none[48];
    knob_setting(none, KNOB_EXPERT_PREFETCH, 0);
    struct environment choice, candidate;
    const char *const *const without[] = {environment(&choice, &off, NULL),
                                          environment(&candidate, &loaded, (const char *const[]){none, NULL})};
    for (size_t c = 0; c < 2; ++c) {
        explicit_depth = false;
        for (size_t i = 0; without[c][i]; ++i) explicit_depth |= !strcmp(without[c][i], "MODEL_PREFETCH=0");
        assert(explicit_depth);
    }
    loaded.sweeps_cached = true;
    char *report_text = NULL;
    text = open_memstream(&report_text, &size);
    assert(text);
    tuning_json(text, &loaded);
    assert(fclose(text) == 0);
    const char *error = NULL;
    struct json *record = json_parse(report_text, &error);
    assert(record && json_bool(record, "pool_sweeps_cached", false));
    assert(json_bool(json_get(record, "decode"), "cached", false));
    json_free(record), free(report_text);

    struct tune_cache complete = {.complete = path_join(directory, "complete.bin")};
    memcpy(complete.id, key, sizeof(complete.id));
    loaded.seconds = 12.5, loaded.verify_cost[1] = 1.337, loaded.verify_cost_long[4] = 2.612;
    loaded.sme_tokens = 48, loaded.gpu_tokens = 128;
    write_complete_tune(&complete, false, &loaded);
    struct tuning restored = {0};
    assert(!read_complete_tune(&complete, true, true, &restored, NULL));
    assert(!read_complete_tune(&complete, false, false, &restored, NULL));
    assert(read_complete_tune(&complete, false, true, &restored, NULL));
    assert(restored.complete_cached && restored.cached_seconds == 12.5);
    char *cold_defines = NULL, *warm_defines = NULL;
    size_t cold_size = 0, warm_size = 0;
    FILE *cold = open_memstream(&cold_defines, &cold_size), *warm = open_memstream(&warm_defines, &warm_size);
    assert(cold && warm);
    tuning_defines(cold, &loaded), tuning_defines(warm, &restored);
    assert(fclose(cold) == 0 && fclose(warm) == 0);
    assert(cold_size == warm_size && !memcmp(cold_defines, warm_defines, cold_size));
    free(cold_defines), free(warm_defines);
    struct tune_cache rejected = {.sweeps = checked_strdup(cache), .complete = checked_strdup(complete.complete),
                                  .sweep_fd = -1, .complete_fd = -1};
    memcpy(rejected.id, key, sizeof(rejected.id));
    assert(read_complete_tune(&rejected, false, true, &restored, &rejected.complete_fd));
    assert(read_sweep_cache(cache, key, formats, &expert, &restored, &rejected.sweep_fd));
    // Both names now point to a concurrent accepted writer's new inodes.
    write_complete_tune(&complete, false, &loaded);
    write_sweep_cache(cache, key, &stored, NULL);
    tuning_finish_cache(&rejected, &restored, false, NULL);
    assert(read_complete_tune(&complete, false, true, &restored, NULL));
    assert(read_sweep_cache(cache, key, formats, &expert, &restored, NULL));
    const int fd = open(complete.complete, O_RDWR);
    const off_t offset = offsetof(struct complete_tune, payload) + offsetof(struct tuning, verify_cost);
    unsigned char byte;
    assert(fd >= 0 && pread(fd, &byte, 1, offset) == 1);
    byte ^= 1;
    assert(pwrite(fd, &byte, 1, offset) == 1 && close(fd) == 0);
    assert(!read_complete_tune(&complete, false, true, &restored, NULL));
    put(complete.complete, "truncated");
    assert(!read_complete_tune(&complete, false, true, &restored, NULL));
    write_complete_tune(&complete, false, &loaded);
    rejected = (struct tune_cache){.sweeps = checked_strdup(cache), .complete = checked_strdup(complete.complete),
                                   .sweep_fd = -1, .complete_fd = -1};
    memcpy(rejected.id, key, sizeof(rejected.id));
    assert(read_complete_tune(&rejected, false, true, &restored, &rejected.complete_fd));
    assert(read_sweep_cache(cache, key, formats, &expert, &restored, &rejected.sweep_fd));
    tuning_finish_cache(&rejected, &restored, false, NULL);
    assert(!read_complete_tune(&complete, false, true, &restored, NULL));
    assert(!read_sweep_cache(cache, key, formats, &expert, &restored, NULL));
    assert(unlink(complete.complete) == 0);
    free(complete.complete);

    if (original_cap) assert(setenv("MODELC_THREADS", original_cap, 1) == 0);
    else assert(unsetenv("MODELC_THREADS") == 0);
    free(original_cap);
    file_hash_free(payload_hash), file_hash_free(experts_hash);

    assert(unlink(cache) == 0 && unlink(native) == 0 && rmdir(source) == 0);
    assert(unlink(schedule) == 0 && unlink(weights) == 0 && unlink(experts) == 0);
    free(cache), free(native), free(source), free(schedule), free(weights), free(experts);
    puts("tune cache: cold miss, intact hit, input invalidation and corrupt entry rejection");
}

// Optional live check. The two sides of an A/B run get two pool threads each and no second SME unit.
static void check_linked_sweeps(const char *directory, const char *lowered, const char *prelinked)
{
    char *original = path_join(lowered, "schedule.h"), *weights = path_join(lowered, "weights.bin");
    char *schedule = path_join(directory, "schedule.h"), *forward = path_join(directory, "forward.h");
    char *binary = prelinked ? checked_strdup(prelinked) : path_join(directory, "model"), *work = path_join(directory, "rows");
    struct stat status;
    assert(stat(weights, &status) == 0 && status.st_size < (16 << 20));
    char *expert_file = path_join(lowered, "weights.bin.experts");
    assert(stat(expert_file, &status) || status.st_size < (16 << 20));
    free(expert_file);
    char *text = read_text(original, NULL);
    const unsigned vocab = schedule_value(text, "MODEL_VOCAB");
    assert(vocab && schedule_value(text, "MODEL_CONTEXT") >= LONG_CONTEXT + 17);
    assert(!strstr(text, "#define TUNE_SME_TOKENS "));
    put(schedule, text);
    free(text);
    free(original);
    original = path_join(lowered, "forward.h");
    if (file_exists(original)) {
        text = read_text(original, NULL);
        put(forward, text);
        free(text);
    }
    free(original);
    int sme2 = 0;
    size_t bytes = sizeof(sme2);
    assert(sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &bytes, NULL, 0) == 0 && sme2);

    size_t count;
    uint32_t ids[QUALITY_TOKENS];
    assert(scanf("%zu", &count) == 1 && count >= QUALITY_TOKENS);
    for (size_t i = 0; i < QUALITY_TOKENS; ++i) assert(scanf("%u", ids + i) == 1 && ids[i] < vocab);
    struct panels panels = {.mask = 1, .ids = {ids}, .count = {QUALITY_TOKENS}};
    const struct target target = {.name = "two-server test", .cpu = "native", .sme2 = true};
    char runtime_id[65], cache_id[65];
    assert(tuning_runtime_id(runtime_id));
    const struct tune_inputs inputs = {.schedule = schedule, .weights = weights, .runtime_id = runtime_id};
    struct tuning result[2];
    double elapsed[2];
    if (!prelinked) {
        struct runtime runtime;
        runtime_build(&runtime, schedule, target.cpu);
        runtime_link(&runtime, schedule, weights, binary);
        runtime_free(&runtime);
    }
    struct stat linked;
    assert(stat(binary, &linked) == 0 && linked.st_size < (16 << 20));
    for (int i = 0; i < 2; ++i) {
        unsigned formats;
        double expert_bytes;
        bool gpu = binary_info(binary, &formats, &expert_bytes);
        assert(expert_bytes < (16 << 20));
        tuning_defaults(result + i, true);
        result[i].threads = thread_cap() < 2 ? (unsigned)thread_cap() : 2, result[i].sme_units = 1;
        const double start = seconds();
        struct tune_cache cache = open_tune_cache(&inputs, &target, &panels, result + i, formats, expert_bytes > 0, directory);
        assert(cache.sweeps);
        if (!i) memcpy(cache_id, cache.id, sizeof(cache_id));
        assert(tune_kernel_sweeps(binary, &target, &panels, &inputs, result + i, formats, NULL, false, &gpu, work, &cache));
        assert(stat(binary, &status) == 0 && linked.st_ino == status.st_ino &&
               linked.st_mtimespec.tv_sec == status.st_mtimespec.tv_sec && linked.st_mtimespec.tv_nsec == status.st_mtimespec.tv_nsec);
        elapsed[i] = seconds() - start;
        tuning_finish_cache(&cache, result + i, true, runtime_id);
    }
    assert(!result[0].sweeps_cached && result[1].sweeps_cached);
    assert(!memcmp(result[0].knobs, result[1].knobs, sizeof(result[0].knobs)));
    printf("tune cache: native cold %.2f s, warm %.2f s\n", elapsed[0], elapsed[1]);
    char name[sizeof("tune-.json") + 64];
    snprintf(name, sizeof(name), "tune-%s.json", cache_id);
    char *cache = path_join(directory, name), *side = path_join(directory, "model.experts");
    if (!prelinked) assert(unlink(binary) == 0);
    assert(unlink(cache) == 0 && unlink(schedule) == 0);
    if (file_exists(side)) assert(unlink(side) == 0);
    if (file_exists(forward)) assert(unlink(forward) == 0);
    free(cache), free(side), free(work), free(binary), free(weights), free(schedule), free(forward);
}

int main(int argc, char **argv)
{
    assert(argc == 1 || ((argc == 3 || argc == 4) && !strcmp(argv[1], "--lowered")));
    clean_environment();
    const char *base = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    char *directory = path_join(base, "modelc-tune-test.XXXXXX");
    assert(mkdtemp(directory));
    if (argc == 1) check_protocol(directory);
    else check_linked_sweeps(directory, argv[2], argc == 4 ? argv[3] : NULL);
    assert(rmdir(directory) == 0);
    free(directory);
}
