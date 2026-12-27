// Exercise the gate's row selection and quality fallback with a score-compatible test executable.
#include <assert.h>
#include <dirent.h>
#include <mach-o/loader.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/common/json.h"
#include "../src/compile.h"
#include "../src/eval/eval.h"
#include "../src/frontend/corpus.h"
#include "../src/frontend/safetensors.h"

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

static void check_teacher(struct gate_teacher teacher, const char *source, size_t rows)
{
    assert(!strcmp(teacher.source, source) && teacher.rows_scored_per_language == rows);
}

static void test_search_cohort(void)
{
    enum { V = 4096, N = PANELS * PANEL_ROWS * PANEL_LENGTH };
    struct panels p = {.mask = (1u << 0) | (1u << 3)};
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(p.mask >> lang & 1)) continue;
        p.count[lang] = N + 1; // the last corpus token is outside every search row
        p.ids[lang] = checked_malloc(p.count[lang] * sizeof(uint32_t));
        for (size_t i = 0; i < p.count[lang]; ++i) p.ids[lang][i] = (17 * i + 19 * (i / PANEL_LENGTH) + 257 * lang) % V;
    }

    struct search_cohort full, test;
    search_cohort_hash(&p, V, &full);
    // Independent SHA-256 over the versioned little-endian fixture bytes.
    assert(!strcmp(full.ids, "2f9833bcfb7a1cccc0ecaa1671d2fed1cb9acde71640f7c0ea8a645e65e67fc7"));
    assert(!strcmp(full.readout_mask, "69df84528c0965ab834925de8dbf298946af5a2aec80ce6ed74f36d48f7c7f63"));
    bool keep[V + 1];
    for (unsigned id = 0; id < V; ++id) keep[id] = true;
    keep[V] = false;
    p.keep = keep;
    ++p.ids[0][N];
    search_cohort_hash(&p, V, &test);
    assert(!strcmp(full.ids, test.ids) && !strcmp(full.readout_mask, test.readout_mask));
    search_cohort_hash(&p, V + 1, &test);
    assert(!strcmp(full.ids, test.ids) && strcmp(full.readout_mask, test.readout_mask));

    keep[17] = false;
    search_cohort_hash(&p, V, &test);
    assert(!strcmp(full.ids, test.ids));
    assert(!strcmp(test.readout_mask, "84375bfe78bb13122d4dea95e8db428779b157f2316e13d609568ffe27c3b316"));
    keep[17] = true, keep[18] = false;
    search_cohort_hash(&p, V, &test);
    assert(!strcmp(full.ids, test.ids));
    assert(!strcmp(test.readout_mask, "9e92db4c4b31bb4bccc15597f7707ee94508da7c3bb7142fcecb24f004142407"));

    const uint32_t first = p.ids[0][0];
    p.ids[0][0] = p.ids[0][1], p.ids[0][1] = first;
    search_cohort_hash(&p, V, &test);
    assert(strcmp(full.ids, test.ids));
    assert(!strcmp(test.readout_mask, "9e92db4c4b31bb4bccc15597f7707ee94508da7c3bb7142fcecb24f004142407"));
    panels_close(&p);
}

static void test_search_only_panels(void)
{
    char directory[] = "build/search-panels.XXXXXX";
    assert(mkdtemp(directory));
    char *tokenizer = path_join(directory, "tokenizer.json");
    FILE *f = fopen(tokenizer, "w");
    assert(f);
    fputs("{\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
          "{\"type\":\"Split\",\"behavior\":\"Isolated\",\"pattern\":{\"Regex\":"
          "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}|"
          " ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}},"
          "{\"type\":\"ByteLevel\",\"use_regex\":false}]},"
          "\"model\":{\"type\":\"BPE\",\"vocab\":{\"0\":0,\"1\":1},\"merges\":[]}}", f);
    assert(!fclose(f));
    char *test = path_join(directory, "it-test.conllu"), *train = path_join(directory, "it-train.conllu");
    f = fopen(test, "w");
    assert(f && fputs("# text = ", f) >= 0);
    for (unsigned i = 0; i < PANELS * PANEL_ROWS * PANEL_LENGTH; ++i) assert(fputc('0', f) != EOF);
    assert(!fclose(f) && !file_exists(train));

    struct panels search, full;
    struct search_cohort a, b;
    panels_open_search(&search, directory, directory, 1 << 1);
    assert(search.ids[1] && !search.gate[1]);
    search_cohort_hash(&search, 2, &a);

    f = fopen(train, "w");
    assert(f && fputs("# text = ", f) >= 0);
    for (unsigned i = 0; i < GATE_ROWS * PANEL_LENGTH; ++i) assert(fputc('1', f) != EOF);
    assert(!fclose(f));
    panels_open(&full, directory, directory, 1 << 1);
    assert(full.gate[1] && full.gate[1][0] == 1);
    search_cohort_hash(&full, 2, &b);
    assert(!strcmp(a.ids, b.ids) && !strcmp(a.readout_mask, b.readout_mask));
    panels_close(&full);
    panels_close(&search);
    assert(!unlink(train) && !unlink(test) && !unlink(tokenizer) && !rmdir(directory));
    free(train), free(test), free(tokenizer);
}

static void codec_tokenizer_file(const char *path, unsigned id)
{
    FILE *f = fopen(path, "w");
    assert(f && fprintf(f, "{\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
          "{\"type\":\"Split\",\"behavior\":\"Isolated\",\"pattern\":{\"Regex\":"
          "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}|"
          " ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}},"
          "{\"type\":\"ByteLevel\",\"use_regex\":false}]},"
          "\"model\":{\"type\":\"BPE\",\"vocab\":{\"0\":%u,\"<\":%u,\"S\":%u,\">\":%u},\"merges\":[]},"
          "\"added_tokens\":[{\"id\":%u,\"content\":\"<S>\"}]}",
          id, id + 1, id + 2, id + 3, id + 4) > 0 && !fclose(f));
}

static void test_checkpoint_codec(void)
{
    char directory[] = "build/codec.XXXXXX";
    assert(mkdtemp(directory));
    char *root_json = path_join(directory, "tokenizer.json"), *source_dir = path_join(directory, "source");
    char *declaration = path_join(directory, "tokenizer-source.json"), *selected = path_join(source_dir, "tokenizer.json");
    assert(!mkdir(source_dir, 0700));
    codec_tokenizer_file(root_json, 0), codec_tokenizer_file(selected, 8);
    char *corpora[] = {path_join(directory, "wiki-valid.txt"), path_join(directory, "it-dev.conllu"),
                      path_join(directory, "it-test.conllu"), path_join(directory, "it-train.conllu")};
    for (unsigned i = 0; i < 4; ++i) {
        FILE *f = fopen(corpora[i], "w");
        assert(f && (!i || fputs("# text = ", f) >= 0));
        for (unsigned j = 0; j < 16384; ++j) assert(fputs("<S>0", f) >= 0);
        assert(!fclose(f));
    }

    struct model model = {.directory = directory, .vocab = 32, .width = 8};
    assert(!tokenizer_source_load(directory));
    struct tokenizer *legacy = tokenizer_open_model(&model);
    size_t count;
    uint32_t *ids = corpus_tokens(legacy, directory, "en", "valid", &count);
    assert(count == 16384 * 2 && ids[0] == 4 && ids[1] == 0);
    free(ids), tokenizer_close(legacy);

    FILE *f = fopen(declaration, "w");
    assert(f && fputs("{\"version\":1,\"directory\":\"source\",\"corpus\":\"ordinary\"}", f) >= 0 && !fclose(f));
    model.tokenizer_source = tokenizer_source_load(directory);
    assert(model.tokenizer_source && model.tokenizer_source->profile.ordinary_corpus);
    char original[65];
    sha256_file(selected, original);
    // The fingerprint and data captured at open survive replacement of the selected tokenizer for subsequent jobs.
    codec_tokenizer_file(selected, 16);
    struct tokenizer_source *updated = tokenizer_source_load(directory);
    assert(strcmp(model.tokenizer_source->profile.fingerprint, updated->profile.fingerprint));
    tokenizer_source_free(updated);

    struct rows calibration = calibration_rows(&model, directory, NULL, NULL);
    assert(calibration.count == 16 && calibration.ids[0] == 9 && calibration.ids[1] == 10);
    free((void *)calibration.ids);
    struct panels p;
    panels_open_model(&p, &model, directory, 1 << 1, true);
    const uint32_t expected[] = {9, 10, 11, 8};
    assert(!memcmp(p.ids[1], expected, sizeof(expected)) && !memcmp(p.gate[1], expected, sizeof(expected)));
    panels_close(&p);

    char *artifact = path_join(directory, "bin"), *copy = path_join(directory, "bin.tokenizer.json");
    const char *const configs[] = {"config.json", "generation_config.json"};
    for (unsigned i = 0; i < 2; ++i) {
        char *path = path_join(directory, configs[i]);
        f = fopen(path, "w");
        assert(f && fprintf(f, "{\"eos_token_id\":%u}", i) > 0 && !fclose(f));
        free(path);
    }
    char *report_path = path_join(directory, "report.json");
    FILE *report = fopen(report_path, "w+");
    assert(report);
    assert(fputs("{\"tokenizer\":", report) >= 0);
    tokenizer_profile_json(report, &model.tokenizer_source->profile);
    model_metadata_artifacts(report, &model, artifact);
    assert(fputs("}", report) >= 0);
    rewind(report);
    char text[1024] = {0}, sha[65];
    assert(fread(text, 1, sizeof(text) - 1, report) && !fclose(report));
    struct json *record = json_parse(text, NULL);
    assert(record && !strcmp(json_string(record, "tokenizer.json", ""), original));
    assert(!strcmp(json_string(json_get(record, "tokenizer"), "fingerprint_sha256", ""),
                   model.tokenizer_source->profile.fingerprint));
    sha256_file(copy, sha);
    assert(!strcmp(sha, original));
    for (unsigned i = 0; i < 2; ++i) {
        char name[64], source_sha[65];
        snprintf(name, sizeof(name), "bin.%s", configs[i]);
        char *saved = path_join(directory, name), *source = path_join(directory, configs[i]);
        sha256_file(source, source_sha);
        sha256_file(saved, sha);
        assert(!strcmp(sha, source_sha) && !strcmp(sha, json_string(record, configs[i], "")));
        assert(!unlink(saved) && !unlink(source));
        free(saved), free(source);
    }
    json_free(record);
    assert(!unlink(copy) && !unlink(report_path));
    free(artifact), free(copy), free(report_path);

    f = fopen(declaration, "w");
    assert(f && fputs("{\"version\":1,\"directory\":\"source\",\"corpus\":\"legacy\"}", f) >= 0 && !fclose(f));
    updated = tokenizer_source_load(directory);
    f = fopen(declaration, "w");
    assert(f && fputs("{\"version\":1,\"directory\":\"source\",\"corpus\":\"ordinary\"}", f) >= 0 && !fclose(f));
    struct tokenizer_source *ordinary = tokenizer_source_load(directory);
    assert(!strcmp(updated->assets[TOKENIZER_JSON].sha256, ordinary->assets[TOKENIZER_JSON].sha256) &&
           strcmp(updated->profile.fingerprint, ordinary->profile.fingerprint));
    tokenizer_source_free(updated), tokenizer_source_free(ordinary), tokenizer_source_free(model.tokenizer_source);

    for (unsigned i = 0; i < 4; ++i) { assert(!unlink(corpora[i])); free(corpora[i]); }
    assert(!unlink(root_json) && !unlink(selected) && !rmdir(source_dir) && !unlink(declaration) && !rmdir(directory));
    free(root_json), free(source_dir), free(declaration), free(selected);
    puts("test_gate: the explicit codec snapshot controls corpus IDs, calibration, panels and artifact provenance");
}

static void test_workload_cohorts(void)
{
    const uint32_t ids[] = {4, 0x11223344, 9, 1, 7, 9};
    uint8_t language[] = {0, 3};
    const struct rows calibration = {ids, 2, 3};
    struct panels p = {.mask = (1u << 0) | (1u << 3)};
    for (unsigned l = 0; l < LANGUAGES; ++l) {
        if (!(p.mask >> l & 1)) continue;
        p.gate[l] = checked_malloc((size_t)GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t));
        for (unsigned i = 0; i < GATE_ROWS * PANEL_LENGTH; ++i) p.gate[l][i] = l * 65536 + i;
    }

    struct workload_cohorts initial, changed;
    workload_cohort_hash(&p, calibration, language, &initial);
    // Independent SHA-256 over the versioned LE64 shape, LE32 IDs and the calibration labels.
    assert(!strcmp(initial.calibration, "b07ed76ad2cf9f01aa916ed83ef705a7f09e37cd3236462b72f236c69f44cf34"));
    assert(!strcmp(initial.gate, "55dfc1a0ccf68d7111128b2d2312d445fecee93bc3c61916f12fc2777fe9dc61"));
    workload_cohort_hash(&p, (struct rows){ids, 3, 2}, NULL, &changed);
    assert(strcmp(initial.calibration, changed.calibration) && !strcmp(initial.gate, changed.gate));
    language[0] = 3, language[1] = 0;
    workload_cohort_hash(&p, calibration, language, &changed);
    assert(strcmp(initial.calibration, changed.calibration) && !strcmp(initial.gate, changed.gate));
    language[0] = 0, language[1] = 3;
    p.gate[0][0] = 1, p.gate[0][1] = 0;
    workload_cohort_hash(&p, calibration, language, &changed);
    assert(!strcmp(initial.calibration, changed.calibration) && strcmp(initial.gate, changed.gate));
    uint32_t *gate = p.gate[3];
    p.gate[3] = NULL;
    workload_cohort_hash(&p, calibration, language, &changed);
    assert(!strcmp(initial.calibration, changed.calibration) && !changed.gate[0]);
    p.gate[3] = gate;
    panels_close(&p);
}

static void synthetic_gate(struct model *m, struct panels *p, float *embedding)
{
    m->experts = 1;  // 16 rows per teacher batch, with no weight layers needed for the fixture
    embedding[1] = 1;
    p->mask = (1u << 0) | (1u << 3);
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(p->mask >> lang & 1)) continue;
        p->gate[lang] = checked_malloc((size_t)GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t));
        for (size_t row = 0; row < GATE_ROWS; ++row)
            for (size_t t = 0; t < PANEL_LENGTH; ++t)
                p->gate[lang][row * PANEL_LENGTH + t] = (unsigned)(t < row + 22 * lang);
    }
}

static void check_teacher_bytes(FILE *file, const void *expected, size_t length)
{
    uint8_t bytes[4096];
    for (size_t at = 0; at < length; at += sizeof(bytes)) {
        const size_t count = length - at < sizeof(bytes) ? length - at : sizeof(bytes);
        assert(fread(bytes, 1, count, file) == count && !memcmp(bytes, (const uint8_t *)expected + at, count));
    }
}

static void check_pinned_shard_order(char (*hashes)[65], const char (*identity)[65])
{
    const char *error;
    struct json *index = json_parse("{\"weight_map\":{\"first\":\"z.safetensors\",\"second\":\"a.safetensors\","
                                    "\"last\":\"z.safetensors\"}}", &error);
    char manifest[512];
    snprintf(manifest, sizeof(manifest), "{\"a.safetensors\":{\"source_sha256\":\"%s\"},"
                                        "\"z.safetensors\":{\"source_sha256\":\"%s\"}}", identity[1], identity[0]);
    struct json *shards = json_parse(manifest, &error);
    assert(index && shards && read_pinned_shard_hashes(index, shards, hashes) == 2);
    assert(!memcmp(hashes, identity, 2 * sizeof(*identity)));
    json_free(shards), json_free(index);
}

static void test_gate_teacher_export(void)
{
    char directory[] = "build/gate-export.XXXXXX";
    assert(mkdtemp(directory));
    char *config = path_join(directory, "config.json"), *tokenizer = path_join(directory, "tokenizer.json");
    char *index = path_join(directory, "model.safetensors.index.json"), *path = path_join(directory, "teacher.bin");
    const char *files[] = {config, tokenizer, index};
    for (unsigned i = 0; i < 3; ++i) {
        FILE *file = fopen(files[i], "w");
        assert(file && fprintf(file, "{\"test\":%u}", i) > 0 && !fclose(file));
    }
    struct composition c = {.width = 1, .vocab = REFERENCE_TOP, .readout = REFERENCE_TOP};
    struct model m = {.directory = directory, .width = 1, .vocab = REFERENCE_TOP, .file_count = 2,
                      .norm_eps = 1e-5f, .composition = &c};
    float embedding[REFERENCE_TOP] = {1}, head[REFERENCE_TOP] = {0, 4}, norm = 1;
    struct reference r = {.model = &m, .embedding = embedding, .head = {head, REFERENCE_TOP, 1, false},
                          .final_norm = &norm, .mapped = true};
    char checkpoint[2][65];
    sha256_bytes((const uint8_t *)"shard-one", 9, checkpoint[0]);
    sha256_bytes((const uint8_t *)"shard-two", 9, checkpoint[1]);
    const char (*identity)[65] = (const char (*)[65])checkpoint;
    struct panels p = {0};
    synthetic_gate(&m, &p, embedding);
    struct gate *g = checked_malloc(sizeof(*g));
    check_teacher(gate_reference(g, &p, &r, identity, NULL), "scored", GATE_ROWS);
    char digest[65], actual[65];
    gate_teacher_export(path, g, &p, &r, identity, digest);
    sha256_file(path, actual);
    assert(!strcmp(digest, actual));
    char config_sha256[65], tokenizer_sha256[65], index_sha256[65], pinned[2][65];
    sha256_file(config, config_sha256), sha256_file(tokenizer, tokenizer_sha256), sha256_file(index, index_sha256);
    check_pinned_shard_order(pinned, identity);
    const struct gate_source_identity origin = {
        .files = 2, .checkpoint = (const char (*)[65])pinned, .config = config_sha256, .index = index_sha256,
        .tokenizer = tokenizer_sha256, .codec = ""
    };
    struct model layout = m;
    layout.directory = NULL, layout.file_count = 0;
    const struct reference staged = {.model = &layout, .mapped = true};
    char *staged_path = path_join(directory, "staged.bin");
    gate_teacher_export_source(staged_path, g, &p, &staged, &origin, actual);
    assert(!strcmp(digest, actual));
    sha256_file(staged_path, actual);
    assert(!strcmp(digest, actual) && !unlink(staged_path));
    free(staged_path);
    struct workload_cohorts cohorts;
    workload_cohort_hash(&p, (struct rows){0}, NULL, &cohorts);
    FILE *file = fopen(path, "rb");
    char manifest[4096];
    uint32_t length;
    assert(file && fread(&length, sizeof(length), 1, file) == 1 && length < sizeof(manifest) &&
           fread(manifest, 1, length, file) == length);
    manifest[length] = '\0';
    const char *error;
    struct json *record = json_parse(manifest, &error);
    assert(record && !strcmp(json_string(record, "format", ""), "c2si-gate-teacher-v1") &&
           !strcmp(json_string(record, "gate_ids_sha256", ""), cohorts.gate) &&
           json_number(record, "domain_mask", 0) == p.mask &&
           json_number(record, "prefill_rows", 0) == GATE_ROWS && json_number(record, "decode_rows", 0) == DECODE_ROWS &&
           json_number(record, "reference_batch_rows", 0) == reference_score_batch(&r, PANEL_LENGTH - 1));
    const struct json *shards = json_get(record, "checkpoint_sha256");
    assert(shards && shards->type == JSON_ARRAY && shards->count == 2 &&
           !strcmp(shards->items[0].string, checkpoint[0]) && !strcmp(shards->items[1].string, checkpoint[1]));
    json_free(record);
    for (int lang = 0; lang < LANGUAGES; ++lang) {
        if (!(p.mask >> lang & 1)) continue;
        check_teacher_bytes(file, p.gate[lang], (size_t)GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t));
        for (unsigned row = 0; row < GATE_ROWS; ++row)
            check_teacher_bytes(file, &g->nll[lang][row][GATE_REFERENCE], sizeof(double));
        check_teacher_bytes(file, g->tokens[lang], sizeof(g->tokens[lang]));
        check_teacher_bytes(file, g->top[lang], sizeof(g->top[lang]));
        check_teacher_bytes(file, g->logp[lang], sizeof(g->logp[lang]));
    }
    assert(fgetc(file) == EOF && !ferror(file) && !fclose(file));
    fflush(NULL);
    for (unsigned incomplete = 0; incomplete <= 1; ++incomplete) {
        const pid_t child = fork();
        assert(child >= 0);
        if (!child) {
            if (incomplete) g->tokens[0][GATE_ROWS - 1] = 0;
            gate_teacher_export(path, g, &p, &r, identity, actual);
            _exit(0);
        }
        int status;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
        sha256_file(path, actual);
        assert(!strcmp(actual, digest));
    }
    panels_close(&p);
    free(g);
    assert(!unlink(path) && !unlink(config) && !unlink(tokenizer) && !unlink(index) && !rmdir(directory));
    free(path), free(config), free(tokenizer), free(index);
}

static char *gate_path(DIR *dir, const char *directory, bool partial)
{
    rewinddir(dir);
    for (struct dirent *entry; (entry = readdir(dir));) {
        const bool prefix = !strncmp(entry->d_name, "gate-partial-", 13);
        if (!strncmp(entry->d_name, "gate-", 5) && prefix == partial)
            return path_join(directory, entry->d_name);
    }
    return NULL;
}

static void damage_checksum(const char *path)
{
    FILE *f = fopen(path, "r+b");
    assert(f && !fseek(f, -1, SEEK_END) && fputc('!', f) != EOF && !fclose(f));
}

static void checksum_still_damaged(const char *path)
{
    FILE *f = fopen(path, "rb");
    assert(f && !fseek(f, -1, SEEK_END) && fgetc(f) == '!' && !fclose(f));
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
    struct reference r = {.model = &m, .embedding = embedding, .head = {head, REFERENCE_TOP, 1, false}, .final_norm = &norm};
    char checkpoint[1][65] = {{0}};
    struct panels p = {.mask = 1, .ids = {calloc(PANEL_LENGTH, sizeof(uint32_t))}, .count = {PANEL_LENGTH}};
    assert(p.ids[0]);
    struct quality baseline = {0}, warm = {0}, recovered = {0};
    if (probe) {
        if (!strcmp(probe, "gate") || !strcmp(probe, "sample")) {
            struct gate *g = calloc(1, sizeof(*g));
            assert(g);
            synthetic_gate(&m, &p, embedding);
            if (!strcmp(probe, "sample")) gate_sample_reference(g, &p, &r, (const char (*)[65])checkpoint, directory);
            else gate_reference(g, &p, &r, (const char (*)[65])checkpoint, directory);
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
    struct gate *g = checked_malloc(sizeof(*g)), *expected = checked_malloc(sizeof(*expected));
    synthetic_gate(&m, &p, embedding);
    const char (*identity)[65] = (const char (*)[65])checkpoint;
    const size_t batch = reference_score_batch(&r, PANEL_LENGTH - 1);
    assert(batch == 16);
    check_teacher(gate_reference(expected, &p, &r, NULL, NULL), "scored", GATE_ROWS);
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "scored", batch);
    char *partial = gate_path(dir, directory, true);
    assert(partial && !gate_path(dir, directory, false));
    assert(g->tokens[0][0] == PANEL_LENGTH - 1 && g->tokens[0][1] == 0);
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "partial_cache", 0);
    const double teacher_nll = expected->nll[0][0][GATE_REFERENCE];
    head[1] = 0;  // a recomputation would change the score
    assert(!setenv("MODELC_REFERENCE_CACHE_FROM", pinned, 1));
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "partial_cache", 0);
    assert(g->nll[0][0][GATE_REFERENCE] == teacher_nll);
    assert(!unsetenv("MODELC_REFERENCE_CACHE_FROM"));
    head[1] = 4;
    check_cache_refusal(binary, directory, pinned, "gate", "full gate required");
    damage_checksum(partial);
    check_cache_refusal(binary, directory, pinned, "sample", "pinned gate record missing or invalid");
    checksum_still_damaged(partial);
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "scored", batch);

    char *aside = path_join(directory, "otherwise-valid");
    assert(!rename(partial, aside) && !symlink("otherwise-valid", partial));
    check_cache_refusal(binary, directory, pinned, "sample", "pinned gate record missing or invalid");
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "scored", batch);
    assert(!unlink(aside));
    free(aside);

    check_teacher(gate_reference(g, &p, &r, identity, directory), "partial_cache", GATE_ROWS - batch);
    assert(!memcmp(expected, g, offsetof(struct gate, decode_rows)));
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "full_cache", 0);
    char *full = gate_path(dir, directory, false);
    assert(full);
    damage_checksum(full);
    check_cache_refusal(binary, directory, pinned, "gate", "pinned gate record missing or invalid");
    assert(!setenv("MODELC_REFERENCE_CACHE_FROM", pinned, 1));
    check_teacher(gate_sample_reference(g, &p, &r, identity, directory), "partial_cache", 0);
    assert(!unsetenv("MODELC_REFERENCE_CACHE_FROM"));
    checksum_still_damaged(full);
    check_teacher(gate_reference(g, &p, &r, identity, directory), "partial_cache", GATE_ROWS - batch);
    assert(!memcmp(expected, g, offsetof(struct gate, decode_rows)));

    assert(!unlink(full) && !unlink(partial));
    free(full), free(partial), free(expected), free(g);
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
    gate_native(&baseline, &p, binary, work, GATE_PREFILL, false, 0);
    check_calls(calls, SERVED, GATE_ROWS, 0, false, false);
    gate_native(&grouped, &p, binary, work, GATE_PREFILL, true, 0);
    check_calls(calls, SERVED, GATE_ROWS, 0, true, false);
    assert(!memcmp(&grouped, &baseline, sizeof(grouped)));

    for (unsigned test = 0; test < 3; ++test) {
        if (test == 1) setenv("MODELC_TEST_MISMATCH", "401", 1);
        if (test == 2) unsetenv("MODELC_GATE_PARITY");
        const unsigned rows = test == 2 ? DECODE_ROWS : 2, extra = test == 1 ? DECODE_ROWS - rows : 0;
        gate_native(&baseline, &p, binary, work, GATE_DECODE, false, 0);
        check_calls(calls, SERVED, rows, extra, false, true);
        gate_native(&grouped, &p, binary, work, GATE_DECODE, true, 0);
        check_calls(calls, SERVED, rows, extra, true, true);
        assert(grouped.decode_rows == rows + extra && !memcmp(&grouped, &baseline, sizeof(grouped)));
    }
    assert(grouped.nll[4][1][GATE_DECODE] == 402 && grouped.nll[4][DECODE_ROWS - 1][GATE_DECODE] == 400 + DECODE_ROWS - 1);
    setenv("QWEN_SKIP", "0.1", 1);
    gate_native(&grouped, &p, binary, work, GATE_DECODE, true, 0);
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
    char cache[] = "build/teacher-gate.XXXXXX";
    assert(mkdtemp(cache));
    char (*hash)[65] = checked_malloc(model.file_count * sizeof(*hash));
    for (size_t i = 0; i < model.file_count; ++i) sha256_mapped(model.files[i], hash[i]);
    const char (*identity)[65] = (const char (*)[65])hash;
    struct gate *full = checked_malloc(sizeof(*full)), *sample = checked_malloc(sizeof(*sample));
    check_teacher(gate_reference(full, &p, &reference, NULL, NULL), "scored", GATE_ROWS);
    // A candidate may have a cropped readout. The held-out checkpoint teacher still scores its full vocabulary.
    bool *keep = calloc(model.composition->readout, sizeof(*keep));
    assert(keep);
    keep[0] = true;
    p.keep = keep;
    check_teacher(gate_sample_reference(sample, &p, &reference, identity, cache), "scored", 8);
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(MASK >> lang & 1)) continue;
        assert(full->nll[lang][0][GATE_REFERENCE] == sample->nll[lang][0][GATE_REFERENCE]);
        assert(full->tokens[lang][0] == sample->tokens[lang][0] && sample->tokens[lang][1] == 0);
        assert(!memcmp(full->top[lang][0], sample->top[lang][0], sizeof(sample->top[lang][0])));
        assert(!memcmp(full->logp[lang][0], sample->logp[lang][0], sizeof(sample->logp[lang][0])));
    }
    check_teacher(gate_sample_reference(sample, &p, &reference, identity, cache), "partial_cache", 0);
    check_teacher(gate_reference(sample, &p, &reference, identity, cache), "partial_cache", GATE_ROWS - 8);
    assert(!memcmp(full, sample, offsetof(struct gate, decode_rows)));
    check_teacher(gate_sample_reference(sample, &p, &reference, identity, cache), "full_cache", 0);
    DIR *dir = opendir(cache);
    assert(dir);
    char *complete = gate_path(dir, cache, false), *partial = gate_path(dir, cache, true);
    assert(complete && partial && !unlink(complete) && !unlink(partial) && !closedir(dir) && !rmdir(cache));
    free(complete), free(partial), free(sample), free(full), free(hash), free(keep);
    panels_close(&p);
    reference_close(&reference), model_close(&model);
    puts("test_gate: the tiny Inkling resumable teacher matches the uncached full teacher byte for byte");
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

static void test_gate_ids(void)
{
    char work[] = "build/gate-ids.XXXXXX";
    assert(mkdtemp(work));
    char *path = path_join(work, "en.ids");
    FILE *f = fopen(path, "w");
    assert(f);
    for (unsigned row = 0; row < GATE_ROWS; ++row) {
        fprintf(f, "%d", PANEL_LENGTH);
        for (unsigned column = 0; column < PANEL_LENGTH; ++column)
            fprintf(f, " %u", (row + column) % 17);
        fputc('\n', f);
    }
    assert(!fclose(f));
    struct panels panels;
    panels_open_gate_ids(&panels, work, 1, 17);
    struct workload_cohorts cohorts;
    workload_cohort_hash(&panels, (struct rows){0}, NULL, &cohorts);
    assert(panels.mask == 1 && strlen(cohorts.gate) == 64 && !panels.ids[0] && !panels.gate[1]);
    for (unsigned row = 0; row < GATE_ROWS; ++row)
        for (unsigned column = 0; column < PANEL_LENGTH; ++column)
            assert(panels.gate[0][row * PANEL_LENGTH + column] == (row + column) % 17);
    panels_close(&panels);

    // Check both an out-of-vocabulary ID and surplus lines using the otherwise valid file.
    for (unsigned extra = 0; extra < 2; ++extra) {
        if (extra) {
            f = fopen(path, "a");
            assert(f && fputs("512\n", f) >= 0 && !fclose(f));
        }
        pid_t child = fork();
        assert(child >= 0);
        if (!child) {
            panels_open_gate_ids(&panels, work, 1, extra ? 17 : 16);
            _exit(0);
        }
        int status;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
    }
    assert(!unlink(path) && !rmdir(work));
    free(path);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "score")) return fake_score();
    if (argc == 2 && !strcmp(argv[1], "checkpoint-codec")) {
        test_checkpoint_codec();
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "gate-ids")) {
        test_gate_ids();
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "gate-teacher")) {
        test_gate_teacher_export();
        puts("test_gate: exported IDs, NLLs and distributions match the full checkpoint gate byte for byte");
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "search-cohort")) {
        test_search_cohort();
        test_workload_cohorts();
        test_search_only_panels();
        puts("test_gate: search cohort fingerprints match the ordered IDs and effective readout mask");
        return 0;
    }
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
    test_search_cohort();
    test_workload_cohorts();
    test_search_only_panels();
    test_checkpoint_codec();
    test_gate_ids();
    test_gate_teacher_export();
    puts("test_gate: identical panel scores and ordered sidecars, with grouped processes for full, sample and fallback");
    return 0;
}
