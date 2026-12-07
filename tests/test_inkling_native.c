// The looped runtime (the general driver, src/lower/general.c, and runtime/tech) on the tiny random inkling2_loop checkpoint: quantized at 4 bits on
// synthetic rows (the tiny checkpoint has no tokenizer), lowered, linked, and scored on other synthetic rows against its
// C model (the reference reading the codes). The random checkpoint is chaotic (the vendor's FP4 expert inputs move its
// row by KL 0.09, argmax 7/23), so the int8 activations alone cost ~0.015 nat/token: the default binary is held to
// compile's bound (0.025), and a second one linked with RESIDUAL_INPUTS 63 (each activation int8 plus an int8 residual
// plane) to 0.002 on its median row, where a misplaced tap, window or pass would cost tenths. The decode path (one token at a
// time) must give the prefill's NLL bit for bit, greedy tokens must not depend on drafts, and expert budgets that force
// reads (1 byte, half the file) must give the resident run's scores and tokens bit for bit. Usage: test_inkling_native DIR
// MODELC_TEST_REFIT=1 MODELC_TEST_REFIT_TRACE=1: diagnose the fitted router on the same tiny rows without relaxing gates.
// The trace compares actual native choices with C choices on native inputs and on the C forward's own inputs.
// With BITS.json and OUT (a real checkpoint): calibrated on the corpora, the reference and the C model scored
// on ROWS rows of 128 predicted tokens per language (English test, Italian train, 1,000 tokens apart), then lowered into OUT (schedule.h, weights.bin and its expert file) with the rows in OUT/rows for the binary's
// `score`, which runs after `c2si link`: this process holds the codes file, as large as the build, until it exits.
// Usage: test_inkling_native MODEL BITS.json OUT
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/compile.h"
#include "../src/frontend/corpus.h"
#include "../src/emit/link.h"
#include "../src/lower/lower.h"
#include "../src/reference/inkling.h"

enum { CALIBRATION = 8, TESTS = 8, LENGTH = 48 };

static void synthetic(uint32_t *ids, size_t count, uint32_t seed, uint32_t vocab)
{
    for (size_t i = 0; i < count; ++i) seed = seed * 1664525u + 1013904223u, ids[i] = 2 + (seed >> 8) % (vocab - 2);
}

// The binary's per-row NLL sums (ROW lines) into rows; returns the SCORE line.
static char *score(const char *binary, const char *input, const char *prefill, const char *step, double *rows)
{
    setenv("MODEL_PREFILL", prefill, 1);
    if (step) setenv("MODEL_SCORE_STEP", step, 1);
    else unsetenv("MODEL_SCORE_STEP");
    char *output, *line;
    run_program((const char *const[]){binary, "score", NULL}, input, &output);
    line = output;
    for (int r = 0; r < TESTS; ++r) {
        line = strstr(line, "ROW ");
        assert(line);
        if (rows) rows[r] = strtod(line + 4, NULL);
        ++line;
    }
    line = strstr(output, "SCORE ");
    assert(line);
    return line;
}

static void check_score_groups(const char *binary, const char *input, const char *directory)
{
    const char *const args[] = {binary, "score", NULL};
    char *batch = path_join(directory, "score-groups"), *baseline, *grouped;
    char *rows = read_text(input, NULL);
    FILE *f = fopen(batch, "w");
    assert(f && fprintf(f, "%s%s", rows, rows) > 0 && !fclose(f));
    char setting[48];
    snprintf(setting, sizeof(setting), "MODELC_SCORE_GROUP_ROWS=%u", TESTS);
    run_program(args, input, &baseline);
    run_program((const char *const[]){"/usr/bin/env", setting, binary, "score", NULL}, batch, &grouped);
    size_t bytes = strlen(baseline);
    assert(strlen(grouped) == 2 * bytes && !memcmp(grouped, baseline, bytes) && !strcmp(grouped + bytes, baseline));
    assert(!remove(batch));
    free(grouped), free(baseline), free(rows), free(batch);
}

static void check_score_chunks(const char *binary, const char *directory, unsigned vocab)
{
    const unsigned counts[] = {65, 66, 73, 130};  // complete chunks, small cached-argmax tails, and more than two chunks
    char *input = path_join(directory, "score-chunks"), *top = path_join(directory, "score-top");
    char *diagnostic = path_join(directory, "score-workspace");
    FILE *f = fopen(input, "w"), *reference = fopen(top, "wb");
    const uint32_t top_count = 4;
    assert(f && reference && fwrite(&top_count, sizeof(top_count), 1, reference) == 1);
    for (unsigned r = 0; r < sizeof(counts) / sizeof(*counts); ++r) {
        fprintf(f, "%u", counts[r]);
        for (unsigned j = 0; j < counts[r]; ++j) {
            const uint32_t id = (19 * j + 31 * r + 2) % vocab;
            fprintf(f, " %u", id);
            if (!j) continue;
            const uint32_t candidates[] = {id, (id + 1) % vocab, (id + 2) % vocab, id};
            const float logp[] = {-1.0f, -2.0f, -3.0f, -INFINITY};
            assert(fwrite(candidates, sizeof(*candidates), top_count, reference) == top_count);
            assert(fwrite(logp, sizeof(*logp), top_count, reference) == top_count);
        }
        fputc('\n', f);
    }
    assert(!fclose(f) && !fclose(reference));
    for (unsigned mode = 0; mode < 4; ++mode) {
        char *bounded, *full;
        const char *args[] = {"/usr/bin/env", "-u", "MODEL_SCORE_STEP", "-u", "QWEN_SCORE_STEP", "-u", "MODEL_SCORE_TOP",
                              "-u", "QWEN_SCORE_TOP", "MODEL_PROFILE=score-workspace",
                              "MODELC_SCORE_GROUP_ROWS=2", mode == 2 ? "MODEL_PREFILL=cpu" : "MODEL_PREFILL=neon",
                              mode == 3 ? "MODEL_SKIP=0.1" : "MODEL_SKIP=0",
                              "/bin/sh", "-c", "if [ -n \"$3\" ]; then export MODEL_SCORE_TOP=\"$3\"; fi\n"
                              "export MODEL_SCORE_FULL_READOUT=\"$4\"\nexec \"$1\" score 2>\"$2\"",
                              "--", binary, diagnostic, mode ? top : "", "0", NULL};
        run_program(args, input, &bounded);
        char *report = read_text(diagnostic, NULL);
        unsigned rows;
        size_t bytes;
        const char *at = strstr(report, "score: logits workspace ");
        assert(at && sscanf(at, "score: logits workspace %u rows (%zu bytes)", &rows, &bytes) == 2 &&
               (mode == 3 ? rows > 64 : rows == 64) && bytes == (size_t)rows * vocab * sizeof(float));
        free(report);
        args[sizeof(args) / sizeof(*args) - 2] = "1";
        run_program(args, input, &full);
        report = read_text(diagnostic, NULL);
        at = strstr(report, "score: logits workspace ");
        assert(at && sscanf(at, "score: logits workspace %u rows (%zu bytes)", &rows, &bytes) == 2 &&
               rows > 64 && bytes == (size_t)rows * vocab * sizeof(float));
        assert(!strcmp(bounded, full));
        free(report), free(bounded), free(full);
    }
    assert(!remove(diagnostic) && !remove(top) && !remove(input));
    free(diagnostic), free(top), free(input);
}

// Greedy tokens of 24 steps (the METRICS line cut off); accepted (NULL: skip) gets the drafts accepted.
static char *generate(const char *binary, const char *input, const char *drafts, unsigned *accepted)
{
    if (drafts) setenv("MODEL_DRAFT", drafts, 1);
    else unsetenv("MODEL_DRAFT");
    unsetenv("MODEL_SCORE_STEP");
    setenv("MODEL_PREFILL", "neon", 1);
    char *output;
    run_program((const char *const[]){binary, "generate", "24", NULL}, input, &output);
    char *metrics = strstr(output, "METRICS");
    assert(metrics);
    if (accepted) *accepted = (unsigned)atoi(strstr(metrics, "\"accepted_drafts\":") + strlen("\"accepted_drafts\":"));
    *metrics = 0;
    return output;
}

static void check_serve_rewind(const char *binary, const char *requests, const uint32_t *ids, unsigned vocab)
{
    enum { PROMPT = 3 * LENGTH, LIMIT = 17 };
    FILE *f = fopen(requests, "w");
    assert(f);
    for (unsigned r = 0; r < 6; ++r) {
        const unsigned prompt = r >= 4 ? PROMPT + 1 : PROMPT;
        // The extension shares the shorter prompt while its state is still within the ordinary restart margin.
        fprintf(f, "generate %u\n%u", r < 3 ? LIMIT : 1, prompt);
        for (unsigned i = 0; i < prompt; ++i) {
            const unsigned id = ids[i % LENGTH];
            fprintf(f, " %u", r == 2 && i == LENGTH - 1 ? 2 + (id - 1) % (vocab - 2) : id);
        }
        fputc('\n', f);
    }
    fclose(f);

    setenv("MODEL_PREFILL", "neon", 1);
    setenv("MODEL_DRAFT", "0", 1);
    setenv("MODEL_KIVI_FROM", "16", 1);  // the cold block starts below the threshold and ends beyond a sealed group
    const char *const argv[] = {binary, "serve", NULL};
    const char *const formats[] = {"0", "1", "2", "3", "4", "5"};
    for (unsigned format = 0; format < sizeof(formats) / sizeof(*formats); ++format) {
        setenv("MODEL_KV", formats[format], 1);
        char *cold;
        setenv("MODEL_REUSE", "0", 1);
        run_program(argv, requests, &cold);
        const unsigned modes = format == 4 ? 2 : 1;
        for (unsigned exact = 0; exact < modes; ++exact) {
            if (exact) setenv("MODEL_REUSE", "exact", 1);
            else unsetenv("MODEL_REUSE");
            char *warm;
            run_program(argv, requests, &warm);
            const char *a = warm, *b = cold;
            for (unsigned r = 0; r < (exact ? 6u : 3u); ++r) {
                const char *ma = strstr(a, "METRICS "), *mb = strstr(b, "METRICS ");
                assert(ma && mb && ma - a == mb - b && !memcmp(a, b, (size_t)(ma - a)));
                unsigned prompt, reused, steps;
                assert(sscanf(ma, "METRICS {\"prompt_tokens\":%u,\"reused_tokens\":%u,\"decode_steps\":%u",
                              &prompt, &reused, &steps) == 3 && prompt == (r >= 4 ? PROMPT + 1u : PROMPT));
                assert(reused == (r == 1 || r == 5 ? prompt : 0));
                if (r < 2) assert(steps == LIMIT - 1);
                a = strchr(ma, '\n'), b = strchr(mb, '\n');
                assert(a && b);
                ++a, ++b;
            }
            free(warm);
        }
        free(cold);
    }
    unsetenv("MODEL_KV"), unsetenv("MODEL_KIVI_FROM"), unsetenv("MODEL_REUSE");
    remove(requests);
    puts("test_inkling_native: exact repeated prompt and distant rewind fallback give cold greedy tokens in all KV formats");
}

static void check_refit(const struct quantized_model *q, const char *weights)
{
    const struct model *m = q->values.model;
    const size_t count = (size_t)m->experts * m->width, bytes = count * sizeof(uint16_t);
    uint16_t *bf16 = checked_malloc(bytes);
    struct mapped payload = map_file(weights);
    struct inkling original = *q->values.inkling;
    original.routers = NULL;
    unsigned changed = 0;
    for (unsigned l = 0; l < m->layers; ++l) {
        assert(q->routers[l]);
        struct inkling_layer raw, fitted;
        inkling_layer_open(&original, l, &raw);
        inkling_layer_open(q->values.inkling, l, &fitted);
        changed += memcmp(raw.router.data, q->routers[l], count * sizeof(float)) != 0;
        assert(!memcmp(fitted.router.data, q->routers[l], count * sizeof(float)));
        for (size_t i = 0; i < count; ++i) bf16[i] = bfloat16_bits(q->routers[l][i]);
        size_t at = 0;
        while (at + bytes <= payload.size && memcmp(payload.data + at, bf16, bytes)) at += 4;
        assert(at + bytes <= payload.size);
        inkling_layer_close(&raw), inkling_layer_close(&fitted);
    }
    assert(changed);
    free(bf16);
    unmap_file(payload);
    printf("test_inkling_native: %u refitted routers changed; all fitted BF16 routers present in C model and payload\n", changed);
}

static void capture_refit_input(void *context, int slot, const float *x, size_t T, size_t W)
{
    if (slot != TAP_MLP) return;
    float **out = context;
    assert(*out && T == LENGTH - 1);
    memcpy(*out, x, T * W * sizeof(float));
    *out = NULL;
}

static float *refit_c_inputs(const struct inkling *k, const uint32_t *ids)
{
    const size_t A = inkling_applications(k), span = (LENGTH - 1) * (size_t)k->model->width;
    check(k->model->width <= 256 && A <= 32, "refit input tracing is for the tiny fixture");
    float *inputs = checked_malloc(TESTS * A * span * sizeof(float));
    for (unsigned row = 0; row < TESTS; ++row) {
        struct inkling_state state;
        inkling_begin(k, &state, ids + row * LENGTH, 1, LENGTH - 1);
        for (size_t a = 0; a < A; ++a) {
            const struct application *visit = k->model->composition->run + a;
            struct inkling_layer layer;
            inkling_layer_open(k, visit->layer, &layer);
            float *out = inputs + (row * A + a) * span;
            const struct inkling_taps taps = {capture_refit_input, NULL, &out};
            inkling_apply(k, &state, visit, &layer, &taps);
            assert(!out);
            inkling_layer_close(&layer);
            model_drop_pages(k->model);
        }
        inkling_state_free(k, &state);
    }
    return inputs;
}

static void refit_compare_routes(const struct inkling *k, const char *path, const float *c_inputs)
{
    const size_t W = k->model->width, E = k->model->experts, K = k->model->experts_per_token;
    const size_t A = inkling_applications(k), T = LENGTH - 1, span = T * W;
    FILE *f = fopen(path, "rb");
    assert(f);
    float *x = checked_malloc(span * sizeof(float)), *logits = checked_malloc(T * E * sizeof(float));
    float *weight = checked_malloc(T * K * sizeof(float));
    uint32_t *native = checked_malloc(T * K * sizeof(uint32_t)), *same = checked_malloc(T * K * sizeof(uint32_t));
    uint32_t *original = checked_malloc(T * K * sizeof(uint32_t));
    for (unsigned row = 0; row < TESTS; ++row) {
        size_t changed = 0, same_input = 0, input_choice = 0, first = SIZE_MAX;
        bool first_same = false, first_input = false;
        for (size_t a = 0; a < A; ++a) {
            uint32_t h[2];
            assert(fread(h, sizeof(h), 1, f) == 1 && h[0] == inkling_layer_of(k, (unsigned)a) && h[1] == T);
            assert(fread(x, sizeof(float), span, f) == span && fread(native, sizeof(uint32_t), T * K, f) == T * K);
            struct inkling_layer layer;
            inkling_layer_open(k, h[0], &layer);
            tech_linear(c_inputs + (row * A + a) * span, T, &layer.router, NULL, logits);
            moe_route_sigmoid(logits, T, E, K, layer.router_bias, k->route_scale, NULL, original, weight);
            tech_linear(x, T, &layer.router, NULL, logits);
            moe_route_sigmoid(logits, T, E, K, layer.router_bias, k->route_scale, NULL, same, weight);
            inkling_layer_close(&layer);
            for (size_t t = 0; t < T; ++t) {
                const size_t at = t * K, bytes = K * sizeof(uint32_t);
                const bool route_changed = memcmp(native + at, original + at, bytes) != 0;
                const bool score_changed = memcmp(native + at, same + at, bytes) != 0;
                const bool input_changed = memcmp(same + at, original + at, bytes) != 0;
                changed += route_changed, same_input += score_changed, input_choice += input_changed;
                if (route_changed && t * A + a < first)
                    first = t * A + a, first_same = score_changed, first_input = input_changed;
            }
        }
        printf("refit trace row %u: routes changed %zu/%zu, changed on identical input %zu, changed by upstream inputs %zu",
               row, changed, T * A, same_input, input_choice);
        if (first < SIZE_MAX)
            printf(", first token %zu application %zu (identical-input math %s, upstream inputs %s)",
                   first / A, first % A, first_same ? "changed choice" : "same choice", first_input ? "changed choice" : "same choice");
        putchar('\n');
    }
    assert(fgetc(f) == EOF && !ferror(f) && !fclose(f));
    free(x), free(logits), free(weight), free(native), free(same), free(original);
}

static int real(const char *directory, const char *bits, const char *out)
{
    enum { ROWS = 4, ROW = 129 };
    struct model m;
    model_open(&m, directory);
    unsigned *widths = read_widths(&m, bits);
    struct rows calibration = calibration_rows(&m, "data/corpora", NULL, NULL);
    uint32_t ids[2 * ROWS][ROW];
    struct tokenizer *t = tokenizer_open(directory);
    for (int lang = 0; lang < 2; ++lang) {
        size_t count;
        uint32_t *text = corpus_tokens(t, "data/corpora", lang ? "it" : "en", lang ? "train" : "test", &count);
        for (int r = 0; r < ROWS; ++r) {
            check((size_t)r * 1000 + ROW <= count, "corpus too short");
            memcpy(ids[lang * ROWS + r], text + r * 1000, sizeof(ids[0]));
        }
        free(text);
    }
    tokenizer_close(t);
    char *rows = path_join(out, "rows");
    FILE *f = fopen(rows, "w");
    check(f != NULL, "cannot write %s", rows);
    for (int r = 0; r < 2 * ROWS; ++r) {
        fprintf(f, "%d", ROW);
        for (int i = 0; i < ROW; ++i) fprintf(f, " %u", ids[r][i]);
        fputc('\n', f);
    }
    fclose(f);
    struct reference r;
    reference_map(&r, &m);
    double reference[2 * ROWS], c_model[2 * ROWS];
    for (int i = 0; i < 2 * ROWS; ++i) reference[i] = inkling_score(r.inkling, ids[i], ROW).nll;
    struct quantized_model q;
    quantize_model(&r, calibration, widths, &q, NULL, NULL);
    for (int i = 0; i < 2 * ROWS; ++i) c_model[i] = inkling_score(q.values.inkling, ids[i], ROW).nll;
    for (int lang = 0; lang < 2; ++lang) {
        double a = 0, b = 0;
        for (int i = lang * ROWS; i < (lang + 1) * ROWS; ++i) {
            printf("test_inkling_native: %s row %d: reference %.6f, C model %.6f nat/token (C model sum %.6f)\n",
                   lang ? "it-train" : "wiki-test", i % ROWS, reference[i] / (ROW - 1), c_model[i] / (ROW - 1), c_model[i]);
            a += reference[i], b += c_model[i];
        }
        printf("test_inkling_native: %s: reference ppl %.3f, C model ppl %.3f (%+.4f nat/token)\n", lang ? "it-train" : "wiki-test",
               exp(a / (ROWS * (ROW - 1))), exp(b / (ROWS * (ROW - 1))), (b - a) / (ROWS * (ROW - 1)));
    }
    fflush(stdout);
    char *schedule = path_join(out, "schedule.h"), *weights = path_join(out, "weights.bin");
    printf("test_inkling_native: payload %zu bytes\n", lower(&q, schedule, weights, NULL));
    free(schedule), free(weights), free(rows), free(widths), free((uint32_t *)calibration.ids);
    quantized_model_free(&q);
    model_close(&m);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 4) return real(argv[1], argv[2], argv[3]);
    if (argc != 2) { fputs("usage: test_inkling_native TINY_DIR | MODEL BITS.json OUT\n", stderr); return 2; }
    struct model m;
    model_open(&m, argv[1]);
    const size_t count = matrix_count(&m);
    unsigned *widths = checked_malloc(count * sizeof(unsigned));
    for (size_t i = 0; i < count; ++i) widths[i] = 4;
    struct reference r;
    reference_open(&r, &m);
    assert(r.inkling);
    const uint32_t vocab = r.inkling->unpadded;
    uint32_t calibration_ids[CALIBRATION * LENGTH], ids[TESTS * LENGTH];
    synthetic(calibration_ids, CALIBRATION * LENGTH, 1, vocab);
    synthetic(ids, TESTS * LENGTH, 2, vocab);
    const struct rows calibration = {calibration_ids, CALIBRATION, LENGTH};
    const bool refit = getenv("MODELC_TEST_REFIT") != NULL;
    const bool diagnose_refit = refit && getenv("MODELC_TEST_REFIT_TRACE") != NULL;
    struct expert_options options = {.focus = -1};
    float *targets = NULL;
    if (refit) {
        options.target_run = m.composition->run, options.target_applications = m.composition->run_count;
        options.target_values = (size_t)options.target_applications * CALIBRATION * LENGTH * m.experts;
        targets = checked_malloc(options.target_values * sizeof(float));
        applied_router_targets(&r, calibration, targets);
        options.targets = targets;
    }
    struct quantized_model q;
    quantize_model(&r, calibration, widths, &q, NULL, refit ? &options : NULL);
    free(targets);
    double c_rows[TESTS];  // before lower, which frees the expert codes it copies (whole pages: none on this checkpoint)
    for (int row = 0; row < TESTS; ++row) c_rows[row] = inkling_score(q.values.inkling, ids + row * LENGTH, LENGTH).nll;
    float *refit_inputs = diagnose_refit ? refit_c_inputs(q.values.inkling, ids) : NULL;
    char dir[] = "build/inkling.XXXXXX";
    assert(mkdtemp(dir));
    char *schedule = path_join(dir, "schedule.h"), *weights = path_join(dir, "weights.bin"), *binary = path_join(dir, "bin");
    char *work = path_join(dir, "ids"), *precise = path_join(dir, "precise");
    const bool compare_program = !getenv("MODELC_MEMORY_PLAN") && !getenv("MODELC_BLOCK_PROGRAM");
    if (compare_program) setenv("MODELC_BLOCK_PROGRAM", "1", 1);
    lower(&q, schedule, weights, NULL);
    if (refit) check_refit(&q, weights);
    emit_binary(schedule, weights, binary, "native");
    FILE *f = fopen(schedule, "a");
    fputs("#define RESIDUAL_INPUTS 63\n", f);
    if (diagnose_refit) fputs("#define MODEL_TEST_REFIT_TRACE 1\n", f);
    fclose(f);
    emit_binary(schedule, weights, precise, "native");

    f = fopen(work, "w");
    for (int row = 0; row < TESTS; ++row) {
        fprintf(f, "%d", LENGTH);
        for (int i = 0; i < LENGTH; ++i) fprintf(f, " %u", ids[row * LENGTH + i]);
        fputc('\n', f);
    }
    fclose(f);
    double native[TESTS], exact[TESTS], decode[TESTS], c_model = 0, gap = 0, median;
    char *prefill = strdup(score(binary, work, "neon", NULL, native));
    if (compare_program) {
        char *direct, *interpreted;
        const char *args[] = {binary, "logits", "17", NULL};
        run_program(args, work, &direct);
        setenv("MODEL_BLOCK_PROGRAM", "1", 1);
        run_program(args, work, &interpreted);
        assert(!memcmp(direct, interpreted, (size_t)(LENGTH - 17 + 1) * vocab * sizeof(float)));
        score(binary, work, "neon", "1", decode);
        assert(!memcmp(native, decode, sizeof(native)));
        unsetenv("MODEL_BLOCK_PROGRAM");
        free(direct), free(interpreted);
    }
    check_score_groups(binary, work, dir);
    check_score_chunks(binary, dir, vocab);
    char *trace = diagnose_refit ? path_join(dir, "refit-route-trace") : NULL;
    if (trace) assert(!setenv("MODELC_TEST_REFIT_TRACE_FILE", trace, 1));
    score(precise, work, "neon", NULL, exact);
    if (trace) {
        assert(!unsetenv("MODELC_TEST_REFIT_TRACE_FILE"));
        refit_compare_routes(q.values.inkling, trace, refit_inputs);
        assert(!unlink(trace));
        free(trace), free(refit_inputs);
    }
    score(binary, work, "neon", "1", decode);
    for (int row = 0; row < TESTS; ++row) {
        const double c = c_rows[row];
        c_model += c, gap += native[row] - c;
        exact[row] = fabs(exact[row] - c) / (LENGTH - 1);
    }
    // The precise build's median row: a near-tie in some router (margins of 2e-4 occur) flips an expert and shifts
    // every later position of that row by tenths, as a bug would every row.
    for (int i = 1; i < TESTS; ++i)
        for (int j = i; j && exact[j - 1] > exact[j]; --j) median = exact[j], exact[j] = exact[j - 1], exact[j - 1] = median;
    median = exact[TESTS / 2];
    const double predicted = TESTS * (LENGTH - 1);
    printf("test_inkling_native: C model %.6f nat/token, native %+.6f; with residual planes median row %.6f\n",
           c_model / predicted, gap / predicted, median);
    if (diagnose_refit) fflush(stdout);
    assert(fabs(gap / predicted) <= 0.025 && median <= 0.002 && !memcmp(decode, native, sizeof(native)));

    // A prompt that repeats itself (row 0 three times): prompt lookup drafts, some accepted, others rewound.
    char *prompt = path_join(dir, "prompt");
    f = fopen(prompt, "w");
    fprintf(f, "%d", 3 * LENGTH);
    for (int i = 0; i < 3 * LENGTH; ++i) fprintf(f, " %u", ids[i % LENGTH]);
    fclose(f);
    unsigned accepted;
    char *tokens = strdup(generate(binary, prompt, "0", NULL)), *drafted = generate(binary, prompt, NULL, &accepted);
    assert(!strcmp(tokens, drafted) && accepted);
    printf("test_inkling_native: greedy tokens equal with and without drafts (%u accepted)\n", accepted);

    char *experts = path_join(dir, "bin.experts"), half[32];
    struct stat file;
    assert(stat(experts, &file) == 0);
    snprintf(half, sizeof(half), "%lld", (long long)file.st_size / 2);
    char *sme = strdup(score(binary, work, "cpu", NULL, NULL));
    const char *budgets[2] = {"1", half};
    for (int b = 0; b < 2; ++b) {
        setenv("MODEL_BUDGET", budgets[b], 1);
        assert(!strcmp(score(binary, work, "neon", NULL, NULL), prefill));
        double rows[TESTS];
        score(binary, work, "neon", "1", rows);
        assert(!memcmp(rows, decode, sizeof(rows)));
        assert(!strcmp(score(binary, work, "cpu", NULL, NULL), sme));
        assert(!strcmp(generate(binary, prompt, "0", NULL), tokens));
    }
    unsetenv("MODEL_BUDGET"), unsetenv("MODEL_DRAFT");
    printf("test_inkling_native: budgets of 1 byte and %s bytes: scores and greedy tokens equal the resident run's\n", half);
    char *requests = path_join(dir, "requests");
    check_serve_rewind(binary, requests, ids, vocab);
    free(requests);

    char *lowered = path_join(dir, "weights.bin.experts");
    char *precise_experts = path_join(dir, "precise.experts");
    if (getenv("MODELC_KEEP")) printf("test_inkling_native: binary kept in %s\n", dir);  // tests/features.sh
    else remove(schedule), remove(weights), remove(lowered), remove(binary), remove(work), remove(experts), remove(precise);
    char *forward = path_join(dir, "forward.h");
    if (!getenv("MODELC_KEEP")) remove(prompt), remove(precise_experts), remove(forward), rmdir(dir);
    quantized_model_free(&q);
    model_close(&m);
    printf("test_inkling_native: ok (gap %+.6f nat, with residual planes %.6f)\n", gap / predicted, median);
    return 0;
}
