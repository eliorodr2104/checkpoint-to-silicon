// The MoE runtime on the tiny random qwen3_moe checkpoint: lowered at the widths of BITS, linked, and scored on the
// search panels. The binary's NLL must stay within 0.001 nat of its C model (measured 6e-5; compile's agreement bound
// is 0.025, too loose on a random model: expert tables shifted by one moved a 63-token row by 0.028, dropping the
// renormalization by 0.0003), and its decode path (one token at a time) must give its NEON prefill's NLL bit for bit
// (same per-token sums, expert by expert in id order). With the experts in the sidecar, budgets that force reads
// (1 byte: every use a miss but slot hits; half the file) give the resident scores and greedy tokens. With LAYERS the model is cut to its first LAYERS layers (a real
// checkpoint, mapped as the streaming compile reads it; all of them: the full model), checked at compile's bound, and
// the binary is kept. A MODEL_BUDGET in the environment stands for "resident" (a full 30B's experts exceed RAM).
// BITS with "experts" (per-expert widths, pruned and ternary ones included) uses the supplied widths for each expert.
// Usage: test_moe_native MODEL_DIR BITS.json [LAYERS]
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/compile.h"
#include "../src/emit/link.h"
#include "../src/eval/eval.h"
#include "../src/lower/lower.h"

static char *score(const char *binary, const char *input, const char *prefill, const char *step)
{
    setenv("MODEL_PREFILL", prefill, 1);
    if (step) setenv("MODEL_SCORE_STEP", step, 1);
    else unsetenv("MODEL_SCORE_STEP");
    char *output;
    run_program((const char *const[]){binary, "score", NULL}, input, &output);
    char *line = strstr(output, "SCORE ");
    assert(line);
    return line;
}

// MODEL_SME_TOKENS=1 sends every expert with a token to SME, on the fused path or (fused "0") the panel path.
static char *sme_score(const char *binary, const char *input, const char *fused)
{
    setenv("MODEL_SME_TOKENS", "1", 1), setenv("MODEL_SME_FUSED", fused, 1);
    char *line = score(binary, input, "cpu", NULL);
    unsetenv("MODEL_SME_TOKENS"), unsetenv("MODEL_SME_FUSED");
    return line;
}

// A counter of the METRICS line of a generate run: SME is a request, not a guarantee, so the test reads what ran.
static unsigned long long run_counter(const char *binary, const char *input, const char *prefill, const char *name)
{
    setenv("MODEL_PREFILL", prefill, 1), setenv("MODEL_SME_TOKENS", "1", 1);
    unsetenv("MODEL_SCORE_STEP");
    char *output;
    run_program((const char *const[]){binary, "generate", "1", NULL}, input, &output);
    unsetenv("MODEL_SME_TOKENS");
    char key[48];
    snprintf(key, sizeof(key), "\"%s\":", name);
    char *metrics = strstr(output, "METRICS"), *at = metrics ? strstr(metrics, key) : NULL;
    assert(at);
    return strtoull(at + strlen(key), NULL, 10);
}

int main(int argc, char **argv)
{
    if (argc != 3 && argc != 4) { fputs("usage: test_moe_native MODEL_DIR BITS.json [LAYERS]\n", stderr); return 2; }
    struct model m;
    model_open(&m, argv[1]);
    assert(m.experts);
    const bool cut = argc == 4;
    if (cut) {
        assert(atoi(argv[3]) > 0 && (unsigned)atoi(argv[3]) <= m.layers);
        m.layers = (unsigned)atoi(argv[3]);
    }
    unsigned *widths = read_widths(&m, argv[2]);
    struct rows calibration = calibration_rows(&m, "data/corpora", NULL, NULL);
    struct reference r;
    if (cut) reference_map(&r, &m);  // a real checkpoint streams, including the full Qwen3-30B-A3B
    else reference_open(&r, &m);
    struct quantized_model q;
    char *text = read_text(argv[2], NULL);
    const struct expert_options per_expert = {.bits = widths + matrix_count(&m), .weighting = 1, .prior = MOE_PRIOR, .focus = -1};
    bool projected = false, ternary_projected = false, padding = false;
    size_t expert_total = 0;
    if (strstr(text, "\"experts\"")) {
        for (size_t i = 0; i < (size_t)m.layers * m.experts; ++i) {
            const unsigned b = per_expert.bits[i];
            const size_t extent = expert_file_bytes(&m, b);
            expert_total += (extent + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN;
            projected |= (b & EXPERT_PROJECTION_FORMAT_V1) != 0;
            ternary_projected |= expert_projection_version(b) == EXPERT_PROJECTION_FORMAT_V2;
            padding |= expert_layout_padding(extent);
        }
    }
    quantize_model(&r, calibration, widths, &q, NULL, strstr(text, "\"experts\"") ? &per_expert : NULL);
    free(text);
    struct panels panels;
    panels_open(&panels, argv[1], "data/corpora", (1u << LANGUAGES_PROSE) - 1);
    struct quality quality = {0}, native;
    quality_score(&quality, &panels, NULL, &q.values);  // the C model's side, before lower frees mapped expert codes
    char dir[] = "build/moe.XXXXXX";
    assert(mkdtemp(dir));
    char *schedule = path_join(dir, "schedule.h"), *weights = path_join(dir, "weights.bin"), *binary = path_join(dir, "bin");
    char *work = path_join(dir, "ids");
    lower(&q, schedule, weights, NULL);
    emit_binary(schedule, weights, binary, "native");

    for (int panel = 0; panel < PANELS; ++panel)
        for (int lang = 0; lang < LANGUAGES_PROSE; ++lang) quality.tokens[panel][lang] = PANEL_ROWS * (PANEL_LENGTH - 1);
    native_quality(&native, &quality, &panels, binary, work);
    double worst = 0;
    for (int lang = 0; lang < LANGUAGES_PROSE; ++lang) {
        double tokens = 0, gap = 0, nll = 0;
        for (int panel = 0; panel < PANELS; ++panel) {
            gap += native.nll[panel][lang][1] - quality.nll[panel][lang][1], tokens += quality.tokens[panel][lang];
            nll += quality.nll[panel][lang][1];
        }
        printf("test_moe_native: %s C model %.6f nat/token, native %+.6f\n", language_names[lang], nll / tokens, gap / tokens);
        worst = fmax(worst, fabs(gap / tokens));
    }
    assert(worst <= (cut ? 0.025 : 0.001));

    FILE *f = fopen(work, "w");
    fprintf(f, "%d", PANEL_LENGTH);
    for (int i = 0; i < PANEL_LENGTH; ++i) fprintf(f, " %u", panels.ids[0][i]);
    fclose(f);
    char *prefill = strdup(score(binary, work, "neon", NULL)), *decode = score(binary, work, "neon", "1");
    printf("test_moe_native: NEON prefill %.*s, decode %.*s\n", (int)strcspn(prefill, "\n"), prefill,
           (int)strcspn(decode, "\n"), decode);
    assert(!strcmp(prefill, decode));

    // Expert tiers: at a budget of one byte (no prefix, one token's experts in slots: nearly every use a read) and
    // at half the expert file, prefill, decode and greedy tokens equal the resident run's bit for bit.
    char *experts = path_join(dir, "bin.experts"), half[32], *tokens[3], *outer = getenv("MODEL_BUDGET");
    if (outer) outer = strdup(outer);
    struct stat file;
    assert(stat(experts, &file) == 0);
    if (projected) {
        char *header = read_text(schedule, NULL);
        assert(strstr(header, "#define MODEL_EXPERT_PROJECTION_V1 1") && strstr(header, "model_expert_layout_record"));
        assert((strstr(header, "#define MODEL_EXPERT_PROJECTION_V2 1") != NULL) == ternary_projected);
        free(header);
        const size_t expected = expert_total + (padding ? 0 : EXPERT_ALIGN);
        assert((size_t)file.st_size == expected);
        printf("test_moe_native: projection version %u sidecar %zu aligned bytes\n", ternary_projected ? 2u : 1u, expected);
    }
    // SME experts, each matrix at its own width: the SME rows stay near NEON's, both SME paths agree bit for bit, and
    // the counters show the experts ran on SME (mixed ones included) rather than fell back to NEON.
    char *sme_fused = strdup(sme_score(binary, work, "1"));
    assert(!strcmp(sme_score(binary, work, "0"), sme_fused));
    double neon_nll, sme_nll;
    unsigned scored, hits;
    assert(sscanf(prefill, "SCORE %lf %u %u", &neon_nll, &scored, &hits) == 3);
    assert(sscanf(sme_fused, "SCORE %lf %u %u", &sme_nll, &scored, &hits) == 3);
    const unsigned long long on_sme = run_counter(binary, work, "cpu", "sme_expert_batches");
    const unsigned long long mixed_on_sme = run_counter(binary, work, "cpu", "sme_mixed_expert_batches");
    assert(on_sme && (mixed_on_sme != 0) == projected && mixed_on_sme <= on_sme);
    assert(!run_counter(binary, work, "neon", "sme_expert_batches"));
    printf("test_moe_native: SME experts %llu batches (%llu mixed), SME %+.6f nat/token from NEON over %u tokens\n",
           on_sme, mixed_on_sme, sme_nll - neon_nll, scored);
    assert(fabs(sme_nll - neon_nll) <= NATIVE_NLL_TOLERANCE);
    snprintf(half, sizeof(half), "%lld", (long long)file.st_size / 2);
    const char *budgets[3] = {outer, "1", half};  // resident, or the caller's budget (15.5 GB > RAM)
    char *sme = strdup(score(binary, work, "cpu", NULL));
    // Slots of the experts' real sizes (MODEL_EXPERT_COMPACT=1, the default) and slots of the largest expert's size (0)
    // give the same scores and tokens; the compact ones hold at least as many experts in the same bytes.
    unsigned slots[2][3] = {{0}}, classes = 0;
    for (int compact = 0; compact < 2; ++compact) {
        setenv("MODEL_EXPERT_COMPACT", compact ? "1" : "0", 1);
        for (int b = 0; b < 3; ++b) {
            if (budgets[b]) setenv("MODEL_BUDGET", budgets[b], 1);
            else unsetenv("MODEL_BUDGET");
            if (b) {
                assert(!strcmp(score(binary, work, "neon", NULL), prefill) && !strcmp(score(binary, work, "neon", "1"), prefill));
                assert(!strcmp(score(binary, work, "cpu", NULL), sme));
                // The panel path reserves its panels while a bounded layer holds no experts: no SME row may change.
                assert(!strcmp(sme_score(binary, work, "1"), sme_fused) && !strcmp(sme_score(binary, work, "0"), sme_fused));
            }
            char *output;
            unsetenv("MODEL_SCORE_STEP");
            run_program((const char *const[]){binary, "generate", "16", NULL}, work, &output);
            char *metrics = strstr(output, "METRICS");
            assert(metrics);
            if (b) {
                const char *count = strstr(metrics, "\"expert_slots\":");
                assert(count && sscanf(count, "\"expert_slots\":%u", &slots[compact][b]) == 1);
                const char *kinds = strstr(metrics, "\"expert_slot_classes\":");
                unsigned kind;
                assert(kinds && sscanf(kinds, "\"expert_slot_classes\":%u", &kind) == 1);
                if (compact) classes = kind;
                else assert(kind == 1);
                printf("test_moe_native: budget %s, compact %d: %s", budgets[b], compact, metrics);
            }
            *metrics = 0;
            if (!compact) tokens[b] = output;
            assert(!strcmp(output, tokens[b]) && (b == 0 || !strcmp(output, tokens[0])));
        }
    }
    for (int b = 1; b < 3; ++b) assert(slots[1][b] >= slots[0][b]);
    unsetenv("MODEL_BUDGET"), unsetenv("MODEL_EXPERT_COMPACT");
    printf("test_moe_native: budgets of 1 byte and %s bytes, fixed and compact slots (%u/%u at half, %u size classes): scores and greedy tokens equal the resident run's\n",
           half, slots[0][2], slots[1][2], classes);

    char *lowered = path_join(dir, "weights.bin.experts"), *forward = path_join(dir, "forward.h");
    if (cut) printf("test_moe_native: binary kept in %s\n", dir);
    else remove(schedule), remove(weights), remove(lowered), remove(binary), remove(work), remove(experts), remove(forward), rmdir(dir);
    panels_close(&panels);
    quantized_model_free(&q);
    model_close(&m);
    printf("test_moe_native: ok (gap %.6f nat)\n", worst);
    return 0;
}
