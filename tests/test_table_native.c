// End-to-end test of table-format widths on a supported model: quantized at BITS.json's widths (some "t3" / "t4"), lowered,
// linked and scored on ROWS rows of LENGTH tokens. Reports the binary's NEON prefill and SME prefill against the C model
// (the reference reading the codes), and asserts what must hold bit for bit: the decode path (one token at a time)
// gives the NEON prefill's rows, and on SME the LUTI4 expansion, the NEON expansion (MODEL_SME_LUTI=0) and the panel
// path (MODEL_SME_FUSED=0) give the same rows. A second binary, linked with SME_INT16 0 (int8 SME operands: LUTI4 runs
// on 4-bit codes) and RESIDUAL_INPUTS 63 (NEON's residual planes), is held to the same equalities.
// Rows: English search-panel text, or with --synthetic synthetic ids on
// synthetic calibration rows (a checkpoint without a tokenizer: the tiny Inkling). The binary stays in DIR with KEEP.
// Usage: test_table_native MODEL_DIR BITS.json [ROWS [LENGTH]] [--synthetic]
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
#include "../src/reference/inkling.h"

enum { MAX_ROWS = 64 };

static void synthetic(uint32_t *ids, size_t count, uint32_t seed, uint32_t vocab)
{
    for (size_t i = 0; i < count; ++i) seed = seed * 1664525u + 1013904223u, ids[i] = 2 + (seed >> 8) % (vocab - 2);
}

// The binary's per-row NLL sums (ROW lines) into nll; returns its whole output from the first ROW line.
static char *score(const char *binary, const char *input, const char *prefill, const char *step, const char *luti,
                   const char *fused, unsigned rows, double *nll)
{
    setenv("MODEL_PREFILL", prefill, 1), setenv("MODEL_SME_TOKENS", "1", 1);
    setenv("MODEL_SME_LUTI", luti, 1), setenv("MODEL_SME_FUSED", fused, 1);
    if (step) setenv("MODEL_SCORE_STEP", step, 1);
    else unsetenv("MODEL_SCORE_STEP");
    char *output;
    run_program((const char *const[]){binary, "score", NULL}, input, &output);
    char *line = strstr(output, "ROW "), *first = line;
    for (unsigned r = 0; r < rows; ++r, ++line) {
        line = strstr(line, "ROW ");
        assert(line);
        nll[r] = strtod(line + 4, NULL);
    }
    char *metrics = strstr(first, "METRICS");  // times differ from run to run
    if (metrics) *metrics = 0;
    return first;
}

int main(int argc, char **argv)
{
    bool fake = argc > 3 && !strcmp(argv[argc - 1], "--synthetic");
    argc -= fake;
    if (argc < 3 || argc > 5) { fputs("usage: test_table_native MODEL_DIR BITS.json [ROWS [LENGTH]] [--synthetic]\n", stderr); return 2; }
    const unsigned rows = argc > 3 ? (unsigned)atoi(argv[3]) : 4, length = argc > 4 ? (unsigned)atoi(argv[4]) : 128;
    assert(rows && rows <= MAX_ROWS && length >= 2 && length <= PANEL_LENGTH);
    struct model m;
    model_open(&m, argv[1]);
    unsigned *widths = read_widths(&m, argv[2]), tables = 0, projected = 0;
    for (size_t i = 0; i < widths_count(&m); ++i) {
        tables += (widths[i] & QUANT_TABLE) != 0;
        projected += (widths[i] & EXPERT_PROJECTION_FORMAT_V1) != 0;
    }
    struct reference r;
    reference_open(&r, &m);
    uint32_t *ids = checked_malloc((size_t)rows * length * sizeof(uint32_t)), *calibration_ids = NULL;
    struct rows calibration;
    struct panels panels = {0};
    struct moe_setup moe;
    if (fake) {
        const uint32_t vocab = r.inkling ? r.inkling->unpadded : m.vocab;
        calibration_ids = checked_malloc(8 * 48 * sizeof(uint32_t));
        synthetic(calibration_ids, 8 * 48, 1, vocab), synthetic(ids, (size_t)rows * length, 2, vocab);
        calibration = (struct rows){calibration_ids, 8, 48};
    } else {
        if (m.experts) moe_setup_open(&moe, &m, "data/corpora", -1), calibration = moe.calibration;  // per-expert widths
        else calibration = calibration_rows(&m, "data/corpora", NULL, NULL);
        panels_open(&panels, argv[1], "data/corpora", 1);
        assert(panels.count[0] >= (size_t)rows * length);
        memcpy(ids, panels.ids[0], (size_t)rows * length * sizeof(uint32_t));
    }
    struct quantized_model q;
    const struct expert_options fixed_experts = {.bits = widths + matrix_count(&m), .focus = -1};
    quantize_model(&r, calibration, widths, &q, NULL, m.experts && !fake ? moe_options(&moe, &m, widths)
                   : projected ? &fixed_experts : NULL);
    double c[MAX_ROWS], c_total = 0;  // before lower, which frees expert codes it copies
    for (unsigned row = 0; row < rows; ++row)
        c_total += c[row] = q.values.inkling ? inkling_score(q.values.inkling, ids + (size_t)row * length, length).nll
                                             : reference_score(&q.values, ids + (size_t)row * length, length).nll;
    char dir[] = "build/table.XXXXXX";
    assert(mkdtemp(dir));
    char *schedule = path_join(dir, "schedule.h"), *weights = path_join(dir, "weights.bin"), *binary = path_join(dir, "bin");
    char *work = path_join(dir, "ids");
    lower(&q, schedule, weights, NULL);
    if (projected) {
        const unsigned *formats = widths + matrix_count(&m);
        size_t expected = 0, scalar = 0;
        for (size_t e = 0; e < (size_t)m.layers * m.experts; ++e) {
            const size_t bytes = expert_file_bytes(&m, formats[e]);
            const size_t legacy = expert_file_bytes(&m, expert_down_width(formats[e]));
            expected += (bytes + 16383) / 16384 * 16384;
            scalar += (legacy + 16383) / 16384 * 16384;
        }
        char *side = path_join(dir, "weights.bin.experts");
        struct stat st;
        assert(!stat(side, &st) && (size_t)st.st_size == expected && expected == scalar);
        free(side);
        printf("test_table_native: %u projected expert(s) at the scalar plan's %zu padded bytes\n", projected, expected);
    }
    emit_binary(schedule, weights, binary, "native");
    FILE *f = fopen(work, "w");
    for (unsigned row = 0; row < rows; ++row) {
        fprintf(f, "%u", length);
        for (unsigned i = 0; i < length; ++i) fprintf(f, " %u", ids[(size_t)row * length + i]);
        fputc('\n', f);
    }
    fclose(f);

    char *narrow = path_join(dir, "narrow");
    f = fopen(schedule, "a");
    fputs("#define SME_INT16 0\n#define RESIDUAL_INPUTS 63\n", f);
    fclose(f);
    emit_binary(schedule, weights, narrow, "native");
    const char *const binaries[2] = {binary, narrow}, *const names[2] = {"default", "int8 SME, residual planes"};
    for (int b = 0; b < 2; ++b) {
        double neon[MAX_ROWS], decode[MAX_ROWS], sme[MAX_ROWS], other[MAX_ROWS];
        char *prefill = strdup(score(binaries[b], work, "neon", NULL, "1", "1", rows, neon));
        char *stepped = strdup(score(binaries[b], work, "neon", "1", "1", "1", rows, decode));
        char *luti = strdup(score(binaries[b], work, "cpu", NULL, "1", "1", rows, sme));
        char *tbl = strdup(score(binaries[b], work, "cpu", NULL, "0", "1", rows, other));
        char *panel = strdup(score(binaries[b], work, "cpu", NULL, "1", "0", rows, other));
        double gap_neon = 0, gap_sme = 0, worst = 0;
        for (unsigned row = 0; row < rows; ++row)
            gap_neon += neon[row] - c[row], gap_sme += sme[row] - c[row], worst = fmax(worst, fabs(neon[row] - c[row]));
        const double tokens = (double)rows * (length - 1);
        if (projected && !b) assert(fabs(gap_neon / tokens) <= NATIVE_NLL_TOLERANCE);
        if (projected) assert(fabs(gap_sme / tokens) <= NATIVE_NLL_TOLERANCE);  // SME runs the mixed experts as well
        if (getenv("VERBOSE"))
            for (unsigned row = 0; row < rows; ++row)
                printf("test_table_native: row %u NEON %+.6f SME %+.6f\n", row, (neon[row] - c[row]) / (length - 1), (sme[row] - c[row]) / (length - 1));
        printf("test_table_native: %s (%s), %u table widths, %u rows x %u tokens: C model %.6f nat/token, native NEON %+.6f, "
               "SME %+.6f (worst NEON row %.6f)\n", argv[1], names[b], tables, rows, length, c_total / tokens, gap_neon / tokens,
               gap_sme / tokens, worst / (length - 1));
        printf("test_table_native: decode = NEON prefill %s; SME: LUTI4 = NEON TBL %s, fused = panel path %s\n",
               strcmp(prefill, stepped) ? "DIFFERS" : "bit for bit", strcmp(luti, tbl) ? "DIFFERS" : "bit for bit",
               strcmp(luti, panel) ? "DIFFERS" : "bit for bit");
        assert(!strcmp(prefill, stepped) && !strcmp(luti, tbl) && !strcmp(luti, panel));
        if (m.experts && !b) {  // experts read into slots at a 1-byte budget (extents with their tables): the same rows
            setenv("MODEL_BUDGET", "1", 1);
            assert(!strcmp(score(binaries[b], work, "neon", NULL, "1", "1", rows, other), prefill));
            assert(!strcmp(score(binaries[b], work, "cpu", NULL, "1", "1", rows, other), luti));
            unsetenv("MODEL_BUDGET");
            printf("test_table_native: expert budget of 1 byte: NEON and SME rows equal the resident run's\n");
        }
        free(prefill), free(stepped), free(luti), free(tbl), free(panel);
    }
    if (getenv("KEEP")) printf("test_table_native: binary kept in %s\n", dir);
    else {
        char *forward = path_join(dir, "forward.h"), *experts = path_join(dir, "weights.bin.experts"), *side = path_join(dir, "bin.experts");
        remove(schedule), remove(weights), remove(binary), remove(work), remove(forward), remove(experts), remove(side);
        char *narrow_side = path_join(dir, "narrow.experts");
        remove(narrow), remove(narrow_side), rmdir(dir);
    }
    if (!fake) panels_close(&panels);
    if (m.experts && !fake) moe_setup_close(&moe);
    quantized_model_free(&q);
    model_close(&m);
    printf("test_table_native: ok\n");
    return 0;
}
