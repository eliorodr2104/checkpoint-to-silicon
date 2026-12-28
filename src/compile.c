#include "compile.h"
#include "frontend/hybrid.h"

#include <copyfile.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <removefile.h>
#include <sys/clonefile.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/json.h"
#include "common/util.h"
#include "emit/link.h"
#include "eval/bench.h"
#include "eval/eval.h"
#include "eval/gate_detached.h"
#include "frontend/corpus.h"
#include "frontend/ple.h"
#include "lower/lower.h"
#include "lower/tune.h"
#include "quant/block.h"
#include "quant/quant.h"
#include "quant/sequential.h"
#include "target/target.h"

static void take_rows(const uint32_t *ids, size_t count, size_t first, size_t step, size_t n, size_t length, struct rows *out)
{
    uint32_t *all = checked_realloc((uint32_t *)out->ids, (out->count + n) * length * sizeof(uint32_t));
    for (size_t i = 0; i < n; ++i) {
        check(first + i * step + length <= count, "corpus shorter than the requested rows");
        memcpy(all + (out->count + i) * length, ids + first + i * step, length * sizeof(uint32_t));
    }
    out->ids = all, out->count += n, out->length = length;
}

struct rows calibration_rows(const struct model *m, const char *corpora, struct rows *english, struct rows *italian)
{
    struct tokenizer *t = tokenizer_open_model(m);
    size_t en_count, it_count;
    uint32_t *en = corpus_tokens(t, corpora, "en", "valid", &en_count), *it = corpus_tokens(t, corpora, "it", "valid", &it_count);
    tokenizer_close(t);
    // Tokens: at least 4x the widest matrix input, half per language. With 4,096 the down Hessian of the 0.5B (4,864
    // inputs) was rank-deficient and down's held-out output error was 1.8-5.7x its calibration error. Italian rows are
    // contiguous around the held-out window [12544, 14336) of its short valid split; English makes up any shortfall.
    enum { LENGTH = 256, HELD_FROM = 12544, HELD_TO = 14336, HELD_ROWS = 3 };
    size_t widest = m->width;
    if ((size_t)m->heads * m->head_dim > widest) widest = (size_t)m->heads * m->head_dim;
    if (m->hidden > widest) widest = m->hidden;
    size_t half = (4 * widest + 2 * LENGTH - 1) / (2 * LENGTH);
    if (half < 8) half = 8;
    const size_t below = HELD_FROM / LENGTH, above = it_count > HELD_TO ? (it_count - HELD_TO) / LENGTH : 0;
    const size_t it_rows = half < below + above ? half : below + above;
    struct rows calibration = {0};
    take_rows(en, en_count, 20000, 1000, 2 * half - it_rows, LENGTH, &calibration);
    take_rows(it, it_count, 0, LENGTH, it_rows < below ? it_rows : below, LENGTH, &calibration);
    if (it_rows > below) take_rows(it, it_count, HELD_TO, LENGTH, it_rows - below, LENGTH, &calibration);
    // Held-out: 3 + 3 rows (compile-time C11). Bootstrapped on the 0.5B's per-row KL, 3 rows per language move the
    // allocation as much as 4 do (median 10 of 169 widths, +0.24% KL against +0.28%); 2 move it more (12.5, +0.39%).
    if (english) take_rows(en, en_count, 16000, 512, HELD_ROWS, LENGTH, english);
    if (italian) take_rows(it, it_count, HELD_FROM, 512, HELD_ROWS, LENGTH, italian);
    free(en), free(it);
    return calibration;
}

static unsigned knob(const char *name, unsigned fallback)
{
    const char *v = getenv(name);
    return v && *v ? (unsigned)atoi(v) : fallback;
}

struct rows fitting_rows(const struct model *m, const char *corpora, struct rows calibration)
{
    if (!quant_compensate()) return calibration;
    size_t per_language[LANGUAGES];
    for (unsigned l = 0; l < LANGUAGES; ++l) per_language[l] = knob("MODELC_MOE_ROWS", MOE_ROWS);
    uint8_t *language;
    free((uint32_t *)calibration.ids);
    calibration = moe_calibration(m, corpora, per_language, NULL, &language);
    free(language);
    return calibration;
}

void compile_options_check(const struct model *m, const struct compile_options *o)
{
    if (m->composition->checkpoint_layout != CHECKPOINT_BOUND_TEXT_V1) return;
    check(!o->reconstruct, "--reconstruct: requires running-sum dense layers, incompatible with the bound decoder");
    check(!knob("MODELC_MOE_REFIT", 0) && !knob("MODELC_MOE_OLD", 0),
          "experts: the bound decoder requires routed fitting and keeps its checkpoint router");
    const char *anchor = getenv("MODELC_MOE_ANCHOR");
    check(!anchor || !strcmp(anchor, "0"), "MODELC_MOE_ANCHOR: the bound decoder requires measured expert widths");
    const char *program = getenv("MODELC_BLOCK_PROGRAM");
    check(!program || strcmp(program, "1"), "MODELC_BLOCK_PROGRAM: the bound decoder requires the direct driver");
}

struct expert_options moe_calibration_policy(void)
{
    return (struct expert_options){.weighting = knob("MODELC_MOE_WEIGHTING", 1),
                                  .prior = knob("MODELC_MOE_PRIOR", MOE_PRIOR), .focus = -1};
}

void moe_setup_open(struct moe_setup *x, const struct model *m, const char *corpora, int focus)
{
    memset(x, 0, sizeof(*x));
    if (m->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1)
        check(!knob("MODELC_MOE_REFIT", 0) && !knob("MODELC_MOE_OLD", 0),
              "experts: the bound decoder requires routed fitting and keeps its checkpoint router");
    const size_t base = knob("MODELC_MOE_ROWS", MOE_ROWS);
    check(base, "MODELC_MOE_ROWS: positive row count required");
    size_t per_language[LANGUAGES];
    for (unsigned l = 0; l < LANGUAGES; ++l) per_language[l] = base;
    const char *boost = getenv("MODELC_MOE_CALIBRATION_BOOST");
    if (boost && *boost) {
        const char *colon = strchr(boost, ':');
        unsigned panel = 0;
        const size_t name = colon ? (size_t)(colon - boost) : 0;
        while (panel < LANGUAGES && (strlen(language_names[panel]) != name || strncmp(boost, language_names[panel], name))) ++panel;
        check(panel < LANGUAGES && colon && colon[1] >= '0' && colon[1] <= '9',
              "MODELC_MOE_CALIBRATION_BOOST: expected en|it|code|math|reasoning:N");
        errno = 0;
        char *end;
        const unsigned long factor = strtoul(colon + 1, &end, 10);
        check(!errno && !*end && factor && factor <= UINT_MAX && factor <= SIZE_MAX / base,
              "MODELC_MOE_CALIBRATION_BOOST: N must be a positive row multiplier");
        if (factor > 1) {
            x->boost_panel = language_names[panel], x->boost_factor = (unsigned)factor;
            per_language[panel] = base * factor;
            fprintf(stderr, "experts: %s calibration train rows %zu -> %zu\n", x->boost_panel, base, per_language[panel]);
        }
    }
    x->calibration = moe_calibration(m, corpora, per_language, &x->heldout, &x->language);
    const bool streamed = m->composition->residual.kind == RESIDUAL_SUM && !m->composition->loop.passes;
    x->refit = knob("MODELC_MOE_REFIT", streamed) && !knob("MODELC_MOE_OLD", 0);
    x->options = moe_calibration_policy();
    x->options.language = x->language, x->options.focus = focus;
    fprintf(stderr, "experts: %zu calibration tokens, gate weight^%u, prior %g tokens, router refit %s\n",
            x->calibration.count * x->calibration.length, x->options.weighting, x->options.prior, x->refit ? "on" : "off");
}

// MODELC_MOE_SENS_ROWS=N: the sensitivity alone on N of every MODELC_MOE_ROWS rows, evenly spaced within each domain
// (a boosted domain keeps its factor); the fit keeps all rows. Returns the calibration itself when nothing is cut.
static struct rows sensitivity_rows(const struct moe_setup *x, uint8_t **language)
{
    const struct rows all = x->calibration;
    const size_t cap = knob("MODELC_MOE_SENS_ROWS", 0), base = knob("MODELC_MOE_ROWS", MOE_ROWS);
    *language = x->language;
    if (!cap || cap >= base) return all;
    uint32_t *ids = checked_malloc(all.count * all.length * sizeof(uint32_t));
    *language = checked_malloc(all.count);
    size_t count = 0;
    for (size_t first = 0, end = 0; first < all.count; first = end) {
        while (end < all.count && x->language[end] == x->language[first]) ++end;
        const size_t n = end - first, keep = (n * cap + base - 1) / base;
        for (size_t i = 0; i < keep; ++i, ++count) {
            memcpy(ids + count * all.length, all.ids + (first + i * n / keep) * all.length, all.length * sizeof(uint32_t));
            (*language)[count] = x->language[first];
        }
    }
    fprintf(stderr, "experts: sensitivity on %zu of %zu calibration rows\n", count, all.count);
    return (struct rows){ids, count, all.length};
}

void moe_setup_measure(struct moe_setup *x, const char *file, const char (*checkpoint)[65], const struct reference *r,
                       struct sensitivity *s)
{
    const struct model *m = r->model;
    char (*hash)[65] = NULL;
    if (file && !checkpoint) {
        hash = checked_malloc(m->file_count * sizeof(*hash));
        for (size_t i = 0; i < m->file_count; ++i) sha256_mapped(m->files[i], hash[i]);
        checkpoint = (const char (*)[65])hash;
    }
    char *boosted = NULL;
    if (file && x->boost_panel) {
        const size_t size = strlen(file) + strlen(x->boost_panel) + sizeof(".calibration--4294967295");
        boosted = checked_malloc(size);
        snprintf(boosted, size, "%s.calibration-%s-%u", file, x->boost_panel, x->boost_factor);
        file = boosted;
    }
    const char *anchor = getenv("MODELC_MOE_ANCHOR");
    check(!anchor || !strcmp(anchor, "0") || !strcmp(anchor, "4"), "MODELC_MOE_ANCHOR: expected 0 or 4");
    const bool anchor4 = anchor && anchor[0] == '4';
    uint8_t *language;
    const struct rows rows = sensitivity_rows(x, &language);
    const bool cut = rows.ids != x->calibration.ids;
    check(!cut || !x->refit, "MODELC_MOE_SENS_ROWS: the router refit needs targets of every row; set MODELC_MOE_REFIT=0");
    const bool target_needed = x->refit || (!cut && !r->inkling && m->composition->checkpoint_layout != CHECKPOINT_BOUND_TEXT_V1);
    // An approximate table has its own cache file: its key does not say how it was measured, and a full one stays.
    char *fast = NULL;
    const bool single = !r->inkling && knob("MODELC_MOE_SINGLE_WIDTH", 0);
    if (file && (single || cut)) {
        const char *share = getenv("MODELC_MOE_SINGLE_SAMPLE"), *least = getenv("MODELC_MOE_SINGLE_MIN");
        if (!share || !*share) share = "0.1";
        if (!least || !*least) least = "8";
        const size_t size = strlen(file) + strlen(share) + strlen(least) + 64;
        fast = checked_malloc(size);
        snprintf(fast, size, "%s.fast-%s-%s-rows%u", file, single ? share : "full", single ? least : "0",
                 cut ? knob("MODELC_MOE_SENS_ROWS", 0) : 0);
        file = fast;
    }
    x->targets_bytes = moe_sensitivity_cached(file, checkpoint, r, rows, x->heldout, x->options.weighting,
                                               x->options.prior, anchor4, x->domain_errors ? language : NULL,
                                               x->recover_domains, x->require_pooled, s,
                                               target_needed ? &x->targets : NULL);
    if (cut) free((uint32_t *)rows.ids), free(language);
    free(fast), free(boosted), free(hash);
    const double prefix = getenv("MODELC_MOE_PREFIX") ? atof(getenv("MODELC_MOE_PREFIX")) : 3.0 * (1 << 30);
    s->moe->streamed = (unsigned)fmin(r->model->experts, prefix / (r->model->layers * moe_unit_bytes(r->model, matrix_count(r->model), 3)));
    if (x->refit && x->targets) {
        x->options.targets = x->targets;
        x->options.target_values = x->targets_bytes / sizeof(float);
        if (r->inkling) {
            const size_t bytes = m->composition->run_count * sizeof(*m->composition->run);
            struct application *run = checked_malloc(bytes);
            memcpy(run, m->composition->run, bytes);
            x->options.target_run = run, x->options.target_applications = m->composition->run_count;
        }
    }
}

const struct expert_options *moe_options(struct moe_setup *x, const struct model *m, const unsigned *widths)
{
    if (!x || knob("MODELC_MOE_OLD", 0)) return NULL;  // MODELC_MOE_OLD=1: use a shared moment per layer for comparison
    x->options.bits = widths + matrix_count(m);
    return &x->options;
}

void moe_setup_close(struct moe_setup *x)
{
    if (x->targets) munmap(x->targets, x->targets_bytes);
    free((void *)x->options.target_run);
    free((uint32_t *)x->heldout.ids), free(x->language);
}

size_t widths_count(const struct model *m)
{
    return matrix_count(m) + (size_t)m->layers * m->experts;
}

double weight_budget(const struct model *m, double reduction, double budget, double *room)
{
    double dense = 0, vectors = 0, units = 0;
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const double elements = (double)tensor_elements(m->tensors + i);
        dense += 2 * elements;
        if (m->tensors[i].rank == 1) vectors += 2 * elements;
        if (m->tensors[i].rank == 2) units += 2.0 * m->tensors[i].shape[0];  // a matrix's FP16 row units
    }
    if (!budget) budget = dense * (100 - reduction) / 100;
    // FP16 vectors, the matrices' row units (2 bytes per row at every width, so quant_bytes leaves them out: 0.9 MB on
    // the 0.5B, which --budget overshot by), alignment between operands.
    *room = budget - vectors - units - 4.0 * m->tensor_count;
    return budget;
}

// The width options of a dense matrix: compact 3-6 bits, then the table format at 3 and 4, where the
// sensitivity pass measured it (a matrix whose rows are not whole 32-row panels has it at infinite KL).
enum { FORMAT_OPTIONS = QUANT_WIDTHS + TABLE_WIDTHS };
static unsigned option_width(unsigned o)
{
    return o < QUANT_WIDTHS ? o + QUANT_MIN_BITS : QUANT_TABLE | (o - QUANT_WIDTHS + TABLE_MIN_BITS);
}

// A matrix's predicted KL at a width of either format.
static double width_kl(const struct sensitivity *s, size_t i, unsigned width)
{
    return width & QUANT_TABLE ? s->table[i * TABLE_WIDTHS + (width & ~QUANT_TABLE) - TABLE_MIN_BITS]
                               : s->kl[i * QUANT_WIDTHS + width - QUANT_MIN_BITS];
}

// Widths under room bytes over the first `options` options (QUANT_WIDTHS: compact only; FORMAT_OPTIONS: both formats).
static unsigned *allocate_options(const struct sensitivity *s, double room, unsigned options)
{
    double *cost = checked_malloc(s->count * options * sizeof(double)), *bytes = checked_malloc(s->count * options * sizeof(double));
    for (size_t i = 0; i < s->count; ++i)
        for (unsigned o = 0; o < options; ++o)
            cost[i * options + o] = width_kl(s, i, option_width(o)), bytes[i * options + o] = quant_bytes(s->elements[i], option_width(o));
    unsigned *widths = checked_malloc(s->count * sizeof(unsigned));
    allocate(cost, bytes, s->count, options, room, widths);
    for (size_t i = 0; i < s->count; ++i) widths[i] = option_width(widths[i]);
    free(cost), free(bytes);
    return widths;
}

unsigned *allocate_widths(const struct sensitivity *s, double room)
{
    if (s->moe) return moe_allocate(s, room);
    return allocate_options(s, room, table_offered() ? FORMAT_OPTIONS : QUANT_WIDTHS);  // MODELC_TABLE=1: table widths too
}

// Whether a plan holds a format the table has no error for: the table widths, and mixed projections without a pair table.
static bool unmeasured_moe_format(const struct sensitivity *s, const unsigned *widths)
{
    const bool pairs = s->moe && s->moe->pairs;
    for (size_t i = 0; i < s->count; ++i)
        if (widths[i] & QUANT_TABLE || (widths[i] & EXPERT_PROJECTION_FORMAT_V1 && !pairs)) return true;
    return false;
}

unsigned fold_norms(const struct model *m, struct sensitivity *s, bool *folds)
{
    static const int members[2][3] = {{0, 1, 2}, {4, 5, -1}};  // q, k, v; gate, up
    unsigned count = 0;
    for (unsigned l = 0; l < m->layers; ++l)
        for (int ffn = 0; ffn < 2; ++ffn) {
            double change = 0;
            for (int k = 0; k < 3 && members[ffn][k] >= 0; ++k) {
                const size_t i = 1 + (size_t)l * LAYER_MATRICES + members[ffn][k];
                change += s->kl[i * QUANT_WIDTHS + SENSITIVITY_ANCHOR - QUANT_MIN_BITS] * (s->fold[i] - 1);
            }
            folds[2 * l + ffn] = change < 0;  // NAN (not foldable) compares false
            if (!folds[2 * l + ffn]) continue;
            ++count;
            for (int k = 0; k < 3 && members[ffn][k] >= 0; ++k) {
                const size_t i = 1 + (size_t)l * LAYER_MATRICES + members[ffn][k];
                for (unsigned b = 0; b < QUANT_WIDTHS; ++b) s->kl[i * QUANT_WIDTHS + b] *= s->fold[i];
            }
        }
    return count;
}

void apply_folds(struct reference *r, const bool *folds)
{
    r->folds = folds;  // a mapped reference folds each layer as it widens it
    for (unsigned l = 0; !r->mapped && l < r->model->layers; ++l)
        for (int ffn = 0; ffn < 2; ++ffn)
            if (folds[2 * l + ffn]) reference_fold(r, l, ffn);
}

double predicted_kl(const struct sensitivity *s, const unsigned *widths)
{
    if (s->moe) return unmeasured_moe_format(s, widths) ? NAN : moe_predicted(s, widths);
    double sum = 0;
    for (size_t i = 0; i < s->count; ++i) sum += width_kl(s, i, widths[i]);
    return sum;
}

unsigned *widths_for_kl(const struct sensitivity *s, double target, double *room)
{
    double lo = 0, hi = 0;
    if (s->moe) moe_range(s, &lo, &hi);
    else for (size_t i = 0; i < s->count; ++i)
        lo += quant_bytes(s->elements[i], QUANT_MIN_BITS), hi += quant_bytes(s->elements[i], QUANT_MAX_BITS);
    unsigned *widths = allocate_widths(s, hi);
    if (predicted_kl(s, widths) > target) return *room = hi, widths;  // even the widest misses: the gate will say so
    for (int i = 0; i < 40; ++i) {  // the smallest room whose allocation stays under the target
        const double mid = (lo + hi) / 2;
        free(widths);
        widths = allocate_widths(s, mid);
        if (predicted_kl(s, widths) <= target) hi = mid;
        else lo = mid;
    }
    free(widths);
    *room = hi;
    return allocate_widths(s, hi);
}

// A width in a widths file: a number (compact, 2-8; experts 2-4) or "t3" / "t4" (the table format, QUANT_TABLE | bits).
static bool width_value(const struct json *b, unsigned lo, unsigned hi, unsigned *width)
{
    if (b && b->type == JSON_NUMBER && b->number >= lo && b->number <= hi && b->number == (unsigned)b->number)
        return *width = (unsigned)b->number, true;
    if (b && b->type == JSON_STRING && (!strcmp(b->string, "t3") || !strcmp(b->string, "t4")))
        return *width = QUANT_TABLE | (unsigned)(b->string[1] - '0'), true;
    return false;
}

// version: the plan's expert_projection_version; a ternary matrix (width 1) needs version 2.
static unsigned expert_projection_width(const struct json *value, const char *path, size_t l, size_t e, unsigned version)
{
    unsigned gate, up, down;
    check(value->count == 3 && width_value(json_get(value, "gate"), 1, 4, &gate)
          && width_value(json_get(value, "up"), 1, 4, &up) && width_value(json_get(value, "down"), 1, 4, &down)
          && gate <= 4 && down <= 4 && gate == up,
          "%s: expert %zu.%zu requires 1–4 bit gate, up and down (1 is ternary), with matching gate/up widths", path, l, e);
    const unsigned format = expert_projection_v1(gate, down);
    check(version >= expert_projection_version(format) || !(format & EXPERT_PROJECTION_FORMAT_V1),
          "%s: expert %zu.%zu has a ternary projection, which needs expert_projection_version 2", path, l, e);
    return format;
}

// A width as a widths file writes it.
static const char *width_text(unsigned width)
{
    static char text[4][8];
    static unsigned at;
    char *t = text[at++ % 4];
    if (width == WIDTH_MX4) snprintf(t, 8, "\"mx4\"");
    else snprintf(t, 8, width & QUANT_TABLE ? "\"t%u\"" : "%u", width & ~QUANT_TABLE);
    return t;
}

unsigned *parse_widths(const struct model *m, const struct json *root, const char *file)
{
    const struct json *table = json_get(root, "bits");
    check(table && table->type == JSON_OBJECT, "%s has no \"bits\" object", file);
    const size_t count = matrix_count(m);
    unsigned *widths = checked_malloc(widths_count(m) * sizeof(unsigned));
    for (size_t i = 0; i < count; ++i) {
        char label[16];
        matrix_label(m, i, label);
        check(width_value(json_get(table, label), 2, 8, widths + i), "%s: no valid width for %s (2-8, \"t3\" or \"t4\")", file, label);
    }
    // MoE: "experts", per layer its experts' widths (2-4, 1 ternary, 0 pruned, "t3", "t4", "mx4": an MXFP4 source as it is,
    // WIDTH_MX4); without it each expert at its
    // layer's expert collection width.
    const struct json *experts = json_get(root, "experts");
    const struct json *projection_version = json_get(root, "expert_projection_version");
    if (projection_version)
        check(projection_version->type == JSON_NUMBER && (projection_version->number == 1 || projection_version->number == 2)
              && experts && moe_projection_supported(m),
              "%s: projection version 1 or 2 needs a supported stacked or split expert collection", file);
    if (experts && m->experts)
        check(experts->type == JSON_ARRAY && experts->count >= m->layers, "%s: incomplete expert width table", file);
    for (size_t l = 0; l < (m->experts ? m->layers : 0); ++l) {
        const struct op *moe;
        const size_t slot = calibrate_collection(m->composition, (unsigned)l, &moe);
        const struct json *row = experts ? experts->items + l : NULL;
        if (slot == SIZE_MAX) {  // a layer without experts (a dense FFN between MoE layers): no widths, null or []
            check(!row || row->type == JSON_NULL || (row->type == JSON_ARRAY && !row->count),
                  "%s: layer %zu has no expert collection", file, l);
            for (size_t e = 0; e < m->experts; ++e) widths[count + l * m->experts + e] = WIDTH_PRUNED;
            continue;
        }
        check(!row || (row->type == JSON_ARRAY && row->count == m->experts), "%s: incomplete expert widths for layer %zu", file, l);
        for (size_t e = 0; e < m->experts; ++e) {
            unsigned *width = widths + count + l * m->experts + e;
            const struct json *value = row ? row->items + e : NULL;
            if (!value) *width = widths[slot];
            else if (value->type == JSON_OBJECT) {
                check(projection_version, "%s: expert %zu.%zu needs expert_projection_version 1 (2 with a ternary matrix)", file, l, e);
                *width = expert_projection_width(value, file, l, e, (unsigned)projection_version->number);
            } else if (value->type == JSON_STRING && !strcmp(value->string, "mx4")) *width = WIDTH_MX4;  // checked by the fitter
            else check(width_value(value, 0, 4, width), "%s: no valid width for expert %zu.%zu", file, l, e);
        }
    }
    return widths;
}

unsigned *read_widths(const struct model *m, const char *file)
{
    char *text = read_text(file, NULL);
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root, "%s: %s", file, error);
    unsigned *widths = parse_widths(m, root, file);
    json_free(root);
    free(text);
    return widths;
}

// Structure against bits: lambda is the KL per byte of the cheapest bit to give back (one width less on one matrix);
// ratio gets, per layer and candidate, the candidate's KL per byte freed over lambda (< 1: it beats bits).
// Candidates are measured and reported. The runtime uses one FFN width for all layers;
// add removal to the lowering when a model shows a ratio below 1.
static double structure_ratios(const struct model *m, const unsigned *widths, const struct sensitivity *s, double *ratio)
{
    double lambda = INFINITY;
    for (size_t i = 0; i < s->count; ++i) {
        const unsigned b = widths[i];
        if (b <= QUANT_MIN_BITS || b & QUANT_TABLE) continue;  // the cheapest compact bit
        const double kl = s->kl[i * QUANT_WIDTHS + b - 1 - QUANT_MIN_BITS] - s->kl[i * QUANT_WIDTHS + b - QUANT_MIN_BITS];
        lambda = fmin(lambda, fmax(kl, 0) / (quant_bytes(s->elements[i], b) - quant_bytes(s->elements[i], b - 1)));
    }
    if (!isfinite(lambda) || lambda <= 0) lambda = NAN;
    for (unsigned l = 0; l < m->layers; ++l) {
        double layer = 0, ffn = 0;
        for (size_t k = 0; k < LAYER_MATRICES; ++k) {
            const size_t i = 1 + (size_t)l * LAYER_MATRICES + k;
            const double bytes = quant_bytes(s->elements[i], widths[i]);
            layer += bytes;
            if (k >= 4) ffn += bytes / 8;  // gate, up, down
        }
        ratio[l * STRUCTURE_CANDIDATES + STRUCTURE_LAYER] = s->structure[l * STRUCTURE_CANDIDATES + STRUCTURE_LAYER] / layer / lambda;
        ratio[l * STRUCTURE_CANDIDATES + STRUCTURE_FFN] = s->structure[l * STRUCTURE_CANDIDATES + STRUCTURE_FFN] / ffn / lambda;
    }
    return lambda;
}

// Replacement candidates of matrix i against bits, each below 1 when it beats them: sharing as KL per byte freed (the
// whole matrix) over lambda; low rank plus residual and the delta code as output error at equal bytes (measured at the
// anchor width) over that of bits.
static void replacement_ratios(const struct sensitivity *s, const unsigned *widths, double lambda, size_t i, double *shared,
                               double *low_rank, double *delta)
{
    *shared = s->shared[i] / quant_bytes(s->elements[i], widths[i]) / lambda;
    *low_rank = s->low_rank[i], *delta = s->delta[i];
}

// What the table format saves: the bytes of the compact-only widths whose predicted KL stays at that of widths (any
// formats), against those of widths. Both leave out the 2-byte row units. Returns the compact bytes.
static double compact_bytes_at(const struct sensitivity *s, const unsigned *widths, double *with)
{
    double target = predicted_kl(s, widths), lo = 0, hi = 0;
    *with = 0;
    for (size_t i = 0; i < s->count; ++i)
        *with += quant_bytes(s->elements[i], widths[i]), lo += quant_bytes(s->elements[i], QUANT_MIN_BITS),
            hi += quant_bytes(s->elements[i], QUANT_MAX_BITS);
    for (int k = 0; k < 40; ++k) {  // the smallest room whose compact allocation stays at the target
        const double mid = (lo + hi) / 2;
        unsigned *compact = allocate_options(s, mid, QUANT_WIDTHS);
        if (predicted_kl(s, compact) <= target) hi = mid;
        else lo = mid;
        free(compact);
    }
    unsigned *compact = allocate_options(s, hi, QUANT_WIDTHS);
    double total = 0;
    for (size_t i = 0; i < s->count; ++i) total += quant_bytes(s->elements[i], compact[i]);
    free(compact);
    return total;
}

// A candidate beats bits only below this ratio: the measurements are noisy at the 1% level, and a delta code with a
// near-zero scale is the matrix itself (ratio 0.998-1.00 on the 0.5B's v matrices).
static const double BEATS_BITS = 0.95;

static bool measured_structure(const struct model *m, const struct sensitivity *s)
{
    for (size_t i = 0; i < (size_t)m->layers * STRUCTURE_CANDIDATES; ++i)
        if (isfinite(s->structure[i])) return true;
    return false;
}

void structure_note(const struct model *m, const unsigned *widths, const struct sensitivity *s)
{
    if (table_offered()) {
        unsigned tables[TABLE_WIDTHS] = {0};
        double with_tables, compact = compact_bytes_at(s, widths, &with_tables);
        for (size_t i = 0; i < s->count; ++i)
            if (widths[i] & QUANT_TABLE) ++tables[(widths[i] & ~QUANT_TABLE) - TABLE_MIN_BITS];
        fprintf(stderr, "table format: %u matrices at 3 bits and %u at 4, %.2f MB of matrices; compact widths alone at the same "
                        "predicted KL: %.2f MB\n", tables[0], tables[1], with_tables / 1e6, compact / 1e6);
    }

    if (!measured_structure(m, s)) return;
    double *ratio = checked_malloc((size_t)m->layers * STRUCTURE_CANDIDATES * sizeof(double));
    const double lambda = structure_ratios(m, widths, s, ratio);
    double top[3] = {INFINITY, INFINITY, INFINITY};
    size_t at[3] = {0, 0, 0};
    for (size_t i = 0; i < s->count; ++i) {
        double r[3];
        replacement_ratios(s, widths, lambda, i, r, r + 1, r + 2);
        for (int k = 0; k < 3; ++k)
            if (isfinite(r[k]) && r[k] < top[k]) top[k] = r[k], at[k] = i;
    }
    if (isfinite(top[0]) && isfinite(top[1]) && isfinite(top[2]))
        fprintf(stderr, "candidates: sharing at best %.1fx the KL per byte of bits (%s); at equal bytes, low rank + quantized "
                    "residual %.2fx the error of bits (%s), delta code %.2fx (%s); %s\n", top[0], s->labels[at[0]], top[1],
            s->labels[at[1]], top[2], s->labels[at[2]], top[0] < BEATS_BITS || top[1] < BEATS_BITS || top[2] < BEATS_BITS ? "SOME WOULD BEAT BITS (not applied yet)" : "none beats bits");
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < (size_t)m->layers * STRUCTURE_CANDIDATES; ++i)
        if (isfinite(ratio[i]) && (best == SIZE_MAX || ratio[i] < ratio[best])) best = i;
    if (best != SIZE_MAX)
        fprintf(stderr, "structure: best candidate %s of layer %zu at %.1fx the KL per byte of bits; %s\n",
            best % STRUCTURE_CANDIDATES == STRUCTURE_LAYER ? "removal" : "FFN/8 pruning", best / STRUCTURE_CANDIDATES,
            ratio[best], ratio[best] < BEATS_BITS ? "IT WOULD BEAT BITS (not applied: no lowering for it yet)" : "none applied");
    free(ratio);
}

static void report_number(FILE *out, double value, int precision)
{
    if (isfinite(value)) fprintf(out, "%.*g", precision, value);
    else fputs("null", out);
}

void widths_json(FILE *out, const struct model *m, const unsigned *widths, const struct sensitivity *s)
{
    const size_t count = matrix_count(m);
    unsigned counts[QUANT_TABLE + 9] = {0};  // compact 2-8, table QUANT_TABLE | 3, 4
    for (size_t i = 0; i < count; ++i) ++counts[widths[i]];
    if (m->tokenizer_source) {
        fputs("\"tokenizer\": ", out);
        tokenizer_profile_json(out, &m->tokenizer_source->profile);
        fputs(",\n ", out);
    }
    fputs("\"width_counts\": {", out);
    for (unsigned b = 2, first = 1; b <= QUANT_TABLE + 8; ++b)
        if (counts[b]) fprintf(out, "%s\"%s%u\": %u", first ? "" : ", ", b & QUANT_TABLE ? "t" : "", b & ~QUANT_TABLE, counts[b]), first = 0;
    fputs("},\n \"bits\": {", out);
    char label[16];
    for (size_t i = 0; i < count; ++i) matrix_label(m, i, label), fprintf(out, "%s\"%s\": %s", i ? ", " : "", label, width_text(widths[i]));
    fputs("}", out);
    if (m->experts) {
        unsigned experts[5] = {0}, tables = 0, projected = 0, ternary_projected = 0, mx4 = 0;
        for (size_t i = count; i < widths_count(m); ++i) {
            if (widths[i] == WIDTH_MX4) ++mx4;
            else if (widths[i] & EXPERT_PROJECTION_FORMAT_V1) ++projected, ternary_projected += expert_has_ternary(widths[i]);
            else if (widths[i] & QUANT_TABLE) ++tables;
            else ++experts[widths[i]];
        }
        fputs(",\n \"expert_width_counts\": {", out);
        for (unsigned b = 0; b < 2; ++b) if (experts[b]) fprintf(out, "\"%u\": %u, ", b, experts[b]);
        if (tables) fprintf(out, "\"table\": %u, ", tables);
        if (mx4) fprintf(out, "\"mx4\": %u, ", mx4);
        if (projected > ternary_projected) fprintf(out, "\"projection_v1\": %u, ", projected - ternary_projected);
        if (ternary_projected) fprintf(out, "\"projection_v2\": %u, ", ternary_projected);
        fprintf(out, "\"2\": %u, \"3\": %u, \"4\": %u},\n ", experts[2], experts[3], experts[4]);
        if (projected) fprintf(out, "\"expert_projection_version\": %u,\n ", ternary_projected ? EXPERT_PROJECTION_FORMAT_V2 : 1u);
        fputs("\"experts\": [", out);
        for (size_t l = 0; l < m->layers; ++l) {
            fputs(l ? ",\n  [" : "\n  [", out);
            for (size_t e = 0; e < m->experts; ++e) {
                const unsigned b = widths[count + l * m->experts + e];
                if (e) fputs(", ", out);
                if (b & EXPERT_PROJECTION_FORMAT_V1)
                    fprintf(out, "{\"gate\": %u, \"up\": %u, \"down\": %u}", expert_gate_width(b), expert_gate_width(b), expert_down_width(b));
                else fputs(width_text(b), out);
            }
            fputc(']', out);
        }
        fputc(']', out);
        if (s && s->moe && !unmeasured_moe_format(s, widths)) moe_projection_json(out, s, widths), moe_json(out, s, widths);
        return;
    }
    if (!s) return;
    fputs(",\n \"sensitivity_kl\": {", out);
    for (size_t i = 0; i < s->count; ++i) {
        fprintf(out, "%s\n  \"%s\": {", i ? "," : "", s->labels[i]);
        for (unsigned b = QUANT_MIN_BITS; b <= QUANT_MAX_BITS; ++b) {
            fprintf(out, "%s\"%u\": ", b > QUANT_MIN_BITS ? ", " : "", b);
            report_number(out, s->kl[i * QUANT_WIDTHS + b - QUANT_MIN_BITS], 9);
        }
        fputc('}', out);
    }
    if (table_offered()) {  // MODELC_TABLE=1: what the table widths save at the same predicted KL
        double with_tables, compact = compact_bytes_at(s, widths, &with_tables);
        fprintf(out, "},\n \"table_format\": {\"matrix_bytes\": %.0f, \"compact_bytes_same_kl\": %.0f, \"table_kl\": {", with_tables, compact);
        for (size_t i = 0; i < s->count; ++i) {
            fprintf(out, "%s\"%s\": [", i ? ", " : "", s->labels[i]);
            report_number(out, s->table[i * TABLE_WIDTHS], 6), fputs(", ", out), report_number(out, s->table[i * TABLE_WIDTHS + 1], 6);
            fputc(']', out);
        }
        fputc('}', out);
    }
    fputs("},\n \"heldout_error_ratio\": {", out);  // held-out over calibration output error, at the anchor width
    for (size_t i = 0, first = 1; i < s->count; ++i)
        if (isfinite(s->heldout[i])) fprintf(out, "%s\"%s\": %.3g", first ? "" : ", ", s->labels[i], s->heldout[i]), first = 0;
    if (!measured_structure(m, s)) {
        fputc('}', out);
        return;
    }
    double *ratio = checked_malloc((size_t)m->layers * STRUCTURE_CANDIDATES * sizeof(double));
    const double lambda = structure_ratios(m, widths, s, ratio);
    fputs("},\n \"replacements\": {", out);
    for (size_t i = 0, first = 1; i < s->count; ++i) {
        double r[3];
        replacement_ratios(s, widths, lambda, i, r, r + 1, r + 2);
        if (!isfinite(r[0]) && !isfinite(r[1]) && !isfinite(r[2])) continue;
        fprintf(out, "%s\n  \"%s\": {\"shared_vs_bits\": ", first ? "" : ",", s->labels[i]);
        report_number(out, r[0], 3);
        fputs(", \"low_rank_vs_bits\": ", out);
        report_number(out, r[1], 3);
        fputs(", \"delta_vs_bits\": ", out);
        report_number(out, r[2], 3);
        fputc('}', out);
        first = 0;
    }
    fputs("},\n \"structure\": {\"bits_kl_per_mb\": ", out);
    report_number(out, lambda * 1e6, 6);
    fputs(", \"applied\": \"none\", \"layers\": [", out);
    for (unsigned l = 0; l < m->layers; ++l) {
        size_t i = l * STRUCTURE_CANDIDATES;
        fprintf(out, "%s\n  {\"removed_kl\": ", l ? "," : "");
        report_number(out, s->structure[i], 6);
        fputs(", \"removed_vs_bits\": ", out);
        report_number(out, ratio[i], 3);
        fputs(", \"ffn_eighth_kl\": ", out);
        report_number(out, s->structure[i+1], 6);
        fputs(", \"ffn_eighth_vs_bits\": ", out);
        report_number(out, ratio[i+1], 3);
        fputc('}', out);
    }
    fputs("]}", out);
    free(ratio);
}

static void attempt_files(const char *work, int attempt, char *schedule, char *weights, size_t size)
{
    snprintf(schedule, size, "%s/schedule.%d.h", work, attempt), snprintf(weights, size, "%s/weights.%d.bin", work, attempt);
}

static void keep_build_file(const char *from, const char *directory, const char *name)
{
    char *to = path_join(directory, name);
    check(renamex_np(from, to, RENAME_EXCL) == 0, "compile: cannot move %s to %s: %s", from, to, strerror(errno));
    free(to);
}

// The gate's NLL gap over the languages, each scaled by its weight (0: not served, left out).
static double worst_gap(const double *gap, const double *weight)
{
    double worst = -INFINITY;
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (weight[lang] > 0) {
            check(isfinite(gap[lang]), "compile: non-finite gap for %s", language_names[lang]);
            worst = fmax(worst, gap[lang] * weight[lang]);
        }
    return worst;
}

static double quality_weight(unsigned served, int focus, int lang)
{
    return !(served >> lang & 1) ? 0 : focus >= 0 && focus != lang ? 1 / FOCUS_SLACK : 1;
}

void open_reference(struct reference *r, const struct model *m, bool whole)
{
    if (!whole) {
        reference_map(r, m);
        return;
    }
    reconstruct_check(m);  // whole: for --reconstruct, before hours of quantization
    reference_open(r, m);
    model_drop_pages(m);  // widened: the FP32 copy is what the stages read
}

void compile_loop_variant(struct model *m, struct reference *r, const struct compile_options *o)
{
    const unsigned original = m->composition->loop.passes;
    if (!o->loop_passes || o->loop_passes == original) return;
    reference_close(r);
    composition_set_loop_passes(m->composition, o->loop_passes);
    open_reference(r, m, o->reconstruct);
    fprintf(stderr, "loop: calibrating %u passes against the checkpoint's %u-pass baseline\n", o->loop_passes, original);
}

static void gate_teacher_json(FILE *out, struct gate_teacher teacher)
{
    fprintf(out, "\"gate_teacher\": {\"teacher_source\": \"%s\", \"teacher_rows_scored_per_language\": %zu}",
            teacher.source, teacher.rows_scored_per_language);
}

static unsigned fitted_router_count(const struct quantized_model *q)
{
    unsigned fitted = 0;
    for (unsigned l = 0; q->routers && l < q->values.model->layers; ++l) fitted += q->routers[l] != NULL;
    return fitted;
}

static char *pin_native_qsa(bool indexed)
{
    const char *before = getenv("MODEL_QSA");
    char *saved = before ? checked_strdup(before) : NULL;
    check(setenv("MODEL_QSA", indexed ? "1" : "0", 1) == 0, "cannot pin the verifier's QSA mode");
    return saved;
}

static void restore_native_qsa(char *saved)
{
    check((saved ? setenv("MODEL_QSA", saved, 1) : unsetenv("MODEL_QSA")) == 0, "cannot restore MODEL_QSA");
    free(saved);
}

struct native_gate_run {
    struct panels panels;
    struct gate *measurements;
    struct gate_teacher teacher;
    struct tokenizer_profile codec;
    const char *teacher_pin, *report_pin;
    bool indexed_reference;
};

static int gate_evaluate(const struct compile_options *o, const char *binary, struct native_gate_run *run)
{
    struct gate *gate = run->measurements;
    const unsigned served = run->panels.mask;
    check(o->focus < 0 || (served >> o->focus & 1), "--focus: choose an evaluated domain");
    char *scratch = path_join(compiler_tmpdir(), "modelc-gate-XXXXXX");
    const int fd = mkstemp(scratch);
    check(fd >= 0, "gate: cannot make a scratch file");
    close(fd);
    char *saved_qsa = run->indexed_reference ? pin_native_qsa(true) : NULL;
    const double limit = log1p(o->quality / 100);
    bool passed = true;
    for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
        gate_native(gate, &run->panels, binary, scratch, side, false, limit);
        double gaps[LANGUAGES] = {0}, error;
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            double weight = quality_weight(served, o->focus, lang);
            if (!weight) continue;
            gaps[lang] = gate_gap(gate, lang, side, &error);
            passed = passed && gaps[lang] * weight <= limit;
        }
        fprintf(stderr, "gate: %s, native perplexity: %s; KL, top-1:", side == GATE_PREFILL ? "prefill" : "decode", gaps_text(gaps, served));
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            double agree, kl = served >> lang & 1 ? gate_kl(gate, lang, side, &agree) : 0;
            if (served >> lang & 1) fprintf(stderr, " %s %.4f %.1f%%", language_names[lang], kl, 100 * agree);
        }
        fputc('\n', stderr);
    }
    if (run->indexed_reference) restore_native_qsa(saved_qsa);
    fputc('{', stdout);
    gate_json(stdout, gate, QUALITY_Z);
    fputs(", ", stdout);
    gate_teacher_json(stdout, run->teacher);
    if (o->gate_rows || run->teacher_pin) {
        struct workload_cohorts cohorts;
        workload_cohort_hash(&run->panels, (struct rows){0}, NULL, &cohorts);
        fprintf(stdout, ", \"gate_input_ids_sha256\":\"%s\"", cohorts.gate);
    } else if (run->codec.fingerprint[0]) {
        fputs(", \"tokenizer\": ", stdout);
        tokenizer_profile_json(stdout, &run->codec);
    }
    if (run->teacher_pin)
        fprintf(stdout, ", \"gate_provenance\":{\"teacher_sha256\":\"%.64s\",\"candidate_report_sha256\":\"%.64s\"}",
                run->teacher_pin, run->report_pin);
    fputs("}\n", stdout);
    fprintf(stderr, "gate: %s\n", passed ? "inside the gate" : "OVER the gate");
    remove(scratch), free(scratch), free(gate);
    panels_close(&run->panels);
    return passed ? 0 : 2;
}

// MODELC_LAYERS: use a layer-limited MoE slice in quantize, lower, hidden, bits, compile and gate (the gate teacher
// included, keyed on the layer count).
void model_cut(struct model *m)
{
    const char *layers = getenv("MODELC_LAYERS");
    if (layers && m->experts) {
        check(atoi(layers) > 0 && (unsigned)atoi(layers) <= m->layers, "MODELC_LAYERS: 1 to %u", m->layers);
        m->layers = (unsigned)atoi(layers);
        composition_cut(m->composition, m->layers);
        if (m->ple) {
            ple_manifest_cut(m->ple, m->layers);
            if (!m->ple->layer_count) {
                ple_manifest_free(m->ple);
                free(m->ple);
                m->ple = NULL;
            }
        }
    }
}

static int gate_command(const struct compile_options *o, const char *binary, const char *export_path)
{
    if (export_path) {
        struct stat st;
        check(lstat(export_path, &st) < 0 && errno == ENOENT, "gate-teacher: %s must be a new file", export_path);
        check(!getenv("MODELC_REFERENCE_CACHE_FROM"), "gate-teacher: export requires a fresh checkpoint reference");
        check(!getenv("MODELC_ROPE_SCALING"), "gate-teacher: the original reference requires MODELC_ROPE_SCALING to be unset");
    }
    struct model m;
    model_open(&m, o->model);
    model_cut(&m);
    check(!export_path || !m.context || m.context >= PANEL_LENGTH,
          "gate-teacher: checkpoint context is shorter than the full gate rows");
    const unsigned served = languages_served(&m, o->languages);
    check(o->focus < 0 || (served >> o->focus & 1), "--focus: choose an evaluated domain");
    struct native_gate_run run = {.measurements = checked_malloc(sizeof(struct gate)),
                                  .indexed_reference = m.composition->indexed_attention};
    if (o->gate_rows) {
        const unsigned readout = m.composition->readout;
        panels_open_gate_ids(&run.panels, o->gate_rows, served, readout < m.vocab ? readout : m.vocab);
    }
    struct reference r;
    reference_map(&r, &m);
    char (*hash)[65] = checked_malloc(m.file_count * sizeof(*hash));
    for (size_t i = 0; i < m.file_count; ++i) sha256_mapped(m.files[i], hash[i]);
    if (!o->gate_rows) panels_open_model(&run.panels, &m, o->corpora, served, true);
    if (m.tokenizer_source) run.codec = m.tokenizer_source->profile;
    // The gate teacher uses the source's full vocabulary. The binary applies its own compiled readout mask.
    const char (*identity)[65] = (const char (*)[65])hash;
    run.teacher = gate_reference(run.measurements, &run.panels, &r, identity, export_path ? NULL : RUNTIME_DIR "/../build/cache");
    if (export_path) {
        char digest[65];
        gate_teacher_export(export_path, run.measurements, &run.panels, &r, identity, digest);
        printf("{\"teacher_sha256\":\"%s\",\"teacher_rows_scored_per_language\":%zu}\n",
               digest, run.teacher.rows_scored_per_language);
    }
    reference_close(&r);
    model_close(&m);
    free(hash);
    if (export_path) {
        panels_close(&run.panels);
        free(run.measurements);
        return 0;
    }
    return gate_evaluate(o, binary, &run);
}

int gate_binary(const struct compile_options *o, const char *binary)
{
    return gate_command(o, binary, NULL);
}

int gate_export_teacher(const struct compile_options *o, const char *path)
{
    return gate_command(o, NULL, path);
}

int gate_pinned_teacher(const struct compile_options *o, const char *binary, const char *teacher_pin, const char *report_pin)
{
    struct native_gate_run run = {.measurements = checked_malloc(sizeof(struct gate)), .teacher = {"pinned_export", 0},
                                  .teacher_pin = teacher_pin, .report_pin = report_pin};
    const char *staged = gate_detached_open(run.measurements, &run.panels, teacher_pin, report_pin, binary);
    const int status = gate_evaluate(o, staged, &run);
    gate_detached_close();
    return status;
}

// Wall time includes waits, so a slow calibration or gate is visible in a monitored build.
static void stage_time(const char *stage, double *start)
{
    const double now = seconds();
    fprintf(stderr, "time: %s %.2f s\n", stage, now - *start);
    *start = now;
}

static char *pending_package;
static const char *package_files[] = {"model", "model.hot", "reference", "report.json", "score.ids", "score.ids.top", "moments.f32",
                                      "tekken.json", "tokenizer.json", "LICENSE.md"};

static void discard_package(void)
{
    if (!pending_package) return;
    for (size_t i = 0; i < sizeof(package_files)/sizeof(*package_files); ++i) {
        char *path = path_join(pending_package, package_files[i]);
        unlink(path);
        free(path);
    }
    rmdir(pending_package);
    temp_dir_forget(pending_package);
    free(pending_package);
    pending_package = NULL;
}

static size_t hybrid_allocate(struct hybrid_plan *p, size_t budget)
{
    allocate(p->cost, p->bytes, p->count, HYBRID_OPTIONS, budget-p->fixed, p->choice);
    p->payload = p->fixed;
    for (size_t i = 0; i < p->count; ++i) p->payload += (size_t)p->bytes[i*HYBRID_OPTIONS+p->choice[i]];
    check(p->payload <= budget, "compile: invalid allocation");
    return p->payload;
}

static void clear_candidate(const char *binary, const char *hot)
{
    check(!unlink(binary) && !unlink(hot), "compile: cannot remove staged candidate");
}

static struct score_cache score_cache_open(const struct hybrid_plan *plan, const struct panels *panels,
                                          const char *binary, const struct search_cohort *cohort)
{
    struct score_cache cache = {.fd=-1, .source=plan};
    char ids[6][65] = {0}, key[65];
    memcpy(ids[0], plan->checkpoint, 65);
    memcpy(ids[1], plan->layout, 65);
    sha256_file(binary, ids[2]);
    if (!local_reference_id(ids[3]) || !reference_settings_id(ids[4])) return cache;
    memcpy(ids[5], cohort->ids, 65);
    sha256_bytes((const uint8_t *)ids, sizeof(ids), key);
    snprintf(cache.search, sizeof(cache.search), "routes-%s.bin", key);
    struct workload_cohorts cohorts;
    workload_cohort_hash(panels, (struct rows){0}, NULL, &cohorts);
    memcpy(ids[5], cohorts.gate, 65);
    sha256_bytes((const uint8_t *)ids, sizeof(ids), key);
    snprintf(cache.gate, sizeof(cache.gate), "teacher-%s.bin", key);
    const char *dir = calibrate_cache ? calibrate_cache : RUNTIME_DIR "/../build/cache";
    mkdir(dir, 0700);
    cache.fd = open(dir, O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    check(cache.fd >= 0 || !calibrate_cache, "compile: cannot open cache %s", dir);
    return cache;
}

static void fit_inputs(struct hybrid_plan *plan, const struct compile_options *o, const char *source,
                       const char *work, const char *dir, struct workload_cohorts *cohorts)
{
    if (!plan->fits) return;
    check(plan->fits == plan->routed && plan->experts && !(plan->fits%(2*plan->experts)), "compile: invalid fit layout");
    size_t per[LANGUAGES];
    for (unsigned i = 0; i < LANGUAGES; ++i) per[i] = knob("MODELC_MOE_ROWS", MOE_ROWS);
    struct tokenizer *codec = tokenizer_open(o->model);
    uint8_t *language;
    struct rows rows = moe_calibration_rows(codec, MOE_ROW, o->corpora, per, NULL, &language);
    tokenizer_close(codec);
    workload_cohort_hash(&(struct panels){0}, rows, language, cohorts);
    free(language);
    FILE *f = fopen(work, "wx");
    check(f, "compile: cannot create calibration inputs");
    for (size_t i = 0; i < rows.count; ++i) {
        fprintf(f, "%zu", rows.length);
        for (size_t j = 0; j < rows.length; ++j) fprintf(f, " %u", rows.ids[i*rows.length+j]);
        fputc('\n', f);
    }
    check(!ferror(f) && !fclose(f), "compile: cannot write calibration inputs");
    free((void *)rows.ids);
    char *file = path_join(dir, "moments.f32");
    char output[strlen(file)+sizeof("MODELC_FIT_MOMENTS=")], count[64];
    snprintf(output, sizeof(output), "MODELC_FIT_MOMENTS=%s", file);
    snprintf(count, sizeof(count), "MODEL_SCORE_ROWS=%zu", rows.count);
    fprintf(stderr, "compile: calibrating %zu expert projections on %zu training rows\n", plan->fits, rows.count);
    run_program((const char *const[]){"/usr/bin/env", "-u", "MODELC_NATIVE_ROWS", "-u", "MODELC_WRITE_TOP", count, output,
                                      "MODEL_SCORE_PROGRESS=1", "MODEL_BATCH=8", source, "score", o->model, NULL}, work, NULL);
    check(!unlink(work), "compile: cannot remove calibration inputs");
    struct mapped data = map_file(file);
    const size_t block = QUANT_GROUP*QUANT_GROUP;
    check(data.size == plan->fits*block*sizeof(float), "compile: invalid moment count");
    plan->moments = memcpy(checked_malloc(data.size), data.data, data.size);
    unmap_file(data);
    check(!unlink(file), "compile: cannot remove calibration moments");
    free(file);
    // Pool within the same layer and projection. Unseen experts must never be fitted against a zero moment.
    for (size_t first = 0; first < plan->fits; first += 2*plan->experts)
        for (unsigned side = 0; side < 2; ++side) {
            double pool[QUANT_GROUP*QUANT_GROUP] = {0};
            for (size_t e = 0; e < plan->experts; ++e) {
                float *h = plan->moments+(first+2*e+side)*block;
                for (size_t j = 0; j < block; ++j) pool[j] += h[j];
            }
            double trace = 0;
            for (size_t j = 0; j < QUANT_GROUP; ++j) trace += pool[j*(QUANT_GROUP+1)];
            check(isfinite(trace), "compile: invalid calibration moment");
            for (size_t e = 0; e < plan->experts; ++e) {
                float *h = plan->moments+(first+2*e+side)*block;
                for (size_t j = 0; j < block; ++j)
                    h[j] += trace ? pool[j]*MOE_PRIOR/(rows.count*(rows.length-1)) : (j%(QUANT_GROUP+1) == 0);
            }
        }
}

static void hybrid_search(const struct compile_options *o, const char *dir, const char *binary)
{
    char *source = path_join(dir, "reference"), *hot = path_join(dir, "model.hot"), *path = path_join(dir, "report.json");
    double stage = seconds();
    char *work = path_join(dir, "score.ids");
    struct panels panels;
    panels_open(&panels, o->model, o->corpora, LANGUAGES_ALL);
    struct hybrid_plan plan = {0};
    hybrid_schedule(o->model, source, HYBRID_SOURCE, false, 0, &plan);
    size_t ceiling = plan.maximum;
    if (o->budget && o->budget < ceiling) ceiling = (size_t)o->budget;
    check(plan.count && ceiling >= plan.minimum, "compile: need at least %zu weight bytes", plan.minimum);
    struct statfs disk;
    check(!statfs(dir, &disk) && (double)disk.f_bavail*disk.f_bsize >= ceiling,
          "compile: insufficient staging space for up to %zu bytes, use --budget to cap weights", ceiling);
    struct workload_cohorts cohorts = {0};
    fit_inputs(&plan, o, source, work, dir, &cohorts);
    hybrid_fit_costs(&plan);
    if (plan.fits) stage_time("reference preparation and GPTQ calibration", &stage);
    plan.choice = checked_malloc(plan.count*sizeof(*plan.choice));
    unsigned *winner = checked_malloc(plan.count*sizeof(*winner));
    struct quality reference = {0}, scores;
    fprintf(stderr, "compile: scoring source on %d search rows\n", PANELS*PANEL_ROWS*LANGUAGES);
    struct mapped_routes routes = {.experts = plan.routed/2};
    routes.counts = calloc(LANGUAGES*(routes.experts+1), sizeof(unsigned));
    check(routes.counts && plan.routed%2 == 0, "compile: invalid expert profile");
    struct search_cohort cohort;
    search_cohort_hash(&panels, 0, &cohort);
    struct score_cache cache = score_cache_open(&plan, &panels, source, &cohort);
    stage_time("reference preparation", &stage);
    mapped_search(source, o->model, &panels, &reference, &routes, &cache);
    stage_time("reference search and routes", &stage);
    // Use the most exposed domain so a specialist is not averaged away. Keep a prior for unseen experts.
    const double tokens = PANELS*PANEL_ROWS*(PANEL_LENGTH-1);
    for (size_t i = 0; i < plan.count; ++i) if (plan.expert[i]) {
        unsigned peak = 0;
        for (size_t lang = 0; lang < LANGUAGES; ++lang) {
            unsigned uses = routes.counts[lang*routes.experts+plan.expert[i]-1];
            if (uses > peak) peak = uses;
        }
        double exposure = (peak+DOMAIN_PRIOR_ROUTES)/(tokens+DOMAIN_PRIOR_ROUTES);
        for (unsigned j = 0; j < HYBRID_OPTIONS; ++j) plan.cost[i*HYBRID_OPTIONS+j] *= exposure;
    }
    free(routes.counts);
    free(plan.expert);
    plan.expert = NULL;

    // Search only on the disjoint search panels. Retain the winning allocation, never two payloads.
    FILE *report = fopen(path, "wx");
    check(report, "compile: cannot create report");
    fprintf(report, "{\"calibration_input_ids_sha256\":\"%s\",\"gptq_options\":%zu,", cohorts.calibration, plan.fits);
    fprintf(report, "\"checkpoint_sha256\":\"%s\",\"budget_bytes\":%zu,\"search_input_ids_sha256\":\"%s\",\"profiled_experts\":%zu,\"attempts\":[",
            plan.checkpoint, ceiling, cohort.ids, routes.experts);
    const double limit = log1p(o->quality/100), aim = fmax(0, limit-QUALITY_MARGIN);
    double weight[LANGUAGES];
    for (int lang = 0; lang < LANGUAGES; ++lang) weight[lang] = quality_weight(panels.mask, o->focus, lang);
    size_t lo = plan.minimum, hi = ceiling, best = 0, current = 0, selected = 0;
    for (int attempt = 1; attempt <= QUALITY_ATTEMPTS; ++attempt) {
        size_t budget = attempt == QUALITY_ATTEMPTS && !best ? hi : lo+(hi-lo)/2;
        size_t bytes = hybrid_allocate(&plan, budget);
        if (best && bytes < best && 100*(1-(double)bytes/best) < o->stop) break;
        if (bytes == current) {
            if (best || budget >= hi) break;
            lo = budget+1;
            continue;
        }
        if (current) clear_candidate(binary, hot);
        current = bytes;
        fprintf(stderr, "compile: attempt %d, %zu aligned weight bytes\n", attempt, bytes);
        hybrid_schedule(o->model, binary, HYBRID_MIXED, true, 0, &plan);
        stage_time("pack and link", &stage);
        native_quality(&scores, &reference, &panels, binary, work);
        stage_time("native search", &stage);
        double gaps[LANGUAGES];
        fprintf(report, "%s{\"weights_bytes\":%zu,\"gap_nats\":{", attempt == 1 ? "" : ",", plan.payload);
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            gaps[lang] = quality_gap(&scores, lang);
            check(isfinite(gaps[lang]), "compile: invalid search score");
            fprintf(report, "%s\"%s\":%.12g", lang ? "," : "", language_names[lang], gaps[lang]);
        }
        check(fputs("}}", report) >= 0 && !fflush(report), "compile: cannot record search result");
        fprintf(stderr, "compile: %s\n", gaps_text(gaps, LANGUAGES_ALL));
        const double worst = worst_gap(gaps, weight);
        if (worst <= aim) {
            best = bytes;
            selected = plan.payload;
            memcpy(winner, plan.choice, plan.count*sizeof(*winner));
            if (bytes <= lo || worst >= QUALITY_CLOSE*aim) break;
            hi = bytes-1;
        } else {
            if (budget >= hi) break;
            lo = budget+1;
        }
    }
    check(best, "compile: no allocation passed the search panels within %zu bytes", ceiling);
    if (current != best) {
        clear_candidate(binary, hot);
        memcpy(plan.choice, winner, plan.count*sizeof(*winner));
        plan.payload = best;
        hybrid_schedule(o->model, binary, HYBRID_MIXED, true, 0, &plan);
    }
    free(winner);
    fprintf(report, "],\"weights_bytes\":%zu,\"gate\":", selected);
    fprintf(stderr, "compile: verifying selected package on held-out prefill and decode rows\n");
    hybrid_check_source(&plan);
    int status = mapped_gate_panels(o->model, source, binary, &panels, o->quality, QUALITY_Z, report, work, &cache);
    stage_time("quality gate", &stage);
    hybrid_check_source(&plan);
    hybrid_close_source(&plan);
    if (cache.fd >= 0) close(cache.fd);
    free(work);
    fputs("}\n", report);
    check(!ferror(report) && !fclose(report), "compile: cannot write report");
    if (status) {
        char *failure = read_text(path, NULL);
        fail("compile: failed quality gate: %s", failure);
    }
    check(!unlink(source), "compile: cannot remove staged reference");
    panels_close(&panels);
    free(plan.moments);
    free(plan.cost);
    free(plan.bytes);
    free(plan.choice);
    free(source);
    free(hot);
    free(path);
}

static void hybrid_package(const struct compile_options *o)
{
    check(!file_exists(o->output), "compile: package already exists");
    char *dir = path_sibling(o->output, ".package-XXXXXX");
    check(mkdtemp(dir), "compile: cannot create package staging directory");
    pending_package = dir;
    check(!atexit(discard_package), "compile: cannot register package cleanup");
    temp_dir_remove_on_signal(dir);
    for (size_t i = 7; i < sizeof(package_files)/sizeof(*package_files); ++i) {
        char *src = path_join(o->model, package_files[i]), *dst = path_join(dir, package_files[i]);
        if (file_exists(src)) check(!copyfile(src, dst, NULL, COPYFILE_DATA|COPYFILE_EXCL), "cannot copy %s", src);
        free(src);
        free(dst);
    }
    char *binary = path_join(dir, "model");
    if (o->source_weights) hybrid_schedule(o->model, binary, o->hybrid_mode, true, o->expert_rms, NULL);
    else hybrid_search(o, dir, binary);
    free(binary);
    check(!renamex_np(dir, o->output, RENAME_EXCL), "compile: cannot publish package: %s", strerror(errno));
    temp_dir_forget(dir);
    free(dir);
    pending_package = NULL;
}

static char *pending_work;

static void discard_work(void)
{
    if (!pending_work) return;
    removefile(pending_work, NULL, REMOVEFILE_RECURSIVE);
    temp_dir_forget(pending_work);
    pending_work = NULL;
}

static void check_destination(const char *path)
{
    check(*path, "compile: empty destination");
    char *parent = path_sibling(path, ".");
    struct stat st;
    if (!stat(path, &st))  // a device such as /dev/null too
        check(!S_ISDIR(st.st_mode) && !access(path, W_OK), "compile: cannot write %s", path);
    else check(errno == ENOENT && !access(parent, W_OK | X_OK), "compile: cannot write %s: %s", path, strerror(errno));
    free(parent);
}

int compile_model(const struct compile_options *o)
{
    if (o->source_weights) {
        if (o->standalone) hybrid_package(o);
        else hybrid_schedule(o->model, o->output, o->hybrid_mode, false, o->expert_rms, NULL);
        return 0;
    }
    if (o->side_search) {
        hybrid_package(o);
        return 0;
    }
    const double started = seconds();
    double stage = started;
    const bool sample = o->verification == COMPILE_VERIFY_SAMPLE, search = o->verification == COMPILE_VERIFY_SEARCH;
    struct model m;
    model_open(&m, o->model);
    model_cut(&m);
    compile_options_check(&m, o);
    lower_check(&m);
    check(m.composition->checkpoint_layout != CHECKPOINT_BOUND_TEXT_V1 || m.context >= PANEL_LENGTH,
          "compile: the %u-position scope cannot score %u-token panels; use lower with explicit widths", m.context, PANEL_LENGTH);
    check(!o->domain_alloc || (m.experts && !o->bits), "--domain-alloc on: requires MoE width allocation without --bits");
    composition_check_loop_passes(m.composition, o->loop_passes);
    unsigned *widths = o->bits ? read_widths(&m, o->bits) : NULL;
    bool projected_experts = false;
    for (size_t i = matrix_count(&m); widths && i < widths_count(&m); ++i)
        projected_experts |= (widths[i] & EXPERT_PROJECTION_FORMAT_V1) != 0;
    if (projected_experts)
        fputs("compile: mixed expert projections run on NEON or SME, not Metal; their sensitivity is unmeasured\n", stderr);
    struct target target;
    stage = seconds();
    target_load(&target, o->target);
    stage_time("target profile", &stage);
    fprintf(stderr, "compile: target %s, -mcpu=%s (%s)\n", target.name, target.cpu, target.source);
    if (o->keep_build)
        check(!mkdir(o->keep_build, 0700) || (errno == EEXIST && !rmdir(o->keep_build) && !mkdir(o->keep_build, 0700)),
              "compile: cannot create --keep-build directory %s: %s",
              o->keep_build, strerror(errno));
    const size_t report_length = strlen(o->output) + sizeof(".json");
    char *report_path = checked_malloc(report_length);
    snprintf(report_path, report_length, "%s.json", o->output);
    check_destination(o->output);
    check_destination(o->report ? o->report : report_path);
    const unsigned checkpoint_passes = m.composition->loop.passes;
    const bool from_quality = !o->budget && !o->reduction && !o->bits;
    check(!m.experts || !from_quality, "compile: a MoE model takes --budget, --reduction or --bits (an attempt is hours of "
                                       "quantization and an expert file of gigabytes)");
    double room, budget = weight_budget(&m, o->reduction, o->budget, &room), dense = 0;
    const size_t ple_bytes = ple_bundle_bytes(m.ple);
    check(!ple_bytes || (double)ple_bytes < budget, "compile: the PLE table alone needs %zu bytes; budget %.0f", ple_bytes, budget);
    if (m.experts) room = budget - moe_fixed_bytes(&m);  // the budget includes fixed tensors, PLE and expert codes
    const size_t length = strlen(o->keep_build ? o->keep_build : o->output) + 32;
    char *work = checked_malloc(length), *schedule = checked_malloc(length + 16), *weights = checked_malloc(length + 24);
    char *scratch = checked_malloc(length + 16);
    if (o->keep_build) snprintf(work, length, "%s/.work-XXXXXX", o->keep_build);
    else snprintf(work, length, "%s.build-XXXXXX", o->output);
    if (!o->keep_build) check(!atexit(discard_work), "compile: cannot register work cleanup");
    check(mkdtemp(work), "mkdtemp %s: %s", work, strerror(errno));
    if (!o->keep_build) pending_work = work, temp_dir_remove_on_signal(work);
    if (o->keep_build) fprintf(stderr, "compile: working in %s\n", work);
    snprintf(schedule, length + 16, "%s/schedule.h", work);
    snprintf(scratch, length + 16, "%s/rows.txt", work);
    char *attempt_schedule = checked_malloc(length + 24);  // an attempt's lowered files: schedule.N.h, weights.N.bin

    if (m.experts || ple_bytes) {
        char *probe = path_join(work, "clone-source");
        int fd = open(probe, O_CREAT | O_EXCL | O_WRONLY, 0600);
        check(fd >= 0 && !close(fd), "compile: cannot create clone probe: %s", strerror(errno));
        char *dir = path_sibling(o->output, ".clone-check.XXXXXX");
        check(mkdtemp(dir), "compile: cannot stage clone: %s", strerror(errno));
        char *dest = path_join(dir, "clone");
        int result = clonefile(probe, dest, 0), error = errno;
        unlink(dest), rmdir(dir), unlink(probe);
        free(dest), free(dir), free(probe);
        check(!result, "compile: cannot clone sidecars to %s: %s", o->output, strerror(error));
    }
    // Streaming compilation: the reference stays mapped and widens one layer at a time, unless block
    // reconstruction needs every layer of the quantized model in memory.
    struct reference r;
    open_reference(&r, &m, o->reconstruct);
    char (*checkpoint_hash)[65] = checked_malloc(m.file_count * sizeof(*checkpoint_hash));
    for (size_t i = 0; i < m.file_count; ++i) sha256_mapped(m.files[i], checkpoint_hash[i]);
    for (size_t i = 0; i < m.tensor_count; ++i) dense += 2.0 * tensor_elements(m.tensors + i);
    const double limit = log1p(o->quality / 100), aim = limit - QUALITY_MARGIN;
    // --languages and --focus: which languages the size search and the gate read, and how hard (worst_gap).
    // Without --languages: English and Italian with the whole vocabulary, and on MoE models code, math and reasoning too.
    const unsigned served = languages_served(&m, o->languages);
    check(o->focus < 0 || (served >> o->focus & 1), "--focus: choose an evaluated domain");
    double weight[LANGUAGES];
    for (int lang = 0; lang < LANGUAGES; ++lang)
        weight[lang] = quality_weight(served, o->focus, lang);
    size_t seen = 0;
    bool *keep = o->languages ? vocabulary_keep(&m, o->corpora, served, &seen) : NULL;
    size_t kept_tokens = 0;
    for (size_t id = 0; keep && id < m.composition->readout; ++id) kept_tokens += keep[id];
    if (keep) fprintf(stderr, "compile: vocabulary for %s: %zu of %u tokens kept (%zu seen in the corpora)\n",
                      o->model, kept_tokens, m.composition->readout, seen);

    // The gate's reference side, on the checkpoint as published (before any fold), cached per checkpoint and panel.
    struct panels panels;
    panels_open_model(&panels, &m, o->corpora, served, !search);
    panels.keep = keep;
    struct search_cohort cohort;
    search_cohort_hash(&panels, m.composition->readout, &cohort);
    struct gate *gate = search ? NULL : checked_malloc(sizeof(*gate));
    stage_time("open, hash and tokenize", &stage);
    struct gate_teacher teacher = {0};
    if (sample) {
        teacher = gate_sample_reference(gate, &panels, &r, (const char (*)[65])checkpoint_hash, RUNTIME_DIR "/../build/cache");
        if (teacher.rows_scored_per_language)
            fprintf(stderr, "compile: scored %zu teacher rows per language for the first gate row\n", teacher.rows_scored_per_language);
        stage_time("sample reference", &stage);
    } else if (gate) {
        teacher = gate_reference(gate, &panels, &r, (const char (*)[65])checkpoint_hash, RUNTIME_DIR "/../build/cache");
        stage_time("gate reference", &stage);
    }

    struct moe_setup moe, *experts = m.experts ? &moe : NULL;
    struct rows english = {0}, italian = {0}, calibration;
    if (experts) moe_setup_open(&moe, &m, o->corpora, o->focus), calibration = moe.calibration;
    else calibration = calibration_rows(&m, o->corpora, &english, &italian);
    struct sensitivity s = {0};
    bool *folds = NULL;
    double factor = QUALITY_PRIOR;
    if (o->bits) {
        if (experts && moe.refit) moe_setup_measure(&moe, o->sensitivity, (const char (*)[65])checkpoint_hash, &r, &s);
    } else if (experts) {  // no norm fold (the router reads the FFN norm's output too); the budget decides
        moe.domain_errors = o->domain_alloc;
        moe_setup_measure(&moe, o->sensitivity, (const char (*)[65])checkpoint_hash, &r, &s);
        if (o->domain_alloc)
            moe_domain_profile(s.moe, &r, moe.calibration, moe.language, o->sensitivity, (const char (*)[65])checkpoint_hash);
        widths = allocate_widths(&s, room);
    } else {
        sensitivity_cached(o->sensitivity, (const char (*)[65])checkpoint_hash, &r, calibration, english, italian, &s);
        folds = checked_malloc(m.layers * 2 * sizeof(bool));
        const unsigned folded = fold_norms(&m, &s, folds);
        apply_folds(&r, folds);
        fprintf(stderr, "compile: norm fold measured per layer: %u of %u norms folded\n", folded, 2 * m.layers);
        widths = from_quality ? widths_for_kl(&s, aim / factor, &room) : allocate_widths(&s, room);
    }
    if (!experts) calibration = fitting_rows(&m, o->corpora, calibration);
    stage_time("calibration inputs, sensitivity and allocation", &stage);
    struct quality quality = {0};
    quality_reference_cached(&quality, &panels, &r, (const char (*)[65])checkpoint_hash, RUNTIME_DIR "/../build/cache");
    stage_time("search reference", &stage);
    compile_loop_variant(&m, &r, o);

    // Quantize; for the quality-driven size, refit the predicted-to-measured factor and quantize again, keeping the
    // smallest widths whose C model stays under the target. The smallest that passed is lowered when it is measured,
    // so settling on it needs no second quantization.
    struct quantized_model q;
    struct attempt {
        double bytes, predicted, gap[LANGUAGES];
        unsigned *widths;
        struct quality quality;
        struct file_hash *ple_hash;
        unsigned fitted_routers;
        bool lowered, gated;
    } attempts[QUALITY_ATTEMPTS + 1 + GATE_RETRIES] = {0};
    int count = 0;
    double skipped = 0;  // the matrix bytes of an attempt the stop rule skipped (0: none)
    unsigned *passing = NULL;  // the smallest widths that passed, and the attempt that measured them
    const struct attempt *pass = NULL, *over = NULL;  // over: the failing attempt with the smallest predicted KL
    bool kept = false;  // the payload is the passing one lowered before
    struct word_cache word = {0};  // the same reference and rows in every attempt (fixed widths: one attempt, no cache)
    for (bool last = !from_quality;;) {
        stage = seconds();
        quantize_model(&r, calibration, widths, &q, from_quality ? &word : NULL, moe_options(experts, &m, widths));
        if (o->reconstruct) reconstruct_blocks(&q, o->corpora);
        stage_time("quantize and reconstruct", &stage);
        quality_score(&quality, &panels, NULL, &q.values);
        stage_time("C search panels", &stage);
        if (o->keep_build) {
            fputs("compile: C search scores {", stderr);
            quality_json(stderr, &quality);
            fputs("}\n", stderr);
        }
        struct attempt *a = attempts + count++;
        a->bytes = 0, a->predicted = o->bits && !s.moe ? NAN : predicted_kl(&s, widths);
        for (size_t i = 0; i < q.count; ++i) a->bytes += q.packed_bytes[i];
        for (int lang = 0; lang < LANGUAGES; ++lang) a->gap[lang] = quality_gap(&quality, lang);
        a->widths = memcpy(checked_malloc(widths_count(&m) * sizeof(unsigned)), widths, widths_count(&m) * sizeof(unsigned));
        a->fitted_routers = fitted_router_count(&q);
        a->quality = quality, a->lowered = a->gated = false;
        const double gap = worst_gap(a->gap, weight);
        if (from_quality)
            fprintf(stderr, "compile: attempt %d, %.1f MB of matrices: predicted %.4f nat, C model %.4f (%s)\n",
                    count, a->bytes / 1e6, a->predicted, gap, gaps_text(a->gap, served));
        if (last) break;
        const bool inside = gap <= aim;
        if (inside && gap >= QUALITY_CLOSE * aim) break;
        if (inside && (!pass || a->bytes < pass->bytes)) {
            free(passing), passing = widths, widths = NULL, pass = a;
            attempt_files(work, count - 1, attempt_schedule, weights, length + 24);
            stage = seconds();
            lower_with_ple_hash(&q, attempt_schedule, weights, keep, &a->ple_hash), a->lowered = true;
            stage_time("lower", &stage);
        }
        if (!inside && (!over || a->predicted < over->predicted)) over = a;
        unsigned *next;
        if (count >= QUALITY_ATTEMPTS) {
            if (!passing || !widths) break;  // nothing passed (the gate fails below), or this attempt is the smallest
            free(widths), widths = passing, passing = NULL, kept = true;
            break;
        } else if (pass && over) {  // bracketed: interpolate the predicted KL that measures the aim
            const double gp = worst_gap(pass->gap, weight), gf = worst_gap(over->gap, weight);
            const double t = gf > gp ? (aim - gp) / (gf - gp) : 0.5;
            next = widths_for_kl(&s, pass->predicted + 0.98 * t * (over->predicted - pass->predicted), &room);
        } else {  // one side only: aim again with the factor this attempt measured (gap floored: it can be <= 0)
            factor = fmax(gap, 0.1 * aim) / a->predicted;
            next = widths_for_kl(&s, aim / factor * (inside ? 0.98 : 0.95), &room);
        }
        const unsigned *seen = widths ? widths : passing;
        double gain = 0;  // the stop rule: what next would take off the smallest passing matrices, in percent
        if (passing) {
            double from = 0, to = 0;
            for (size_t i = 0; i < s.count; ++i)
                from += quant_bytes(s.elements[i], passing[i]), to += quant_bytes(s.elements[i], next[i]);
            gain = 100 * (1 - to / from);
            if (gain < o->stop && gain > 0) {
                skipped = to;
                fprintf(stderr, "compile: attempt %d skipped, %.1f MB of matrices would be %.2f%% under the smallest that "
                                "passed (--stop %g)\n", count + 1, to / 1e6, gain, o->stop);
            }
        }
        if (!last && (!memcmp(next, seen, s.count * sizeof(unsigned)) || skipped ||
                      (passing && !memcmp(next, passing, s.count * sizeof(unsigned))))) {
            free(next);  // nothing new to try: settle on the smallest that passed, if it is not the current one
            if (!passing || !widths) break;
            free(widths), widths = passing, passing = NULL, kept = true;
            break;
        }
        free(widths);
        widths = next;
        quantized_model_free(&q);
        open_reference(&r, &m, o->reconstruct);
        if (folds) apply_folds(&r, folds);
    }
    if (!widths) widths = passing, passing = NULL, kept = true;  // the last attempt was the smallest that passed
    int chosen = kept ? (int)(pass - attempts) : count - 1, held = count - 1;  // held: the attempt q holds
    free(widths), free(passing);
    if (!o->bits && !m.experts) structure_note(&m, attempts[chosen].widths, &s);

    // Lower, link next to the output and gate. When the quality-driven size fails the gate, aim again with the gate's
    // gap over the C model, from the attempts done when one fits, at most GATE_RETRIES times; then ship the largest.
    const bool native_qsa = m.composition->indexed_attention;
    char *saved_qsa = pin_native_qsa(native_qsa);
    const bool host = !strcmp(o->target, "host");
    struct tuning tuning;
    struct quality native;
    size_t payload;
    struct file_hash *payload_hash = NULL, *experts_hash = NULL, *published_ple = NULL;
    double disagreement;
    bool passed, agrees, fallback = false, sample_within_limits = true;
    double sample_limits[LANGUAGES] = {0};
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (weight[lang]) sample_limits[lang] = limit / weight[lang];
    int retries = 0;
    for (bool first = true;; first = false) {
        struct attempt *c = attempts + chosen;
        attempt_files(work, chosen, attempt_schedule, weights, length + 24);
        if (!c->lowered) {
            if (held != chosen) {  // a retry: quantize its widths
                quantized_model_free(&q);
                open_reference(&r, &m, o->reconstruct);
                if (folds) apply_folds(&r, folds);
                stage = seconds();
                quantize_model(&r, calibration, c->widths, &q, &word, moe_options(experts, &m, c->widths));
                c->fitted_routers = fitted_router_count(&q);
                stage_time("retry quantize", &stage);
                c->quality = attempts[0].quality;  // the reference side
                quality_score(&c->quality, &panels, NULL, &q.values);
                stage_time("retry C search panels", &stage);
                c->bytes = 0;
                for (size_t i = 0; i < q.count; ++i) c->bytes += q.packed_bytes[i];
                for (int lang = 0; lang < LANGUAGES; ++lang) c->gap[lang] = quality_gap(&c->quality, lang);
                held = chosen;
                fprintf(stderr, "compile: retry attempt, %.1f MB of matrices: predicted %.4f nat, C model %s\n",
                        c->bytes / 1e6, c->predicted, gaps_text(c->gap, served));
            }
            stage = seconds();
            lower_with_ple_hash(&q, attempt_schedule, weights, keep, &c->ple_hash), c->lowered = true;
            stage_time("lower", &stage);
        }
        if (!from_quality) {
            // Fixed widths have no retry. Release the codes and checkpoint pages before budgeting native children.
            quantized_model_free(&q);
            model_drop_pages(&m);
        }
        c->gated = gate && !sample, quality = c->quality;
        double shown[LANGUAGES], kls[LANGUAGES];
        for (int lang = 0; lang < LANGUAGES; ++lang)
            shown[lang] = served >> lang & 1 ? quality_gap(&quality, lang) : 0, kls[lang] = served >> lang & 1 ? quality_kl(&quality, lang) : 0;
        fprintf(stderr, "compile: C model perplexity on the search panels %s; KL", gaps_text(shown, served));
        for (int lang = 0; lang < LANGUAGES; ++lang)
            if (served >> lang & 1) fprintf(stderr, " %s %.4f", language_names[lang], kls[lang]);
        fputc('\n', stderr);
        // The schedule gets the tuning defines: a copy, so the attempt's own stays as lowered.
        check(copyfile(attempt_schedule, schedule, NULL, COPYFILE_DATA) == 0, "cannot copy %s", attempt_schedule);
        struct mapped file = map_file(weights);
        payload = file.size;
        unmap_file(file);
        if (m.experts) {  // and the expert file beside it
            struct stat side;
            char *path = checked_malloc(strlen(weights) + sizeof(".experts"));
            check(stat(strcat(strcpy(path, weights), ".experts"), &side) == 0, "no expert file beside %s", weights);
            payload += (size_t)side.st_size;
            free(path);
        }
        if (ple_bytes) {
            struct stat side;
            const size_t end = strlen(weights);
            strcat(weights, ".ple");
            check(c->ple_hash && !stat(weights, &side) && S_ISREG(side.st_mode) && side.st_size == (off_t)ple_bytes &&
                  payload <= SIZE_MAX - ple_bytes, "compile: invalid PLE sidecar %s", weights);
            weights[end] = '\0';
            payload += ple_bytes;
        }
        if (from_quality) budget = payload;
        check(payload <= budget, "compile: payload %zu bytes exceeds the budget %.0f", payload, budget);

        // Link for the target. On the host, the runtime's thresholds are measured with the linked binary (on the first
        // widths only: a retry differs by a few percent of bytes), written into the schedule, and the binary is linked
        // again with them.
        struct runtime runtime;
        struct tune_cache tune_cache;
        char runtime_id[65];
        const bool cache_tune = first && host && (target.sme2 || m.experts) && tuning_runtime_id(runtime_id);
        runtime_build(&runtime, schedule, target.cpu);
        if (first) {
            if (host) {
                file_hash_free(runtime_link_attested(&runtime, schedule, weights, o->output, c->ple_hash));
                const struct tune_inputs inputs = {
                    .schedule = schedule, .weights = weights, .runtime_id = cache_tune ? runtime_id : NULL, .metallib = runtime.metallib,
                    .payload_hash = &payload_hash, .experts_hash = &experts_hash
                };
                tune(o->output, &target, &panels, &inputs, &tuning, &tune_cache);
                fprintf(stderr, "compile: tuned SME from %u tokens (eco %u), %u SME unit(s), %u threads (0: all), GPU from %u (%u "
                                "in serve), eco from %u (%u; 0: never)\n", tuning.sme_tokens, tuning.sme_tokens_eco,
                        tuning.sme_units, tuning.threads, tuning.gpu_tokens, tuning.gpu_tokens_serve, tuning.gpu_tokens_eco,
                        tuning.gpu_tokens_eco_serve);
            } else {
                tuning_defaults(&tuning, target.sme2);
            }
            tuning.speed = o->prefer && !strcmp(o->prefer, "speed");
        }
        FILE *defines = fopen(schedule, "a");
        check(defines, "cannot append to %s", schedule);
        tuning_defines(defines, &tuning);
        check(fclose(defines) == 0, "cannot write %s", schedule);
        file_hash_free(published_ple);
        published_ple = runtime_link_attested(&runtime, schedule, weights, o->output, c->ple_hash);
        runtime_free(&runtime);

        // What ships is the binary: the gate reads its perplexity, and it must agree with the model it was lowered from
        // (int8 activations: a small, bounded gap).
        stage = seconds();
        native_quality(&native, &quality, &panels, o->output, scratch);
        stage_time("native search panels", &stage);
        disagreement = 0;
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            if (!weight[lang]) continue;  // not served: dropped tokens score as uniform guesses (native.c)
            double tokens = 0, gap = 0;
            for (int panel = 0; panel < PANELS; ++panel)
                gap += native.nll[panel][lang][1] - quality.nll[panel][lang][1], tokens += quality.tokens[panel][lang];
            check(tokens > 0 && isfinite(gap / tokens), "compile: invalid native gap for %s", language_names[lang]);
            disagreement = fmax(disagreement, fabs(gap / tokens));
        }
        for (int lang = 0; lang < LANGUAGES; ++lang) shown[lang] = served >> lang & 1 ? quality_gap(&native, lang) : 0;
        fprintf(stderr, "compile: native perplexity on the search panels %s; NLL gap to the C model %.4f nat\n",
                gaps_text(shown, served), disagreement);
        passed = agrees = disagreement <= NATIVE_NLL_TOLERANCE;
        if (first && host) tuning_finish_cache(&tune_cache, &tuning, agrees, cache_tune ? runtime_id : NULL);
        if (search) {
            fputs("compile: search screening complete; full quality gate deferred\n", stderr);
            passed = false;
            break;
        }
        // The gate: the binary as it reads a prompt and as it generates, each under the limit in every language.
        if (sample) {
            fprintf(stderr, "compile: sample perplexity limits %s\n", gaps_text(sample_limits, served));
            for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
                stage = seconds();
                gate_sample_native(gate, &panels, o->output, scratch, side);
                const bool prefill = side == GATE_PREFILL;
                stage_time(prefill ? "native sample prefill" : "native sample decode", &stage);
                double gaps[LANGUAGES] = {0};
                for (int lang = 0; lang < LANGUAGES; ++lang)
                    if (weight[lang]) {
                        gaps[lang] = gate_sample_gap(gate, lang, side);
                        check(isfinite(gaps[lang]), "compile: invalid sample NLL for %s", language_names[lang]);
                        sample_within_limits = sample_within_limits && gaps[lang] <= sample_limits[lang];
                    }
                fprintf(stderr, "compile: sample, %s, native perplexity on 1 x %d tokens per language: %s\n",
                        prefill ? "prefill" : "decode", PANEL_LENGTH, gaps_text(gaps, served));
            }
            fprintf(stderr, "compile: sample %s; full quality gate deferred\n", sample_within_limits ? "within limits" : "OVER the limits");
            passed = false;
            break;  // the sample does not steer width selection or certify the executable
        }
        double worst[LANGUAGES];  // per language, the worse side
        for (int lang = 0; lang < LANGUAGES; ++lang) worst[lang] = -INFINITY;
        for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
            stage = seconds();
            gate_native(gate, &panels, o->output, scratch, side, true, limit);
            stage_time(side == GATE_PREFILL ? "native gate prefill" : "native gate decode", &stage);
            double gaps[LANGUAGES], errors[LANGUAGES];
            for (int lang = 0; lang < LANGUAGES; ++lang) {
                gaps[lang] = errors[lang] = 0;
                if (!(served >> lang & 1)) continue;
                gaps[lang] = gate_gap(gate, lang, side, errors + lang);
                passed = passed && (!weight[lang] || gaps[lang] * weight[lang] <= limit);
                worst[lang] = fmax(worst[lang], gaps[lang]);
            }
            fprintf(stderr, "compile: gate, %s, native perplexity on %zu x %d tokens per language: %s\n", side == GATE_PREFILL ? "prefill" : "decode",
                    side == GATE_PREFILL ? GATE_ROWS : gate->decode_rows, PANEL_LENGTH, gaps_text(gaps, served));
            fprintf(stderr, "compile: gate, %s, fidelity to the reference (KL nat/token, top-1 agreement):", side == GATE_PREFILL ? "prefill" : "decode");
            for (int lang = 0; lang < LANGUAGES; ++lang) {
                if (!(served >> lang & 1)) continue;
                double agree, kl = gate_kl(gate, lang, side, &agree);
                fprintf(stderr, " %s %.4f %.1f%%", language_names[lang], kl, 100 * agree);
            }
            fputc('\n', stderr);
        }
        fprintf(stderr, "compile: %s\n", passed ? "inside the gate" : "OVER the gate");
        if (passed || !agrees || !from_quality || fallback) break;  // disagreeing: a runtime bug, not a size
        if (retries == GATE_RETRIES) {
            int largest = 0;
            for (int i = 1; i < count; ++i)
                if (attempts[i].bytes > attempts[largest].bytes) largest = i;
            fallback = true;
            fprintf(stderr, "compile: *** GATE FAILED AFTER %d RETRIES: FALLING BACK TO THE LARGEST ATTEMPT, %.1f MB OF MATRICES ***\n",
                    retries, attempts[largest].bytes / 1e6);
            if (largest == chosen) break;
            chosen = largest;
            continue;
        }
        // Per language, the gate's gap over the C model's on the search panels; an attempt fits when its C model plus
        // that is inside the aim. The smallest that fits and was not gated is next; with none, new widths from the one
        // nearest, the gap scaling with the predicted KL.
        ++retries;
        double offset[LANGUAGES], nearest = INFINITY;
        for (int lang = 0; lang < LANGUAGES; ++lang) offset[lang] = worst[lang] - c->gap[lang];
        int fit = -1, near = 0;
        for (int i = 0; i < count; ++i) {
            double shifted[LANGUAGES];
            for (int lang = 0; lang < LANGUAGES; ++lang) shifted[lang] = attempts[i].gap[lang] + offset[lang];
            const double reads = worst_gap(shifted, weight);
            if (!attempts[i].gated && reads <= aim && (fit < 0 || attempts[i].bytes < attempts[fit].bytes)) fit = i;
            if (reads < nearest) nearest = reads, near = i;
        }
        fprintf(stderr, "compile: gate retry %d of %d: the gate reads EN %+.4f, IT %+.4f nat over the C model (worst language %+.4f); %s\n",
                retries, GATE_RETRIES, offset[0], offset[1], worst_gap(offset, weight), fit >= 0 ? "an attempt done fits" : "quantizing new widths");
        if (fit >= 0) {
            chosen = fit;
            continue;
        }
        struct attempt *n = attempts + count++;
        n->widths = widths_for_kl(&s, attempts[near].predicted * (nearest > aim ? aim / nearest : 1) * 0.95, &room);
        n->predicted = predicted_kl(&s, n->widths), n->lowered = n->gated = false;
        chosen = count - 1;
    }

    // Speed and energy use search inputs. In search mode this measurement is independent of the gate.
    struct performance performance;
    const bool measured = host && (passed || (search && agrees));
    if (measured) {
        const unsigned lang = (unsigned)__builtin_ctz(served);
        stage = seconds();
        performance_measure(o->output, panels.ids[lang], panels.count[lang], &performance);
        stage_time("performance probes", &stage);
        fprintf(stderr, "compile: prefill %.0f tok/s at %u tokens (%.2f mJ/token CPU+SME, %.2f GPU), decode %.0f tok/s"
                        " (%.1f mJ/token CPU+SME, %.1f GPU)\n", performance.prefill_tps[1], performance.prompts[1],
                performance.prefill_mj[1], performance.prefill_gpu_mj[1], performance.decode_tps, performance.decode_mj,
                performance.decode_gpu_mj);
    }

    // Hashes of what went in and what came out; the tokenizer goes next to the binary for the test tools.
    char hash[65];
    FILE *out = fopen(o->report ? o->report : report_path, "w");
    check(out, "cannot write %s", o->report ? o->report : report_path);
    fprintf(out, "{\"model\": \"%s\", \"architecture\": \"%s\", \"original_fp16_bytes\": %.0f, \"budget_bytes\": %.1f,\n"
                 " \"budget_from\": \"%s\", \"weights_bytes\": %zu, \"reduction_pct\": %.2f, \"group\": %d, \"rotation\": true,\n"
                 " \"quality_limit_pct\": %g, \"passed_quality_gate\": %s,\n \"attempts\": [",
            o->model, m.architecture, dense, budget,
            from_quality ? "quality" : o->bits ? "bits" : o->budget ? "budget" : "reduction", payload,
            100 * (1 - payload / dense), QUANT_GROUP, o->quality, passed ? "true" : "false");
    for (int i = 0; i < count; ++i) {
        fprintf(out, "%s{\"matrix_bytes\": %.0f, \"predicted_kl\": ", i ? ", " : "", attempts[i].bytes);
        if (projected_experts) fputs("null", out);
        else fprintf(out, "%.6g", isnan(attempts[i].predicted) ? 0 : attempts[i].predicted);
        fputs(", \"c_nll_gap\": [", out);
        for (int lang = 0, first = 1; lang < LANGUAGES; ++lang)
            if (served >> lang & 1) fprintf(out, "%s%.6f", first ? "" : ", ", attempts[i].gap[lang]), first = 0;
        fputs("]}", out);
    }
    fprintf(out, "], \"skipped_attempt_matrix_bytes\": %.0f, \"gate_retries\": %d, \"gate_fallback\": %s,\n ",
            skipped, retries, fallback ? "true" : "false");
    if (ple_bytes) fprintf(out, "\"ple_file_bytes\": %zu,\n ", ple_bytes);
    if (o->loop_passes)
        fprintf(out, "\"loop_passes\": {\"checkpoint\": %u, \"compiled\": %u},\n ", checkpoint_passes, o->loop_passes);
    fputs("\"languages\": [", out);
    for (int lang = 0, first = 1; lang < LANGUAGES; ++lang)
        if (weight[lang]) fprintf(out, "%s\"%s\"", first ? "" : ", ", language_names[lang]), first = 0;  // all served
    fprintf(out, "], \"focus\": %s%s%s, \"vocabulary\": {\"tokens\": %u, \"readout_rows\": %zu, \"seen_in_corpora\": %zu},\n \"norm_folds\": [",
            o->focus < 0 ? "" : "\"", o->focus < 0 ? "null" : language_names[o->focus], o->focus < 0 ? "" : "\"", m.vocab,
            keep ? kept_tokens : m.composition->readout, seen);
    for (unsigned l = 0, first = 1; folds && l < m.layers; ++l)
        for (int ffn = 0; ffn < 2; ++ffn)
            if (folds[2 * l + ffn]) fprintf(out, "%s\"%u.%s\"", first ? "" : ", ", l, ffn ? "ffn" : "attention"), first = 0;
    fputs("],\n ", out);
    widths_json(out, &m, attempts[chosen].widths, o->bits && !s.moe ? NULL : &s);
    struct workload_cohorts inputs;
    workload_cohort_hash(&panels, calibration, experts ? moe.language : NULL, &inputs);
    const bool gate_inputs = inputs.gate[0] != '\0';
    fprintf(out, ",\n \"workload_cohorts\": {\"version\": %d, \"calibration_ids_sha256\": \"%s\","
                 " \"calibration_rows\": %zu, \"calibration_tokens_per_row\": %zu, \"gate_ids_sha256\": %s%s%s,"
                 " \"gate_rows_per_domain\": %d, \"gate_tokens_per_row\": %d}",
            WORKLOAD_COHORT_VERSION, inputs.calibration, calibration.count, calibration.length,
            gate_inputs ? "\"" : "", gate_inputs ? inputs.gate : "null", gate_inputs ? "\"" : "",
            gate_inputs ? GATE_ROWS : 0, gate_inputs ? PANEL_LENGTH : 0);
    if (experts)
        fprintf(out, ",\n \"router_refit\": {\"enabled\": %s, \"fitted_layers\": %u, \"calibration_weighting\": %u,"
                     " \"calibration_prior_tokens\": %.17g}", moe.refit ? "true" : "false", attempts[chosen].fitted_routers,
                moe.options.weighting, moe.options.prior);
    fprintf(out, ",\n \"search_cohort\": {\"version\": %d, \"ids_sha256\": \"%s\", \"readout_mask_sha256\": \"%s\"},\n ",
            SEARCH_COHORT_VERSION, cohort.ids, cohort.readout_mask);
    quality_json(out, &quality);
    fprintf(out, ",\n \"native_qsa_scored\": %s,\n \"native_nll_gap\": %.6f,\n \"native\": {",
            native_qsa ? "true" : "false", disagreement);
    quality_json(out, &native);
    fputs("},\n ", out);
    if (search) {
        fprintf(out, "\"verification\": {\"mode\": \"search\", \"full_gate\": \"deferred\", \"native_c_agrees\": %s}",
                agrees ? "true" : "false");
    } else if (sample) {
        fprintf(out, "\"verification\": {\"mode\": \"sample\", \"full_gate\": \"deferred\", \"native_c_agrees\": %s, "
                     "\"sample_within_limits\": %s, \"teacher_source\": \"%s\", \"teacher_rows_scored_per_language\": %zu},\n ",
                agrees ? "true" : "false", sample_within_limits ? "true" : "false",
                teacher.source, teacher.rows_scored_per_language);
        gate_sample_json(out, gate, sample_limits);
    } else {
        gate_json(out, gate, QUALITY_Z);
        fputs(",\n ", out);
        gate_teacher_json(out, teacher);
    }
    if (agrees) gate_binding_json(out, &m, o->output, served, keep ? kept_tokens : m.composition->readout, cohort.readout_mask);
    fputs(",\n \"target\": ", out);
    target_json(out, &target);
    fputs(",\n \"tuning\": ", out);
    tuning_json(out, &tuning);
    if (measured) fputs(",\n \"performance\": ", out), performance_json(out, &performance);
    fputs(",\n \"sha256\": {\"checkpoint\": [", out);
    for (size_t i = 0; i < m.file_count; ++i) fprintf(out, "%s\"%s\"", i ? ", " : "", checkpoint_hash[i]);
    fputs("]", out);
    char index_hash[65];
    checkpoint_index_hash(&m, index_hash);
    if (index_hash[0]) fprintf(out, ", \"checkpoint_index\": \"%s\"", index_hash);
    const char *producer = getenv("MODELC_REFERENCE_CACHE_FROM");
    if (producer) fprintf(out, ", \"teacher_producer\": \"%.64s\"", producer);
    model_metadata_artifacts(out, &m, agrees ? o->output : NULL);
    if (payload_hash) {
        const double started = seconds();
        const bool reused = sha256_file_reuse(weights, hash, &payload_hash);
        fprintf(stderr, "time: payload SHA-256: %.3f s%s\n", seconds() - started, reused ? ", reused tune digest" : "");
        file_hash_free(payload_hash);
    } else sha256_file(weights, hash);
    fprintf(out, ", \"payload\": \"%s\"", hash);
    if (m.experts) {
        const size_t path_end = strlen(weights);
        strcat(weights, ".experts");
        if (!sha256_file_cached(weights, hash, experts_hash))
            sha256_file_reuse(weights, hash, &experts_hash);
        fprintf(out, ", \"experts\": \"%s\"", hash);
        weights[path_end] = '\0';
        file_hash_free(experts_hash);
    }
    if (agrees) sha256_file(o->output, hash), fprintf(out, ", \"binary\": \"%s\"", hash);
    if (agrees && ple_bytes) {
        char *side = checked_malloc(strlen(o->output) + sizeof(".ple"));
        sprintf(side, "%s.ple", o->output);
        check(sha256_file_cached(side, hash, published_ple), "compile: published PLE sidecar %s changed after link", side);
        fprintf(out, ", \"ple\": \"%s\"", hash);
        free(side);
    }
    file_hash_free(published_ple);
    fputs("}}\n", out);
    check(fclose(out) == 0, "cannot write %s", o->report ? o->report : report_path);
    if (!agrees) {
        // This distribution disagrees with its own C model.
        remove(o->output);
        if (ple_bytes) {
            char *side = checked_malloc(strlen(o->output) + sizeof(".ple"));
            sprintf(side, "%s.ple", o->output);
            remove(side);
            free(side);
        }
    }
    fprintf(stderr, "compile: %s%s, report %s\n", !agrees ? "binary removed: "
            : search ? "SEARCH SCREENED, binary kept: " : sample ? "SAMPLED, binary kept: "
            : passed ? "" : "GATE FAILED, binary kept: ",
            agrees ? o->output : "it disagrees with the C model", o->report ? o->report : report_path);

    char *forward = path_sibling(schedule, "forward.h");  // lower's driver, one for every attempt
    if (o->keep_build) {
        keep_build_file(weights, o->keep_build, "weights.bin");
        const size_t end = strlen(weights);
        if (m.experts) {
            strcat(weights, ".experts");
            keep_build_file(weights, o->keep_build, "weights.bin.experts");
            weights[end] = '\0';
        }
        if (ple_bytes) {
            strcat(weights, ".ple");
            keep_build_file(weights, o->keep_build, "weights.bin.ple");
        }
        keep_build_file(forward, o->keep_build, "forward.h");
        keep_build_file(schedule, o->keep_build, "schedule.h");
        fprintf(stderr, "compile: lowered files kept in %s\n", o->keep_build);
    }
    remove(schedule);
    remove(forward), free(forward);
    for (int i = 0; i < count; ++i) {
        attempt_files(work, i, attempt_schedule, weights, length + 24);
        remove(attempt_schedule), remove(weights), free(attempts[i].widths);
        file_hash_free(attempts[i].ple_hash);
        const size_t end = strlen(weights);
        if (m.experts) strcat(weights, ".experts"), remove(weights), weights[end] = '\0';
        if (ple_bytes) strcat(weights, ".ple"), remove(weights);
    }
    if (o->keep_build) rmdir(work);
    else discard_work();
    free(work), free(schedule), free(weights), free(scratch), free(report_path), free(checkpoint_hash);
    free(attempt_schedule);
    word_cache_free(&word);
    panels_close(&panels);
    free(gate);
    quantized_model_free(&q);
    if (!o->bits || s.moe) sensitivity_free(&s);
    if (experts) moe_setup_close(&moe);
    free(folds);
    free((uint32_t *)calibration.ids), free((uint32_t *)english.ids), free((uint32_t *)italian.ids);
    reference_close(&r);
    model_close(&m);
    free(keep);
    restore_native_qsa(saved_qsa);
    fprintf(stderr, "time: compile total %.2f s\n", seconds() - started);
    return ((sample || search) ? agrees : passed) ? 0 : 2;
}
