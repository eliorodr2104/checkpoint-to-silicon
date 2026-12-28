// MoE sensitivity: per-expert output errors at 2-4 bits, a per-layer KL
// factor from anchor layers, the head and embedding by measured KL; and the width choice over all of them.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sensitivity.h"
#include "../common/json.h"
#include "../common/util.h"
#include "../eval/eval.h"
#include "../frontend/corpus.h"
#include "../lower/lower.h"
#include "../quant/sequential.h"
#include "../reference/bound_text.h"
#include "../reference/inkling.h"

static void take(const uint32_t *ids, size_t first, size_t n, size_t length, uint32_t *out)
{
    memcpy(out, ids + first, n * length * sizeof(uint32_t));
}

struct rows moe_calibration(const struct model *m, const char *corpora, const size_t per_language[], struct rows *heldout,
                            uint8_t **language)
{
    struct tokenizer *t = tokenizer_open_model(m);
    const struct composition *c = m->composition;
    const size_t length = c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && c->context < MOE_ROW ? c->context : MOE_ROW;
    struct rows rows = moe_calibration_rows(t, length, corpora, per_language, heldout, language);
    tokenizer_close(t);
    return rows;
}

struct rows moe_calibration_rows(struct tokenizer *t, size_t length, const char *corpora, const size_t per_language[],
                                 struct rows *heldout, uint8_t **language)
{
    uint32_t *ids = NULL;
    check(length, "calibration: missing dense context");
    size_t rows = 0;
    uint32_t *held = heldout ? checked_malloc(LANGUAGES * MOE_HELD * length * sizeof(uint32_t)) : NULL;
    *language = NULL;
    for (int lang = 0; lang < LANGUAGES; ++lang) {
        const size_t per = per_language[lang];
        size_t count, valid, free_rows = 0;
        uint32_t *tokens = corpus_tokens(t, corpora, language_names[lang], "train", &count);
        size_t *starts = checked_malloc((count / length + 1) * sizeof(size_t));
        for (size_t first = 0; first + length <= count; first += length)
            if (!gate_near(lang, "train", count, first, length, 1024)) starts[free_rows++] = first;
        check(per && free_rows >= per, "calibration: the %s train split has %zu free rows of %zu, %zu wanted", language_names[lang],
              free_rows, length, per);
        check(per <= SIZE_MAX / (length * sizeof(uint32_t)) - rows, "calibration: too many rows");
        ids = checked_realloc(ids, (rows + per) * length * sizeof(uint32_t));
        *language = checked_realloc(*language, rows + per);
        for (size_t i = 0; i < per; ++i) {
            take(tokens, starts[i * free_rows / per], 1, length, ids + (rows + i) * length);
            (*language)[rows + i] = (uint8_t)lang;
        }
        rows += per;
        free(starts), free(tokens);
        if (!heldout) continue;
        tokens = corpus_tokens(t, corpora, language_names[lang], "valid", &valid);  // held-out: its last rows
        check(valid >= MOE_HELD * length, "calibration: the %s valid split is too short", language_names[lang]);
        take(tokens, valid - MOE_HELD * length, MOE_HELD, length, held + lang * MOE_HELD * length);
        free(tokens);
    }
    if (heldout) *heldout = (struct rows){held, LANGUAGES * MOE_HELD, length};
    return (struct rows){ids, rows, length};
}

enum { DOMAIN_BATCH_ROWS = 8 };
extern const char modelc_reference_id[65] __attribute__((weak_import));
struct moe_domains {
    size_t rows[LANGUAGES];
    double baseline[LANGUAGES], baseline_bytes;
    size_t measured_widths, measured_by_domain[LANGUAGES];
    bool per_width;
    uint8_t *evidence;  // one domain mask per measured expert/width, requiring at least the prior's route count
    // With pair errors: domain x unit x pair values, shrunk like the widths', and per unit and pair an evidence mask
    // plus PAIR_OFFERED when every domain routing to the expert measured the pair.
    double *pair_values;
    uint8_t *pair_evidence;
    double values[];  // domain x layer x expert: exposure scales, or a full row of local errors per width
};
enum { PAIR_OFFERED = 1u << 7 };

static void attach_domains(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts, const double *parts,
                           const double *pair_parts)
{
    const size_t units = (size_t)s->layers * s->experts;
    const unsigned widths = parts ? EXPERT_WIDTHS : 1;
    const bool with_pairs = parts && pair_parts && s->pairs;
    const size_t value_count = LANGUAGES * units * widths, evidence_bytes = parts ? units * widths : 0;
    const size_t pair_count = with_pairs ? LANGUAGES * units * EXPERT_PAIRS : 0, pair_bytes = with_pairs ? units * EXPERT_PAIRS : 0;
    struct moe_domains *d = checked_malloc(sizeof(*d) + (value_count + pair_count) * sizeof(double) + evidence_bytes + pair_bytes);
    d->evidence = parts ? (uint8_t *)(d->values + value_count + pair_count) : NULL;
    d->pair_values = with_pairs ? d->values + value_count : NULL;
    d->pair_evidence = with_pairs ? d->evidence + evidence_bytes : NULL;
    if (parts) memset(d->evidence, 0, evidence_bytes + pair_bytes);
    d->per_width = parts != NULL, d->measured_widths = 0;
    memset(d->measured_by_domain, 0, sizeof(d->measured_by_domain));
    size_t total_rows = 0;
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        check(rows[g], "experts: domain %s has no calibration rows", language_names[g]);
        total_rows += d->rows[g] = rows[g];
    }
    for (size_t e = 0; e < units; ++e) {
        double total = 0;
        for (unsigned g = 0; g < LANGUAGES; ++g) total += (double)counts[g * units + e];
        if (parts && total)
            for (unsigned w = 0; w < widths; ++w) d->measured_widths += isfinite(parts[(e * widths + w) * LANGUAGES]);
        for (unsigned g = 0; g < LANGUAGES; ++g) {
            // Shrink the domain's route rate toward the pooled rate with eight prior assignments.
            const double uses = (double)counts[g * units + e];
            const double balanced = uses * (double)total_rows / (double)rows[g];
            const double exposure = (balanced + DOMAIN_PRIOR_ROUTES) / (total + DOMAIN_PRIOR_ROUTES);
            double *values = d->values + (g * units + e) * widths;
            if (!parts) {
                values[0] = exposure;
                continue;
            }
            const double evidence = uses / (uses + DOMAIN_PRIOR_ROUTES);
            for (unsigned w = 0; w < widths; ++w) {
                const size_t option = e * widths + w;
                const double part = parts[option * LANGUAGES + g], prior = s->errors[option] * exposure;
                values[w] = prior;
                if (uses && isfinite(part)) {
                    // Parts have the pooled per-token denominator. Normalize to this domain's training tokens,
                    // then use the exposure-scaled pooled error as the prior for rarely routed experts.
                    const double local = part * (double)total_rows / (double)rows[g];
                    values[w] = evidence * local + (1 - evidence) * prior;
                    ++d->measured_by_domain[g];
                    if (uses >= DOMAIN_PRIOR_ROUTES) d->evidence[option] |= (uint8_t)(1u << g);
                }
            }
        }
        for (unsigned w = 0; with_pairs && w < EXPERT_PAIRS; ++w) {
            const size_t option = e * EXPERT_PAIRS + w;
            bool offered = isfinite(s->pairs[option]);
            for (unsigned g = 0; g < LANGUAGES; ++g) {
                const double uses = (double)counts[g * units + e];
                const double balanced = uses * (double)total_rows / (double)rows[g];
                const double exposure = (balanced + DOMAIN_PRIOR_ROUTES) / (total + DOMAIN_PRIOR_ROUTES);
                const double evidence = uses / (uses + DOMAIN_PRIOR_ROUTES);
                const double part = pair_parts[option * LANGUAGES + g], prior = s->pairs[option] * exposure;
                double *value = d->pair_values + (g * units + e) * EXPERT_PAIRS + w;
                *value = prior;
                if (uses && !isfinite(part)) offered = false;  // a domain that routes here has no measurement of the pair
                if (uses && isfinite(part)) {
                    *value = evidence * (part * (double)total_rows / (double)rows[g]) + (1 - evidence) * prior;
                    if (uses >= DOMAIN_PRIOR_ROUTES) d->pair_evidence[option] |= (uint8_t)(1u << g);
                }
            }
            if (offered) d->pair_evidence[option] |= PAIR_OFFERED;
        }
    }
    free(s->domains);
    s->domains = d;
}

void moe_domain_uses(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts)
{
    attach_domains(s, rows, counts, NULL, NULL);
}

void moe_domain_errors(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts, const double *errors)
{
    attach_domains(s, rows, counts, errors, NULL);
}

void moe_domain_errors_pairs(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts, const double *errors,
                             const double *pairs)
{
    attach_domains(s, rows, counts, errors, pairs);
}

bool moe_pairs_enabled(const struct model *m)
{
    const char *v = getenv("MODELC_MOE_PROJECTION");
    return (!v || !*v || atoi(v)) && moe_projection_supported(m);
}

static void domain_rows(struct rows c, const uint8_t *language, size_t *rows)
{
    for (size_t i = 0; i < c.count; ++i) {
        check(language[i] < LANGUAGES, "experts: invalid domain at calibration row %zu", i);
        ++rows[language[i]];
    }
}

struct domain_routes {
    uint64_t *counts;
    const uint8_t *group;
    size_t row_tokens, experts_per_token, domain_stride;
};

static void count_domain_routes(void *context, const uint32_t *chosen, size_t tokens)
{
    const struct domain_routes *d = context;
    for (size_t t = 0; t < tokens; ++t) {
        uint64_t *own = d->counts + d->group[t / d->row_tokens] * d->domain_stride;
        for (size_t k = 0; k < d->experts_per_token; ++k) ++own[chosen[t * d->experts_per_token + k]];
    }
}

static void domain_routes(const struct reference *r, struct rows c, const uint8_t *language, uint64_t *counts)
{
    const struct model *m = r->model;
    if (m->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        struct stream stream = bound_text_sweep(r, c, c.length, language, counts);
        stream_close(&stream);
        return;
    }
    if (!r->inkling) {
        const size_t bytes = c.length * m->width * sizeof(float);
        struct stream stream = stream_open(bytes);
        unsigned *group = checked_malloc(c.count * sizeof(unsigned));
        float *row = checked_malloc(bytes);
        for (size_t i = 0; i < c.count; ++i) {
            reference_embed(r, NULL, c.ids + i * c.length, c.length, row);
            stream_write(&stream, i, 1, row);
            group[i] = language[i];
        }
        free(row);
        reference_sweep(r, &stream, c.count, c.length, counts, group, NULL);
        free(group);
        stream_close(&stream);
        return;
    }

    const struct inkling *k = r->inkling;
    struct domain_routes d = {.row_tokens = c.length, .experts_per_token = m->experts_per_token,
                              .domain_stride = (size_t)m->layers * m->experts};
    const struct inkling_taps taps = {NULL, count_domain_routes, &d};
    for (size_t row = 0; row < c.count; row += DOMAIN_BATCH_ROWS) {
        const size_t n = c.count - row < DOMAIN_BATCH_ROWS ? c.count - row : DOMAIN_BATCH_ROWS;
        struct inkling_state state;
        inkling_begin(k, &state, c.ids + row * c.length, n, c.length);
        d.group = language + row;
        for (unsigned a = 0; a < inkling_applications(k); ++a) {
            const unsigned l = inkling_layer_of(k, a);
            struct inkling_layer y;
            inkling_layer_open(k, l, &y);
            d.counts = counts + (size_t)l * m->experts;  // route decisions are distinct; expert widths are shared
            inkling_apply(k, &state, m->composition->run + a, &y, &taps);
            inkling_layer_close(&y);
            model_drop_pages(m);
        }
        inkling_state_free(k, &state);
        if (c.count > DOMAIN_BATCH_ROWS)
            fprintf(stderr, "experts: domain routes %zu/%zu rows\n", row + n, c.count);
    }
}

static void domain_key(const struct model *m, struct rows c, const uint8_t *language, const char (*checkpoint)[65],
                       const char reference_id[65], char key[65])
{
    char config[65], ids[65], groups[65], rope[65], shape[128];
    char *config_path = model_config_path(m->directory);
    sha256_file(config_path, config);
    free(config_path);
    sha256_bytes((const uint8_t *)c.ids, c.count * c.length * sizeof(*c.ids), ids);
    sha256_bytes(language, c.count, groups);
    const char *scaling = getenv("MODELC_ROPE_SCALING");
    if (!scaling) scaling = "";
    sha256_bytes((const uint8_t *)scaling, strlen(scaling), rope);
    const struct composition *composition = m->composition;
    snprintf(shape, sizeof(shape), "domain-routes-v2:%u:%u:%u:%zu:%zu:%u:%u", m->layers, m->experts, m->experts_per_token,
             c.count, c.length, (unsigned)DOMAIN_BATCH_ROWS, composition->run_count);
    const size_t fixed = 5 * 65 + sizeof(shape), runs = fixed + m->file_count * 64;
    // Four 32-bit integers per application, explicitly little-endian and free of C padding.
    const size_t length = runs + (size_t)composition->run_count * 16;
    uint8_t *identity = calloc(length, 1);
    check(identity, "out of memory");
    memcpy(identity, shape, strlen(shape));
    memcpy(identity + sizeof(shape), config, 65);
    memcpy(identity + sizeof(shape) + 65, ids, 65);
    memcpy(identity + sizeof(shape) + 2 * 65, groups, 65);
    memcpy(identity + sizeof(shape) + 3 * 65, rope, 65);
    memcpy(identity + sizeof(shape) + 4 * 65, reference_id, 65);
    for (size_t i = 0; i < m->file_count; ++i) memcpy(identity + fixed + i * 64, checkpoint[i], 64);
    for (size_t a = 0; a < composition->run_count; ++a) {
        const struct application *app = composition->run + a;
        const uint32_t fields[] = {app->block, app->layer, app->pass, app->control};
        for (size_t i = 0; i < sizeof(fields) / sizeof(*fields); ++i)
            for (unsigned b = 0; b < 4; ++b) identity[runs + a * 16 + i * 4 + b] = (uint8_t)(fields[i] >> (8 * b));
    }
    sha256_bytes(identity, length, key);
    free(identity);
}

static bool domain_load(const char *file, const char key[65], void *data, size_t bytes)
{
    FILE *in = fopen(file, "rb");
    if (!in) return false;
    char identity[65], digest[65], computed[65];
    const bool found = fread(identity, 1, sizeof(identity), in) == sizeof(identity) && !memcmp(identity, key, sizeof(identity))
                       && fread(digest, 1, sizeof(digest), in) == sizeof(digest) && fread(data, 1, bytes, in) == bytes
                       && fgetc(in) == EOF && !ferror(in);
    fclose(in);
    if (!found) return false;
    sha256_bytes(data, bytes, computed);
    return !memcmp(digest, computed, sizeof(digest));
}

// A file written whole or not at all: head then data into a temporary name, synced, then renamed over file.
static bool atomic_write(const char *file, const void *head, size_t head_bytes, const void *data, size_t bytes)
{
    char *temp = checked_malloc(strlen(file) + sizeof(".XXXXXX"));
    sprintf(temp, "%s.XXXXXX", file);
    const int fd = mkstemp(temp);
    FILE *out = fd >= 0 ? fdopen(fd, "wb") : NULL;
    bool ok = out && fwrite(head, 1, head_bytes, out) == head_bytes && fwrite(data, 1, bytes, out) == bytes;
    if (ok) ok = fflush(out) == 0 && fsync(fd) == 0;
    if (out) ok = fclose(out) == 0 && ok;
    else if (fd >= 0) close(fd);
    if (ok) ok = rename(temp, file) == 0;
    if (!ok && fd >= 0) unlink(temp);
    free(temp);
    return ok;
}

static void domain_save(const char *file, const char key[65], const void *data, size_t bytes)
{
    char head[130];
    memcpy(head, key, 65);
    sha256_bytes(data, bytes, head + 65);
    check(atomic_write(file, head, sizeof(head), data, bytes), "experts: could not write domain cache %s", file);
}

static void checkpoint_field(uint8_t **record, void *data, size_t bytes, bool load)
{
    if (load) memcpy(data, *record, bytes);
    else memcpy(*record, data, bytes);
    *record += bytes;
}

void moe_domain_profile(struct moe_sensitivity *s, const struct reference *r, struct rows c, const uint8_t *language,
                        const char *cache, const char (*checkpoint)[65])
{
    if (s->domains) return;
    size_t rows[LANGUAGES] = {0};
    domain_rows(c, language, rows);
    const size_t bytes = LANGUAGES * (size_t)s->layers * s->experts * sizeof(uint64_t);
    uint64_t *counts = checked_malloc(bytes);
    char key[65], *file = NULL;
    if (cache && modelc_reference_id) {
        check(checkpoint, "experts: domain routing cache needs checkpoint hashes");
        domain_key(r->model, c, language, checkpoint, modelc_reference_id, key);
        file = checked_malloc(strlen(cache) + sizeof(".domain-routes"));
        sprintf(file, "%s.domain-routes", cache);
    }
    if (file && domain_load(file, key, counts, bytes)) {
        fprintf(stderr, "experts: reused domain routes from %s\n", file);
    } else {
        fprintf(stderr, "experts: profiling domain routes on %zu training rows (%zu tokens)\n", c.count, c.count * c.length);
        memset(counts, 0, bytes);
        domain_routes(r, c, language, counts);
        if (file) domain_save(file, key, counts, bytes);
    }
    moe_domain_uses(s, rows, counts);
    free(counts), free(file);
}

// Whether stored layer l has an expert collection (a dense layer between MoE layers has none).
static bool moe_layer(const struct model *m, unsigned l)
{
    const struct op *op;
    return calibrate_collection(m->composition, l, &op) != SIZE_MAX;
}

// Whether matrix u is a slot of a MoE collection (its experts are the units past the matrix list).
static bool expert_slot(const struct model *m, size_t u)
{
    const struct matrix_entry *e = m->composition->matrices + u;
    const struct op *op;
    return e->layer >= 0 && (!e->binding || calibrate_collection(m->composition, (unsigned)e->layer, &op) == u);
}

double moe_unit_bytes(const struct model *m, size_t u, unsigned bits)
{
    const size_t C = matrix_count(m), W = m->width;
    if (u >= C) return (double)((expert_file_bytes(m, bits) + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN);
    if (u == 0 || u == C - 1) return (double)pack_bytes(m->vocab, W, bits);
    if (expert_slot(m, u)) return 0;
    const struct tensor *t = m->composition->matrices[u].binding->tensor;
    const size_t columns = (size_t)t->shape[t->rank - 1];
    return (double)pack_bytes(tensor_elements(t) / columns, columns, bits);
}

static bool split_projection_source(const struct composition *c, const struct op *moe, unsigned l)
{
    if (c->residual.kind != RESIDUAL_SUM || c->loop.passes || moe->p.moe.score != SCORE_SOFTMAX
        || moe->p.moe.gate_cap || moe->p.moe.up_cap || c->width % QUANT_GROUP || moe->p.moe.hidden % QUANT_GROUP)
        return false;
    for (enum slot slot = SLOT_EXPERT_GATE; slot <= SLOT_EXPERT_DOWN; ++slot) {
        const struct binding *b = op_binding(c, moe, (int)l, slot);
        if (!b->experts || b->source != SRC_PLAIN || b->stride) return false;
        for (unsigned e = 0; e < moe->p.moe.experts; ++e) {
            const struct tensor *t = b->experts[e];  // composition has already validated each matrix's geometry
            if (!t || (t->dtype != DTYPE_F16 && t->dtype != DTYPE_BF16 && t->dtype != DTYPE_F32)) return false;
        }
    }
    return true;
}

static bool bound_projection_source(const struct composition *c, const struct op *moe, unsigned l)
{
    if (c->checkpoint_layout != CHECKPOINT_BOUND_TEXT_V1 || c->residual.kind != RESIDUAL_HYPER ||
        c->loop.passes || c->run_count != c->layers || moe->p.moe.score != SCORE_SOFTMAX ||
        moe->p.moe.gate_cap || moe->p.moe.up_cap || c->width % QUANT_GROUP || moe->p.moe.hidden % QUANT_GROUP)
        return false;
    const struct binding *gate = op_binding(c, moe, (int)l, SLOT_EXPERT_GATE_UP);
    const struct binding *down = op_binding(c, moe, (int)l, SLOT_EXPERT_DOWN);
    // The bound decoder fits and replays the routed collection separately from the fixed shared weights.
    return gate->tensor && down->tensor && gate->source == SRC_PLAIN && down->source == SRC_PLAIN &&
           !gate->stride && !down->stride && !gate->row0 && !down->row0 &&
           gate->tensor->dtype == DTYPE_BF16 && down->tensor->dtype == DTYPE_BF16;
}

bool moe_projection_supported(const struct model *m)
{
    const struct composition *c = m->composition;
    if (!m->experts) return false;
    for (unsigned l = 0; l < m->layers; ++l) {
        const struct op *moe;
        if (calibrate_collection(c, l, &moe) == SIZE_MAX ||
            moe->p.moe.experts != m->experts || moe->p.moe.hidden != m->expert_hidden) return false;
        const bool stacked = op_binding(c, moe, (int)l, SLOT_EXPERT_GATE_UP)->tensor != NULL;
        if (stacked && bound_projection_source(c, moe, l)) continue;
        if (moe->p.moe.shared_hidden) return false;
        if (stacked) {
            if (c->checkpoint_layout != CHECKPOINT_LOOPED_TEXT_V1 || moe->p.moe.score != SCORE_SIGMOID) return false;
        } else if (c->checkpoint_layout != CHECKPOINT_ROLE_TAGGED || !split_projection_source(c, moe, l)) {
            return false;
        }
    }
    return true;
}

static double adjacent_scalar_error(const struct moe_domains *d, size_t count, size_t e, unsigned width, unsigned domain)
{
    const size_t lo = width - EXPERT_MIN_BITS;
    const uint8_t *evidence = d->evidence + e * EXPERT_WIDTHS + lo;
    if (!(evidence[0] & evidence[1] & (1u << domain))) return NAN;
    const double *error = d->values + (domain * count + e) * EXPERT_WIDTHS + lo;
    return error[0] - error[1];  // measured scalar change, used only to choose which expert to test
}

size_t moe_projection_candidates(const struct sensitivity *s, const unsigned *baseline, double room,
                                  struct moe_projection_candidate *out, size_t *aligned_expert_bytes)
{
    const struct moe_sensitivity *t = s->moe;
    const struct moe_domains *d = t->domains;
    const struct model *m = t->model;
    *aligned_expert_bytes = 0;
    if (!d || !d->evidence || !moe_projection_supported(m)) return 0;
    const size_t core = matrix_count(m), count = s->count - core;
    const unsigned *widths = baseline + core;
    double matrix_bytes = 0;
    size_t padding = 0;
    for (size_t u = 0; u < s->count; ++u) {
        const double bytes = moe_unit_bytes(m, u, baseline[u]);
        matrix_bytes += bytes;
        if (u >= core) {
            *aligned_expert_bytes += (size_t)bytes;
            padding += expert_layout_padding(expert_file_bytes(m, baseline[u]));
        }
    }
    if (matrix_bytes > room) return 0;

    size_t used = 0;
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        struct moe_projection_candidate best = {SIZE_MAX, SIZE_MAX, 1u << g};
        double signal = 0;
        for (unsigned b = 2; b < 4; ++b) {
            const unsigned raised = expert_projection_v1(b, b + 1), lowered = expert_projection_v1(b + 1, b);
            const double extra = moe_unit_bytes(m, core, raised) - moe_unit_bytes(m, core, b);
            size_t trade = SIZE_MAX;
            double trade_signal = 0;
            if (extra) {
                const double saving = moe_unit_bytes(m, core, b + 1) - moe_unit_bytes(m, core, lowered);
                if (saving != extra) continue;  // an equal raw bit exchange can still change the aligned sidecar size
                trade_signal = INFINITY;
                for (size_t e = 0; e < count; ++e)
                    if (widths[e] == b + 1) {
                        const double change = adjacent_scalar_error(d, count, e, b, g);
                        if (change >= 0 && change < trade_signal) trade = e, trade_signal = change;
                    }
                if (trade == SIZE_MAX) continue;
            }
            // Proposals keep the scalar plan's sidecar size. If there is no
            // surviving padding for the identity, even an equal extent trade adds a page.
            const size_t before = expert_layout_padding(expert_file_bytes(m, b))
                                  + (extra && expert_layout_padding(expert_file_bytes(m, b + 1)));
            const size_t after = expert_layout_padding(expert_file_bytes(m, raised))
                                 + (extra && expert_layout_padding(expert_file_bytes(m, lowered)));
            if (padding + after <= before) continue;
            for (size_t e = 0; e < count; ++e)
                if (widths[e] == b) {
                    const double change = adjacent_scalar_error(d, count, e, b, g);
                    if (change > signal && change > trade_signal) {
                        best.expert = e, best.trade = trade, signal = change;
                    }
                }
        }
        if (best.expert == SIZE_MAX) continue;
        size_t i = 0;
        while (i < used && (out[i].expert != best.expert || out[i].trade != best.trade)) ++i;
        if (i == used) out[used++] = best;
        else out[i].domains |= best.domains;
    }
    return used;
}

unsigned *moe_ranks(const struct moe_sensitivity *t)
{
    const size_t E = t->experts;
    unsigned *rank = checked_malloc(t->layers * E * sizeof(unsigned));
    for (size_t l = 0; l < t->layers; ++l)
        for (size_t e = 0; e < E; ++e) {
            unsigned r = 0;
            const uint32_t *u = t->uses + l * E;
            for (size_t k = 0; k < E; ++k) r += u[k] > u[e] || (u[k] == u[e] && k < e);
            rank[l * E + e] = r;
        }
    return rank;
}

double moe_fixed_bytes(const struct model *m)
{
    if (lower_general_kind(m->composition)) return general_fixed_bytes(m);
    double bytes = 0;
    for (size_t i = 0; i < m->tensor_count; ++i)
        if (m->tensors[i].rank == 1) bytes += 2.0 * tensor_elements(m->tensors + i);
    return bytes + 2.0 * m->layers * m->experts * m->width + 64.0 * m->tensor_count;  // routers in FP16, alignment
}

// Allocation options per unit: the widths 0-4, then (with the pair table) the twelve mixed pairs (six affine, six with a
// ternary matrix), then (MXFP4 experts) the source kept as it is, WIDTH_MX4, then (embedding_wide) the embedding at 6
// and at 8 bits.
enum { MOE_OPTIONS = EXPERT_WIDTHS + EXPERT_PAIRS };
static unsigned option_count(const struct moe_sensitivity *t)
{
    return (t->pairs ? MOE_OPTIONS : EXPERT_WIDTHS) + t->mx4 + 2 * t->embedding_wide;
}

// The first of the two wide embedding options (6 bits, then 8), UINT_MAX without them.
static unsigned wide_option(const struct moe_sensitivity *t)
{
    return t->embedding_wide ? option_count(t) - 2 : UINT_MAX;
}

// The MX4 option's index, UINT_MAX without it.
static unsigned mx4_option(const struct moe_sensitivity *t)
{
    return t->mx4 ? option_count(t) - 1 - 2 * t->embedding_wide : UINT_MAX;
}

// A width of a plan (a number, or a projection descriptor) as an option index; UINT_MAX for one outside the table.
static unsigned option_of(const struct moe_sensitivity *t, unsigned width)
{
    if (width == WIDTH_MX4) return mx4_option(t);
    if (width == 6 || width == 8) return t->embedding_wide ? wide_option(t) + (width == 8) : UINT_MAX;
    if (!(width & EXPERT_PROJECTION_FORMAT_V1)) return width < EXPERT_MIN_BITS + EXPERT_WIDTHS ? width - EXPERT_MIN_BITS : UINT_MAX;
    const unsigned gate = expert_gate_width(width), down = expert_down_width(width);
    const bool known = gate >= EXPERT_PAIR_TERNARY && gate <= EXPERT_PAIR_MAX && down >= EXPERT_PAIR_TERNARY && down <= EXPERT_PAIR_MAX
                       && gate != down && width == expert_projection_v1(gate, down);
    return known && t->pairs ? EXPERT_WIDTHS + expert_pair_index(gate, down) : UINT_MAX;
}

static unsigned width_of(const struct moe_sensitivity *t, unsigned option)
{
    if (option >= wide_option(t)) return option == wide_option(t) ? 6 : 8;
    return option == mx4_option(t) ? WIDTH_MX4 : option < EXPERT_WIDTHS ? option + EXPERT_MIN_BITS
           : expert_projection_v1(expert_pair_gate(option - EXPERT_WIDTHS), expert_pair_down(option - EXPERT_WIDTHS));
}

bool moe_mx4_source(const struct model *m)
{
    const struct composition *c = m->composition;
    if (!m->experts || model_expert_matrices(m) != 2 || m->expert_hidden % QUANT_GROUP) return false;  // no gate binding per expert
    for (unsigned l = 0; l < m->layers; ++l) {
        const struct op *moe;
        if (calibrate_collection(c, l, &moe) == SIZE_MAX) continue;
        for (enum slot slot = SLOT_EXPERT_UP; slot <= SLOT_EXPERT_DOWN; slot += SLOT_EXPERT_DOWN - SLOT_EXPERT_UP) {
            const struct binding *b = op_binding(c, moe, (int)l, slot);
            if (!b->experts || !b->expert_scales || b->source != SRC_MXFP4) return false;
            for (unsigned e = 0; e < moe->p.moe.experts; ++e)
                if (!b->expert_scales[e] || b->expert_scales[e]->dtype != DTYPE_U8) return false;
        }
    }
    return true;
}

// The option index of each unit's width; false when a unit's width is not in the table (a plan this table cannot cost).
static bool options_of(const struct sensitivity *s, const unsigned *widths, unsigned *option)
{
    const size_t embedding = matrix_count(s->moe->model) - 1;
    for (size_t u = 0; u < s->count; ++u) {
        option[u] = option_of(s->moe, widths[u]);
        if (option[u] >= option_count(s->moe) || (option[u] >= wide_option(s->moe) && u != embedding)) return false;
    }
    return true;
}

// The KL of expert e (layer x experts + expert) at output error x, or the share of it that part of the error carries (a
// domain's). A line through the origin and the layer's 3-bit probe; with the 4-bit probes (fit_slopes), segments on
// either side of the expert's 3-bit error, so a layer at 4, 3 or 2 bits sums to the fitted curve at that width.
static double expert_kl(const struct moe_sensitivity *t, size_t e, double x, double part)
{
    const size_t l = e / t->experts;
    const double linear = t->kappa[l] * part;
    if (!t->slope) return linear;
    const double three = t->errors[e * EXPERT_WIDTHS + 3 - EXPERT_MIN_BITS];
    if (!(x > 0) || !(three > 0)) return linear;
    return linear * ((three + t->slope[2 * l + (x > three)] * (x - three)) / x);
}

// The anchors around layer l: the first one's index, and l's position between the two in [0, 1] (0 with one anchor).
static unsigned anchor_span(const struct moe_sensitivity *t, unsigned l, double *at)
{
    unsigned a = 0;
    while (a + 2 < t->anchor_count && l > t->anchors[a + 1]) ++a;
    const double f = t->anchor_count < 2 ? 0 : (double)((int)l - (int)t->anchors[a]) / (t->anchors[a + 1] - t->anchors[a]);
    *at = fmin(fmax(f, 0), 1);
    return a;
}

// A layer's KL saturates with its summed error S: KL = a S^p, p from the anchor's 3- and 4-bit probes and linear in the
// layer between anchors. Per layer the chords of that curve from 3 to 4 bits (measured) and from 3 to 2 (extrapolated),
// over kappa. p outside (0, 1) is noise or no saturation: 1, the line through the origin.
// ponytail: p is floored at 0.25 so a noisy probe cannot make 2 bits free (3 to 2 bits gave 0.31 on Qwen4's layer 13,
// 0.63 on Inkling's 8); measure 2 bits on every anchor if the extrapolation is not enough.
static void fit_slopes(struct moe_sensitivity *t)
{
    double *sum = calloc(t->layers, 3 * sizeof(double)), power[MOE_ANCHORS];  // per layer at 2, 3 and 4 bits
    check(sum != NULL, "out of memory");
    for (size_t e = 0; e < (size_t)t->layers * t->experts; ++e)
        for (unsigned b = 2; b <= 4; ++b) sum[e / t->experts * 3 + b - 2] += t->errors[e * EXPERT_WIDTHS + b - EXPERT_MIN_BITS];
    for (unsigned a = 0; a < t->anchor_count; ++a) {
        const unsigned l = t->anchors[a];
        const double *S = sum + 3 * (size_t)l, p = log(t->kappa[l] * S[1] / t->anchor_kl4[a]) / log(S[1] / S[2]);
        power[a] = p > 0 && p < 1 ? fmax(p, 0.25) : 1;
    }
    t->slope = t->kappa + t->layers;
    for (unsigned l = 0; l < t->layers; ++l) {
        double f;
        const unsigned a = anchor_span(t, l, &f);
        const double p = t->anchor_count < 2 ? power[0] : power[a] + f * (power[a + 1] - power[a]);
        for (unsigned side = 0; side < 2; ++side) {
            const double ratio = sum[3 * (size_t)l + (side ? 0 : 2)] / sum[3 * (size_t)l + 1], slope = (1 - pow(ratio, p)) / (1 - ratio);
            t->slope[2 * l + side] = slope > 0 && slope <= 1 ? slope : 1;  // also a width without errors
        }
    }
    free(sum);
}

// Per unit its options (widths 0-4, then the pairs): cost (KL) and bytes, INFINITY where a unit has no such option. Experts take 2-4,
// and the widths of offered (bit b: width b) of 0 (pruned) and 1 (ternary; then only past the first `streamed` ranks
// of their layer by FP uses, the experts the expected budget's mapped prefix holds: T1 is unpacked on the read path).
// A width not measured (NAN) is not offered. A pair with a ternary matrix follows the ternary width's rules: offered, and
// past the first `streamed` ranks (an expert with a ternary matrix is never in the mapped prefix).
static void unit_options(const struct sensitivity *s, double *cost, double *bytes)
{
    const unsigned offered = s->moe->offered;
    unsigned *rank = moe_ranks(s->moe);
    const struct moe_sensitivity *t = s->moe;
    const struct model *m = t->model;
    const size_t C = matrix_count(m);
    const unsigned stride = option_count(t);
    for (size_t u = 0; u < s->count; ++u)
        for (unsigned o = 0; o < stride; ++o) {
            const unsigned b = o < EXPERT_WIDTHS ? EXPERT_MIN_BITS + o : 0;
            double c = INFINITY, n = INFINITY;
            if (u >= C && t->without_experts && t->without_experts[(u - C) / t->experts]) {  // no bytes, pruned
                if (o == WIDTH_PRUNED - EXPERT_MIN_BITS) c = n = 0;
            } else if (o == mx4_option(t)) {  // the source's own values: no error
                if (u >= C) c = 0, n = moe_unit_bytes(m, u, WIDTH_MX4);
            } else if (o >= wide_option(t)) {
                if (u == C - 1) c = t->embedding_wide_kl[o - wide_option(t)], n = moe_unit_bytes(m, u, width_of(t, o));
            } else if (u >= C && o >= EXPERT_WIDTHS) {  // a pair needs its error, and with domains attached its domain errors
                const size_t pair = (u - C) * EXPERT_PAIRS + o - EXPERT_WIDTHS;
                const struct moe_domains *d = t->domains;
                const bool measured = !d || (d->pair_values && d->pair_evidence[pair] & PAIR_OFFERED);
                const bool low_ok = !expert_pair_ternary(o - EXPERT_WIDTHS) || (offered >> WIDTH_TERNARY & 1 && rank[u - C] >= t->streamed);
                c = expert_kl(t, u - C, t->pairs[pair], t->pairs[pair]), n = moe_unit_bytes(m, u, width_of(t, o));
                if (!measured || !low_ok || isnan(c)) c = n = INFINITY;
            } else if (u >= C) {
                const double error = t->errors[(u - C) * EXPERT_WIDTHS + o];
                // a layer keeps its top-k most used experts unpruned, so every token still finds k experts to route to
                const bool low_ok = b >= 2 || (offered >> b & 1 && (b == WIDTH_PRUNED ? rank[u - C] >= m->experts_per_token
                                                                                        : rank[u - C] >= t->streamed));
                c = expert_kl(t, u - C, error, error), n = moe_unit_bytes(m, u, b);
                if (!low_ok || isnan(c)) c = n = INFINITY;
            } else if (o >= EXPERT_WIDTHS) {
                // the head, the embedding and the attention matrices have no mixed pair
            } else if (u == 0 || u == C - 1) {
                if (b >= 3) c = (u ? t->embedding_kl : t->head_kl)[b - 3], n = moe_unit_bytes(m, u, b);
            } else if (b == 4) {
                c = 0, n = moe_unit_bytes(m, u, b);
            }
            cost[u * stride + o] = c, bytes[u * stride + o] = n;
        }
    free(rank);
}

void moe_range(const struct sensitivity *s, double *lo, double *hi)
{
    const unsigned stride = option_count(s->moe);
    double *cost = checked_malloc(s->count * stride * sizeof(double)), *bytes = checked_malloc(s->count * stride * sizeof(double));
    unit_options(s, cost, bytes);
    *lo = *hi = 0;
    for (size_t u = 0; u < s->count; ++u) {
        double a = INFINITY, b = 0;
        for (unsigned o = 0; o < stride; ++o)
            if (isfinite(bytes[u * stride + o])) a = fmin(a, bytes[u * stride + o]), b = fmax(b, bytes[u * stride + o]);
        *lo += a, *hi += b;
    }
    free(cost), free(bytes);
}

double moe_predicted(const struct sensitivity *s, const unsigned *widths)
{
    const unsigned stride = option_count(s->moe);
    double *cost = checked_malloc(s->count * stride * sizeof(double)), *bytes = checked_malloc(s->count * stride * sizeof(double));
    unsigned *option = checked_malloc(s->count * sizeof(unsigned));
    unit_options(s, cost, bytes);
    double sum = options_of(s, widths, option) ? 0 : NAN;
    for (size_t u = 0; u < s->count && !isnan(sum); ++u)  // (gate, up and down slots: their experts are the units)
        if (bytes[u * stride + 4 - EXPERT_MIN_BITS] > 0) sum += cost[u * stride + option[u]];
    free(cost), free(bytes), free(option);
    return sum;
}

static double domain_cost(const struct sensitivity *s, const double *cost, size_t u, unsigned o, unsigned g)
{
    const struct moe_sensitivity *t = s->moe;
    const size_t C = matrix_count(t->model);
    const unsigned stride = option_count(t);
    const double value = cost[u * stride + o];
    if (u < C || !isfinite(value) || o == mx4_option(t)) return value;
    const size_t index = g * (s->count - C) + u - C;
    if (o >= EXPERT_WIDTHS) {
        const unsigned pair = o - EXPERT_WIDTHS;
        return expert_kl(t, u - C, t->pairs[(u - C) * EXPERT_PAIRS + pair], t->domains->pair_values[index * EXPERT_PAIRS + pair]);
    }
    if (!t->domains->per_width) return value * t->domains->values[index];
    return expert_kl(t, u - C, t->errors[(u - C) * EXPERT_WIDTHS + o], t->domains->values[index * EXPERT_WIDTHS + o]);
}

// The summed domain cost of each domain for a choice (an option per unit), and the worst of them.
static double domain_scores(const struct sensitivity *s, const double *cost, const unsigned *choice, double scores[LANGUAGES])
{
    double worst = -INFINITY;
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        double sum = 0;
        for (size_t u = 0; u < s->count; ++u) sum += domain_cost(s, cost, u, choice[u], g);
        scores[g] = sum, worst = fmax(worst, sum);
    }
    return worst;
}

static double choice_bytes(const struct sensitivity *s, const double *bytes, const unsigned *choice)
{
    const unsigned stride = option_count(s->moe);
    double total = 0;
    for (size_t u = 0; u < s->count; ++u) total += bytes[u * stride + choice[u]];
    return total;
}

static void allocate_domains(const struct sensitivity *s, const double *cost, double *bytes, unsigned *choice, unsigned *plans)
{
    struct moe_domains *d = s->moe->domains;
    const size_t C = matrix_count(s->moe->model);
    const unsigned stride = option_count(s->moe);
    const size_t options = s->count * stride;
    double worst = domain_scores(s, cost, choice, d->baseline);
    d->baseline_bytes = choice_bytes(s, bytes, choice);
    double *target = checked_malloc(options * sizeof(*target));
    unsigned *candidate = checked_malloc(s->count * sizeof(*candidate));
    if (plans) memcpy(plans, choice, s->count * sizeof(*plans));
    // Keep the baseline's core and matrix byte cap fixed while trying one choice per training domain.
    for (size_t u = 0; u < C; ++u)
        for (unsigned o = 0; o < stride; ++o)
            if (o != choice[u]) bytes[u * stride + o] = INFINITY;
    for (unsigned g = 0; g < LANGUAGES; ++g) {
        for (size_t u = 0; u < s->count; ++u)
            for (unsigned o = 0; o < stride; ++o)
                target[u * stride + o] = domain_cost(s, cost, u, o, g);
        allocate(target, bytes, s->count, stride, d->baseline_bytes, candidate);
        if (plans) memcpy(plans + (1 + g) * s->count, candidate, s->count * sizeof(*plans));
        double scores[LANGUAGES];
        const double candidate_worst = domain_scores(s, cost, candidate, scores);
        if (candidate_worst < worst) {
            memcpy(choice, candidate, s->count * sizeof(*choice));
            worst = candidate_worst;
        }
    }
    free(candidate), free(target);
}

unsigned *moe_allocate_candidates(const struct sensitivity *s, double room, unsigned *plans)
{
    check(!plans || s->moe->domains, "candidate plans require domain routes");
    const unsigned stride = option_count(s->moe);
    double *cost = checked_malloc(s->count * stride * sizeof(double)), *bytes = checked_malloc(s->count * stride * sizeof(double));
    unit_options(s, cost, bytes);
    unsigned *widths = checked_malloc(s->count * sizeof(unsigned));
    allocate(cost, bytes, s->count, stride, room, widths);
    if (s->moe->domains) allocate_domains(s, cost, bytes, widths, plans);
    if (plans) for (size_t u = 0; u < (1 + LANGUAGES) * s->count; ++u) plans[u] = width_of(s->moe, plans[u]);
    for (size_t u = 0; u < s->count; ++u) widths[u] = width_of(s->moe, widths[u]);
    free(cost), free(bytes);
    return widths;
}

unsigned *moe_allocate(const struct sensitivity *s, double room)
{
    return moe_allocate_candidates(s, room, NULL);
}

double moe_min_bytes(const struct sensitivity *s)
{
    const unsigned stride = option_count(s->moe);
    double *cost = checked_malloc(s->count * stride * sizeof(double)), *bytes = checked_malloc(s->count * stride * sizeof(double));
    unit_options(s, cost, bytes);
    double total = 0;
    for (size_t u = 0; u < s->count; ++u) {
        double least = INFINITY;
        for (unsigned o = 0; o < stride; ++o) least = fmin(least, bytes[u * stride + o]);
        total += least;
    }
    free(cost), free(bytes);
    return total;
}

// The record of each mixed expert: bytes and error, the narrowest scalar width no worse in error (bytes saved), the
// widest one no larger in bytes (error ratio) and the domain where its local error is worst. The scalar widths are
// those the allocator could take: ternary only when offered and past the mapped prefix's ranks.
void moe_projection_json(FILE *out, const struct sensitivity *s, const unsigned *widths)
{
    const struct moe_sensitivity *t = s->moe;
    const struct model *m = t->model;
    if (!t->pairs) return;
    const size_t C = matrix_count(m), units = (size_t)t->layers * t->experts;
    unsigned *rank = moe_ranks(t);
    bool first = true;
    for (size_t u = C; u < s->count; ++u) {
        const unsigned o = option_of(t, widths[u]);
        if (!(widths[u] & EXPERT_PROJECTION_FORMAT_V1) || o >= MOE_OPTIONS) continue;
        const bool ternary_ok = t->offered >> WIDTH_TERNARY & 1 && rank[u - C] >= t->streamed;
        const size_t l = (u - C) / t->experts, e = (u - C) % t->experts, pair = (u - C) * EXPERT_PAIRS + o - EXPERT_WIDTHS;
        const double bytes = moe_unit_bytes(m, u, widths[u]), error = expert_kl(t, u - C, t->pairs[pair], t->pairs[pair]);
        int equal_error = -1, equal_bytes = -1;
        for (unsigned w = ternary_ok ? WIDTH_TERNARY : EXPERT_PAIR_MIN; w <= EXPERT_PAIR_MAX; ++w) {
            const double x = t->errors[(u - C) * EXPERT_WIDTHS + w - EXPERT_MIN_BITS], scalar_error = expert_kl(t, u - C, x, x);
            const double scalar_bytes = moe_unit_bytes(m, u, w);
            if (scalar_error <= error && (equal_error < 0 || scalar_bytes < moe_unit_bytes(m, u, (unsigned)equal_error))) equal_error = (int)w;
            if (scalar_bytes <= bytes) equal_bytes = (int)w;  // widths ascend, so the last one fitting is the widest
        }
        fprintf(out, "%s\n  {\"layer\": %zu, \"expert\": %zu, \"gate_up\": %u, \"down\": %u, \"bytes\": %.0f, \"error\": %.6g, ",
                first ? ",\n \"projection_choices\": [" : ",", l, e, expert_gate_width(widths[u]), expert_down_width(widths[u]), bytes, error);
        first = false;
        if (equal_error >= 0)
            fprintf(out, "\"scalar_at_equal_error\": {\"width\": %d, \"bytes\": %.0f, \"bytes_saved\": %.0f}, ", equal_error,
                    moe_unit_bytes(m, u, (unsigned)equal_error), moe_unit_bytes(m, u, (unsigned)equal_error) - bytes);
        else fputs("\"scalar_at_equal_error\": null, ", out);
        if (equal_bytes >= 0) {
            const double x = t->errors[(u - C) * EXPERT_WIDTHS + equal_bytes - EXPERT_MIN_BITS], scalar_error = expert_kl(t, u - C, x, x);
            fprintf(out, "\"scalar_at_equal_bytes\": {\"width\": %d, \"error\": %.6g, \"error_ratio\": %.6g}", equal_bytes, scalar_error,
                    scalar_error > 0 ? error / scalar_error : 0.0);
        } else fputs("\"scalar_at_equal_bytes\": null", out);
        const struct moe_domains *d = t->domains;
        if (d && d->pair_values) {
            unsigned worst = 0;
            const double *v = d->pair_values + (u - C) * EXPERT_PAIRS + o - EXPERT_WIDTHS;
            for (unsigned g = 1; g < LANGUAGES; ++g)
                if (v[g * units * EXPERT_PAIRS] > v[worst * units * EXPERT_PAIRS]) worst = g;
            fprintf(out, ", \"worst_domain\": {\"name\": \"%s\", \"error\": %.6g}", language_names[worst],
                    expert_kl(t, u - C, t->pairs[pair], v[worst * units * EXPERT_PAIRS]));
        }
        fputc('}', out);
    }
    if (!first) fputs("]", out);
    free(rank);
}

void moe_json(FILE *out, const struct sensitivity *s, const unsigned *widths)
{
    const struct moe_sensitivity *t = s->moe;
    fprintf(out, ",\n \"moe_sensitivity\": {\"predicted_kl\": %.6g, \"weighting\": %u, \"prior\": %g, \"head_kl\": [%.6g, %.6g], "
                 "\"embedding_kl\": [%.6g, %.6g],\n  \"kappa\": [", moe_predicted(s, widths), t->weighting, t->prior,
            t->head_kl[0], t->head_kl[1], t->embedding_kl[0], t->embedding_kl[1]);
    for (unsigned l = 0; l < t->layers; ++l) fprintf(out, "%s%.6g", l ? ", " : "", t->kappa[l]);
    fputs("],\n  \"probes\": [", out);
    for (int i = 0; i < t->probes; ++i)
        fprintf(out, "%s{\"what\": \"%s\", \"measured\": %.6g, \"predicted\": %.6g}", i ? ", " : "", t->probe[i].what,
                t->probe[i].measured, isnan(t->probe[i].predicted) ? -1 : t->probe[i].predicted);
    fputc(']', out);
    if (t->anchor4) fputs(", \"anchor_bits\": 4", out);
    if (t->embedding_wide) fprintf(out, ", \"embedding_wide_kl\": [%.6g, %.6g]", t->embedding_wide_kl[0], t->embedding_wide_kl[1]);
    for (unsigned a = 0; t->slope && a < t->anchor_count; ++a)
        fprintf(out, "%s%.6g%s", a ? ", " : ", \"anchor_kl4\": [", t->anchor_kl4[a], a + 1 < t->anchor_count ? "" : "]");
    if (t->domains) {
        const struct moe_domains *d = t->domains;
        const size_t options = s->count * option_count(t);
        double *cost = checked_malloc(options * sizeof(*cost)), *bytes = checked_malloc(options * sizeof(*bytes));
        unsigned *choice = checked_malloc(s->count * sizeof(*choice));
        unit_options(s, cost, bytes);
        double scores[LANGUAGES];
        const bool known = options_of(s, widths, choice);
        if (known) domain_scores(s, cost, choice, scores);
        else for (unsigned g = 0; g < LANGUAGES; ++g) scores[g] = NAN;
        const size_t expert_widths = (size_t)t->layers * t->experts * EXPERT_WIDTHS;
        const char *proxy = !d->per_width ? "routing-frequency-scaled-local-error"
                            : d->measured_widths != expert_widths ? "domain-measured-local-error-with-routing-fallback"
                            : "domain-measured-local-error";
        fprintf(out, ",\n  \"domain_allocation\": {\"proxy\": \"%s\", \"prior_routes\": %d,"
                     " \"measured_expert_widths\": %zu, \"total_expert_widths\": %zu,"
                     " \"baseline_matrix_bytes\": %.0f, \"selected_matrix_bytes\": %.0f, \"domains\": {",
                proxy, DOMAIN_PRIOR_ROUTES, d->measured_widths, expert_widths, d->baseline_bytes,
                known ? choice_bytes(s, bytes, choice) : NAN);
        for (unsigned g = 0; g < LANGUAGES; ++g)
            fprintf(out, "%s\"%s\": {\"training_rows\": %zu, \"measured_expert_widths\": %zu,"
                         " \"baseline_proxy\": %.9g, \"selected_proxy\": %.9g}",
                    g ? ", " : "", language_names[g], d->rows[g], d->measured_by_domain[g], d->baseline[g], scores[g]);
        fputs("}}", out);
        free(choice), free(bytes), free(cost);
    }
    fputc('}', out);
}

// ---- Measurement ----

// Limit the scorer's own sweeps to the unchanged layers. A different row batch changes the bits of MoE products.
static struct stream probe_prefix(const struct model *m, struct rows held, unsigned from)
{
    struct stream prefix = {.fd = -1};
    const struct composition *c = m->composition;
    if (!from || from >= m->layers || c->loop.passes) return prefix;
    const bool bound = c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1;
    if (bound) {
        if (c->run_count != m->layers) return prefix;
        for (unsigned l = 0; l < c->run_count; ++l) if (c->run[l].layer != l) return prefix;
    } else if (c->checkpoint_layout != CHECKPOINT_ROLE_TAGGED) return prefix;

    struct model cut = *m;
    struct composition run = *c;
    if (bound) run.run_count = from, cut.composition = &run;
    else cut.layers = from;
    struct reference r;
    reference_map(&r, &cut);
    const size_t T = held.length - 1;
    if (bound) {
        prefix = bound_text_sweep(&r, (struct rows){held.ids, held.count, T}, held.length, NULL, NULL);
    } else {
        prefix = stream_open(T * m->width * sizeof(float));
        float *row = checked_malloc(prefix.row_bytes);
        for (size_t j = 0; j < held.count; ++j) {
            reference_embed(&r, NULL, held.ids + j * held.length, T, row);
            stream_write(&prefix, j, 1, row);
        }
        free(row);
        reference_sweep(&r, &prefix, held.count, T, NULL, NULL, NULL);
    }
    reference_close(&r);
    return prefix;
}

static double moe_probe_from(const struct model *m, uint8_t *const *packed, const unsigned *bits, const unsigned *expert_bits,
                             struct rows held, const uint32_t *top, const float *logp, unsigned from, const struct stream *prefix)
{
    struct reference p;
    reference_map(&p, m);
    p.packed = packed, p.bits = bits, p.expert_bits = expert_bits;
    struct score *scores = checked_malloc(held.count * sizeof(struct score));
    if (prefix && prefix->fd >= 0) reference_score_kl_from(&p, held, from, prefix, scores, top, logp);
    else reference_score_kl(&p, held.ids, held.count, held.length, scores, top, logp);
    double kl = 0, tokens = 0;
    for (size_t i = 0; i < held.count; ++i) kl += scores[i].kl, tokens += scores[i].tokens;
    free(scores);
    p.packed = NULL, p.bits = NULL, p.expert_bits = NULL;
    reference_close(&p);
    return kl / tokens;
}

double moe_probe(const struct model *m, uint8_t *const *packed, const unsigned *bits, const unsigned *expert_bits,
                 struct rows held, const uint32_t *top, const float *logp)
{
    return moe_probe_from(m, packed, bits, expert_bits, held, top, logp, 0, NULL);
}

// A vocabulary matrix (the head against h, the embedding to nearest) at bits into codes, 4,096 rows at a time.
static void word_codes(const struct tensor *t, size_t rows, size_t W, const double *h, unsigned bits, uint8_t *codes)
{
    double *copy = h ? checked_malloc(W * W * sizeof(double)) : identity_moment(W);
    if (h) memcpy(copy, h, W * W * sizeof(double));
    struct rotation rotation = rotation_make(W);
    struct prepared p;
    quant_prepare(copy, W, &rotation, &p);
    free(copy), rotation_free(&rotation);
    quantize_rows(NULL, t, rows, W, &p, bits, NULL, codes, 0);
    quant_prepared_free(&p);
}

static void moe_allocate_table(const struct model *m, struct sensitivity *s)
{
    const size_t C = matrix_count(m), E = m->experts, L = m->layers;
    memset(s, 0, sizeof(*s));
    s->count = C + L * E;
    s->labels = checked_malloc(s->count * sizeof(*s->labels));
    s->elements = checked_malloc(s->count * sizeof(*s->elements));
    s->moe = calloc(1, sizeof(*s->moe));
    check(s->moe != NULL, "out of memory");
    struct moe_sensitivity *t = s->moe;
    t->model = m, t->layers = m->layers, t->experts = m->experts;
    t->errors = checked_malloc(L * E * EXPERT_WIDTHS * sizeof(double));
    if (moe_pairs_enabled(m)) {
        t->pairs = checked_malloc(L * E * EXPERT_PAIRS * sizeof(double));
        for (size_t i = 0; i < L * E * EXPERT_PAIRS; ++i) t->pairs[i] = NAN;
    }
    t->uses = calloc(L * E, sizeof(uint32_t));
    t->residual = checked_malloc(L * sizeof(double)), t->kappa = checked_malloc(3 * L * sizeof(double));  // then slope's
    check(t->uses != NULL, "out of memory");
    for (size_t u = 0; u < s->count; ++u) {
        if (u < C) {
            matrix_label(m, u, s->labels[u]);
            const struct binding *b = m->composition->matrices[u].binding;
            s->elements[u] = u == 0 || u == C - 1 ? (uint64_t)m->vocab * m->width
                             : expert_slot(m, u) ? 0 : tensor_elements(b->tensor);
        } else {
            snprintf(s->labels[u], 16, "%zu.e%zu", (u - C) / E, (u - C) % E);
            s->elements[u] = (uint64_t)model_expert_matrices(m) * m->expert_hidden * model_expert_width(m);
        }
    }
    // The anchors and the check layer among the layers with experts (all of them in most MoE models).
    unsigned *moe = checked_malloc(L * sizeof(unsigned)), n = 0;
    t->without_experts = checked_malloc(L * sizeof(bool));
    for (unsigned l = 0; l < L; ++l)
        if (!(t->without_experts[l] = !moe_layer(m, l))) moe[n++] = l;
    check(n, "experts: no layer has experts");
    const unsigned wanted[MOE_ANCHORS] = {moe[0], moe[n > 1], moe[n / 12], moe[n / 3], moe[2 * n / 3], moe[n - 1]};
    t->check_layer = moe[n / 3];
    t->anchor_count = 0;
    for (unsigned l = 0; l < L; ++l)
        for (unsigned a = 0; a < MOE_ANCHORS; ++a)
            if (wanted[a] == l) { t->anchors[t->anchor_count++] = l; break; }
    free(moe);
}

enum { SOURCE_COUNT = SRC_MXFP8 + 1 };

// Two complete layers per checkpoint encoding, plus the layer used by the existing quality probes.
static void anchor_widths(const struct composition *c, unsigned probe, enum source *source, unsigned *wanted)
{
    unsigned first[SOURCE_COUNT] = {UINT32_MAX, UINT32_MAX, UINT32_MAX}, last[SOURCE_COUNT] = {0};
    for (unsigned l = 0; l < c->layers; ++l) {
        const struct op *op;
        check(calibrate_collection(c, l, &op) != SIZE_MAX, "MODELC_MOE_ANCHOR: layer %u has no expert collection", l);
        const struct binding *gate = op_binding(c, op, l, SLOT_EXPERT_GATE_UP);
        const struct binding *down = op_binding(c, op, l, SLOT_EXPERT_DOWN);
        check(gate->tensor && down->tensor && gate->source == down->source,
              "MODELC_MOE_ANCHOR: layer %u needs a single source encoding for its expert matrices", l);
        const enum source format = source[l] = gate->source;
        if (first[format] == UINT32_MAX) first[format] = l;
        last[format] = l;
        wanted[l] = 1u << WIDTH_PRUNED | 1u << 4;
    }
    for (int format = 0; format < SOURCE_COUNT; ++format)
        if (first[format] != UINT32_MAX) wanted[first[format]] = wanted[last[format]] = ~0u;
    wanted[probe] = ~0u;
}

static int ratio_order(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static bool anchor_errors(struct moe_sensitivity *t, const enum source *source, bool strict)
{
    const size_t count = (size_t)t->layers * t->experts;
    double *ratios = checked_malloc(count * sizeof(*ratios));
    size_t estimated = 0;
    for (int format = 0; format < SOURCE_COUNT; ++format)
        for (unsigned b = WIDTH_TERNARY; b < 4; ++b) {
            size_t samples = 0;
            for (size_t u = 0; u < count; ++u) {
                const double *error = t->errors + u * EXPERT_WIDTHS;
                if (source[u / t->experts] == (enum source)format && t->uses[u] >= QUANT_GROUP
                    && error[4] > 0 && isfinite(error[b]))
                    ratios[samples++] = error[b] / error[4];
            }
            qsort(ratios, samples, sizeof(*ratios), ratio_order);
            const double median = samples ? (ratios[(samples - 1) / 2] + ratios[samples / 2]) / 2 : NAN;
            for (size_t u = 0; u < count; ++u) {
                double *error = t->errors + u * EXPERT_WIDTHS;
                if (source[u / t->experts] != (enum source)format || !isnan(error[b])) continue;
                if (!isfinite(median) || median <= 0 || !isfinite(error[4]) || error[4] <= 0) {
                    if (strict)
                        fail("MODELC_MOE_ANCHOR: no usable 4-bit ratio in format %d, width %u (run full sensitivity)", format, b);
                    free(ratios);
                    return false;
                }
                error[b] = error[4] * median;
                ++estimated;
            }
        }
    fprintf(stderr, "experts: 4-bit anchors estimated %zu of %zu quantized expert widths\n", estimated, 4 * count);
    free(ratios);
    return true;
}

// The widths measure_routed_experts measures on every layer. MXFP4 experts keep their source at fewer bytes than 4 bits
// and no error (WIDTH_MX4), so 4 bits is not measured. Pruned and ternary experts are offered only on request
// (MODELC_MOE_LOW), so only then measured everywhere (the check layer measures them for its probes); a table without
// them is a miss for a later request (low_widths_measured).
static unsigned routed_widths(const struct moe_sensitivity *t)
{
    const unsigned all = (1u << (EXPERT_MIN_BITS + EXPERT_WIDTHS)) - (1u << EXPERT_MIN_BITS);
    const unsigned low = (1u << WIDTH_PRUNED | 1u << WIDTH_TERNARY) & ~t->offered;
    return (t->mx4 ? all & ~(1u << 4) : all) & ~low;
}

// Whether every measured layer of a loaded table has the low widths offered asks for (tables before routed_widths
// measured them all).
static bool low_widths_measured(const struct moe_sensitivity *t)
{
    for (size_t l = 0; l < t->layers; ++l) {
        unsigned found = 0, any = 0;
        for (size_t e = 0; e < t->experts; ++e)
            for (unsigned b = 0; b < EXPERT_WIDTHS; ++b)
                if (isfinite(t->errors[(l * t->experts + e) * EXPERT_WIDTHS + b])) found |= 1u << (b + EXPERT_MIN_BITS), any = 1;
        if (any && (t->offered & (1u << WIDTH_PRUNED | 1u << WIDTH_TERNARY) & ~found)) return false;
    }
    return true;
}

static unsigned moe_probe_widths(const struct moe_sensitivity *t, unsigned *widths)
{
    for (unsigned a = 0; a < t->anchor_count; ++a) widths[t->anchors[a]] |= 1u << 3 | (t->probe4 ? 1u << 4 : 0);
    const unsigned check_layer = t->check_layer;
    widths[check_layer] |= 1u << 2 | 1u << WIDTH_TERNARY;
    return check_layer;
}

// ---- Partial results: a measurement that stops resumes at its finished layers ----

// One layer's results (uses, errors, pairs, domain tables and the codes kept for the probes) are written when the layer
// ends, under CACHE.partial/, each file keyed by the cache key and the run's settings. A layer's measurement reads only
// the FP carry (replayed, not stored) and its own inputs, so a restored layer gives the bytes an uninterrupted run would.
struct moe_partial {
    char *dir, key[65];
    struct moe_sensitivity *t;
    const struct expert_domains *domains;
    bool *restored;
    uint8_t *payload;
    size_t bytes;
    struct expert_measure_resume resume;
};

static char *partial_file(const struct moe_partial *p, const char *name, unsigned layer, int width, char key[65])
{
    char identity[160];
    snprintf(identity, sizeof(identity), "moe-partial-v1:%s:%s:%u:%d", p->key, name, layer, width);
    sha256_bytes((const uint8_t *)identity, strlen(identity), key);
    char *file = checked_malloc(strlen(p->dir) + strlen(name) + 48);
    if (width < 0) sprintf(file, "%s/%s-%u", p->dir, name, layer);
    else sprintf(file, "%s/%s-%u.w%d", p->dir, name, layer, width);
    return file;
}

static const char *env_or_dash(const char *name)
{
    const char *v = getenv(name);
    return v ? v : "-";
}

// The layer's fixed-size record: what the arrays hold for it, then the digests of its kept codes (see partial_save).
static void partial_payload(struct moe_partial *p, unsigned layer, bool load)
{
    const struct moe_sensitivity *t = p->t;
    const struct expert_domains *d = p->domains;
    const size_t E = t->experts, units = (size_t)t->layers * E, first = layer * E;
    uint8_t *record = p->payload;
    checkpoint_field(&record, t->uses + first, E * sizeof(uint32_t), load);
    checkpoint_field(&record, t->errors + first * EXPERT_WIDTHS, E * EXPERT_WIDTHS * sizeof(double), load);
    if (t->pairs) checkpoint_field(&record, t->pairs + first * EXPERT_PAIRS, E * EXPERT_PAIRS * sizeof(double), load);
    if (!d) return;
    for (unsigned g = 0; g < LANGUAGES; ++g) checkpoint_field(&record, d->counts + g * units + first, E * sizeof(uint64_t), load);
    checkpoint_field(&record, d->errors + first * EXPERT_WIDTHS * LANGUAGES, E * EXPERT_WIDTHS * LANGUAGES * sizeof(double), load);
    if (d->pair_errors)
        checkpoint_field(&record, d->pair_errors + first * EXPERT_PAIRS * LANGUAGES, E * EXPERT_PAIRS * LANGUAGES * sizeof(double), load);
}

// Every file of the directory (other keys' leftovers and temporaries too), then the directory.
static void partial_remove(struct moe_partial *p)
{
    DIR *dir = opendir(p->dir);
    if (!dir) return;
    for (struct dirent *entry; (entry = readdir(dir));) {
        char *file = checked_malloc(strlen(p->dir) + strlen(entry->d_name) + 2);
        sprintf(file, "%s/%s", p->dir, entry->d_name);
        if (entry->d_name[0] != '.') unlink(file);
        free(file);
    }
    closedir(dir);
    rmdir(p->dir);
}

static void partial_save(void *context, unsigned layer, uint8_t *const *codes)
{
    struct moe_partial *p = context;
    char key[65], (*digest)[65] = (char (*)[65])(p->payload + p->bytes - EXPERT_WIDTHS * 65);
    bool ok = true;
    memset(digest, 0, EXPERT_WIDTHS * 65);
    for (unsigned w = 0; w < EXPERT_WIDTHS; ++w) {
        if (!codes[w]) continue;
        char *file = partial_file(p, "codes", layer, (int)w, key);
        const size_t bytes = layer_expert_bytes(p->t->model, NULL, w + EXPERT_MIN_BITS);
        sha256_bytes(codes[w], bytes, digest[w]);
        ok = atomic_write(file, NULL, 0, codes[w], bytes) && ok;
        free(file);
    }
    partial_payload(p, layer, false);
    char *file = partial_file(p, "layer", layer, -1, key), head[130];
    memcpy(head, key, 65);
    sha256_bytes(p->payload, p->bytes, head + 65);
    ok = atomic_write(file, head, sizeof(head), p->payload, p->bytes) && ok;
    free(file);
    if (!ok) fprintf(stderr, "experts: could not save layer %u under %s; a resume measures it again\n", layer, p->dir);
    // Test hook: end the process right after this layer's record, as a crash would.
    const char *stop = getenv("MODELC_TEST_STOP_AFTER_LAYER");
    if (ok && stop && (unsigned)atoi(stop) == layer) fflush(stderr), _exit(75);
}

static void partial_load(void *context, unsigned layer, uint8_t *const *codes)
{
    struct moe_partial *p = context;
    for (unsigned w = 0; w < EXPERT_WIDTHS; ++w) {
        if (!codes[w]) continue;
        char key[65], *file = partial_file(p, "codes", layer, (int)w, key);
        const size_t bytes = layer_expert_bytes(p->t->model, NULL, w + EXPERT_MIN_BITS);
        FILE *in = fopen(file, "rb");
        check(in && fread(codes[w], 1, bytes, in) == bytes, "experts: %s changed while resuming", file);
        fclose(in);
        free(file);
    }
}

// Binds the files to the run: the cache key (checkpoint, rows, weighting, prior) and the settings that change what a
// layer's numbers are.
static void partial_open(struct moe_partial *p, const char *table_file, const char *table_key, struct moe_sensitivity *t,
                         const struct expert_domains *domains, const uint8_t *language, size_t rows)
{
    memset(p, 0, sizeof(*p));
    char languages[65] = "-", identity[512];
    p->domains = domains && domains->counts ? domains : NULL;
    if (p->domains) sha256_bytes(language, rows, languages);
    snprintf(identity, sizeof(identity), "moe-partial-run-v1:%s:%d:%d:%s:%s:%s:%s:%s:%s", table_key, t->anchor4, t->pairs != NULL,
             languages, env_or_dash("MODELC_MOE_REFIT"), env_or_dash("MODELC_MOE_LOW"), env_or_dash("MODELC_MOE_PROJECTION"),
             env_or_dash("MODELC_MOE_OLD"), env_or_dash("MODELC_MOE_ANCHOR"));
    sha256_bytes((const uint8_t *)identity, strlen(identity), p->key);
    p->dir = checked_malloc(strlen(table_file) + sizeof(".partial"));
    sprintf(p->dir, "%s.partial", table_file);
    p->t = t;
    const size_t E = t->experts;
    p->bytes = E * (sizeof(uint32_t) + EXPERT_WIDTHS * sizeof(double) + (t->pairs ? EXPERT_PAIRS * sizeof(double) : 0));
    if (p->domains)
        p->bytes += E * LANGUAGES * (sizeof(uint64_t) + EXPERT_WIDTHS * sizeof(double)
                                     + (p->domains->pair_errors ? EXPERT_PAIRS * sizeof(double) : 0));
    p->bytes += EXPERT_WIDTHS * 65;
    p->payload = checked_malloc(p->bytes);
    p->restored = calloc(t->layers, sizeof(bool));
    check(p->restored != NULL, "out of memory");
    p->resume = (struct expert_measure_resume){.restored = p->restored, .save = partial_save, .load = partial_load, .context = p};
    check(!mkdir(p->dir, 0777) || errno == EEXIST, "experts: cannot create %s", p->dir);
}

static void partial_close(struct moe_partial *p)
{
    free(p->dir), free(p->payload), free(p->restored);
}

// A layer is restored when its record and the kept codes keep asks for (digest in the record) all check out.
static void partial_restore(struct moe_partial *p, const unsigned *keep)
{
    unsigned count = 0;
    for (unsigned l = 0; l < p->t->layers; ++l) {
        char key[65], *file = partial_file(p, "layer", l, -1, key);
        bool ok = domain_load(file, key, p->payload, p->bytes);
        free(file);
        const char (*digest)[65] = (const char (*)[65])(p->payload + p->bytes - EXPERT_WIDTHS * 65);
        for (unsigned w = 0; ok && w < EXPERT_WIDTHS; ++w) {
            if (!(keep[l] >> (w + EXPERT_MIN_BITS) & 1) || w + EXPERT_MIN_BITS == WIDTH_PRUNED) continue;
            char got[65];
            file = partial_file(p, "codes", l, (int)w, key);
            ok = file_exists(file) && (sha256_file(file, got), !memcmp(got, digest[w], 65));
            free(file);
        }
        if (!ok) continue;
        partial_payload(p, l, true);
        p->restored[l] = true;
        ++count;
    }
    fprintf(stderr, "experts: %u/%u layers restored from %s\n", count, p->t->layers, p->dir);
}

// The teacher's top tokens on the held-out rows, kept beside the layers: the reference pass is a whole forward.
static bool partial_teacher(struct moe_partial *p, uint32_t *top, float *logp, size_t n, bool load)
{
    char key[65], *file = partial_file(p, "teacher", 0, -1, key);
    const size_t bytes = n * (sizeof(uint32_t) + sizeof(float));
    uint8_t *both = checked_malloc(bytes);
    bool ok;
    if (load) {
        ok = domain_load(file, key, both, bytes);
        if (ok) memcpy(top, both, n * sizeof(uint32_t)), memcpy(logp, both + n * sizeof(uint32_t), n * sizeof(float));
    } else {
        char head[130];
        memcpy(both, top, n * sizeof(uint32_t)), memcpy(both + n * sizeof(uint32_t), logp, n * sizeof(float));
        memcpy(head, key, 65);
        sha256_bytes(both, bytes, head + 65);
        ok = atomic_write(file, head, sizeof(head), both, bytes);
    }
    free(both), free(file);
    return ok;
}

static void moe_measure(const struct reference *r, struct rows c, struct rows held, unsigned weighting, double prior,
                        struct sensitivity *s, float *targets, const struct expert_domains *domains,
                        struct moe_partial *partial)
{
    const struct model *m = r->model;
    struct moe_sensitivity *t = s->moe;
    const bool spill = memory_budget && m->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1;
    const size_t C = matrix_count(m), E = m->experts, L = m->layers, W = m->width, T = held.length - 1;
    // The teacher: the FP reference's top tokens on the held-out rows.
    uint32_t *top = checked_malloc(held.count * T * REFERENCE_TOP * sizeof(uint32_t));
    float *logp = checked_malloc(held.count * T * REFERENCE_TOP * sizeof(float));
    const size_t top_count = held.count * T * REFERENCE_TOP;
    const double phase = seconds();
    if (partial && partial_teacher(partial, top, logp, top_count, true)) {
        fprintf(stderr, "experts: reference pass restored from %s\n", partial->dir);
    } else {
        fprintf(stderr, "experts: reference pass on %zu held-out rows\n", held.count);
        struct score *scores = checked_malloc(held.count * sizeof(struct score));
        reference_score_rows(r, held.ids, held.count, held.length, scores, top, logp);
        free(scores);
        if (partial) partial_teacher(partial, top, logp, top_count, false);
        fprintf(stderr, "experts: reference pass done (%.0f s)\n", seconds() - phase);
    }
    // The experts; anchors keep their 3-bit codes (and 4-bit ones for probe4), the second anchor its 2-bit codes too (the
    // probes).
    unsigned *keep = calloc(L, sizeof(unsigned));
    uint8_t **kept = calloc(L * EXPERT_WIDTHS, sizeof(uint8_t *));
    check(keep && kept, "out of memory");
    const unsigned check_layer = moe_probe_widths(t, keep);
    keep[check_layer] |= 1u << WIDTH_PRUNED;  // its pruned probe, measured there whatever routed_widths says
    if (partial) partial_restore(partial, keep);
    fprintf(stderr, "experts: measuring %zu layers of %zu experts\n", L, E);
    const double layers_start = seconds();
    double *head = checked_malloc(W * W * sizeof(double));
    const struct expert_options options = {.weighting = weighting, .prior = prior, .focus = -1, .widths = routed_widths(t)};
    if (r->inkling) {
        enum source *source = t->anchor4 ? checked_malloc(L * sizeof(*source)) : NULL;
        unsigned *wanted = t->anchor4 ? checked_malloc(L * sizeof(*wanted)) : NULL;
        if (wanted) anchor_widths(m->composition, check_layer, source, wanted);
        measure_applied_experts(r, c, wanted, t->errors, t->pairs, t->uses, keep, kept, t->residual, head, targets, domains);
        if (source) anchor_errors(t, source, true);
        free(wanted), free(source);
    } else measure_routed_experts(r, c, &options, t->errors, t->pairs, targets, t->uses, keep, kept, t->residual, head, domains, NULL);
    fprintf(stderr, "experts: layers done (%.0f s); quality probes follow\n", seconds() - layers_start);
    const double probes_start = seconds();

    uint8_t **packed = calloc(C, sizeof(uint8_t *));
    unsigned *bits = checked_malloc(C * sizeof(unsigned)), *expert_bits = checked_malloc(L * E * sizeof(unsigned));
    check(packed != NULL, "out of memory");
    for (size_t i = 0; i < C; ++i) bits[i] = 4;
    double anchor_kappa[MOE_ANCHORS];
    struct stream prefix = probe_prefix(m, held, check_layer);
    for (unsigned a = 0; a < t->anchor_count; ++a) {  // every expert of the anchor layer at 3 bits (then at 4: probe4)
        const unsigned l = t->anchors[a];
        const struct op *op;
        const size_t slot = calibrate_collection(m->composition, l, &op);
        double sum = 0;
        for (size_t e = 0; e < E; ++e) sum += t->errors[(l * E + e) * EXPERT_WIDTHS + 3 - EXPERT_MIN_BITS];
        packed[slot] = kept[l * EXPERT_WIDTHS + 3 - EXPERT_MIN_BITS], bits[slot] = 3;
        const double kl = moe_probe_from(m, packed, bits, NULL, held, top, logp, check_layer, l >= check_layer ? &prefix : NULL);
        if (spill) scratch_drop(packed[slot]);
        packed[slot] = NULL;
        anchor_kappa[a] = kl / sum;
        snprintf(t->probe[t->probes].what, 48, "layer %u, all experts at 3 bits", l);
        t->probe[t->probes].measured = kl, t->probe[t->probes++].predicted = NAN;
        fprintf(stderr, "experts: layer %u at 3 bits: KL %.6f nat, summed error %.4g, factor %.4g\n", l, kl, sum, anchor_kappa[a]);
        if (!t->probe4) continue;
        packed[slot] = kept[l * EXPERT_WIDTHS + 4 - EXPERT_MIN_BITS], bits[slot] = 4;
        t->anchor_kl4[a] = moe_probe_from(m, packed, bits, NULL, held, top, logp, check_layer, l >= check_layer ? &prefix : NULL);
        if (spill) scratch_drop(packed[slot]);
        packed[slot] = NULL;
        fprintf(stderr, "experts: layer %u at 4 bits: KL %.6f nat\n", l, t->anchor_kl4[a]);
    }
    for (unsigned l = 0; l < L; ++l) {  // log-linear between anchors
        double f;
        const unsigned a = anchor_span(t, l, &f);
        const double k0 = fmax(anchor_kappa[a], 1e-12), k1 = t->anchor_count < 2 ? k0 : fmax(anchor_kappa[a + 1], 1e-12);
        t->kappa[l] = exp(log(k0) + f * (log(k1) - log(k0)));
    }
    if (t->probe4) fit_slopes(t);
    // The proxy's check on one layer: all at 2 bits, and the coldest and hottest quarter at 2 bits, the rest at 3
    // (per-expert widths, as the allocator will choose them); then the coldest quarter pruned, and ternary.
    {
        const unsigned l = check_layer;
        const struct op *op;
        const size_t slot = calibrate_collection(m->composition, l, &op);
        uint32_t *order = checked_malloc(E * sizeof(uint32_t));
        for (size_t e = 0; e < E; ++e) order[e] = (uint32_t)e;
        for (size_t i = 1; i < E; ++i)  // by FP uses, coldest first (ties: lower id)
            for (size_t j = i; j > 0 && t->uses[l * E + order[j]] < t->uses[l * E + order[j - 1]]; --j) {
                const uint32_t x = order[j];
                order[j] = order[j - 1], order[j - 1] = x;
            }
        static const char *const what[5] = {"all experts at 2 bits", "coldest quarter at 2 bits", "hottest quarter at 2 bits",
                                            "coldest quarter pruned", "coldest quarter ternary"};
        for (int which = 0; which < 5; ++which) {
            for (size_t i = 0; i < L * E; ++i) expert_bits[i] = 3;
            if (which == 0) for (size_t e = 0; e < E; ++e) expert_bits[l * E + e] = 2;
            else for (size_t i = 0; i < E / 4; ++i)
                expert_bits[l * E + order[which == 2 ? E - 1 - i : i]] = which < 3 ? 2 : which == 3 ? WIDTH_PRUNED : WIDTH_TERNARY;
            uint8_t *mixed = checked_malloc(layer_expert_bytes(m, expert_bits + l * E, 0));
            double predicted = 0;
            for (size_t e = 0, at = 0; e < E; ++e) {
                const unsigned b = expert_bits[l * E + e];
                const size_t bytes = expert_bytes(m, b);
                if (bytes) memcpy(mixed + at, kept[l * EXPERT_WIDTHS + b - EXPERT_MIN_BITS] + e * bytes, bytes), at += bytes;
                const double error = t->errors[(l * E + e) * EXPERT_WIDTHS + b - EXPERT_MIN_BITS];
                predicted += expert_kl(t, l * E + e, error, error);
            }
            if (spill)
                for (unsigned b = WIDTH_TERNARY; b <= 4; ++b) scratch_drop(kept[l * EXPERT_WIDTHS + b - EXPERT_MIN_BITS]);
            packed[slot] = mixed, bits[slot] = 3;
            const double kl = moe_probe_from(m, packed, bits, expert_bits, held, top, logp, check_layer, &prefix);
            packed[slot] = NULL;
            free(mixed);
            snprintf(t->probe[t->probes].what, 48, "layer %u, %s", l, what[which]);
            t->probe[t->probes].measured = kl, t->probe[t->probes++].predicted = predicted;
            fprintf(stderr, "experts: %s: KL %.6f nat, predicted %.6f\n", t->probe[t->probes - 1].what, kl, predicted);
        }
        free(order);
    }
    // The head (against its input moment) and the embedding (to nearest) at 3 and 4 bits; with embedding_wide the
    // embedding at 6 and 8 too (a token reads one row of it, so its width costs bytes but no decode bandwidth).
    const struct tensor *head_tensor = m->composition->matrices[0].binding->tensor;  // the tied head: the embedding
    const struct tensor *embedding = m->tied_embeddings ? head_tensor : m->composition->matrices[C - 1].binding->tensor;
    for (int which = 0; which < 2; ++which) {
        if (prefix.fd >= 0 && (which || m->tied_embeddings)) stream_close(&prefix);
        for (unsigned b = 3; b <= (which && t->embedding_wide ? 8 : 4); b += b < 4 ? 1 : 2) {
            const size_t i = which ? C - 1 : 0;
            check(which ? !m->tied_embeddings : true, "experts: tied embeddings are not measured apart");
            uint8_t *codes = checked_malloc(pack_bytes(m->vocab, W, b));
            word_codes(which ? embedding : head_tensor, m->vocab, W, which ? NULL : head, b, codes);
            packed[i] = codes, bits[i] = b;
            const double kl = moe_probe_from(m, packed, bits, NULL, held, top, logp, check_layer, &prefix);
            packed[i] = NULL, bits[i] = 4;
            free(codes);
            *(b > 4 ? t->embedding_wide_kl + (b == 8) : (which ? t->embedding_kl : t->head_kl) + b - 3) = kl;
            fprintf(stderr, "experts: %s at %u bits: KL %.6f nat\n", which ? "embedding" : "head", b, kl);
        }
    }
    for (size_t i = 0; i < L * EXPERT_WIDTHS; ++i)
        if (spill) scratch_unmap_reclaimable(kept[i]);
        else scratch_unmap(kept[i], layer_expert_bytes(m, NULL, i % EXPERT_WIDTHS + EXPERT_MIN_BITS));
    free(kept), free(keep), free(packed), free(bits), free(expert_bits), free(head), free(top), free(logp);
    fprintf(stderr, "experts: probes done (%.0f s)\n", seconds() - probes_start);
}

// ---- The cache: a JSON table and the targets file beside it ----

static void moe_key(const struct model *m, const char (*checkpoint)[65], struct rows c, struct rows held, unsigned weighting,
                    double prior, char key[65])
{
    const bool bound = m->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1;
    const size_t size = 16 + m->file_count * 64 + (c.count * c.length + held.count * held.length) * sizeof(uint32_t)
                        + 32 + (bound ? 224 : 0);
    uint8_t *bytes = checked_malloc(size);
    size_t used = 0;
    const int version = MOE_VERSION;
    memcpy(bytes, &version, sizeof(version)), used += sizeof(version);
    for (size_t i = 0; checkpoint && i < m->file_count; ++i) memcpy(bytes + used, checkpoint[i], 64), used += 64;
    memcpy(bytes + used, &m->layers, sizeof(m->layers)), used += sizeof(m->layers);  // a cut model is another table
    memcpy(bytes + used, &weighting, sizeof(weighting)), used += sizeof(weighting);
    memcpy(bytes + used, &prior, sizeof(prior)), used += sizeof(prior);
    memcpy(bytes + used, c.ids, c.count * c.length * sizeof(uint32_t)), used += c.count * c.length * sizeof(uint32_t);
    memcpy(bytes + used, held.ids, held.count * held.length * sizeof(uint32_t)), used += held.count * held.length * sizeof(uint32_t);
    if (bound) {
        char config[65], *path = model_config_path(m->directory);
        sha256_file(path, config);
        free(path);
        memcpy(bytes + used, config, sizeof(config)), used += sizeof(config);
        if (modelc_reference_id) memcpy(bytes + used, modelc_reference_id, 65), used += 65;
        const size_t geometry[] = {c.count, c.length, held.count, held.length};
        memcpy(bytes + used, geometry, sizeof(geometry)), used += sizeof(geometry);
        static const char rounded[] = "e4m3 block inputs 1";  // the experts' inputs measured rounded
        if (composition_rounds_inputs(m->composition)) memcpy(bytes + used, rounded, sizeof(rounded)), used += sizeof(rounded);
    }
    sha256_bytes(bytes, used, key);
    free(bytes);
}

static void put(FILE *out, double x)
{
    if (isnan(x)) fputs("null", out);
    else fprintf(out, "%.17g", x);
}

static double get(const struct json *v)
{
    check(v && (v->type == JSON_NUMBER || v->type == JSON_NULL), "sensitivity file: expected a number");
    return v->type == JSON_NULL ? NAN : v->number;
}

static void moe_save(const char *file, const char *key, const struct moe_sensitivity *t)
{
    char *temp = checked_malloc(strlen(file) + sizeof(".XXXXXX"));
    sprintf(temp, "%s.XXXXXX", file);
    const int fd = mkstemp(temp);
    FILE *out = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!out) {
        if (fd >= 0) {
            close(fd);
            unlink(temp);
        }
        free(temp);
        fail("cannot write %s", file);
    }
    fprintf(out, "{\"version\": %d, \"key\": \"%s\", \"weighting\": %u, \"prior\": %g,", MOE_VERSION, key, t->weighting, t->prior);
    if (t->anchor4) fputs(" \"anchor_bits\": 4,", out);
    fputs("\n \"head_kl\": [", out);
    put(out, t->head_kl[0]), fputs(", ", out), put(out, t->head_kl[1]), fputs("], \"embedding_kl\": [", out);
    put(out, t->embedding_kl[0]), fputs(", ", out), put(out, t->embedding_kl[1]), fputs("],", out);
    // Keys of their own, so tables with and without them load in either direction under the same MOE_VERSION.
    if (t->embedding_wide) {
        fputs(" \"embedding_wide_kl\": [", out), put(out, t->embedding_wide_kl[0]);
        fputs(", ", out), put(out, t->embedding_wide_kl[1]), fputs("],", out);
    }
    for (unsigned a = 0; t->probe4 && a < t->anchor_count; ++a)
        fputs(a ? ", " : " \"anchor_kl4\": [", out), put(out, t->anchor_kl4[a]), fputs(a + 1 < t->anchor_count ? "" : "],", out);
    fputs("\n \"probes\": [", out);
    for (int i = 0; i < t->probes; ++i) {
        fprintf(out, "%s{\"what\": \"%s\", \"measured\": ", i ? ", " : "", t->probe[i].what), put(out, t->probe[i].measured);
        fputs(", \"predicted\": ", out), put(out, t->probe[i].predicted), fputc('}', out);
    }
    fputs("],\n \"layers\": [", out);
    for (unsigned l = 0; l < t->layers; ++l) {
        fprintf(out, "%s\n  {\"kappa\": ", l ? "," : ""), put(out, t->kappa[l]);
        fputs(", \"residual\": ", out), put(out, t->residual[l]);
        fputs(", \"uses\": [", out);
        for (unsigned e = 0; e < t->experts; ++e) fprintf(out, "%s%u", e ? ", " : "", t->uses[l * t->experts + e]);
        fputs("], \"errors\": [", out);
        for (unsigned i = 0; i < t->experts * EXPERT_WIDTHS; ++i) fputs(i ? ", " : "", out), put(out, t->errors[(size_t)l * t->experts * EXPERT_WIDTHS + i]);
        fputc(']', out);
        if (t->pairs) {
            fputs(", \"pairs\": [", out);
            for (unsigned i = 0; i < t->experts * EXPERT_PAIRS; ++i) fputs(i ? ", " : "", out), put(out, t->pairs[(size_t)l * t->experts * EXPERT_PAIRS + i]);
            fputc(']', out);
        }
        fputc('}', out);
    }
    fputs("]}\n", out);
    bool ok = !ferror(out) && fflush(out) == 0 && fsync(fd) == 0;
    if (fclose(out)) ok = false;
    if (ok) ok = rename(temp, file) == 0;
    if (!ok) unlink(temp);
    free(temp);
    check(ok, "cannot write %s", file);
}

static bool moe_load(const char *file, const char *key, struct moe_sensitivity *t)
{
    if (!file_exists(file)) return false;
    char *text = read_text(file, NULL);
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root, "%s: %s", file, error);
    // A table written without the pair table cannot serve a run that wants it: it is measured again.
    const struct json *layers = json_get(root, "layers"), *probes = json_get(root, "probes");
    const struct json *head = json_get(root, "head_kl"), *embedding = json_get(root, "embedding_kl");
    const struct json *wide = json_get(root, "embedding_wide_kl"), *kl4 = json_get(root, "anchor_kl4");
    bool fresh = json_number(root, "version", 0) == MOE_VERSION && !strcmp(json_string(root, "key", ""), key)
                 && json_number(root, "anchor_bits", 0) == (t->anchor4 ? 4 : 0)
                 && layers && layers->type == JSON_ARRAY && layers->count == t->layers
                 && (!t->pairs || (layers->count && json_get(layers->items, "pairs")))
                 && probes && probes->type == JSON_ARRAY && probes->count <= MOE_PROBES
                 && head && head->type == JSON_ARRAY && head->count == 2
                 && embedding && embedding->type == JSON_ARRAY && embedding->count == 2
                 // asked for probes a table does not hold, it is measured again
                 && (!t->embedding_wide || (wide && wide->type == JSON_ARRAY && wide->count == 2))
                 && (!t->probe4 || (kl4 && kl4->type == JSON_ARRAY && kl4->count == t->anchor_count));
    if (fresh) {
        for (int k = 0; k < 2; ++k)
            t->head_kl[k] = get(head->items + k), t->embedding_kl[k] = get(embedding->items + k);
        t->probes = (int)probes->count;
        for (int i = 0; i < t->probes; ++i) {
            snprintf(t->probe[i].what, 48, "%s", json_string(probes->items + i, "what", ""));
            t->probe[i].measured = get(json_get(probes->items + i, "measured"));
            t->probe[i].predicted = get(json_get(probes->items + i, "predicted"));
        }
        for (unsigned l = 0; l < t->layers; ++l) {
            const struct json *y = layers->items + l, *uses = json_get(y, "uses"), *errors = json_get(y, "errors");
            t->kappa[l] = get(json_get(y, "kappa")), t->residual[l] = get(json_get(y, "residual"));
            check(uses && uses->type == JSON_ARRAY && uses->count == t->experts && errors && errors->type == JSON_ARRAY
                  && errors->count == t->experts * EXPERT_WIDTHS, "%s: layer %u", file, l);
            for (unsigned e = 0; e < t->experts; ++e) t->uses[l * t->experts + e] = (uint32_t)uses->items[e].number;
            for (unsigned i = 0; i < t->experts * EXPERT_WIDTHS; ++i) t->errors[(size_t)l * t->experts * EXPERT_WIDTHS + i] = get(errors->items + i);
            const struct json *pairs = t->pairs ? json_get(y, "pairs") : NULL;
            check(!t->pairs || (pairs && pairs->type == JSON_ARRAY && pairs->count == t->experts * EXPERT_PAIRS), "%s: layer %u pairs", file, l);
            for (unsigned i = 0; t->pairs && i < t->experts * EXPERT_PAIRS; ++i) t->pairs[(size_t)l * t->experts * EXPERT_PAIRS + i] = get(pairs->items + i);
        }
        fresh = low_widths_measured(t);
        if (fresh) {
            fprintf(stderr, "sensitivity: read from %s\n", file);
            for (int k = 0; t->embedding_wide && k < 2; ++k) t->embedding_wide_kl[k] = get(wide->items + k);
            for (unsigned a = 0; t->probe4 && a < t->anchor_count; ++a) t->anchor_kl4[a] = get(kl4->items + a);
            if (t->probe4) fit_slopes(t);
        } else {  // measured again: its uses recounted, its probes run again
            memset(t->uses, 0, (size_t)t->layers * t->experts * sizeof(*t->uses));
            t->probes = 0;
        }
    }
    json_free(root);
    free(text);
    return fresh;
}

static void domain_errors_key(const struct moe_sensitivity *t, struct rows c, const uint8_t *language,
                              const char (*checkpoint)[65], const char table_key[65], const char reference_id[65], char key[65])
{
    char rows_key[65], pooled_key[65], pair_key[65] = "no-pairs", identity[4 * 65 + 24];
    domain_key(t->model, c, language, checkpoint, reference_id, rows_key);
    sha256_bytes((const uint8_t *)t->errors, (size_t)t->layers * t->experts * EXPERT_WIDTHS * sizeof(double), pooled_key);
    if (t->pairs) sha256_bytes((const uint8_t *)t->pairs, (size_t)t->layers * t->experts * EXPERT_PAIRS * sizeof(double), pair_key);
    snprintf(identity, sizeof(identity), "domain-errors-v3:%s:%s:%s:%s", table_key, rows_key, pooled_key, pair_key);
    sha256_bytes((const uint8_t *)identity, strlen(identity), key);
}

static bool matching_domain_range(const struct moe_sensitivity *t, const struct expert_domains *domains, size_t first,
                                  size_t end)
{
    const size_t units = (size_t)t->layers * t->experts;
    for (size_t e = first; e < end; ++e) {
        uint64_t total = 0;
        for (unsigned g = 0; g < LANGUAGES; ++g) {
            const uint64_t n = domains->counts[g * units + e];
            if (n > t->uses[e] - total) return false;
            total += n;
        }
        if (total != t->uses[e]) return false;
        for (unsigned w = 0; w < EXPERT_WIDTHS; ++w) {
            const size_t option = e * EXPERT_WIDTHS + w;
            const double pooled = t->errors[option];
            const double *parts = domains->errors + option * LANGUAGES;
            unsigned missing = 0;
            double sum = 0;
            for (unsigned g = 0; g < LANGUAGES; ++g) {
                if (isnan(parts[g])) ++missing;
                else if (isfinite(parts[g]) && parts[g] >= 0 && (domains->counts[g * units + e] || !parts[g])) sum += parts[g];
                else return false;
            }
            if (missing == LANGUAGES && ((t->anchor4 && w >= WIDTH_TERNARY && w < 4) || isnan(pooled))) continue;  // not measured
            if (missing || !isfinite(pooled) || fabs(sum - pooled) > 1e-8 * fmax(pooled, 1e-14)) return false;
        }
        for (unsigned w = 0; t->pairs && domains->pair_errors && w < EXPERT_PAIRS; ++w) {
            const size_t option = e * EXPERT_PAIRS + w;
            const double pooled = t->pairs[option];
            const double *parts = domains->pair_errors + option * LANGUAGES;
            unsigned missing = 0;
            double sum = 0;
            for (unsigned g = 0; g < LANGUAGES; ++g) {
                if (isnan(parts[g])) ++missing;
                else if (isfinite(parts[g]) && parts[g] >= 0 && (domains->counts[g * units + e] || !parts[g])) sum += parts[g];
                else return false;
            }
            if (isnan(pooled) ? missing != LANGUAGES : missing || fabs(sum - pooled) > 1e-8 * fmax(pooled, 1e-14)) return false;
        }
    }
    return true;
}

static bool matching_domain_errors(const struct moe_sensitivity *t, const struct expert_domains *domains)
{
    return matching_domain_range(t, domains, 0, (size_t)t->layers * t->experts);
}

struct domain_recovery {
    const struct moe_sensitivity *pooled, *observed;
    const struct expert_domains *domains;
    const unsigned *wanted;
    const char *file;
    char key[65];
    uint8_t *payload;
    size_t bytes;
};

static void domain_layer_payload(struct domain_recovery *r, unsigned layer, bool load)
{
    const size_t E = r->pooled->experts, units = (size_t)r->pooled->layers * E, first = layer * E;
    uint8_t *record = r->payload;
    checkpoint_field(&record, r->observed->uses + first, E * sizeof(uint32_t), load);
    checkpoint_field(&record, r->observed->errors + first * EXPERT_WIDTHS, E * EXPERT_WIDTHS * sizeof(double), load);
    for (unsigned g = 0; g < LANGUAGES; ++g)
        checkpoint_field(&record, r->domains->counts + g * units + first, E * sizeof(uint64_t), load);
    checkpoint_field(&record, r->domains->errors + first * EXPERT_WIDTHS * LANGUAGES,
                     E * EXPERT_WIDTHS * LANGUAGES * sizeof(double), load);
    if (!r->pooled->pairs) return;
    checkpoint_field(&record, r->observed->pairs + first * EXPERT_PAIRS, E * EXPERT_PAIRS * sizeof(double), load);
    checkpoint_field(&record, r->domains->pair_errors + first * EXPERT_PAIRS * LANGUAGES,
                     E * EXPERT_PAIRS * LANGUAGES * sizeof(double), load);
}

static bool matching_domain_layer(const struct domain_recovery *r, unsigned layer)
{
    const size_t E = r->pooled->experts, first = layer * E;
    if (memcmp(r->observed->uses + first, r->pooled->uses + first, E * sizeof(uint32_t)) ||
        !matching_domain_range(r->pooled, r->domains, first, first + E)) return false;
    for (size_t e = first; e < first + E; ++e) {
        bool affine = true, ternary = false;  // widths 2, 3 and 4 measured: the affine pairs are; and 1: the ternary ones
        for (unsigned w = 0; w < EXPERT_WIDTHS; ++w) {
            const size_t index = e * EXPERT_WIDTHS + w;
            const bool measured = !r->wanted || (r->wanted[layer] >> w & 1u) ||
                                  (r->pooled->anchor4 && r->observed->uses[e] < QUANT_GROUP && w != WIDTH_PRUNED);
            if (w >= EXPERT_PAIR_MIN && w <= EXPERT_PAIR_MAX) affine &= measured;
            if (w == EXPERT_PAIR_TERNARY) ternary = measured;
            if (measured) {
                if (memcmp(r->observed->errors + index, r->pooled->errors + index, sizeof(double)) ||
                    isnan(r->domains->errors[index * LANGUAGES])) return false;
            } else if (!isnan(r->observed->errors[index]) || !isnan(r->domains->errors[index * LANGUAGES])) return false;
        }
        for (unsigned w = 0; r->pooled->pairs && w < EXPERT_PAIRS; ++w) {
            const size_t index = e * EXPERT_PAIRS + w;
            if (expert_pair_ternary(w) ? affine && ternary : affine) {
                if (memcmp(r->observed->pairs + index, r->pooled->pairs + index, sizeof(double)) ||
                    isnan(r->domains->pair_errors[index * LANGUAGES])) return false;
            } else if (!isnan(r->observed->pairs[index]) || !isnan(r->domains->pair_errors[index * LANGUAGES])) return false;
        }
    }
    return true;
}

static char *domain_layer_file(const struct domain_recovery *r, unsigned layer, char key[65])
{
    char identity[96];
    snprintf(identity, sizeof(identity), "domain-layer-v3:%s:%u", r->key, layer);
    sha256_bytes((const uint8_t *)identity, strlen(identity), key);
    char *file = checked_malloc(strlen(r->file) + 96);
    sprintf(file, "%s.partial-%s-%u", r->file, r->key, layer);
    return file;
}

static bool domain_layer_restore(struct domain_recovery *r, unsigned layer)
{
    char key[65], *file = domain_layer_file(r, layer, key);
    const bool found = domain_load(file, key, r->payload, r->bytes);
    free(file);
    if (!found) return false;
    domain_layer_payload(r, layer, true);
    if (matching_domain_layer(r, layer)) return true;
    // Width measurements overwrite their errors, but route accounting increments its counts.
    const size_t E = r->pooled->experts, units = (size_t)r->pooled->layers * E, first = layer * E;
    memset(r->observed->uses + first, 0, E * sizeof(uint32_t));
    for (unsigned g = 0; g < LANGUAGES; ++g)
        memset(r->domains->counts + g * units + first, 0, E * sizeof(uint64_t));
    return false;
}

static void domain_layer_save(void *context, unsigned layer, uint8_t *const *codes)
{
    (void)codes;
    struct domain_recovery *r = context;
    if (!matching_domain_layer(r, layer)) return;
    char key[65], *file = domain_layer_file(r, layer, key);
    domain_layer_payload(r, layer, false);
    domain_save(file, key, r->payload, r->bytes);
    free(file);
}

// Reproduce just the local error measurements. Authenticate against the existing table before publishing a sidecar.
static bool recover_domain_errors(const struct reference *r, struct rows c, const struct moe_sensitivity *t,
                                  const struct expert_domains *domains, const char *file, const char domain_id[65],
                                  const char prior_domain_id[65])
{
    const size_t units = (size_t)t->layers * t->experts;
    const size_t errors = units * EXPERT_WIDTHS * sizeof(double), uses = units * sizeof(uint32_t);
    const size_t pairs = t->pairs ? units * EXPERT_PAIRS * sizeof(double) : 0;
    struct moe_sensitivity observed = {.layers = t->layers, .experts = t->experts,
                                      .errors = checked_malloc(errors), .pairs = pairs ? checked_malloc(pairs) : NULL,
                                      .uses = calloc(units, sizeof(uint32_t))};
    check(observed.uses, "out of memory");
    double *residual = checked_malloc(t->layers * sizeof(*residual));
    bool complete = true;
    enum source *source = t->anchor4 ? checked_malloc(t->layers * sizeof(*source)) : NULL;
    unsigned *probe = calloc(t->layers, sizeof(*probe));
    check(probe, "out of memory");
    probe[moe_probe_widths(t, probe)] |= 1u << WIDTH_PRUNED;
    unsigned *wanted = t->anchor4 || !r->inkling ? checked_malloc(t->layers * sizeof(*wanted)) : NULL;
    if (t->anchor4) {
        anchor_widths(r->model->composition, t->layers / 3, source, wanted);
        moe_probe_widths(t, wanted);  // widths the cold sweep also measures to retain codes for its probes
    } else if (wanted) {
        for (size_t l = 0; l < t->layers; ++l) wanted[l] = routed_widths(t) | probe[l];
    }
    struct domain_recovery recovery = {.pooled = t, .observed = &observed, .domains = domains, .wanted = wanted, .file = file,
                                        .bytes = t->experts * (sizeof(uint32_t) + EXPERT_WIDTHS * sizeof(double) +
                                                LANGUAGES * (sizeof(uint64_t) + EXPERT_WIDTHS * sizeof(double))
                                                + (t->pairs ? (1 + LANGUAGES) * EXPERT_PAIRS * sizeof(double) : 0))};
    char uses_id[65], identity[160];
    sha256_bytes((const uint8_t *)t->uses, uses, uses_id);
    snprintf(identity, sizeof(identity), "domain-recovery-v3:%s:%s", domain_id, uses_id);
    sha256_bytes((const uint8_t *)identity, strlen(identity), recovery.key);
    recovery.payload = checked_malloc(recovery.bytes);
    struct domain_recovery prior = recovery;
    if (prior_domain_id) {
        snprintf(identity, sizeof(identity), "domain-recovery-v3:%s:%s", prior_domain_id, uses_id);
        sha256_bytes((const uint8_t *)identity, strlen(identity), prior.key);
    }
    bool *restored = checked_malloc(t->layers * sizeof(*restored));
    unsigned layers = 0, imported = 0;
    for (unsigned layer = 0; layer < t->layers; ++layer) {
        restored[layer] = domain_layer_restore(&recovery, layer);
        if (!restored[layer] && prior_domain_id && strcmp(prior.key, recovery.key) && domain_layer_restore(&prior, layer)) {
            domain_layer_save(&recovery, layer, NULL);
            restored[layer] = true;
            ++imported;
        }
        layers += restored[layer];
    }
    fprintf(stderr, "experts: restored %u/%u local domain layer checkpoints\n", layers, t->layers);
    fprintf(stderr, "experts: domain layer checkpoint key %s (%u from a pinned producer)\n", recovery.key, imported);
    const struct expert_measure_resume resume = {.restored = restored, .save = domain_layer_save, .context = &recovery};
    struct expert_domains local = *domains;
    local.resume = &resume;
    if (r->inkling) {
        measure_applied_experts(r, c, wanted, observed.errors, observed.pairs, observed.uses, NULL, NULL, residual, NULL, NULL, &local);
        if (source) complete = anchor_errors(&observed, source, false);
    } else {
        const struct expert_options options = {.weighting = t->weighting, .prior = t->prior, .focus = -1, .widths = routed_widths(t)};
        measure_routed_experts(r, c, &options, observed.errors, observed.pairs, NULL, observed.uses, probe, NULL, residual, NULL, &local, NULL);
    }
    const bool match = complete && !memcmp(observed.uses, t->uses, uses) && !memcmp(observed.errors, t->errors, errors)
                       && (!pairs || !memcmp(observed.pairs, t->pairs, pairs)) && matching_domain_errors(t, domains);
    free(restored), free(recovery.payload), free(wanted), free(probe), free(source);
    free(residual), free(observed.uses), free(observed.errors), free(observed.pairs);
    return match;
}

// A stopped run leaves its temporary targets file (PATH.XXXXXX) next to its partial results; a resuming run replaces it.
static void drop_stale_targets(const char *path, const char *table_file)
{
    char *partial = checked_malloc(strlen(table_file) + sizeof(".partial"));
    sprintf(partial, "%s.partial", table_file);
    const bool resuming = access(partial, F_OK) == 0;
    free(partial);
    if (!resuming) return;
    const char *slash = strrchr(path, '/'), *base = slash ? slash + 1 : path;
    char *directory = strdup(slash ? path : ".");
    check(directory != NULL, "out of memory");
    if (slash) directory[slash == path ? 1 : slash - path] = 0;
    DIR *dir = opendir(directory);
    const size_t n = strlen(base);
    for (struct dirent *entry; dir && (entry = readdir(dir));) {
        if (strncmp(entry->d_name, base, n) || entry->d_name[n] != '.' || strlen(entry->d_name) != n + sizeof(".XXXXXX") - 1) continue;
        char *stale = checked_malloc(strlen(directory) + strlen(entry->d_name) + 2);
        sprintf(stale, "%s/%s", directory, entry->d_name);
        unlink(stale);
        free(stale);
    }
    if (dir) closedir(dir);
    free(directory);
}

size_t moe_sensitivity_cached(const char *file, const char (*checkpoint)[65], const struct reference *r, struct rows c,
                              struct rows held, unsigned weighting, double prior, bool anchor4, const uint8_t *language,
                              bool recover_domains, bool require_pooled, struct sensitivity *s, float **targets)
{
    const struct model *m = r->model;
    check(!anchor4 || r->inkling, "MODELC_MOE_ANCHOR: 4-bit estimates require the in-memory expert measurement path");
    if (m->composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1)
        check(!targets && (!file || checkpoint),
              "experts: bound sensitivity requires source hashes for caching and keeps the checkpoint router");
    moe_allocate_table(m, s);
    // Low widths (P0, T1) only on request until a full build confirms them at the gate; T1 past the expected mapped prefix.
    const char *low = getenv("MODELC_MOE_LOW");
    s->moe->offered = low && *low ? (unsigned)atoi(low) : 0;
    s->moe->mx4 = moe_mx4_source(m);
    const char *probe4 = getenv("MODELC_MOE_PROBE4"), *wide = getenv("MODELC_EMBED_WIDE");
    s->moe->probe4 = probe4 && atoi(probe4) && !s->moe->mx4;  // MXFP4 experts are not measured at 4 bits (routed_widths)
    s->moe->embedding_wide = wide && atoi(wide);
    s->moe->anchor4 = anchor4;
    s->moe->weighting = weighting, s->moe->prior = prior;
    const size_t applications = r->inkling ? m->composition->run_count : m->layers;
    const size_t bytes = applications * c.count * c.length * m->experts * sizeof(float);
    char key[65], *path = NULL;
    moe_key(m, checkpoint, c, held, weighting, prior, key);
    char *anchor_file = NULL, anchor_key[65];
    if (anchor4 && file) {
        anchor_file = checked_malloc(strlen(file) + sizeof(".anchor4"));
        sprintf(anchor_file, "%s.anchor4", file);
        char config[65], identity[160];
        char *config_path = path_join(m->directory, "config.json");
        sha256_file(config_path, config);
        free(config_path);
        snprintf(identity, sizeof(identity), "anchor4-v1:%s:%s", key, config);
        sha256_bytes((const uint8_t *)identity, strlen(identity), anchor_key);
    }
    const char *table_file = anchor_file ? anchor_file : file, *table_key = anchor_file ? anchor_key : key;
    const char *factor = quant_factor_variant();
    char *experimental = NULL, factor_key[65];
    if (table_file && factor) {
        experimental = checked_malloc(strlen(table_file) + sizeof(".tilechol"));
        sprintf(experimental, "%s.tilechol", table_file);
        char identity[128];
        snprintf(identity, sizeof(identity), "%s:%s", table_key, factor);
        sha256_bytes((const uint8_t *)identity, strlen(identity), factor_key);
        table_file = experimental, table_key = factor_key;
    }
    const bool table = table_file && moe_load(table_file, table_key, s->moe);
    check(table || !require_pooled, "bits: pooled sensitivity table missing or incompatible: %s", table_file ? table_file : "(none)");
    check(table || !calibrate_cache_only, "cache-only: missing or incompatible sensitivity table %s",
          table_file ? table_file : "(no --sensitivity file)");
    char *domains_file = NULL;
    if (language && table_file && modelc_reference_id) {
        check(checkpoint, "experts: domain error cache needs checkpoint hashes");
        domains_file = checked_malloc(strlen(table_file) + sizeof(".domain-errors"));
        sprintf(domains_file, "%s.domain-errors", table_file);
    }
    const bool repair = recover_domains && table && domains_file && !calibrate_cache_only;
    // Projection-only bits does not quantize or refit. A valid pooled table can serve it without opening targets.
    if (repair || require_pooled) targets = NULL;
    // The legacy looped sidecar contains no logits. Keep its sensitivity table and generate the targets separately.
    if (file && targets) {
        path = checked_malloc(strlen(file) + 96);
        if (r->inkling) {
            char run_key[65], config[65];
            char *config_path = path_join(m->directory, "config.json");
            sha256_file(config_path, config);
            free(config_path);
            const size_t n = applications * 4 * sizeof(unsigned);
            unsigned *run = checked_malloc(n + sizeof(key) + sizeof(config));
            for (size_t a = 0; a < applications; ++a) {
                const struct application *visit = m->composition->run + a;
                run[4 * a] = visit->layer, run[4 * a + 1] = visit->block, run[4 * a + 2] = visit->pass, run[4 * a + 3] = visit->control;
            }
            memcpy((char *)run + n, key, sizeof(key));
            memcpy((char *)run + n + sizeof(key), config, sizeof(config));
            sha256_bytes((const uint8_t *)run, n + sizeof(key) + sizeof(config), run_key);
            free(run);
            sprintf(path, "%s.targets.applied-%s", file, run_key);
        } else sprintf(path, "%s.targets.%s", file, table_key);
    }
    char *temp = NULL;
    bool fresh = false;
    if (targets) {
        int fd = path && (table || r->inkling) ? open(path, O_RDONLY) : -1;
        if (fd >= 0) {
            struct stat st;
            fresh = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == (off_t)bytes;
            if (!fresh) close(fd);
        }
        check(fresh || !calibrate_cache_only, "cache-only: missing or incompatible router targets %s", path);
        if (!fresh) {
            if (path) {
                if (table_file) drop_stale_targets(path, table_file);
                temp = checked_malloc(strlen(path) + sizeof(".XXXXXX"));
                sprintf(temp, "%s.XXXXXX", path);
                fd = mkstemp(temp);
            } else fd = stream_open(1).fd;
            check(fd >= 0 && ftruncate(fd, (off_t)bytes) == 0, "cannot create the router targets file");
        }
        *targets = mmap(NULL, bytes, fresh ? PROT_READ : PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        check(*targets != MAP_FAILED, "cannot map the router targets file");
    }
    const bool measure = !table || (!r->inkling && targets && !fresh);
    const size_t count = (size_t)m->layers * m->experts * LANGUAGES;
    const size_t pair_domain_count = s->moe->pairs ? count * EXPERT_PAIRS : 0;
    const size_t domain_bytes = count * (sizeof(uint64_t) + EXPERT_WIDTHS * sizeof(double)) + pair_domain_count * sizeof(double);
    uint64_t *data = language && (measure || domains_file) ? calloc(1, domain_bytes) : NULL;
    check(data || !language || (!measure && !domains_file), "out of memory");
    double *domain_errors = data ? (double *)(data + count) : NULL;
    const struct expert_domains domains = {.language = language, .counts = data, .errors = domain_errors,
                                           .pair_errors = pair_domain_count && data ? domain_errors + count * EXPERT_WIDTHS : NULL};
    size_t rows[LANGUAGES] = {0};
    if (language) domain_rows(c, language, rows);
    // Per-layer results kept beside the table until it is written; looped compositions measure whole (no partial).
    struct moe_partial partial_state, *partial = NULL;
    struct expert_domains drive = data ? domains : (struct expert_domains){0};
    if (measure && table_file && !r->inkling) {
        partial_open(&partial_state, table_file, table_key, s->moe, data ? &domains : NULL, language, c.count);
        partial = &partial_state, drive.resume = &partial->resume;
    }
    if (measure) {
        moe_measure(r, c, held, weighting, prior, s, targets && !fresh ? *targets : NULL, data || partial ? &drive : NULL, partial);
    } else if (targets && !fresh) {
        fprintf(stderr, "sensitivity: extracting router targets for %zu teacher applications\n", applications);
        applied_router_targets(r, c, *targets);
    }
    if (temp) {
        const int renamed = rename(temp, path);
        if (renamed) unlink(temp);
        check(renamed == 0, "cannot publish the router targets file");
    }
    if (table_file && measure) moe_save(table_file, table_key, s->moe);
    if (data) {
        char domain_id[65];
        if (domains_file) domain_errors_key(s->moe, c, language, checkpoint, table_key, modelc_reference_id, domain_id);
        const bool restored = !measure && domains_file && domain_load(domains_file, domain_id, data, domain_bytes)
                              && matching_domain_errors(s->moe, &domains);
        if (measure) {
            check(matching_domain_errors(s->moe, &domains), "experts: domain samples disagree with pooled sensitivity");
            if (domains_file) domain_save(domains_file, domain_id, data, domain_bytes);
            moe_domain_errors_pairs(s->moe, rows, domains.counts, domains.errors, domains.pair_errors);
            fprintf(stderr, "experts: accumulated local errors by domain in the sensitivity pass\n");
        } else if (restored) {
            moe_domain_errors_pairs(s->moe, rows, domains.counts, domains.errors, domains.pair_errors);
            fprintf(stderr, "experts: reused measured domain errors from %s\n", domains_file);
        } else if (repair) {
            fprintf(stderr, "experts: recovering local domain errors without quality probes\n");
            memset(data, 0, domain_bytes);  // an incompatible or damaged record may have populated the buffer
            const char *producer = getenv("MODELC_DOMAIN_CACHE_FROM");
            char old_domain_id[65];
            if (producer) {
                char old_reference[65];
                producer_reference_id(producer, old_reference);
                domain_errors_key(s->moe, c, language, checkpoint, table_key, old_reference, old_domain_id);
            }
            if (recover_domain_errors(r, c, s->moe, &domains, domains_file, domain_id, producer ? old_domain_id : NULL)) {
                domain_save(domains_file, domain_id, data, domain_bytes);
                moe_domain_errors_pairs(s->moe, rows, domains.counts, domains.errors, domains.pair_errors);
                fprintf(stderr, "experts: recovered and verified measured domain errors\n");
            } else fprintf(stderr, "experts: recovered samples disagree with pooled errors or route counts\n");
        }
    }
    if (language && !s->moe->domains)
        fprintf(stderr, "experts: no matching domain error samples; using routing exposure and pooled local errors\n");
    if (partial) partial_remove(partial), partial_close(partial);
    free(data), free(domains_file);
    free(temp), free(path), free(anchor_file), free(experimental);
    return targets ? bytes : 0;
}
