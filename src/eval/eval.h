// Evaluation: perplexity of a model against the reference on three search panels (heldout, second_test,
// audit: 6 rows of 512 tokens per language each, from the test split), in C or through a compiled binary; and the
// gate panel, GATE_ROWS rows per language that no choice of the compiler has seen, scored on the binary with a
// paired standard error over rows.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "../reference/reference.h"

// "Languages" are the panels' text kinds: English, Italian, code (the CPython standard library), math (GSM8K) and
// reasoning (QASC). See corpus.h for the input files. Dense defaults to English and Italian. MoE defaults to all
// five and keeps code, math and reasoning when prose languages are selected. LANGUAGES_PROSE counts the first two.
enum { PANELS = 3, LANGUAGES = 5, LANGUAGES_PROSE = 2, PANEL_ROWS = 6, PANEL_LENGTH = 512, GATE_ROWS = 64, DECODE_ROWS = 16 };
#define NATIVE_NLL_TOLERANCE 0.025  // maximum absolute NLL disagreement per token, applied per language
extern const char *const panel_names[PANELS], *const language_names[LANGUAGES];
// The default language mask of a model: all five for MoE, English and Italian otherwise.
unsigned languages_default(const struct model *model);
unsigned languages_served(const struct model *model, unsigned selected);

// ids: the test split; gate: GATE_ROWS x PANEL_LENGTH, English from the test split after the search panels, Italian
// from the train split (the Italian test split is too short; GPTQ calibrates on the valid split, block reconstruction on
// the train splits away from the gate rows: gate_near).
// mask: the languages opened (bit l: language_names[l]); the others' ids are NULL and every function here skips them.
// top, logp: the reference's REFERENCE_TOP most likely tokens per search-panel position (quality_score's reference
// side fills them), for the C model's KL.
struct panels {
    unsigned mask;
    uint32_t *ids[LANGUAGES];
    size_t count[LANGUAGES];
    uint32_t *gate[LANGUAGES];
    uint32_t *top;
    float *logp;
    const bool *keep;  // borrowed readout mask for the quantized C model's scores
};
void panels_open(struct panels *panels, const char *model_directory, const char *corpora, unsigned mask);
void panels_open_search(struct panels *panels, const char *model_directory, const char *corpora, unsigned mask);
void panels_open_model(struct panels *panels, const struct model *model, const char *corpora, unsigned mask, bool with_gate);
void panels_open_gate_ids(struct panels *panels, const char *directory, unsigned mask, uint32_t vocabulary);
void panels_close(struct panels *panels);
// Paired NLL on a mapped source decoder and candidate. No certificate or vendor reference.
int mapped_gate(const char *directory, const char *source, const char *candidate, const char *corpora,
                const char *rows, double z);

enum { SEARCH_COHORT_VERSION = 1 };
struct search_cohort { char ids[65], readout_mask[65]; };
// Identify the ordered C search inputs and the effective mask over the logit rows, each with a separate digest.
void readout_mask_sha256(const bool *keep, uint32_t readout, char digest[65]);
void search_cohort_hash(const struct panels *panels, uint32_t readout, struct search_cohort *cohort);
// The same fingerprints for already ordered panel/domain/row IDs.
void search_cohort_from_rows(struct rows rows, unsigned domains, const bool *keep, uint32_t readout, struct search_cohort *cohort);

enum { WORKLOAD_COHORT_VERSION = 1 };
struct workload_cohorts { char calibration[65], gate[65]; };
// Identify ordered calibration rows (and optional domain labels) and gate rows per served domain. A search-only panel
// has no gate digest.
void workload_cohort_hash(const struct panels *panels, struct rows calibration, const uint8_t *language,
                          struct workload_cohorts *cohorts);

// Whether tokens [first, first + length) of a language's split (count tokens long) come within margin tokens of a gate
// row: calibration that reads a gate split must skip them.
bool gate_near(int language, const char *split, size_t count, size_t first, size_t length, size_t margin);

// Total NLL per panel and language, of the reference ([0]) and of the model ([1]); kl: the model's total KL from the
// reference (top tokens plus a rest bin, as the gate's), when the reference side was scored with the same panels.
struct quality { unsigned mask; double nll[PANELS][LANGUAGES][2], tokens[PANELS][LANGUAGES], kl[PANELS][LANGUAGES]; };
struct score_cache {
    int fd;
    char search[96], gate[96];
    const struct hybrid_plan *source;
};
struct mapped_routes { size_t experts; unsigned *counts; };  // domain x expert
void mapped_search(const char *binary, const char *directory, const struct panels *p, struct quality *q,
                   struct mapped_routes *routes, const struct score_cache *cache);
int mapped_gate_panels(const char *directory, const char *source, const char *candidate, const struct panels *p,
                       double limit, double z, FILE *report, const char *work, const struct score_cache *cache);
// Fills the reference side, the model side, or both (NULL skips one): the reference can be scored before
// quantize_model takes it over.
void quality_score(struct quality *quality, struct panels *panels, const struct reference *reference,
                   const struct reference *model);
bool local_reference_id(char id[65]);
bool reference_settings_id(char id[65]);
// Validate the producer executable against its SHA-256 and read its embedded reference identity.
void producer_reference_id(const char *pinned, char id[65]);
// Reuse the search reference NLLs and exact top-token distributions for the same checkpoint and panel rows.
void quality_reference_cached(struct quality *quality, struct panels *panels, const struct reference *reference,
                              const char (*checkpoint)[65], const char *directory);
// NLL difference per token, model minus reference, over all panels of a language.
double quality_gap(const struct quality *quality, int language);
// KL per token over all panels of a language (C model only).
double quality_kl(const struct quality *quality, int language);
// "EN +1.23%, IT ..., code ...": the perplexity change per language of mask (gap per language, nats), for log lines.
const char *gaps_text(const double *gap, unsigned mask);
// "panels": {...}, "quality": {...} with NLL and perplexity change, as JSON members.
void quality_json(FILE *out, const struct quality *quality);

// Total NLL of a compiled binary (its `score` command) per panel and language, in nll[..][..][1]; the reference's
// totals are copied from quality. work is a scratch file path.
void native_quality(struct quality *native, const struct quality *quality, const struct panels *panels,
                    const char *binary, const char *work);

// Per-row NLL on the gate panel: the reference ([GATE_REFERENCE]), the binary as it reads a prompt (its prefill
// paths, all GATE_ROWS rows) and as it generates (one token at a time through its decode path, the first DECODE_ROWS
// rows: ~4x slower per token). Fidelity per row of the binary's sides: KL(reference || binary) summed over tokens, on
// the reference's REFERENCE_TOP most likely tokens plus one bin for the rest (a lower bound of the full KL, tight when
// those tokens hold most of the mass), and how many tokens have the reference's argmax as their own.
enum { GATE_REFERENCE, GATE_PREFILL, GATE_DECODE, GATE_SIDES };
struct gate {
    unsigned mask;
    double nll[LANGUAGES][GATE_ROWS][GATE_SIDES], tokens[LANGUAGES][GATE_ROWS];
    uint32_t top[LANGUAGES][GATE_ROWS][PANEL_LENGTH - 1][REFERENCE_TOP];
    float logp[LANGUAGES][GATE_ROWS][PANEL_LENGTH - 1][REFERENCE_TOP];
    double kl[LANGUAGES][GATE_ROWS][GATE_SIDES], agree[LANGUAGES][GATE_ROWS][GATE_SIDES];
    size_t decode_rows;  // runtime measurement count, outside the reference cache
};
// The reference side is reusable for the same checkpoint, composition, reference code and held-out rows.
struct gate_teacher { const char *source; size_t rows_scored_per_language; };
struct gate_teacher gate_reference(struct gate *gate, const struct panels *panels, const struct reference *reference,
                                   const char (*checkpoint)[65], const char *directory);
// First gate row per language. On a miss, score and save the complete first batch of each language.
struct gate_teacher gate_sample_reference(struct gate *gate, const struct panels *panels, const struct reference *reference,
                                          const char (*checkpoint)[65], const char *directory);
// Publish a newly scored, complete teacher and its exact IDs. The caller retains the returned SHA-256 separately.
void gate_teacher_export(const char *path, const struct gate *gate, const struct panels *panels,
                         const struct reference *reference, const char (*checkpoint)[65], char digest[65]);
// Immutable original checkpoint identity for both mapped and fragment-backed teachers. Shards are in loader order.
struct gate_source_identity {
    const char (*checkpoint)[65];
    size_t files;
    const char *config, *index, *tokenizer, *codec;
};
struct rows gate_teacher_rows(const struct panels *panels);
void gate_teacher_score_carry(struct gate *gate, const struct panels *panels, const struct reference *reference,
                              struct rows ids, void (*read_carry)(void *, size_t, float *), void *context);
void gate_teacher_export_source(const char *path, const struct gate *gate, const struct panels *panels,
                                const struct reference *reference, const struct gate_source_identity *source,
                                char digest[65]);
// Emits metadata for the detached gate when the linked runtime exposes its actual readout mask.
void gate_binding_json(FILE *out, const struct model *source, const char *binary, unsigned domains, size_t readout_rows,
                       const char *readout_mask);
void checkpoint_index_hash(const struct model *model, char digest[65]);
// side: GATE_PREFILL or GATE_DECODE. grouped requires a runtime with MODELC_SCORE_GROUP_ROWS.
void gate_native(struct gate *gate, const struct panels *panels, const char *binary, const char *work, int side, bool grouped,
                 double limit);
void gate_sample_native(struct gate *gate, const struct panels *panels, const char *binary, const char *work, int side);
double gate_sample_gap(const struct gate *gate, int language, int side);
// "gate_sample" as a JSON member. Limits are nats per token after any focus weighting.
void gate_sample_json(FILE *out, const struct gate *gate, const double limits[LANGUAGES]);
// NLL gap per token, binary (side) minus reference, and its paired standard error over the rows.
double gate_gap(const struct gate *gate, int language, int side, double *error);
// Mean KL per token (nat), binary (side) from the reference, and the share of tokens whose argmax agrees.
double gate_kl(const struct gate *gate, int language, int side, double *agreement);
// "gate": {...}, as a JSON member; z is the one-sided bound the gate reads.
void gate_json(FILE *out, const struct gate *gate, double z);
