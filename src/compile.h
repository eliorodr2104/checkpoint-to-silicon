// The pipeline (docs/spec.md): measure, quantize, lower, link, check. Also the pieces the stage commands share.
#pragma once

#include <stdbool.h>
#include <stdio.h>

#include "analysis/sensitivity.h"
#include "ir/model.h"
#include "frontend/hybrid.h"
#include "quant/sequential.h"
#include "reference/reference.h"

enum compile_verification { COMPILE_VERIFY_FULL, COMPILE_VERIFY_SAMPLE, COMPILE_VERIFY_SEARCH };

struct compile_options {
    enum hybrid_mode hybrid_mode;
    double expert_rms;
    bool standalone;
    bool source_weights;  // explicit mapped text backend, no allocation or quality claim
    bool side_search;     // --weights search: the mapped side route's own search and gate (until its retirement)
    const char *model, *output, *corpora;
    const char *bits;    // a `modelc bits` JSON to take the widths from, or NULL to measure them
    double reduction;    // percent of the FP16 bytes to remove, unless budget (bytes) is set; both 0: the smallest size
                         // whose perplexity passes the gate
    double budget;
    double quality;      // perplexity gate per language, percent
    const char *target;  // "host" (measured now), a named profile or a profile JSON (target.h)
    const char *gate_rows;  // optional fixed ID rows for the standalone gate
    const char *report;  // the report's path, or NULL for OUTPUT.json
    const char *sensitivity;  // a file to keep the sensitivity table in between compiles (sensitivity_cached), or NULL
    const char *prefer;       // "speed" or "eco" (NULL: eco): the prefill unit auto picks by prompt length (tune.h)
    double stop;              // percent: the size loop stops when its next attempt would shrink the smallest passing
                              // matrices by less (0: it searches to QUALITY_ATTEMPTS)
    unsigned languages;       // --languages: selected alphabet/corpus tokens and panels; MoE always keeps code, math
                              // and reasoning panels and corpora. Zero keeps the whole vocabulary and default panels.
    int focus;                // --focus, the language whose quality matters most (-1: none): the other kept languages
                              // are held to FOCUS_SLACK times the gate's limit
    bool reconstruct;         // block reconstruction after GPTQ (quant/block.h)
    bool domain_alloc;        // choose expert widths using the optional per-domain routing proxy
    enum compile_verification verification;
    const char *keep_build;    // a new directory for the files needed to relink, or NULL for a temporary build
    unsigned loop_passes;      // 0 uses the checkpoint's loop count; 2–4 tests a shared learned transition
};

// Builds options->output, the report and copies of the tokenizer files next to the output (OUTPUT.tokenizer.json,
// OUTPUT.tokenizer_config.json). Full mode returns 2 on gate failure. Sample and search modes defer the full gate
// and return 2 on native/C disagreement.
int compile_model(const struct compile_options *options);
// Validate compiler capabilities before work that needs the weights, corpora or sensitivity cache.
void compile_options_check(const struct model *model, const struct compile_options *options);
// The gate alone on a linked binary (both sides, every served language; reference side cached as in compile). Prints
// the gate JSON; returns 0 inside the gate, 2 over it.
int gate_binary(const struct compile_options *options, const char *binary);
// Score the original mapped checkpoint on the full gate rows and export only the teacher.
int gate_export_teacher(const struct compile_options *options, const char *path);
void model_cut(struct model *model);  // MODELC_LAYERS
int gate_pinned_teacher(const struct compile_options *options, const char *binary, const char *teacher_pin, const char *report_pin);

// Rows of 256 tokens on the valid split: calibration at least 4x the model's widest matrix input in tokens (at least
// 8 + 8 rows), English and Italian; held-out 3 + 3 rows (english and italian may be NULL), disjoint from the
// calibration. Free the ids.
struct rows calibration_rows(const struct model *model, const char *corpora, struct rows *english, struct rows *italian);
// The rows a dense model is quantized on: calibration itself, or with MODELC_COMPENSATE=1 (calibration freed) the rows of
// every language that a MoE is fitted on. Compensation learns from them: on English and Italian alone the 0.5B at 3 bits
// lost 6 to 29% of KL on code, mathematics and reasoning.
struct rows fitting_rows(const struct model *model, const char *corpora, struct rows calibration);
// MoE: calibration rows of every language (moe_calibration), the held-out rows and the expert options. Knobs in
// the environment, for the lever measurements: MODELC_MOE_ROWS rows of MOE_ROW tokens per language (default
// MOE_ROWS), MODELC_MOE_CALIBRATION_BOOST (PANEL:N train rows for one panel), MODELC_MOE_WEIGHTING (1),
// MODELC_MOE_PRIOR tokens (MOE_PRIOR), MODELC_MOE_REFIT (1: refit the routers).
enum { MOE_ROWS = 32, MOE_PRIOR = 4096 };  // 8-layer cut, 3-bit experts: prior 0 / 64 / 256 / 1,024 / 4,096 / pooled only gave KL 0.0339 / 0.0325 / 0.0312 / 0.0296 / 0.0293 / 0.0329
struct moe_setup {
    struct rows calibration, heldout;
    uint8_t *language;
    const char *boost_panel;
    unsigned boost_factor;
    float *targets;  // the FP router logits (moe_sensitivity_cached), mapped, targets_bytes
    size_t targets_bytes;
    bool refit, domain_errors, recover_domains, require_pooled;
    struct expert_options options;  // bits: set per quantization (moe_options)
};
void moe_setup_open(struct moe_setup *setup, const struct model *model, const char *corpora, int focus);
struct expert_options moe_calibration_policy(void);
// The sensitivity (cached in file, or NULL), which gives the refit its targets.
void moe_setup_measure(struct moe_setup *setup, const char *file, const char (*checkpoint)[65], const struct reference *reference,
                       struct sensitivity *sensitivity);
// The options for widths (matrices then layers x experts); NULL on a dense model (setup NULL).
const struct expert_options *moe_options(struct moe_setup *setup, const struct model *model, const unsigned *widths);
void moe_setup_close(struct moe_setup *setup);  // not the calibration rows
// Widths per model: the matrices, then on MoE models layers x experts.
size_t widths_count(const struct model *model);
// The payload budget in bytes and, in room, what is left for the matrices after the FP16 vectors.
double weight_budget(const struct model *model, double reduction, double budget, double *room);
// Widths per matrix (sequential.h order): measured and allocated, or read from a `bits` JSON.
unsigned *allocate_widths(const struct sensitivity *sensitivity, double room);
unsigned *read_widths(const struct model *model, const char *file);
unsigned *parse_widths(const struct model *model, const struct json *json, const char *file);
// The norm fold, decided per layer and norm (folds: layers x {attention, FFN}): folded where the measured output errors
// of its matrices, weighted by their KL per unit of error, sum lower; their KL rows are scaled to the folded errors.
// Returns how many were folded.
unsigned fold_norms(const struct model *model, struct sensitivity *sensitivity, bool *folds);
void apply_folds(struct reference *reference, const bool *folds);
// The reference of a compile: mapped (reference_map), or whole (every layer widened, reference_open) when a stage needs
// all layers in memory (block reconstruction).
void open_reference(struct reference *reference, const struct model *model, bool whole);
// Switch from the original teacher to an experimental run list before calibrating and lowering the candidate.
void compile_loop_variant(struct model *model, struct reference *reference, const struct compile_options *options);
// The summed sensitivity KL of a choice of widths: the predicted rise of the NLL, nats per token.
double predicted_kl(const struct sensitivity *sensitivity, const unsigned *widths);
// The smallest widths whose predicted KL stays at or under target; room gets the matrix bytes they were allocated in.
unsigned *widths_for_kl(const struct sensitivity *sensitivity, double target, double *room);
// Measured NLL rise (worse language, C model) over predicted KL, at the q70 widths with repair: 0.80 on the 0.5B and
// the 1.5B. The quality-driven size starts from 1 (safe) and refits it from its own first quantization.
#define QUALITY_PRIOR 1.0
// The C model aims at the gate minus this margin (nats), left for the native binary: its NLL differs from the C
// model's by 0.003-0.005 nat on the 0.5B and the 1.5B (int8 activations).
#define QUALITY_MARGIN 0.006
// The gate reads the binary's NLL gap on the gate panel, a point estimate: the build is reproducible and the panel
// fixed, so the verdict is too. The report adds QUALITY_Z paired standard errors (one-sided 95%) for information;
// gating on that bound would cost bytes for text noise, not build noise.
#define QUALITY_Z 1.645
// An attempt inside the target and above this fraction of it is kept; at most QUALITY_ATTEMPTS quantizations.
#define QUALITY_CLOSE 0.9
// The default --stop (compile-time C9): an attempt that would shrink the passing matrices by less than this is skipped.
// The build-to-build spread of the gate is ~1%, so a smaller gain is noise; each attempt costs a quantization and
// its scoring (~1 minute on the 0.5B, ~6 on the 1.5B, hours for a streamed MoE).
#define QUALITY_STOP 1.5
enum { QUALITY_ATTEMPTS = 4 };
// When the native gate fails, the size is aimed again with the gate's own gap over the C model (the gate panel turns
// into a back-off signal, so a retried build's gate is no longer fully unseen), at most GATE_RETRIES times; then the
// largest attempt ships, gated and reported as such: a bigger binary that passes beats none.
enum { GATE_RETRIES = 2 };
// With --focus, a kept language other than the focus may lose this many times the --quality limit (in nats), in the
// size search and in the gate: it must still work, the focus decides the size.
#define FOCUS_SLACK 2.0
// "width_counts", "bits" and, with sensitivity, "sensitivity_kl" as JSON members.
// One line on stderr: the best structural candidate against bits.
void structure_note(const struct model *model, const unsigned *widths, const struct sensitivity *sensitivity);
void widths_json(FILE *out, const struct model *model, const unsigned *widths, const struct sensitivity *sensitivity);
