// KL sensitivity of every weight matrix at every width: the matrix alone is quantized (block Hadamard + GPTQ, on the
// second moment of its own inputs over calibration text), and the KL divergence of the next-token distribution from the
// FP32 reference is measured on held-out text. The bit allocation reads this table.
#pragma once

#include <stdio.h>

#include <stddef.h>
#include <stdint.h>

#include "../quant/quant.h"
#include "../reference/reference.h"

enum { DOMAIN_PRIOR_ROUTES = 8 };

struct sensitivity {
    size_t count;            // matrices: "word" (the tied embedding and head), then "LAYER.q", .k, .v, .o, .gate, .up, .down
    char (*labels)[16];
    uint64_t *elements;
    // count x QUANT_WIDTHS, nats per token: the mean of the English and Italian means. Measured at SENSITIVITY_ANCHOR
    // bits and scaled by output error: the matrix's own at every width on 4 layers (0, L/3, 2L/3, L - 1) and the word
    // matrix, the median ratio of those layers elsewhere.
    double *kl;
    double *table;           // count x TABLE_WIDTHS: the same KL in the table format (quantize_table), scaled the same way
    // Structural candidates per layer (layers x STRUCTURE_CANDIDATES), KL as above: the layer removed (attention and
    // FFN outputs zero, the residual passes through), and the eighth of its FFN neurons with the least output removed.
    double *structure;
    // Matrix replacements per matrix (NAN where they do not apply). shared: KL of using the previous layer's matrix of
    // the same role, from its output error times the matrix's own KL per unit of error. low_rank and delta: output error
    // at equal bytes over that of the matrix at SENSITIVITY_ANCHOR bits (below 1: it beats bits), measured with real
    // quantized residuals: an FP16 low-rank pair on the error one width narrower (on the 4 layers only), and the previous layer's quantized
    // matrix times a per-row scale plus the residual at the anchor width.
    double *shared, *low_rank, *delta;
    // Exact rewrite: the output error of q, k, v (gate, up) with the layer's attention (FFN) norm weights folded into
    // their columns, over the unfolded one, at SENSITIVITY_ANCHOR bits (NAN for the other matrices).
    double *fold;
    // Diagnostic: the output error at SENSITIVITY_ANCHOR bits on the held-out rows' inputs over the calibration
    // error, per layer matrix (NAN for the word matrix and the embedding). Well above 1: too little calibration.
    double *heldout;
    // MoE (moe.c): the table is per unit instead, units = matrices then layers x experts, and widths are chosen through
    // moe_* below (predicted_kl, allocate_widths and widths_for_kl call them); the arrays above stay NULL but labels
    // and elements, which cover the units.
    struct moe_sensitivity *moe;
};

// MoE sensitivity: the per-expert output errors of measure_routed_experts turned into KL by a per-layer factor
// (kappa: KL per unit of summed expert error), measured on anchor layers with every expert at 3 bits and interpolated
// between them in log (on the 8-layer cut kappa fell from 1.67 at layer 0 to 0.22 at layer 2, so the first layers get
// anchors of their own); the head and the embedding by their measured KL at 3 and 4 bits. Attention matrices stay at 4 bits.
// Probes: measured against predicted KL of a few configurations (the proxy's check).
enum { MOE_ANCHORS = 6, MOE_PROBES = 16 };
struct moe_domains;
struct moe_sensitivity {
    const struct model *model;
    unsigned layers, experts;
    double *errors;    // layers x experts x EXPERT_WIDTHS (widths 0-4: pruned, ternary, 2, 3, 4 bits)
    // layers x experts x EXPERT_PAIRS: error with gate and up at a bits, down at b (expert_pair_index), NAN if not measured.
    // NULL: no mixed projection is offered (MODELC_MOE_PROJECTION=0, or a model without them).
    double *pairs;
    uint32_t *uses;    // layers x experts: FP routing counts on the calibration rows
    double *residual;  // layers: mean square of the layer's output per token
    double *kappa;     // layers
    double head_kl[2], embedding_kl[2];  // at 3 and 4 bits
    // MODELC_EMBED_WIDE=1: the embedding measured and offered at 6 and 8 bits too. The quantizer clips at 8: a group's
    // zero is an int8 in half steps (header_round), at most 63.5 steps, and a signed range needs 128 of them. So 8 bits
    // measures about as bad as 3 and 6 wins on KL and bytes, until the header holds a wider zero.
    bool embedding_wide;
    double embedding_wide_kl[2];
    // MODELC_MOE_PROBE4=1: the anchors' KL with every expert at 4 bits too, and from both probes the slopes of a layer's
    // KL against its error below and above the 3-bit point, over kappa (layers x 2, behind kappa in its allocation).
    // slope NULL: one line through the origin.
    bool probe4;
    double anchor_kl4[MOE_ANCHORS], *slope;
    // Of the n layers with experts (all L in most models) the 0th, 1st, n/12th, n/3rd, 2n/3rd and last (distinct, in
    // order); the check layer is the n/3rd.
    unsigned anchors[MOE_ANCHORS], anchor_count, check_layer;
    struct { char what[48]; double measured, predicted; } probe[MOE_PROBES];
    int probes;
    unsigned weighting;
    double prior;
    bool anchor4;       // approximate T1, 2 and 3 bits from measurements at 4 bits, by checkpoint source format
    // Not in the table: the low widths the allocator may take (bit 0: pruned, bit 1: ternary; MODELC_MOE_LOW, none by
    // default until a full build confirms them at the gate) and the ranks per layer (by FP uses) the expected mapped prefix holds,
    // which take no ternary (MODELC_MOE_PREFIX bytes, default 3 GiB: half of a 6 GiB expert budget).
    unsigned offered, streamed;
    bool mx4;  // the experts are MXFP4 sources: WIDTH_MX4 is offered at no error (moe_mx4_source)
    bool *without_experts;  // per layer: no expert collection, its units pruned at no cost (NULL: every layer has one)
    struct moe_domains *domains;   // training-domain costs used only for expert width allocation
};
// Measure routes on the existing calibration rows, using their corpus labels. The optional sidecar is independent of
// the pooled sensitivity and router-target caches.
void moe_domain_profile(struct moe_sensitivity *s, const struct reference *reference, struct rows calibration,
                        const uint8_t *language, const char *cache, const char (*checkpoint)[65]);
// Exposure by domain comes from the calibration rows. Counts are domain x stored layer x expert.
void moe_domain_uses(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts);
// Local error contributions on the same tokens as errors, split as layer x expert x width x domain.
void moe_domain_errors(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts, const double *errors);
// The same with the pair table's local errors (layers x experts x EXPERT_PAIRS x domain; NULL: none); a pair is offered
// only with them.
void moe_domain_errors_pairs(struct moe_sensitivity *s, const size_t *rows, const uint64_t *counts, const double *errors,
                             const double *pairs);
// Whether every expert is an MXFP4 source the expert file can keep as it is (WIDTH_MX4: one tensor per expert, E8M0 scales).
bool moe_mx4_source(const struct model *model);
// Whether pairs are measured and offered for a model: it takes projection widths and MODELC_MOE_PROJECTION is not 0.
bool moe_pairs_enabled(const struct model *model);
// Per expert (layers x experts) its rank in its layer by FP uses, 0 the most used (ties: the lower id). malloc'd.
unsigned *moe_ranks(const struct moe_sensitivity *t);
// Mean KL per held-out token of the mapped reference with some matrices from codes (packed: matrix_count pointers,
// NULL where from the checkpoint; bits likewise; expert_bits: layers x experts or NULL) against the teacher's top
// tokens (reference_score_rows on the FP reference).
double moe_probe(const struct model *model, uint8_t *const *packed, const unsigned *bits, const unsigned *expert_bits,
                 struct rows held, const uint32_t *top, const float *logp);
// Calibration for MoE models: rows_per_language[l] rows from each language's train split, evenly spread and clear
// of gate rows, plus MOE_HELD held-out rows per language from valid. Rows have MOE_ROW tokens, limited by the dense
// context of bound-text checkpoints. language gives each calibration row's domain index (malloc'd).
enum { MOE_ROW = 512, MOE_HELD = 2 };
struct tokenizer;
struct rows moe_calibration_rows(struct tokenizer *tokenizer, size_t length, const char *corpora, const size_t per_language[],
                                 struct rows *heldout, uint8_t **language);
struct rows moe_calibration(const struct model *model, const char *corpora, const size_t rows_per_language[], struct rows *heldout,
                            uint8_t **language);
// The table, measured on a mapped FP reference, or read from file (measured on the same checkpoint (NULL: not keyed), rows, options and
// MOE_VERSION) and written there. Fills s and, when requested, maps the teacher router targets (returns its mapped
// bytes for munmap): layers x tokens x experts for streamed models, applications x tokens x experts for looped models.
// With language labels, record domain-local errors whenever the existing sensitivity pass is needed.
// recover_domains is for plan-only callers: a valid pooled table can recover its missing domain measurements without
// reopening targets or rerunning the held-out probes.
// require_pooled rejects a missing or incompatible pooled table before any sensitivity forward or target generation.
size_t moe_sensitivity_cached(const char *file, const char (*checkpoint)[65], const struct reference *reference,
                              struct rows calibration, struct rows heldout, unsigned weighting, double prior, bool anchor4,
                              const uint8_t *language, bool recover_domains, bool require_pooled,
                              struct sensitivity *s, float **targets);
// Bump when a quantizer's arithmetic changes what the table holds (with quantizer_version, quant/calibrate.c).
// 4: the pair table (mixed gate/up and down widths) next to the errors. 5: it holds the six pairs with a ternary matrix
// too. 6: the ternary grid has 16 shares (f248102).
enum { MOE_VERSION = 6 };
// The bytes of a unit at a width (experts: their 16 KB extents in the expert file; a projection descriptor works too).
double moe_unit_bytes(const struct model *model, size_t unit, unsigned bits);
double moe_predicted(const struct sensitivity *s, const unsigned *widths);
// The units' bytes at their narrowest and widest options.
void moe_range(const struct sensitivity *s, double *lo, double *hi);
// Widths (all units) with the least predicted KL whose units fit room bytes.
unsigned *moe_allocate(const struct sensitivity *s, double room);
// Optional caller storage for (1 + LANGUAGES) width vectors: pooled baseline, then each domain. Returns the chosen widths.
unsigned *moe_allocate_candidates(const struct sensitivity *s, double room, unsigned *plans);
bool moe_projection_supported(const struct model *model);
struct moe_projection_candidate {
    size_t expert, trade;  // flattened expert IDs, trade == SIZE_MAX for a same-extent upgrade
    unsigned domains;     // training domains that proposed these same two changes
};
// A bounded list of unmeasured tests against the pooled plan, with exact unchanged padded expert bytes.
// The caller reserves LANGUAGES candidate records. Indices address the expert portion of baseline.
size_t moe_projection_candidates(const struct sensitivity *s, const unsigned *baseline, double room,
                                  struct moe_projection_candidate *out, size_t *aligned_expert_bytes);
double moe_min_bytes(const struct sensitivity *s);  // the smallest bytes the offered options reach (fixed bytes not counted)
// ",\n \"projection_choices\": [...]": per mixed expert its widths, bytes, error against the scalar widths and worst domain.
// Nothing when there is none.
void moe_projection_json(FILE *out, const struct sensitivity *s, const unsigned *widths);
// ",\n \"moe_sensitivity\": {...}": the predicted KL of widths, per layer its factor, the head's and the embedding's KL, the probes.
void moe_json(FILE *out, const struct sensitivity *s, const unsigned *widths);
// The bytes outside the units: the FP16 vectors and routers, alignment.
double moe_fixed_bytes(const struct model *model);
enum { STRUCTURE_LAYER, STRUCTURE_FFN, STRUCTURE_CANDIDATES };
enum { SENSITIVITY_ANCHOR = 4 };
enum { TABLE_MIN_BITS = 3, TABLE_MAX_BITS = 4, TABLE_WIDTHS = TABLE_MAX_BITS - TABLE_MIN_BITS + 1 };  // the width whose KL is measured; the others are scaled from it

// english and italian are the held-out rows of each language; calibration rows give the input second moments.
void sensitivity_measure(const struct reference *reference, struct rows calibration, struct rows english,
                         struct rows italian, struct sensitivity *sensitivity);
// The same table kept in a file between compiles: read from file when it was measured on the same checkpoint (files
// hashed as checkpoint, or hashed here when NULL), config.json, rows and SENSITIVITY_VERSION; otherwise measured and
// written to file. file NULL: measured only. Doubles are written with 17 digits, so a table read back is bit-identical.
void sensitivity_cached(const char *file, const char (*checkpoint)[65], const struct reference *reference,
                        struct rows calibration, struct rows english, struct rows italian, struct sensitivity *sensitivity);
// Bump when the reference, the quantizer or the measurement changes what the table holds: saved tables go stale.
// With table_offered (MODELC_TABLE=1) the table KLs are measured too, with integer levels: version 7; without, version 6,
// table_kl null, and saved version-6 tables load unchanged.
enum { SENSITIVITY_VERSION = 6, SENSITIVITY_VERSION_TABLE = 7 };
int sensitivity_version(void);
void sensitivity_free(struct sensitivity *sensitivity);
