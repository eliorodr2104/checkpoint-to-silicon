// Sequential GPTQ of the whole model with given widths (calibrate.c): the head (tied or not) first, on the reference's
// final hidden states, and a separate embedding with round-to-nearest (its input is one-hot, so GPTQ has nothing to
// compensate); then the layer applications in order, each matrix calibrated on inputs produced by the layers already
// quantized, its Hessian summed over every application of it.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../quant/quant.h"
#include "../reference/reference.h"

// Matrices in the order of `modelc bits`: the composition's list (composition.h: "word" or "head", each layer's in its
// recipe's order, "embedding" when the model has a separate head). LAYER_MATRICES and layer_roles: a dense layer's.
enum { LAYER_MATRICES = 7 };
enum { CALIBRATION_CHUNK = 16 };  // calibration rows whose matrix inputs are held at once
extern const enum role layer_roles[LAYER_MATRICES];
size_t matrix_count(const struct model *model);
void matrix_label(const struct model *model, size_t index, char label[16]);

struct quantized_model {
    struct reference values;  // the model with every matrix replaced by the FP16 values its codes stand for
    size_t count;
    unsigned *bits;
    uint8_t **packed;         // the codes in the runtime layout (pack_matrix), packed_bytes[i] each
    size_t *packed_bytes;
    uint32_t *expert_uses;    // MoE: layers x experts, calibration tokens the quantized layers route to each (lower)
    unsigned *expert_bits;    // MoE with expert_options: layers x experts widths (the gate slot holds them in order)
    float **routers;          // MoE with a router refit: per layer its refit router (experts x width), else NULL
    // From a mapped reference (the streaming compile): the codes live in one file in $TMPDIR, mapped at codes, matrix i
    // at codes_offset[i]; values is mapped too and widens each layer from them (reference_layer).
    uint8_t *codes;
    size_t codes_bytes, *codes_offset;
    int codes_fd;
    const struct mapped *packed_source;  // optional borrowed read-only stage mapping per matrix
};

// The word matrix (or head) between quantizations of the same reference and calibration rows: its prepared Hessian,
// and its codes and values at the last width. Zero-initialize; the next quantize_model reuses the Hessian, and the
// codes and values at the same width.
struct word_cache { struct prepared h; unsigned bits; uint8_t *packed; size_t packed_bytes; _Float16 *values; };
void word_cache_free(struct word_cache *cache);

// Expert-wise MoE quantization. Each expert by GPTQ on the calibration tokens routed
// to it: gate and up on their FFN inputs, down on its own inputs (SiLU(gate x) up x through the quantized gate and up),
// each second moment weighted per token by the gate weight to the power `weighting` and shrunk toward the layer's
// pooled moment with a prior worth `prior` tokens (rare experts see few tokens; with MODELC_COMPENSATE=1 down's toward
// its own diagonal, by at least 64). With targets, the router is refit first: a ridge regression of the FP router's
// logits on the FP model's inputs (targets) from the quantized model's.
struct expert_options {
    const unsigned *bits;     // layers x experts (NULL: every expert at its layer's gate width)
    unsigned weighting;       // 0, 1 or 2
    double prior;             // tokens; 0: no shrinkage
    const float *targets;     // layer (streamed) or teacher application (in-memory) x calibration tokens x experts
    const uint8_t *language;  // per calibration row its language (NULL: one), for expert_uses
    int focus;                // expert_uses count only the rows of this language (-1: all): the hot-first order
    unsigned widths;          // measure_routed_experts: the widths measured (bit b: width b; 0: all), others NAN
    const struct application *target_run;  // the teacher application's order (NULL for streamed layer targets)
    unsigned target_applications;
    size_t target_values;
};

// Add one visit's input moment and target cross product, then fit one shared BF16 router from all paired visits.
void router_moments(double *stats, const float *x, const float *targets, size_t tokens, size_t width, size_t experts);
void fit_applied_router(float *router, double *stats, size_t tokens, size_t width, size_t experts);

// Takes over reference (closed afterwards: its FP32 weights become quantized->values). cache may be NULL. experts:
// MoE layers as expert_options says (NULL: every expert at its layer's width, gate and up against the
// layer's MoE input, down to nearest).
void quantize_model(struct reference *reference, struct rows calibration, const unsigned *bits,
                    struct quantized_model *quantized, struct word_cache *cache, const struct expert_options *experts);
struct ple_bundle_reader;
struct bound_calibration_stage {
    const struct model *model;
    const struct application *application;  // NULL quantizes and runs the separate embedding.
    struct rows rows;
    const unsigned *bits;
    const struct expert_options *options;
    const struct stream *in, *out;
    struct ple_bundle_reader *ple;
    int codes_fd;  // writable, owned by the returned quantized model
    bool head;  // fit only the readout from a complete, original BF16 final carry
};
// Run the eager calibration arithmetic for one application against its incoming packed-model carry. The stage
// writes only that application's packed codes and advances the same ordered batch of complete calibration rows.
void quantize_bound_stage(const struct bound_calibration_stage *stage, struct quantized_model *quantized);
void quantized_model_free(struct quantized_model *quantized);
// The per-layer cache (--cache DIR; NULL: none): each segment of layer applications stored under a chain key K_s =
// H(K_{s-1}, its widths, its tensors, the calibration rows, the quantizer version) with its codes, refit routers,
// routing counts and the calibration state after it; the head and embedding under keys of their own. A compile whose
// widths change from layer l on reuses the layers before it. Mapped references only.
extern const char *calibrate_cache;
extern bool calibrate_cache_only;  // lower requires complete hits and opens the cache read-only
// Layer matrix i of the list: the slot it binds (composition.h) and the tap its input comes from (interpret.h's TAP_*),
// or -1 for an expert collection (the MoE technology's own quantizer).
int matrix_input(const struct model *model, size_t i, enum slot *slot);
// Bytes of matrix i's codes at quantized->bits (and expert_bits): a MoE op's first matrix holds all its experts.
size_t calibrate_codes_bytes(const struct model *model, const struct quantized_model *quantized, size_t i);
// The matrix that holds stored layer l's expert collection (its MoE op's first entry) and the op, or SIZE_MAX (no MoE).
size_t calibrate_collection(const struct composition *composition, unsigned l, const struct op **op);
// GPTQ of a rows x columns matrix (data, or widened from source when data is NULL: a mapped reference) against a
// prepared input, QUANT_ROWS rows at a time: codes into packed (pack_bytes), FP16 values into values (rows x columns, or
// NULL: dropped). GPTQ is row by row, so the blocks give the codes and values of the whole matrix bit for bit (a block
// is a multiple of the 4-row code tile) and a vocabulary matrix is never in memory whole. Blocks run on up to workers
// threads (0: as many as the memory budget allows).
enum { QUANT_ROWS = 4096 };
void quantize_rows(const float *data, const struct tensor *source, size_t rows, size_t columns, const struct prepared *p,
                   unsigned bits, float *values, uint8_t *packed, unsigned workers);
// Matrix i's code pages stop counting against the process (codes in a file only; read again on use).
void quantized_release(const struct quantized_model *quantized, size_t i);

// MoE layers (experts.c): gate | up | down contiguous per expert, the experts one after the other. In a quantized_model
// the gate slot of a MoE layer holds them (its width is the experts'), up and down hold nothing.
size_t expert_bytes(const struct model *model, unsigned bits);
// Its extent in the expert file: a ternary expert base-3 packed (t1_pack), the others as expert_bytes (pruned: 0).
size_t expert_file_bytes(const struct model *model, unsigned bits);
// One matrix in the expert file: base-3 (t1_bytes) when ternary, else pack_bytes.
size_t matrix_file_bytes(size_t rows, size_t columns, unsigned bits);
// The bytes of a layer's experts at widths bits (NULL: all at uniform).
size_t layer_expert_bytes(const struct model *model, const unsigned *bits, unsigned uniform);
// One MoE layer under expert_options (quantize_model's loop, once the layer's q, k, v and o are quantized): the
// stream's rows (the layer's input) become its output through the quantized layer. Counts expert_uses. original: the
// original model's rows between the layer's attention and FFN (error compensation), or NULL.
void quantize_routed_experts(struct quantized_model *quantized, unsigned layer, const struct stream *stream,
                             const struct stream *original, struct rows calibration, const struct expert_options *options);

// The same routed fitter for a bound MoE; inputs (the experts' inputs, N x their width) are already tapped and its
// router is BF16. routed: the router's input (N x width) when it is not the experts' (a latent MoE's second input), or NULL.
void quantize_bound_experts(struct quantized_model *quantized, unsigned layer, struct rows calibration,
                            const struct expert_options *options, const float *inputs, const float *routed);

// The expert part of the MoE sensitivity (analysis/moe.c), on the FP reference's own stream: per layer and expert the
// output error of the expert quantized as quantize_routed_experts would, at widths 1 (ternary), 2, 3 and 4, and of the
// expert pruned (width 0: the change of the layer's output when the router falls through to the next expert, the
// weights renormalized as the router does) (errors: layers x experts x EXPERT_WIDTHS; per expert the squared error of
// its output times its squared gate weight, summed over its tokens, over all calibration tokens: its share of the
// layer's output error), the FP router's logits (targets: layers x calibration tokens x experts, or NULL), the routing
// counts (uses: layers x experts, added to), the mean square of each layer's output per token (residual: layers) and
// the head's input moment (head, width x width, or NULL). keep (or NULL): per layer a mask of widths (bit b: width b)
// whose codes to keep in kept[layer * EXPERT_WIDTHS + b] (malloc'd; the probes of the per-layer KL factor), measured
// whatever options->widths says; bit MERGE_ANALYSIS: the merge analysis of that layer into merges (or NULL).
// Expert merge analysis reports MERGE_FIELDS per expert: its most similar expert of the layer (cosine of
// their outputs on MERGE_SAMPLE tokens, through a random projection), that cosine squared, the output error of serving
// its tokens with that expert instead (as errors), and the weight residual |W_e - P W_c|^2 / |W_e|^2 after matching
// c's hidden units to e's (greedy, by the cosine of their gate | up rows and down columns).
// pair_errors (layers x experts x EXPERT_PAIRS, or NULL): the error with gate and up at a bits and down at b, from the
// matrices quantized for the scalar widths a and b, where widths 2, 3 and 4 are measured (the ternary pairs: and 1); NAN elsewhere.
enum { EXPERT_WIDTHS = 5, EXPERT_MIN_BITS = 0, MERGE_ANALYSIS = 1u << 7, MERGE_FIELDS = 4, MERGE_SAMPLE = 2048 };
// Mixed widths (gate and up at a, down at b, a != b): the six affine pairs in the order (2,3) (2,4) (3,2) (3,4) (4,2) (4,3),
// then the ternary ones (1,2) (1,3) (1,4) (2,1) (3,1) (4,1). Widths 1..4 are kept per expert while measuring (index width - 1).
enum { EXPERT_AFFINE_PAIRS = 6, EXPERT_PAIRS = 12, EXPERT_PAIR_TERNARY = 1, EXPERT_PAIR_MIN = 2, EXPERT_PAIR_MAX = 4,
       EXPERT_PAIR_WIDTHS = 4 };
static inline unsigned expert_pair_index(unsigned gate, unsigned down)
{
    if (gate == EXPERT_PAIR_TERNARY) return EXPERT_AFFINE_PAIRS + down - EXPERT_PAIR_MIN;
    if (down == EXPERT_PAIR_TERNARY) return EXPERT_AFFINE_PAIRS + 3 + gate - EXPERT_PAIR_MIN;
    return (gate - EXPERT_PAIR_MIN) * 2 + (down < gate ? down - EXPERT_PAIR_MIN : down - EXPERT_PAIR_MIN - 1);
}
static inline unsigned expert_pair_gate(unsigned pair)
{
    if (pair >= EXPERT_AFFINE_PAIRS) return pair < EXPERT_AFFINE_PAIRS + 3 ? EXPERT_PAIR_TERNARY : EXPERT_PAIR_MIN + pair - EXPERT_AFFINE_PAIRS - 3;
    return EXPERT_PAIR_MIN + pair / 2;
}
static inline unsigned expert_pair_down(unsigned pair)
{
    if (pair >= EXPERT_AFFINE_PAIRS) return pair < EXPERT_AFFINE_PAIRS + 3 ? EXPERT_PAIR_MIN + pair - EXPERT_AFFINE_PAIRS : EXPERT_PAIR_TERNARY;
    const unsigned gate = expert_pair_gate(pair), skip = pair % 2;
    return EXPERT_PAIR_MIN + skip + (EXPERT_PAIR_MIN + skip >= gate);
}
static inline bool expert_pair_ternary(unsigned pair) { return pair >= EXPERT_AFFINE_PAIRS; }
// A restored layer is replayed (the FP carry advances) but not measured. Domain recovery has no load: it resumes local
// errors only. With load (measure_routed_experts), the whole measurement resumes: head, targets and kept codes too.
struct expert_measure_resume {
    const bool *restored;                              // authenticated results, one per stored layer
    void (*save)(void *, unsigned, uint8_t *const *);  // after a new layer's measurements, with its kept codes per width
    void (*load)(void *, unsigned, uint8_t *const *);  // fills the kept codes of a restored layer
    void *context;
};
struct expert_domains {
    const uint8_t *language;  // domain of each calibration row, repeated across applications
    uint64_t *counts;         // domain x stored layer x expert, or NULL
    double *errors;           // stored layer x expert x width x domain, same denominator as pooled, or NULL
    double *pair_errors;      // stored layer x expert x pair x domain for the pair table (NULL: not kept)
    const struct expert_measure_resume *resume;  // domain recovery only, no codes, head or targets
};
// The same on the in-memory reference (a looped composition): per stored layer, after its last application, over the
// tokens of all its applications (errors divided by one application's tokens); each expert quantized as the in-memory
// store's quantizer does (gate and up by GPTQ against the layer's MoE input over all its applications, down to nearest).
// wanted: the per-layer widths measured (bit b: width b; NULL measures all). The anchor sweep also measures
// all widths when an expert saw fewer than one group of routes. Pruned: fall through to the next expert by biased score.
void measure_applied_experts(const struct reference *reference, struct rows calibration, const unsigned *wanted, double *errors,
                             double *pair_errors, uint32_t *uses, const unsigned *keep, uint8_t **kept, double *residual, double *head, float *targets,
                             const struct expert_domains *domains);
void applied_router_targets(const struct reference *reference, struct rows calibration, float *targets);
void measure_routed_experts(const struct reference *reference, struct rows calibration, const struct expert_options *options,
                            double *errors, double *pair_errors, float *targets, uint32_t *uses, const unsigned *keep, uint8_t **kept,
                            double *residual, double *head, const struct expert_domains *domains, double *merges);
