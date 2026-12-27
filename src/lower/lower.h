// Lowering: the quantized model becomes the runtime's inputs, a schedule.h (dimensions, rotation signs, stop tokens and
// the offset and width of every operand) and the weight payload it indexes.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#include "../quant/sequential.h"

// Writes schedule, weights and forward.h (the driver, next to schedule); returns the payload size in bytes. Rejects unsupported compositions.
// keep (vocabulary pruning, NULL: none): the tokens the readout serves. Their head rows go first, in id order; the
// payload pads to the matrix's tile size, and schedule.h gets MODEL_READOUT, the readout row -> token id and token
// id -> row maps. A tied word matrix keeps the dropped rows after them for the embedding; a separate head drops them.
// MoE from a codes file: the expert codes are freed as the expert file is written, so score the C model before.
size_t lower(const struct quantized_model *quantized, const char *schedule, const char *weights, const bool *keep);
struct file_hash;
struct ple_bundle;
size_t lower_with_ple_hash(const struct quantized_model *quantized, const char *schedule, const char *weights,
                           const bool *keep, struct file_hash **ple_hash);
// The optional canonical PLE describes an already verified weights.ple sidecar in the output directory.
size_t lower_staged_payload(const struct quantized_model *quantized, const char *schedule, const char *weights,
                            const struct ple_bundle *ple);
// The Metal capability rule into schedule: MODEL_GPU 1 when every op of the composition has a Metal kernel (with the
// matrix widths of bits, the composition's matrix order), else 0 and MODEL_GPU_LACKS naming the first op without one.
void emit_indexed_gpu_rule(FILE *schedule, const struct composition *composition);
void emit_gpu_rule(FILE *schedule, const struct composition *composition, const unsigned *bits, size_t count);
// The expert file at path and its tables in schedule (lower's and lower_general's). Returns the NEON format tags.
void reorder_staged_experts(const struct composition *, const char *path, const char *header,
                            const char *pin, size_t file_bytes);
unsigned write_experts(const struct quantized_model *quantized, FILE *schedule, const char *path);
// A MoE op's parameters as the runtime's static const struct moe_c name (of the collection model_collections[0]).
void emit_moe(FILE *out, const char *name, const struct moe_p *moe, bool bf16_router, bool round_inputs);
// The general driver (general.c): lower's branch for compositions with block residuals or a loop. Payload by binding
// (codes for the matrix list, BF16 as stored for the product matrices that are not in it, F32 vectors), per block kind
// its weight table, the run list and forward.h's block functions; returns the payload size.
// Whether a composition lowers through the general driver (block residuals or a loop).
bool lower_general_kind(const struct composition *composition);
// What the runtime cannot run, before any quantization spends its time (lower_general_check: the general driver's part).
void lower_check(const struct model *model);
void lower_general_check(const struct composition *composition);
// Bytes lower_general stores outside the matrix list and the expert file (product matrices as stored, every other
// tensor widened to F32, each appended aligned): the budget's fixed part.
double general_fixed_bytes(const struct model *model);
bool general_source_binding(const struct composition *composition, const struct binding *binding, enum slot slot);
struct readout_order { unsigned *ids; unsigned count, vocab, padded; };
size_t lower_general(const struct quantized_model *quantized, const char *schedule, const char *weights,
                     const struct readout_order *words, bool reuse, struct file_hash **ple_hash, const struct ple_bundle *published);

// Shared by lower.c and general.c.
struct payload { FILE *file; size_t position; };
size_t append(struct payload *p, const void *data, size_t bytes);  // at a 4-byte boundary; returns the offset
void copy_packed_row(const uint8_t *in, size_t from, uint8_t *out, size_t to, size_t groups, unsigned bits);
size_t append_readout(struct payload *p, const struct quantized_model *q, const struct readout_order *words);
void emit_readout(FILE *out, const struct readout_order *words, bool tied);
void signs(FILE *out, const char *upper, const char *lower, size_t n);
void c_name(char *out, size_t size, const char *a, const char *b);

// Prepare call grouping and, with a writable copy, coalesce reads with their immediate RMSNorm consumers.
// Multi-query coalescing requires all query weights bound on every visit to the block.
struct block lower_plan_block(const struct block *source, struct op *rewritten, uint8_t *call_size, bool bound_multi_reads);
// The dead RMSNorm buffer a mixer may overwrite after consuming its inputs, or zero to keep them separate.
unsigned lower_mixer_reuses_norm(const struct block *block, unsigned mixer);
