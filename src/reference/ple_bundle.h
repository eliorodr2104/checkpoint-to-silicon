#pragma once

#include <stddef.h>
#include <stdint.h>

struct model;
struct ple_manifest;
struct ple_bundle;
struct ple_bundle_reader;
struct ple_codec;
struct ple_mixed_plan;
struct ple_bundle_layer;
struct ple_ids;
struct ngram_hash_p;

struct ple_bundle_stats { uint64_t index_bytes, rows, reads, payload_bytes; };

// Verify the sealed receipt against the original manifest and keep the authenticated index open.
// One reader can serve successive rows and layers. Calls on the same reader must be serial.
struct ple_bundle_reader *ple_bundle_reader_open(const struct ple_manifest *manifest, const char *bundle,
                                                const char *receipt, const char *receipt_sha256,
                                                const char *source_manifest_sha256);
const struct ple_bundle *ple_bundle_reader_layout(const struct ple_bundle_reader *reader);
struct ple_bundle_stats ple_bundle_reader_stats(const struct ple_bundle_reader *reader);
void ple_bundle_reader_preview(struct ple_bundle_reader *reader, unsigned bits);
void ple_bundle_reader_preview_plan(struct ple_bundle_reader *reader, const struct ple_codec *codec);
// Reconstruct each row at the width its group has in the plan. The reader keeps the pointer; the caller owns the plan.
void ple_bundle_reader_preview_mixed(struct ple_bundle_reader *reader, const struct ple_mixed_plan *plan);
// Plan the reader's own BF16 bundle with uniform importance as lower-stages does (min_format 0: INT4) and preview that
// plan. The caller owns plan and frees it with ple_mixed_plan_free after the reader is closed.
void ple_bundle_reader_preview_mixed_spec(struct ple_bundle_reader *reader, struct ple_mixed_plan *plan, double budget_bits,
                                          unsigned group_rows, unsigned min_format);
void ple_bundle_reader_close(struct ple_bundle_reader *reader);

// Read the requested layer's BF16 rows using its original hash parameters, then widen to a new FP32 buffer.
float *ple_bundle_features(struct ple_bundle_reader *reader, const struct model *model, unsigned layer,
                           const uint32_t *ids, unsigned tokens);

// Sorted layer-relative rows the calibration rows touch through one layer's hash, one entry per touch.
uint64_t *ple_hash_touches(const struct ngram_hash_p *hash, const struct ple_ids *ids, size_t *count);
// A ple_touch_fn over a model's mapped PLE hash parameters. The context is a struct ple_touch_source.
struct ple_touch_source { const struct model *model; const struct ple_ids *ids; };
uint64_t *ple_model_touches(void *context, const struct ple_bundle_layer *layer, size_t *count);
