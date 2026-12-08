#pragma once

#include <stdint.h>

struct model;
struct ple_manifest;
struct ple_bundle;
struct ple_bundle_reader;
struct ple_codec;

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
void ple_bundle_reader_close(struct ple_bundle_reader *reader);

// Read the requested layer's BF16 rows using its original hash parameters, then widen to a new FP32 buffer.
float *ple_bundle_features(struct ple_bundle_reader *reader, const struct model *model, unsigned layer,
                           const uint32_t *ids, unsigned tokens);
