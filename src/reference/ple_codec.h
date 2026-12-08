#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// A v1 preview plan owns no memory. A zero-initialized plan has no codec.
enum ple_codec_kind { PLE_CODEC_NONE, PLE_CODEC_CODEBOOK3, PLE_CODEC_CODEBOOK4, PLE_CODEC_TERNARY };
enum { PLE_CODEC_MAX_ROW = 1024 };
struct ple_codec {
    enum ple_codec_kind kind;
    unsigned row_values, group_values;
    int8_t levels[16];
};

// The caller pins a regular JSON plan to its SHA-256 and supplies the source row width.
// A successful call replaces the POD. A malformed, mismatched or unpinned plan fails the command.
void ple_codec_plan_read(struct ple_codec *codec, const char *path, const char *sha256, unsigned row_values);

// Operands have exactly row_values scalar entries or ple_codec_row_bytes() packed bytes.
// The return value is false for an unsupported plan, nonfinite source values or invalid packed data.
size_t ple_codec_row_bytes(const struct ple_codec *codec);
bool ple_codec_encode(const struct ple_codec *codec, const uint16_t *bf16, uint8_t *packed);
bool ple_codec_decode(const struct ple_codec *codec, const uint8_t *packed, float *values);
bool ple_codec_preview(const struct ple_codec *codec, const uint16_t *bf16, float *values);
