// Byte-level BPE tokenizer read from a Hugging Face tokenizer.json (Qwen2/2.5/3 and Llama 3 style): added tokens
// matched first, NFC, the pre-split regex, byte-to-unicode mapping, then BPE merges by rank.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

struct tokenizer;
struct model;

enum tokenizer_asset { TOKENIZER_JSON, TOKENIZER_CONFIG, TOKENIZER_TEMPLATE, TOKENIZER_ASSETS };
struct tokenizer_asset_data { char *bytes; size_t length; char sha256[65]; };
struct tokenizer_profile { bool ordinary_corpus; char fingerprint[65]; };
struct tokenizer_source {
    struct tokenizer_profile profile;
    struct tokenizer_asset_data assets[TOKENIZER_ASSETS];
};
extern const char *const tokenizer_asset_names[TOKENIZER_ASSETS];

// An explicit tokenizer-source.json pins the selected local assets for this operation. NULL means legacy root files.
struct tokenizer_source *tokenizer_source_load(const char *checkpoint_directory);
void tokenizer_source_free(struct tokenizer_source *source);
void tokenizer_profile_json(FILE *out, const struct tokenizer_profile *profile);
void tokenizer_fingerprint(bool ordinary, const char hashes[TOKENIZER_ASSETS][65], char digest[65]);
void model_metadata_artifacts(FILE *out, const struct model *model, const char *output_prefix);
// An independent package also needs copies of the legacy root assets.
void model_metadata_bundle(FILE *out, const struct model *model, const char *output_prefix);

struct tokenizer *tokenizer_open(const char *model_directory);
struct tokenizer *tokenizer_open_path(const char *directory_or_json);
struct tokenizer *tokenizer_open_model(const struct model *model);
void tokenizer_close(struct tokenizer *tokenizer);

// Token ids of text (UTF-8, length bytes) in a malloc'd array; returns the count.
size_t tokenizer_encode(struct tokenizer *tokenizer, const char *text, size_t length, uint32_t **ids);
size_t tokenizer_encode_corpus(struct tokenizer *tokenizer, const char *text, size_t length, uint32_t **ids);
// Encode each segment separately. Only segments with allow_added recognize the declared added tokens.
struct tokenizer_segment { const char *text; size_t length; bool allow_added; };
size_t tokenizer_encode_segments(struct tokenizer *tokenizer, const struct tokenizer_segment *segments, size_t count,
                                 uint32_t **ids);
// The UTF-8 text of ids, malloc'd and NUL-terminated; *length gets its size.
char *tokenizer_decode(const struct tokenizer *tokenizer, const uint32_t *ids, size_t count, size_t *length);
size_t tokenizer_vocabulary(const struct tokenizer *tokenizer);
// Whether id has a token string (tokenizer_decode accepts it).
bool tokenizer_known(const struct tokenizer *tokenizer, uint32_t id);
void tokenizer_keep_added(const struct tokenizer *tokenizer, bool *keep, size_t count);
// Unicode general category L* (Unicode 16), as the pre-split regex's \p{L}.
bool unicode_letter(uint32_t code_point);
