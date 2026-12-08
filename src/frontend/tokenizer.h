// Byte-level BPE tokenizer read from a Hugging Face tokenizer.json (Qwen2/2.5/3 and Llama 3 style): added tokens
// matched first, NFC, the pre-split regex, byte-to-unicode mapping, then BPE merges by rank.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct tokenizer;

struct tokenizer *tokenizer_open(const char *model_directory);
void tokenizer_close(struct tokenizer *tokenizer);

// Token ids of text (UTF-8, length bytes) in a malloc'd array; returns the count.
size_t tokenizer_encode(struct tokenizer *tokenizer, const char *text, size_t length, uint32_t **ids);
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
