// Growable byte and wide-character buffers.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

struct buffer { char *data; size_t len, cap; };
struct wide { wchar_t *data; size_t len, cap; };

// Returns memory resized to hold need elements, or NULL on overflow or allocation failure.
void *array_grow(void *memory, size_t *capacity, size_t need, size_t element);

bool wide_append(struct wide *out, const wchar_t *text, size_t size);
// Appends UTF-8. Invalid bytes and control characters become U+FFFD, tabs become spaces.
bool wide_append_utf8(struct wide *out, const char *text, size_t size);
void wide_clear(struct wide *text);
// Returns length characters of text as a malloc'd, NUL-terminated UTF-8 string and its length in *size. NULL if it is
// empty or not encodable (*size is 0) or memory ran out (*size is the most it could need).
char *wide_to_utf8(const wchar_t *text, size_t length, size_t *size);
