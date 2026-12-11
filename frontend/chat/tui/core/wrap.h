// Wrapping wide text to a number of terminal cells. The composer and the transcript share it.
#pragma once

#include <stddef.h>
#include <wchar.h>

// Where the line that starts at from ends: at a newline (which is not part of the line) or before the first
// character that does not fit in width cells. A line takes at least one character unless it is empty.
size_t wrap_line_end(const wchar_t *text, size_t length, size_t from, int width);
// Number of lines when text is wrapped to width. Empty text, and text that ends with a newline, end in an empty line.
size_t wrap_rows(const wchar_t *text, size_t length, int width);
// Line and cell column of the character at index (length is allowed: the cursor after the last one).
void wrap_locate(const wchar_t *text, size_t length, int width, size_t index, size_t *row, int *column);
// The reverse: the index in line row (the last line if row is past it) nearest to column without passing it.
size_t wrap_index(const wchar_t *text, size_t length, int width, size_t row, int column);
// First index of line row, and one past its last character.
void wrap_bounds(const wchar_t *text, size_t length, int width, size_t row, size_t *from, size_t *end);
