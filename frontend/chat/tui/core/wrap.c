#include "core/platform.h"
#include "core/wrap.h"

#include <stdbool.h>

#include "core/text.h"

size_t wrap_line_end(const wchar_t *text, size_t length, size_t from, int width)
{
    size_t end = from;
    for (int cells = 0; end < length && text[end] != L'\n'; end++) {
        cells += character_width(text[end]);
        if (cells > width && end > from) break;
    }
    return end;
}

// Start of the line after the one ending at end, or length + 1 when that was the last line.
static size_t next_line(const wchar_t *text, size_t length, size_t end)
{
    if (end >= length) return length + 1;
    return text[end] == L'\n' ? end + 1 : end;
}

void wrap_bounds(const wchar_t *text, size_t length, int width, size_t row, size_t *from, size_t *end)
{
    size_t start = 0, stop = wrap_line_end(text, length, 0, width);
    for (size_t line = 0; line < row; line++) {
        const size_t next = next_line(text, length, stop);
        if (next > length) break;  // row is past the last line: report the last one
        start = next;
        stop = wrap_line_end(text, length, start, width);
    }
    *from = start;
    *end = stop;
}

size_t wrap_rows(const wchar_t *text, size_t length, int width)
{
    size_t rows = 1;
    for (size_t end = wrap_line_end(text, length, 0, width), next; (next = next_line(text, length, end)) <= length; rows++)
        end = wrap_line_end(text, length, next, width);
    return rows;
}

void wrap_locate(const wchar_t *text, size_t length, int width, size_t index, size_t *row, int *column)
{
    size_t from = 0, end = wrap_line_end(text, length, 0, width);
    *row = 0;
    for (;;) {
        // A cursor on the break of a wrapped line belongs to the start of the next one.
        const bool here = index < end || end >= length || text[end] == L'\n';
        const size_t next = next_line(text, length, end);
        if ((index <= end && here) || next > length) break;
        from = next;
        end = wrap_line_end(text, length, from, width);
        ++*row;
    }
    *column = 0;
    for (size_t i = from; i < index && i < end; i++) *column += character_width(text[i]);
}

size_t wrap_index(const wchar_t *text, size_t length, int width, size_t row, int column)
{
    size_t from, end;
    wrap_bounds(text, length, width, row, &from, &end);
    size_t index = from;
    for (int cells = 0; index < end && cells + character_width(text[index]) <= column; index++) cells += character_width(text[index]);
    return index;
}
