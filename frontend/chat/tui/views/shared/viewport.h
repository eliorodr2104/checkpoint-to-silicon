// A scrolling window over wrapped lines. Views run once with paint off to count lines, then again with paint
// on to draw the visible slice.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

struct viewport {
    size_t line, start;      // next line number, first visible line
    int row, rows, width, x; // screen rectangle
    bool paint;
    const wchar_t *edge;     // optional gutter character drawn at column gutter
    const wchar_t *inner;    // optional second gutter character drawn at x - 2 (tool output)
    int gutter;
};

// Adds one line and returns its screen row, or -1 if it is not visible. Draws the gutters of a visible line.
int viewport_row(struct viewport *view);
// Adds one line. Draws it if it falls inside the visible slice.
void viewport_line(struct viewport *view, const wchar_t *text, size_t length, int attr);
// Wraps text to view->width at spaces (a longer word is cut), one viewport_line per row. Newlines start a new row.
void viewport_wrap(struct viewport *view, const wchar_t *text, size_t length, int attr);
