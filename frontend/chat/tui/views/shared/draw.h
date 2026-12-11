// Clipped text drawing on stdscr.
#pragma once

#include <stddef.h>
#include <wchar.h>

// Draws up to size characters at (y, x), stopping at a newline or when width cells are used.
void draw_text(int y, int x, const wchar_t *text, size_t size, int width);
// Like draw_text, but when the text is wider than width it keeps the end and starts with an ellipsis.
void draw_text_tail(int y, int x, const wchar_t *text, size_t size, int width);
// Draws a whole string at (row, col), clipped to the right edge of the screen.
void draw_label(int row, int col, const wchar_t *label);
