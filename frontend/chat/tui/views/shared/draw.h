// Clipped text drawing on stdscr, and key hints.
#pragma once

#include <stddef.h>
#include <wchar.h>

// Draws up to size characters at (y, x), stopping at a newline or when width cells are used.
void draw_text(int y, int x, const wchar_t *text, size_t size, int width);
// Like draw_text, but when the text is wider than width it keeps the end and starts with an ellipsis.
void draw_text_tail(int y, int x, const wchar_t *text, size_t size, int width);
// Like draw_text, but ends with an ellipsis when the text does not fit. Returns the cells used.
int draw_text_cut(int y, int x, const wchar_t *text, size_t size, int width);
// Draws a whole string at (row, col), clipped to the right edge of the screen.
void draw_label(int row, int col, const wchar_t *label);
// Draws a string in attr, clipped to width. Returns the cells used.
int draw_styled(int y, int x, const wchar_t *text, int attr, int width);
// Cells taken by text on screen.
int text_cells(const wchar_t *text);

// A key and what it does: "↵ send". Keys are drawn in the accent, the action muted.
struct hint { const wchar_t *key, *action; };
// Cells the hints take when drawn whole, at most count of them, two cells apart.
int hints_width(const struct hint *hints, size_t count);
// Draws as many hints as fit in width, from the first. Returns the cells used.
int draw_hints(int y, int x, const struct hint *hints, size_t count, int width);
