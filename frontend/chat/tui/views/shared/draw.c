#include "core/platform.h"
#include "views/shared/draw.h"

#include <curses.h>
#include <limits.h>

#include "core/text.h"

void draw_text(int y, int x, const wchar_t *text, size_t size, int width)
{
    if (width <= 0 || !text || y < 0 || y >= LINES || x < 0 || x >= COLS) return;
    size_t count = 0;
    for (; count < size && text[count] != L'\n'; count++) {
        const int cells = character_width(text[count]);
        if (cells > width) break;
        width -= cells;
    }
    if (count) (void)mvaddnwstr(y, x, text, count > INT_MAX ? INT_MAX : (int)count);
}

void draw_text_tail(int y, int x, const wchar_t *text, size_t size, int width)
{
    int cells = 0;
    for (size_t i = 0; i < size; i++) cells += character_width(text[i]);
    if (cells <= width || width < 2) {
        draw_text(y, x, text, size, width);
        return;
    }
    size_t first = size;  // keep the longest tail that fits beside the ellipsis
    for (int room = width - 1; first && character_width(text[first - 1]) <= room; first--) room -= character_width(text[first - 1]);
    draw_text(y, x, L"…", 1, 1);
    draw_text(y, x + 1, text + first, size - first, width - 1);
}

void draw_label(int row, int col, const wchar_t *label)
{
    draw_text(row, col, label, wcslen(label), COLS - col - 1);
}
