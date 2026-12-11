#include "core/platform.h"
#include "views/shared/draw.h"

#include <curses.h>
#include <limits.h>

#include "core/text.h"
#include "views/shared/theme.h"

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

static int cells_of(const wchar_t *text, size_t size)
{
    int cells = 0;
    for (size_t i = 0; i < size && text[i] != L'\n'; i++) cells += character_width(text[i]);
    return cells;
}

int text_cells(const wchar_t *text)
{
    return text ? cells_of(text, wcslen(text)) : 0;
}

void draw_text_tail(int y, int x, const wchar_t *text, size_t size, int width)
{
    if (cells_of(text, size) <= width || width < 2) {
        draw_text(y, x, text, size, width);
        return;
    }
    size_t first = size;  // keep the longest tail that fits beside the ellipsis
    for (int room = width - 1; first && character_width(text[first - 1]) <= room; first--) room -= character_width(text[first - 1]);
    draw_text(y, x, glyphs.ellipsis, 1, 1);
    draw_text(y, x + 1, text + first, size - first, width - 1);
}

int draw_text_cut(int y, int x, const wchar_t *text, size_t size, int width)
{
    const int cells = cells_of(text, size);
    if (cells <= width) {
        draw_text(y, x, text, size, width);
        return cells;
    }
    if (width < 1) return 0;
    draw_text(y, x, text, size, width - 1);
    int used = 0;
    for (size_t i = 0; i < size && used + character_width(text[i]) <= width - 1; i++) used += character_width(text[i]);
    draw_text(y, x + used, glyphs.ellipsis, 1, 1);
    return used + 1;
}

void draw_label(int row, int col, const wchar_t *label)
{
    draw_text(row, col, label, wcslen(label), COLS - col - 1);
}

int draw_styled(int y, int x, const wchar_t *text, int attr, int width)
{
    attron(attr);
    const int used = draw_text_cut(y, x, text, wcslen(text), width);
    attroff(attr);
    return used;
}

static int hint_cells(const struct hint *hint)
{
    return text_cells(hint->key) + 1 + text_cells(hint->action);
}

int hints_width(const struct hint *hints, size_t count)
{
    int width = 0;
    for (size_t i = 0; i < count; i++) width += (i ? 2 : 0) + hint_cells(&hints[i]);
    return width;
}

int draw_hints(int y, int x, const struct hint *hints, size_t count, int width)
{
    int used = 0;
    for (size_t i = 0; i < count; i++) {
        const int gap = i ? 2 : 0, cells = hint_cells(&hints[i]);
        if (used + gap + cells > width) break;
        used += draw_styled(y, x + used, L"  ", A_NORMAL, gap);
        used += draw_styled(y, x + used, hints[i].key, theme[ROLE_ACCENT], cells);
        used += draw_styled(y, x + used, L" ", A_NORMAL, 1);
        used += draw_styled(y, x + used, hints[i].action, theme[ROLE_MUTED], cells);
    }
    return used;
}
