#include "core/platform.h"
#include "views/shared/viewport.h"

#include <curses.h>

#include "core/wrap.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

int viewport_row(struct viewport *view)
{
    const size_t line = view->line++;
    if (!view->paint || line < view->start || line - view->start >= (size_t)view->rows) return -1;
    const int row = view->row + (int)(line - view->start);
    attron(theme[ROLE_BORDER]);
    if (view->edge) draw_text(row, view->gutter, view->edge, 1, 1);
    if (view->inner) draw_text(row, view->x - 2, view->inner, 1, 1);
    attroff(theme[ROLE_BORDER]);
    return row;
}

void viewport_line(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    const int row = viewport_row(view);
    if (row < 0 || !text) return;
    attron(attr);
    draw_text(row, view->x, text, length, view->width);
    attroff(attr);
}

void viewport_wrap(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    for (size_t from = 0; from < length;) {
        size_t end = wrap_line_end(text, length, from, view->width), next = end;
        // Break after the last space of the row, so words stay whole. A word longer than the row is cut.
        if (end < length && text[end] != L'\n' && text[end] != L' ') {
            size_t space = end;
            while (space > from && text[space - 1] != L' ') space--;
            if (space > from) end = next = space;
        }
        viewport_line(view, text + from, end - from, attr);
        if (next < length && (text[next] == L'\n' || text[next] == L' ')) ++next;
        from = next;
    }
}
