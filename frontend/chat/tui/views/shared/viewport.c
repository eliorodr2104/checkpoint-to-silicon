#include "core/platform.h"
#include "views/shared/viewport.h"

#include <curses.h>

#include "core/text.h"
#include "views/shared/draw.h"

void viewport_line(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    if (view->paint && view->line >= view->start && view->line - view->start < (size_t)view->rows) {
        const int row = view->row + (int)(view->line - view->start);
        if (view->edge) {
            attron(A_DIM);
            draw_text(row, view->x - 2, view->edge, 1, 1);
            attroff(A_DIM);
        }
        attron(attr);
        draw_text(row, view->x, text, length, view->width);
        attroff(attr);
    }
    view->line++;
}

void viewport_wrap(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    size_t from = 0;
    while (from < length) {
        size_t end = from;
        int width = 0;
        while (end < length && text[end] != L'\n') {
            int cells = character_width(text[end]);
            if (width + cells > view->width) break;
            width += cells;
            end++;
        }
        viewport_line(view, text + from, end - from, attr);
        if (end < length && text[end] == L'\n') ++end;
        if (end == from) ++end;
        from = end;
    }
}
