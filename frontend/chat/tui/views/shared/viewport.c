#include "core/platform.h"
#include "views/shared/viewport.h"

#include <curses.h>

#include "core/wrap.h"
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
    for (size_t from = 0; from < length;) {
        size_t end = wrap_line_end(text, length, from, view->width);
        viewport_line(view, text + from, end - from, attr);
        if (end < length && text[end] == L'\n') ++end;
        from = end;
    }
}
