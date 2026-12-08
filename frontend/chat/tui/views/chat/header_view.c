#include "core/platform.h"
#include "views/chat/header_view.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "views/shared/draw.h"

void header_view_draw(const struct app *app)
{
    attron(A_BOLD);
    draw_label(0, 1, L"C2Si");
    attroff(A_BOLD);
    attron(A_DIM);
    const wchar_t *detail = app->status;
    if (!wcscmp(detail, L"Ready")) {
        detail = app->label.data ? wcschr(app->label.data, L'·') : NULL;
        if (detail) {
            detail++;
            if (*detail == L' ') detail++;
        }
    } else if (!wcscmp(detail, L"Thinking…") || !wcscmp(detail, L"Responding")) detail = NULL;
    const int detail_col = detail && COLS >= 45 ? COLS - 1 - (int)wcslen(detail) : COLS;
    draw_text(0, 8, app->workspace_label.data, app->workspace_label.len, detail_col - 10);
    if (detail && detail_col > 8) draw_label(0, detail_col, detail);
    attroff(A_DIM);
}
