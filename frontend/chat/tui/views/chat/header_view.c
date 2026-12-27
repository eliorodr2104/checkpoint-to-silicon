#include "core/platform.h"
#include "views/chat/header_view.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

void header_view_draw(const struct app *app)
{
    const int path = 1 + draw_styled(0, 1, L"C2Si", theme[ROLE_STRONG], COLS - 2) + 2;
    const struct wide *folder = &app->workspace_short;
    attron(theme[ROLE_MUTED]);
    draw_text_tail(0, path, folder->data, folder->len, COLS - 1 - path);
    attroff(theme[ROLE_MUTED]);
    // The session's mode, the last part of READY ("Model · file tools"), only where it fits beside the whole path.
    const wchar_t *mode = app->label.data ? wcsrchr(app->label.data, L'·') : NULL;
    if (!mode) return;
    if (*++mode == L' ') mode++;
    const int x = path + text_cells(folder->data);
    if (x + text_cells(glyphs.separator) + text_cells(mode) > COLS - 1) return;
    const int sep = draw_styled(0, x, glyphs.separator, theme[ROLE_BORDER], 3);
    (void)draw_styled(0, x + sep, mode, theme[ROLE_MUTED], COLS - 1 - x - sep);
}
