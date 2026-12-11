#include "core/platform.h"
#include "views/chat/header_view.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

void header_view_draw(const struct app *app)
{
    const int name = draw_styled(0, 1, L"C2Si", theme[ROLE_STRONG], COLS - 2);
    // The session's mode from READY ("Model · file tools"), muted, after the path when there is room.
    const wchar_t *mode = app->label.data ? wcschr(app->label.data, L'·') : NULL;
    if (mode && *++mode == L' ') mode++;
    const int path = 1 + name + 2, mode_cells = mode ? text_cells(mode) + text_cells(glyphs.separator) : 0;
    const bool show_mode = mode_cells && COLS - 1 - path - mode_cells >= 20;
    const int room = COLS - 1 - path - (show_mode ? mode_cells : 0);
    attron(theme[ROLE_MUTED]);
    draw_text_tail(0, path, app->workspace_short.data, app->workspace_short.len, room);
    attroff(theme[ROLE_MUTED]);
    if (!show_mode) return;
    const int x = path + (text_cells(app->workspace_short.data) < room ? text_cells(app->workspace_short.data) : room);
    const int sep = draw_styled(0, x, glyphs.separator, theme[ROLE_BORDER], 3);
    (void)draw_styled(0, x + sep, mode, theme[ROLE_MUTED], COLS - 1 - x - sep);
}
