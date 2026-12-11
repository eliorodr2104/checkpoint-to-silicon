#include "core/platform.h"
#include "views/chat/layout.h"

#include <curses.h>

#include "views/composer/composer_view.h"

enum { MIN_ROWS = 8, MIN_COLUMNS = 12, GAP_FROM = 16, MENU_ROWS = 8 };

struct layout layout_compute(const struct app *app)
{
    struct layout l = {.fits = LINES >= MIN_ROWS && COLS >= MIN_COLUMNS};
    l.transcript = LINES >= GAP_FROM ? 2 : 1;
    // The box takes up to half the screen and always leaves the header, one transcript row and the status line.
    int most = LINES / 2 - 2 < LINES - l.transcript - 4 ? LINES / 2 - 2 : LINES - l.transcript - 4;
    if (most < 1) most = 1;
    const int wanted = composer_view_rows(app);
    l.composer_rows = wanted < most ? wanted : most;
    l.composer = LINES - 1 - l.composer_rows;
    l.box = l.composer - 1;
    l.status = l.box - 1;
    l.transcript_rows = l.status - l.transcript;
    if (l.transcript_rows < 0) l.transcript_rows = 0;
    return l;
}

struct rect layout_menu(const struct layout *layout, size_t count, int content_width)
{
    // One blank row between the popup and the status line, so the numbers there stay readable.
    int room = layout->status - layout->transcript - 3;
    if (room > MENU_ROWS) room = MENU_ROWS;
    const int rows = room <= 0 ? 0 : count < (size_t)room ? (int)count : room;
    return rows ? popup_sized(layout->status - 1 - rows - 2, 1, rows, content_width) : (struct rect){0};
}
