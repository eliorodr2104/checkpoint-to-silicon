#include "core/platform.h"
#include "views/chat/layout.h"

#include <curses.h>

#include "views/composer/composer_view.h"

enum { MIN_ROWS = 8, MIN_COLUMNS = 12, GAP_FROM = 16, FOOTER_FROM = 12, MENU_WIDTH = 76 };

struct layout layout_compute(const struct app *app)
{
    struct layout l = {.fits = LINES >= MIN_ROWS && COLS >= MIN_COLUMNS, .footer = LINES >= FOOTER_FROM ? LINES - 1 : -1};
    l.transcript = LINES >= GAP_FROM ? 2 : 1;
    const int bottom = l.footer >= 0 ? l.footer : LINES;  // first row below the composer
    // The composer takes up to half the screen and always leaves the header, one transcript row, the status
    // line and the rule.
    int most = LINES / 2 < bottom - l.transcript - 3 ? LINES / 2 : bottom - l.transcript - 3;
    if (most < 1) most = 1;
    const int wanted = composer_view_rows(app);
    l.composer_rows = wanted < most ? wanted : most;
    l.composer = bottom - l.composer_rows;
    l.rule = l.composer - 1;
    l.status = l.rule - 1;
    l.transcript_rows = l.status - l.transcript;
    if (l.transcript_rows < 0) l.transcript_rows = 0;
    return l;
}

struct rect layout_menu(const struct layout *layout, size_t count)
{
    const int room = layout->status - layout->transcript - 2;
    const int rows = room <= 0 ? 0 : count < (size_t)room ? (int)count : room;
    const int width = COLS - 2 < MENU_WIDTH ? COLS - 2 : MENU_WIDTH;
    return rows ? (struct rect){layout->status - rows - 2, 1, rows + 2, width} : (struct rect){0};
}
