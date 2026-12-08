#include "core/platform.h"
#include "views/composer/composer_view.h"

#include <curses.h>

#include "app/app.h"
#include "core/text.h"
#include "views/shared/draw.h"

void composer_view_draw(struct app *app)
{
    curs_set(!app->confirm && !app->picker);
    if (app->confirm) {
        draw_label(LINES - 2, 1, COLS >= 35 ? L"Allow this action? [y] Yes  [n] No" : L"Allow? y/n");
        return;
    }
    draw_label(LINES - 2, 1, L"›");
    int room = COLS - 5, cells = 0;
    size_t first = app->cursor;
    while (first && cells + character_width(app->prompt.data[first - 1]) < room) {
        cells += character_width(app->prompt.data[first - 1]);
        --first;
    }
    if (app->prompt.len) draw_text(LINES - 2, 3, app->prompt.data + first, app->prompt.len - first, room);
    else if (!app->picker) {
        attron(A_DIM);
        draw_label(LINES - 2, 3, L"Write a message…  / for commands");
        attroff(A_DIM);
    }
    (void)move(LINES - 2, 3 + cells);
}
