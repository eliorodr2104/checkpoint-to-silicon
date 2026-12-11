#include "core/platform.h"
#include "views/composer/composer_view.h"

#include <curses.h>

#include "app/app.h"
#include "core/wrap.h"
#include "views/shared/draw.h"

int composer_view_width(void)
{
    return COLS > 6 ? COLS - 5 : 1;
}

int composer_view_rows(const struct app *app)
{
    if (app->confirm) return 1;
    int most = LINES / 2 < LINES - 6 ? LINES / 2 : LINES - 6;
    if (most < 1) most = 1;
    const size_t rows = wrap_rows(app->prompt.data, app->prompt.len, composer_view_width());
    return rows < (size_t)most ? (int)rows : most;
}

// Keeps the cursor row inside the visible rows without moving the window more than needed.
static size_t scroll_to_cursor(struct app *app, size_t total, size_t cursor_row, size_t rows)
{
    size_t top = app->prompt_top;
    if (cursor_row < top) top = cursor_row;
    if (cursor_row >= top + rows) top = cursor_row + 1 - rows;
    if (top + rows > total) top = total > rows ? total - rows : 0;
    return app->prompt_top = top;
}

void composer_view_draw(struct app *app)
{
    curs_set(!app->confirm && !app->picker);
    if (app->confirm) {
        draw_label(LINES - 2, 1, COLS >= 35 ? L"Allow this action? [y] Yes  [n] No" : L"Allow? y/n");
        return;
    }
    const wchar_t *text = app->prompt.data;
    const size_t length = app->prompt.len, rows = (size_t)composer_view_rows(app);
    const int width = composer_view_width(), first_row = LINES - 1 - (int)rows;
    size_t cursor_row;
    int cursor_column;
    wrap_locate(text, length, width, app->cursor, &cursor_row, &cursor_column);
    const size_t total = wrap_rows(text, length, width);
    const size_t top = scroll_to_cursor(app, total, cursor_row, rows);
    draw_label(first_row, 1, L"›");
    if (!length && !app->picker) {
        attron(A_DIM);
        draw_label(first_row, 3, L"Write a message…  / for commands");
        attroff(A_DIM);
    }
    size_t from, end;
    wrap_bounds(text, length, width, top, &from, &end);
    for (size_t i = 0; i < rows && from <= length; i++) {
        if (app->prompt_selected) attron(A_REVERSE);
        draw_text(first_row + (int)i, 3, text + from, end - from, width);
        if (app->prompt_selected) attroff(A_REVERSE);
        from = end < length && text[end] == L'\n' ? end + 1 : end;
        end = wrap_line_end(text, length, from, width);
    }
    attron(A_DIM);
    if (top) draw_label(first_row, COLS - 2, L"↑");
    if (top + rows < total) draw_label(LINES - 2, COLS - 2, L"↓");
    attroff(A_DIM);
    (void)move(first_row + (int)(cursor_row - top), 3 + cursor_column);
}
