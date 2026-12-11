#include "core/platform.h"
#include "views/composer/composer_view.h"

#include <curses.h>

#include "app/app.h"
#include "core/wrap.h"
#include "views/chat/layout.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

int composer_view_width(void)
{
    return COLS > 6 ? COLS - 5 : 1;
}

int composer_view_rows(const struct app *app)
{
    if (app->confirm) return 1;
    return (int)wrap_rows(app->prompt.data, app->prompt.len, composer_view_width());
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

// "? Allow write_file?" in the composer's place. The keys are in the footer, or here when it is hidden.
static void draw_question(struct app *app, int row, bool keys)
{
    const struct tool_call *call = app_running_tool(app);
    const bool named = call && call->name.len && wcscmp(call->name.data, L"action");
    wchar_t question[96];
    swprintf(question, 96, named ? L"Allow %ls?" : L"Allow this action?", named ? call->name.data : L"");
    if (COLS < 35) swprintf(question, 96, L"Allow?");
    int x = 1 + draw_styled(row, 1, glyphs.waiting, theme[ROLE_WARNING], 1) + 1;
    x += draw_styled(row, x, question, theme[ROLE_STRONG], COLS - 1 - x) + 2;
    static const struct hint answers[] = {{L"y", L"allow"}, {L"n", L"decline"}};
    if (keys) (void)draw_hints(row, x, answers, 2, COLS - 1 - x);
}

void composer_view_draw(struct app *app, const struct layout *layout)
{
    attron(theme[ROLE_BORDER]);
    for (int x = 1; x < COLS - 1; x++) draw_text(layout->rule, x, glyphs.horizontal, 1, 1);
    attroff(theme[ROLE_BORDER]);
    if (app->confirm) {
        draw_question(app, layout->composer, layout->footer < 0);
        return;
    }
    const wchar_t *text = app->prompt.data;
    const size_t length = app->prompt.len, rows = (size_t)layout->composer_rows;
    const int width = composer_view_width(), first_row = layout->composer;
    size_t cursor_row;
    int cursor_column;
    wrap_locate(text, length, width, app->cursor, &cursor_row, &cursor_column);
    const size_t total = wrap_rows(text, length, width);
    const size_t top = scroll_to_cursor(app, total, cursor_row, rows);
    (void)draw_styled(first_row, 1, glyphs.prompt, theme[ROLE_ACCENT], 1);
    if (!length && !app->picker) (void)draw_styled(first_row, 3, L"Write a message…  / for commands", theme[ROLE_MUTED], width);
    const int style = app->prompt_selected ? theme[ROLE_SELECTED] | A_REVERSE : A_NORMAL;
    size_t from, end;
    wrap_bounds(text, length, width, top, &from, &end);
    attron(style);
    for (size_t i = 0; i < rows && from <= length; i++) {
        draw_text(first_row + (int)i, 3, text + from, end - from, width);
        from = end < length && text[end] == L'\n' ? end + 1 : end;
        end = wrap_line_end(text, length, from, width);
    }
    attroff(style);
    attron(theme[ROLE_MUTED]);
    if (top) draw_label(first_row, COLS - 2, L"↑");
    if (top + rows < total) draw_label(first_row + (int)rows - 1, COLS - 2, L"↓");
    attroff(theme[ROLE_MUTED]);
    (void)move(first_row + (int)(cursor_row - top), 3 + cursor_column);
}
