#include "core/platform.h"
#include "views/composer/composer_view.h"

#include <curses.h>

#include "app/app.h"
#include "core/wrap.h"
#include "views/chat/layout.h"
#include "views/shared/draw.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"

// The box spans columns 1 .. COLS-2. Inside: a space, the prompt glyph, a space, the text, a space for the
// scroll arrows, a space.
enum { TEXT_X = 5 };

int composer_view_width(void)
{
    return COLS > 10 ? COLS - TEXT_X - 4 : 1;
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

#define COUNT(hints) (sizeof(hints) / sizeof(*hints))

// Keys worth showing only in the state that needs them. At rest the box shows none: the placeholder names the
// two ways in, / and Ctrl-P.
static size_t box_hints(const struct app *app, const struct hint **hints)
{
    static const struct hint confirm[] = {{L"y", L"allow"}, {L"n", L"decline"}, {L"Esc", L"stop"}, {L"Ctrl-O", L"output"}};
    static const struct hint selected[] = {{L"type", L"replaces"}, {L"Esc", L"cancel"}};
    static const struct hint busy[] = {{L"Esc", L"stop"}, {L"Ctrl-T", L"reasoning"}};
    if (app->help || app->panel || app->status_open || app->palette) return 0;
    if (app->confirm) return *hints = confirm, COUNT(confirm);
    if (app->prompt_selected) return *hints = selected, COUNT(selected);
    if (app->busy && !app->applying) return *hints = busy, COUNT(busy);
    return 0;
}

static void draw_box(const struct app *app, const struct layout *layout)
{
    const int top = layout->box, bottom = LINES - 1, right = COLS - 2;
    attron(theme[ROLE_BORDER]);
    draw_text(top, 1, glyphs.top_left, 1, 1);
    draw_text(bottom, 1, glyphs.bottom_left, 1, 1);
    for (int x = 2; x < right; x++) {
        draw_text(top, x, glyphs.horizontal, 1, 1);
        draw_text(bottom, x, glyphs.horizontal, 1, 1);
    }
    draw_text(top, right, glyphs.top_right, 1, 1);
    draw_text(bottom, right, glyphs.bottom_right, 1, 1);
    for (int y = top + 1; y < bottom; y++) {
        draw_text(y, 1, glyphs.vertical, 1, 1);
        draw_text(y, right, glyphs.vertical, 1, 1);
    }
    attroff(theme[ROLE_BORDER]);
    const struct hint *hints = NULL;
    size_t count = box_hints(app, &hints);
    while (count && hints_width(hints, count) > right - 6) count--;
    if (!count) return;
    const int width = hints_width(hints, count), x = right - 2 - width;
    draw_text(bottom, x - 1, L" ", 1, 1);
    (void)draw_hints(bottom, x, hints, count, width);
    draw_text(bottom, x + width, L" ", 1, 1);
}

// "? Allow write?" in the prompt's place. Its keys are in the bottom border.
static void draw_question(struct app *app, int row)
{
    const struct tool_call *call = app_running_tool(app);
    const bool named = call && call->name.len && wcscmp(call->name.data, L"action");
    wchar_t question[96];
    swprintf(question, 96, named ? L"Allow %ls?" : L"Allow this action?", named ? call->name.data : L"");
    if (COLS < 35) swprintf(question, 96, L"Allow?");
    (void)draw_styled(row, 3, glyphs.waiting, theme[ROLE_WARNING], 1);
    (void)draw_styled(row, TEXT_X, question, theme[ROLE_STRONG], composer_view_width());
}

void composer_view_draw(struct app *app, const struct layout *layout)
{
    draw_box(app, layout);
    if (app->confirm) {
        draw_question(app, layout->composer);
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
    (void)draw_styled(first_row, 3, glyphs.prompt, theme[ROLE_ACCENT], 1);
    if (!length && !app->picker) {
        const wchar_t *placeholder = width < 44 ? L"Write a message…" : terminal_cmd_keys()
            ? L"Write a message…   / commands · Cmd-P palette" : L"Write a message…   / commands · Ctrl-P palette";
        (void)draw_styled(first_row, TEXT_X, placeholder, theme[ROLE_MUTED], width);
    }
    const int style = app->prompt_selected ? theme[ROLE_SELECTED] | A_REVERSE : A_NORMAL;
    size_t from, end;
    wrap_bounds(text, length, width, top, &from, &end);
    attron(style);
    for (size_t i = 0; i < rows && from <= length; i++) {
        draw_text(first_row + (int)i, TEXT_X, text + from, end - from, width);
        from = end < length && text[end] == L'\n' ? end + 1 : end;
        end = wrap_line_end(text, length, from, width);
    }
    attroff(style);
    attron(theme[ROLE_MUTED]);
    if (top) draw_label(first_row, COLS - 4, L"↑");
    if (top + rows < total) draw_label(first_row + (int)rows - 1, COLS - 4, L"↓");
    attroff(theme[ROLE_MUTED]);
    (void)move(first_row + (int)(cursor_row - top), TEXT_X + cursor_column);
}
