#include "core/platform.h"
#include "views/overlays/help_view.h"

#include <curses.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/popup.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"
#include "views/shared/viewport.h"

// The key table. A row without keys is a group heading.
static const struct { const wchar_t *keys, *text; } rows[] = {
    {NULL, L"Chat"},
    {L"Enter", L"Send the prompt."},
    {L"Ctrl-J, Alt-Enter, \\ Enter", L"New line. The prompt grows up to half the screen, then scrolls."},
    {L"Up / Down", L"On the first or last row: the prompts you sent. Down past the newest brings back the draft."},
    {L"Esc, Ctrl-C", L"Stop the reply and stay in the chat. What was printed is kept; \"Continue\" resumes it. Ctrl-C again while it stops cancels hard and opens a new session."},
    {L"Ctrl-T", L"Show or hide the model's reasoning."},
    {L"Ctrl-O", L"Show or hide the output of tool calls."},
    {L"Ctrl-D", L"Quit, on an empty prompt. Also /exit, and Ctrl-C at rest, which clears a draft first."},
    {NULL, L"Editing"},
    {L"Ctrl-A Ctrl-A, Alt-A", L"Select the whole prompt: the next key replaces it, Esc or an arrow cancels, Ctrl-Y brings it back. The first Ctrl-A goes to the start of the line."},
    {L"Ctrl-A / Ctrl-E", L"Start / end of the line (also Home / End)."},
    {L"Alt-B / Alt-F", L"Word left / right (also Alt or Ctrl with the arrows)."},
    {L"Ctrl-U / Ctrl-K", L"Cut to the start / end of the line."},
    {L"Ctrl-W / Alt-D", L"Cut the word before / after the cursor."},
    {L"Ctrl-Y", L"Paste what was cut."},
    {NULL, L"Navigation"},
    {L"Ctrl-P", L"Palette: every command and key, found by typing part of its name."},
    {L"/", L"Commands. Up/Down choose, Tab completes, Enter runs, Esc closes."},
    {L"Tab, /model", L"Switch model."},
    {L"Ctrl-S, /settings", L"Effort, memory, context and output. Tab moves to the experiments and the interface. Model settings chosen during a reply are queued; interface settings apply at once."},
    {L"/status", L"Memory, CPU, GPU, speed and context in detail."},
    {L"PgUp / PgDn, wheel", L"Scroll the chat. On an empty prompt Home goes to the top and End to the latest message."},
    {L"Ctrl-G, /help", L"This help. Esc closes any popup."},
    {NULL, L"File tools"},
    {L"y / n", L"A tool asks before it changes a file: review the diff under the call, then allow or decline."},
};

// Where the terminal reports Cmd (kitty keyboard protocol), its keys come first. Elsewhere they are not shown.
static const wchar_t *keys_of(size_t i)
{
    if (terminal_cmd_keys() && !wcscmp(rows[i].keys, L"Ctrl-P")) return L"Cmd-P, Ctrl-P";
    if (terminal_cmd_keys() && !wcscmp(rows[i].keys, L"Ctrl-A Ctrl-A, Alt-A")) return L"Cmd-A, Ctrl-A Ctrl-A";
    return rows[i].keys;
}

enum { KEYS_WIDTH = 24 };

static void help_lines(const struct app *app, struct viewport *view)
{
    const int x = view->x, width = view->width;
    const bool columns = width >= 56;  // narrow: keys on their own row
    for (size_t i = 0; i < sizeof(rows) / sizeof(*rows); i++) {
        if (!rows[i].keys) {
            if (i) viewport_line(view, NULL, 0, A_NORMAL);
            viewport_line(view, rows[i].text, wcslen(rows[i].text), theme[ROLE_STRONG]);
            continue;
        }
        const size_t first = view->line;
        if (!columns) viewport_line(view, keys_of(i), wcslen(keys_of(i)), theme[ROLE_ACCENT]);
        view->x = x + (columns ? KEYS_WIDTH : 2);
        view->width = width - (columns ? KEYS_WIDTH : 2);
        viewport_wrap(view, rows[i].text, wcslen(rows[i].text), theme[ROLE_TEXT]);
        view->x = x;
        view->width = width;
        if (columns && view->paint && first >= view->start && first - view->start < (size_t)view->rows)
            (void)draw_styled(view->row + (int)(first - view->start), x, keys_of(i), theme[ROLE_ACCENT], KEYS_WIDTH - 2);
    }
    viewport_line(view, NULL, 0, A_NORMAL);
    viewport_line(view, L"Project folder", wcslen(L"Project folder"), theme[ROLE_STRONG]);
    viewport_wrap(view, app->workspace_label.data, app->workspace_label.len, theme[ROLE_MUTED]);
}

// Inner width: the widest popup, or the screen.
static int help_width(void)
{
    return (COLS - 2 < POPUP_MAX_WIDTH ? COLS - 2 : POPUP_MAX_WIDTH) - 2 * POPUP_PAD;
}

static size_t help_rows(const struct app *app)
{
    struct viewport view = {.width = help_width()};
    help_lines(app, &view);
    return view.line;
}

static struct rect help_rect(const struct app *app)
{
    return popup_centered((int)help_rows(app), help_width());
}

void help_view_draw(struct app *app)
{
    const struct rect r = help_rect(app);
    static const struct hint hints[] = {{L"↑↓", L"scroll"}, {L"Esc", L"close"}};
    popup_frame(r, L"Help", hints, 2);
    const struct rect in = popup_inside(r);
    if (in.height < 1 || in.width < 8) return;
    const size_t total = help_rows(app), bottom = total > (size_t)in.height ? total - (size_t)in.height : 0;
    if (app->help_top > bottom) app->help_top = bottom;
    struct viewport view = {.row = in.y, .rows = in.height, .width = in.width, .x = in.x, .start = app->help_top, .paint = true};
    help_lines(app, &view);
    popup_scrollbar(r, app->help_top, (size_t)in.height, total);
}

void help_view_handle_key(struct app *app, wint_t key, bool special)
{
    const int height = help_rect(app).height;
    const size_t page = height > 3 ? (size_t)(height - 3) : 1;
    MEVENT event;
    const int wheel = special && key == KEY_MOUSE ? terminal_mouse(&event) : 0;
    if (!special && (key == 7 || key == 27)) {  // Ctrl-G, Esc
        app->help = false;
        if (app->confirm) app->discard_input = true;
    } else if (wheel < 0 || (special && (key == KEY_UP || key == KEY_PPAGE))) {
        const size_t step = wheel ? WHEEL_LINES : key == KEY_UP ? 1 : page;
        app->help_top = app->help_top > step ? app->help_top - step : 0;
    } else if (wheel > 0 || (special && (key == KEY_DOWN || key == KEY_NPAGE))) {
        app->help_top += wheel ? WHEEL_LINES : key == KEY_DOWN ? 1 : page;
    }
}
