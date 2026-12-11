#include "core/platform.h"
#include "views/overlays/help_view.h"

#include <curses.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/popup.h"
#include "views/shared/theme.h"
#include "views/shared/viewport.h"

// The key table. A row without keys is a group heading.
static const struct { const wchar_t *keys, *text; } rows[] = {
    {NULL, L"Chat"},
    {L"Enter", L"Send the prompt."},
    {L"Ctrl-J, Alt-Enter, \\ Enter", L"New line. The prompt grows up to half the screen, then scrolls."},
    {L"Up / Down", L"On the first or last row: the prompts you sent. Down past the newest brings back the draft."},
    {L"Esc, Ctrl-C", L"Stop the reply and stay in the chat. What was printed is kept; \"Continue\" resumes it. Ctrl-C again while it stops cancels hard and opens a new session."},
    {L"Ctrl-T, /think", L"Show or hide the model's reasoning."},
    {L"Ctrl-O, /tools", L"Show or hide the output of tool calls."},
    {L"/copy", L"Put the last answer on the clipboard."},
    {L"/reset, /quit", L"Start a new conversation. Exit (also Ctrl-D on an empty prompt, Ctrl-C at rest)."},
    {NULL, L"Editing"},
    {L"Ctrl-S, Alt-A", L"Select the whole prompt: the next key replaces it, Esc or an arrow cancels."},
    {L"Ctrl-A / Ctrl-E", L"Start / end of the line."},
    {L"Alt-B / Alt-F", L"Word left / right (also Alt or Ctrl with the arrows)."},
    {L"Ctrl-U / Ctrl-K", L"Cut to the start / end of the line."},
    {L"Ctrl-W / Alt-D", L"Cut the word before / after the cursor."},
    {L"Ctrl-Y", L"Paste what was cut."},
    {NULL, L"Navigation"},
    {L"/", L"Commands. ↑↓ choose, Tab completes, Enter runs, Esc closes."},
    {L"Tab, F2", L"Choose a model. A click on the model at the top right does the same."},
    {L"F3, /settings", L"Effort, memory, context and output. Tab moves to /experiments and /interface. Model settings chosen during a reply are queued; interface settings apply at once."},
    {L"F4, /status", L"Memory, CPU, GPU, speed and context in detail."},
    {L"PgUp / PgDn", L"Scroll the chat, or this help."},
    {L"F1, /help", L"This help. Esc closes any popup."},
    {NULL, L"Workspace tools"},
    {L"y / n", L"A tool asks before it changes a file: review the preview under the call, then allow or decline."},
};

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
        if (!columns) viewport_line(view, rows[i].keys, wcslen(rows[i].keys), theme[ROLE_ACCENT]);
        view->x = x + (columns ? KEYS_WIDTH : 2);
        view->width = width - (columns ? KEYS_WIDTH : 2);
        viewport_wrap(view, rows[i].text, wcslen(rows[i].text), theme[ROLE_TEXT]);
        view->x = x;
        view->width = width;
        if (columns && view->paint && first >= view->start && first - view->start < (size_t)view->rows)
            (void)draw_styled(view->row + (int)(first - view->start), x, rows[i].keys, theme[ROLE_ACCENT], KEYS_WIDTH - 2);
    }
    viewport_line(view, NULL, 0, A_NORMAL);
    viewport_line(view, L"Project folder", wcslen(L"Project folder"), theme[ROLE_STRONG]);
    viewport_wrap(view, app->workspace_label.data, app->workspace_label.len, theme[ROLE_MUTED]);
}

static struct rect help_rect(void)
{
    return popup_centered(LINES - 2, 92);
}

void help_view_draw(struct app *app)
{
    const struct rect r = help_rect();
    static const struct hint hints[] = {{L"↑↓", L"scroll"}, {L"Esc", L"close"}};
    popup_frame(r, L"Help", hints, 2);
    const struct rect in = popup_inside(r);
    if (in.height < 1 || in.width < 8) return;
    struct viewport view = {.row = in.y, .rows = in.height, .width = in.width, .x = in.x};
    help_lines(app, &view);
    const size_t bottom = view.line > (size_t)view.rows ? view.line - (size_t)view.rows : 0;
    if (app->help_top > bottom) app->help_top = bottom;
    view.line = 0;
    view.start = app->help_top;
    view.paint = true;
    help_lines(app, &view);
}

void help_view_handle_key(struct app *app, wint_t key, bool special)
{
    const size_t page = help_rect().height > 3 ? (size_t)(help_rect().height - 3) : 1;
    if ((special && key == KEY_F(1)) || (!special && key == 27)) {
        app->help = false;
        if (app->confirm) app->discard_input = true;
    } else if (special && (key == KEY_UP || key == KEY_PPAGE)) {
        const size_t step = key == KEY_UP ? 1 : page;
        app->help_top = app->help_top > step ? app->help_top - step : 0;
    } else if (special && (key == KEY_DOWN || key == KEY_NPAGE)) {
        app->help_top += key == KEY_DOWN ? 1 : page;
    }
}
