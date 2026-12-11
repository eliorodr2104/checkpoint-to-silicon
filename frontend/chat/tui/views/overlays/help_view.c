#include "core/platform.h"
#include "views/overlays/help_view.h"

#include <curses.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/viewport.h"

static void help_lines(const struct app *app, struct viewport *view)
{
    static const struct { const wchar_t *heading, *text; } sections[] = {
        {L"Navigation", L"Tab, F2 or a click on the model opens its picker beside the prompt.\n"
            L"F3 or /settings opens effort, memory, context and output settings.\n"
            L"/experiments opens the decoder's optional features and KV storage. /interface opens theme, reasoning view and mouse. Tab switches between the sheets.\n"
            L"Settings of the model can be changed during a reply: they are queued and sent when it ends. Interface settings apply at once.\n"
            L"Type / for commands. Arrows select, Tab completes, Enter runs, Esc closes.\n"
            L"Up / Down selects a model. Enter opens it. Esc goes back.\n"
            L"PgUp / PgDn scrolls chat, a tool preview, or this help."},
        {L"Chat", L"Enter sends your prompt. Ctrl-J, or Enter after a backslash, starts a new line. The prompt grows up to half the screen, then scrolls.\n"
            L"Up on the first row and Down on the last one recall the prompts you sent. /copy puts the last answer on the clipboard.\n"
            L"Ctrl-T or /think shows or hides model reasoning for all turns in this session.\n"
            L"Esc or Ctrl-C stops the reply and stays in the chat. What was printed is kept, and \"Continue\" resumes it. Ctrl-C again while it is stopping cancels hard and opens a new session without the history.\n"
            L"/reset starts a new session. Ctrl-C with no reply running, Ctrl-D or /quit exits. F1 or /help opens this help."},
        {L"Editing", L"Ctrl-A / Ctrl-E: start / end of line. Alt-B / Alt-F or Alt-arrows: word. Ctrl-B / Ctrl-F / Ctrl-P / Ctrl-N: arrows.\n"
            L"Ctrl-U / Ctrl-K: cut to the start / end of the line. Ctrl-W or Alt-Backspace: cut a word. Alt-D: cut the next word. Ctrl-Y: paste what was cut. Ctrl-D: delete a character.\n"
            L"Alt-A selects the whole prompt; the next key replaces it. Alt-Enter starts a new line. Cmd-A needs a terminal binding, see the README."},
        {L"Workspace tools", L"When a tool asks to make a change, review the preview.\n"
            L"Press y to approve that action or n to decline it."},
    };
    for (size_t i = 0; i < sizeof(sections) / sizeof(*sections); i++) {
        viewport_wrap(view, sections[i].heading, wcslen(sections[i].heading), A_BOLD);
        viewport_wrap(view, sections[i].text, wcslen(sections[i].text), A_NORMAL);
        viewport_line(view, NULL, 0, A_NORMAL);
    }
    viewport_line(view, L"Project folder", wcslen(L"Project folder"), A_BOLD);
    viewport_wrap(view, app->workspace_label.data, app->workspace_label.len, A_NORMAL);
}

void help_view_draw(struct app *app)
{
    curs_set(0);
    attron(A_BOLD);
    draw_label(0, 1, L"C2Si  Help");
    attroff(A_BOLD);
    if (LINES < 4 || COLS < 4) return;
    struct viewport view = {.row = 2, .rows = LINES - 3, .width = COLS - 2, .x = 1};
    help_lines(app, &view);
    const size_t bottom = view.line > (size_t)view.rows ? view.line - (size_t)view.rows : 0;
    if (app->help_top > bottom) app->help_top = bottom;
    view.line = 0;
    view.start = app->help_top;
    view.paint = true;
    help_lines(app, &view);
    draw_label(LINES - 1, 1, L"Esc Close  ↑/↓ Scroll");
}

void help_view_handle_key(struct app *app, wint_t key, bool special)
{
    const size_t page = LINES > 4 ? (size_t)(LINES - 4) : 1;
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
