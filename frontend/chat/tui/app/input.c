#include "core/platform.h"
#include "app/input.h"

#include <curses.h>
#include <stdlib.h>
#include <wctype.h>

#include "app/app.h"
#include "app/session.h"
#include "views/chat/chat_view.h"
#include "views/composer/prompt_editor.h"
#include "views/overlays/help_view.h"
#include "views/overlays/palette.h"
#include "views/overlays/settings_sheet.h"
#include "views/overlays/status_view.h"
#include "views/shared/terminal.h"

// Ctrl-C stops the running reply and stays in the chat. Pressed again while the backend is still stopping, it
// cancels hard. With nothing running it cuts the draft, which Ctrl-Y puts back, and exits when there is none.
static void interrupt(struct app *app)
{
    if (app->applying) return;
    if (app->stop != STOP_NONE) session_cancel(app);
    else if (app->busy || app->confirm) session_stop_turn(app);
    else if (app->prompt.len) {
        const struct wide draft = app->prompt;
        app->prompt = app->killed;
        app->killed = draft;
        app_clear_prompt(app);
    } else app->quit = true;
}

void app_handle_key(struct app *app, wint_t key, bool special)
{
    app->redraw = true;
    if (special && key == KEY_RESIZE) return;
    if (!special && key == 4 && !app->prompt.len) { app->quit = true; return; }  // Ctrl-D: exit, or delete a character
    if (!special && key == 12) { clearok(stdscr, TRUE); return; }              // Ctrl-L: repaint
    if (!special && key == 3) { interrupt(app); return; }   // Ctrl-C
    if (app->panel) { settings_sheet_handle_key(app, key, special); return; }
    if (app->palette) { palette_handle_key(app, key, special); return; }
    if (app->help) { help_view_handle_key(app, key, special); return; }
    if (app->status_open) { status_view_handle_key(app, key, special); return; }
    chat_view_handle_key(app, key, special);
}

// A key read ahead and not used yet: Escape followed by a named key is two keys.
static struct { wint_t key; bool special, held; } ahead;

// Reads one key. Escape followed at once by a character is Alt with that character, and Escape followed by a
// named key is both keys. A lone Escape stays Escape: curses has already waited for the rest of a sequence
// before it reports it.
static bool read_key(wint_t *key, bool *special)
{
    if (ahead.held) {
        *key = ahead.key;
        *special = ahead.special;
        ahead.held = false;
        return true;
    }
    int code = get_wch(key);
    if (code == ERR) return false;
    *special = code == KEY_CODE_YES;
    if (*special || *key != 27) return true;
    wint_t next;
    code = get_wch(&next);
    if (code == OK && next == '[') {
        // A sequence curses does not know: a kitty key report "CSI params u", a cursor key in its CSI form
        // ("CSI A", "CSI 1;5D", "CSI 5~"), or a terminal reply.
        char params[32];
        size_t n = 0;
        while ((code = get_wch(&next)) == OK && n < sizeof(params) - 1 &&
               ((next >= '0' && next <= '9') || next == ';' || next == ':' || next == '?')) params[n++] = (char)next;
        params[n] = 0;
        if (code == ERR && !n) { *key = '[' | KEY_META; return true; }  // Alt-[
        if (code == KEY_CODE_YES) { ahead.key = next; ahead.special = ahead.held = true; }
        if (code == OK && next < 128 && terminal_csi_key(params, (char)next, key, special)) return true;
        return read_key(key, special);  // anything else is dropped
    }
    if (code == OK) *key = next | KEY_META;
    else if (code == KEY_CODE_YES) {
        ahead.key = next;
        ahead.special = ahead.held = true;
    }
    return true;
}

enum { PASTE_GAP_MS = 200 };

// Reads a pasted block up to its end mark: line ends start new lines, tabs become spaces, other controls and escape
// sequences are dropped. It is read whole here, so a question or a popup cannot come up halfway through it. A
// terminal silent for PASTE_GAP_MS has lost the end mark.
static bool read_paste(struct wide *text)
{
    bool ok = true, special, after_return = false;
    timeout(PASTE_GAP_MS);
    for (wint_t key; read_key(&key, &special) && !(special && key == KEY_PASTE_END);) {
        const wchar_t c = (wchar_t)(key & ~(wint_t)(KEY_META | KEY_SUPER));
        const bool line = !special && (c == L'\r' || (c == L'\n' && !after_return));
        after_return = !special && c == L'\r';
        if (special || text->len > MAX_PROMPT) continue;  // too long already: only look for the end
        if (line) ok &= wide_append(text, L"\n", 1);
        else if (c == L'\t') ok &= wide_append(text, L"    ", 4);
        else if (iswprint((wint_t)c) && !(c >= 127 && c <= 159)) ok &= wide_append(text, &c, 1);
    }
    nodelay(stdscr, TRUE);
    return ok;
}

// Pasted text goes into the prompt. A popup takes it as typing, on one line. It never answers a question.
static void paste(struct app *app)
{
    struct wide text = {0};
    app->redraw = true;
    if (!read_paste(&text)) app->status = L"Out of memory";
    else if (app->panel || app->palette || app->help || app->status_open || app->picker) {
        for (size_t i = 0; i < text.len; i++) if (text.data[i] != L'\n') app_handle_key(app, (wint_t)text.data[i], false);
    } else if (!app->confirm && text.len) prompt_editor_paste(app, text.data, text.len);
    free(text.data);
}

unsigned app_read_keys(struct app *app, unsigned limit)
{
    wint_t key;
    bool special;
    unsigned handled = 0;
    while (handled < limit && !app->quit && !app->discard_input && read_key(&key, &special)) {
        if (special && key == KEY_PASTE) paste(app);
        else app_handle_key(app, key, special);
        handled++;
    }
    return handled;
}
