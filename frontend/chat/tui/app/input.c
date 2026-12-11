#include "core/platform.h"
#include "app/input.h"

#include <curses.h>

#include "app/app.h"
#include "app/session.h"
#include "views/chat/chat_view.h"
#include "views/overlays/help_view.h"
#include "views/overlays/palette.h"
#include "views/overlays/settings_sheet.h"
#include "views/overlays/status_view.h"
#include "views/shared/terminal.h"

// Ctrl-C stops the running reply and stays in the chat. Pressed again while the backend is still stopping, it
// cancels hard. With nothing running it exits.
static void interrupt(struct app *app)
{
    if (app->applying) return;
    if (app->stop != STOP_NONE) session_cancel(app);
    else if (app->busy || app->confirm) session_stop_turn(app);
    else app->quit = true;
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

unsigned app_read_keys(struct app *app, unsigned limit)
{
    wint_t key;
    bool special;
    unsigned handled = 0;
    while (handled < limit && !app->quit && !app->discard_input && read_key(&key, &special)) {
        app_handle_key(app, key, special);
        handled++;
    }
    return handled;
}
