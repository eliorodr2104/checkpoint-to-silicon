#include "core/platform.h"
#include "app/input.h"

#include <curses.h>

#include "app/app.h"
#include "app/session.h"
#include "views/chat/chat_view.h"
#include "views/overlays/help_view.h"
#include "views/overlays/settings_sheet.h"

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
    if (!special && key == 4) { app->quit = true; return; }  // Ctrl-D
    if (!special && key == 3) { interrupt(app); return; }   // Ctrl-C
    if (app->panel) { settings_sheet_handle_key(app, key, special); return; }
    if (app->help) { help_view_handle_key(app, key, special); return; }
    chat_view_handle_key(app, key, special);
}
