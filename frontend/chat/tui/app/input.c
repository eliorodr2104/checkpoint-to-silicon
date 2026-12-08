#include "core/platform.h"
#include "app/input.h"

#include <curses.h>

#include "app/app.h"
#include "app/session.h"
#include "views/chat/chat_view.h"
#include "views/overlays/help_view.h"
#include "views/overlays/settings_sheet.h"

void app_handle_key(struct app *app, wint_t key, bool special)
{
    app->redraw = true;
    if (special && key == KEY_RESIZE) return;
    if (!special && key == 4) { app->quit = true; return; }  // Ctrl-D
    if (!special && key == 3) {                              // Ctrl-C
        if (app->applying) return;
        if (!app->picker && (app->busy || app->confirm))
            session_select_model(app, app->active, L"Request cancelled. Opened a new session.");
        else app->quit = true;
        return;
    }
    if (app->panel) { settings_sheet_handle_key(app, key, special); return; }
    if (app->help) { help_view_handle_key(app, key, special); return; }
    chat_view_handle_key(app, key, special);
}
