#include "core/platform.h"
#include "views/chat/chat_view.h"

#include <curses.h>

#include "app/actions.h"
#include "app/app.h"
#include "app/session.h"
#include "views/chat/footer_view.h"
#include "views/chat/header_view.h"
#include "views/chat/layout.h"
#include "views/chat/status_line.h"
#include "views/composer/command_menu.h"
#include "views/composer/composer_view.h"
#include "views/composer/prompt_editor.h"
#include "views/overlays/model_picker.h"
#include "views/shared/draw.h"
#include "views/shared/menu_list.h"
#include "views/transcript/transcript_view.h"

// The list shown above the status line now, if any: the model picker or the command suggestions.
static struct rect menu_rect(const struct app *app, const struct layout *layout, size_t suggestions)
{
    return layout_menu(layout, app->picker ? app->model_count : suggestions);
}

bool chat_view_draw(struct app *app)
{
    const struct layout layout = layout_compute(app);
    if (!layout.fits) {
        draw_label(0, 0, L"Resize terminal");
        return false;
    }
    size_t matches[COMMAND_COUNT];
    const size_t count = command_menu_matches(app, matches);
    header_view_draw(app);
    transcript_view_draw(app, layout.transcript, layout.transcript_rows, COLS - 2);
    const struct rect menu = menu_rect(app, &layout, count);
    if (menu.height && app->picker) model_picker_draw(app, menu);
    else if (menu.height) command_menu_draw(app, menu, matches, count);
    status_line_draw(app, layout.status);
    app->settings_hit_start = app->settings_hit_end = -1;
    // A popup brings its own keys, so the footer is left empty under it.
    if (layout.footer >= 0 && !app->help && !app->panel && !app->status_open) footer_view_draw(app, layout.footer);
    composer_view_draw(app, &layout);
    return !app->confirm && !app->picker;
}

// Mouse click on the model chip, the settings hint or a menu row. Returns true if a menu row was chosen, with
// *enter set.
static bool chat_view_click(struct app *app, size_t suggestions, bool *enter)
{
    MEVENT click;
    const struct layout layout = layout_compute(app);
    if (getmouse(&click) == ERR || !(click.bstate & BUTTON1_CLICKED) || app->confirm || !layout.fits) return false;
    if (header_view_click(app, click.y, click.x) || footer_view_click(app, click.y, click.x)) return false;
    const struct rect menu = menu_rect(app, &layout, suggestions);
    size_t *choice = app->picker ? &app->selected : &app->suggestion;
    if (!menu.height || !menu_list_hit(popup_inside(menu), app->picker ? app->model_count : suggestions, *choice, click.y, choice))
        return false;
    *enter = true;
    return true;
}

// PgUp and PgDn scroll the transcript; reaching the end follows new text again.
static void scroll_page(struct app *app, bool up)
{
    const size_t page = app->history_rows > 1 ? app->history_rows - 1 : 1;
    if (up) {
        app->top = app->top > page ? app->top - page : 0;
        app->follow = false;
    } else {
        app->top += page;
        app->follow = app->top >= app->shown;
    }
}

void chat_view_handle_key(struct app *app, wint_t key, bool special)
{
    if (special && key == KEY_F(3) && !app->confirm) { app_open_settings(app, -1); return; }
    if (special && key == KEY_F(1)) { app_open_help(app); return; }
    if (special && key == KEY_F(4)) { app->status_open = true; return; }
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    size_t matches[COMMAND_COUNT];
    const size_t n = command_menu_matches(app, matches);
    if (special && key == KEY_MOUSE && !chat_view_click(app, n, &enter)) return;
    if (app->picker) { model_picker_handle_key(app, key, special, enter); return; }
    if (!special && key == 20) { app_toggle_reasoning(app); return; }  // Ctrl-T
    if (!special && key == 15) { app->show_tools = !app->show_tools; return; }  // Ctrl-O
    if (special && (key == KEY_PPAGE || key == KEY_NPAGE)) { scroll_page(app, key == KEY_PPAGE); return; }
    // Esc first ends a selection, then closes the command menu, then stops the running reply
    if (!special && key == 27 && app->prompt_selected) { app->prompt_selected = false; return; }
    if (!special && key == 27 && !n && (app->busy || app->confirm)) {
        session_stop_turn(app);
        return;
    }
    if (app->confirm) {
        if (!special && (key == 'y' || key == 'Y' || key == 'n' || key == 'N'))
            app_answer_confirmation(app, key == 'y' || key == 'Y');
        return;
    }
    if (n && command_menu_handle_key(app, key, special, enter, matches, n)) return;
    if ((special && key == KEY_F(2)) || (!special && key == '\t')) {
        model_picker_open(app);
        return;
    }
    app->suggestion = 0;
    app->dismiss_suggestions = false;
    prompt_editor_handle_key(app, key, special);
}
