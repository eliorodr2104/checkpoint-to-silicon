#include "core/platform.h"
#include "views/chat/chat_view.h"

#include <curses.h>

#include "app/actions.h"
#include "app/app.h"
#include "app/session.h"
#include "views/composer/command_menu.h"
#include "views/composer/composer_view.h"
#include "views/composer/prompt_editor.h"
#include "views/shared/draw.h"
#include "views/chat/header_view.h"
#include "views/overlays/help_view.h"
#include "views/shared/menu_list.h"
#include "views/overlays/model_picker.h"
#include "views/chat/status_bar.h"
#include "views/transcript/transcript_view.h"

// The line above the composer. The composer grows upward from the status bar.
static int divider_row(const struct app *app)
{
    return LINES - 2 - composer_view_rows(app);
}

void chat_view_draw(struct app *app)
{
    if (LINES < 8 || COLS < 12) {
        curs_set(0);
        draw_label(0, 0, L"Resize terminal");
        return;
    }
    const int width = COLS - 2;
    const int model_row = LINES - 1;
    const int divider = divider_row(app);
    size_t matches[COMMAND_COUNT];
    const size_t count = app->picker ? app->model_count : command_menu_matches(app, matches);
    const int rows = menu_rows(count, composer_view_rows(app));
    const int menu_top = divider - rows;
    header_view_draw(app);
    transcript_view_draw(app, 2, menu_top > 2 ? menu_top - 2 : 0, width);
    if (rows) {
        if (app->picker) model_picker_draw(app, menu_top, rows);
        else command_menu_draw(app, menu_top, rows, matches);
    }
    attron(A_DIM);
    (void)mvhline(divider, 1, ACS_HLINE, width);
    if (rows) draw_label(divider, 2, app->picker ? L" Models · Enter select · Esc " : L" Commands · Tab complete · Enter run ");
    attroff(A_DIM);
    status_bar_draw(app, model_row, width);
    composer_view_draw(app);
}

// Mouse click on the status bar or a menu row. Returns true if a menu row was chosen, with *enter set.
static bool chat_view_click(struct app *app, size_t suggestions, bool *enter)
{
    MEVENT click;
    if (getmouse(&click) == ERR || !(click.bstate & BUTTON1_CLICKED) || app->confirm || LINES < 8 || COLS < 12)
        return false;
    if (status_bar_click(app, click.y, click.x)) return false;
    const int rows = menu_rows(app->picker ? app->model_count : suggestions, composer_view_rows(app));
    const int end = divider_row(app);
    if (!rows || click.y < end - rows || click.y >= end) return false;
    size_t *choice = app->picker ? &app->selected : &app->suggestion;
    *choice = first_choice(*choice, rows) + (size_t)(click.y - end + rows);
    *enter = true;
    return true;
}

void chat_view_handle_key(struct app *app, wint_t key, bool special)
{
    if (special && key == KEY_F(3) && !app->confirm) { app_open_settings(app, -1); return; }
    if (special && key == KEY_F(1)) { app_open_help(app); return; }
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    size_t matches[COMMAND_COUNT];
    const size_t n = command_menu_matches(app, matches);
    if (special && key == KEY_MOUSE && !chat_view_click(app, n, &enter)) return;
    if (app->picker) { model_picker_handle_key(app, key, special, enter); return; }
    if (!special && key == 20) {
        app_toggle_reasoning(app);
        return;
    }
    if (special && (key == KEY_PPAGE || key == KEY_NPAGE)) {
        const size_t page = app->history_rows > 1 ? app->history_rows - 1 : 1;
        if (key == KEY_PPAGE) {
            app->top = app->top > page ? app->top - page : 0;
            app->follow = false;
        } else {
            app->top += page;
            app->follow = app->top >= app->shown;
        }
        return;
    }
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
