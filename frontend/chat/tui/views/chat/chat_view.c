#include "core/platform.h"
#include "views/chat/chat_view.h"

#include <curses.h>

#include "app/actions.h"
#include "app/app.h"
#include "app/session.h"
#include "views/chat/header_view.h"
#include "views/chat/layout.h"
#include "views/chat/status_line.h"
#include "views/composer/command_menu.h"
#include "views/composer/composer_view.h"
#include "views/composer/prompt_editor.h"
#include "views/overlays/model_picker.h"
#include "views/overlays/palette.h"
#include "views/shared/draw.h"
#include "views/shared/menu_list.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"
#include "views/transcript/transcript_view.h"

enum { WHEEL_LINES = 3 };

// The command suggestions above the status line, sized to the commands that match.
static struct rect menu_rect(const struct app *app, const struct layout *layout, const size_t *matches, size_t count)
{
    return count ? layout_menu(layout, count, command_menu_width(app, matches, count)) : (struct rect){0};
}

// "↓ Latest  End" at the bottom right of the transcript while the view is scrolled up.
static void draw_jump(const struct app *app, const struct layout *layout)
{
    if (app->follow || layout->transcript_rows < 2) return;
    wchar_t text[48];
    swprintf(text, 48, L" %ls Latest  End ", glyphs.jump);
    const int cells = text_cells(text), row = layout->transcript + layout->transcript_rows - 1;
    (void)draw_styled(row, COLS - 2 - cells, text, theme[ROLE_ACCENT] | A_REVERSE, cells);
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
    draw_jump(app, &layout);
    const struct rect menu = menu_rect(app, &layout, matches, count);
    if (menu.height) command_menu_draw(app, menu, matches, count);
    status_line_draw(app, layout.status);
    composer_view_draw(app, &layout);
    if (app->picker) model_picker_draw(app);
    return !app->confirm && !app->picker;
}

// Wheel scrolls the transcript; a click on a menu row chooses it. Returns true if a row was chosen, with *enter set.
static bool chat_view_mouse(struct app *app, const size_t *matches, size_t count, bool *enter)
{
    MEVENT event;
    const struct layout layout = layout_compute(app);
    if (getmouse(&event) == ERR) {
        // ponytail: the macOS ncurses (mouse version 1) has no button 5, so a wheel-down report reaches us as a
        // KEY_MOUSE that getmouse() refuses. Nothing else in the mask does that. A newer ncurses reports it.
        transcript_view_scroll(app, WHEEL_LINES);
        return false;
    }
    if (event.bstate & BUTTON4_PRESSED) { transcript_view_scroll(app, -WHEEL_LINES); return false; }
#ifdef BUTTON5_PRESSED
    if (event.bstate & BUTTON5_PRESSED) { transcript_view_scroll(app, WHEEL_LINES); return false; }
#endif
    if (!(event.bstate & BUTTON1_CLICKED) || app->confirm || !layout.fits) return false;
    if (app->picker) return model_picker_click(app, event.y, enter);
    const struct rect menu = menu_rect(app, &layout, matches, count);
    if (!menu.height || !menu_list_hit(popup_inside(menu), count, app->suggestion, event.y, &app->suggestion)) return false;
    *enter = true;
    return true;
}

void chat_view_handle_key(struct app *app, wint_t key, bool special)
{
    if (!special && (key == 16 || key == (KEY_SUPER | 'p'))) { palette_open(app); return; }  // Ctrl-P, Cmd-P
    if (!special && key == 7) { app_open_help(app); return; }  // Ctrl-G
    if (!special && key == 19 && !app->confirm) { app_open_settings(app, -1); return; }  // Ctrl-S
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    size_t matches[COMMAND_COUNT];
    const size_t n = command_menu_matches(app, matches);
    if (special && key == KEY_MOUSE && !chat_view_mouse(app, matches, n, &enter)) return;
    if (app->picker) { model_picker_handle_key(app, key, special, enter); return; }
    if (!special && key == 20) { app_toggle_reasoning(app); return; }  // Ctrl-T
    if (!special && key == 15) { app->show_tools = !app->show_tools; return; }  // Ctrl-O
    if (special && (key == KEY_PPAGE || key == KEY_NPAGE)) {
        const int page = app->history_rows > 1 ? (int)app->history_rows - 1 : 1;
        transcript_view_scroll(app, key == KEY_PPAGE ? -page : page);
        return;
    }
    // Home and End move in the prompt while it has text, and through the transcript when it is empty.
    if (special && (key == KEY_HOME || key == KEY_END) && !app->prompt.len && !n) {
        if (key == KEY_END) app->follow = true;
        else transcript_view_scroll(app, -(int)app->shown - 1);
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
    if (!special && key == '\t') {
        model_picker_open(app);
        return;
    }
    app->suggestion = 0;
    app->dismiss_suggestions = false;
    prompt_editor_handle_key(app, key, special);
}
