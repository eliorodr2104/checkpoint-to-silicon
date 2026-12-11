#include "core/platform.h"
#include "views/composer/command_menu.h"

#include <curses.h>

#include "app/actions.h"
#include "app/app.h"
#include "views/shared/menu_list.h"

size_t command_menu_matches(const struct app *app, size_t matches[COMMAND_COUNT])
{
    if (app->confirm || app->picker || app->dismiss_suggestions || !app->prompt.len || app->prompt.data[0] != L'/') return 0;
    return command_match(app->prompt.data, app->prompt.len, &app->settings, matches);
}

static void command_row(const void *context, size_t choice, struct menu_row *out)
{
    const struct command *command = &commands[((const size_t *)context)[choice]];
    out->name = command->name;
    out->description = command->description;
}

void command_menu_draw(const struct app *app, int top, int rows, const size_t *matches)
{
    menu_list_draw(top, rows, app->suggestion, command_row, matches);
}

bool command_menu_handle_key(struct app *app, wint_t key, bool special, bool enter, const size_t *matches, size_t n)
{
    if (special && key == KEY_UP) { app->suggestion = (app->suggestion + n - 1) % n; return true; }
    if (special && key == KEY_DOWN) { app->suggestion = (app->suggestion + 1) % n; return true; }
    if (!special && key == 27) { app->dismiss_suggestions = true; return true; }
    if (enter || (!special && key == '\t')) {
        const struct command *command = &commands[matches[app->suggestion]];
        wide_clear(&app->prompt);
        // Tab leaves room for the value of a setting. Enter runs the command as it is.
        const bool value = !enter && command->kind == CMD_SETTING;
        if (!wide_append(&app->prompt, command->name, wcslen(command->name)) || (value && !wide_append(&app->prompt, L" ", 1))) {
            app->cursor = 0;
            return true;
        }
        app->cursor = app->prompt.len;
        app->suggestion = 0;
        if (enter) app_submit_prompt(app);
        return true;
    }
    return false;
}
