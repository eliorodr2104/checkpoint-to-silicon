#include "core/platform.h"
#include "views/composer/command_menu.h"

#include <curses.h>

#include "app/actions.h"
#include "app/app.h"
#include "views/shared/menu_list.h"

size_t command_menu_matches(struct app *app, size_t matches[COMMAND_COUNT])
{
    if (app->confirm || app->picker || app->dismiss_suggestions || !app->prompt.len || app->prompt.data[0] != L'/') return 0;
    const size_t count = command_match(app->prompt.data, app->prompt.len, &app->settings, matches);
    if (app->suggestion >= count) app->suggestion = 0;
    return count;
}

static void command_row(const void *context, size_t choice, struct menu_row *out)
{
    const size_t *matches = context;
    const struct command *command = &commands[matches[choice]];
    out->name = command->name;
    out->description = command->description;
    // The group is named on its first row only, so the list reads as sections.
    if (!choice || commands[matches[choice - 1]].group != command->group) out->tag = command->group;
}

int command_menu_width(const struct app *app, const size_t *matches, size_t n)
{
    (void)app;
    static const struct hint hints[] = {{L"↑↓", L"choose"}, {L"Tab", L"complete"}, {L"Enter", L"run"}, {L"Esc", L"close"}};
    const int list = menu_list_width(n, command_row, matches), chrome = popup_chrome_width(L"Commands", hints, 4);
    return list > chrome ? list : chrome;
}

void command_menu_draw(const struct app *app, struct rect r, const size_t *matches, size_t n)
{
    static const struct hint hints[] = {{L"↑↓", L"choose"}, {L"Tab", L"complete"}, {L"Enter", L"run"}, {L"Esc", L"close"}};
    popup_frame(r, L"Commands", hints, sizeof(hints) / sizeof(*hints));
    menu_list_draw(popup_inside(r), n, app->suggestion, command_row, matches);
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
        // A template or skill always waits for its arguments.
        const bool value = (!enter && command->kind == CMD_SETTING) || command->kind == CMD_PROMPT;
        if (!wide_append(&app->prompt, command->name, wcslen(command->name)) || (value && !wide_append(&app->prompt, L" ", 1))) {
            app->cursor = 0;
            return true;
        }
        app->cursor = app->prompt.len;
        app->suggestion = 0;
        if (enter && command->kind != CMD_PROMPT) app_submit_prompt(app);
        return true;
    }
    return false;
}
