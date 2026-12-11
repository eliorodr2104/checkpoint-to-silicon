#include "core/platform.h"
#include "views/chat/footer_view.h"

#include <curses.h>

#include "app/actions.h"
#include "app/app.h"
#include "views/shared/draw.h"

#define COUNT(hints) (sizeof(hints) / sizeof(*hints))

// Most useful first: a narrow screen keeps the start of each list.
static const struct hint idle[] = {
    {L"Enter", L"send"}, {L"/", L"commands"}, {L"Ctrl-J", L"newline"}, {L"F1", L"help"}, {L"F3", L"settings"},
    {L"Ctrl-S", L"select all"}, {L"Ctrl-O", L"tools"},
};
static const struct hint busy[] = {
    {L"Esc", L"stop"}, {L"/", L"commands"}, {L"F1", L"help"}, {L"F3", L"settings"}, {L"Ctrl-T", L"reasoning"},
    {L"Ctrl-O", L"tools"},
};
static const struct hint confirm[] = {{L"y", L"allow"}, {L"n", L"decline"}, {L"Esc", L"stop"}, {L"Ctrl-O", L"tools"}};
static const struct hint selected[] = {{L"type", L"to replace"}, {L"Backspace", L"delete"}, {L"Esc", L"cancel"}};

void footer_view_draw(struct app *app, int row)
{
    const struct hint *hints = idle;
    size_t count = COUNT(idle);
    if (app->confirm) hints = confirm, count = COUNT(confirm);
    else if (app->prompt_selected) hints = selected, count = COUNT(selected);
    else if (app->busy) hints = busy, count = COUNT(busy);
    const int used = draw_hints(row, 1, hints, count, COLS - 2);
    // The settings hint is clickable where it is drawn whole.
    app->settings_hit_start = app->settings_hit_end = -1;
    for (size_t i = 0; i < count; i++) {
        if (wcscmp(hints[i].key, L"F3")) continue;
        const int start = 1 + hints_width(hints, i) + (i ? 2 : 0), end = 1 + hints_width(hints, i + 1);
        if (end <= 1 + used) app->settings_hit_start = start, app->settings_hit_end = end;
    }
}

bool footer_view_click(struct app *app, int y, int x)
{
    if (y != LINES - 1 || x < app->settings_hit_start || x >= app->settings_hit_end) return false;
    app_open_settings(app, -1);
    return true;
}
