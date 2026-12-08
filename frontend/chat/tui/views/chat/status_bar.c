#include "core/platform.h"
#include "views/chat/status_bar.h"

#include <curses.h>
#include <stdint.h>
#include <wchar.h>

#include "app/actions.h"
#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

static void draw_context(const struct app *app, int row, int x)
{
    wchar_t text[96] = L"Context n/d";
    if (app->context_limit) {
        const uintmax_t used = app->context_used, limit = app->context_limit;
        const double percent = 100.0 * (double)used / (double)limit;
        int n = swprintf(text, 96, L"Context %ju / %ju tokens (%.1f%%)", used, limit, percent);
        if (n < 0 || n >= COLS - x - 1) n = swprintf(text, 96, L"%ju/%ju · %.0f%%", used, limit, percent);
        if (n < 0 || n >= COLS - x - 1) (void)swprintf(text, 96, L"%.0f%%", percent);
    }
    int start = COLS - 1 - (int)wcslen(text);
    draw_label(row, start < x ? x : start, text);
}

void status_bar_draw(struct app *app, int row, int width)
{
    const int model = app->pending >= 0 ? app->pending : app->active;
    const struct wide *label = &app->models[model].label;
    const int max_chip = width / 3;
    attron(theme_accent);
    draw_label(row, 1, L"▾");
    draw_text(row, 3, label->data, label->len, max_chip - 2);
    app->model_hit_end = getcurx(stdscr);
    attroff(theme_accent);
    app->settings_hit = app->model_hit_end + 2;
    const wchar_t *settings_label = COLS >= 40 ? L"F3 Settings" : L"F3";
    draw_label(row, app->settings_hit, settings_label);
    draw_context(app, row, app->settings_hit + (int)wcslen(settings_label) + 2);
}

bool status_bar_click(struct app *app, int y, int x)
{
    if (y != LINES - 1) return false;
    if (x >= app->settings_hit && x < app->settings_hit + (COLS >= 40 ? 11 : 2)) {
        app_open_settings(app, -1);
        return true;
    }
    if (x >= 1 && x < app->model_hit_end) {
        app->selected = (size_t)app->active;
        app->picker = !app->picker;
        return true;
    }
    return false;
}
