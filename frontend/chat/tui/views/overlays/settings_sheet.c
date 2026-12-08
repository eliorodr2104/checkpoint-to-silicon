#include "core/platform.h"
#include "views/overlays/settings_sheet.h"

#include <curses.h>
#include <stdint.h>
#include <string.h>

#include "app/actions.h"
#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/menu_list.h"
#include "views/shared/viewport.h"

struct panel_bounds { int y, x, height, width; };

static struct panel_bounds panel_bounds(const struct app *app)
{
    int height = app->editing && app->field == EFFORT ? 5 + (int)app->settings.count : 11;
    if (height < 8) height = 8;
    if (height > LINES) height = LINES;
    int width = COLS < 56 ? COLS : 56;
    return (struct panel_bounds){(LINES - height) / 2, (COLS - width) / 2, height, width};
}

static void field_value(const struct app *app, enum setting field, wchar_t *out, size_t count)
{
    if (field == EFFORT)
        swprintf(out, count, L"%hs", app->settings.count ? app->settings.effort : "Unavailable");
    else if (field == RAM)
        swprintf(out, count, L"%.3g GiB", (double)app->settings.ram_bytes / 1073741824.0);
    else swprintf(out, count, L"%ju tokens", (uintmax_t)app->settings.context);
}

void settings_sheet_draw(struct app *app)
{
    curs_set(0);
    if (LINES < 8 || COLS < 12) return;
    const struct panel_bounds b = panel_bounds(app);
    WINDOW *panel = derwin(stdscr, b.height, b.width, b.y, b.x);
    if (!panel) return;
    werase(panel);
    box(panel, 0, 0);
    delwin(panel);
    const int left = b.x + 2, room = b.width - 4;
    int row = b.y + 1;
    attron(A_BOLD);
    const wchar_t *heading = app->editing ? setting_names[app->field] : L"Local model settings";
    draw_text(row, left, heading, wcslen(heading), room);
    attroff(A_BOLD);
    row += 2;
    const wchar_t *hint = L"↑↓ select   Enter edit   Esc close";
    if (!app->editing) {
        for (int i = 0; i < SETTING_COUNT; i++) {
            wchar_t value[64], line[112];
            field_value(app, (enum setting)i, value, 64);
            const int pad = room >= 32 ? 20 : 10;
            const wchar_t *name = room >= 32 ? setting_names[i] :
                i == EFFORT ? L"Effort" : i == RAM ? L"RAM" : L"Context";
            swprintf(line, 112, L"%-*ls %ls", pad, name, value);
            const int style = i == (int)app->field ? A_REVERSE : A_NORMAL;
            attron(style);
            draw_text(row++, left, line, wcslen(line), room);
            attroff(style);
        }
    } else if (app->field == EFFORT) {
        const int area = b.height - 5;
        const size_t first = first_choice(app->level, area);
        for (size_t i = first; i < app->settings.count && row < b.y + b.height - 2; i++) {
            wchar_t name[32];
            swprintf(name, 32, L"%hs", app->settings.levels[i]);
            const int style = i == app->level ? A_REVERSE : A_NORMAL;
            attron(style);
            draw_text(row++, left, name, wcslen(name), room);
            attroff(style);
        }
        hint = L"↑↓ select   Enter apply   Esc back";
    } else {
        wchar_t value[96], bounds[96];
        swprintf(value, 96, L"› %hs", app->value);
        const uintmax_t max = app->field == RAM ? app->settings.max_gib : app->settings.native_context;
        swprintf(bounds, 96, app->field == RAM ? L"Budget in GiB · host maximum %ju" : L"Window in tokens · model maximum %ju", max);
        draw_text(row++, left, value, wcslen(value), room);
        draw_text(row, left, bounds, wcslen(bounds), room);
        hint = L"Type a value   Enter apply   Esc back";
    }
    if (!app->editing && !app->setting_error.len && row + 1 < b.y + b.height - 2) {
        const wchar_t *detail = app->field == RAM
            ? (app->settings.max_gib ? L"Runtime budget for the next request." : L"Host RAM capacity is unavailable.")
            : app->field == CONTEXT ? L"Token limit for the prompt and reply."
            : app->settings.count ? L"Reasoning level used for the next reply." : L"This model has no adjustable effort.";
        attron(A_DIM);
        draw_text(row + 1, left, detail, wcslen(detail), room);
        attroff(A_DIM);
    }
    if (!app->editing && app->setting_error.len) {
        struct viewport view = {.row=row, .rows=b.y + b.height - 2 - row, .width=room, .x=left, .paint=true};
        if (view.rows > 0) viewport_wrap(&view, app->setting_error.data, app->setting_error.len, A_BOLD);
        else hint = app->setting_error.data;
    }
    if (app->applying) hint = L"Applying…";
    attron(A_DIM);
    draw_text(b.y + b.height - 2, left, hint, wcslen(hint), room);
    attroff(A_DIM);
}

void settings_sheet_handle_key(struct app *app, wint_t key, bool special)
{
    if (app->applying) return;
    if ((!special && key == 27) || (special && key == KEY_F(3))) {
        if (app->editing && key != KEY_F(3)) app->editing = false;
        else app->panel = false;
        return;
    }
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    if (special && key == KEY_MOUSE) {
        MEVENT click;
        const struct panel_bounds b = panel_bounds(app);
        if (getmouse(&click) == ERR || !(click.bstate & BUTTON1_CLICKED)) return;
        int choice = click.y - b.y - 3;
        if (click.x <= b.x || click.x >= b.x + b.width - 1 || choice < 0 ||
            click.y >= b.y + b.height - 2) return;
        if (!app->editing && choice < SETTING_COUNT) app->field = (enum setting)choice;
        else if (app->editing && app->field == EFFORT) {
            size_t i = first_choice(app->level, b.height - 5) + (size_t)choice;
            if (i >= app->settings.count) return;
            app->level = i;
        } else return;
        enter = true;
    }
    const int delta = !special ? 0 : key == KEY_UP ? -1 : key == KEY_DOWN ? 1 : 0;
    if (!app->editing) {
        if (delta) app->field = (enum setting)(((int)app->field + delta + SETTING_COUNT) % SETTING_COUNT);
        if (enter) app_open_settings(app, app->field);
        return;
    }
    if (app->field == EFFORT) {
        if (delta > 0 && app->level + 1 < app->settings.count) app->level++;
        if (delta < 0 && app->level > 0) app->level--;
        if (enter) (void)app_apply_setting(app, app->settings.levels[app->level]);
        return;
    }
    size_t len = strlen(app->value);
    if (!special && key >= '0' && key <= '9') {
        if (app->replace_value) len = 0;
        if (len + 1 < sizeof(app->value)) {
            app->value[len++] = (char)key;
            app->value[len] = '\0';
        }
        app->replace_value = false;
    } else if ((special && (key == KEY_BACKSPACE || key == KEY_DC)) || (!special && (key == 127 || key == 8 || key == 21))) {
        if (len) app->value[app->replace_value || key == 21 ? 0 : len - 1] = '\0';
        app->replace_value = false;
    } else if (enter) {
        if (app->replace_value) app->editing = false;
        else (void)app_apply_setting(app, app->value);
    }
}
