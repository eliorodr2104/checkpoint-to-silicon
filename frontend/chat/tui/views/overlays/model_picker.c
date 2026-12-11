#include "core/platform.h"
#include "views/overlays/model_picker.h"

#include <curses.h>
#include <stdlib.h>

#include "app/app.h"
#include "app/session.h"
#include "views/shared/menu_list.h"

enum { MAX_ROWS = 10 };

static const struct hint hints[] = {{L"↑↓", L"choose"}, {L"Enter", L"open"}, {L"Esc", L"close"}};

void model_picker_open(struct app *app)
{
    app->selected = app->active >= 0 ? (size_t)app->active : 0;
    app->picker = true;
}

static void model_row(const void *context, size_t choice, struct menu_row *out)
{
    const struct app *app = context;
    out->name = app->models[choice].label.data;
    out->current = (int)choice == app->active;
}

static struct rect picker_rect(const struct app *app)
{
    const int rows = app->model_count < MAX_ROWS ? (int)app->model_count : MAX_ROWS;
    const int list = menu_list_width(app->model_count, model_row, app), chrome = popup_chrome_width(L"Models", hints, 3);
    return popup_centered(rows, list > chrome ? list : chrome);
}

void model_picker_draw(const struct app *app)
{
    const struct rect r = picker_rect(app);
    popup_frame(r, L"Models", hints, sizeof(hints) / sizeof(*hints));
    menu_list_draw(popup_inside(r), app->model_count, app->selected, model_row, app);
}

bool model_picker_click(struct app *app, int y, bool *enter)
{
    if (!menu_list_hit(popup_inside(picker_rect(app)), app->model_count, app->selected, y, &app->selected)) return false;
    *enter = true;
    return true;
}

void model_picker_handle_key(struct app *app, wint_t key, bool special, bool enter)
{
    if (special && key == KEY_UP && app->selected) --app->selected;
    else if (special && key == KEY_DOWN && app->selected + 1 < app->model_count) ++app->selected;
    else if (enter) {
        if (app->active == (int)app->selected && app->ready) app->picker = false;
        else {
            struct wide draft = app->prompt;
            const size_t cursor = app->cursor;
            app->prompt = (struct wide){0};
            session_select_model(app, (int)app->selected, NULL);
            free(app->prompt.data);
            app->prompt = draft;
            app->cursor = cursor;
        }
    } else if (!special && (key == 27 || key == '\t')) {
        if (app->active >= 0) app->picker = false;
        else app->quit = true;
    }
}
