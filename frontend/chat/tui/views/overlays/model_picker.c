#include "core/platform.h"
#include "views/overlays/model_picker.h"

#include <curses.h>

#include "app/app.h"
#include "app/session.h"
#include "views/shared/menu_list.h"

void model_picker_open(struct app *app)
{
    app->selected = (size_t)app->active;
    app->picker = true;
}

static void model_row(const void *context, size_t choice, struct menu_row *out)
{
    out->name = ((const struct app *)context)->models[choice].label.data;
}

void model_picker_draw(const struct app *app, int top, int rows)
{
    menu_list_draw(top, rows, app->selected, model_row, app);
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
            app->prompt = draft;
            app->cursor = cursor;
        }
    } else if ((!special && (key == 27 || key == '\t')) || (special && key == KEY_F(2))) {
        if (app->active >= 0) app->picker = false;
        else app->quit = true;
    }
}
