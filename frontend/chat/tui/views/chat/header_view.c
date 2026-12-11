#include "core/platform.h"
#include "views/chat/header_view.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "views/overlays/model_picker.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

void header_view_draw(struct app *app)
{
    const int name = draw_styled(0, 1, L"C2Si", theme[ROLE_STRONG], COLS - 2);
    // The chip: "▾ label", at most a third of the row, flush right.
    const int model = app->pending >= 0 ? app->pending : app->active;
    const struct wide *label = model >= 0 ? &app->models[model].label : NULL;
    int chip = label ? 2 + text_cells(label->data) : 0;
    if (chip > COLS / 3) chip = COLS / 3;
    app->model_hit_start = COLS - 1 - chip;
    app->model_hit_end = COLS - 1;
    if (chip > 2) {
        attron(theme[ROLE_ACCENT]);
        draw_text(0, app->model_hit_start, glyphs.chip, 1, 1);
        (void)draw_text_cut(0, app->model_hit_start + 2, label->data, label->len, chip - 2);
        attroff(theme[ROLE_ACCENT]);
    }
    // The session's mode from READY ("Model · project tools"), muted, left of the chip when there is room.
    const wchar_t *mode = app->label.data ? wcschr(app->label.data, L'·') : NULL;
    if (mode && *++mode == L' ') mode++;
    const int path = 1 + name + 2, mode_cells = mode ? text_cells(mode) : 0;
    const bool show_mode = mode_cells && app->model_hit_start - path - mode_cells - 2 >= 20;
    int room = app->model_hit_start - 2 - path;
    if (show_mode) {
        room -= mode_cells + 2;
        (void)draw_styled(0, app->model_hit_start - 2 - mode_cells, mode, theme[ROLE_MUTED], mode_cells);
    }
    attron(theme[ROLE_MUTED]);
    draw_text_tail(0, path, app->workspace_short.data, app->workspace_short.len, room);
    attroff(theme[ROLE_MUTED]);
}

bool header_view_click(struct app *app, int y, int x)
{
    if (y != 0 || x < app->model_hit_start || x >= app->model_hit_end || app->active < 0) return false;
    if (app->picker) app->picker = false;
    else model_picker_open(app);
    return true;
}
