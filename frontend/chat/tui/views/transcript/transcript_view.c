#include "core/platform.h"
#include "views/transcript/transcript_view.h"

#include "app/app.h"
#include "views/transcript/message_row.h"
#include "views/shared/viewport.h"

static void render(const struct app *app, struct viewport *view)
{
    const int width = view->width;
    view->x = 3;
    view->gutter = 1;
    view->width = width - 2;
    for (size_t i = 0; i < app->count; i++) message_row_render(app, view, i);
    view->width = width;
}

void transcript_view_draw(struct app *app, int row, int rows, int width)
{
    struct viewport view = {.row = row, .rows = rows, .width = width};
    render(app, &view);  // count the lines
    const size_t bottom = view.line > (size_t)view.rows ? view.line - (size_t)view.rows : 0;
    if (app->follow || app->top > bottom) app->top = bottom;
    app->shown = bottom;
    app->history_rows = (size_t)view.rows;
    view.line = 0;
    view.start = app->top;
    view.paint = true;
    render(app, &view);  // draw the visible slice
}
