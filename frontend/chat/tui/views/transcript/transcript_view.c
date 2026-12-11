#include "core/platform.h"
#include "views/transcript/transcript_view.h"

#include "app/app.h"
#include "views/transcript/message_row.h"
#include "views/shared/viewport.h"

// Everything a message's height depends on, folded into one number. FNV-1a over the fields.
static uint64_t layout_key(const struct app *app, size_t index, int width)
{
    const struct message *msg = &app->messages[index];
    uint64_t key = 1469598103934665603u;
    const uint64_t fields[] = {
        (uint64_t)width, msg->text.len, msg->thought.len, msg->stats.len, msg->tool_count, msg->continued,
        index + 1 < app->count && app->messages[index + 1].continued, app->show_reasoning, app->show_tools,
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(*fields); i++) key = (key ^ fields[i]) * 1099511628211u;
    for (size_t i = 0; i < msg->tool_count; i++)
        key = (key ^ (msg->tools[i].output.len * 8 + msg->tools[i].state + 1)) * 1099511628211u;
    return key;
}

// The transcript's text column: the gutter at column 1, text from column 3.
static struct viewport column(int row, int rows, int width)
{
    return (struct viewport){.row = row, .rows = rows, .width = width - 2, .x = 3, .gutter = 1};
}

static size_t message_rows(struct app *app, size_t index, int width)
{
    struct message *msg = &app->messages[index];
    const uint64_t key = layout_key(app, index, width);
    if (msg->layout_key != key || !msg->layout_rows) {
        struct viewport view = column(0, 0, width);
        message_row_render(app, &view, index);
        msg->layout_key = key;
        msg->layout_rows = view.line;
    }
    return msg->layout_rows;
}

void transcript_view_draw(struct app *app, int row, int rows, int width)
{
    size_t total = 0;
    for (size_t i = 0; i < app->count; i++) total += message_rows(app, i, width);
    const size_t bottom = total > (size_t)rows ? total - (size_t)rows : 0;
    if (app->follow || app->top > bottom) app->top = bottom;
    app->follow = app->top >= bottom;
    app->shown = bottom;
    app->history_rows = (size_t)rows;
    // Skip the messages above the view, then draw until it is full.
    struct viewport view = column(row, rows, width);
    view.start = app->top;
    view.paint = true;
    size_t i = 0;
    for (size_t line = 0; i < app->count; i++) {
        const size_t height = app->messages[i].layout_rows;
        if (line + height > app->top) { view.line = line; break; }
        line += height;
    }
    for (; i < app->count && view.line < app->top + (size_t)rows; i++) message_row_render(app, &view, i);
}

void transcript_view_scroll(struct app *app, int lines)
{
    if (lines < 0) app->top = (size_t)-lines > app->top ? 0 : app->top - (size_t)-lines;
    else app->top = app->top + (size_t)lines > app->shown ? app->shown : app->top + (size_t)lines;
    app->follow = app->top >= app->shown;
}
