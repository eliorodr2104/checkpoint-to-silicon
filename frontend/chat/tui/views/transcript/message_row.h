// One transcript entry: role line, optional reasoning, then the text, framed by a left gutter.
#pragma once

#include <stddef.h>

struct app;
struct viewport;

void message_row_render(const struct app *app, struct viewport *view, size_t index);
