// One transcript entry: role line, optional reasoning, the text, its tool calls and its speed, framed by a left
// gutter. A message that continues a turn shares the gutter of the one above it.
#pragma once

#include <stddef.h>

struct app;
struct viewport;

void message_row_render(const struct app *app, struct viewport *view, size_t index);
