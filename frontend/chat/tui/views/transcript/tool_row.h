// One tool call inside an answer: a line with its state, name, short arguments and duration, then its output
// when tool output is shown (Ctrl-O) or when it waits for approval.
#pragma once

struct app;
struct tool_call;
struct viewport;

void tool_row_render(const struct app *app, struct viewport *view, const struct tool_call *call);
