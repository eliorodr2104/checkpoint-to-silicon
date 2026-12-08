// The scrolling conversation. Updates app->top, shown and history_rows, which PgUp/PgDn use.
#pragma once

struct app;

void transcript_view_draw(struct app *app, int row, int rows, int width);
