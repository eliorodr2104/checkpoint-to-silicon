// Bottom row: model name, Settings hint and context usage. Records its click regions in the app.
#pragma once

#include <stdbool.h>

struct app;

void status_bar_draw(struct app *app, int row, int width);
// Handles a click at (y, x): opens settings or toggles the model picker. False if the click is elsewhere.
bool status_bar_click(struct app *app, int y, int x);
