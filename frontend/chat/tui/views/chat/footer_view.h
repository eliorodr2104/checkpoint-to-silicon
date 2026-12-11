// The bottom row: the keys that do something now. Values never go here.
#pragma once

#include <stdbool.h>

struct app;

void footer_view_draw(struct app *app, int row);
// A click on "F3 settings" opens the settings. False if (y, x) is not on it.
bool footer_view_click(struct app *app, int y, int x);
