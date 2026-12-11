// The top row: the product name and the workspace on the left; the session mode and the model chip on the right.
#pragma once

#include <stdbool.h>

struct app;

void header_view_draw(struct app *app);
// A click on the model chip opens or closes the model picker. False if (y, x) is not on it.
bool header_view_click(struct app *app, int y, int x);
