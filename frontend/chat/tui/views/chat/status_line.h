// The row above the prompt box. Left: the model and what it is doing (spinner, state, seconds, tok/s). Right: what it
// costs (backend RAM against the budget, CPU, GPU, context). Pieces leave from the right as the screen narrows.
#pragma once

struct app;

void status_line_draw(const struct app *app, int row);
