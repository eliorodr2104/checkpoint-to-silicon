// The model list, a card in the middle of the screen, opened with /model, Tab or the palette. The model in use is
// marked, and choosing another opens a new session with it.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void model_picker_open(struct app *app);
void model_picker_draw(const struct app *app);
// Up/Down select, Enter opens the choice (keeping the draft), Esc or Tab close.
void model_picker_handle_key(struct app *app, wint_t key, bool special, bool enter);
// A click at row y on an entry selects it and sets *enter. False if y is not on one.
bool model_picker_click(struct app *app, int y, bool *enter);
