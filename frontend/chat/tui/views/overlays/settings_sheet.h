// The modal panel for local settings and decoder experiments.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void settings_sheet_draw(struct app *app);
// Arrows and Enter select, edit and apply. Tab changes sheets. Esc goes back, Ctrl-S closes.
void settings_sheet_handle_key(struct app *app, wint_t key, bool special);
