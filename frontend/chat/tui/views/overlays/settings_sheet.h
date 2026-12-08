// The modal panel for reasoning effort, RAM budget and context window.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void settings_sheet_draw(struct app *app);
// Arrows and Enter select, edit and apply. Esc or F3 go back or close. Clicks select rows.
void settings_sheet_handle_key(struct app *app, wint_t key, bool special);
