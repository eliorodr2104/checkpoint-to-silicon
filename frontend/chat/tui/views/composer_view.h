// The prompt line at the bottom, or the allow/decline question while a tool action waits for confirmation.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

// Draws the line and places the cursor.
void composer_view_draw(struct app *app);
// Edits the prompt. Enter submits it.
void composer_view_edit(struct app *app, wint_t key, bool special);
