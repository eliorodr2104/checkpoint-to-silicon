// The slash-command suggestions that appear above the prompt while it starts with "/".
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#include "model/command.h"
#include "views/shared/popup.h"

struct app;

// Fills matches with the commands to suggest now and returns how many. Zero when the menu is hidden. Moves the
// selection to the first one when its command is gone.
size_t command_menu_matches(struct app *app, size_t matches[COMMAND_COUNT]);
// Cells the popup's content needs for these matches.
int command_menu_width(const struct app *app, const size_t *matches, size_t n);
// Draws the popup in r: grouped commands, the group named on its first row.
void command_menu_draw(const struct app *app, struct rect r, const size_t *matches, size_t n);
// Up/Down select, Esc dismisses, Tab or Enter complete (Enter also runs). False if the key is not for the menu.
bool command_menu_handle_key(struct app *app, wint_t key, bool special, bool enter, const size_t *matches, size_t n);
