// The slash-command suggestions that appear while the prompt starts with "/".
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#include "model/command.h"

struct app;

// Fills matches with the commands to suggest now and returns how many. Zero when the menu is hidden.
size_t command_menu_matches(const struct app *app, size_t matches[COMMAND_COUNT]);
void command_menu_draw(const struct app *app, int top, int rows, const size_t *matches);
// Up/Down select, Esc dismisses, Tab or Enter complete (Enter also runs). False if the key is not for the menu.
bool command_menu_handle_key(struct app *app, wint_t key, bool special, bool enter, const size_t *matches, size_t n);
