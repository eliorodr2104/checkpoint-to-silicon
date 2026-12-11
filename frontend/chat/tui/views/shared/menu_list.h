// The selectable list inside a popup. Shared by the command suggestions, the model picker and the settings.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#include "views/shared/popup.h"

// name: the left column. description: muted, after the names. tag: muted, at the right (a group name).
struct menu_row { const wchar_t *name, *description, *tag; };

// Index of the first visible entry so that selected stays on screen.
size_t first_choice(size_t selected, int rows);
// Draws the visible slice of count entries in area; row() fills in the text of one entry.
void menu_list_draw(struct rect area, size_t count, size_t selected,
                    void (*row)(const void *context, size_t choice, struct menu_row *out), const void *context);
// The entry under screen row y, or false if y is not on one.
bool menu_list_hit(struct rect area, size_t count, size_t selected, int y, size_t *choice);
