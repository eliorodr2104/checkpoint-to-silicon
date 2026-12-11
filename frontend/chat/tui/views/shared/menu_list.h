// The selectable list inside a popup. Shared by the command suggestions, the palette, the model picker.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#include "views/shared/popup.h"

// name: the left column. description: muted, after the names. tag: muted, at the right (a group or a shortcut).
// current: the entry in use now, drawn muted with a mark instead of being named so.
struct menu_row { const wchar_t *name, *description, *tag; bool current; };

// Index of the first visible entry so that selected stays on screen.
size_t first_choice(size_t selected, int rows);
// Cells the widest entry needs: name, description and tag with their gaps.
int menu_list_width(size_t count, void (*row)(const void *context, size_t choice, struct menu_row *out), const void *context);
// Draws the visible slice of count entries in area, the content area of a popup, and its scroll position on the
// popup's right border. row() fills in the text of one entry.
void menu_list_draw(struct rect area, size_t count, size_t selected,
                    void (*row)(const void *context, size_t choice, struct menu_row *out), const void *context);
// The entry under screen row y, or false if y is not on one.
bool menu_list_hit(struct rect area, size_t count, size_t selected, int y, size_t *choice);
