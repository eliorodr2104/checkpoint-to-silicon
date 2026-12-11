// The selectable list drawn above the divider. Shared by the command menu and the model picker.
#pragma once

#include <stddef.h>
#include <wchar.h>

struct menu_row { const wchar_t *name, *description; };

// Rows the list may use for count entries: up to the room above the divider, given a composer of composer_rows.
int menu_rows(size_t count, int composer_rows);
// Index of the first visible entry so that selected stays on screen.
size_t first_choice(size_t selected, int rows);
// Draws rows entries ending above the divider; row() fills in the text of one entry.
void menu_list_draw(int top, int rows, size_t selected,
                    void (*row)(const void *context, size_t choice, struct menu_row *out), const void *context);
