// The command palette, Ctrl-P: every command and the actions that have a shortcut, found by typing some letters
// of their name in order, not necessarily next to each other ("fuzzy"). Each entry shows its shortcut, so the palette also teaches them.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

struct app;

void palette_open(struct app *app);
void palette_draw(struct app *app);
// Typing filters, Up/Down choose, Enter runs, Esc or Ctrl-P close.
void palette_handle_key(struct app *app, wint_t key, bool special);
// How well query matches text: 0 for no match, higher for a better one. Letters must appear in order; a match at
// the start of a word and a run of consecutive letters count more. Case is ignored.
int palette_score(const wchar_t *query, size_t length, const wchar_t *text);
