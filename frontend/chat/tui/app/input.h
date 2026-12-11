// Key dispatch: global shortcuts first, then the topmost screen.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

// special is true for function keys and other curses key codes, false for ordinary characters.
void app_handle_key(struct app *app, wint_t key, bool special);
// Reads the keys that are waiting, at most limit of them, and handles each. Alt-x is read as x with KEY_META set.
// Returns the number handled, so the caller can tell that more may be waiting.
unsigned app_read_keys(struct app *app, unsigned limit);
