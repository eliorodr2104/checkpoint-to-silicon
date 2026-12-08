// Key dispatch: global shortcuts first, then the topmost screen.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

// special is true for function keys and other curses key codes, false for ordinary characters.
void app_handle_key(struct app *app, wint_t key, bool special);
