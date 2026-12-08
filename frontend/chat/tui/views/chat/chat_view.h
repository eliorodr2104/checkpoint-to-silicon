// The main screen. Composes the header, transcript, menu, status bar and composer, and routes keys to them.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void chat_view_draw(struct app *app);
// Handles a key when no overlay (settings sheet, help) is open.
void chat_view_handle_key(struct app *app, wint_t key, bool special);
