// The main screen. Composes the header, transcript, menu, status line, composer and footer, and routes keys to them.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

// Draws the screen and leaves the cursor in the prompt. True if the prompt takes typing, so the cursor shows.
bool chat_view_draw(struct app *app);
// Handles a key when no overlay (settings sheet, help) is open.
void chat_view_handle_key(struct app *app, wint_t key, bool special);
