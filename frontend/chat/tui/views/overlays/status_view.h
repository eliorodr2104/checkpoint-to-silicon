// The status popup (/status, the palette): every value the status line abbreviates, with where it comes from, and a
// marked slot for what the runtime does not report yet.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void status_view_draw(const struct app *app);
// Esc closes.
void status_view_handle_key(struct app *app, wint_t key, bool special);
