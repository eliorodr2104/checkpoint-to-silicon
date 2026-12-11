// The help popup: the key table, grouped, and the project folder.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void help_view_draw(struct app *app);
// Esc or F1 close, arrows and PgUp/PgDn scroll.
void help_view_handle_key(struct app *app, wint_t key, bool special);
