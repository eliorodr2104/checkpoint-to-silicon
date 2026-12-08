// Editing of the prompt text: cursor movement, insertion and deletion. Enter submits the prompt.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void prompt_editor_handle_key(struct app *app, wint_t key, bool special);
