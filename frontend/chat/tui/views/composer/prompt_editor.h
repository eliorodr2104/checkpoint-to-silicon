// Editing of the prompt text: cursor movement, insertion, deletion, kill and yank, select all. Enter submits.
// The keys are listed in README.md, with the terminals that send them.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void prompt_editor_handle_key(struct app *app, wint_t key, bool special);
