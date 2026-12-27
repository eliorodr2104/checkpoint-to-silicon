// Editing of the prompt text: cursor movement, insertion, deletion, kill and yank, select all. Enter submits.
// The keys are listed in README.md, with the terminals that send them.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

struct app;

void prompt_editor_handle_key(struct app *app, wint_t key, bool special);
// Inserts text at the cursor, over a selection if there is one. Says so in the chat when it does not fit.
void prompt_editor_paste(struct app *app, const wchar_t *text, size_t size);
