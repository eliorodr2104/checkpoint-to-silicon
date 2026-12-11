// The model list opened with Tab, F2, a click on the model chip or /models. It sits where the command
// suggestions do.
#pragma once

#include <stdbool.h>
#include <wchar.h>

#include "views/shared/popup.h"

struct app;

void model_picker_open(struct app *app);
void model_picker_draw(const struct app *app, struct rect r);
// Up/Down select, Enter opens the choice (keeping the draft), Esc, Tab or F2 close.
void model_picker_handle_key(struct app *app, wint_t key, bool special, bool enter);
