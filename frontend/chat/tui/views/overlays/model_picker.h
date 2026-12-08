// The model list opened with Tab, F2, a click on the model name or /models.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

void model_picker_open(struct app *app);
void model_picker_draw(const struct app *app, int top, int rows);
// Up/Down select, Enter opens the choice (keeping the draft), Esc, Tab or F2 close.
void model_picker_handle_key(struct app *app, wint_t key, bool special, bool enter);
