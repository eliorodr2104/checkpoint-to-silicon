// User intents that views trigger. Each one updates the app state and, where needed, queues a backend frame.
#pragma once

#include <stdbool.h>

struct app;

void app_open_help(struct app *app);
// field is a setting index to edit directly, or -1 to open the sheet on its first field.
void app_open_settings(struct app *app, int field);
// Sends "SET <field> <value>" to the backend. False if the value is empty, too long or the pipe is busy.
bool app_apply_setting(struct app *app, const char *value);
// Answers the pending tool confirmation with the stored nonce. Does nothing if the pipe is busy.
void app_answer_confirmation(struct app *app, bool yes);
// Runs the prompt as a slash command or sends it to the model.
void app_submit_prompt(struct app *app);
