// User intents that views trigger. Each one updates the app state and, where needed, queues a backend frame.
#pragma once

#include <stdbool.h>

#include "model/settings.h"

struct app;

enum { SETTINGS_OVERVIEW = -1, EXPERIMENTS_OVERVIEW = -2, INTERFACE_OVERVIEW = -3 };
void app_open_help(struct app *app);
// Edit a setting directly, or open one of the overviews.
void app_open_settings(struct app *app, int field);
// Sets field to value. Interface settings take effect at once. Backend settings are sent when the backend is
// idle, and wait in the queue while a request runs. False if the value is empty or invalid.
bool app_apply_setting(struct app *app, enum setting field, const char *value);
// Sends the next queued setting if the backend is idle. Call every loop turn.
void app_flush_settings(struct app *app);
// Shows or hides the model's reasoning, like the Reasoning setting.
void app_toggle_reasoning(struct app *app);
// Answers the pending tool confirmation with the stored nonce. Does nothing if the pipe is busy.
void app_answer_confirmation(struct app *app, bool yes);
struct command;
// Runs a command with argument ("" for none). The prompt is left as it is.
void app_run_command(struct app *app, const struct command *command, const wchar_t *argument);
// Runs the prompt as a slash command or sends it to the model.
void app_submit_prompt(struct app *app);
