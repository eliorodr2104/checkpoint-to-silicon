// The link between the app state and the backend process: starts it, applies its frames, shuts it down.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

// Asks the backend to quit. The process is reaped later by session_tick.
void session_stop(struct app *app);
void session_cancel(struct app *app);
// Closes the current session and opens a fresh one with the model at index. message, if set, is shown as a notice.
void session_select_model(struct app *app, int index, const wchar_t *message);
// Advances shutdown, reaps an exited backend and starts a pending one. Call every loop turn.
void session_tick(struct app *app);
// Applies the frames the backend has sent. False if one was invalid.
bool session_read(struct app *app);
