// The link between the app state and the backend process: starts it, applies its frames, shuts it down.
#pragma once

#include <stdbool.h>
#include <wchar.h>

struct app;

// Asks the backend to quit. The process is reaped later by session_tick.
void session_stop(struct app *app);
// Hard cancel: closes the backend and opens a new session. The transcript stays, the model loses the history.
void session_cancel(struct app *app);
// Asks the backend to end the running reply (STOP frame). The transcript and the session stay. A backend that has not
// finished the turn after STOP_GRACE_MS is cancelled instead.
void session_stop_turn(struct app *app);
// Starts a conversation. An idle backend keeps the model loaded, its experts in RAM and the settings (NEW frame). One
// that is busy, starting or gone gives way to a new one.
void session_new(struct app *app);
// Milliseconds until session_tick has something to do, or -1.
int session_timeout(const struct app *app);
// Closes the current session and opens a fresh one with the model at index. message, if set, is shown as a notice.
void session_select_model(struct app *app, int index, const wchar_t *message);
// Advances shutdown, reaps an exited backend and starts a pending one. Call every loop turn.
void session_tick(struct app *app);
// Applies the frames the backend has sent. False if one was invalid.
bool session_read(struct app *app);
