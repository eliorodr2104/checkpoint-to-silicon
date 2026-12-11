#include "core/platform.h"
#include "app/session.h"

#include <stdint.h>
#include <string.h>

#include "app/actions.h"
#include "app/app.h"
#include "backend/child.h"
#include "backend/wire.h"
#include "core/sys.h"
#include "core/text.h"
#include "model/settings.h"

static bool read_context(struct app *app, const char *text, size_t size)
{
    const char *end = text + size;
    uint64_t used, limit;
    if (!parse_count(&text, end, &used) || text == end || *text++ != ' ' ||
        !parse_count(&text, end, &limit) || text != end || !limit) return false;
    app->context_used = used;
    app->context_limit = limit;
    return true;
}

// Applies one frame to the app state. Returns false if it is malformed or arrives in the wrong state.
static bool receive_frame(struct app *app, char *line, size_t length)
{
    char *verb, *wire;
    size_t size;
    if (!wire_decode(line, length, &verb, &wire, &size)) return false;
    if (!strcmp(verb, "READY")) {
        wide_clear(&app->label);
        if (!wide_append_utf8(&app->label, wire, size)) return false;
        app->ready = true;
        app->status = L"Ready";
    } else if (!strcmp(verb, "SETTINGS")) {
        if (!settings_parse(&app->settings, wire, size)) return false;
    } else if (!strcmp(verb, "CONTEXT")) {
        if (!read_context(app, wire, size)) return false;
    } else if (!strcmp(verb, "DONE")) {
        if (size) return false;
        app->assistant = SIZE_MAX;
        app->busy = app->applying = false;
        app->stop = STOP_NONE;
        app_clear_confirmation(app);
        app->status = app->ready ? L"Ready" : L"Waiting for backend";
    } else if (!strcmp(verb, "TEXT")) {
        struct message *msg = app_assistant_message(app);
        if (!msg || !wide_append_utf8(&msg->text, wire, size)) return false;
        app->status = L"Responding";
    } else if (!strcmp(verb, "NOTICE")) {
        struct wide *notice = app_new_message(app, L"System");
        if (!size || !notice || !wide_append_utf8(notice, wire, size)) return false;
        app->assistant = SIZE_MAX;
    } else if (!strcmp(verb, "STATS")) {
        struct wide *stats = app_new_message(app, L"Performance");
        if (!size || !stats || !wide_append_utf8(stats, wire, size)) return false;
    } else if (!strcmp(verb, "THINK")) {
        app->status = L"Thinking…";
        struct message *msg = app_assistant_message(app);
        if (!msg || !wide_append_utf8(&msg->thought, wire, size)) return false;
        msg->has_thought = true;
    } else if (!strcmp(verb, "CONFIRM")) {
        const char *boundary = memchr(wire, '\n', size);
        if (!app->ready || !app->busy || app->confirm || !boundary || boundary == wire) return false;
        const size_t nonce_size = (size_t)(boundary - wire);
        if (nonce_size > NONCE_MAX) return false;
        for (size_t i = 0; i < nonce_size; i++)
            if ((unsigned char)wire[i] < 32 || (unsigned char)wire[i] >= 127) return false;
        memcpy(app->nonce, wire, nonce_size);
        app->nonce[nonce_size] = '\0';
        struct wide *preview = app_new_message(app, L"Confirm action");
        if (!preview || !wide_append_utf8(preview, boundary + 1, size - nonce_size - 1)) return false;
        app->confirm = app->discard_input = app->follow = true;
        app->panel = app->editing = app->picker = app->help = false;
        app->assistant = SIZE_MAX;
        app->status = L"Waiting for confirmation";
    } else if (!strcmp(verb, "TOOL") || !strcmp(verb, "ERROR")) {
        const bool error = strcmp(verb, "ERROR") == 0;
        struct wide *out = app->applying && app->panel && error
            ? &app->setting_error : app_new_message(app, error ? L"Error" : L"Tool");
        if (!out || !wide_append_utf8(out, wire, size)) return false;
        app->assistant = SIZE_MAX;
        app->status = error ? L"Backend error" : L"Tool activity";
    } else return false;
    app->redraw = true;
    return true;
}

static bool on_frame(void *context, char *line, size_t length)
{
    return receive_frame(context, line, length);
}

bool session_read(struct app *app)
{
    return child_read(&app->child, on_frame, app);
}

static bool session_spawn(struct app *app)
{
    struct model *model = &app->models[app->active];
    char *argv[] = {app->python, "-u", app->session, "--binary", model->binary, "--model", model->directory,
                    "--workspace", app->workspace, NULL};
    if (!child_spawn(&app->child, argv)) {
        app_notice(app, L"Could not start the backend. Use /reset to try again.");
        app->status = L"Backend unavailable";
        return false;
    }
    app->status = L"Starting session";
    app->redraw = true;
    return true;
}

void session_stop(struct app *app)
{
    app_clear_confirmation(app);
    app->ready = app->busy = app->applying = false;
    app->stop = STOP_NONE;
    if (child_request_close(&app->child)) {
        app->status = L"Closing session";
        app->redraw = true;
    }
}

static void session_finish(struct app *app)
{
    bool expected, failed;
    if (!child_finish(&app->child, &expected, &failed)) return;
    app_clear_confirmation(app);
    app->ready = app->busy = app->applying = false;
    app->assistant = SIZE_MAX;
    if (!expected) {
        app_notice(app, failed ? L"Backend stopped with an error. Use /reset to open a new session."
                               : L"Backend disconnected. Use /reset to open a new session.");
        app->status = L"Disconnected";
    }
    app->redraw = true;
}

enum { STOP_GRACE_MS = 4000 };

void session_stop_turn(struct app *app)
{
    if (app->stop != STOP_NONE || !app->busy || app->applying) return;
    app->stop = STOP_WANTED;
    app->stop_deadline = clock_ms() + STOP_GRACE_MS;
    app->status = L"Stopping…";
    app->redraw = true;
}

// Sends STOP once the pipe is free. A pending tool confirmation is declined first, so the backend is not left waiting.
static void advance_stop(struct app *app)
{
    if (app->stop == STOP_NONE) return;
    if (clock_ms() >= app->stop_deadline) {
        session_cancel(app);
        return;
    }
    if (app->stop != STOP_WANTED || app->child.send.len) return;
    if (app->confirm) app_answer_confirmation(app, false);
    else if (child_enqueue(&app->child, "STOP", "", 0)) app->stop = STOP_SENT;
    app->status = L"Stopping…";
}

int session_timeout(const struct app *app)
{
    if (app->stop == STOP_NONE) return -1;
    const int64_t left = app->stop_deadline - clock_ms();
    return left < 0 ? 0 : (int)left;
}

void session_tick(struct app *app)
{
    advance_stop(app);
    app_flush_settings(app);
    if (app->child.pid > 0 && child_tick(&app->child)) session_finish(app);
    if (app->child.pid <= 0 && app->pending >= 0 && !app->quit) {
        app->active = app->pending;
        app->pending = -1;
        (void)session_spawn(app);
    }
}

void session_select_model(struct app *app, int index, const wchar_t *message)
{
    session_stop(app);
    app_clear_chat(app);
    app->pending = index;
    app->picker = false;
    if (message) app_notice(app, message);
    app->redraw = true;
}

void session_cancel(struct app *app)
{
    session_stop(app);
    app->assistant = SIZE_MAX;
    app->context_used = app->context_limit = 0;
    app->pending = app->active;
    app_notice(app, L"Request cancelled. Text above is kept. The model starts a new session without that history.");
}
