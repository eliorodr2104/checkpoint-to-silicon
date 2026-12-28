#include "core/platform.h"
#include "app/session.h"

#include <stdint.h>
#include <string.h>

#include "app/actions.h"
#include "app/app.h"
#include "model/command.h"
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

// TOOL "name<TAB>short arguments". session.py writes "Workspace tool name", which reads the same without the prefix.
static bool start_tool(struct app *app, const char *wire, size_t size)
{
    static const char legacy[] = "Workspace tool ";
    if (size >= sizeof(legacy) - 1 && !memcmp(wire, legacy, sizeof(legacy) - 1)) {
        wire += sizeof(legacy) - 1;
        size -= sizeof(legacy) - 1;
    }
    const char *tab = memchr(wire, '\t', size);
    const size_t name = tab ? (size_t)(tab - wire) : size;
    struct message *msg = name ? app_turn_message(app) : NULL;
    struct tool_call *call = msg ? message_add_tool(msg, clock_ms()) : NULL;
    if (!call || !wide_append_utf8(&call->name, wire, name) || (tab && !wide_append_utf8(&call->args, tab + 1, size - name - 1)))
        return false;
    app->tool_owner = (size_t)(msg - app->messages);
    app->tool_index = msg->tool_count - 1;
    app->status = L"Running a tool";
    return true;
}

// TOOLEND "ok", "error" or "declined". Optional: any later frame ends a running call as done.
static bool end_tool(struct app *app, const char *wire, size_t size)
{
    static const struct { const char *word; enum tool_state state; } states[] = {
        {"ok", TOOL_DONE}, {"error", TOOL_FAILED}, {"declined", TOOL_DECLINED}};
    if (!app_running_tool(app)) return false;
    for (size_t i = 0; i < sizeof(states) / sizeof(*states); i++) {
        if (strlen(states[i].word) != size || memcmp(states[i].word, wire, size)) continue;
        app_finish_tool(app, states[i].state);
        app->status = L"Processing prompt…";  // the model reads the result
        return true;
    }
    return false;
}

// The preview of a confirmation has lines of its own: output can come before it, and the result comes after it.
static bool end_line(struct wide *output)
{
    return !output->len || output->data[output->len - 1] == L'\n' || wide_append(output, L"\n", 1);
}

// CONFIRM "nonce\npreview": the running call waits for the user, with the preview as its output.
static bool ask_confirmation(struct app *app, const char *wire, size_t size)
{
    const char *boundary = memchr(wire, '\n', size);
    if (!app->ready || !app->busy || app->confirm || !boundary || boundary == wire) return false;
    const size_t nonce_size = (size_t)(boundary - wire);
    if (nonce_size > NONCE_MAX) return false;
    for (size_t i = 0; i < nonce_size; i++)
        if ((unsigned char)wire[i] < 32 || (unsigned char)wire[i] >= 127) return false;
    memcpy(app->nonce, wire, nonce_size);
    app->nonce[nonce_size] = '\0';
    if (!app_running_tool(app) && !start_tool(app, "action", 6)) return false;
    struct tool_call *call = app_running_tool(app);
    call->state = TOOL_WAITING;
    if (!end_line(&call->output) || !wide_append_utf8(&call->output, boundary + 1, size - nonce_size - 1) ||
        !end_line(&call->output)) return false;
    app->confirm = app->discard_input = app->follow = true;
    app->panel = app->editing = app->picker = app->palette = app->help = app->status_open = false;
    app->status = L"Waiting for confirmation";
    return true;
}

// STATS after a reply becomes the footnote of the turn. The STATUS behind it has the numbers, and what that one leaves
// out is not known: the numbers of the reply before must not stand in for it.
static bool record_stats(struct app *app, const char *wire, size_t size)
{
    status_forget(&app->readings);
    const bool answered = app->count > app->turn_first && !wcscmp(app->messages[app->count - 1].role, L"Assistant");
    struct wide *out = answered ? &app->messages[app->count - 1].stats : app_new_message(app, L"Performance");
    return size && out && wide_append_utf8(out, wire, size);
}

// Frames that only report state. Any other frame means the backend moved past a running tool call.
static bool is_report(const char *verb)
{
    return !strcmp(verb, "SETTINGS") || !strcmp(verb, "CONTEXT") || !strcmp(verb, "STATUS") || !strcmp(verb, "CONFIRM") ||
           !strcmp(verb, "TOOLOUT") || !strcmp(verb, "TOOLEND") || !strcmp(verb, "COMMANDS");
}

// Applies one frame to the app state. Returns false if it is malformed or arrives in the wrong state.
static bool receive_frame(struct app *app, char *line, size_t length)
{
    char *verb, *wire;
    size_t size;
    if (!wire_decode(line, length, &verb, &wire, &size)) return false;
    if (!is_report(verb)) app_finish_tool(app, strcmp(verb, "ERROR") ? TOOL_DONE : TOOL_FAILED);
    if (!strcmp(verb, "READY")) {
        wide_clear(&app->label);
        if (!wide_append_utf8(&app->label, wire, size)) return false;
        app->ready = true;
        app->status = L"Ready";
        (void)command_set_plugins("", 0);  // a new backend sends its own
    } else if (!strcmp(verb, "COMMANDS")) {
        if (!command_set_plugins(wire, size)) return false;
    } else if (!strcmp(verb, "SETTINGS")) {
        if (!settings_parse(&app->settings, wire, size)) return false;
    } else if (!strcmp(verb, "CONTEXT")) {
        if (!read_context(app, wire, size)) return false;
    } else if (!strcmp(verb, "DONE")) {
        if (size) return false;
        app->assistant = SIZE_MAX;
        app->busy = app->applying = app->readings.live = false;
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
        if (!record_stats(app, wire, size)) return false;
    } else if (!strcmp(verb, "STATUS")) {
        if (!status_parse(&app->readings, wire, size)) return false;
    } else if (!strcmp(verb, "THINK")) {
        app->status = L"Thinking…";
        struct message *msg = app_assistant_message(app);
        if (!msg || !wide_append_utf8(&msg->thought, wire, size)) return false;
        msg->has_thought = true;
    } else if (!strcmp(verb, "CONFIRM")) {
        if (!ask_confirmation(app, wire, size)) return false;
    } else if (!strcmp(verb, "TOOL")) {
        if (!app->busy || !start_tool(app, wire, size)) return false;
    } else if (!strcmp(verb, "TOOLOUT")) {
        struct tool_call *call = app_running_tool(app);
        if (!call || !wide_append_utf8(&call->output, wire, size)) return false;
    } else if (!strcmp(verb, "TOOLEND")) {
        if (!end_tool(app, wire, size)) return false;
    } else if (!strcmp(verb, "ERROR")) {
        struct wide *out = app->applying && app->panel ? &app->setting_error : app_new_message(app, L"Error");
        if (!out || !wide_append_utf8(out, wire, size)) return false;
        app->assistant = SIZE_MAX;
        app->status = L"Backend error";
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
    char why[CHILD_ERRORS + 1];
    if (!child_finish(&app->child, &expected, &failed, why)) return;
    app_finish_tool(app, TOOL_FAILED);
    app_clear_confirmation(app);
    app->ready = app->busy = app->applying = app->readings.live = false;
    app->stop = STOP_NONE;
    app->assistant = SIZE_MAX;
    if (!expected) {
        const wchar_t *what = failed ? L"Backend stopped with an error. Use /reset to open a new session."
                                     : L"Backend disconnected. Use /reset to open a new session.";
        struct wide *notice = app_new_message(app, L"System");
        if (notice && wide_append(notice, what, wcslen(what)) && *why && wide_append(notice, L"\n", 1))
            (void)wide_append_utf8(notice, why, strlen(why));
    }
    app->status = L"Disconnected";  // a session that is about to start says so itself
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

void session_new(struct app *app)
{
    if (!app->ready || app->busy || !settings_queue_empty(&app->queue) || !child_enqueue(&app->child, "NEW", "", 0)) {
        session_select_model(app, app->pending >= 0 ? app->pending : app->active, L"New conversation.");
        return;
    }
    app_clear_chat(app);
    app_notice(app, L"New conversation.");
    app_begin_request(app, L"Starting the conversation…");
    app->applying = true;
}

void session_cancel(struct app *app)
{
    session_stop(app);
    status_forget(&app->readings);
    app->assistant = SIZE_MAX;
    app->context_used = app->context_limit = 0;
    app->pending = app->active;
    app_notice(app, L"Request cancelled. Text above is kept. The model starts a new session without that history.");
}
