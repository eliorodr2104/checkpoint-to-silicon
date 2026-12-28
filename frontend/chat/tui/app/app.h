// Application state. Views read it and call the app_* and session_* functions to change it.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

#include "backend/child.h"
#include "core/buffer.h"
#include "core/limits.h"
#include "model/catalog.h"
#include "model/history.h"
#include "model/message.h"
#include "model/settings.h"
#include "model/status.h"

struct app {
    // Catalog and backend session
    struct model *models;
    size_t model_count, selected;
    int active, pending;
    char *python, *session, *workspace;
    struct child child;

    // Transcript
    struct message *messages;
    size_t count, capacity, assistant;
    size_t turn_first;              // first message of the running turn
    size_t tool_owner, tool_index;  // the tool call that runs now (message, call), tool_owner SIZE_MAX if none

    // Prompt, status line and scrolling
    struct wide prompt, label, workspace_label, workspace_short;  // the short one starts with ~ inside $HOME
    struct history history;  // sent prompts, recalled with Up and Down on the first or last row
    struct wide killed;      // text removed by Ctrl-K, Ctrl-U, Ctrl-W and Alt-D, put back by Ctrl-Y
    bool prompt_selected;    // select all: the whole prompt, replaced by the next key typed
    size_t cursor, top, shown, history_rows, prompt_top;  // prompt_top: first visible composer row
    size_t help_top, suggestion;

    // Settings sheet
    struct settings settings;
    struct setting_queue queue;  // backend settings chosen while a request was running
    enum setting_page page;
    bool panel, editing, applying, replace_value;
    enum setting field;
    size_t level;
    char value[32];
    struct wide setting_error;
    uint64_t context_used, context_limit;
    struct status readings;  // speed, runtime facts and the machine, for the status line
    int64_t next_sample;  // clock_ms() of the next machine sample

    // Stopping the running reply: the STOP frame is queued, then the backend has STOP_GRACE_MS to end the turn
    enum stop_state { STOP_NONE, STOP_WANTED, STOP_SENT } stop;
    int64_t stop_deadline;
    int64_t turn_start;  // clock_ms() when the running request was sent, for the seconds in the status line

    // Screen and turn state
    bool picker, quit, ready, busy, follow, redraw, confirm, discard_input;
    bool pasting, paste_ok, paste_cr;
    struct wide paste_buf;
    bool show_reasoning, show_tools, help, status_open, dismiss_suggestions;

    // Command palette (Ctrl-P): what was typed into it and the highlighted entry
    bool palette;
    struct wide palette_query;
    size_t palette_selected;
    char nonce[NONCE_MAX + 1];
    const wchar_t *status;
};

// argv is the launcher's command line: python, session script, workspace, then (label, binary, directory) triples.
bool app_init(struct app *app, int argc, char **argv);
void app_free(struct app *app);

void app_clear_confirmation(struct app *app);
// Resets the conversation, prompt and settings. The model catalog and the backend are untouched.
void app_clear_chat(struct app *app);
void app_clear_prompt(struct app *app);
// Marks the backend busy with a request that was just queued, until its DONE.
void app_begin_request(struct app *app, const wchar_t *status);

// Appends an empty message and returns its text, or NULL on allocation failure.
struct wide *app_new_message(struct app *app, const wchar_t *role);
// Returns the assistant message that text goes to, creating it on first use. After tool calls it is a new message
// that continues the turn, so text stays below the calls that came before it.
struct message *app_assistant_message(struct app *app);
// The message that holds the tool calls of the running turn: the latest assistant message, created if needed.
struct message *app_turn_message(struct app *app);
// The tool call that runs now, or NULL.
struct tool_call *app_running_tool(struct app *app);
// Ends the running tool call, if any, with state.
void app_finish_tool(struct app *app, enum tool_state state);
// Adds a System message to the transcript.
void app_notice(struct app *app, const wchar_t *message);
