#include "core/platform.h"
#include "app/actions.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "app/app.h"
#include "app/session.h"
#include "core/clipboard.h"
#include "core/sys.h"
#include "model/command.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"

void app_open_help(struct app *app)
{
    app->help = true;
    app->status_open = false;
    app->help_top = 0;
}

static enum setting first_field(const struct app *app, enum setting_page page)
{
    enum setting field = page == PAGE_MODEL ? EFFORT : page == PAGE_EXPERIMENTS ? QSA_INDEX : THEME;
    while (!setting_available(&app->settings, field) && setting_page(field + 1) == page) field++;
    return field;
}

void app_open_settings(struct app *app, int field)
{
    const enum setting_page page = field == EXPERIMENTS_OVERVIEW ? PAGE_EXPERIMENTS : field == INTERFACE_OVERVIEW ? PAGE_INTERFACE
                                 : field < 0 ? PAGE_MODEL : setting_page(field);
    if (page != PAGE_INTERFACE && (!app->ready || !app->settings.native_context)) {
        app_notice(app, L"Session settings are unavailable.");
        return;
    }
    app->panel = true;
    app->picker = false;
    app->page = page;
    app->field = field < 0 ? first_field(app, page) : (enum setting)field;
    app->editing = field >= 0 && setting_editable(&app->settings, field);
    const struct setting_modes *m = &app->settings.modes[app->field];
    app->level = 0;
    while (app->level + 1 < m->count && strcmp(m->levels[app->level], m->current))
        app->level++;
    if (app->field == RAM)
        snprintf(app->value, sizeof(app->value), "%ju", (uintmax_t)(app->settings.ram_bytes >> 30));
    else if (app->field == OUTPUT)
        snprintf(app->value, sizeof(app->value), "%ju", (uintmax_t)app->settings.output);
    else
        snprintf(app->value, sizeof(app->value), "%ju", (uintmax_t)app->settings.context);
    app->replace_value = true;
    wide_clear(&app->setting_error);
}

static void reject_setting(struct app *app)
{
    const wchar_t *error = L"This setting value is unavailable.";
    app->editing = false;
    wide_clear(&app->setting_error);
    (void)wide_append(&app->setting_error, error, wcslen(error));
}

static bool has_level(const struct setting_modes *modes, const char *value)
{
    for (size_t i = 0; i < modes->count; i++)
        if (!strcmp(modes->levels[i], value)) return true;
    return false;
}

void app_toggle_reasoning(struct app *app)
{
    (void)app_apply_setting(app, REASONING, app->show_reasoning ? "hide" : "show");
}

// Interface settings never reach the backend, so they apply whatever the backend is doing.
static bool apply_local(struct app *app, enum setting field, const char *value)
{
    struct setting_modes *modes = &app->settings.modes[field];
    if (!has_level(modes, value)) return false;
    snprintf(modes->current, sizeof(modes->current), "%s", value);
    if (field == THEME) (void)theme_apply(value);
    else if (field == REASONING) app->show_reasoning = !strcmp(value, "show");
    else if (field == MOUSE) terminal_set_mouse(!strcmp(value, "on"));
    return true;
}

bool app_apply_setting(struct app *app, enum setting field, const char *value)
{
    if (!*value) return false;
    app->editing = false;
    wide_clear(&app->setting_error);
    if (setting_is_local(field)) {
        if (apply_local(app, field, value)) return true;
        reject_setting(app);
        return false;
    }
    if (strlen(value) >= sizeof(app->queue.value[field])) return false;
    settings_queue_put(&app->queue, field, value);
    app_flush_settings(app);
    return true;
}

void app_flush_settings(struct app *app)
{
    enum setting field;
    char value[32], setting[80];
    if (!app->ready || app->busy || app->child.send.len || settings_queue_empty(&app->queue)) return;
    (void)settings_queue_take(&app->queue, &field, value);
    const int length = snprintf(setting, sizeof(setting), "%s %s", setting_keys[field], value);
    if (!child_enqueue(&app->child, "SET", setting, (size_t)length)) {
        settings_queue_put(&app->queue, field, value);
        return;
    }
    app->applying = app->busy = true;
    app->status = L"Applying settings…";
}

void app_answer_confirmation(struct app *app, bool yes)
{
    if (!child_enqueue(&app->child, yes ? "YES" : "NO", app->nonce, strlen(app->nonce))) return;
    // The call stays the running one either way: the backend still sends its result and its end.
    struct tool_call *call = app_running_tool(app);
    if (call && yes) call->state = TOOL_RUNNING;
    else if (call) tool_call_finish(call, TOOL_DECLINED, clock_ms());
    app_clear_confirmation(app);
    app->status = L"Waiting for backend";
}

static void run_setting_command(struct app *app, enum setting field, const wchar_t *argument)
{
    app_open_settings(app, field);
    if (*argument && app->panel) {
        char value[32];
        size_t length = wcstombs(value, argument, sizeof(value));
        while (length < sizeof(value) && length && value[length - 1] == ' ') value[--length] = '\0';
        if (length >= sizeof(value) || !setting_editable(&app->settings, field)) reject_setting(app);
        else (void)app_apply_setting(app, field, value);
    }
}

// Puts the text of the latest assistant message on the clipboard and says so.
static void copy_last_answer(struct app *app)
{
    size_t at = app->count;
    while (at && wcscmp(app->messages[at - 1].role, L"Assistant")) at--;
    size_t bytes = 0;
    char *encoded = at ? wide_to_utf8(app->messages[at - 1].text.data, app->messages[at - 1].text.len, &bytes) : NULL;
    if (!bytes) { app_notice(app, L"There is no answer to copy yet."); return; }
    const bool copied = encoded && clipboard_copy(encoded, bytes);
    free(encoded);
    app_notice(app, copied ? L"Copied the last answer." : L"Could not copy the answer.");
}

// Asks the backend to summarize the conversation so far, with optional instructions for the summary.
static void compact(struct app *app, const wchar_t *instructions)
{
    if (!app->ready || app->busy) {
        app_notice(app, app->busy ? L"Wait for the reply to end, then /compact." : L"There is no session to compact.");
        return;
    }
    size_t bytes = 0;
    char *encoded = wide_to_utf8(instructions, wcslen(instructions), &bytes);
    const bool queued = child_enqueue(&app->child, "COMPACT", encoded ? encoded : "", encoded ? bytes : 0);
    free(encoded);
    if (!queued) return;
    app->assistant = SIZE_MAX;
    app->turn_first = app->count;
    app->busy = true;
    app->turn_start = clock_ms();
    app->status = L"Compacting…";
}

void app_run_command(struct app *app, const struct command *command, const wchar_t *argument)
{
    switch (command->kind) {
    case CMD_SETTINGS: app_open_settings(app, SETTINGS_OVERVIEW); break;
    case CMD_EXPERIMENTS: app_open_settings(app, EXPERIMENTS_OVERVIEW); break;
    case CMD_INTERFACE: app_open_settings(app, INTERFACE_OVERVIEW); break;
    case CMD_SETTING: run_setting_command(app, (enum setting)command->setting, argument); break;
    case CMD_MODELS:
        app->selected = app->active >= 0 ? (size_t)app->active : 0;
        app->picker = true;
        break;
    case CMD_COPY: copy_last_answer(app); break;
    case CMD_COMPACT: compact(app, argument); break;
    case CMD_PROMPT:  // from the palette: put it in the prompt, so its arguments can follow
        wide_clear(&app->prompt);
        if (wide_append(&app->prompt, command->name, wcslen(command->name)) && wide_append(&app->prompt, L" ", 1))
            app->cursor = app->prompt.len;
        else app->cursor = app->prompt.len = 0;
        break;
    case CMD_NEW: {
        // A new session clears the chat; a draft in the prompt (from the palette) stays.
        struct wide draft = app->prompt;
        const size_t cursor = app->cursor;
        app->prompt = (struct wide){0};
        session_select_model(app, app->active, L"New conversation.");
        app_clear_prompt(app);
        free(app->prompt.data);
        app->prompt = draft;
        app->cursor = cursor;
        break;
    }
    case CMD_QUIT: app->quit = true; break;
    case CMD_THINK: app_toggle_reasoning(app); break;
    case CMD_TOOLS: app->show_tools = !app->show_tools; break;
    case CMD_STATUS: app->status_open = true; break;
    case CMD_HELP: app_open_help(app); break;
    }
}

enum send_result { SEND_SKIPPED, SEND_QUEUED, SEND_FAILED };

// Encodes the prompt as UTF-8 and queues it for the backend.
static enum send_result send_prompt(struct app *app)
{
    size_t bytes;
    char *encoded = wide_to_utf8(app->prompt.data, app->prompt.len, &bytes);
    if (!encoded && !bytes) return SEND_SKIPPED;
    if (bytes > MAX_PROMPT) {
        free(encoded);
        app->status = L"Prompt exceeds 64 KiB in UTF-8";
        return SEND_SKIPPED;
    }
    struct wide *message = NULL;
    if (encoded && child_enqueue(&app->child, "SEND", encoded, bytes)) message = app_new_message(app, L"You");
    free(encoded);
    return message && wide_append(message, app->prompt.data, app->prompt.len) ? SEND_QUEUED : SEND_FAILED;
}

void app_submit_prompt(struct app *app)
{
    if (!app->prompt.data || !app->prompt.len) return;
    struct command_call call;
    if (command_parse(app->prompt.data, &call) && call.command->kind != CMD_PROMPT) {
        (void)history_add(&app->history, &app->prompt);
        // The argument points into the prompt, which the command may clear: run it on a copy.
        struct wide line = {0};
        if (!wide_append(&line, app->prompt.data, app->prompt.len)) return;
        app_clear_prompt(app);
        (void)command_parse(line.data, &call);
        app_run_command(app, call.command, call.argument);
        free(line.data);
        return;
    }
    if (!app->ready || app->busy) return;
    const enum send_result sent = send_prompt(app);
    if (sent == SEND_SKIPPED) return;
    if (sent == SEND_FAILED) {
        app_notice(app, L"Could not prepare the prompt. Use /reset to start a new session.");
        session_stop(app);
        return;
    }
    app->assistant = SIZE_MAX;
    app->turn_first = app->count;
    app->busy = app->follow = true;
    app->turn_start = clock_ms();
    app->status = L"Processing prompt…";
    (void)history_add(&app->history, &app->prompt);
    app_clear_prompt(app);
}
