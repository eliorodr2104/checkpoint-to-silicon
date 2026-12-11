#include "core/platform.h"
#include "app/app.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// The workspace for the header: "~" replaces the home folder.
static bool short_path(struct app *app)
{
    const char *home = getenv("HOME"), *path = app->workspace;
    const size_t length = home ? strlen(home) : 0;
    const bool inside = length > 1 && !strncmp(path, home, length) && (!path[length] || path[length] == '/');
    if (inside) {
        path += length;
        if (!wide_append(&app->workspace_short, L"~", 1)) return false;
    }
    return wide_append_utf8(&app->workspace_short, path, strlen(path));
}

bool app_init(struct app *app, int argc, char **argv)
{
    const size_t count = (size_t)(argc - 4) / 3;
    *app = (struct app){.model_count = count, .active = -1, .pending = 0, .python = argv[1], .session = argv[2],
                        .workspace = argv[3], .child = CHILD_NONE,
                        .assistant = SIZE_MAX,
                        .follow = true, .redraw = true, .status = L"Choose a model"};
    settings_init_local(&app->settings);
    app->models = calloc(count, sizeof(*app->models));
    if (!app->models) return false;
    for (size_t i = 0; i < count; i++) {
        char **entry = argv + 4 + i * 3;
        if (!wide_append_utf8(&app->models[i].label, entry[0], strlen(entry[0]))) return false;
        app->models[i].binary = entry[1];
        app->models[i].directory = entry[2];
    }
    if (!wide_append_utf8(&app->workspace_label, app->workspace, strlen(app->workspace))) return false;
    return short_path(app);
}

void app_free(struct app *app)
{
    app_clear_chat(app);
    free(app->messages);
    free(app->prompt.data);
    free(app->killed.data);
    history_free(&app->history);
    free(app->label.data);
    free(app->setting_error.data);
    free(app->workspace_label.data);
    free(app->workspace_short.data);
    for (size_t i = 0; i < app->model_count; i++) free(app->models[i].label.data);
    free(app->models);
}

void app_clear_confirmation(struct app *app)
{
    app->confirm = false;
    app->nonce[0] = '\0';
}

void app_clear_prompt(struct app *app)
{
    wide_clear(&app->prompt);
    app->cursor = 0;
    app->prompt_selected = false;
}

void app_clear_chat(struct app *app)
{
    for (size_t i = 0; i < app->count; i++) {
        free(app->messages[i].text.data);
        free(app->messages[i].thought.data);
    }
    app->panel = app->editing = app->applying = false;
    settings_reset_backend(&app->settings);
    app->queue = (struct setting_queue){0};
    wide_clear(&app->setting_error);
    app->count = 0;
    app->assistant = SIZE_MAX;
    app->top = 0;
    app->follow = true;
    app->busy = false;
    app->stop = STOP_NONE;
    app->help = false;
    app->context_limit = 0;
    app_clear_prompt(app);
    wide_clear(&app->label);
    app_clear_confirmation(app);
}

struct wide *app_new_message(struct app *app, const wchar_t *role)
{
    struct message *items = array_grow(app->messages, &app->capacity, app->count + 1, sizeof(*items));
    if (!items) return NULL;
    app->messages = items;
    items[app->count] = (struct message){.role = role};
    return &items[app->count++].text;
}

struct message *app_assistant_message(struct app *app)
{
    if (app->assistant == SIZE_MAX) {
        if (!app_new_message(app, L"Assistant")) return NULL;
        app->assistant = app->count - 1;
    }
    return &app->messages[app->assistant];
}

void app_notice(struct app *app, const wchar_t *message)
{
    struct wide *out = app_new_message(app, L"System");
    if (!out || !wide_append(out, message, wcslen(message))) app->status = L"Out of memory";
    app->redraw = true;
}
