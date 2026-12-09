#include "core/platform.h"
#include "app/actions.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "app/app.h"
#include "app/session.h"

void app_open_help(struct app *app)
{
    app->help = true;
    app->help_top = 0;
}

void app_open_settings(struct app *app, int field)
{
    if (!app->ready || app->busy || !app->settings.native_context) {
        app_notice(app, app->busy ? L"Settings can be changed between turns." : L"Session settings are unavailable.");
        return;
    }
    app->panel = true;
    app->picker = false;
    app->experiments = field == EXPERIMENTS_OVERVIEW || setting_is_experiment(field);
    if (field == EXPERIMENTS_OVERVIEW) {
        app->field = QSA_INDEX;
        while (app->field < SETTING_COUNT - 1 && !app->settings.modes[app->field].current[0]) app->field++;
    } else app->field = field < 0 ? (app->settings.modes[EFFORT].count ? EFFORT : RAM) : (enum setting)field;
    app->editing = field >= 0 && (!setting_has_modes(field) || app->settings.modes[field].count) && (field != RAM || app->settings.max_gib);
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

bool app_apply_setting(struct app *app, const char *value)
{
    char setting[80];
    int length = snprintf(setting, sizeof(setting), "%s %s", setting_keys[app->field], value);
    if (!*value || length < 0 || (size_t)length >= sizeof(setting) ||
        !child_enqueue(&app->child, "SET", setting, (size_t)length)) return false;
    app->applying = app->busy = true;
    app->editing = false;
    app->status = L"Applying settings…";
    wide_clear(&app->setting_error);
    return true;
}

void app_answer_confirmation(struct app *app, bool yes)
{
    if (!child_enqueue(&app->child, yes ? "YES" : "NO", app->nonce, strlen(app->nonce))) return;
    app_clear_confirmation(app);
    app->status = L"Waiting for backend";
}

void app_submit_prompt(struct app *app)
{
    const wchar_t *prompt = app->prompt.data;
    if (!prompt || !app->prompt.len) return;
    if (!wcscmp(prompt, L"/settings")) {
        app_clear_prompt(app);
        app_open_settings(app, SETTINGS_OVERVIEW);
        return;
    }
    if (!wcscmp(prompt, L"/experiments")) {
        app_clear_prompt(app);
        app_open_settings(app, EXPERIMENTS_OVERVIEW);
        return;
    }
    for (int i = 0; i < SETTING_COUNT && prompt[0] == L'/'; i++) {
        wchar_t command[20];
        int n = swprintf(command, 20, L"/%hs", setting_keys[i]);
        if (n <= 0 || wcsncmp(prompt, command, (size_t)n) || (prompt[n] && prompt[n] != L' ')) continue;
        const wchar_t *arg = prompt + n;
        while (*arg == L' ') arg++;
        app_open_settings(app, i);
        if (*arg && app->panel) {
            char value[32];
            size_t len = wcstombs(value, arg, sizeof(value));
            if (len < sizeof(value) && (!setting_has_modes(i) || app->settings.modes[i].count)) (void)app_apply_setting(app, value);
            else {
                app->editing = false;
                const wchar_t *error = L"This setting value is unavailable.";
                (void)wide_append(&app->setting_error, error, wcslen(error));
            }
        }
        app_clear_prompt(app);
        return;
    }
    if (!wcscmp(prompt, L"/models")) {
        app->selected = (size_t)app->active;
        app->picker = true;
        app_clear_prompt(app);
        return;
    }
    if (!wcscmp(prompt, L"/reset")) {
        session_select_model(app, app->active, L"Reset opened a new session.");
        return;
    }
    if (!wcscmp(prompt, L"/quit")) {
        app->quit = true;
        return;
    }
    if (!wcscmp(prompt, L"/think") || !wcscmp(prompt, L"/help")) {
        if (!wcscmp(prompt, L"/think")) app->show_reasoning = !app->show_reasoning;
        else app_open_help(app);
        app_clear_prompt(app);
        return;
    }
    if (!app->ready || app->busy) return;
    mbstate_t state = {0};
    const wchar_t *start = prompt;
    size_t bytes = wcsrtombs(NULL, &start, 0, &state);
    if (bytes == (size_t)-1 || !bytes) return;
    if (bytes > MAX_PROMPT) {
        app->status = L"Prompt exceeds 64 KiB in UTF-8";
        return;
    }
    char *encoded = malloc(bytes + 1);
    struct wide *message = NULL;
    if (encoded) {
        memset(&state, 0, sizeof(state));
        start = prompt;
        if (wcsrtombs(encoded, &start, bytes + 1, &state) == bytes && child_enqueue(&app->child, "SEND", encoded, bytes))
            message = app_new_message(app, L"You");
        free(encoded);
    }
    if (!message || !wide_append(message, prompt, app->prompt.len)) {
        app_notice(app, L"Could not prepare the prompt. Use /reset to start a new session.");
        session_stop(app);
        return;
    }
    app->assistant = SIZE_MAX;
    app->busy = app->follow = true;
    app->status = L"Processing prompt…";
    app_clear_prompt(app);
}
