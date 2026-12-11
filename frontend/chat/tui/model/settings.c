#include "core/platform.h"
#include "model/settings.h"

#include <stdio.h>
#include <string.h>

#include "core/text.h"

const char *const setting_keys[SETTING_COUNT] = {
    "effort", "ram", "context", "output", "qsa", "kv", "borrow", "scheduler", "ple", "draft",
    "theme", "reasoning", "mouse"
};
const wchar_t *const setting_names[SETTING_COUNT] = {
    L"Reasoning effort", L"RAM budget", L"Context window", L"Tokens per generation", L"QSA index",
    L"KV cache", L"Expert borrowing", L"Expert scheduler", L"PLE read-ahead", L"Draft decoding",
    L"Theme", L"Reasoning view", L"Mouse"
};

static void set_modes(struct setting_modes *m, const char *current, const char *levels)
{
    char list[64];
    snprintf(list, sizeof(list), "%s", levels);
    *m = (struct setting_modes){0};
    snprintf(m->current, sizeof(m->current), "%s", current);
    for (char *next = list, *name; (name = strsep(&next, ",")) != NULL; m->count++)
        snprintf(m->levels[m->count], sizeof(m->levels[0]), "%s", name);
}

void settings_init_local(struct settings *settings)
{
    set_modes(&settings->modes[THEME], "terminal", "terminal,dark,light");  // the themes in views/shared/theme.c
    set_modes(&settings->modes[REASONING], "hide", "hide,show");
    set_modes(&settings->modes[MOUSE], "on", "on,off");
}

void settings_reset_backend(struct settings *settings)
{
    struct settings fresh = {0};
    for (int field = BACKEND_SETTING_COUNT; field < SETTING_COUNT; field++) fresh.modes[field] = settings->modes[field];
    *settings = fresh;
}

bool setting_available(const struct settings *settings, int field)
{
    if (field == EFFORT) return settings->modes[EFFORT].count > 0;
    return !setting_is_experiment(field) || settings->modes[field].current[0];
}

bool setting_editable(const struct settings *settings, int field)
{
    if (setting_has_modes(field)) return settings->modes[field].count > 0;
    return field != RAM || settings->max_gib;
}

void settings_queue_put(struct setting_queue *queue, enum setting field, const char *value)
{
    snprintf(queue->value[field], sizeof(queue->value[field]), "%s", value);
    queue->has[field] = true;
}

bool settings_queue_take(struct setting_queue *queue, enum setting *field, char *value)
{
    for (enum setting i = 0; i < SETTING_COUNT; i++) {
        if (!queue->has[i]) continue;
        *field = i;
        memcpy(value, queue->value[i], sizeof(queue->value[i]));
        queue->has[i] = false;
        return true;
    }
    return false;
}

bool settings_queue_empty(const struct setting_queue *queue)
{
    for (enum setting i = 0; i < SETTING_COUNT; i++)
        if (queue->has[i]) return false;
    return true;
}

static bool parse_modes(struct setting_modes *m, const char **at)
{
    char levels[256];
    int n = 0;
    if (sscanf(*at, "%15[a-z0-9-] %255[a-z0-9,-]%n", m->current, levels, &n) != 2) return false;
    *at += n;
    if (!strcmp(levels, "-")) return true;
    bool found = false;
    char *next = levels, *name;
    while ((name = strsep(&next, ",")) != NULL) {
        if (!*name || strlen(name) >= sizeof(m->levels[0]) || m->count >= 16) return false;
        strcpy(m->levels[m->count++], name);
        found |= !strcmp(name, m->current);
    }
    return found;
}

bool settings_parse(struct settings *out, char *wire, size_t size)
{
    struct settings cfg = {0};
    for (int field = BACKEND_SETTING_COUNT; field < SETTING_COUNT; field++) cfg.modes[field] = out->modes[field];
    wire[size] = '\0';
    if (memchr(wire, '\0', size) || strncmp(wire, "effort ", 7)) return false;
    const char *p = wire + 7, *end = wire + size;
    if (!parse_modes(&cfg.modes[EFFORT], &p) ||
        (!cfg.modes[EFFORT].count && strcmp(cfg.modes[EFFORT].current, "-"))) return false;
    if (strncmp(p, "\nram ", 5)) return false;
    p += 5;
    if (!parse_count(&p, end, &cfg.ram_bytes) || p == end || *p++ != ' ' ||
        !parse_count(&p, end, &cfg.max_gib) || strncmp(p, "\ncontext ", 9)) return false;
    p += 9;
    if (!parse_count(&p, end, &cfg.context) || p == end || *p++ != ' ' ||
        !parse_count(&p, end, &cfg.native_context) || strncmp(p, "\noutput ", 8) || !cfg.context ||
        cfg.context > cfg.native_context) return false;
    p += 8;
    if (!parse_count(&p, end, &cfg.output) || !cfg.output || cfg.output > cfg.native_context) return false;
    while (p < end) {
        if (*p++ != '\n') return false;
        const char *separator = strchr(p, ' ');
        if (!separator) return false;
        const size_t length = (size_t)(separator - p);
        enum setting field = QSA_INDEX;
        for (; field < BACKEND_SETTING_COUNT; field++)
            if (strlen(setting_keys[field]) == length && !strncmp(p, setting_keys[field], length)) break;
        if (field == BACKEND_SETTING_COUNT) return false;
        p = separator + 1;
        if (cfg.modes[field].current[0] || !parse_modes(&cfg.modes[field], &p)) return false;
    }
    *out = cfg;
    return true;
}
