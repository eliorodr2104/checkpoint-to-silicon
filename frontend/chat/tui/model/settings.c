#include "core/platform.h"
#include "model/settings.h"

#include <stdio.h>
#include <string.h>

#include "core/text.h"

const char *const setting_keys[SETTING_COUNT] = {"effort", "ram", "context", "output", "qsa", "kv"};
const wchar_t *const setting_names[SETTING_COUNT] = {L"Reasoning effort", L"RAM budget", L"Context window", L"Tokens per generation", L"QSA index", L"KV cache"};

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
        enum setting field;
        if (!strncmp(p, "\nqsa ", 5)) field = QSA_INDEX, p += 5;
        else if (!strncmp(p, "\nkv ", 4)) field = KV_CACHE, p += 4;
        else return false;
        if (cfg.modes[field].current[0] || !parse_modes(&cfg.modes[field], &p)) return false;
    }
    *out = cfg;
    return true;
}
