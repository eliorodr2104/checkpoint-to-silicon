#include "core/platform.h"
#include "model/settings.h"

#include <stdio.h>
#include <string.h>

#include "core/text.h"

const char *const setting_keys[SETTING_COUNT] = {"effort", "ram", "context"};
const wchar_t *const setting_names[SETTING_COUNT] = {L"Reasoning effort", L"RAM budget", L"Context window"};

bool settings_parse(struct settings *out, char *wire, size_t size)
{
    struct settings cfg = {0};
    char levels[256];
    int consumed = 0;
    wire[size] = '\0';
    if (memchr(wire, '\0', size) || strncmp(wire, "effort ", 7) ||
        sscanf(wire + 7, "%15[a-z0-9-] %255[a-z0-9,-]%n", cfg.effort, levels, &consumed) != 2)
        return false;
    const char *p = wire + 7 + consumed, *end = wire + size;
    if (strncmp(p, "\nram ", 5)) return false;
    p += 5;
    if (!parse_count(&p, end, &cfg.ram_bytes) || p == end || *p++ != ' ' ||
        !parse_count(&p, end, &cfg.max_gib) || strncmp(p, "\ncontext ", 9)) return false;
    p += 9;
    if (!parse_count(&p, end, &cfg.context) || p == end || *p++ != ' ' ||
        !parse_count(&p, end, &cfg.native_context) || p != end || !cfg.context ||
        cfg.context > cfg.native_context) return false;
    if (strcmp(levels, "-")) {
        bool found = false;
        char *next = levels, *name;
        while ((name = strsep(&next, ",")) != NULL) {
            if (!*name || strlen(name) >= sizeof(cfg.effort) || cfg.count >= 16) return false;
            strcpy(cfg.levels[cfg.count++], name);
            found |= !strcmp(name, cfg.effort);
        }
        if (!found) return false;
    } else if (strcmp(cfg.effort, "-")) return false;
    *out = cfg;
    return true;
}
