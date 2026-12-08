// Session settings reported by the backend (SETTINGS frame).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

enum setting { EFFORT, RAM, CONTEXT, SETTING_COUNT };
extern const char *const setting_keys[SETTING_COUNT];     // wire names, also the /command names
extern const wchar_t *const setting_names[SETTING_COUNT]; // display names

struct settings {
    uint64_t ram_bytes, max_gib, context, native_context;
    char effort[16], levels[16][16];
    size_t count;
};

// Parses "effort LEVEL a,b,c\nram BYTES MAXGIB\ncontext N NATIVE". NUL-terminates wire[size], so the
// buffer must have room for one more byte. On failure *out is untouched.
bool settings_parse(struct settings *out, char *wire, size_t size);
