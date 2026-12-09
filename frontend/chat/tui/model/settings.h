// Session settings reported by the backend (SETTINGS frame).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

enum setting { EFFORT, RAM, CONTEXT, OUTPUT, QSA_INDEX, KV_CACHE, EXPERT_BORROW, EXPERT_SCHEDULER,
               PLE_PREFETCH, DRAFT, SETTING_COUNT };
extern const char *const setting_keys[SETTING_COUNT];     // wire names, also the /command names
extern const wchar_t *const setting_names[SETTING_COUNT]; // display names

struct setting_modes {
    char current[16], levels[16][16];
    size_t count;
};

static inline bool setting_is_experiment(int field) { return field >= QSA_INDEX; }
static inline bool setting_has_modes(int field) { return field == EFFORT || setting_is_experiment(field); }

struct settings {
    uint64_t ram_bytes, max_gib, context, native_context, output;
    struct setting_modes modes[SETTING_COUNT];
};

// Parses effort, numeric limits and optional decoder experiments. NUL-terminates wire[size], so the
// buffer must have room for one more byte. On failure *out is untouched.
bool settings_parse(struct settings *out, char *wire, size_t size);
