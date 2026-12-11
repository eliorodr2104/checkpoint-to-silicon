// Settings of the session. The first group is reported by the backend (SETTINGS frame) and changed with SET frames.
// The second group belongs to the interface: it is applied at once, even while a reply is streaming.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

enum setting { EFFORT, RAM, CONTEXT, OUTPUT, QSA_INDEX, KV_CACHE, EXPERT_BORROW, EXPERT_SCHEDULER,
               PLE_PREFETCH, DRAFT, BACKEND_SETTING_COUNT, THEME = BACKEND_SETTING_COUNT, REASONING, MOUSE, SETTING_COUNT };
extern const char *const setting_keys[SETTING_COUNT];     // wire names, also the /command names
extern const wchar_t *const setting_names[SETTING_COUNT]; // display names

// The sheet groups the settings in pages: model, decoder experiments, interface.
enum setting_page { PAGE_MODEL, PAGE_EXPERIMENTS, PAGE_INTERFACE, PAGE_COUNT };

struct setting_modes {
    char current[16], levels[16][16];
    size_t count;
};

static inline bool setting_is_local(int field) { return field >= BACKEND_SETTING_COUNT; }
static inline bool setting_is_experiment(int field) { return field >= QSA_INDEX && !setting_is_local(field); }
static inline bool setting_has_modes(int field) { return field == EFFORT || field >= QSA_INDEX; }
static inline enum setting_page setting_page(int field)
{
    return setting_is_local(field) ? PAGE_INTERFACE : setting_is_experiment(field) ? PAGE_EXPERIMENTS : PAGE_MODEL;
}

struct settings {
    uint64_t ram_bytes, max_gib, context, native_context, output;
    struct setting_modes modes[SETTING_COUNT];
};

// Backend settings the user changed while a request was running. One value per setting, the last one wins.
struct setting_queue {
    char value[SETTING_COUNT][32];
    bool has[SETTING_COUNT];
};
void settings_queue_put(struct setting_queue *queue, enum setting field, const char *value);
// Removes the first queued setting. False if none is waiting. value must hold 32 bytes.
bool settings_queue_take(struct setting_queue *queue, enum setting *field, char *value);
bool settings_queue_empty(const struct setting_queue *queue);

// Gives the interface settings their choices and defaults. Call once.
void settings_init_local(struct settings *settings);
// Forgets what the backend reported (new session) and keeps the interface settings.
void settings_reset_backend(struct settings *settings);
// False for settings the active decoder does not offer.
bool setting_available(const struct settings *settings, int field);
// True if the setting can be edited now: it has choices, or it is a number with a known bound.
bool setting_editable(const struct settings *settings, int field);

// Parses effort, numeric limits and optional decoder experiments. NUL-terminates wire[size], so the
// buffer must have room for one more byte. On failure *out is untouched.
bool settings_parse(struct settings *out, char *wire, size_t size);
