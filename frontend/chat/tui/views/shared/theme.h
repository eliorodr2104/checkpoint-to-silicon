// The design tokens: every color and glyph the interface draws. Restyle the chat by editing theme.c only.
#pragma once

#include <stdbool.h>
#include <wchar.h>

// What a piece of text is, not how it looks. theme[role] is the curses attribute for it.
enum theme_role {
    ROLE_TEXT,      // content
    ROLE_STRONG,    // who speaks, headings, the product name
    ROLE_MUTED,     // secondary text: hints, arguments, numbers
    ROLE_ACCENT,    // what is active or actionable: agent label, key names, spinner, model chip
    ROLE_SELECTED,  // the highlighted row of a list
    ROLE_SUCCESS,   // a finished tool call, "Ready"
    ROLE_WARNING,   // waiting for the user, memory pressure, a full context
    ROLE_DANGER,    // a failed call, an error, critical pressure
    ROLE_BORDER,    // popup frames, rules, the transcript gutter
    ROLE_THOUGHT,   // reasoning text
    ROLE_COUNT
};
extern int theme[ROLE_COUNT];

struct glyphs {
    const wchar_t *spinner;  // frames, one character each
    const wchar_t *ok, *failed, *declined, *waiting;  // tool call states
    const wchar_t *folded, *unfolded;  // tool output hidden / shown
    const wchar_t *prompt, *select, *chip, *agent, *ellipsis, *separator;
    const wchar_t *turn_start, *turn_line, *turn_end, *output_line;  // the transcript gutter
    const wchar_t *top_left, *top_right, *bottom_left, *bottom_right, *horizontal, *vertical;  // popup frames
};
extern const struct glyphs glyphs;

// Call once after initscr(). Honors NO_COLOR, and falls back from 256 to 8 colors.
void theme_init(void);
// Switches the palette at once. name is "auto" (guess from COLORFGBG, dark if unknown), "dark" or "light".
// False for any other name.
bool theme_apply(const char *name);
