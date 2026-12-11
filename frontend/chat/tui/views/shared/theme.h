// The design tokens: every color and glyph the interface draws. Restyle the chat by editing theme.c only.
#pragma once

#include <stdbool.h>
#include <wchar.h>

// What a piece of text is, not how it looks. theme[role] is the curses attribute for it.
enum theme_role {
    ROLE_TEXT,      // content
    ROLE_STRONG,    // who speaks, headings, the product name
    ROLE_MUTED,     // secondary text: hints, arguments, numbers
    ROLE_ACCENT,    // focus and what is actionable: agent label, key names, spinner, selection marker
    ROLE_SELECTED,  // the highlighted row of a list
    ROLE_SUCCESS,   // a finished tool call, "Ready"
    ROLE_WARNING,   // waiting for the user, memory pressure, a full context
    ROLE_DANGER,    // a failed call, an error, critical pressure
    ROLE_BORDER,    // popup frames, rules, the transcript gutter
    ROLE_THOUGHT,   // reasoning text, quotes
    ROLE_CODE,      // code spans and blocks in answers
    ROLE_COUNT
};
extern int theme[ROLE_COUNT];

struct glyphs {
    const wchar_t *spinner;  // frames, one character each
    const wchar_t *ok, *failed, *declined, *waiting;  // tool call states
    const wchar_t *folded, *unfolded;  // tool output hidden / shown
    const wchar_t *prompt, *select, *agent, *ellipsis, *separator;
    const wchar_t *turn_start, *turn_line, *turn_end, *output_line;  // the transcript gutter
    const wchar_t *top_left, *top_right, *bottom_left, *bottom_right, *horizontal, *vertical;  // popup frames
    const wchar_t *scroll_thumb, *current, *quote, *bullet, *jump;  // scroll position, item in use, markdown, "jump to latest"
};
extern const struct glyphs glyphs;

// Call once after initscr(). Honors NO_COLOR, and falls back from 256 or 16 to 8 colors. Starts on "terminal".
void theme_init(void);
// Switches the palette at once. False for a name that is not a theme. "terminal" uses the terminal's own palette.
bool theme_apply(const char *name);
// Each theme's label and explanation, NULL for an unknown name. model/settings.c lists the names.
const char *theme_label(const char *name);
const wchar_t *theme_description(const char *name);
// The attribute for a color of the terminal's palette by name (red, green, yellow, blue, magenta, cyan, black,
// white, gray), whatever theme is on; -1 for any other name.
int theme_named_color(const wchar_t *name, size_t length);
