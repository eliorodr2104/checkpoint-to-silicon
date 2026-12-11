// Terminal modes the user can switch while the chat runs, and the keys curses does not name.
#pragma once

#include <curses.h>
#include <stdbool.h>

// Mouse reporting for clicks. Off, the terminal handles the mouse itself, so text can be selected.
void terminal_set_mouse(bool on);

// Key codes the interface adds to curses' own. terminal_bind_keys() teaches curses the escape sequences.
enum {
    KEY_WORD_LEFT = KEY_MAX + 1,  // Alt or Ctrl with the arrows (xterm style)
    KEY_WORD_RIGHT,
    KEY_LINE_START,               // Cmd with the arrows, where the terminal sends it
    KEY_LINE_END,
    KEY_SELECT_ALL                // Cmd-A as the kitty keyboard protocol writes it
};
// Alt-x arrives as Escape then x. The input layer reports it as x with this bit set.
#define KEY_META (1 << 24)

// Call once after initscr() and keypad().
void terminal_bind_keys(void);
