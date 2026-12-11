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
};
// Alt-x arrives as Escape then x. The input layer reports it as x with this bit set.
#define KEY_META (1 << 24)
// Cmd-x, which only the kitty keyboard protocol reports, is x with this bit set.
#define KEY_SUPER (1 << 25)

// Call once after initscr() and keypad().
void terminal_bind_keys(void);

// The kitty keyboard protocol (https://sw.kovidgoyal.net/kitty/keyboard-protocol/) lets a terminal report Cmd.
// terminal_query_keyboard() asks the terminal before curses starts (CSI ? u, then a device-attributes request that
// every terminal answers) and returns whether it supports the protocol. C2SI_KITTY_KEYS=0 skips it.
bool terminal_query_keyboard(void);
// Push the "disambiguate" mode on the alternate screen once curses has switched to it, and pop it before endwin().
// A crash pops it too; terminals keep one stack per screen, so the shell's own screen is never touched.
void terminal_keyboard_on(void);
void terminal_keyboard_off(void);
// True while the protocol is on: Cmd-P and Cmd-A can arrive, so hints name them.
bool terminal_cmd_keys(void);
// Turns a kitty key report "CSI params u" into the key the rest of the interface knows: a control code for Ctrl,
// KEY_META for Alt, KEY_SUPER for Cmd. False for a report that is not a key (the reply to the query).
bool terminal_kitty_key(const char *params, wint_t *key, bool *special);
