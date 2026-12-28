// Terminal modes the user can switch while the chat runs, and the keys curses does not name.
#pragma once

#include <curses.h>
#include <stdbool.h>

// Mouse reporting for clicks. Off, the terminal handles the mouse itself, so text can be selected.
void terminal_set_mouse(bool on);
// Reads the event of a KEY_MOUSE: -1 is the wheel up, 1 the wheel down, 0 anything else, which *event describes. Every
// view that gets a KEY_MOUSE must read it, used or not: an event left in the queue comes back with a later one.
int terminal_mouse(MEVENT *event);
enum { WHEEL_LINES = 3 };  // what one step of the wheel scrolls

// Key codes the interface adds to curses' own. terminal_bind_keys() teaches curses the escape sequences.
enum {
    KEY_WORD_LEFT = KEY_MAX + 1,  // Alt or Ctrl with the arrows (xterm style)
    KEY_WORD_RIGHT,
    KEY_LINE_START,               // Cmd with the arrows, where the terminal sends it
    KEY_LINE_END,
    KEY_PASTE,                    // the marks around a pasted block (bracketed paste)
    KEY_PASTE_END,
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
// Turn on bracketed paste and, where it is supported, push the protocol's "disambiguate" mode, once curses has switched
// to the alternate screen, and undo both before endwin(). A crash undoes them too; terminals keep one stack of modes
// per screen, so the shell's own screen is never touched.
void terminal_keyboard_on(void);
void terminal_keyboard_off(void);
// True while the protocol is on: Cmd-P and Cmd-A can arrive, so hints name them.
bool terminal_cmd_keys(void);
// Turns a key sequence curses does not know, "CSI params final", into the key the rest of the interface knows.
// final 'u' is a kitty key report: a control code for Ctrl, KEY_META for Alt, KEY_SUPER for Cmd. 'A' to 'D', 'H',
// 'F' and '~' are the cursor and editing keys (KEY_UP, KEY_PPAGE…), sent this way with the kitty protocol on and
// in normal cursor mode. False for anything else, such as a reply to a query.
bool terminal_csi_key(const char *params, char final, wint_t *key, bool *special);
