#include "core/platform.h"
#include "views/shared/terminal.h"

#include <curses.h>

void terminal_set_mouse(bool on)
{
    // Clicks, and the wheel: up is button 4; down is button 5, which the macOS ncurses cannot name (see chat_view).
    (void)mousemask(on ? BUTTON1_CLICKED | BUTTON4_PRESSED : 0, NULL);
}

void terminal_bind_keys(void)
{
    static const struct { const char *sequence; int key; } bindings[] = {
        {"\033[1;3D", KEY_WORD_LEFT}, {"\033[1;3C", KEY_WORD_RIGHT},  // Alt-arrows: xterm, kitty, Ghostty, WezTerm, iTerm2
        {"\033[1;5D", KEY_WORD_LEFT}, {"\033[1;5C", KEY_WORD_RIGHT},  // Ctrl-arrows
        {"\033[1;9D", KEY_LINE_START}, {"\033[1;9C", KEY_LINE_END},   // Cmd-arrows when the terminal sends them
        {"\033[97;9u", KEY_SELECT_ALL},                              // Cmd-A as kitty's keyboard protocol writes it
    };
    for (size_t i = 0; i < sizeof(bindings) / sizeof(*bindings); i++) (void)define_key(bindings[i].sequence, bindings[i].key);
}
