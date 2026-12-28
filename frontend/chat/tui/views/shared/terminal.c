#include "core/platform.h"
#include "views/shared/terminal.h"

#include <curses.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

void terminal_set_mouse(bool on)
{
    // Clicks, and the wheel: up is button 4; down is button 5, which the macOS ncurses cannot name (see below).
    (void)mousemask(on ? BUTTON1_CLICKED | BUTTON4_PRESSED : 0, NULL);
}

int terminal_mouse(MEVENT *event)
{
    // ponytail: the macOS ncurses (mouse version 1) has no button 5, so a wheel-down report reaches us as a
    // KEY_MOUSE that getmouse() refuses. Nothing else in the mask does that. A newer ncurses reports it.
    if (getmouse(event) == ERR) return 1;
    if (event->bstate & BUTTON4_PRESSED) return -1;
#ifdef BUTTON5_PRESSED
    if (event->bstate & BUTTON5_PRESSED) return 1;
#endif
    return 0;
}

void terminal_bind_keys(void)
{
    static const struct { const char *sequence; int key; } bindings[] = {
        {"\033[1;3D", KEY_WORD_LEFT}, {"\033[1;3C", KEY_WORD_RIGHT},  // Alt-arrows: xterm, kitty, Ghostty, WezTerm, iTerm2
        {"\033[1;5D", KEY_WORD_LEFT}, {"\033[1;5C", KEY_WORD_RIGHT},  // Ctrl-arrows
        {"\033[1;9D", KEY_LINE_START}, {"\033[1;9C", KEY_LINE_END},   // Cmd-arrows when the terminal sends them
        {"\033[200~", KEY_PASTE}, {"\033[201~", KEY_PASTE_END},
    };
    for (size_t i = 0; i < sizeof(bindings) / sizeof(*bindings); i++) (void)define_key(bindings[i].sequence, bindings[i].key);
}

// ---- kitty keyboard protocol --------------------------------------------------------------------------------

static bool kitty_supported;
static volatile sig_atomic_t kitty_on, paste_on;
#define KITTY_OFF "\033[<u"
#define PASTE_OFF "\033[?2004l"

static long milliseconds(void)
{
    struct timespec now;
    (void)clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

// True if buffer holds "ESC [ ? digits final".
static bool has_reply(const char *buffer, size_t size, char final)
{
    for (size_t i = 0; i + 3 < size; i++) {
        if (buffer[i] != '\033' || buffer[i + 1] != '[' || buffer[i + 2] != '?') continue;
        size_t j = i + 3;
        while (j < size && ((buffer[j] >= '0' && buffer[j] <= '9') || buffer[j] == ';')) j++;
        if (j < size && buffer[j] == final) return true;
    }
    return false;
}

bool terminal_query_keyboard(void)
{
    const char *setting = getenv("C2SI_KITTY_KEYS");
    if (setting && !strcmp(setting, "0")) return false;
    struct termios saved, quiet;
    if (tcgetattr(STDIN_FILENO, &saved)) return false;
    quiet = saved;
    quiet.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
    quiet.c_cc[VMIN] = 0;
    quiet.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &quiet)) return false;
    static const char query[] = "\033[?u\033[c";
    char reply[512];
    size_t size = 0;
    if (write(STDOUT_FILENO, query, sizeof(query) - 1) == (ssize_t)sizeof(query) - 1) {
        // Every terminal answers the device-attributes request, so its reply ends the wait. One that answers
        // nothing costs 300 ms once.
        for (const long end = milliseconds() + 300; size < sizeof(reply) && !has_reply(reply, size, 'c');) {
            const long left = end - milliseconds();
            struct pollfd input = {STDIN_FILENO, POLLIN, 0};
            if (left <= 0 || poll(&input, 1, (int)left) <= 0) break;
            const ssize_t got = read(STDIN_FILENO, reply + size, sizeof(reply) - size);
            if (got <= 0) break;
            size += (size_t)got;
        }
    }
    (void)tcsetattr(STDIN_FILENO, TCSANOW, &saved);
    kitty_supported = has_reply(reply, size, 'u');
    return kitty_supported;
}

static void write_all(const char *text)
{
    for (size_t size = strlen(text); size;) {
        const ssize_t written = write(STDOUT_FILENO, text, size);
        if (written <= 0) return;
        text += written;
        size -= (size_t)written;
    }
}

// A fatal signal leaves curses' modes behind, as before, but gives the keyboard modes back first.
static void on_fatal(int number)
{
    if (kitty_on) (void)!write(STDOUT_FILENO, KITTY_OFF, sizeof(KITTY_OFF) - 1);
    if (paste_on) (void)!write(STDOUT_FILENO, PASTE_OFF, sizeof(PASTE_OFF) - 1);
    (void)signal(number, SIG_DFL);
    (void)raise(number);
}

void terminal_keyboard_on(void)
{
    (void)refresh();  // curses switches to the alternate screen on its first update: push on that screen's stack
    write_all("\033[?2004h");
    paste_on = 1;
    if (kitty_supported) {
        write_all("\033[>1u");
        kitty_on = 1;
    }
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define C2SI_SANITIZED 1
#endif
#endif
#ifndef C2SI_SANITIZED  // the sanitizers report crashes from their own handlers
    static const int fatal[] = {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL};
    for (size_t i = 0; i < sizeof(fatal) / sizeof(*fatal); i++) (void)signal(fatal[i], on_fatal);
#else
    (void)on_fatal;
#endif
}

void terminal_keyboard_off(void)
{
    if (kitty_on) write_all(KITTY_OFF);
    if (paste_on) write_all(PASTE_OFF);
    kitty_on = paste_on = 0;
}

bool terminal_cmd_keys(void)
{
    return kitty_on;
}

// The cursor and editing keys in their CSI forms: "CSI A", "CSI 1;5D", "CSI 5~", and the keypad's "CSI 57419u".
// terminfo names only the SS3 form (kcuu1=\EOA in xterm-256color), which a terminal sends in application cursor
// mode; with the kitty protocol on, and in normal cursor mode, the keys arrive like this instead.
static bool cursor_key(char final, unsigned long code, unsigned bits, wint_t *key)
{
    static const char letters[] = "ABCDHF";
    static const int by_letter[] = {KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT, KEY_HOME, KEY_END};
    static const int by_number[] = {0, KEY_HOME, KEY_IC, KEY_DC, KEY_END, KEY_PPAGE, KEY_NPAGE, KEY_HOME, KEY_END};
    static const int keypad[] = {KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN, KEY_PPAGE, KEY_NPAGE, KEY_HOME, KEY_END,
                                 KEY_IC, KEY_DC};  // 57417 to 57426
    const char *letter = final ? strchr(letters, final) : NULL;
    int value = 0;
    if (letter) value = by_letter[letter - letters];
    else if (final == '~' && code < sizeof(by_number) / sizeof(*by_number)) value = by_number[code];
    else if (final == 'u' && code >= 57417 && code <= 57426) value = keypad[code - 57417];
    if (!value) return false;
    // With Alt or Ctrl the side arrows move by word, with Cmd to the line's ends, as the bindings in
    // terminal_bind_keys do for the forms curses knows. Shift is not used.
    if (value == KEY_LEFT || value == KEY_RIGHT) {
        if (bits & 8) value = value == KEY_LEFT ? KEY_LINE_START : KEY_LINE_END;
        else if (bits & 6) value = value == KEY_LEFT ? KEY_WORD_LEFT : KEY_WORD_RIGHT;
    }
    *key = (wint_t)value;
    return true;
}

bool terminal_csi_key(const char *params, char final, wint_t *key, bool *special)
{
    if (params[0] == '?' || params[0] == '>' || params[0] == '<' || params[0] == '=') return false;  // replies
    if (final != 'u' && final != '~' && !(final && strchr("ABCDHF", final))) return false;
    char *end;
    const unsigned long code = params[0] ? strtoul(params, &end, 10) : 1;
    if (!params[0]) end = (char *)params;
    while (*end == ':') (void)strtoul(end + 1, &end, 10);  // alternate keys, not asked for
    unsigned long modifiers = 1;
    if (*end == ';') modifiers = strtoul(end + 1, &end, 10);
    // ":event" is reported only with flag 2, which is not asked for; still, a release (3) must not act twice.
    if (*end == ':' && strtoul(end + 1, &end, 10) == 3) return false;
    const unsigned bits = modifiers ? (unsigned)(modifiers - 1) & 15 : 0;  // shift 1, alt 2, ctrl 4, super 8; not locks
    const bool shift = bits & 1, alt = bits & 2, ctrl = bits & 4, super = bits & 8;
    *special = true;
    if (cursor_key(final, code, bits, key)) return true;
    *special = false;
    if (final != 'u') return false;
    if (code > 0x10ffff || (code >= 0xe000 && code <= 0xf8ff)) return false;  // keypad and other private-use keys
    wint_t value = (wint_t)code;
    if (code == 27) { *key = 27; return true; }  // a lone Escape, now told apart without waiting
    if (code == 9 && shift) { *key = KEY_BTAB; *special = true; return true; }
    if (code == 13 && (shift || ctrl)) value = '\n';  // Shift-Enter starts a new line
    else if (code == 127 && super) value = 21;  // Cmd-Backspace cuts to the start of the line, as on a Mac
    else if (ctrl && !super && ((code >= 'a' && code <= 'z') || (code >= '@' && code <= '_') || code == ' '))
        value = code == ' ' ? 0 : (wint_t)(code & 0x1f);
    else if (shift && code >= 'a' && code <= 'z' && !super) value = (wint_t)(code - 32);
    if (super && !(code == 127)) value |= KEY_SUPER;
    if (alt) value |= KEY_META;
    *key = value;
    return true;
}
