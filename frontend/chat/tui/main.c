// C2Si terminal chat. Started by frontend/chat/app.py as:
//   chat-ui PYTHON SESSION_SCRIPT WORKSPACE (LABEL BINARY MODEL_DIRECTORY)...
#include "core/platform.h"

#include <curses.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "app/app.h"
#include "app/loop.h"
#include "core/signals.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"

int main(int argc, char **argv)
{
    if (argc < 7 || (argc - 4) % 3 || !isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
        fputs("C2Si chat requires a terminal and a model catalog.\n", stderr);
        return 2;
    }
    if (!setlocale(LC_CTYPE, "") || MB_CUR_MAX == 1) (void)setlocale(LC_CTYPE, "en_US.UTF-8");
    struct app app;
    if (!app_init(&app, argc, argv) || !signals_open()) return 1;
    (void)terminal_query_keyboard();  // before curses reads the input
    if (!initscr()) return 1;
    (void)raw();
    (void)noecho();
    (void)nonl();  // Enter arrives as CR and Ctrl-J as LF, so Ctrl-J can start a new line
    (void)keypad(stdscr, TRUE);
    terminal_bind_keys();
    (void)nodelay(stdscr, TRUE);
    (void)set_escdelay(25);
    terminal_set_mouse(true);
    theme_init();
    terminal_keyboard_on();
    const bool signals_ok = signals_install();
    if (signals_ok) app_run(&app);
    terminal_keyboard_off();
    endwin();
    app_free(&app);
    signals_close();
    return signals_ok ? 0 : 1;
}
