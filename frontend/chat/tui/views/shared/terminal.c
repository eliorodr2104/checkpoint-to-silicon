#include "core/platform.h"
#include "views/shared/terminal.h"

#include <curses.h>

void terminal_set_mouse(bool on)
{
    (void)mousemask(on ? BUTTON1_CLICKED : 0, NULL);
}
