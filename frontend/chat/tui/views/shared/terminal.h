// Terminal modes the user can switch while the chat runs.
#pragma once

#include <stdbool.h>

// Mouse reporting for clicks and the wheel. Off, the terminal handles the mouse itself, so text can be selected.
void terminal_set_mouse(bool on);
