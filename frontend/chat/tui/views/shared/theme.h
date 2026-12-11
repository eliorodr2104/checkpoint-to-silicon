// Text attributes shared by all views. Colors are used when the terminal has them, otherwise plain attributes.
#pragma once

#include <stdbool.h>

extern int theme_thought;  // reasoning text
extern int theme_accent;   // model name and the assistant role

// Call once after initscr().
void theme_init(void);
// Switches the palette at once. name is "auto" (guess from COLORFGBG, dark if unknown), "dark" or "light".
// False for any other name.
bool theme_apply(const char *name);
