// Text attributes shared by all views. Colors are used when the terminal has them, otherwise plain attributes.
#pragma once

extern int theme_thought;  // reasoning text
extern int theme_accent;   // model name and the assistant role

// Call once after initscr().
void theme_init(void);
