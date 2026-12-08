#include "core/platform.h"
#include "views/shared/theme.h"

#include <curses.h>

int theme_thought = A_DIM;
int theme_accent = A_BOLD;

void theme_init(void)
{
    if (has_colors() && start_color() == OK && use_default_colors() == OK) {
        if (COLORS >= 256 && init_pair(1, 249, -1) == OK) theme_thought = COLOR_PAIR(1);
        if (init_pair(2, COLOR_CYAN, -1) == OK) theme_accent = COLOR_PAIR(2) | A_BOLD;
    }
}
