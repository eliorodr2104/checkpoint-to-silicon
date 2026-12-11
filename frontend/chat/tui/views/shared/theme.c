#include "core/platform.h"
#include "views/shared/theme.h"

#include <curses.h>
#include <stdlib.h>
#include <string.h>

int theme_thought = A_DIM;
int theme_accent = A_BOLD;

enum { THOUGHT_PAIR = 1, ACCENT_PAIR = 2 };

// COLORFGBG is "foreground;background" (sometimes with a middle field). Backgrounds 7 and 15 are light.
static bool terminal_is_light(void)
{
    const char *value = getenv("COLORFGBG");
    const char *background = value ? strrchr(value, ';') : NULL;
    return background && (!strcmp(background + 1, "7") || !strcmp(background + 1, "15"));
}

bool theme_apply(const char *name)
{
    if (strcmp(name, "auto") && strcmp(name, "dark") && strcmp(name, "light")) return false;
    const bool light = !strcmp(name, "light") || (!strcmp(name, "auto") && terminal_is_light());
    if (has_colors() && use_default_colors() == OK) {
        // Grays and cyan are made for dark backgrounds. On a light one they would vanish.
        if (COLORS >= 256 && init_pair(THOUGHT_PAIR, light ? 240 : 249, -1) == OK) theme_thought = COLOR_PAIR(THOUGHT_PAIR);
        if (init_pair(ACCENT_PAIR, light ? COLOR_BLUE : COLOR_CYAN, -1) == OK) theme_accent = COLOR_PAIR(ACCENT_PAIR) | A_BOLD;
    }
    return true;
}

void theme_init(void)
{
    if (has_colors() && start_color() == OK) (void)theme_apply("auto");
}
