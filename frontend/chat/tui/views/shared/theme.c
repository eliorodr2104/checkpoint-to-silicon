#include "core/platform.h"
#include "views/shared/theme.h"

#include <curses.h>
#include <stdlib.h>
#include <string.h>

// ---- Tokens: edit these to restyle the interface ------------------------------------------------------------

// One accent, violet: it is the only hue the semantic colors (green, yellow, red) and the grays leave free, so focus
// never reads as a state. No blue anywhere.

#define DEFAULT 0x1000000  // the terminal's own foreground

// dark and light: 0xRRGGBB for dark and light backgrounds, mapped to the nearest of the 256 xterm colors.
// basic: the color on 8- and 16-color terminals, or -1 to use the plain attributes there.
// attrs: added whenever colors are on. plain: used alone without color (NO_COLOR, monochrome terminals).
static const struct { int dark, light; short basic; int attrs, plain; } styles[ROLE_COUNT] = {
    [ROLE_TEXT]     = {DEFAULT,  DEFAULT,  -1,            A_NORMAL, A_NORMAL},
    [ROLE_STRONG]   = {DEFAULT,  DEFAULT,  -1,            A_BOLD,   A_BOLD},
    [ROLE_MUTED]    = {0x8e8e93, 0x6e6e73, -1,            A_NORMAL, A_DIM},
    [ROLE_ACCENT]   = {0xbf5af2, 0x8944ab, COLOR_MAGENTA, A_NORMAL, A_BOLD},
    [ROLE_SELECTED] = {0xbf5af2, 0x8944ab, COLOR_MAGENTA, A_BOLD,   A_REVERSE},
    [ROLE_SUCCESS]  = {0x30d158, 0x248a3d, COLOR_GREEN,   A_NORMAL, A_NORMAL},
    [ROLE_WARNING]  = {0xffd60a, 0xb25000, COLOR_YELLOW,  A_NORMAL, A_BOLD},
    [ROLE_DANGER]   = {0xff453a, 0xd70015, COLOR_RED,     A_NORMAL, A_BOLD},
    [ROLE_BORDER]   = {0x5a5a5e, 0xc7c7cc, -1,            A_NORMAL, A_DIM},
    [ROLE_THOUGHT]  = {0xaeaeb2, 0x636366, -1,            A_NORMAL, A_DIM},
    [ROLE_CODE]     = {0xe8b27d, 0x9a5b13, COLOR_YELLOW,  A_NORMAL, A_NORMAL},
};

const struct glyphs glyphs = {
    .spinner = L"⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏",
    .ok = L"✓", .failed = L"✗", .declined = L"–", .waiting = L"?",
    .folded = L"▸", .unfolded = L"▾",
    .prompt = L"›", .select = L"›", .agent = L"●", .ellipsis = L"…", .separator = L" · ",
    .turn_start = L"╭", .turn_line = L"│", .turn_end = L"╰", .output_line = L"│",
    .top_left = L"╭", .top_right = L"╮", .bottom_left = L"╰", .bottom_right = L"╯", .horizontal = L"─", .vertical = L"│",
    .scroll_thumb = L"┃", .current = L"●", .quote = L"▏ ", .bullet = L"•", .jump = L"↓",
};

// ---- Mapping the tokens to the terminal ---------------------------------------------------------------------

int theme[ROLE_COUNT];

static bool colors_on;

// The xterm 256-color palette: a 6x6x6 cube from 16 and a gray ramp from 232. Picks the closer of the two.
static short nearest_256(int rgb)
{
    static const int levels[] = {0, 95, 135, 175, 215, 255};
    const int c[3] = {rgb >> 16 & 255, rgb >> 8 & 255, rgb & 255};
    int cube[3], distance = 0;
    for (int i = 0; i < 3; i++) {
        int best = 0;
        for (int l = 1; l < 6; l++) if (abs(levels[l] - c[i]) < abs(levels[best] - c[i])) best = l;
        cube[i] = best;
        distance += (levels[best] - c[i]) * (levels[best] - c[i]);
    }
    int step = ((c[0] + c[1] + c[2]) / 3 - 8 + 5) / 10;
    step = step < 0 ? 0 : step > 23 ? 23 : step;
    int gray = 0;
    for (int i = 0; i < 3; i++) gray += (8 + 10 * step - c[i]) * (8 + 10 * step - c[i]);
    return gray < distance ? (short)(232 + step) : (short)(16 + 36 * cube[0] + 6 * cube[1] + cube[2]);
}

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
    for (int role = 0; role < ROLE_COUNT; role++) {
        const int rgb = light ? styles[role].light : styles[role].dark;
        const short color = !colors_on || rgb == DEFAULT ? -1 : COLORS >= 256 ? nearest_256(rgb) : styles[role].basic;
        const short pair = (short)(role + 1);
        if (!colors_on || (color < 0 && rgb != DEFAULT) || init_pair(pair, color, -1) != OK) theme[role] = styles[role].plain;
        else theme[role] = COLOR_PAIR(pair) | styles[role].attrs;
    }
    return true;
}

void theme_init(void)
{
    const char *no_color = getenv("NO_COLOR");
    colors_on = !(no_color && *no_color) && has_colors() && start_color() == OK && use_default_colors() == OK;
    (void)theme_apply("auto");
}
