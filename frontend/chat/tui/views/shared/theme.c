#include "core/platform.h"
#include "views/shared/theme.h"

#include <curses.h>
#include <stdlib.h>
#include <string.h>

// ---- Tokens: edit these to restyle the interface ------------------------------------------------------------

// A color is the terminal's default (DEFAULT), an index of the terminal's own 16-color palette (0-15), or a fixed
// RGB(0xRRGGBB) mapped to the nearest of the 256 xterm colors. Palette indices let the chat take the user's terminal
// theme as it is: gruvbox looks like gruvbox, solarized like solarized.
#define DEFAULT -1
#define RGB(hex) (0x1000000 | (hex))
enum { BLACK, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, WHITE, BRIGHT_BLACK };

// color: as above. basic: the color on 8-color terminals for an RGB or bright color, or -1 to use plain there.
// attrs: added whenever colors are on. plain: used alone without color (NO_COLOR, monochrome terminals).
struct style { int color; short basic; int attrs, plain; };
struct theme_def { const char *name, *label; const wchar_t *description; struct style roles[ROLE_COUNT]; };

// One accent. In the terminal theme it is cyan (gruvbox's aqua): green, yellow and red mean states, and blue is
// left out, so the accent never reads as a state. The fixed themes keep a violet accent for the same reason.
static const struct theme_def themes[] = {
    {"terminal", "From the terminal", L"The terminal's own 16 colors and its default text and background.", {
        [ROLE_TEXT]     = {DEFAULT,      -1,            A_NORMAL, A_NORMAL},
        [ROLE_STRONG]   = {DEFAULT,      -1,            A_BOLD,   A_BOLD},
        [ROLE_MUTED]    = {BRIGHT_BLACK, -1,            A_NORMAL, A_DIM},
        [ROLE_ACCENT]   = {CYAN,         CYAN,          A_NORMAL, A_BOLD},
        [ROLE_SELECTED] = {CYAN,         CYAN,          A_BOLD,   A_REVERSE},
        [ROLE_SUCCESS]  = {GREEN,        GREEN,         A_NORMAL, A_NORMAL},
        [ROLE_WARNING]  = {YELLOW,       YELLOW,        A_NORMAL, A_BOLD},
        [ROLE_DANGER]   = {RED,          RED,           A_NORMAL, A_BOLD},
        [ROLE_BORDER]   = {BRIGHT_BLACK, -1,            A_NORMAL, A_DIM},
        [ROLE_THOUGHT]  = {BRIGHT_BLACK, -1,            A_NORMAL, A_DIM},
        [ROLE_CODE]     = {MAGENTA,      MAGENTA,       A_NORMAL, A_NORMAL},
    }},
    {"dark", "Dark", L"Fixed grays and violet for dark backgrounds, whatever the terminal's palette.", {
        [ROLE_TEXT]     = {DEFAULT,        -1,            A_NORMAL, A_NORMAL},
        [ROLE_STRONG]   = {DEFAULT,        -1,            A_BOLD,   A_BOLD},
        [ROLE_MUTED]    = {RGB(0x8e8e93),  -1,            A_NORMAL, A_DIM},
        [ROLE_ACCENT]   = {RGB(0xbf5af2),  COLOR_MAGENTA, A_NORMAL, A_BOLD},
        [ROLE_SELECTED] = {RGB(0xbf5af2),  COLOR_MAGENTA, A_BOLD,   A_REVERSE},
        [ROLE_SUCCESS]  = {RGB(0x30d158),  COLOR_GREEN,   A_NORMAL, A_NORMAL},
        [ROLE_WARNING]  = {RGB(0xffd60a),  COLOR_YELLOW,  A_NORMAL, A_BOLD},
        [ROLE_DANGER]   = {RGB(0xff453a),  COLOR_RED,     A_NORMAL, A_BOLD},
        [ROLE_BORDER]   = {RGB(0x5a5a5e),  -1,            A_NORMAL, A_DIM},
        [ROLE_THOUGHT]  = {RGB(0xaeaeb2),  -1,            A_NORMAL, A_DIM},
        [ROLE_CODE]     = {RGB(0xe8b27d),  COLOR_YELLOW,  A_NORMAL, A_NORMAL},
    }},
    {"light", "Light", L"Fixed grays and deep violet for light backgrounds, whatever the terminal's palette.", {
        [ROLE_TEXT]     = {DEFAULT,        -1,            A_NORMAL, A_NORMAL},
        [ROLE_STRONG]   = {DEFAULT,        -1,            A_BOLD,   A_BOLD},
        [ROLE_MUTED]    = {RGB(0x6e6e73),  -1,            A_NORMAL, A_DIM},
        [ROLE_ACCENT]   = {RGB(0x8944ab),  COLOR_MAGENTA, A_NORMAL, A_BOLD},
        [ROLE_SELECTED] = {RGB(0x8944ab),  COLOR_MAGENTA, A_BOLD,   A_REVERSE},
        [ROLE_SUCCESS]  = {RGB(0x248a3d),  COLOR_GREEN,   A_NORMAL, A_NORMAL},
        [ROLE_WARNING]  = {RGB(0xb25000),  COLOR_YELLOW,  A_NORMAL, A_BOLD},
        [ROLE_DANGER]   = {RGB(0xd70015),  COLOR_RED,     A_NORMAL, A_BOLD},
        [ROLE_BORDER]   = {RGB(0xc7c7cc),  -1,            A_NORMAL, A_DIM},
        [ROLE_THOUGHT]  = {RGB(0x636366),  -1,            A_NORMAL, A_DIM},
        [ROLE_CODE]     = {RGB(0x9a5b13),  COLOR_YELLOW,  A_NORMAL, A_NORMAL},
    }},
};
#define THEME_COUNT (sizeof(themes) / sizeof(*themes))

// The names an agent may color with: the eight colors of the terminal's palette, whatever theme is on.
static const wchar_t *const palette_names[] = {
    L"black", L"red", L"green", L"yellow", L"blue", L"magenta", L"cyan", L"white", L"gray",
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
static int palette_attrs[sizeof(palette_names) / sizeof(*palette_names)];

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

// The curses color for a token on this terminal, or -2 when it has none (use the plain attributes).
static short terminal_color(int color, short basic)
{
    if (color == DEFAULT) return -1;
    if (color & 0x1000000) return COLORS >= 256 ? nearest_256(color & 0xffffff) : basic >= 0 ? basic : -2;
    return color < COLORS ? (short)color : basic >= 0 ? basic : -2;  // bright colors need 16
}

// Pairs 1.. are the roles, the palette names follow.
static int pair_attr(short pair, short color, int attrs, int plain)
{
    if (!colors_on || color == -2 || init_pair(pair, color, -1) != OK) return plain;
    return COLOR_PAIR(pair) | attrs;
}

bool theme_apply(const char *name)
{
    const struct theme_def *chosen = NULL;
    for (size_t i = 0; i < THEME_COUNT; i++) if (!strcmp(name, themes[i].name)) chosen = &themes[i];
    if (!strcmp(name, "auto")) chosen = &themes[0];  // the setting's name before the terminal theme existed
    if (!chosen) return false;
    for (int role = 0; role < ROLE_COUNT; role++) {
        const struct style *style = &chosen->roles[role];
        theme[role] = pair_attr((short)(role + 1), terminal_color(style->color, style->basic), style->attrs, style->plain);
    }
    for (size_t i = 0; i < sizeof(palette_names) / sizeof(*palette_names); i++) {
        const int index = i == 8 ? BRIGHT_BLACK : (int)i;
        palette_attrs[i] = pair_attr((short)(ROLE_COUNT + 1 + i), terminal_color(index, -1), A_NORMAL, A_NORMAL);
    }
    return true;
}

int theme_named_color(const wchar_t *name, size_t length)
{
    for (size_t i = 0; i < sizeof(palette_names) / sizeof(*palette_names); i++)
        if (wcslen(palette_names[i]) == length && !wcsncmp(palette_names[i], name, length)) return palette_attrs[i];
    return -1;
}

const char *theme_label(const char *name)
{
    for (size_t i = 0; i < THEME_COUNT; i++) if (!strcmp(name, themes[i].name)) return themes[i].label;
    return NULL;
}

const wchar_t *theme_description(const char *name)
{
    for (size_t i = 0; i < THEME_COUNT; i++) if (!strcmp(name, themes[i].name)) return themes[i].description;
    return NULL;
}

void theme_init(void)
{
    const char *no_color = getenv("NO_COLOR");
    colors_on = !(no_color && *no_color) && has_colors() && start_color() == OK && use_default_colors() == OK;
    (void)theme_apply(themes[0].name);
}
