#include "core/platform.h"
#include "views/shared/popup.h"

#include <curses.h>

#include "views/shared/theme.h"

static void edge(int y, int x, int width, const wchar_t *left, const wchar_t *right)
{
    draw_text(y, x, left, 1, 1);
    for (int i = 1; i < width - 1; i++) draw_text(y, x + i, glyphs.horizontal, 1, 1);
    draw_text(y, x + width - 1, right, 1, 1);
}

void popup_frame(struct rect r, const wchar_t *title, const struct hint *hints, size_t count)
{
    if (r.height < 2 || r.width < 4) return;
    for (int y = r.y; y < r.y + r.height; y++) (void)mvhline(y, r.x, ' ', r.width);
    attron(theme[ROLE_BORDER]);
    edge(r.y, r.x, r.width, glyphs.top_left, glyphs.top_right);
    for (int y = r.y + 1; y < r.y + r.height - 1; y++) {
        draw_text(y, r.x, glyphs.vertical, 1, 1);
        draw_text(y, r.x + r.width - 1, glyphs.vertical, 1, 1);
    }
    edge(r.y + r.height - 1, r.x, r.width, glyphs.bottom_left, glyphs.bottom_right);
    attroff(theme[ROLE_BORDER]);
    if (title) {
        const int used = draw_styled(r.y, r.x + 2, L" ", A_NORMAL, 1);
        const int cells = draw_styled(r.y, r.x + 2 + used, title, theme[ROLE_STRONG], r.width - 6);
        (void)draw_styled(r.y, r.x + 2 + used + cells, L" ", A_NORMAL, 1);
    }
    // Hints sit at the right of the bottom edge, as many as fit, framed by a space on each side.
    size_t shown = count;
    while (shown && hints_width(hints, shown) > r.width - 6) shown--;
    if (!shown) return;
    const int width = hints_width(hints, shown), x = r.x + r.width - 3 - width;
    draw_text(r.y + r.height - 1, x - 1, L" ", 1, 1);
    (void)draw_hints(r.y + r.height - 1, x, hints, shown, width);
    draw_text(r.y + r.height - 1, x + width, L" ", 1, 1);
}

struct rect popup_inside(struct rect r)
{
    return (struct rect){r.y + 1, r.x + 2, r.height - 2, r.width - 4};
}

struct rect popup_centered(int height, int width)
{
    if (height > LINES - 2) height = LINES - 2;
    if (width > COLS - 2) width = COLS - 2;
    return (struct rect){(LINES - height) / 2, (COLS - width) / 2, height, width};
}
