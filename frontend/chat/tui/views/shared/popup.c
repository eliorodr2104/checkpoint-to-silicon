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
    return (struct rect){r.y + 1, r.x + POPUP_PAD, r.height - 2, r.width - 2 * POPUP_PAD};
}

static int clamp(int value, int low, int high)
{
    return value < low ? low : value > high ? high : value;
}

struct rect popup_sized(int y, int x, int rows, int content_width)
{
    const int most = COLS - 2 < POPUP_MAX_WIDTH ? COLS - 2 : POPUP_MAX_WIDTH;
    const int width = clamp(content_width + 2 * POPUP_PAD, POPUP_MIN_WIDTH < most ? POPUP_MIN_WIDTH : most, most);
    const int height = clamp(rows + 2, 3, LINES - 2 > 3 ? LINES - 2 : 3);
    if (y + height > LINES) y = LINES - height;
    return (struct rect){y < 0 ? 0 : y, x, height, width};
}

struct rect popup_centered(int rows, int content_width)
{
    struct rect r = popup_sized(0, 0, rows, content_width);
    r.y = (LINES - r.height) / 2;
    r.x = (COLS - r.width) / 2;
    return r;
}

void popup_scrollbar(struct rect r, size_t first, size_t visible, size_t total)
{
    const int rows = r.height - 2;
    if (rows < 1 || total <= visible || !visible) return;
    int size = (int)((double)rows * (double)visible / (double)total + 0.5);
    size = clamp(size, 1, rows);
    const size_t last = total - visible;
    const int top = (int)((double)(rows - size) * (double)(first > last ? last : first) / (double)last + 0.5);
    attron(theme[ROLE_MUTED]);
    for (int i = 0; i < size; i++) draw_text(r.y + 1 + top + i, r.x + r.width - 1, glyphs.scroll_thumb, 1, 1);
    attroff(theme[ROLE_MUTED]);
}

void popup_rule(struct rect inside, int y, const wchar_t *label)
{
    attron(theme[ROLE_BORDER]);
    for (int x = inside.x; x < inside.x + inside.width; x++) draw_text(y, x, glyphs.horizontal, 1, 1);
    attroff(theme[ROLE_BORDER]);
    if (label) {
        const int used = draw_styled(y, inside.x + 2, L" ", A_NORMAL, 1);
        const int cells = draw_styled(y, inside.x + 2 + used, label, theme[ROLE_MUTED], inside.width - 6);
        (void)draw_styled(y, inside.x + 2 + used + cells, L" ", A_NORMAL, 1);
    }
}

int popup_chrome_width(const wchar_t *title, const struct hint *hints, size_t count)
{
    const int top = title ? text_cells(title) + 4 : 0, bottom = count ? hints_width(hints, count) + 4 : 0;
    return (top > bottom ? top : bottom) - 2 * POPUP_PAD + 2;
}
