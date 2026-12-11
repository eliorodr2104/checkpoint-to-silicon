#include "core/platform.h"
#include "views/shared/menu_list.h"

#include <curses.h>

#include "views/shared/draw.h"
#include "views/shared/theme.h"

size_t first_choice(size_t selected, int rows)
{
    return rows > 0 && selected >= (size_t)rows ? selected + 1 - (size_t)rows : 0;
}

typedef void (*row_text)(const void *context, size_t choice, struct menu_row *out);

static int name_column(size_t count, row_text row, const void *context)
{
    int names = 0;
    for (size_t i = 0; i < count; i++) {
        struct menu_row text = {0};
        row(context, i, &text);
        const int cells = text_cells(text.name) + (text.current ? 2 : 0);
        if (cells > names) names = cells;
    }
    return names;
}

int menu_list_width(size_t count, row_text row, const void *context)
{
    const int names = name_column(count, row, context);
    int widest = 0;
    for (size_t i = 0; i < count; i++) {
        struct menu_row text = {0};
        row(context, i, &text);
        int cells = 2 + names;
        if (text.description) cells += 2 + text_cells(text.description);
        if (text.tag) cells += 2 + text_cells(text.tag);
        if (cells > widest) widest = cells;
    }
    return widest;
}

void menu_list_draw(struct rect area, size_t count, size_t selected, row_text row, const void *context)
{
    int names = name_column(count, row, context);  // the description column starts after the widest name
    if (names > area.width / 2) names = area.width / 2;
    const size_t first = first_choice(selected, area.height);
    for (int i = 0; i < area.height && first + (size_t)i < count; i++) {
        const size_t choice = first + (size_t)i;
        const bool focus = choice == selected;
        const int y = area.y + i;
        struct menu_row text = {0};
        row(context, choice, &text);
        if (focus) (void)draw_styled(y, area.x, glyphs.select, theme[ROLE_ACCENT], 1);
        const int role = focus ? ROLE_SELECTED : text.current ? ROLE_MUTED : ROLE_TEXT;
        int used = 2 + (text.name ? draw_styled(y, area.x + 2, text.name, theme[role], area.width - 2) : 0);
        if (text.current) used += 1 + draw_styled(y, area.x + used + 1, glyphs.current, theme[ROLE_SUCCESS], 1);
        const int tag = text.tag ? text_cells(text.tag) : 0;
        const int room = area.width - (tag ? tag + 2 : 0);
        if (text.description && room > names + 4) {
            used = used < names + 4 ? names + 4 : used + 2;
            (void)draw_styled(y, area.x + used, text.description, theme[ROLE_MUTED], room - used);
        }
        if (tag && tag < area.width - used - 1) (void)draw_styled(y, area.x + area.width - tag, text.tag, theme[ROLE_MUTED], tag);
    }
    const struct rect frame = {area.y - 1, area.x - POPUP_PAD, area.height + 2, area.width + 2 * POPUP_PAD};
    popup_scrollbar(frame, first, (size_t)area.height, count);
}

bool menu_list_hit(struct rect area, size_t count, size_t selected, int y, size_t *choice)
{
    if (y < area.y || y >= area.y + area.height) return false;
    const size_t hit = first_choice(selected, area.height) + (size_t)(y - area.y);
    if (hit >= count) return false;
    *choice = hit;
    return true;
}
