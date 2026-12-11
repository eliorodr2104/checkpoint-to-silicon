#include "core/platform.h"
#include "views/shared/menu_list.h"

#include <curses.h>

#include "views/shared/draw.h"
#include "views/shared/theme.h"

size_t first_choice(size_t selected, int rows)
{
    return rows > 0 && selected >= (size_t)rows ? selected + 1 - (size_t)rows : 0;
}

void menu_list_draw(struct rect area, size_t count, size_t selected,
                    void (*row)(const void *context, size_t choice, struct menu_row *out), const void *context)
{
    int names = 0;  // the description column starts after the widest name, within reason
    for (size_t i = 0; i < count; i++) {
        struct menu_row text = {0};
        row(context, i, &text);
        if (text_cells(text.name) > names) names = text_cells(text.name);
    }
    if (names > area.width / 2) names = area.width / 2;
    const size_t first = first_choice(selected, area.height);
    for (int i = 0; i < area.height && first + (size_t)i < count; i++) {
        const size_t choice = first + (size_t)i;
        const bool current = choice == selected;
        const int y = area.y + i;
        struct menu_row text = {0};
        row(context, choice, &text);
        if (current) (void)draw_styled(y, area.x, glyphs.select, theme[ROLE_ACCENT], 1);
        int used = 2 + (text.name ? draw_styled(y, area.x + 2, text.name, theme[current ? ROLE_SELECTED : ROLE_TEXT], area.width - 2) : 0);
        const int tag = text.tag ? text_cells(text.tag) : 0;
        const int room = area.width - (tag ? tag + 2 : 0);
        if (text.description && room > names + 4) {
            used = used < names + 4 ? names + 4 : used + 2;
            (void)draw_styled(y, area.x + used, text.description, theme[ROLE_MUTED], room - used);
        }
        if (tag && tag < area.width - used - 1) (void)draw_styled(y, area.x + area.width - tag, text.tag, theme[ROLE_MUTED], tag);
    }
}

bool menu_list_hit(struct rect area, size_t count, size_t selected, int y, size_t *choice)
{
    if (y < area.y || y >= area.y + area.height) return false;
    const size_t hit = first_choice(selected, area.height) + (size_t)(y - area.y);
    if (hit >= count) return false;
    *choice = hit;
    return true;
}
