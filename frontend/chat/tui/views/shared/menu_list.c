#include "core/platform.h"
#include "views/shared/menu_list.h"

#include <curses.h>

#include "views/shared/draw.h"

int menu_rows(size_t count, int composer_rows)
{
    const int room = LINES - 6 - composer_rows;
    return room <= 0 ? 0 : count < (size_t)room ? (int)count : room;
}

size_t first_choice(size_t selected, int rows)
{
    return selected >= (size_t)rows ? selected + 1 - (size_t)rows : 0;
}

void menu_list_draw(int top, int rows, size_t selected,
                    void (*row)(const void *context, size_t choice, struct menu_row *out), const void *context)
{
    const size_t first = first_choice(selected, rows);
    for (int i = 0; i < rows; i++) {
        const size_t choice = first + (size_t)i;
        const bool current = selected == choice;
        struct menu_row text = {0};
        row(context, choice, &text);
        if (current) attron(A_REVERSE);
        draw_label(top + i, 1, current ? L"›" : L" ");
        if (text.name) draw_label(top + i, 3, text.name);
        if (text.description) {
            const int end = text.name ? 4 + wcswidth(text.name, wcslen(text.name)) : 0;
            draw_label(top + i, end > 12 ? end : 12, text.description);
        }
        if (current) attroff(A_REVERSE);
    }
}
