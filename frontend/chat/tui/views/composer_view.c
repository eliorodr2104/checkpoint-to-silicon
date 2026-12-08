#include "core/platform.h"
#include "views/composer_view.h"

#include <curses.h>
#include <wctype.h>

#include "app/actions.h"
#include "app/app.h"
#include "core/text.h"
#include "views/draw.h"

void composer_view_draw(struct app *app)
{
    curs_set(!app->confirm && !app->picker);
    if (app->confirm) {
        draw_label(LINES - 2, 1, COLS >= 35 ? L"Allow this action? [y] Yes  [n] No" : L"Allow? y/n");
        return;
    }
    draw_label(LINES - 2, 1, L"›");
    int room = COLS - 5, cells = 0;
    size_t first = app->cursor;
    while (first && cells + character_width(app->prompt.data[first - 1]) < room) {
        cells += character_width(app->prompt.data[first - 1]);
        --first;
    }
    if (app->prompt.len) draw_text(LINES - 2, 3, app->prompt.data + first, app->prompt.len - first, room);
    else if (!app->picker) {
        attron(A_DIM);
        draw_label(LINES - 2, 3, L"Write a message…  / for commands");
        attroff(A_DIM);
    }
    (void)move(LINES - 2, 3 + cells);
}

void composer_view_edit(struct app *app, wint_t key, bool special)
{
    struct wide *prompt = &app->prompt;
    if (special && key == KEY_LEFT) { if (app->cursor) --app->cursor; }
    else if (special && key == KEY_RIGHT) { if (app->cursor < prompt->len) ++app->cursor; }
    else if ((special && key == KEY_HOME) || (!special && key == 1)) app->cursor = 0;
    else if ((special && key == KEY_END) || (!special && key == 5)) app->cursor = prompt->len;
    else if ((special && key == KEY_BACKSPACE) || (!special && (key == 127 || key == 8))) {
        if (app->cursor) {
            --app->cursor;
            wmemmove(prompt->data + app->cursor, prompt->data + app->cursor + 1, prompt->len - app->cursor);
            --prompt->len;
        }
    } else if (special && key == KEY_DC) {
        if (app->cursor < prompt->len) {
            wmemmove(prompt->data + app->cursor, prompt->data + app->cursor + 1, prompt->len - app->cursor);
            --prompt->len;
        }
    } else if (!special && key == 21) {
        app_clear_prompt(app);
    } else if ((special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'))) app_submit_prompt(app);
    else if (!special && iswprint(key) && !(key >= 127 && key <= 159) && prompt->len < MAX_PROMPT) {
        wchar_t *p = array_grow(prompt->data, &prompt->cap, prompt->len + 2, sizeof(*p));
        if (!p) { app->status = L"Out of memory"; return; }
        prompt->data = p;
        wmemmove(p + app->cursor + 1, p + app->cursor, prompt->len - app->cursor);
        p[app->cursor++] = (wchar_t)key;
        p[++prompt->len] = L'\0';
    }
}
