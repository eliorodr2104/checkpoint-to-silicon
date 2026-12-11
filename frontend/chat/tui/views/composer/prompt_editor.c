#include "core/platform.h"
#include "views/composer/prompt_editor.h"

#include <curses.h>
#include <wctype.h>

#include "app/actions.h"
#include "app/app.h"
#include "core/wrap.h"
#include "views/composer/composer_view.h"

// Inserts one character at the cursor. False if the prompt is full or memory ran out (then status says so).
static bool insert(struct app *app, wchar_t value)
{
    struct wide *prompt = &app->prompt;
    if (prompt->len >= MAX_PROMPT) return false;
    wchar_t *p = array_grow(prompt->data, &prompt->cap, prompt->len + 2, sizeof(*p));
    if (!p) { app->status = L"Out of memory"; return false; }
    prompt->data = p;
    wmemmove(p + app->cursor + 1, p + app->cursor, prompt->len - app->cursor);
    p[app->cursor++] = value;
    p[++prompt->len] = L'\0';
    return true;
}

// Moves the cursor one row up or down, keeping its column. Stays put on the first and last row.
static void move_vertically(struct app *app, int step)
{
    const int width = composer_view_width();
    size_t row;
    int column;
    wrap_locate(app->prompt.data, app->prompt.len, width, app->cursor, &row, &column);
    if (step < 0 ? row == 0 : row + 1 >= wrap_rows(app->prompt.data, app->prompt.len, width)) return;
    app->cursor = wrap_index(app->prompt.data, app->prompt.len, width, step < 0 ? row - 1 : row + 1, column);
}

// Enter sends the prompt. After a backslash it starts a new line instead.
static void enter(struct app *app)
{
    if (app->cursor && app->prompt.data[app->cursor - 1] == L'\\') app->prompt.data[app->cursor - 1] = L'\n';
    else app_submit_prompt(app);
}

void prompt_editor_handle_key(struct app *app, wint_t key, bool special)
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
    } else if (special && key == KEY_UP) move_vertically(app, -1);
    else if (special && key == KEY_DOWN) move_vertically(app, 1);
    else if ((special && key == KEY_ENTER) || (!special && key == '\r')) enter(app);
    else if (!special && key == '\n') (void)insert(app, L'\n');  // Ctrl-J
    else if (!special && iswprint(key) && !(key >= 127 && key <= 159)) (void)insert(app, (wchar_t)key);
}
