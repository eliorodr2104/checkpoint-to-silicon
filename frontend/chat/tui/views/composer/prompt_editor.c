#include "core/platform.h"
#include "views/composer/prompt_editor.h"

#include <curses.h>
#include <wctype.h>

#include "app/actions.h"
#include "app/app.h"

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
