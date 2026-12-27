#include "core/platform.h"
#include "views/composer/prompt_editor.h"

#include <curses.h>
#include <wctype.h>

#include "app/actions.h"
#include "app/app.h"
#include "core/wrap.h"
#include "views/composer/composer_view.h"
#include "views/shared/terminal.h"

enum action {
    NONE, LEFT, RIGHT, UP, DOWN, LINE_START, LINE_END, WORD_LEFT, WORD_RIGHT, BACKSPACE, DELETE, KILL_TO_START,
    KILL_TO_END, KILL_WORD_BACK, KILL_WORD_FORWARD, YANK, NEWLINE, SUBMIT, SELECT_ALL, START_OR_ALL
};

// Terminals send Ctrl-letters as control codes and Alt-letters as Escape then the letter (KEY_META | letter).
// Select all is Cmd-A where the terminal reports Cmd (kitty keyboard protocol, KEY_SUPER), and Ctrl-A pressed twice
// everywhere: the first goes to the start of the line, as in every shell, and a Ctrl-A there selects the whole
// prompt. Alt-A arrives only where Option is set to send Meta, so it is an alias.
// Up and Down recall history on the first and last row; Ctrl-P is the palette, so Ctrl-P and Ctrl-N do not.
static const struct { wint_t key; bool special; enum action action; } bindings[] = {
    {KEY_LEFT, true, LEFT}, {KEY_RIGHT, true, RIGHT}, {KEY_UP, true, UP}, {KEY_DOWN, true, DOWN},
    {KEY_HOME, true, LINE_START}, {KEY_END, true, LINE_END}, {KEY_LINE_START, true, LINE_START},
    {KEY_LINE_END, true, LINE_END}, {KEY_WORD_LEFT, true, WORD_LEFT}, {KEY_WORD_RIGHT, true, WORD_RIGHT},
    {KEY_BACKSPACE, true, BACKSPACE}, {KEY_DC, true, DELETE}, {KEY_ENTER, true, SUBMIT}, {KEY_SUPER | 'a', false, SELECT_ALL},
    {1, false, START_OR_ALL}, {2, false, LEFT}, {4, false, DELETE}, {5, false, LINE_END}, {6, false, RIGHT},
    {8, false, BACKSPACE}, {127, false, BACKSPACE}, {10, false, NEWLINE}, {11, false, KILL_TO_END}, {13, false, SUBMIT},
    {21, false, KILL_TO_START}, {23, false, KILL_WORD_BACK}, {25, false, YANK},
    {KEY_META | 'b', false, WORD_LEFT}, {KEY_META | 'f', false, WORD_RIGHT}, {KEY_META | 'd', false, KILL_WORD_FORWARD},
    {KEY_META | 127, false, KILL_WORD_BACK}, {KEY_META | 8, false, KILL_WORD_BACK}, {KEY_META | '\r', false, NEWLINE},
    {KEY_META | '\n', false, NEWLINE}, {KEY_META | 'a', false, SELECT_ALL},
};

static bool is_word(wchar_t c) { return iswalnum((wint_t)c) || c == L'_'; }

static size_t line_start(const struct wide *text, size_t at)
{
    while (at && text->data[at - 1] != L'\n') at--;
    return at;
}

static size_t line_end(const struct wide *text, size_t at)
{
    while (at < text->len && text->data[at] != L'\n') at++;
    return at;
}

static size_t word_start(const struct wide *text, size_t at)
{
    while (at && !is_word(text->data[at - 1])) at--;
    while (at && is_word(text->data[at - 1])) at--;
    return at;
}

static size_t word_end(const struct wide *text, size_t at)
{
    while (at < text->len && !is_word(text->data[at])) at++;
    while (at < text->len && is_word(text->data[at])) at++;
    return at;
}

// Removes [from, to) and puts the cursor at from. With keep, the text goes to the kill buffer for Ctrl-Y.
static void remove_range(struct app *app, size_t from, size_t to, bool keep)
{
    struct wide *prompt = &app->prompt;
    if (to <= from) return;
    if (keep) {
        wide_clear(&app->killed);
        (void)wide_append(&app->killed, prompt->data + from, to - from);
    }
    wmemmove(prompt->data + from, prompt->data + to, prompt->len - to + 1);
    prompt->len -= to - from;
    app->cursor = from;
}

// Typing, deleting or yanking over a selection replaces all of it.
static void drop_selection(struct app *app)
{
    if (!app->prompt_selected) return;
    remove_range(app, 0, app->prompt.len, true);
    app->prompt_selected = false;
}

// Inserts text at the cursor. False if it does not fit in MAX_PROMPT or memory ran out (then status says so).
static bool insert(struct app *app, const wchar_t *text, size_t size)
{
    struct wide *prompt = &app->prompt;
    if (!size || prompt->len + size > MAX_PROMPT) return false;
    wchar_t *p = array_grow(prompt->data, &prompt->cap, prompt->len + size + 1, sizeof(*p));
    if (!p) { app->status = L"Out of memory"; return false; }
    prompt->data = p;
    wmemmove(p + app->cursor + size, p + app->cursor, prompt->len - app->cursor + 1);
    wmemcpy(p + app->cursor, text, size);
    prompt->len += size;
    p[prompt->len] = L'\0';  // a fresh buffer had no terminator for the move above to carry
    app->cursor += size;
    return true;
}

// Moves the cursor one row up or down, keeping its column. False on the first and last row.
static bool move_vertically(struct app *app, int step)
{
    const int width = composer_view_width();
    size_t row;
    int column;
    wrap_locate(app->prompt.data, app->prompt.len, width, app->cursor, &row, &column);
    if (step < 0 ? row == 0 : row + 1 >= wrap_rows(app->prompt.data, app->prompt.len, width)) return false;
    app->cursor = wrap_index(app->prompt.data, app->prompt.len, width, step < 0 ? row - 1 : row + 1, column);
    return true;
}

// Enter sends the prompt. After a backslash it starts a new line instead.
static void enter(struct app *app)
{
    if (app->cursor && app->prompt.data[app->cursor - 1] == L'\\') app->prompt.data[app->cursor - 1] = L'\n';
    else app_submit_prompt(app);
}

// Up on the first row and Down on the last one step through the sent prompts.
static void recall(struct app *app, int step)
{
    const struct wide *text = history_step(&app->history, &app->prompt, step);
    if (!text) return;
    wide_clear(&app->prompt);
    (void)wide_append(&app->prompt, text->data, text->len);
    app->cursor = app->prompt.len;
}

// Cursor movements. With a selection, the cursor goes to the start or the end of it and the selection ends.
static void move_cursor(struct app *app, enum action action)
{
    const struct wide *p = &app->prompt;
    if (app->prompt_selected) {
        app->prompt_selected = false;
        app->cursor = action == LEFT || action == UP || action == LINE_START || action == WORD_LEFT ? 0 : p->len;
        return;
    }
    switch (action) {
    case LEFT: if (app->cursor) app->cursor--; break;
    case RIGHT: if (app->cursor < p->len) app->cursor++; break;
    case UP: if (!move_vertically(app, -1)) recall(app, -1); break;
    case DOWN: if (!move_vertically(app, 1)) recall(app, 1); break;
    case LINE_START: app->cursor = line_start(p, app->cursor); break;
    case LINE_END: app->cursor = line_end(p, app->cursor); break;
    case WORD_LEFT: app->cursor = word_start(p, app->cursor); break;
    default: app->cursor = word_end(p, app->cursor); break;
    }
}

static void delete_text(struct app *app, enum action action)
{
    const struct wide *p = &app->prompt;
    const size_t at = app->cursor;
    if (app->prompt_selected) { drop_selection(app); return; }
    switch (action) {
    case BACKSPACE: if (at) remove_range(app, at - 1, at, false); break;
    case DELETE: if (at < p->len) remove_range(app, at, at + 1, false); break;
    case KILL_TO_START: remove_range(app, line_start(p, at), at, true); break;
    case KILL_TO_END: remove_range(app, at, line_end(p, at) == at && at < p->len ? at + 1 : line_end(p, at), true); break;
    case KILL_WORD_BACK: remove_range(app, word_start(p, at), at, true); break;
    default: remove_range(app, at, word_end(p, at), true); break;
    }
}

static void perform(struct app *app, enum action action)
{
    switch (action) {
    case NONE: break;
    case LEFT: case RIGHT: case UP: case DOWN: case LINE_START: case LINE_END: case WORD_LEFT: case WORD_RIGHT:
        move_cursor(app, action);
        break;
    case BACKSPACE: case DELETE: case KILL_TO_START: case KILL_TO_END: case KILL_WORD_BACK: case KILL_WORD_FORWARD:
        delete_text(app, action);
        break;
    case YANK:
        drop_selection(app);
        (void)insert(app, app->killed.data, app->killed.len);
        break;
    case NEWLINE:
        drop_selection(app);
        (void)insert(app, L"\n", 1);
        break;
    case SUBMIT:
        app->prompt_selected = false;
        enter(app);
        break;
    case SELECT_ALL: app->prompt_selected = app->prompt.len > 0; break;
    case START_OR_ALL:
        if (!app->prompt_selected && app->cursor == line_start(&app->prompt, app->cursor)) app->prompt_selected = app->prompt.len > 0;
        else move_cursor(app, LINE_START);
        break;
    }
}

void prompt_editor_handle_key(struct app *app, wint_t key, bool special)
{
    for (size_t i = 0; i < sizeof(bindings) / sizeof(*bindings); i++) {
        if (bindings[i].key != key || bindings[i].special != special) continue;
        perform(app, bindings[i].action);
        return;
    }
    if (special || !iswprint(key) || (key >= 127 && key <= 159)) return;
    drop_selection(app);
    const wchar_t value = (wchar_t)key;
    (void)insert(app, &value, 1);
}

void prompt_editor_paste(struct app *app, const wchar_t *text, size_t size)
{
    app->suggestion = 0;
    app->dismiss_suggestions = false;
    drop_selection(app);
    if (!insert(app, text, size)) app_notice(app, L"The pasted text does not fit: a prompt holds 64 KiB.");
}
