#include "core/platform.h"
#include "views/overlays/palette.h"

#include <curses.h>
#include <wctype.h>

#include "app/actions.h"
#include "app/app.h"
#include "app/session.h"
#include "model/command.h"
#include "views/shared/draw.h"
#include "views/shared/menu_list.h"
#include "views/shared/popup.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"

// Actions that are keys, not commands. They run from here too.
enum action { ACT_STOP, ACT_SELECT, ACT_NEWLINE, ACT_LATEST, ACT_COUNT };
static const struct { const wchar_t *title, *keys; } actions[ACT_COUNT] = {
    [ACT_STOP] = {L"Stop the reply", L"Esc"},
    [ACT_SELECT] = {L"Select the whole prompt", L"Ctrl-A Ctrl-A"},
    [ACT_NEWLINE] = {L"New line in the prompt", L"Ctrl-J"},
    [ACT_LATEST] = {L"Jump to the latest message", L"End"},
};

enum { MAX_ENTRIES = COMMAND_COUNT + ACT_COUNT, LIST_ROWS = 10, WIDTH = 60 };

// An entry is a command index, or COMMAND_COUNT + an action.
struct entries { size_t index[MAX_ENTRIES], count; };

static bool action_offered(const struct app *app, enum action action)
{
    switch (action) {
    case ACT_STOP: return app->busy || app->confirm;
    case ACT_SELECT: return app->prompt.len > 0;
    case ACT_LATEST: return !app->follow;
    default: return true;
    }
}

int palette_score(const wchar_t *query, size_t length, const wchar_t *text)
{
    int score = 0, run = 0;
    size_t q = 0;
    for (size_t i = 0; text[i] && q < length; i++) {
        while (q < length && query[q] == L' ') q++, run = 0;  // a space in the query matches any gap
        if (q == length) break;
        if (towlower((wint_t)text[i]) != towlower((wint_t)query[q])) { run = 0; continue; }
        const bool word = !i || !iswalnum((wint_t)text[i - 1]);
        score += 1 + (word ? 8 : 0) + run * 4;
        run++;
        q++;
    }
    while (q < length && query[q] == L' ') q++;
    return q == length ? score + 1 : 0;
}

static const wchar_t *entry_title(size_t entry)
{
    return entry < COMMAND_COUNT ? commands[entry].description : actions[entry - COMMAND_COUNT].title;
}

static int entry_score(const struct app *app, size_t entry)
{
    const wchar_t *query = app->palette_query.data;
    const size_t length = app->palette_query.len;
    if (!length) return 1;
    const int title = palette_score(query, length, entry_title(entry));
    const int name = entry < COMMAND_COUNT ? palette_score(query, length, commands[entry].name) : 0;
    return title > name ? title : name;
}

// The entries that match the query, best first, ties in table order.
static struct entries matching(const struct app *app)
{
    struct entries list = {0};
    int scores[MAX_ENTRIES];
    for (size_t entry = 0; entry < MAX_ENTRIES; entry++) {
        if (entry < COMMAND_COUNT ? !command_offered(&commands[entry], &app->settings)
                                  : !action_offered(app, (enum action)(entry - COMMAND_COUNT))) continue;
        const int score = entry_score(app, entry);
        if (!score) continue;
        size_t at = list.count++;  // insertion sort: a few dozen entries
        while (at && scores[at - 1] < score) {
            list.index[at] = list.index[at - 1];
            scores[at] = scores[at - 1];
            at--;
        }
        list.index[at] = entry;
        scores[at] = score;
    }
    return list;
}

static void entry_row(const void *context, size_t choice, struct menu_row *out)
{
    const struct entries *list = context;
    const size_t entry = list->index[choice];
    out->name = entry_title(entry);
    out->description = entry < COMMAND_COUNT ? commands[entry].name : NULL;
    out->tag = entry < COMMAND_COUNT ? commands[entry].keys : actions[entry - COMMAND_COUNT].keys;
    if (entry == COMMAND_COUNT + ACT_SELECT && terminal_cmd_keys()) out->tag = L"Cmd-A";
}

static const struct hint hints[] = {{L"↑↓", L"choose"}, {L"Enter", L"run"}, {L"Esc", L"close"}};

static struct rect palette_rect(void)
{
    // The query row and a rule above the list. Placed in the upper third, where the eye is when it opens.
    struct rect r = popup_centered(2 + LIST_ROWS, WIDTH);
    r.y = LINES >= 24 ? LINES / 6 : r.y;
    return r;
}

void palette_open(struct app *app)
{
    app->palette = true;
    app->picker = false;
    wide_clear(&app->palette_query);
    app->palette_selected = 0;
}

void palette_draw(struct app *app)
{
    const struct rect r = palette_rect(), in = popup_inside(r);
    popup_frame(r, L"Commands and keys", hints, sizeof(hints) / sizeof(*hints));
    if (in.height < 3) return;
    const struct entries list = matching(app);
    if (app->palette_selected >= list.count) app->palette_selected = list.count ? list.count - 1 : 0;
    (void)draw_styled(in.y, in.x, glyphs.prompt, theme[ROLE_ACCENT], 1);
    if (app->palette_query.len) draw_text_tail(in.y, in.x + 2, app->palette_query.data, app->palette_query.len, in.width - 2);
    else (void)draw_styled(in.y, in.x + 2, L"Type to search", theme[ROLE_MUTED], in.width - 2);
    popup_rule(in, in.y + 1, NULL);
    const struct rect area = {in.y + 2, in.x, in.height - 2, in.width};
    if (!list.count) (void)draw_styled(area.y, area.x + 2, L"Nothing matches", theme[ROLE_MUTED], area.width - 2);
    else menu_list_draw(area, list.count, app->palette_selected, entry_row, &list);
    const int typed = text_cells(app->palette_query.data);
    (void)move(in.y, in.x + 2 + (typed < in.width - 2 ? typed : in.width - 3));
}

static void run_entry(struct app *app, size_t entry)
{
    app->palette = false;
    if (entry < COMMAND_COUNT) {
        app_run_command(app, &commands[entry], L"");
        return;
    }
    switch ((enum action)(entry - COMMAND_COUNT)) {
    case ACT_STOP: session_stop_turn(app); break;
    case ACT_SELECT: app->prompt_selected = app->prompt.len > 0; break;
    case ACT_NEWLINE: {
        wchar_t *p = array_grow(app->prompt.data, &app->prompt.cap, app->prompt.len + 2, sizeof(*p));
        if (!p) break;
        app->prompt.data = p;
        wmemmove(p + app->cursor + 1, p + app->cursor, app->prompt.len - app->cursor);
        p[app->cursor++] = L'\n';
        p[++app->prompt.len] = L'\0';
        break;
    }
    default: app->follow = true; break;
    }
}

void palette_handle_key(struct app *app, wint_t key, bool special)
{
    const struct entries list = matching(app);
    const bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    if (!special && (key == 27 || key == 16 || key == (KEY_SUPER | 'p'))) { app->palette = false; return; }  // Esc, Ctrl-P, Cmd-P
    if (special && key == KEY_UP) { if (app->palette_selected) app->palette_selected--; return; }
    if (special && key == KEY_DOWN) { if (app->palette_selected + 1 < list.count) app->palette_selected++; return; }
    if (special && key == KEY_MOUSE) {
        MEVENT click;
        const struct rect in = popup_inside(palette_rect());
        const struct rect area = {in.y + 2, in.x, in.height - 2, in.width};
        size_t choice;
        if (getmouse(&click) == OK && click.bstate & BUTTON1_CLICKED &&
            menu_list_hit(area, list.count, app->palette_selected, click.y, &choice)) run_entry(app, list.index[choice]);
        return;
    }
    if (enter) { if (list.count) run_entry(app, list.index[app->palette_selected]); return; }
    struct wide *query = &app->palette_query;
    if ((special && key == KEY_BACKSPACE) || (!special && (key == 127 || key == 8))) {
        if (query->len) query->data[--query->len] = L'\0';
    } else if (!special && (key == 21 || key == 23)) {  // Ctrl-U, Ctrl-W: clear the query
        wide_clear(query);
    } else if (!special && iswprint(key) && !(key >= 127 && key <= 159) && query->len < 64) {
        const wchar_t value = (wchar_t)key;
        (void)wide_append(query, &value, 1);
    } else return;
    app->palette_selected = 0;
}
