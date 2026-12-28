#include "core/platform.h"
#include "views/transcript/message_row.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"
#include "views/shared/viewport.h"
#include "views/transcript/markdown.h"
#include "views/transcript/tool_row.h"

// The first row of a turn: "● Model" for an answer, the role in its weight for the others.
static void draw_role(const struct app *app, struct viewport *view, const struct message *msg)
{
    const int row = viewport_row(view);
    if (row < 0) return;
    const int width = view->width;
    if (wcscmp(msg->role, L"Assistant")) {
        const int role = !wcscmp(msg->role, L"Error") ? ROLE_DANGER : !wcscmp(msg->role, L"System") ? ROLE_MUTED : ROLE_STRONG;
        (void)draw_styled(row, view->x, msg->role, theme[role], width);
        return;
    }
    const struct wide *label = app->active >= 0 ? &app->models[app->active].label : NULL;
    const int used = draw_styled(row, view->x, glyphs.agent, theme[ROLE_ACCENT], width) + 1;
    attron(theme[ROLE_ACCENT]);
    if (label && label->len) (void)draw_text_cut(row, view->x + used, label->data, label->len, width - used);
    else draw_text(row, view->x + used, L"Assistant", 9, width - used);
    attroff(theme[ROLE_ACCENT]);
}

static void draw_reasoning(const struct app *app, struct viewport *view, const struct message *msg, bool active)
{
    const wchar_t *caption = app->show_reasoning ? L"Reasoning" : L"Reasoning  ▸";
    if (active && !msg->text.len) caption = app->show_reasoning ? L"Thinking…" : L"Thinking…  Ctrl-T to show";
    viewport_line(view, caption, wcslen(caption), theme[ROLE_THOUGHT]);
    if (app->show_reasoning) viewport_wrap(view, msg->thought.data, msg->thought.len, theme[ROLE_THOUGHT]);
}

// The footnote of a reply. A row ends only between two parts, which are three spaces apart.
static void draw_stats(struct viewport *view, const wchar_t *text)
{
    static const wchar_t gap[] = L"   ";
    while (*text) {
        while (*text == L' ') text++;
        if (!*text) break;
        size_t size = 0;
        for (const wchar_t *stop = text; stop;) {  // the parts that fit, one at least
            stop = wcsstr(text + size + (size ? 3 : 0), gap);
            const size_t next = stop ? (size_t)(stop - text) : wcslen(text);
            if (size && next > (size_t)view->width) break;
            size = next;
        }
        viewport_wrap(view, text, size, theme[ROLE_MUTED]);
        for (text += size; *text == L' ';) text++;
    }
}

void message_row_render(const struct app *app, struct viewport *view, size_t index)
{
    const struct message *msg = &app->messages[index];
    const bool footnote = !wcscmp(msg->role, L"Performance");  // a speed line with no answer to attach it to
    const bool next_continues = index + 1 < app->count && app->messages[index + 1].continued;
    view->edge = footnote ? NULL : glyphs.turn_line;
    if (!footnote && !msg->continued) {
        view->edge = glyphs.turn_start;
        draw_role(app, view, msg);
        view->edge = glyphs.turn_line;
    }
    if (msg->has_thought) draw_reasoning(app, view, msg, app->busy && app->assistant == index);
    // Answers are Markdown; what the user typed and the chat's own notes are shown as they are.
    if (!wcscmp(msg->role, L"Assistant")) markdown_render(view, msg->text.data, msg->text.len, theme[ROLE_TEXT]);
    else viewport_wrap(view, msg->text.data, msg->text.len, theme[footnote ? ROLE_MUTED : ROLE_TEXT]);
    for (size_t i = 0; i < msg->tool_count; i++) tool_row_render(app, view, &msg->tools[i]);
    if (msg->stats.len) draw_stats(view, msg->stats.data);
    if (!next_continues) {
        view->edge = footnote ? NULL : glyphs.turn_end;
        (void)viewport_row(view);
    }
    view->edge = NULL;
}
