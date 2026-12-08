#include "core/platform.h"
#include "views/transcript/message_row.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "views/shared/theme.h"
#include "views/shared/viewport.h"

void message_row_render(const struct app *app, struct viewport *view, size_t index)
{
    const struct message *msg = &app->messages[index];
    const bool assistant = !wcscmp(msg->role, L"Assistant");
    const bool stats = !wcscmp(msg->role, L"Performance");
    const bool active = app->busy && app->assistant == index;
    if (!stats) {
        view->edge = L"╭";
        const wchar_t *role = assistant && app->active >= 0 && app->models[app->active].label.len
            ? app->models[app->active].label.data : msg->role;
        viewport_line(view, role, wcslen(role), assistant ? theme_accent : A_BOLD);
        view->edge = L"│";
    }
    if (msg->has_thought) {
        const wchar_t *caption = app->show_reasoning ? L"Reasoning" : L"Reasoning  ▸";
        if (active && !msg->text.len) caption = app->show_reasoning ? L"Thinking…" : L"Thinking…  Ctrl-T to show";
        viewport_line(view, caption, wcslen(caption), theme_thought);
        if (app->show_reasoning) viewport_wrap(view, msg->thought.data, msg->thought.len, theme_thought);
    }
    viewport_wrap(view, msg->text.data, msg->text.len, stats ? A_DIM : A_NORMAL);
    view->edge = stats ? NULL : L"╰";
    viewport_line(view, NULL, 0, A_NORMAL);
    view->edge = NULL;
}
