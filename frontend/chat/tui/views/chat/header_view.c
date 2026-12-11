#include "core/platform.h"
#include "views/chat/header_view.h"

#include <curses.h>
#include <wchar.h>

#include "app/app.h"
#include "core/sys.h"
#include "views/shared/draw.h"

// A spinner frame, the status unless it only repeats what the transcript shows, and the seconds since the prompt
// was sent.
static const wchar_t *busy_detail(const struct app *app, wchar_t text[48])
{
    static const wchar_t frames[] = L"⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
    const int64_t elapsed = clock_ms() - app->turn_start;
    const bool quiet = !wcscmp(app->status, L"Thinking…") || !wcscmp(app->status, L"Responding");
    swprintf(text, 48, L"%lc %ls%ls%ds", frames[elapsed / 100 % 10], quiet ? L"" : app->status, quiet ? L"" : L" ",
             (int)(elapsed / 1000));
    return text;
}

// The dim text at the right of the header: progress while a reply runs, else the model detail or the status.
static const wchar_t *header_detail(const struct app *app, wchar_t busy[48])
{
    if (app->busy && !app->confirm) return busy_detail(app, busy);
    if (wcscmp(app->status, L"Ready")) return app->status;
    const wchar_t *model = app->label.data ? wcschr(app->label.data, L'·') : NULL;
    if (model && *++model == L' ') model++;
    return model;
}

void header_view_draw(const struct app *app)
{
    attron(A_BOLD);
    draw_label(0, 1, L"C2Si");
    attroff(A_BOLD);
    wchar_t busy[48];
    const wchar_t *detail = header_detail(app, busy);
    const int detail_col = detail && COLS >= 45 ? COLS - 1 - (int)wcslen(detail) : COLS;
    draw_text_tail(0, 8, app->workspace_short.data, app->workspace_short.len, detail_col - 10);
    attron(A_DIM);
    if (detail && detail_col > 8) draw_label(0, detail_col, detail);
    attroff(A_DIM);
}
