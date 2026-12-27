#include "core/platform.h"
#include "views/transcript/tool_row.h"

#include <curses.h>

#include "app/app.h"
#include "core/sys.h"
#include "core/wrap.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"
#include "views/shared/units.h"
#include "views/shared/viewport.h"

enum { OUTPUT_ROWS = 12 };  // rows of output shown for a finished call before "… n more lines"

// The state glyph and its role. A running call spins.
static const wchar_t *state_glyph(const struct tool_call *call, wchar_t frame[2], int *role)
{
    switch (call->state) {
    case TOOL_RUNNING:
        frame[0] = glyphs.spinner[(clock_ms() - call->start) / 100 % (int64_t)wcslen(glyphs.spinner)];
        frame[1] = 0;
        *role = ROLE_ACCENT;
        return frame;
    case TOOL_WAITING: *role = ROLE_WARNING; return glyphs.waiting;
    case TOOL_DONE: *role = ROLE_SUCCESS; return glyphs.ok;
    case TOOL_FAILED: *role = ROLE_DANGER; return glyphs.failed;
    default: *role = ROLE_MUTED; return glyphs.declined;
    }
}

static void draw_heading(const struct tool_call *call, bool open, int row, int x, int width)
{
    wchar_t frame[2], right[32];
    int role;
    const wchar_t *glyph = state_glyph(call, frame, &role);
    if (call->state == TOOL_WAITING) swprintf(right, 32, L"waiting for you");
    else if (call->state == TOOL_DECLINED) swprintf(right, 32, L"declined");
    else format_duration(right, 32, (call->state == TOOL_RUNNING ? clock_ms() - call->start : call->ms));
    if (call->output.len) (void)draw_styled(row, x, open ? glyphs.unfolded : glyphs.folded, theme[ROLE_MUTED], 1);
    int used = 2 + draw_styled(row, x + 2, glyph, theme[role], 1) + 1;
    used += draw_text_cut(row, x + used, call->name.data, call->name.len, width - used);
    const int tail = text_cells(right);
    if (call->args.len && width - used - tail - 4 > 3) {
        attron(theme[ROLE_MUTED]);
        (void)draw_text_cut(row, x + used + 2, call->args.data, call->args.len, width - used - tail - 4);
        attroff(theme[ROLE_MUTED]);
    }
    if (used + tail + 2 <= width) (void)draw_styled(row, x + width - tail, right, theme[role == ROLE_WARNING ? ROLE_WARNING : ROLE_MUTED], tail);
}

// Output line by line, a diff colored by its first character. A finished call shows OUTPUT_ROWS at most.
static void draw_output(struct viewport *view, const struct tool_call *call)
{
    const wchar_t *text = call->output.data;
    const size_t length = call->output.len - (text[call->output.len - 1] == L'\n');  // the last line's end is no row
    const size_t limit = call->state == TOOL_WAITING ? SIZE_MAX : OUTPUT_ROWS;
    const size_t total = wrap_rows(text, length, view->width), first = view->line;
    const size_t shown = total > limit ? limit - 1 : total;
    for (size_t from = 0; from < length && view->line - first < shown;) {
        size_t end = from;
        while (end < length && text[end] != L'\n') end++;
        const int role = text[from] == L'+' ? ROLE_SUCCESS : text[from] == L'-' ? ROLE_DANGER : ROLE_TEXT;
        size_t at = from;
        do {  // an empty line is one row too
            const size_t stop = wrap_line_end(text, end, at, view->width);
            viewport_line(view, text + at, stop - at, theme[role]);
            at = stop;
        } while (at < end && view->line - first < shown);
        from = end + 1;
    }
    if (total > limit) {
        wchar_t more[48];
        swprintf(more, 48, L"%ls %zu more lines  Ctrl-O hides", glyphs.ellipsis, total - (limit - 1));
        viewport_line(view, more, wcslen(more), theme[ROLE_MUTED]);
    }
}

void tool_row_render(const struct app *app, struct viewport *view, const struct tool_call *call)
{
    const bool open = call->output.len && (app->show_tools || call->state == TOOL_WAITING);
    const int row = viewport_row(view);
    if (row >= 0) draw_heading(call, open, row, view->x, view->width);
    if (!open) return;
    view->x += 4;
    view->width -= 4;
    view->inner = glyphs.output_line;
    draw_output(view, call);
    view->inner = NULL;
    view->x -= 4;
    view->width += 4;
}
