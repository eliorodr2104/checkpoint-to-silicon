#include "core/platform.h"
#include "views/transcript/markdown.h"

#include <curses.h>
#include <stdlib.h>
#include <string.h>
#include <wctype.h>

#include "core/buffer.h"
#include "core/text.h"
#include "core/wrap.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"

// ---- A line of text with an attribute per character ---------------------------------------------------------

struct styled { wchar_t *text; int *attr; size_t len, cap; };

static void styled_put(struct styled *s, wchar_t c, int attr)
{
    if (s->len + 1 >= s->cap) {
        const size_t cap = s->cap ? s->cap * 2 : 256;
        wchar_t *text = realloc(s->text, cap * sizeof(*text));
        if (text) s->text = text;
        int *attrs = realloc(s->attr, cap * sizeof(*attrs));
        if (attrs) s->attr = attrs;
        if (!text || !attrs) return;
        s->cap = cap;
    }
    s->text[s->len] = c;
    s->attr[s->len++] = attr;
}

static void styled_text(struct styled *s, const wchar_t *text, size_t length, int attr)
{
    for (size_t i = 0; i < length; i++) styled_put(s, text[i], attr);
}

static int cells_of(const struct styled *s, size_t from, size_t to)
{
    int cells = 0;
    for (size_t i = from; i < to; i++) cells += character_width(s->text[i]);
    return cells;
}

// ---- Inline spans -------------------------------------------------------------------------------------------

// The color markup: {name}text{/}, closed on the same line. These roles of the theme, or a color of the terminal's
// palette by name (theme_named_color). Nothing else picks a color.
static const struct { const wchar_t *name; enum theme_role role; } colors[] = {
    {L"accent", ROLE_ACCENT}, {L"success", ROLE_SUCCESS}, {L"warning", ROLE_WARNING}, {L"danger", ROLE_DANGER},
    {L"muted", ROLE_MUTED}, {L"strong", ROLE_STRONG}, {L"code", ROLE_CODE},
};

static int with_role(int attr, enum theme_role role)
{
    return (attr & ~A_COLOR) | theme[role];
}

// Index of the first `close` (length n) in [from, to) not preceded by a backslash, or SIZE_MAX.
static size_t find(const wchar_t *text, size_t from, size_t to, const wchar_t *close)
{
    const size_t n = wcslen(close);
    for (size_t i = from; i + n <= to; i++)
        if ((i == from || text[i - 1] != L'\\') && !wcsncmp(text + i, close, n)) return i;
    return SIZE_MAX;
}

static void inline_spans(struct styled *out, const wchar_t *text, size_t from, size_t to, int attr);

// A color span at text[at] == '{'. Returns the index after it, or at when it is not one.
static size_t color_span(struct styled *out, const wchar_t *text, size_t at, size_t to, int attr)
{
    size_t end = at + 1;
    while (end < to && end - at <= 8 && iswlower(text[end])) end++;
    if (end >= to || text[end] != L'}' || end == at + 1) return at;
    const size_t n = end - at - 1;
    int color = theme_named_color(text + at + 1, n);
    for (size_t c = 0; color < 0 && c < sizeof(colors) / sizeof(*colors); c++)
        if (wcslen(colors[c].name) == n && !wcsncmp(text + at + 1, colors[c].name, n)) color = theme[colors[c].role];
    if (color < 0) return at;
    const size_t close = find(text, end + 1, to, L"{/}");
    if (close == SIZE_MAX) return at;
    inline_spans(out, text, end + 1, close, (attr & ~A_COLOR) | color | (attr & A_BOLD));
    return close + 3;
}

// A link at text[at] == '[': [label](target). The label in the accent and underlined, the target muted after it
// unless it is the label itself.
static size_t link_span(struct styled *out, const wchar_t *text, size_t at, size_t to, int attr)
{
    const size_t middle = find(text, at + 1, to, L"](");
    if (middle == SIZE_MAX) return at;
    const size_t end = find(text, middle + 2, to, L")");
    if (end == SIZE_MAX) return at;
    inline_spans(out, text, at + 1, middle, with_role(attr, ROLE_ACCENT) | A_UNDERLINE);
    const size_t target = middle + 2;
    if (end - target != middle - at - 1 || wcsncmp(text + target, text + at + 1, end - target)) {
        styled_text(out, L" (", 2, theme[ROLE_MUTED]);
        styled_text(out, text + target, end - target, theme[ROLE_MUTED]);
        styled_text(out, L")", 1, theme[ROLE_MUTED]);
    }
    return end + 1;
}

// *emphasis* and **strong** (or with _). A single _ only at a word boundary, so snake_case stays as it is.
static size_t emphasis_span(struct styled *out, const wchar_t *text, size_t at, size_t to, int attr)
{
    const wchar_t mark = text[at];
    const bool twice = at + 1 < to && text[at + 1] == mark;
    const size_t open = twice ? 2 : 1;
    if (at + open >= to || iswspace((wint_t)text[at + open])) return at;
    if (mark == L'_' && !twice && at && iswalnum((wint_t)text[at - 1])) return at;
    const wchar_t close[3] = {mark, twice ? mark : 0, 0};
    size_t end = at + open;
    for (;; end++) {
        end = find(text, end, to, close);
        if (end == SIZE_MAX) return at;
        if (!iswspace((wint_t)text[end - 1]) && (twice || end + 1 >= to || text[end + 1] != mark)) break;
    }
    if (mark == L'_' && !twice && end + 1 < to && iswalnum((wint_t)text[end + 1])) return at;
    inline_spans(out, text, at + open, end, attr | (twice ? A_BOLD : A_ITALIC));
    return end + open;
}

static void inline_spans(struct styled *out, const wchar_t *text, size_t from, size_t to, int attr)
{
    for (size_t i = from; i < to;) {
        const wchar_t c = text[i];
        size_t next = i;
        if (c == L'\\' && i + 1 < to && iswpunct((wint_t)text[i + 1])) {
            styled_put(out, text[i + 1], attr);
            i += 2;
            continue;
        }
        if (c == L'`') {
            const size_t close = find(text, i + 1, to, L"`");
            if (close != SIZE_MAX) {
                styled_text(out, text + i + 1, close - i - 1, with_role(attr, ROLE_CODE));
                i = close + 1;
                continue;
            }
        }
        if (c == L'{') next = color_span(out, text, i, to, attr);
        else if (c == L'[') next = link_span(out, text, i, to, attr);
        else if (c == L'*' || c == L'_') next = emphasis_span(out, text, i, to, attr);
        if (next != i) { i = next; continue; }
        styled_put(out, c, attr);
        i++;
    }
}

// ---- Rows ---------------------------------------------------------------------------------------------------

static bool full(const struct viewport *view)
{
    return view->paint && view->line >= view->start + (size_t)view->rows;
}

// Draws characters [from, to) of s at (row, x), one curses call per run of one attribute.
static void draw_runs(const struct styled *s, size_t from, size_t to, int row, int x, int width)
{
    while (from < to && width > 0) {
        size_t end = from;
        while (end < to && s->attr[end] == s->attr[from]) end++;
        attron(s->attr[from]);
        draw_text(row, x, s->text + from, end - from, width);
        attroff(s->attr[from]);
        const int cells = cells_of(s, from, end);
        x += cells;
        width -= cells;
        from = end;
    }
}

// Wraps s to the view, with prefix (a bullet) on the first row and its width of indent on the others, or on every
// row when repeat (a quote bar). Breaks at spaces unless hard, as code does.
static void emit_prefixed(struct viewport *view, const struct styled *s, const wchar_t *prefix, int prefix_attr,
                          bool repeat, bool hard)
{
    const int indent = prefix ? text_cells(prefix) : 0, width = view->width - indent;
    size_t from = 0;
    bool first = true;
    do {
        size_t end = wrap_line_end(s->text, s->len, from, width > 0 ? width : 1), next = end;
        if (!hard && end < s->len && s->text[end] != L' ') {
            size_t space = end;
            while (space > from && s->text[space - 1] != L' ') space--;
            if (space > from) end = next = space;
        }
        const int row = viewport_row(view);
        if (row >= 0) {
            if (prefix && (first || repeat)) (void)draw_styled(row, view->x, prefix, prefix_attr, indent);
            draw_runs(s, from, end, row, view->x + indent, width);
        }
        if (!hard && next < s->len && s->text[next] == L' ') next++;
        from = next;
        first = false;
    } while (from < s->len && !full(view));
}

static void emit(struct viewport *view, const struct styled *s, const wchar_t *prefix, int prefix_attr, bool hard)
{
    emit_prefixed(view, s, prefix, prefix_attr, false, hard);
}

static size_t skip_spaces(const wchar_t *line, size_t length, size_t at)
{
    while (at < length && line[at] == L' ') at++;
    return at;
}

static bool is_rule(const wchar_t *line, size_t length)
{
    size_t marks = 0;
    wchar_t mark = 0;
    for (size_t i = 0; i < length; i++) {
        if (line[i] == L' ') continue;
        if (line[i] != L'-' && line[i] != L'*' && line[i] != L'_') return false;
        if (mark && line[i] != mark) return false;
        mark = line[i];
        marks++;
    }
    return marks >= 3;
}

static bool is_fence(const wchar_t *line, size_t length)
{
    const size_t at = skip_spaces(line, length, 0);
    return at <= 3 && at + 3 <= length && !wcsncmp(line + at, L"```", 3);
}

static bool is_table_row(const wchar_t *line, size_t length)
{
    const size_t at = skip_spaces(line, length, 0);
    return at < length && line[at] == L'|';
}

// ---- Tables -------------------------------------------------------------------------------------------------

enum { MAX_COLUMNS = 8 };

// The cells of a table row, "| a | b |", as [start, end) pairs trimmed of spaces.
static size_t table_cells(const wchar_t *line, size_t length, size_t starts[MAX_COLUMNS], size_t ends[MAX_COLUMNS])
{
    size_t count = 0, at = skip_spaces(line, length, 0) + 1;
    while (at < length && count < MAX_COLUMNS) {
        size_t end = at;
        while (end < length && line[end] != L'|') end++;
        if (end >= length && skip_spaces(line, length, at) == length) break;  // nothing after the last bar
        size_t a = skip_spaces(line, end, at), b = end;
        while (b > a && line[b - 1] == L' ') b--;
        starts[count] = a;
        ends[count++] = b;
        at = end + 1;
    }
    return count;
}

static bool is_separator(const wchar_t *line, size_t length)
{
    for (size_t i = 0; i < length; i++)
        if (!wcschr(L"|-: ", line[i])) return false;
    return true;
}

// A block of table rows [lines, lines + count) laid out in columns. False when it does not fit the width: then it
// is drawn as text.
static bool table(struct viewport *view, const wchar_t *const *lines, const size_t *lengths, size_t count, int attr)
{
    int widths[MAX_COLUMNS] = {0};
    size_t columns = 0;
    struct styled cell = {0};
    for (size_t r = 0; r < count; r++) {
        if (is_separator(lines[r], lengths[r])) continue;
        size_t starts[MAX_COLUMNS], ends[MAX_COLUMNS];
        const size_t n = table_cells(lines[r], lengths[r], starts, ends);
        if (n > columns) columns = n;
        for (size_t c = 0; c < n; c++) {
            cell.len = 0;
            inline_spans(&cell, lines[r], starts[c], ends[c], attr);
            if (cells_of(&cell, 0, cell.len) > widths[c]) widths[c] = cells_of(&cell, 0, cell.len);
        }
    }
    int total = 0;
    for (size_t c = 0; c < columns; c++) total += widths[c] + (c ? 3 : 0);
    if (!columns || total > view->width) { free(cell.text); free(cell.attr); return false; }
    struct styled row = {0};
    for (size_t r = 0; r < count && !full(view); r++) {
        row.len = 0;
        if (is_separator(lines[r], lengths[r])) {
            for (size_t c = 0; c < columns; c++) {
                if (c) styled_text(&row, L"─┼─", 3, theme[ROLE_BORDER]);
                for (int i = 0; i < widths[c]; i++) styled_put(&row, L'─', theme[ROLE_BORDER]);
            }
        } else {
            size_t starts[MAX_COLUMNS], ends[MAX_COLUMNS];
            const size_t n = table_cells(lines[r], lengths[r], starts, ends);
            const int style = r == 0 && count > 1 && is_separator(lines[1], lengths[1]) ? attr | A_BOLD : attr;
            for (size_t c = 0; c < columns; c++) {
                if (c) styled_text(&row, L" │ ", 3, theme[ROLE_BORDER]);
                const size_t before = row.len;
                if (c < n) inline_spans(&row, lines[r], starts[c], ends[c], style);
                for (int i = cells_of(&row, before, row.len); i < widths[c]; i++) styled_put(&row, L' ', attr);
            }
        }
        emit(view, &row, NULL, 0, true);
    }
    free(row.text); free(row.attr); free(cell.text); free(cell.attr);
    return true;
}

// ---- Blocks -------------------------------------------------------------------------------------------------

void markdown_render(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    struct styled line = {0};
    bool code = false;
    for (size_t from = 0; from < length && !full(view);) {
        size_t end = from;
        while (end < length && text[end] != L'\n') end++;
        const wchar_t *source = text + from;
        size_t size = end - from;
        const size_t next = end + 1;
        line.len = 0;
        if (is_fence(source, size)) {
            // The opening fence shows the language, if it names one; the closing fence shows nothing.
            const size_t at = skip_spaces(source, size, skip_spaces(source, size, 0) + 3);
            if (!code && at < size) {
                styled_text(&line, source + at, size - at, theme[ROLE_MUTED] | A_ITALIC);
                emit(view, &line, L"  ", A_NORMAL, true);
            }
            code = !code;
        } else if (code) {
            styled_text(&line, source, size, theme[ROLE_CODE]);
            emit(view, &line, L"  ", A_NORMAL, true);
        } else if (is_table_row(source, size)) {
            // The rows of one table, as far as they go.
            const wchar_t *rows[64];
            size_t lengths[64], count = 0, stop = from;
            while (stop < length && count < 64) {
                size_t e = stop;
                while (e < length && text[e] != L'\n') e++;
                if (!is_table_row(text + stop, e - stop)) break;
                rows[count] = text + stop;
                lengths[count++] = e - stop;
                stop = e + 1;
            }
            if (table(view, rows, lengths, count, attr)) { from = stop; continue; }
            inline_spans(&line, source, 0, size, attr);
            emit(view, &line, NULL, 0, false);
        } else {
            const size_t at = skip_spaces(source, size, 0);
            const int indent = at < 16 ? (int)(at / 2 * 2) : 16;  // of a list item; a prefix has room for no more
            size_t hashes = 0;
            while (at + hashes < size && source[at + hashes] == L'#' && hashes < 7) hashes++;
            if (hashes && hashes <= 6 && (at + hashes == size || source[at + hashes] == L' ')) {
                const int heading = theme[ROLE_STRONG] | A_BOLD | (hashes == 1 ? A_UNDERLINE : 0);
                inline_spans(&line, source, skip_spaces(source, size, at + hashes), size, heading);
                emit(view, &line, NULL, 0, false);
            } else if (is_rule(source, size)) {
                for (int i = 0; i < view->width; i++) styled_put(&line, L'─', theme[ROLE_BORDER]);
                emit(view, &line, NULL, 0, true);
            } else if (at < size && source[at] == L'>') {
                inline_spans(&line, source, skip_spaces(source, size, at + 1), size, theme[ROLE_THOUGHT]);
                emit_prefixed(view, &line, glyphs.quote, theme[ROLE_BORDER], true, false);
            } else if (at + 1 < size && wcschr(L"-*+", source[at]) && source[at + 1] == L' ') {
                wchar_t prefix[24];
                swprintf(prefix, 24, L"%*ls%ls ", indent, L"", glyphs.bullet);
                inline_spans(&line, source, skip_spaces(source, size, at + 2), size, attr);
                emit(view, &line, prefix, theme[ROLE_MUTED], false);
            } else {
                size_t digits = at;
                while (digits < size && iswdigit((wint_t)source[digits]) && digits - at < 4) digits++;
                if (digits > at && digits + 1 < size && (source[digits] == L'.' || source[digits] == L')') && source[digits + 1] == L' ') {
                    wchar_t prefix[24];
                    swprintf(prefix, 24, L"%*ls%.*ls ", indent, L"", (int)(digits + 1 - at), source + at);
                    inline_spans(&line, source, skip_spaces(source, size, digits + 1), size, attr);
                    emit(view, &line, prefix, theme[ROLE_MUTED], false);
                } else {
                    inline_spans(&line, source, 0, size, attr);
                    emit(view, &line, NULL, 0, false);
                }
            }
        }
        from = next;
    }
    free(line.text);
    free(line.attr);
}
