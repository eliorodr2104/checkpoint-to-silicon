#include "core/platform.h"
#include "views/chat/status_line.h"

#include <curses.h>
#include <math.h>
#include <wchar.h>

#include "app/app.h"
#include "core/sys.h"
#include "views/shared/draw.h"
#include "views/shared/theme.h"
#include "views/shared/units.h"

// The model in use (or being opened), at most a third of the row. Returns the cells used, with the gap after it.
static int draw_model(const struct app *app, int row)
{
    const int model = app->pending >= 0 ? app->pending : app->active;
    if (model < 0) return 0;
    const struct wide *label = &app->models[model].label;
    attron(theme[ROLE_STRONG]);
    const int used = draw_text_cut(row, 1, label->data, label->len, COLS / 3);
    attroff(theme[ROLE_STRONG]);
    return used ? used + 2 : 0;
}

// Left side: the model, then its state, within limit cells where it can choose. Returns the cells used.
static int draw_activity(const struct app *app, int row, int limit)
{
    int x = 1 + draw_model(app, row);
    const int width = COLS - 2;
    wchar_t text[64];
    if (app->confirm) {
        x += draw_styled(row, x, glyphs.waiting, theme[ROLE_WARNING], width);
        x += draw_styled(row, x, L" Waiting for you", theme[ROLE_WARNING], width - x);
    } else if (app->busy) {
        const int64_t elapsed = clock_ms() - app->turn_start;
        const wchar_t frame[2] = {glyphs.spinner[elapsed / 100 % (int64_t)wcslen(glyphs.spinner)], 0};
        x += draw_styled(row, x, frame, theme[ROLE_ACCENT], 1);
        swprintf(text, 64, L" %ls ", app->status);
        x += draw_styled(row, x, text, theme[ROLE_TEXT], width - x);
        swprintf(text, 64, L"%llds", (long long)(elapsed / 1000));
        x += draw_styled(row, x, text, theme[ROLE_MUTED], width - x);
    } else {
        const bool ready = !wcscmp(app->status, L"Ready");
        if (ready) x += draw_styled(row, x, glyphs.ok, theme[ROLE_SUCCESS], 1) + 1;
        x += draw_styled(row, x, app->status, theme[ready ? ROLE_TEXT : ROLE_MUTED], width - x);
    }
    // Speed of this reply when the backend reports it live, else of the last one.
    const double tps = app->readings.decode_tps;
    if (!isnan(tps) && (!app->busy || app->readings.live)) {
        swprintf(text, 64, L"%ls%.1f tok/s", glyphs.separator, tps);
        if (x + text_cells(text) <= limit) x += draw_styled(row, x, text, theme[ROLE_MUTED], width - x);
    }
    return x;
}

struct piece { wchar_t label[8], value[32]; int attr; };

static int piece_width(const struct piece *p)
{
    return text_cells(p->label) + 1 + text_cells(p->value);
}

// Right side, in priority order: context, RAM, KV, CPU, GPU. Each returns false when its value is not known.
static bool context_piece(const struct app *app, struct piece *p, bool brief)
{
    if (!app->context_limit) return false;
    const double percent = 100.0 * (double)app->context_used / (double)app->context_limit;
    wchar_t used[16], limit[16];
    format_count(used, 16, app->context_used);
    format_count(limit, 16, app->context_limit);
    swprintf(p->label, 8, L"ctx");
    if (brief) swprintf(p->value, 32, L"%.0f%%", percent);
    else swprintf(p->value, 32, L"%ls/%ls", used, limit);
    p->attr = theme[percent >= 80 ? ROLE_WARNING : ROLE_TEXT];
    return true;
}

static bool ram_piece(const struct app *app, struct piece *p)
{
    const struct machine *m = &app->readings.machine;
    if (!m->backend_known) return false;
    wchar_t used[16], budget[16];
    format_gib(used, 16, m->backend_bytes);
    format_gib(budget, 16, app->settings.ram_bytes);
    swprintf(p->label, 8, L"RAM");
    if (app->settings.ram_bytes) swprintf(p->value, 32, L"%ls/%lsG", used, budget);
    else swprintf(p->value, 32, L"%lsG", used);
    p->attr = theme[m->pressure >= 4 ? ROLE_DANGER : m->pressure >= 2 ? ROLE_WARNING : ROLE_TEXT];
    return true;
}

static bool percent_piece(struct piece *p, const wchar_t *label, double value)
{
    if (isnan(value)) return false;
    swprintf(p->label, 8, L"%ls", label);
    swprintf(p->value, 32, L"%.0f%%", value);
    p->attr = theme[ROLE_TEXT];
    return true;
}

// How much of the KV cache is on the SSD, where every token reads it back. Nothing while it is all in RAM.
static bool kv_piece(const struct app *app, struct piece *p)
{
    const struct status *s = &app->readings;
    if (!(s->kv_cold > 0 && s->kv_hot >= 0)) return false;
    swprintf(p->label, 8, L"KV");
    swprintf(p->value, 32, L"%.0f%% on SSD", 100 * s->kv_cold / (s->kv_hot + s->kv_cold));
    p->attr = theme[ROLE_TEXT];
    return true;
}

void status_line_draw(const struct app *app, int row)
{
    struct piece pieces[5];
    // The speed gives way to the context, the last piece to leave the right side.
    const int brief = context_piece(app, &pieces[0], true) ? piece_width(&pieces[0]) + 2 : 0;
    const int left = draw_activity(app, row, COLS - 1 - brief);
    const struct machine *m = &app->readings.machine;
    // Try the full line, then drop GPU, CPU, KV, shorten the context, and drop RAM, until it fits. Reading order is
    // RAM, CPU, GPU, KV, then the context at the right edge.
    for (int step = 0; step < 6; step++) {
        size_t n = 0;
        if (step < 5 && ram_piece(app, &pieces[n])) n++;
        if (step < 2 && percent_piece(&pieces[n], L"CPU", m->backend_known ? m->backend_cpu : NAN)) n++;
        if (step < 1 && percent_piece(&pieces[n], L"GPU", m->gpu)) n++;
        if (step < 3 && kv_piece(app, &pieces[n])) n++;
        if (context_piece(app, &pieces[n], step >= 4)) n++;
        int width = 0;
        for (size_t i = 0; i < n; i++) width += (i ? 2 : 0) + piece_width(&pieces[i]);
        if (left + 2 + width > COLS - 1) continue;
        int x = COLS - 1 - width;
        for (size_t i = 0; i < n; i++) {
            x += draw_styled(row, x, pieces[i].label, theme[ROLE_MUTED], 8) + 1;
            x += draw_styled(row, x, pieces[i].value, pieces[i].attr, 32) + 2;
        }
        return;
    }
}
