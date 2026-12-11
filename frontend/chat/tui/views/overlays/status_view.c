#include "core/platform.h"
#include "views/overlays/status_view.h"

#include <curses.h>
#include <math.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/popup.h"
#include "views/shared/theme.h"
#include "views/shared/units.h"

enum { LABEL_WIDTH = 14, VALUE_SIZE = 96 };

// "n/d" marked with a footnote: the runtime does not report this value yet.
#define MISSING L"n/d ¹"

static const wchar_t *pressure_name(int level)
{
    return level == 1 ? L"normal" : level == 2 ? L"warn" : level == 4 ? L"critical" : L"unknown";
}

// One row per value; fills value and returns its label, or NULL past the last row.
static const wchar_t *status_row(const struct app *app, int i, wchar_t value[VALUE_SIZE])
{
    const struct status *s = &app->readings;
    const struct machine *m = &s->machine;
    wchar_t a[16], b[16];
    switch (i) {
    case 0:
        swprintf(value, VALUE_SIZE, L"%ls", app->label.len ? app->label.data : L"n/d");
        return L"Model";
    case 12: {
        // What READY says the session can do in the workspace.
        const wchar_t *mode = app->label.data ? wcsstr(app->label.data, L"file tools") : NULL;
        if (mode) swprintf(value, VALUE_SIZE, L"ls, read, edit, write in the folder · edits ask first");
        else swprintf(value, VALUE_SIZE, app->label.len ? L"none: this model only chats" : L"n/d");
        return L"Tools";
    }
    case 1:
        format_gib(a, 16, app->settings.ram_bytes);
        if (app->settings.ram_bytes) swprintf(value, VALUE_SIZE, L"%ls GiB", a);
        else swprintf(value, VALUE_SIZE, L"n/d");
        return L"RAM budget";
    case 2:
        format_gib(a, 16, m->backend_bytes);
        if (m->backend_known) swprintf(value, VALUE_SIZE, L"%ls GiB footprint, backend and its children", a);
        else swprintf(value, VALUE_SIZE, L"no backend running");
        return L"Backend RAM";
    case 3:
        format_gib(a, 16, m->system_used);
        format_gib(b, 16, m->system_total);
        swprintf(value, VALUE_SIZE, L"%ls / %ls GiB · pressure %ls", a, b, pressure_name(m->pressure));
        return L"System RAM";
    case 4:
        format_gib(a, 16, m->swap_used);
        swprintf(value, VALUE_SIZE, L"%ls GiB", a);
        return L"Swap";
    case 5:
        if (m->backend_known && !isnan(m->system_cpu)) swprintf(value, VALUE_SIZE, L"backend %.0f%% of a core · system %.0f%%", m->backend_cpu, m->system_cpu);
        else if (!isnan(m->system_cpu)) swprintf(value, VALUE_SIZE, L"system %.0f%%", m->system_cpu);
        else swprintf(value, VALUE_SIZE, L"measuring…");
        return L"CPU";
    case 6:
        if (isnan(m->gpu)) swprintf(value, VALUE_SIZE, L"n/d");
        else swprintf(value, VALUE_SIZE, L"%.0f%% whole device", m->gpu);
        return L"GPU";
    case 7:
        swprintf(value, VALUE_SIZE, L"hardware %ls · in use %ls", m->sme_hardware < 0 ? L"n/d" : m->sme_hardware ? L"yes" : L"no",
                 s->sme < 0 ? MISSING : s->sme ? L"yes" : L"no");
        return L"SME";
    case 8:
        if (isnan(s->decode_tps) && isnan(s->prefill_tps)) swprintf(value, VALUE_SIZE, L"after the first reply");
        else swprintf(value, VALUE_SIZE, L"decode %.1f tok/s%ls · prefill %.1f tok/s", s->decode_tps, s->live ? L" live" : L"",
                      s->prefill_tps);
        return L"Speed";
    case 9:
        if (isnan(s->ssd_wait_ms)) swprintf(value, VALUE_SIZE, MISSING);
        else swprintf(value, VALUE_SIZE, L"%.0f ms this reply", s->ssd_wait_ms);
        return L"SSD wait";
    case 10:
        if (isnan(s->cache_hit)) swprintf(value, VALUE_SIZE, MISSING);
        else swprintf(value, VALUE_SIZE, L"%.0f%% of expert reads from memory", s->cache_hit);
        return L"Expert cache";
    case 11:
        if (app->context_limit)
            swprintf(value, VALUE_SIZE, L"%ju / %ju tokens (%.1f%%)", (uintmax_t)app->context_used,
                     (uintmax_t)app->context_limit, 100.0 * (double)app->context_used / (double)app->context_limit);
        else swprintf(value, VALUE_SIZE, L"n/d");
        return L"Context";
    default: return NULL;
    }
}

enum { ROWS = 13 };

void status_view_draw(const struct app *app)
{
    wchar_t value[VALUE_SIZE];
    bool missing = false;
    int widest = 0;
    for (int i = 0; i < ROWS; i++) {
        (void)status_row(app, i, value);
        missing |= wcsstr(value, MISSING) != NULL;
        if (text_cells(value) > widest) widest = text_cells(value);
    }
    static const wchar_t note[] = L"¹ the runtime does not report it yet";
    int content = LABEL_WIDTH + widest;
    if (missing && text_cells(note) > content) content = text_cells(note);
    // The note sits at the bottom, under a rule, so it reads as a remark about the rows and not as one of them.
    const struct rect r = popup_centered(ROWS + (missing ? 2 : 0), content), in = popup_inside(r);
    static const struct hint hints[] = {{L"Esc", L"close"}};
    popup_frame(r, L"Status", hints, 1);
    const int label = in.width >= 40 ? LABEL_WIDTH : 9, rows = in.height - (missing ? 2 : 0);
    for (int i = 0; i < ROWS && i < rows; i++) {
        const wchar_t *name = status_row(app, i, value);
        (void)draw_styled(in.y + i, in.x, name, theme[ROLE_MUTED], label - 1);
        (void)draw_styled(in.y + i, in.x + label, value, theme[ROLE_TEXT], in.width - label);
    }
    if (!missing || in.height < 3) return;
    popup_rule(in, in.y + in.height - 2, NULL);
    (void)draw_styled(in.y + in.height - 1, in.x, note, theme[ROLE_MUTED] | A_ITALIC, in.width);
}

void status_view_handle_key(struct app *app, wint_t key, bool special)
{
    if (!special && key == 27) app->status_open = false;
}
