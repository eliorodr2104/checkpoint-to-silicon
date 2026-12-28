#include "core/platform.h"
#include "views/overlays/status_view.h"

#include <curses.h>
#include <math.h>

#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/popup.h"
#include "views/shared/terminal.h"
#include "views/shared/theme.h"
#include "views/shared/units.h"

enum { LABEL_WIDTH = 14, PART_SIZE = 48, VALUE_SIZE = 2 * PART_SIZE, ROWS = 15 };

static const wchar_t *pressure_name(int level)
{
    return level == 1 ? L"normal" : level == 2 ? L"warn" : level == 4 ? L"critical" : L"unknown";
}

// One row per value, the ones about the conversation first: a short screen cuts the end. Fills value and returns its
// label, or NULL for one that nobody has reported, such as the expert cache of a model without experts.
static const wchar_t *status_row(const struct app *app, int i, wchar_t value[VALUE_SIZE])
{
    const struct status *s = &app->readings;
    const struct machine *m = &s->machine;
    wchar_t a[PART_SIZE] = L"", b[PART_SIZE] = L"", size[16];  // most values read "a · b", or the one that is known
    const wchar_t *label = NULL;
    switch (i) {
    case 0:
        swprintf(value, VALUE_SIZE, L"%ls", app->label.len ? app->label.data : L"n/d");
        return L"Model";
    case 1:
        if (app->context_limit)
            swprintf(value, VALUE_SIZE, L"%ju / %ju tokens (%.1f%%)", (uintmax_t)app->context_used,
                     (uintmax_t)app->context_limit, 100.0 * (double)app->context_used / (double)app->context_limit);
        else swprintf(value, VALUE_SIZE, L"n/d");
        return L"Context";
    case 2:
        if (!isnan(s->decode_tps)) swprintf(a, PART_SIZE, L"decode %.1f tok/s%ls", s->decode_tps, s->live ? L" live" : L"");
        if (!isnan(s->prefill_tps)) swprintf(b, PART_SIZE, L"prefill %.1f tok/s", s->prefill_tps);
        if (!*a && !*b) swprintf(a, PART_SIZE, L"after a reply");
        label = L"Speed";
        break;
    case 3:
        if (!isnan(s->ttft_ms)) swprintf(a, PART_SIZE, L"after %.1f s", s->ttft_ms / 1000);
        if (!isnan(s->prompt_tokens) && !isnan(s->reused_tokens))
            swprintf(b, PART_SIZE, L"%.0f of %.0f prompt tokens reused", s->reused_tokens, s->prompt_tokens);
        if (*a || *b) label = L"First token";
        break;
    case 4:
        if (isnan(s->kv_hot)) break;
        format_size(size, 16, s->kv_hot);
        swprintf(a, PART_SIZE, L"%ls in RAM", size);
        format_size(size, 16, s->kv_cold);
        if (s->kv_cold > 0) swprintf(b, PART_SIZE, L"%ls on the SSD", size);
        label = L"KV cache";
        break;
    case 5:
        if (isnan(s->cache_hit)) break;
        swprintf(a, PART_SIZE, L"%.0f%% of expert reads from memory", s->cache_hit);
        label = L"Expert cache";
        break;
    case 6:
        if (isnan(s->ssd_wait_ms)) break;
        swprintf(a, PART_SIZE, L"%.0f ms in the last reply", s->ssd_wait_ms);
        label = L"SSD wait";
        break;
    case 7:
        format_size(size, 16, (double)app->settings.ram_bytes);
        swprintf(a, PART_SIZE, L"%ls", app->settings.ram_bytes ? size : L"n/d");
        label = L"RAM budget";
        break;
    case 8:
        format_size(size, 16, (double)m->backend_bytes);
        if (m->backend_known) swprintf(value, VALUE_SIZE, L"%ls footprint, backend and its children", size);
        else swprintf(value, VALUE_SIZE, L"no backend running");
        return L"Backend RAM";
    case 9:
        format_gib(size, 16, m->system_used);
        swprintf(a, PART_SIZE, L"%ls / ", size);
        format_gib(size, 16, m->system_total);
        swprintf(value, VALUE_SIZE, L"%ls%ls GiB · pressure %ls", a, size, pressure_name(m->pressure));
        return L"System RAM";
    case 10:
        format_size(size, 16, (double)m->swap_used);
        swprintf(a, PART_SIZE, L"%ls", size);
        label = L"Swap";
        break;
    case 11:
        if (isnan(m->system_cpu)) swprintf(a, PART_SIZE, L"measuring…");
        else swprintf(b, PART_SIZE, L"system %.0f%%", m->system_cpu);
        if (*b && m->backend_known) swprintf(a, PART_SIZE, L"backend %.0f%% of a core", m->backend_cpu);
        label = L"CPU";
        break;
    case 12:
        if (isnan(m->gpu)) swprintf(a, PART_SIZE, L"n/d");
        else swprintf(a, PART_SIZE, L"%.0f%% whole device", m->gpu);
        label = L"GPU";
        break;
    case 13:
        swprintf(a, PART_SIZE, L"hardware %ls", m->sme_hardware < 0 ? L"n/d" : m->sme_hardware ? L"yes" : L"no");
        if (s->sme >= 0) swprintf(b, PART_SIZE, L"in use %ls", s->sme ? L"yes" : L"no");
        label = L"SME";
        break;
    default: {
        // What READY says the session can do in the workspace.
        const bool tools = app->label.data && wcsstr(app->label.data, L"file tools");
        swprintf(value, VALUE_SIZE, tools ? L"ls, read, edit, write in the folder · edits ask first"
                                          : app->label.len ? L"none: this model only chats" : L"n/d");
        return L"Tools";
    }
    }
    swprintf(value, VALUE_SIZE, L"%ls%ls%ls", a, *a && *b ? glyphs.separator : L"", b);
    return label;
}

void status_view_draw(const struct app *app)
{
    const wchar_t *labels[ROWS];
    wchar_t values[ROWS][VALUE_SIZE];
    int count = 0, widest = 0;
    for (int i = 0; i < ROWS; i++) {
        labels[count] = status_row(app, i, values[count]);
        if (!labels[count]) continue;
        if (text_cells(values[count]) > widest) widest = text_cells(values[count]);
        count++;
    }
    const struct rect r = popup_centered(count, LABEL_WIDTH + widest), in = popup_inside(r);
    static const struct hint hints[] = {{L"Esc", L"close"}};
    popup_frame(r, L"Status", hints, 1);
    const int label = in.width >= 40 ? LABEL_WIDTH : 9;
    for (int i = 0; i < count && i < in.height; i++) {
        (void)draw_styled(in.y + i, in.x, labels[i], theme[ROLE_MUTED], label - 1);
        (void)draw_styled(in.y + i, in.x + label, values[i], theme[ROLE_TEXT], in.width - label);
    }
}

void status_view_handle_key(struct app *app, wint_t key, bool special)
{
    MEVENT event;
    if (special && key == KEY_MOUSE) (void)terminal_mouse(&event);
    else if (!special && key == 27) app->status_open = false;
}
