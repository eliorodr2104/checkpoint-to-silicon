#include "core/platform.h"
#include "views/overlays/settings_sheet.h"

#include <curses.h>
#include <stdint.h>
#include <string.h>

#include "app/actions.h"
#include "app/app.h"
#include "views/shared/draw.h"
#include "views/shared/menu_list.h"
#include "views/shared/popup.h"
#include "views/shared/theme.h"
#include "views/shared/viewport.h"


struct overview {
    enum setting fields[SETTING_COUNT];
    size_t count, selected;
};

static struct overview overview(const struct app *app)
{
    struct overview view = {0};
    for (enum setting i = 0; i < SETTING_COUNT; i++) {
        if (setting_page(i) != app->page || (app->page == PAGE_EXPERIMENTS && !setting_available(&app->settings, i))) continue;
        if (i == app->field) view.selected = view.count;
        view.fields[view.count++] = i;
    }
    return view;
}

static const char *mode_text(enum setting field, const char *value)
{
    if (!value[0] || !strcmp(value, "-")) return "Unavailable";
    if (field == KV_CACHE) {
        static const char *const labels[] = {"kv0  FP16 in RAM", "kv1  INT8 in RAM", "kv2  E4M3 in RAM",
            "kv3  INT8 keys, FP16 values in RAM", "kv4  KIVI in RAM", "kv5  Compact in RAM"};
        if (!strncmp(value, "kv", 2) && value[2] >= '0' && value[2] <= '5' && !value[3])
            return labels[value[2] - '0'];
        if (!strcmp(value, "disk5")) return "disk5  Compact on disk";
    }
    if (field == THEME) {
        if (!strcmp(value, "auto")) return "Auto · from the terminal";
        return !strcmp(value, "dark") ? "Dark" : "Light";
    }
    if (field == REASONING) return !strcmp(value, "show") ? "Shown" : "Hidden";
    if (field == DRAFT) {
        if (!strcmp(value, "default")) return "Runtime default";
        if (!strcmp(value, "lookup2")) return "Prompt lookup · up to 2 drafts";
        if (!strcmp(value, "dspark2")) return "DSpark · up to 2 drafts";
    }
    if (!strcmp(value, "off")) return "Off";
    if (!strcmp(value, "on")) return "On";
    if (!strcmp(value, "fixed-on")) return "On · fixed in this build";
    return value;
}

static const wchar_t *field_detail(const struct app *app)
{
    switch (app->field) {
    case RAM: return app->settings.max_gib ? L"Runtime budget for the next request." : L"Host RAM capacity is unavailable.";
    case OUTPUT: return L"Reasoning counts. Long answers can continue automatically.";
    case CONTEXT: return L"Token limit for the prompt and reply.";
    case EFFORT: return app->settings.modes[EFFORT].count ? L"Reasoning level used for the next reply." : L"No adjustable effort.";
    case KV_CACHE: return L"Where attention keeps past tokens, and in what precision. Enter lists the formats this decoder supports.";
    case QSA_INDEX: return L"On attends to indexed positions only: faster on long contexts, approximate. Off attends to the full retained history.";
    case EXPERT_BORROW: return L"Use spare prefill memory for extra expert slots during decode. Faster when routing repeats. Off keeps the usual pool.";
    case EXPERT_SCHEDULER: return L"Start expert reads early when a compiled schedule, spare slots and timing allow. Hides disk latency. Off reads on demand.";
    case PLE_PREFETCH: return L"Read per-layer embedding rows ahead of use during single-token decode. Hides disk latency. Off reads on demand.";
    case DRAFT: return L"Propose up to two tokens and verify them before use. Same output, fewer steps when drafts are right. Off advances one token at a time.";
    case THEME: return L"Colors for dark or light terminal backgrounds. Auto reads COLORFGBG and assumes dark when it is not set. Takes effect at once.";
    case REASONING: return L"Show the model's reasoning in the transcript. Same as Ctrl-T and /think. Takes effect at once.";
    case MOUSE: return L"On: the wheel scrolls the chat and clicks choose in menus. Off: the terminal selects and copies text. Takes effect at once.";
    default: return L"";
    }
}

// What the highlighted choice does, shown under the choice list. NULL when the name says enough.
static const wchar_t *choice_detail(enum setting field, const char *value)
{
    if (field == KV_CACHE) {
        if (!strcmp(value, "kv0")) return L"Full precision, largest. The reference format.";
        if (!strcmp(value, "kv1")) return L"INT8 keys and values: about half the size of kv0.";
        if (!strcmp(value, "kv2")) return L"E4M3 8-bit floats: about half the size of kv0.";
        if (!strcmp(value, "kv3")) return L"INT8 keys with FP16 values: keeps value precision.";
        if (!strcmp(value, "kv4")) return L"KIVI: very low-bit keys and values for the longest contexts. Lossier.";
        if (!strcmp(value, "kv5")) return L"Compact INT8 groups, all in RAM. Needed for drafts with disk5.";
        if (!strcmp(value, "disk5")) return L"Same format as kv5. Recent groups stay in RAM, older ones page to a temporary file, so context can exceed RAM. Prompt lookup works; DSpark does not.";
    }
    if (field == DRAFT) {
        if (!strcmp(value, "default")) return L"Whatever the runtime picks when nothing is set.";
        if (!strcmp(value, "off")) return L"One token per step. Works with every KV format.";
        if (!strcmp(value, "lookup2")) return L"Copies likely continuations from the prompt, then verifies them. Needs no extra model. Best when the reply repeats the context. Not with PLE read-ahead.";
        if (!strcmp(value, "dspark2")) return L"A small draft model proposes tokens. Needs KV0 in RAM.";
    }
    if (field == QSA_INDEX && !strcmp(value, "fixed-on")) return L"This build always uses the index.";
    if (field == THEME) {
        if (!strcmp(value, "auto")) return L"Light if COLORFGBG says the background is light, dark otherwise.";
        return !strcmp(value, "dark") ? L"Bright grays and violet, for dark backgrounds." : L"Dark grays and deep violet, for light backgrounds.";
    }
    return NULL;
}

// The value shown in the list. A change waiting for the backend replaces it and is marked "queued".
static void field_value(const struct app *app, enum setting field, wchar_t *out, size_t count)
{
    const char *queued = app->queue.has[field] ? app->queue.value[field] : NULL;
    const wchar_t *mark = queued ? L" · queued" : L"";
    if (setting_has_modes(field))
        swprintf(out, count, L"%hs%ls", mode_text(field, queued ? queued : app->settings.modes[field].current), mark);
    else if (queued)
        swprintf(out, count, L"%hs %ls%ls", queued, field == RAM ? L"GiB" : L"tokens", mark);
    else if (field == RAM)
        swprintf(out, count, L"%.3g GiB", (double)app->settings.ram_bytes / 1073741824.0);
    else if (field == OUTPUT)
        swprintf(out, count, L"%ju tokens", (uintmax_t)app->settings.output);
    else swprintf(out, count, L"%ju tokens", (uintmax_t)app->settings.context);
}

static const wchar_t *page_title(enum setting_page page)
{
    return page == PAGE_EXPERIMENTS ? L"Decoder experiments" : page == PAGE_INTERFACE ? L"Interface" : L"Local model settings";
}

// The page Tab leads to: the next one whose settings can be shown now.
static enum setting_page next_page(const struct app *app)
{
    for (int step = 1; step < PAGE_COUNT; step++) {
        const enum setting_page page = (app->page + step) % PAGE_COUNT;
        if (page == PAGE_INTERFACE || (app->ready && app->settings.native_context)) return page;
    }
    return app->page;
}

// The keys at the bottom edge for what the panel shows now.
static size_t panel_hints(const struct app *app, struct hint hints[4])
{
    static const wchar_t *const tab_names[PAGE_COUNT] = {L"settings", L"experiments", L"interface"};
    // A backend setting chosen during a reply waits for the reply to end.
    const wchar_t *apply = app->busy && !setting_is_local(app->field) ? L"queue" : L"apply";
    if (app->applying) { hints[0] = (struct hint){L"", L"Applying…"}; return 1; }
    if (!app->editing) {
        hints[0] = (struct hint){L"Tab", tab_names[next_page(app)]};
        hints[1] = (struct hint){L"↑↓", L"choose"};
        hints[2] = (struct hint){L"Enter", L"edit"};
        hints[3] = (struct hint){L"Esc", L"close"};
        return 4;
    }
    hints[0] = setting_has_modes(app->field) ? (struct hint){L"↑↓", L"choose"} : (struct hint){L"0-9", L"type"};
    hints[1] = (struct hint){L"Enter", apply};
    hints[2] = (struct hint){L"Esc", L"back"};
    return 3;
}

// One row of a list: the marker and the text, in the selection style when it is the current one.
static void draw_choice(int row, int left, int room, const wchar_t *text, bool current)
{
    if (current) (void)draw_styled(row, left, glyphs.select, theme[ROLE_ACCENT], 1);
    (void)draw_styled(row, left + 2, text, theme[current ? ROLE_SELECTED : ROLE_TEXT], room - 2);
}

enum { LIST_ROWS = 10, NAME_PAD = 22, CONTENT_WIDTH = 56 };

// The explanation under the list: what the field or the highlighted choice does, and which experiments this
// build lacks. Written into out; empty when there is none.
static void explanation(const struct app *app, wchar_t *out, size_t size)
{
    out[0] = L'\0';
    if (app->setting_error.len) return;
    if (app->editing) {
        const wchar_t *detail = setting_has_modes(app->field)
            ? choice_detail(app->field, app->settings.modes[app->field].levels[app->level]) : NULL;
        if (detail) swprintf(out, size, L"%ls", detail);
        return;
    }
    if (app->page == PAGE_EXPERIMENTS && !app->settings.modes[app->field].current[0]) return;
    size_t used = (size_t)swprintf(out, size, L"%ls", field_detail(app));
    // Name the experiments this decoder lacks, so a missing row reads as "not built in", not "hidden".
    size_t absent = 0;
    for (enum setting i = QSA_INDEX; app->page == PAGE_EXPERIMENTS && i < BACKEND_SETTING_COUNT; i++) {
        if (app->settings.modes[i].current[0] || used + wcslen(setting_names[i]) + 24 >= size) continue;
        used += (size_t)swprintf(out + used, size - used, L"%ls%ls", absent++ ? L", " : L"\nNot in this build: ", setting_names[i]);
    }
}

// Rows of the list, or of the value being typed, and their count.
static size_t list_count(const struct app *app, const struct overview *view)
{
    if (!app->editing) return view->count ? view->count : 2;
    return setting_has_modes(app->field) ? app->settings.modes[app->field].count : 2;
}

static size_t list_selected(const struct app *app, const struct overview *view)
{
    return !app->editing ? view->selected : setting_has_modes(app->field) ? app->level : 0;
}

// Rows a text takes wrapped to width.
static int wrapped_rows(const wchar_t *text, int width)
{
    struct viewport view = {.width = width};
    viewport_wrap(&view, text, wcslen(text), A_NORMAL);
    return (int)view.line;
}

// Cells the list needs: the widest row, the title and the hints, and room for a readable explanation.
static int list_width(const struct app *app, const struct overview *view)
{
    struct hint hints[4];
    const size_t hint_count = panel_hints(app, hints);
    int widest = popup_chrome_width(app->editing ? setting_names[app->field] : page_title(app->page), hints, hint_count);
    if (widest < 52) widest = 52;  // room for the explanation to read as prose
    wchar_t line[112];
    for (size_t i = 0; i < list_count(app, view); i++) {
        if (!app->editing && view->count) {
            wchar_t value[64];
            field_value(app, view->fields[i], value, 64);
            swprintf(line, 112, L"%-*ls %ls", NAME_PAD, setting_names[view->fields[i]], value);
        } else if (app->editing && setting_has_modes(app->field)) {
            swprintf(line, 112, L"%hs", mode_text(app->field, app->settings.modes[app->field].levels[i]));
        } else swprintf(line, 112, L"This build has no optional runtime features to switch.");
        if (2 + text_cells(line) > widest) widest = 2 + text_cells(line);
    }
    return widest;
}

struct sheet { struct rect frame, list; int explanation; };  // explanation: first row of the text under the rule

// The panel sized to what it shows now: the list (scrolling past LIST_ROWS), then a rule and the explanation or
// the error at the bottom.
static struct sheet sheet_layout(const struct app *app, const wchar_t *note)
{
    const struct overview view = overview(app);
    const int list = list_count(app, &view) < LIST_ROWS ? (int)list_count(app, &view) : LIST_ROWS;
    int width = list_width(app, &view);
    if (width > CONTENT_WIDTH) width = CONTENT_WIDTH;
    if (width > COLS - 2 - 2 * POPUP_PAD) width = COLS - 2 - 2 * POPUP_PAD;
    const int below = *note ? 1 + wrapped_rows(note, width) : 0;
    struct sheet sheet = {.frame = popup_centered(1 + list + 1 + below, width)};
    const struct rect in = popup_inside(sheet.frame);
    // When the screen is short the explanation gives way first, then the list scrolls.
    int list_rows = in.height - 2 - (below && in.height - 2 - list >= 2 ? below : 0);
    if (list_rows > list) list_rows = list;
    if (list_rows < 1) list_rows = in.height > 1 ? in.height - 1 : 1;
    sheet.list = (struct rect){in.y + 1, in.x, list_rows, in.width};
    sheet.explanation = below && in.height - 2 - list_rows >= 2 ? sheet.list.y + list_rows + 2 : -1;
    return sheet;
}

static void note_text(const struct app *app, wchar_t *out, size_t size)
{
    if (app->setting_error.len) swprintf(out, size, L"%ls", app->setting_error.data);
    else explanation(app, out, size);
}

void settings_sheet_draw(struct app *app)
{
    if (LINES < 8 || COLS < 12) return;
    wchar_t note[640];
    note_text(app, note, 640);
    const struct sheet sheet = sheet_layout(app, note);
    struct hint hints[4];
    const size_t hint_count = panel_hints(app, hints);
    popup_frame(sheet.frame, app->editing ? setting_names[app->field] : page_title(app->page), hints, hint_count);
    const struct rect area = sheet.list;
    const int left = area.x, room = area.width;
    const struct overview view = overview(app);
    const size_t count = list_count(app, &view), selected = list_selected(app, &view);
    const size_t first = first_choice(selected, area.height);
    int row = area.y;
    if (!app->editing && view.count) {
        for (size_t j = first; j < view.count && row < area.y + area.height; j++) {
            const enum setting i = view.fields[j];
            wchar_t value[64], line[112];
            field_value(app, i, value, 64);
            const int pad = room >= 36 ? NAME_PAD : 10;
            const wchar_t *name = room >= 36 ? setting_names[i] :
                i == EFFORT ? L"Effort" : i == RAM ? L"RAM" : i == OUTPUT ? L"Output" : i == CONTEXT ? L"Context" : setting_names[i];
            swprintf(line, 112, L"%-*ls %ls", pad, name, value);
            draw_choice(row++, left, room, line, j == view.selected);
        }
    } else if (!app->editing) {
        (void)draw_styled(row++, left, L"No experiments are available for this decoder.", theme[ROLE_TEXT], room);
        (void)draw_styled(row, left, L"This build has no optional runtime features to switch.", theme[ROLE_MUTED], room);
    } else if (setting_has_modes(app->field)) {
        for (size_t i = first; i < count && row < area.y + area.height; i++) {
            wchar_t name[64];
            swprintf(name, 64, L"%hs", mode_text(app->field, app->settings.modes[app->field].levels[i]));
            draw_choice(row++, left, room, name, i == app->level);
        }
    } else {
        wchar_t value[96], bounds[96];
        swprintf(value, 96, L"%hs", app->value);
        const uintmax_t max = app->field == RAM ? app->settings.max_gib : app->settings.native_context;
        const wchar_t *format = app->field == RAM ? L"Budget in GiB · host maximum %ju"
            : app->field == OUTPUT ? L"Tokens per generation · model maximum %ju" : L"Window in tokens · model maximum %ju";
        swprintf(bounds, 96, format, max);
        (void)draw_styled(row, left, glyphs.prompt, theme[ROLE_ACCENT], 1);
        (void)draw_styled(row++, left + 2, value, theme[ROLE_TEXT], room - 2);
        if (row < area.y + area.height) (void)draw_styled(row, left, bounds, theme[ROLE_MUTED], room);
    }
    popup_scrollbar(sheet.frame, first, (size_t)area.height, count);
    if (sheet.explanation < 0) {
        if (app->setting_error.len) (void)draw_styled(area.y + area.height, left, note, theme[ROLE_DANGER], room);
        return;
    }
    popup_rule(popup_inside(sheet.frame), sheet.explanation - 1, NULL);
    const int bottom = sheet.frame.y + sheet.frame.height - 1;
    struct viewport text = {.row = sheet.explanation, .rows = bottom - sheet.explanation, .width = room, .x = left, .paint = true};
    viewport_wrap(&text, note, wcslen(note), app->setting_error.len ? theme[ROLE_DANGER] : theme[ROLE_MUTED] | A_ITALIC);
}

static int next_page_overview(const struct app *app)
{
    const enum setting_page page = next_page(app);
    return page == PAGE_EXPERIMENTS ? EXPERIMENTS_OVERVIEW : page == PAGE_INTERFACE ? INTERFACE_OVERVIEW : SETTINGS_OVERVIEW;
}

void settings_sheet_handle_key(struct app *app, wint_t key, bool special)
{
    if (!special && (key == 27 || key == 19)) {  // Esc steps back, Ctrl-S closes
        if (app->editing && key == 27) app->editing = false;
        else app->panel = false;
        return;
    }
    if (!app->editing && !special && key == '\t') {
        app_open_settings(app, next_page_overview(app));
        return;
    }
    const struct overview view = overview(app);
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    if (special && key == KEY_MOUSE) {
        MEVENT click;
        wchar_t note[640];
        note_text(app, note, 640);
        const struct sheet sheet = sheet_layout(app, note);
        size_t choice;
        if (getmouse(&click) == ERR || !(click.bstate & BUTTON1_CLICKED) || (app->editing && !setting_has_modes(app->field)) ||
            !menu_list_hit(sheet.list, list_count(app, &view), list_selected(app, &view), click.y, &choice)) return;
        if (!app->editing) {
            if (!view.count) return;
            app->field = view.fields[choice];
        } else app->level = choice;
        enter = true;
    }
    const int delta = !special ? 0 : key == KEY_UP ? -1 : key == KEY_DOWN ? 1 : 0;
    if (!app->editing) {
        if (!view.count) return;
        if (delta) app->field = view.fields[(view.selected + view.count + delta) % view.count];
        else if (enter && key != KEY_MOUSE) app->field = view.fields[view.selected];
        if (enter) app_open_settings(app, app->field);
        return;
    }
    if (setting_has_modes(app->field)) {
        if (delta > 0 && app->level + 1 < app->settings.modes[app->field].count) app->level++;
        if (delta < 0 && app->level > 0) app->level--;
        if (enter) (void)app_apply_setting(app, app->field, app->settings.modes[app->field].levels[app->level]);
        return;
    }
    size_t len = strlen(app->value);
    if (!special && key >= '0' && key <= '9') {
        if (app->replace_value) len = 0;
        if (len + 1 < sizeof(app->value)) {
            app->value[len++] = (char)key;
            app->value[len] = '\0';
        }
        app->replace_value = false;
    } else if ((special && (key == KEY_BACKSPACE || key == KEY_DC)) || (!special && (key == 127 || key == 8 || key == 21))) {
        if (len) app->value[app->replace_value || key == 21 ? 0 : len - 1] = '\0';
        app->replace_value = false;
    } else if (enter) {
        if (app->replace_value) app->editing = false;
        else (void)app_apply_setting(app, app->field, app->value);
    }
}
