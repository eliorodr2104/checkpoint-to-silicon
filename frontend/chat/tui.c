#define _DARWIN_C_SOURCE
#define _XOPEN_SOURCE 700
#define _XOPEN_SOURCE_EXTENDED 1

#include <curses.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <locale.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

enum { MAX_FRAME = 16 * 1024 * 1024, MAX_PROMPT = 65536, IO_BATCH = 65536, NONCE_MAX = 256 };

struct buffer { char *data; size_t len, cap; };
struct wide { wchar_t *data; size_t len, cap; };
struct message { const wchar_t *role; struct wide text, thought; bool has_thought; };
enum setting { EFFORT, RAM, CONTEXT, SETTING_COUNT };
static const char *const setting_keys[] = {"effort", "ram", "context"};
static const wchar_t *const setting_names[] = {L"Reasoning effort", L"RAM budget", L"Context window"};
struct settings {
    uint64_t ram_bytes, max_gib, context, native_context;
    char effort[16], levels[16][16];
    size_t count;
};
struct model { struct wide label; char *binary, *directory; };
struct child {
    pid_t pid;
    int input, output, error;
    bool closing, term_sent, exited, errors;
    int status;
    int64_t deadline;
    struct buffer read, send;
    size_t sent;
};
struct app {
    struct model *models;
    size_t model_count, selected;
    int active, pending;
    char *python, *session, *workspace;
    struct child child;
    struct message *messages;
    size_t count, capacity, assistant;
    struct wide prompt, label, workspace_label;
    size_t cursor, top, shown, history_rows;
    size_t help_top, suggestion;
    int model_hit_end, settings_hit;
    struct settings settings;
    bool panel, editing, applying, replace_value;
    enum setting field;
    size_t level;
    char value[32];
    struct wide setting_error;
    uint64_t context_used, context_limit;
    bool picker, quit, ready, busy, follow, redraw, confirm, discard_input;
    bool show_reasoning, help, dismiss_suggestions;
    char nonce[NONCE_MAX + 1];
    const wchar_t *status;
};

static int thought_style = A_DIM;
static int accent_style = A_BOLD;
static int signal_pipe[2] = {-1, -1};
static volatile sig_atomic_t shutdown_requested, resize_requested;

static void on_signal(int number)
{
    const int saved = errno;
    if (number == SIGWINCH) resize_requested = 1;
    else if (number != SIGCHLD) shutdown_requested = 1;
    const char wake = 0;
    if (signal_pipe[1] >= 0) (void)write(signal_pipe[1], &wake, 1);
    errno = saved;
}

static bool watch_signal(int number, void (*handler)(int))
{
    struct sigaction action = {.sa_handler = handler};
    sigemptyset(&action.sa_mask);
    return sigaction(number, &action, NULL) == 0;
}

static int64_t clock_ms(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) < 0) return 0;
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static void close_fd(int *fd)
{
    if (*fd >= 0) (void)close(*fd);
    *fd = -1;
}

static bool nonblocking(int fd)
{
    const int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

static bool make_pipe(int pair[2])
{
    if (pipe(pair) < 0) return false;
    if (fcntl(pair[0], F_SETFD, FD_CLOEXEC) == 0 && fcntl(pair[1], F_SETFD, FD_CLOEXEC) == 0) return true;
    close_fd(&pair[0]);
    close_fd(&pair[1]);
    return false;
}

static void *grow(void *memory, size_t *capacity, size_t need, size_t element)
{
    if (need <= *capacity) return memory;
    if (need > SIZE_MAX / element) return NULL;
    size_t size = *capacity ? *capacity : 64;
    while (size < need && size <= SIZE_MAX / element / 2) size *= 2;
    if (size < need) size = need;
    void *p = realloc(memory, size * element);
    if (p) *capacity = size;
    return p;
}

static bool append_wide(struct wide *out, const wchar_t *text, size_t size)
{
    if (!size) return true;
    if (size >= SIZE_MAX - out->len) return false;
    wchar_t *p = grow(out->data, &out->cap, out->len + size + 1, sizeof(*p));
    if (!p) return false;
    out->data = p;
    memcpy(p + out->len, text, size * sizeof(*p));
    out->len += size;
    p[out->len] = L'\0';
    return true;
}

static bool append_text(struct wide *out, const char *text, size_t size)
{
    mbstate_t state = {0};
    wchar_t chunk[256];
    size_t count = 0;
    while (size) {
        wchar_t value;
        size_t used = mbrtowc(&value, text, size, &state);
        if (used == (size_t)-1 || used == (size_t)-2 || !used) {
            value = L'\uFFFD';
            used = 1;
            memset(&state, 0, sizeof(state));
        }
        if (value == L'\t') value = L' ';
        else if (value != L'\n' && (value < 32 || (value >= 127 && value <= 159) || !iswprint(value))) value = L'\uFFFD';
        chunk[count++] = value;
        if (count == sizeof(chunk) / sizeof(*chunk)) {
            if (!append_wide(out, chunk, count)) return false;
            count = 0;
        }
        text += used;
        size -= used;
    }
    return append_wide(out, chunk, count);
}

static void clear_wide(struct wide *text)
{
    text->len = 0;
    if (text->data) text->data[0] = L'\0';
}

static void clear_confirmation(struct app *app)
{
    app->confirm = false;
    app->nonce[0] = '\0';
}

static void clear_chat(struct app *app)
{
    for (size_t i = 0; i < app->count; i++) {
        free(app->messages[i].text.data);
        free(app->messages[i].thought.data);
    }
    app->panel = app->editing = app->applying = false;
    app->settings = (struct settings){0};
    clear_wide(&app->setting_error);
    app->count = 0;
    app->assistant = SIZE_MAX;
    app->top = 0;
    app->follow = true;
    app->busy = false;
    app->help = false;
    app->context_limit = 0;
    app->cursor = 0;
    clear_wide(&app->prompt);
    clear_wide(&app->label);
    clear_confirmation(app);
}

static struct wide *new_message(struct app *app, const wchar_t *role)
{
    struct message *items = grow(app->messages, &app->capacity, app->count + 1, sizeof(*items));
    if (!items) return NULL;
    app->messages = items;
    items[app->count] = (struct message){.role = role};
    return &items[app->count++].text;
}

static void show_notice(struct app *app, const wchar_t *message)
{
    struct wide *out = new_message(app, L"System");
    if (!out || !append_wide(out, message, wcslen(message))) app->status = L"Out of memory";
    app->redraw = true;
}

static int hex_value(char byte)
{
    if (byte >= '0' && byte <= '9') return byte - '0';
    if (byte >= 'a' && byte <= 'f') return byte - 'a' + 10;
    if (byte >= 'A' && byte <= 'F') return byte - 'A' + 10;
    return -1;
}

static bool enqueue(struct child *child, const char *verb, const char *text, size_t size)
{
    if (child->input < 0 || child->send.len || size > (MAX_FRAME - 32) / 2) return false;
    static const char digits[] = "0123456789abcdef";
    size_t prefix = strlen(verb);
    size_t length = prefix + size * 2 + 2;
    char *data = grow(child->send.data, &child->send.cap, length, 1);
    if (!data) return false;
    child->send.data = data;
    memcpy(data, verb, prefix);
    data[prefix++] = '\t';
    for (size_t i = 0; i < size; i++) {
        const unsigned byte = (unsigned char)text[i];
        data[prefix++] = digits[byte >> 4];
        data[prefix++] = digits[byte & 15];
    }
    data[prefix] = '\n';
    child->send.len = length;
    child->sent = 0;
    return true;
}

static bool flush_send(struct child *child)
{
    while (child->sent < child->send.len) {
        const ssize_t sent = write(child->input, child->send.data + child->sent, child->send.len - child->sent);
        if (sent > 0) child->sent += (size_t)sent;
        else if (sent < 0 && errno == EINTR) continue;
        else if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
        else return false;
    }
    child->sent = child->send.len = 0;
    return true;
}

static void stop_child(struct app *app)
{
    struct child *child = &app->child;
    clear_confirmation(app);
    app->ready = app->busy = app->applying = false;
    if (child->pid <= 0 || child->closing) return;
    if (child->input >= 0 && enqueue(child, "QUIT", "", 0)) (void)flush_send(child);
    close_fd(&child->input);
    child->closing = true;
    child->deadline = clock_ms() + 150;
    app->status = L"Closing session";
    app->redraw = true;
}

static bool read_count(const char **cursor, const char *end, uint64_t *count)
{
    const char *p = *cursor;
    uint64_t value = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        const unsigned digit = (unsigned)(*p++ - '0');
        if (value > (UINT64_MAX - digit) / 10) return false;
        value = value * 10 + digit;
    }
    if (p == *cursor) return false;
    *cursor = p;
    *count = value;
    return true;
}

static bool read_context(struct app *app, const char *text, size_t size)
{
    const char *end = text + size;
    uint64_t used, limit;
    if (!read_count(&text, end, &used) || text == end || *text++ != ' ' ||
        !read_count(&text, end, &limit) || text != end || !limit) return false;
    app->context_used = used;
    app->context_limit = limit;
    return true;
}

static bool read_settings(struct app *app, char *wire, size_t size)
{
    struct settings cfg = {0};
    char levels[256];
    int consumed = 0;
    wire[size] = '\0';
    if (memchr(wire, '\0', size) || strncmp(wire, "effort ", 7) ||
        sscanf(wire + 7, "%15[a-z0-9-] %255[a-z0-9,-]%n", cfg.effort, levels, &consumed) != 2)
        return false;
    const char *p = wire + 7 + consumed, *end = wire + size;
    if (strncmp(p, "\nram ", 5)) return false;
    p += 5;
    if (!read_count(&p, end, &cfg.ram_bytes) || p == end || *p++ != ' ' ||
        !read_count(&p, end, &cfg.max_gib) || strncmp(p, "\ncontext ", 9)) return false;
    p += 9;
    if (!read_count(&p, end, &cfg.context) || p == end || *p++ != ' ' ||
        !read_count(&p, end, &cfg.native_context) || p != end || !cfg.context ||
        cfg.context > cfg.native_context) return false;
    if (strcmp(levels, "-")) {
        bool found = false;
        char *next = levels, *name;
        while ((name = strsep(&next, ",")) != NULL) {
            if (!*name || strlen(name) >= sizeof(cfg.effort) || cfg.count >= 16) return false;
            strcpy(cfg.levels[cfg.count++], name);
            found |= !strcmp(name, cfg.effort);
        }
        if (!found) return false;
    } else if (strcmp(cfg.effort, "-")) return false;
    app->settings = cfg;
    return true;
}

static struct message *assistant_message(struct app *app)
{
    if (app->assistant == SIZE_MAX) {
        if (!new_message(app, L"Assistant")) return NULL;
        app->assistant = app->count - 1;
    }
    return &app->messages[app->assistant];
}

static bool receive_frame(struct app *app, char *line, size_t length)
{
    char *wire = memchr(line, '\t', length);
    if (!wire || wire == line || memchr(line, '\0', (size_t)(wire - line))) return false;
    const size_t hex_size = length - (size_t)(wire + 1 - line);
    if (hex_size % 2) return false;
    *wire++ = '\0';
    const size_t size = hex_size / 2;
    for (size_t i = 0; i < size; i++) {
        const int hi = hex_value(wire[i * 2]), lo = hex_value(wire[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        wire[i] = (char)(hi * 16 + lo);
    }
    if (!strcmp(line, "READY")) {
        clear_wide(&app->label);
        if (!append_text(&app->label, wire, size)) return false;
        app->ready = true;
        app->status = L"Ready";
    } else if (!strcmp(line, "SETTINGS")) {
        if (!read_settings(app, wire, size)) return false;
    } else if (!strcmp(line, "CONTEXT")) {
        if (!read_context(app, wire, size)) return false;
    } else if (!strcmp(line, "DONE")) {
        if (size) return false;
        app->assistant = SIZE_MAX;
        app->busy = app->applying = false;
        clear_confirmation(app);
        app->status = app->ready ? L"Ready" : L"Waiting for backend";
    } else if (!strcmp(line, "TEXT")) {
        struct message *msg = assistant_message(app);
        if (!msg || !append_text(&msg->text, wire, size)) return false;
        app->status = L"Responding";
    } else if (!strcmp(line, "STATS")) {
        struct wide *stats = new_message(app, L"Performance");
        if (!size || !stats || !append_text(stats, wire, size)) return false;
    } else if (!strcmp(line, "THINK")) {
        app->status = L"Thinking…";
        struct message *msg = assistant_message(app);
        if (!msg || !append_text(&msg->thought, wire, size)) return false;
        msg->has_thought = true;
    } else if (!strcmp(line, "CONFIRM")) {
        const char *boundary = memchr(wire, '\n', size);
        if (!app->ready || !app->busy || app->confirm || !boundary || boundary == wire) return false;
        const size_t nonce_size = (size_t)(boundary - wire);
        if (nonce_size > NONCE_MAX) return false;
        for (size_t i = 0; i < nonce_size; i++)
            if ((unsigned char)wire[i] < 32 || (unsigned char)wire[i] >= 127) return false;
        memcpy(app->nonce, wire, nonce_size);
        app->nonce[nonce_size] = '\0';
        struct wide *preview = new_message(app, L"Confirm action");
        if (!preview || !append_text(preview, boundary + 1, size - nonce_size - 1)) return false;
        app->confirm = app->discard_input = app->follow = true;
        app->panel = app->editing = app->picker = app->help = false;
        app->assistant = SIZE_MAX;
        app->status = L"Waiting for confirmation";
    } else if (!strcmp(line, "TOOL") || !strcmp(line, "ERROR")) {
        const bool error = strcmp(line, "ERROR") == 0;
        struct wide *out = app->applying && app->panel && error
            ? &app->setting_error : new_message(app, error ? L"Error" : L"Tool");
        if (!out || !append_text(out, wire, size)) return false;
        app->assistant = SIZE_MAX;
        app->status = error ? L"Backend error" : L"Tool activity";
    } else return false;
    app->redraw = true;
    return true;
}

static bool read_output(struct app *app)
{
    struct child *child = &app->child;
    struct buffer *buffer = &child->read;
    char block[8192];
    size_t total = 0;
    while (child->output >= 0 && total < IO_BATCH) {
        const ssize_t got = read(child->output, block, sizeof(block));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
        if (got <= 0) {
            close_fd(&child->output);
            return got == 0 && (child->closing || buffer->len == 0);
        }
        total += (size_t)got;
        if (child->closing) continue;
        size_t offset = 0;
        while (offset < (size_t)got) {
            const char *newline = memchr(block + offset, '\n', (size_t)got - offset);
            const size_t size = newline ? (size_t)(newline - (block + offset)) : (size_t)got - offset;
            if (size > MAX_FRAME - buffer->len) return false;
            char *dest = grow(buffer->data, &buffer->cap, buffer->len + size + 1, 1);
            if (!dest) return false;
            buffer->data = dest;
            memcpy(dest + buffer->len, block + offset, size);
            buffer->len += size;
            if (newline) {
                dest[buffer->len] = '\0';
                if (!receive_frame(app, dest, buffer->len)) return false;
                buffer->len = 0;
            }
            offset += size + (newline != NULL);
        }
    }
    return true;
}

static void drain_errors(struct child *child)
{
    char block[8192];
    for (size_t total = 0; child->error >= 0 && total < IO_BATCH;) {
        const ssize_t got = read(child->error, block, sizeof(block));
        if (got > 0) total += (size_t)got, child->errors = true;
        else if (got < 0 && errno == EINTR) continue;
        else if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
        else close_fd(&child->error);
    }
}

static bool spawn_backend(struct app *app)
{
    int pipes[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    bool opened = make_pipe(pipes[0]) && make_pipe(pipes[1]) && make_pipe(pipes[2]);
    if (opened) opened = nonblocking(pipes[0][1]) && nonblocking(pipes[1][0]) && nonblocking(pipes[2][0]);
    struct model *model = &app->models[app->active];
    char *argv[] = {app->python, "-u", app->session, "--binary", model->binary, "--model", model->directory,
                    "--workspace", app->workspace, NULL};
    const pid_t pid = opened ? fork() : -1;
    if (pid == 0) {
        if (setpgid(0, 0) < 0) _exit(126);
        if (dup2(pipes[0][0], STDIN_FILENO) < 0 || dup2(pipes[1][1], STDOUT_FILENO) < 0 ||
            dup2(pipes[2][1], STDERR_FILENO) < 0) _exit(126);
        for (int i = 0; i < 3; i++) {
            close_fd(&pipes[i][0]);
            close_fd(&pipes[i][1]);
        }
        close_fd(&signal_pipe[0]);
        close_fd(&signal_pipe[1]);
        (void)watch_signal(SIGPIPE, SIG_DFL);
        (void)watch_signal(SIGCHLD, SIG_DFL);
        (void)watch_signal(SIGINT, SIG_DFL);
        (void)watch_signal(SIGTERM, SIG_DFL);
        (void)watch_signal(SIGHUP, SIG_DFL);
        (void)watch_signal(SIGWINCH, SIG_DFL);
        execv(app->python, argv);
        const char error[] = "Could not start the Python backend.\n";
        (void)write(STDERR_FILENO, error, sizeof(error) - 1);
        _exit(127);
    }
    if (pid > 0) (void)setpgid(pid, pid);
    close_fd(&pipes[0][0]);
    close_fd(&pipes[1][1]);
    close_fd(&pipes[2][1]);
    if (pid < 0) {
        close_fd(&pipes[0][1]);
        close_fd(&pipes[1][0]);
        close_fd(&pipes[2][0]);
        show_notice(app, L"Could not start the backend. Use /reset to try again.");
        app->status = L"Backend unavailable";
        return false;
    }
    app->child = (struct child){.pid = pid, .input = pipes[0][1], .output = pipes[1][0], .error = pipes[2][0]};
    app->status = L"Starting session";
    app->redraw = true;
    return true;
}

static void finish_child(struct app *app)
{
    struct child *child = &app->child;
    const bool expected = child->closing;
    const bool failed = child->status != CLD_EXITED || child->errors;
    close_fd(&child->input);
    close_fd(&child->output);
    close_fd(&child->error);
    int status;
    pid_t reaped;
    do { reaped = waitpid(child->pid, &status, WNOHANG); } while (reaped < 0 && errno == EINTR);
    if (!reaped) return;
    free(child->read.data);
    free(child->send.data);
    *child = (struct child){.input = -1, .output = -1, .error = -1};
    clear_confirmation(app);
    app->ready = app->busy = app->applying = false;
    app->assistant = SIZE_MAX;
    if (!expected) {
        show_notice(app, failed ? L"Backend stopped with an error. Use /reset to open a new session."
                                : L"Backend disconnected. Use /reset to open a new session.");
        app->status = L"Disconnected";
    }
    app->redraw = true;
}

static void tick_child(struct app *app)
{
    struct child *child = &app->child;
    if (child->pid > 0) {
        const int64_t now = clock_ms();
        if (!child->exited) {
            siginfo_t info = {0};
            if (waitid(P_PID, (id_t)child->pid, &info, WNOHANG | WNOWAIT | WEXITED) == 0 && info.si_pid) {
                /* The unreaped leader still pins the group ID. Clean up any backend descendants first. */
                (void)kill(-child->pid, SIGKILL);
                child->exited = true;
                child->status = info.si_status ? CLD_KILLED : info.si_code;
                child->deadline = now + 1000;
                close_fd(&child->input);
            }
        }
        if (child->exited) {
            if (child->closing || child->output < 0 || now >= child->deadline) finish_child(app);
        } else if (child->closing && now >= child->deadline) {
            (void)kill(-child->pid, child->term_sent ? SIGKILL : SIGTERM);
            child->term_sent = true;
            child->deadline = now + 500;
        }
    }
    if (child->pid <= 0 && app->pending >= 0 && !app->quit) {
        app->active = app->pending;
        app->pending = -1;
        (void)spawn_backend(app);
    }
}

static void select_model(struct app *app, int index, const wchar_t *message)
{
    stop_child(app);
    clear_chat(app);
    app->pending = index;
    app->picker = false;
    if (message) show_notice(app, message);
    app->redraw = true;
}

static int character_width(wchar_t value)
{
    const int width = wcwidth(value);
    return width < 0 ? 1 : width;
}

static void draw_text(int y, int x, const wchar_t *text, size_t size, int width)
{
    if (width <= 0 || !text || y < 0 || y >= LINES || x < 0 || x >= COLS) return;
    size_t count = 0;
    for (; count < size && text[count] != L'\n'; count++) {
        const int cells = character_width(text[count]);
        if (cells > width) break;
        width -= cells;
    }
    if (count) (void)mvaddnwstr(y, x, text, count > INT_MAX ? INT_MAX : (int)count);
}

static void draw_label(int row, int col, const wchar_t *label)
{
    draw_text(row, col, label, wcslen(label), COLS - col - 1);
}

static const struct { const wchar_t *name, *description; } commands[] = {
    {L"/models", L"Choose a model"},
    {L"/settings", L"Local model settings"},
    {L"/effort",  L"Change reasoning effort"},
    {L"/ram",     L"Change the RAM budget"},
    {L"/context", L"Change the context window"},
    {L"/think",   L"Show or hide reasoning"},
    {L"/reset",  L"Start a new conversation"},
    {L"/help",   L"Show shortcuts"},
    {L"/quit",   L"Exit chat"}
};

static size_t suggestions(const struct app *app, size_t *matches)
{
    size_t n = 0;
    if (app->confirm || app->picker || app->dismiss_suggestions || !app->prompt.len || app->prompt.data[0] != L'/') return 0;
    for (size_t i = 0; i < sizeof(commands) / sizeof(*commands); i++) {
        if (!wcscmp(commands[i].name, L"/effort") && !app->settings.count) continue;
        if (wcsncmp(commands[i].name, app->prompt.data, app->prompt.len) == 0) matches[n++] = i;
    }
    return n;
}

struct viewport { size_t line, start; int row, rows, width, x; bool paint; const wchar_t *edge; };

static void history_line(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    if (view->paint && view->line >= view->start && view->line - view->start < (size_t)view->rows) {
        const int row = view->row + (int)(view->line - view->start);
        if (view->edge) {
            attron(A_DIM);
            draw_text(row, view->x - 2, view->edge, 1, 1);
            attroff(A_DIM);
        }
        attron(attr);
        draw_text(row, view->x, text, length, view->width);
        attroff(attr);
    }
    view->line++;
}

static void wrapped_text(struct viewport *view, const wchar_t *text, size_t length, int attr)
{
    size_t from = 0;
    while (from < length) {
        size_t end = from;
        int width = 0;
        while (end < length && text[end] != L'\n') {
            int cells = character_width(text[end]);
            if (width + cells > view->width) break;
            width += cells;
            end++;
        }
        history_line(view, text + from, end - from, attr);
        if (end < length && text[end] == L'\n') ++end;
        if (end == from) ++end;
        from = end;
    }
}

static void history(const struct app *app, struct viewport *view)
{
    const int width = view->width;
    view->x = 3;
    view->width = width - 2;
    for (size_t i = 0; i < app->count; i++) {
        const struct message *msg = &app->messages[i];
        const bool assistant = !wcscmp(msg->role, L"Assistant");
        const bool stats = !wcscmp(msg->role, L"Performance");
        const bool active = app->busy && app->assistant == i;
        if (!stats) {
            view->edge = L"╭";
            const wchar_t *role = assistant && app->active >= 0 && app->models[app->active].label.len
                ? app->models[app->active].label.data : msg->role;
            history_line(view, role, wcslen(role), assistant ? accent_style : A_BOLD);
            view->edge = L"│";
        }
        if (msg->has_thought) {
            const wchar_t *caption = app->show_reasoning ? L"Reasoning" : L"Reasoning  ▸";
            if (active && !msg->text.len) caption = app->show_reasoning ? L"Thinking…" : L"Thinking…  Ctrl-T to show";
            history_line(view, caption, wcslen(caption), thought_style);
            if (app->show_reasoning) wrapped_text(view, msg->thought.data, msg->thought.len, thought_style);
        }
        wrapped_text(view, msg->text.data, msg->text.len, stats ? A_DIM : A_NORMAL);
        view->edge = stats ? NULL : L"╰";
        history_line(view, NULL, 0, A_NORMAL);
        view->edge = NULL;
    }
    view->width = width;
}

static void help_lines(const struct app *app, struct viewport *view)
{
    static const struct { const wchar_t *heading, *text; } sections[] = {
        {L"Navigation", L"Tab, F2 or a click on the model opens its picker beside the prompt.\n"
            L"F3 or /settings opens effort, RAM budget and context window.\n"
            L"Type / for commands. Arrows select, Tab completes, Enter runs, Esc closes.\n"
            L"Up / Down selects a model. Enter opens it. Esc goes back.\n"
            L"PgUp / PgDn scrolls chat, a tool preview, or this help."},
        {L"Chat", L"Enter sends your prompt.\n"
            L"Ctrl-T or /think shows or hides model reasoning for all turns in this session.\n"
            L"/reset starts a new session. Ctrl-C cancels a response and starts a new session.\n"
            L"Ctrl-D or /quit exits. F1 or /help opens this help."},
        {L"Workspace tools", L"When a tool asks to make a change, review the preview.\n"
            L"Press y to approve that action or n to decline it."},
    };
    for (size_t i = 0; i < sizeof(sections) / sizeof(*sections); i++) {
        wrapped_text(view, sections[i].heading, wcslen(sections[i].heading), A_BOLD);
        wrapped_text(view, sections[i].text, wcslen(sections[i].text), A_NORMAL);
        history_line(view, NULL, 0, A_NORMAL);
    }
    history_line(view, L"Project folder", wcslen(L"Project folder"), A_BOLD);
    wrapped_text(view, app->workspace_label.data, app->workspace_label.len, A_NORMAL);
}

static void draw_help(struct app *app)
{
    curs_set(0);
    attron(A_BOLD);
    draw_label(0, 1, L"C2Si  Help");
    attroff(A_BOLD);
    if (LINES < 4 || COLS < 4) return;
    struct viewport view = {.row = 2, .rows = LINES - 3, .width = COLS - 2, .x = 1};
    help_lines(app, &view);
    const size_t bottom = view.line > (size_t)view.rows ? view.line - (size_t)view.rows : 0;
    if (app->help_top > bottom) app->help_top = bottom;
    view.line = 0;
    view.start = app->help_top;
    view.paint = true;
    help_lines(app, &view);
    draw_label(LINES - 1, 1, L"Esc Close  ↑/↓ Scroll");
}

static void draw_context(const struct app *app, int row, int x)
{
    wchar_t text[96] = L"Context n/d";
    if (app->context_limit) {
        const uintmax_t used = app->context_used, limit = app->context_limit;
        const double percent = 100.0 * (double)used / (double)limit;
        int n = swprintf(text, 96, L"Context %ju / %ju tokens (%.1f%%)", used, limit, percent);
        if (n < 0 || n >= COLS - x - 1) n = swprintf(text, 96, L"%ju/%ju · %.0f%%", used, limit, percent);
        if (n < 0 || n >= COLS - x - 1) (void)swprintf(text, 96, L"%.0f%%", percent);
    }
    int start = COLS - 1 - (int)wcslen(text);
    draw_label(row, start < x ? x : start, text);
}

static int menu_rows(size_t count)
{
    const int room = LINES - 7;
    return room <= 0 ? 0 : count < (size_t)room ? (int)count : room;
}

static size_t first_choice(size_t selected, int rows)
{
    return selected >= (size_t)rows ? selected + 1 - (size_t)rows : 0;
}

static void draw_chat(struct app *app)
{
    if (LINES < 8 || COLS < 12) {
        curs_set(0);
        draw_label(0, 0, L"Resize terminal");
        return;
    }
    const int width = COLS - 2;
    const int model_row = LINES - 1;
    const int divider = LINES - 3;
    size_t matches[sizeof(commands) / sizeof(*commands)];
    const size_t count = app->picker ? app->model_count : suggestions(app, matches);
    const int rows = menu_rows(count);
    const int menu_top = divider - rows;
    attron(A_BOLD);
    draw_label(0, 1, L"C2Si");
    attroff(A_BOLD);
    attron(A_DIM);
    const wchar_t *detail = app->status;
    if (!wcscmp(detail, L"Ready")) {
        detail = app->label.data ? wcschr(app->label.data, L'·') : NULL;
        if (detail) {
            detail++;
            if (*detail == L' ') detail++;
        }
    } else if (!wcscmp(detail, L"Thinking…") || !wcscmp(detail, L"Responding")) detail = NULL;
    const int detail_col = detail && COLS >= 45 ? COLS - 1 - (int)wcslen(detail) : COLS;
    draw_text(0, 8, app->workspace_label.data, app->workspace_label.len, detail_col - 10);
    if (detail && detail_col > 8) draw_label(0, detail_col, detail);
    attroff(A_DIM);
    struct viewport view = {.row = 2, .rows = menu_top > 2 ? menu_top - 2 : 0, .width = width};
    history(app, &view);
    const size_t bottom = view.line > (size_t)view.rows ? view.line - (size_t)view.rows : 0;
    if (app->follow || app->top > bottom) app->top = bottom;
    app->shown = bottom;
    app->history_rows = (size_t)view.rows;
    view.line = 0;
    view.start = app->top;
    view.paint = true;
    history(app, &view);
    if (rows) {
        const size_t selected = app->picker ? app->selected : app->suggestion;
        const size_t first = first_choice(selected, rows);
        for (int i = 0; i < rows; i++) {
            const size_t choice = first + (size_t)i;
            const bool current = selected == choice;
            const wchar_t *name = app->picker ? app->models[choice].label.data : commands[matches[choice]].name;
            if (current) attron(A_REVERSE);
            draw_label(menu_top + i, 1, current ? L"›" : L" ");
            if (name) draw_label(menu_top + i, 3, name);
            if (!app->picker) draw_label(menu_top + i, 12, commands[matches[choice]].description);
            if (current) attroff(A_REVERSE);
        }
    }
    attron(A_DIM);
    (void)mvhline(divider, 1, ACS_HLINE, width);
    if (rows) draw_label(divider, 2, app->picker ? L" Models · Enter select · Esc " : L" Commands · Tab complete · Enter run ");
    attroff(A_DIM);
    const int model = app->pending >= 0 ? app->pending : app->active;
    const struct wide *label = &app->models[model].label;
    const int max_chip = width / 3;
    attron(accent_style);
    draw_label(model_row, 1, L"▾");
    draw_text(model_row, 3, label->data, label->len, max_chip - 2);
    app->model_hit_end = getcurx(stdscr);
    attroff(accent_style);
    app->settings_hit = app->model_hit_end + 2;
    const wchar_t *settings_label = COLS >= 40 ? L"F3 Settings" : L"F3";
    draw_label(model_row, app->settings_hit, settings_label);
    draw_context(app, model_row, app->settings_hit + (int)wcslen(settings_label) + 2);
    curs_set(!app->confirm && !app->picker);
    if (app->confirm) {
        draw_label(LINES - 2, 1, COLS >= 35 ? L"Allow this action? [y] Yes  [n] No" : L"Allow? y/n");
    } else {
        draw_label(LINES - 2, 1, L"›");
        int room = COLS - 5, cells = 0;
        size_t first = app->cursor;
        while (first && cells + character_width(app->prompt.data[first - 1]) < room) {
            cells += character_width(app->prompt.data[first - 1]);
            --first;
        }
        if (app->prompt.len) draw_text(LINES - 2, 3, app->prompt.data + first, app->prompt.len - first, room);
        else if (!app->picker) {
            attron(A_DIM);
            draw_label(LINES - 2, 3, L"Write a message…  / for commands");
            attroff(A_DIM);
        }
        (void)move(LINES - 2, 3 + cells);
    }
}

static void open_settings(struct app *app, int field)
{
    if (!app->ready || app->busy || !app->settings.native_context) {
        show_notice(app, app->busy ? L"Settings can be changed between turns." : L"Session settings are unavailable.");
        return;
    }
    app->panel = true;
    app->picker = false;
    app->field = field < 0 ? (app->settings.count ? EFFORT : RAM) : (enum setting)field;
    app->editing = field >= 0 && (field != EFFORT || app->settings.count) && (field != RAM || app->settings.max_gib);
    app->level = 0;
    while (app->level + 1 < app->settings.count && strcmp(app->settings.levels[app->level], app->settings.effort))
        app->level++;
    if (app->field == RAM)
        snprintf(app->value, sizeof(app->value), "%ju", (uintmax_t)(app->settings.ram_bytes >> 30));
    else
        snprintf(app->value, sizeof(app->value), "%ju", (uintmax_t)app->settings.context);
    app->replace_value = true;
    clear_wide(&app->setting_error);
}

static bool apply_setting(struct app *app, const char *value)
{
    char setting[80];
    int length = snprintf(setting, sizeof(setting), "%s %s", setting_keys[app->field], value);
    if (!*value || length < 0 || (size_t)length >= sizeof(setting) ||
        !enqueue(&app->child, "SET", setting, (size_t)length)) return false;
    app->applying = app->busy = true;
    app->editing = false;
    app->status = L"Applying settings…";
    clear_wide(&app->setting_error);
    return true;
}

struct panel_bounds { int y, x, height, width; };

static struct panel_bounds panel_bounds(const struct app *app)
{
    int height = app->editing && app->field == EFFORT ? 5 + (int)app->settings.count : 11;
    if (height < 8) height = 8;
    if (height > LINES) height = LINES;
    int width = COLS < 56 ? COLS : 56;
    return (struct panel_bounds){(LINES - height) / 2, (COLS - width) / 2, height, width};
}

static void field_value(const struct app *app, enum setting field, wchar_t *out, size_t count)
{
    if (field == EFFORT)
        swprintf(out, count, L"%hs", app->settings.count ? app->settings.effort : "Unavailable");
    else if (field == RAM)
        swprintf(out, count, L"%.3g GiB", (double)app->settings.ram_bytes / 1073741824.0);
    else swprintf(out, count, L"%ju tokens", (uintmax_t)app->settings.context);
}

static void draw_settings(struct app *app)
{
    curs_set(0);
    if (LINES < 8 || COLS < 12) return;
    const struct panel_bounds b = panel_bounds(app);
    WINDOW *panel = derwin(stdscr, b.height, b.width, b.y, b.x);
    if (!panel) return;
    werase(panel);
    box(panel, 0, 0);
    delwin(panel);
    const int left = b.x + 2, room = b.width - 4;
    int row = b.y + 1;
    attron(A_BOLD);
    const wchar_t *heading = app->editing ? setting_names[app->field] : L"Local model settings";
    draw_text(row, left, heading, wcslen(heading), room);
    attroff(A_BOLD);
    row += 2;
    const wchar_t *hint = L"↑↓ select   Enter edit   Esc close";
    if (!app->editing) {
        for (int i = 0; i < SETTING_COUNT; i++) {
            wchar_t value[64], line[112];
            field_value(app, (enum setting)i, value, 64);
            const int pad = room >= 32 ? 20 : 10;
            const wchar_t *name = room >= 32 ? setting_names[i] :
                i == EFFORT ? L"Effort" : i == RAM ? L"RAM" : L"Context";
            swprintf(line, 112, L"%-*ls %ls", pad, name, value);
            const int style = i == (int)app->field ? A_REVERSE : A_NORMAL;
            attron(style);
            draw_text(row++, left, line, wcslen(line), room);
            attroff(style);
        }
    } else if (app->field == EFFORT) {
        const int area = b.height - 5;
        const size_t first = first_choice(app->level, area);
        for (size_t i = first; i < app->settings.count && row < b.y + b.height - 2; i++) {
            wchar_t name[32];
            swprintf(name, 32, L"%hs", app->settings.levels[i]);
            const int style = i == app->level ? A_REVERSE : A_NORMAL;
            attron(style);
            draw_text(row++, left, name, wcslen(name), room);
            attroff(style);
        }
        hint = L"↑↓ select   Enter apply   Esc back";
    } else {
        wchar_t value[96], bounds[96];
        swprintf(value, 96, L"› %hs", app->value);
        const uintmax_t max = app->field == RAM ? app->settings.max_gib : app->settings.native_context;
        swprintf(bounds, 96, app->field == RAM ? L"Budget in GiB · host maximum %ju" : L"Window in tokens · model maximum %ju", max);
        draw_text(row++, left, value, wcslen(value), room);
        draw_text(row, left, bounds, wcslen(bounds), room);
        hint = L"Type a value   Enter apply   Esc back";
    }
    if (!app->editing && !app->setting_error.len && row + 1 < b.y + b.height - 2) {
        const wchar_t *detail = app->field == RAM
            ? (app->settings.max_gib ? L"Runtime budget for the next request." : L"Host RAM capacity is unavailable.")
            : app->field == CONTEXT ? L"Token limit for the prompt and reply."
            : app->settings.count ? L"Reasoning level used for the next reply." : L"This model has no adjustable effort.";
        attron(A_DIM);
        draw_text(row + 1, left, detail, wcslen(detail), room);
        attroff(A_DIM);
    }
    if (!app->editing && app->setting_error.len) {
        struct viewport view = {.row=row, .rows=b.y + b.height - 2 - row, .width=room, .x=left, .paint=true};
        if (view.rows > 0) wrapped_text(&view, app->setting_error.data, app->setting_error.len, A_BOLD);
        else hint = app->setting_error.data;
    }
    if (app->applying) hint = L"Applying…";
    attron(A_DIM);
    draw_text(b.y + b.height - 2, left, hint, wcslen(hint), room);
    attroff(A_DIM);
}

static void settings_key(struct app *app, wint_t key, bool special)
{
    if (app->applying) return;
    if ((!special && key == 27) || (special && key == KEY_F(3))) {
        if (app->editing && key != KEY_F(3)) app->editing = false;
        else app->panel = false;
        return;
    }
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    if (special && key == KEY_MOUSE) {
        MEVENT click;
        const struct panel_bounds b = panel_bounds(app);
        if (getmouse(&click) == ERR || !(click.bstate & BUTTON1_CLICKED)) return;
        int choice = click.y - b.y - 3;
        if (click.x <= b.x || click.x >= b.x + b.width - 1 || choice < 0 ||
            click.y >= b.y + b.height - 2) return;
        if (!app->editing && choice < SETTING_COUNT) app->field = (enum setting)choice;
        else if (app->editing && app->field == EFFORT) {
            size_t i = first_choice(app->level, b.height - 5) + (size_t)choice;
            if (i >= app->settings.count) return;
            app->level = i;
        } else return;
        enter = true;
    }
    const int delta = !special ? 0 : key == KEY_UP ? -1 : key == KEY_DOWN ? 1 : 0;
    if (!app->editing) {
        if (delta) app->field = (enum setting)(((int)app->field + delta + SETTING_COUNT) % SETTING_COUNT);
        if (enter) open_settings(app, app->field);
        return;
    }
    if (app->field == EFFORT) {
        if (delta > 0 && app->level + 1 < app->settings.count) app->level++;
        if (delta < 0 && app->level > 0) app->level--;
        if (enter) (void)apply_setting(app, app->settings.levels[app->level]);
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
        else (void)apply_setting(app, app->value);
    }
}

static void send_prompt(struct app *app)
{
    const wchar_t *prompt = app->prompt.data;
    if (!prompt || !app->prompt.len) return;
    if (!wcscmp(prompt, L"/settings")) {
        clear_wide(&app->prompt);
        app->cursor = 0;
        open_settings(app, -1);
        return;
    }
    for (int i = 0; i < SETTING_COUNT && prompt[0] == L'/'; i++) {
        wchar_t command[20];
        int n = swprintf(command, 20, L"/%hs", setting_keys[i]);
        if (n <= 0 || wcsncmp(prompt, command, (size_t)n) || (prompt[n] && prompt[n] != L' ')) continue;
        const wchar_t *arg = prompt + n;
        while (*arg == L' ') arg++;
        open_settings(app, i);
        if (*arg && app->panel) {
            char value[32];
            size_t len = wcstombs(value, arg, sizeof(value));
            if (len < sizeof(value) && (i != EFFORT || app->settings.count)) (void)apply_setting(app, value);
            else {
                app->editing = false;
                const wchar_t *error = L"This setting value is unavailable.";
                (void)append_wide(&app->setting_error, error, wcslen(error));
            }
        }
        clear_wide(&app->prompt);
        app->cursor = 0;
        return;
    }
    if (!wcscmp(prompt, L"/models")) {
        app->selected = (size_t)app->active;
        app->picker = true;
        clear_wide(&app->prompt);
        app->cursor = 0;
        return;
    }
    if (!wcscmp(prompt, L"/reset")) {
        select_model(app, app->active, L"Reset opened a new session.");
        return;
    }
    if (!wcscmp(prompt, L"/quit")) {
        app->quit = true;
        return;
    }
    if (!wcscmp(prompt, L"/think") || !wcscmp(prompt, L"/help")) {
        if (!wcscmp(prompt, L"/think")) app->show_reasoning = !app->show_reasoning;
        else {
            app->help = true;
            app->help_top = 0;
        }
        clear_wide(&app->prompt);
        app->cursor = 0;
        return;
    }
    if (!app->ready || app->busy) return;
    mbstate_t state = {0};
    const wchar_t *start = prompt;
    size_t bytes = wcsrtombs(NULL, &start, 0, &state);
    if (bytes == (size_t)-1 || !bytes) return;
    if (bytes > MAX_PROMPT) {
        app->status = L"Prompt exceeds 64 KiB in UTF-8";
        return;
    }
    char *encoded = malloc(bytes + 1);
    struct wide *message = NULL;
    if (encoded) {
        memset(&state, 0, sizeof(state));
        start = prompt;
        if (wcsrtombs(encoded, &start, bytes + 1, &state) == bytes && enqueue(&app->child, "SEND", encoded, bytes))
            message = new_message(app, L"You");
        free(encoded);
    }
    if (!message || !append_wide(message, prompt, app->prompt.len)) {
        show_notice(app, L"Could not prepare the prompt. Use /reset to start a new session.");
        stop_child(app);
        return;
    }
    app->assistant = SIZE_MAX;
    app->busy = app->follow = true;
    app->status = L"Processing prompt…";
    app->cursor = 0;
    clear_wide(&app->prompt);
}

static void edit_prompt(struct app *app, wint_t key, bool special)
{
    struct wide *prompt = &app->prompt;
    if (special && key == KEY_LEFT) { if (app->cursor) --app->cursor; }
    else if (special && key == KEY_RIGHT) { if (app->cursor < prompt->len) ++app->cursor; }
    else if ((special && key == KEY_HOME) || (!special && key == 1)) app->cursor = 0;
    else if ((special && key == KEY_END) || (!special && key == 5)) app->cursor = prompt->len;
    else if ((special && key == KEY_BACKSPACE) || (!special && (key == 127 || key == 8))) {
        if (app->cursor) {
            --app->cursor;
            wmemmove(prompt->data + app->cursor, prompt->data + app->cursor + 1, prompt->len - app->cursor);
            --prompt->len;
        }
    } else if (special && key == KEY_DC) {
        if (app->cursor < prompt->len) {
            wmemmove(prompt->data + app->cursor, prompt->data + app->cursor + 1, prompt->len - app->cursor);
            --prompt->len;
        }
    } else if (!special && key == 21) {
        clear_wide(prompt);
        app->cursor = 0;
    } else if ((special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'))) send_prompt(app);
    else if (!special && iswprint(key) && !(key >= 127 && key <= 159) && prompt->len < MAX_PROMPT) {
        wchar_t *p = grow(prompt->data, &prompt->cap, prompt->len + 2, sizeof(*p));
        if (!p) { app->status = L"Out of memory"; return; }
        prompt->data = p;
        wmemmove(p + app->cursor + 1, p + app->cursor, prompt->len - app->cursor);
        p[app->cursor++] = (wchar_t)key;
        p[++prompt->len] = L'\0';
    }
}

static void input_key(struct app *app, wint_t key, bool special)
{
    app->redraw = true;
    if (special && key == KEY_RESIZE) return;
    if (!special && key == 4) { app->quit = true; return; }
    if (!special && key == 3) {
        if (app->applying) return;
        if (!app->picker && (app->busy || app->confirm))
            select_model(app, app->active, L"Request cancelled. Opened a new session.");
        else app->quit = true;
        return;
    }
    if (app->panel) { settings_key(app, key, special); return; }
    if (app->help) {
        const size_t page = LINES > 4 ? (size_t)(LINES - 4) : 1;
        if ((special && key == KEY_F(1)) || (!special && key == 27)) {
            app->help = false;
            if (app->confirm) app->discard_input = true;
        } else if (special && (key == KEY_UP || key == KEY_PPAGE)) {
            const size_t step = key == KEY_UP ? 1 : page;
            app->help_top = app->help_top > step ? app->help_top - step : 0;
        } else if (special && (key == KEY_DOWN || key == KEY_NPAGE)) {
            app->help_top += key == KEY_DOWN ? 1 : page;
        }
        return;
    }
    if (special && key == KEY_F(3) && !app->confirm) { open_settings(app, -1); return; }
    if (special && key == KEY_F(1)) {
        app->help = true;
        app->help_top = 0;
        return;
    }
    bool enter = (special && key == KEY_ENTER) || (!special && (key == '\n' || key == '\r'));
    size_t matches[sizeof(commands) / sizeof(*commands)];
    size_t n = suggestions(app, matches);
    if (special && key == KEY_MOUSE) {
        MEVENT click;
        if (getmouse(&click) == ERR || !(click.bstate & BUTTON1_CLICKED) || app->confirm || LINES < 8 || COLS < 12) return;
        if (click.y == LINES - 1 && click.x >= app->settings_hit &&
            click.x < app->settings_hit + (COLS >= 40 ? 11 : 2)) {
            open_settings(app, -1);
            return;
        }
        if (click.y == LINES - 1 && click.x >= 1 && click.x < app->model_hit_end) {
            app->selected = (size_t)app->active;
            app->picker = !app->picker;
            return;
        }
        const int rows = menu_rows(app->picker ? app->model_count : n);
        const int end = LINES - 3;
        if (!rows || click.y < end - rows || click.y >= end) return;
        size_t *choice = app->picker ? &app->selected : &app->suggestion;
        *choice = first_choice(*choice, rows) + (size_t)(click.y - end + rows);
        enter = true;
    }
    if (app->picker) {
        if (special && key == KEY_UP && app->selected) --app->selected;
        else if (special && key == KEY_DOWN && app->selected + 1 < app->model_count) ++app->selected;
        else if (enter) {
            if (app->active == (int)app->selected && app->ready) app->picker = false;
            else {
                struct wide draft = app->prompt;
                const size_t cursor = app->cursor;
                app->prompt = (struct wide){0};
                select_model(app, (int)app->selected, NULL);
                app->prompt = draft;
                app->cursor = cursor;
            }
        } else if ((!special && (key == 27 || key == '\t')) || (special && key == KEY_F(2))) {
            if (app->active >= 0) app->picker = false;
            else app->quit = true;
        }
        return;
    }
    if (!special && key == 20) {
        app->show_reasoning = !app->show_reasoning;
        return;
    }
    if (special && (key == KEY_PPAGE || key == KEY_NPAGE)) {
        const size_t page = app->history_rows > 1 ? app->history_rows - 1 : 1;
        if (key == KEY_PPAGE) {
            app->top = app->top > page ? app->top - page : 0;
            app->follow = false;
        } else {
            app->top += page;
            app->follow = app->top >= app->shown;
        }
        return;
    }
    if (app->confirm) {
        if (!special && (key == 'y' || key == 'Y' || key == 'n' || key == 'N')) {
            const bool yes = key == 'y' || key == 'Y';
            if (enqueue(&app->child, yes ? "YES" : "NO", app->nonce, strlen(app->nonce))) {
                clear_confirmation(app);
                app->status = L"Waiting for backend";
            }
        }
        return;
    }
    if (n) {
        if (special && key == KEY_UP) { app->suggestion = (app->suggestion + n - 1) % n; return; }
        if (special && key == KEY_DOWN) { app->suggestion = (app->suggestion + 1) % n; return; }
        if (!special && key == 27) { app->dismiss_suggestions = true; return; }
        if (enter || (!special && key == '\t')) {
            const wchar_t *name = commands[matches[app->suggestion]].name;
            clear_wide(&app->prompt);
            if (!append_wide(&app->prompt, name, wcslen(name))) { app->cursor = 0; return; }
            app->cursor = app->prompt.len;
            app->suggestion = 0;
            if (enter) send_prompt(app);
            return;
        }
    }
    if ((special && key == KEY_F(2)) || (!special && key == '\t')) {
        app->selected = (size_t)app->active;
        app->picker = true;
        return;
    }
    app->suggestion = 0;
    app->dismiss_suggestions = false;
    edit_prompt(app, key, special);
}

static void signals(struct app *app)
{
    char bytes[128];
    while (read(signal_pipe[0], bytes, sizeof(bytes)) > 0) {}
    if (shutdown_requested) app->quit = true;
    if (resize_requested) {
        resize_requested = 0;
        struct winsize size;
        if (ioctl(STDIN_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_row && size.ws_col) {
            (void)resizeterm(size.ws_row, size.ws_col);
            clearok(stdscr, TRUE);
            app->redraw = true;
        }
    }
}

static void run(struct app *app)
{
    bool buffered_keys = false;
    while (!app->quit || app->child.pid > 0) {
        signals(app);
        if (app->quit) stop_child(app);
        tick_child(app);
        if (app->quit && app->child.pid <= 0) break;
        if (app->discard_input) {
            (void)flushinp();
            app->discard_input = false;
            buffered_keys = false;
        }
        if (app->redraw && !app->quit) {
            erase();
            if (app->help) draw_help(app);
            else {
                draw_chat(app);
                if (app->panel) draw_settings(app);
            }
            refresh();
            app->redraw = false;
        }
        struct child *child = &app->child;
        struct pollfd fds[] = {{app->quit ? -1 : STDIN_FILENO, POLLIN, 0}, {signal_pipe[0], POLLIN, 0},
            {child->output, POLLIN, 0}, {child->error, POLLIN, 0}, {child->send.len ? child->input : -1, POLLOUT, 0}};
        const int64_t delay = child->deadline - clock_ms();
        const int timeout = buffered_keys ? 0 : child->closing || child->exited ? (delay < 0 ? 0 : (int)delay) : -1;
        const int count = poll(fds, sizeof(fds) / sizeof(*fds), timeout);
        if (count < 0) { if (errno != EINTR) app->quit = true; continue; }
        if (fds[1].revents) signals(app);
        if (fds[2].revents) {
            if (!read_output(app)) {
                show_notice(app, L"Invalid or incomplete backend response.");
                stop_child(app);
            } else if (child->output < 0 && !child->exited && !child->closing) {
                tick_child(app);
                if (child->pid > 0 && !child->exited) {
                    show_notice(app, L"Backend output closed. Use /reset to open a new session.");
                    stop_child(app);
                }
            }
        }
        if (fds[3].revents) drain_errors(child);
        if (fds[4].revents && !flush_send(child)) {
            show_notice(app, L"Backend input closed.");
            stop_child(app);
        }
        if (fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) app->quit = true;
        if (!app->quit && !app->discard_input && (buffered_keys || fds[0].revents & POLLIN)) {
            wint_t value;
            int code;
            unsigned keys = 0;
            while (keys < 128 && !app->quit && !app->discard_input && (code = get_wch(&value)) != ERR) {
                input_key(app, value, code == KEY_CODE_YES);
                keys++;
            }
            buffered_keys = keys == 128;
        }
    }
}

int main(int argc, char **argv)
{
    if (argc < 7 || (argc - 4) % 3 || !isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
        fputs("C2Si chat requires a terminal and a model catalog.\n", stderr);
        return 2;
    }
    if (!setlocale(LC_CTYPE, "") || MB_CUR_MAX == 1) (void)setlocale(LC_CTYPE, "en_US.UTF-8");
    const size_t count = (size_t)(argc - 4) / 3;
    struct app app = {.model_count = count, .active = -1, .pending = 0, .python = argv[1], .session = argv[2],
                      .workspace = argv[3], .child = {.input = -1, .output = -1, .error = -1},
                      .assistant = SIZE_MAX,
                      .follow = true, .redraw = true, .status = L"Choose a model"};
    app.models = calloc(count, sizeof(*app.models));
    if (!app.models || !make_pipe(signal_pipe) || !nonblocking(signal_pipe[0]) || !nonblocking(signal_pipe[1])) return 1;
    for (size_t i = 0; i < count; i++) {
        char **entry = argv + 4 + i * 3;
        if (!append_text(&app.models[i].label, entry[0], strlen(entry[0]))) return 1;
        app.models[i].binary = entry[1];
        app.models[i].directory = entry[2];
    }
    if (!append_text(&app.workspace_label, app.workspace, strlen(app.workspace))) return 1;
    if (!initscr()) return 1;
    (void)raw();
    (void)noecho();
    (void)keypad(stdscr, TRUE);
    (void)nodelay(stdscr, TRUE);
    (void)set_escdelay(25);
    (void)mousemask(BUTTON1_CLICKED, NULL);
    if (has_colors() && start_color() == OK && use_default_colors() == OK) {
        if (COLORS >= 256 && init_pair(1, 249, -1) == OK) thought_style = COLOR_PAIR(1);
        if (init_pair(2, COLOR_CYAN, -1) == OK) accent_style = COLOR_PAIR(2) | A_BOLD;
    }
    const bool signals_ok = watch_signal(SIGCHLD, on_signal) && watch_signal(SIGINT, on_signal) &&
        watch_signal(SIGTERM, on_signal) && watch_signal(SIGHUP, on_signal) && watch_signal(SIGWINCH, on_signal) &&
        watch_signal(SIGPIPE, SIG_IGN);
    if (signals_ok) run(&app);
    endwin();
    clear_chat(&app);
    free(app.messages);
    free(app.prompt.data);
    free(app.label.data);
    free(app.setting_error.data);
    free(app.workspace_label.data);
    for (size_t i = 0; i < count; i++) free(app.models[i].label.data);
    free(app.models);
    close_fd(&signal_pipe[0]);
    close_fd(&signal_pipe[1]);
    return signals_ok ? 0 : 1;
}
