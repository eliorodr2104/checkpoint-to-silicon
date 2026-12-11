#include "core/platform.h"
#include "app/loop.h"

#include <curses.h>
#include <errno.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "app/app.h"
#include "app/input.h"
#include "app/session.h"
#include "core/signals.h"
#include "core/sys.h"
#include "views/chat/chat_view.h"
#include "views/overlays/help_view.h"
#include "views/overlays/palette.h"
#include "views/overlays/settings_sheet.h"
#include "views/overlays/status_view.h"

static void service_signals(struct app *app)
{
    signals_drain();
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

static void redraw(struct app *app)
{
    erase();
    const bool typing = chat_view_draw(app);
    // Popups lie over the chat, the one with the keyboard on top.
    if (app->status_open) status_view_draw(app);
    if (app->help) help_view_draw(app);
    if (app->panel) settings_sheet_draw(app);
    if (app->palette) palette_draw(app);  // last: it leaves the cursor in its query
    // Set once per frame, so the cursor never blinks on and off between the views.
    curs_set(app->palette || (typing && !app->status_open && !app->help && !app->panel));
    refresh();
    app->redraw = false;
}

#define SPINNER_MS 100
#define SAMPLE_MS 1000

// Reads the machine's memory, CPU and GPU once a second for the status line.
static void sample_machine(struct app *app)
{
    const int64_t now = clock_ms();
    if (now < app->next_sample) return;
    machine_sample(&app->readings.machine, app->child.pid, now);
    app->next_sample = now + SAMPLE_MS;
    app->redraw = true;
}

// How long poll() may sleep: until the backend must be closed, the stop grace period ends, the spinner needs its
// next frame or the machine its next sample.
static int poll_timeout(const struct app *app)
{
    const struct child *child = &app->child;
    int timeout = session_timeout(app);
    if (child->closing || child->exited) {
        const int64_t delay = child->deadline - clock_ms();
        const int closing = delay < 0 ? 0 : (int)delay;
        if (timeout < 0 || closing < timeout) timeout = closing;
    }
    if (app->busy && (timeout < 0 || timeout > SPINNER_MS)) timeout = SPINNER_MS;
    const int64_t sample = app->next_sample - clock_ms();
    const int next = sample < 0 ? 0 : (int)sample;
    if (timeout < 0 || next < timeout) timeout = next;
    return timeout;
}

void app_run(struct app *app)
{
    bool buffered_keys = false;
    while (!app->quit || app->child.pid > 0) {
        service_signals(app);
        if (app->quit) session_stop(app);
        session_tick(app);
        if (app->quit && app->child.pid <= 0) break;
        if (app->discard_input) {
            (void)flushinp();
            app->discard_input = false;
            buffered_keys = false;
        }
        if (!app->quit) sample_machine(app);
        if (app->redraw && !app->quit) redraw(app);
        struct child *child = &app->child;
        struct pollfd fds[] = {{app->quit ? -1 : STDIN_FILENO, POLLIN, 0}, {signal_pipe[0], POLLIN, 0},
            {child->output, POLLIN, 0}, {child->error, POLLIN, 0}, {child->send.len ? child->input : -1, POLLOUT, 0}};
        const int timeout = buffered_keys ? 0 : poll_timeout(app);
        const int count = poll(fds, sizeof(fds) / sizeof(*fds), timeout);
        if (count < 0) { if (errno != EINTR) app->quit = true; continue; }
        if (app->busy) app->redraw = true;
        if (fds[1].revents) service_signals(app);
        if (fds[2].revents) {
            if (!session_read(app)) {
                app_notice(app, L"Invalid or incomplete backend response.");
                session_stop(app);
            } else if (child->output < 0 && !child->exited && !child->closing) {
                session_tick(app);
                if (child->pid > 0 && !child->exited) {
                    app_notice(app, L"Backend output closed. Use /reset to open a new session.");
                    session_stop(app);
                }
            }
        }
        if (fds[3].revents) child_drain_errors(child);
        if (fds[4].revents && !child_flush(child)) {
            app_notice(app, L"Backend input closed.");
            session_stop(app);
        }
        if (fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) app->quit = true;
        if (!app->quit && !app->discard_input && (buffered_keys || fds[0].revents & POLLIN)) {
            buffered_keys = app_read_keys(app, 128) == 128;
        }
    }
}
