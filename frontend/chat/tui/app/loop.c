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
#include "views/overlays/settings_sheet.h"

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
    if (app->help) help_view_draw(app);
    else {
        chat_view_draw(app);
        if (app->panel) settings_sheet_draw(app);
    }
    refresh();
    app->redraw = false;
}

// How long poll() may sleep: until the backend must be closed, or the stop grace period ends.
static int poll_timeout(const struct app *app)
{
    const struct child *child = &app->child;
    int timeout = session_timeout(app);
    if (child->closing || child->exited) {
        const int64_t delay = child->deadline - clock_ms();
        const int closing = delay < 0 ? 0 : (int)delay;
        if (timeout < 0 || closing < timeout) timeout = closing;
    }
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
        if (app->redraw && !app->quit) redraw(app);
        struct child *child = &app->child;
        struct pollfd fds[] = {{app->quit ? -1 : STDIN_FILENO, POLLIN, 0}, {signal_pipe[0], POLLIN, 0},
            {child->output, POLLIN, 0}, {child->error, POLLIN, 0}, {child->send.len ? child->input : -1, POLLOUT, 0}};
        const int timeout = buffered_keys ? 0 : poll_timeout(app);
        const int count = poll(fds, sizeof(fds) / sizeof(*fds), timeout);
        if (count < 0) { if (errno != EINTR) app->quit = true; continue; }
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
            wint_t value;
            int code;
            unsigned keys = 0;
            while (keys < 128 && !app->quit && !app->discard_input && (code = get_wch(&value)) != ERR) {
                app_handle_key(app, value, code == KEY_CODE_YES);
                keys++;
            }
            buffered_keys = keys == 128;
        }
    }
}
