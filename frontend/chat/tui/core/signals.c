#include "core/platform.h"
#include "core/signals.h"

#include <errno.h>
#include <unistd.h>

#include "core/sys.h"

int signal_pipe[2] = {-1, -1};
volatile sig_atomic_t shutdown_requested, resize_requested;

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

bool signals_open(void)
{
    return make_pipe(signal_pipe) && nonblocking(signal_pipe[0]) && nonblocking(signal_pipe[1]);
}

bool signals_install(void)
{
    return watch_signal(SIGCHLD, on_signal) && watch_signal(SIGINT, on_signal) &&
        watch_signal(SIGTERM, on_signal) && watch_signal(SIGHUP, on_signal) && watch_signal(SIGWINCH, on_signal) &&
        watch_signal(SIGPIPE, SIG_IGN);
}

void signals_drain(void)
{
    char bytes[128];
    while (read(signal_pipe[0], bytes, sizeof(bytes)) > 0) {}
}

void signals_close(void)
{
    close_fd(&signal_pipe[0]);
    close_fd(&signal_pipe[1]);
}

void signals_reset_in_child(void)
{
    signals_close();
    (void)watch_signal(SIGPIPE, SIG_DFL);
    (void)watch_signal(SIGCHLD, SIG_DFL);
    (void)watch_signal(SIGINT, SIG_DFL);
    (void)watch_signal(SIGTERM, SIG_DFL);
    (void)watch_signal(SIGHUP, SIG_DFL);
    (void)watch_signal(SIGWINCH, SIG_DFL);
}
