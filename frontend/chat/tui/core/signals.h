// Signal handling through a self-pipe, so poll() wakes on SIGWINCH, SIGCHLD and shutdown requests.
#pragma once

#include <signal.h>
#include <stdbool.h>

extern int signal_pipe[2];
extern volatile sig_atomic_t shutdown_requested, resize_requested;

// Create the wake-up pipe. Call before initscr().
bool signals_open(void);
// Install the handlers. Call after initscr(), which installs its own SIGWINCH handler.
bool signals_install(void);
// Empty the wake-up pipe.
void signals_drain(void);
void signals_close(void);
// In a forked child before exec: close the pipe and restore default dispositions.
void signals_reset_in_child(void);
