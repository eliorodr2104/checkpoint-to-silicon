// The Python session process: pipes, outgoing queue and exit handling. Knows nothing about the UI state.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "core/buffer.h"

enum { CHILD_ERRORS = 512 };

struct child {
    pid_t pid;
    int input, output, error;
    bool closing, term_sent, exited;
    int64_t deadline;
    struct buffer read, send;
    size_t sent;
    char errors[CHILD_ERRORS];  // the end of what it wrote to stderr
    size_t errors_len;
};

#define CHILD_NONE ((struct child){.input = -1, .output = -1, .error = -1})

// Starts argv[0] with stdin, stdout and stderr piped, in its own process group.
// On failure *child is untouched.
bool child_spawn(struct child *child, char *const argv[]);

// Queues one "VERB<TAB>hex(text)\n" frame. Fails if the pipe is closed, a frame is already queued or text is too large.
bool child_enqueue(struct child *child, const char *verb, const char *text, size_t size);
// Writes the queued frame. False if the pipe broke, true if finished or would block.
bool child_flush(struct child *child);

// Asks the session to quit and starts the shutdown timer. False if there is nothing to close.
bool child_request_close(struct child *child);

// Reads available output and calls on_frame for each complete line. False on a protocol or memory error.
bool child_read(struct child *child, bool (*on_frame)(void *context, char *line, size_t length), void *context);
void child_drain_errors(struct child *child);

// Detects the exit of the session and of all it started, and escalates SIGTERM to SIGKILL. True when child_finish should
// be called.
bool child_tick(struct child *child);
// Closes the pipes and reaps the process. False if it is not reaped yet. On success *child is reset to CHILD_NONE and
// why says what went wrong, when that is known: the last line on stderr, or the signal that ended it.
bool child_finish(struct child *child, bool *expected, bool *failed, char why[CHILD_ERRORS + 1]);
