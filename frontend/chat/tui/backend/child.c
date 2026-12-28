#include "core/platform.h"
#include "backend/child.h"

#include <errno.h>
#include <libproc.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "core/limits.h"
#include "core/signals.h"
#include "core/sys.h"

bool child_enqueue(struct child *child, const char *verb, const char *text, size_t size)
{
    if (child->input < 0 || child->send.len || size > (MAX_FRAME - 32) / 2) return false;
    static const char digits[] = "0123456789abcdef";
    size_t prefix = strlen(verb);
    size_t length = prefix + size * 2 + 2;
    char *data = array_grow(child->send.data, &child->send.cap, length, 1);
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

bool child_flush(struct child *child)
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

bool child_request_close(struct child *child)
{
    if (child->pid <= 0 || child->closing) return false;
    if (child->input >= 0 && child_enqueue(child, "QUIT", "", 0)) (void)child_flush(child);
    close_fd(&child->input);
    child->closing = true;
    child->deadline = clock_ms() + 150;
    return true;
}

bool child_read(struct child *child, bool (*on_frame)(void *context, char *line, size_t length), void *context)
{
    struct buffer *buffer = &child->read;
    char block[8192];
    size_t total = 0;
    while (child->output >= 0 && total < IO_BATCH) {
        const ssize_t got = read(child->output, block, sizeof(block));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
        if (got <= 0) {
            // The end of the process follows, and says why. child_tick ends one that stays.
            close_fd(&child->output);
            if (!child->closing) child->deadline = clock_ms() + 1000;
            return got == 0;
        }
        total += (size_t)got;
        if (child->closing) continue;
        size_t offset = 0;
        while (offset < (size_t)got) {
            const char *newline = memchr(block + offset, '\n', (size_t)got - offset);
            const size_t size = newline ? (size_t)(newline - (block + offset)) : (size_t)got - offset;
            if (size > MAX_FRAME - buffer->len) return false;
            char *dest = array_grow(buffer->data, &buffer->cap, buffer->len + size + 1, 1);
            if (!dest) return false;
            buffer->data = dest;
            memcpy(dest + buffer->len, block + offset, size);
            buffer->len += size;
            if (newline) {
                dest[buffer->len] = '\0';
                if (!on_frame(context, dest, buffer->len)) return false;
                buffer->len = 0;
            }
            offset += size + (newline != NULL);
        }
    }
    return true;
}

static void keep_error(struct child *child, const char *text, size_t size)
{
    if (size > CHILD_ERRORS) text += size - CHILD_ERRORS, size = CHILD_ERRORS;
    const size_t kept = child->errors_len > CHILD_ERRORS - size ? CHILD_ERRORS - size : child->errors_len;
    memmove(child->errors, child->errors + child->errors_len - kept, kept);
    memcpy(child->errors + kept, text, size);
    child->errors_len = kept + size;
}

void child_drain_errors(struct child *child)
{
    char block[8192];
    for (size_t total = 0; child->error >= 0 && total < IO_BATCH;) {
        const ssize_t got = read(child->error, block, sizeof(block));
        if (got > 0) total += (size_t)got, keep_error(child, block, (size_t)got);
        else if (got < 0 && errno == EINTR) continue;
        else if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
        else close_fd(&child->error);
    }
}

bool child_spawn(struct child *child, char *const argv[])
{
    int pipes[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    bool opened = make_pipe(pipes[0]) && make_pipe(pipes[1]) && make_pipe(pipes[2]);
    if (opened) opened = nonblocking(pipes[0][1]) && nonblocking(pipes[1][0]) && nonblocking(pipes[2][0]);
    const pid_t pid = opened ? fork() : -1;
    if (pid == 0) {
        // Only here, not in the parent too: of two calls at the same moment, macOS can fail either with EPERM.
        if (setpgid(0, 0) < 0) _exit(126);
        if (dup2(pipes[0][0], STDIN_FILENO) < 0 || dup2(pipes[1][1], STDOUT_FILENO) < 0 ||
            dup2(pipes[2][1], STDERR_FILENO) < 0) _exit(126);
        for (int i = 0; i < 3; i++) {
            close_fd(&pipes[i][0]);
            close_fd(&pipes[i][1]);
        }
        signals_reset_in_child();
        execv(argv[0], argv);
        const char error[] = "Could not start the Python backend.\n";
        (void)write(STDERR_FILENO, error, sizeof(error) - 1);
        _exit(127);
    }
    close_fd(&pipes[0][0]);
    close_fd(&pipes[1][1]);
    close_fd(&pipes[2][1]);
    if (pid < 0) {
        close_fd(&pipes[0][1]);
        close_fd(&pipes[1][0]);
        close_fd(&pipes[2][0]);
        return false;
    }
    *child = (struct child){.pid = pid, .input = pipes[0][1], .output = pipes[1][0], .error = pipes[2][0]};
    return true;
}

bool child_tick(struct child *child)
{
    const int64_t now = clock_ms();
    if (!child->exited) {
        siginfo_t info = {0};
        if (waitid(P_PID, (id_t)child->pid, &info, WNOHANG | WNOWAIT | WEXITED) == 0 && info.si_pid) {
            /* The unreaped leader still pins the group ID. Clean up any backend descendants first. */
            (void)kill(-child->pid, SIGKILL);
            child->exited = true;
            child->deadline = now + 3000;
            close_fd(&child->input);
        }
    }
    if (child->exited) {
        // The decoder stays in the group until all of its memory is back, which the next session counts on.
        pid_t group[2];
        const bool alone = proc_listpids(PROC_PGRP_ONLY, (uint32_t)child->pid, group, sizeof(group)) <= (int)sizeof(*group);
        return (alone && (child->closing || child->output < 0)) || now >= child->deadline;
    }
    if ((child->closing || child->output < 0) && now >= child->deadline) {
        (void)kill(-child->pid, child->term_sent ? SIGKILL : SIGTERM);
        child->term_sent = true;
        child->deadline = now + 500;
    }
    return false;
}

static void last_error(const struct child *child, char *why)
{
    size_t end = child->errors_len;
    while (end && strchr(" \r\n", child->errors[end - 1])) end--;
    size_t start = end;
    while (start && child->errors[start - 1] != '\n') start--;
    memcpy(why, child->errors + start, end - start);
    why[end - start] = '\0';
}

bool child_finish(struct child *child, bool *expected, bool *failed, char why[CHILD_ERRORS + 1])
{
    child_drain_errors(child);
    close_fd(&child->input);
    close_fd(&child->output);
    close_fd(&child->error);
    int status = 0;
    pid_t reaped;
    do { reaped = waitpid(child->pid, &status, WNOHANG); } while (reaped < 0 && errno == EINTR);
    if (!reaped) return false;
    *expected = child->closing;
    *failed = status || child->errors_len;
    last_error(child, why);
    if (!*why && WIFSIGNALED(status)) (void)strlcpy(why, strsignal(WTERMSIG(status)), CHILD_ERRORS + 1);
    free(child->read.data);
    free(child->send.data);
    *child = CHILD_NONE;
    return true;
}
