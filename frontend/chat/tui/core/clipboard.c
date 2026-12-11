#include "core/platform.h"
#include "core/clipboard.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "core/sys.h"

static bool write_all(int fd, const char *data, size_t size)
{
    while (size) {
        const ssize_t sent = write(fd, data, size);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return false;
        data += sent;
        size -= (size_t)sent;
    }
    return true;
}

// Runs the command with text as its input. False if it is not installed or fails.
static bool pipe_to(char *const argv[], const char *text, size_t size)
{
    int fds[2];
    if (!make_pipe(fds)) return false;
    const pid_t pid = fork();
    if (pid < 0) { close_fd(&fds[0]); close_fd(&fds[1]); return false; }
    if (pid == 0) {
        const int null = open("/dev/null", O_WRONLY);
        if (dup2(fds[0], STDIN_FILENO) < 0 || null < 0 || dup2(null, STDOUT_FILENO) < 0 || dup2(null, STDERR_FILENO) < 0)
            _exit(126);
        execvp(argv[0], argv);
        _exit(127);
    }
    close_fd(&fds[0]);
    const bool written = write_all(fds[1], text, size);
    close_fd(&fds[1]);
    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return written && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool osc52(const char *text, size_t size)
{
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char *out = malloc(size / 3 * 4 + 16);
    if (!out) return false;
    size_t n = 0;
    for (size_t i = 0; i < size; i += 3) {
        const unsigned long chunk = (unsigned char)text[i] << 16 | (i + 1 < size ? (unsigned char)text[i + 1] << 8 : 0) |
            (i + 2 < size ? (unsigned char)text[i + 2] : 0);
        out[n++] = digits[chunk >> 18];
        out[n++] = digits[chunk >> 12 & 63];
        out[n++] = i + 1 < size ? digits[chunk >> 6 & 63] : '=';
        out[n++] = i + 2 < size ? digits[chunk & 63] : '=';
    }
    const bool sent = write_all(STDOUT_FILENO, "\033]52;c;", 7) && write_all(STDOUT_FILENO, out, n) &&
        write_all(STDOUT_FILENO, "\a", 1);
    free(out);
    return sent;
}

bool clipboard_copy(const char *text, size_t size)
{
    char *const pbcopy[] = {"pbcopy", NULL}, *const wayland[] = {"wl-copy", NULL};
    char *const xclip[] = {"xclip", "-selection", "clipboard", NULL};
    char *const *const commands[] = {pbcopy, wayland, xclip};
    for (size_t i = 0; i < sizeof(commands) / sizeof(*commands); i++)
        if (pipe_to(commands[i], text, size)) return true;
    return osc52(text, size);
}
