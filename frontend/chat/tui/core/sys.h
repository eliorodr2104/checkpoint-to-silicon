// Small POSIX helpers: monotonic clock and file descriptors.
#pragma once

#include <stdbool.h>
#include <stdint.h>

int64_t clock_ms(void);
// Closes *fd if open and sets it to -1.
void close_fd(int *fd);
bool nonblocking(int fd);
// Creates a pipe with close-on-exec set on both ends.
bool make_pipe(int pair[2]);
