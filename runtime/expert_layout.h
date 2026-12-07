#pragma once

#include "expert_format.h"

#include <errno.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Check the identity on the descriptor that will serve uncached reads. The
// cached mmap descriptor must refer to the same file.
static inline bool expert_layout_matches(int reads, int mapped, off_t offset,
                                         const unsigned char expected[EXPERT_LAYOUT_RECORD_BYTES])
{
    struct stat a, b;
    if (fstat(reads, &a) || fstat(mapped, &b) || !S_ISREG(a.st_mode) || a.st_dev != b.st_dev || a.st_ino != b.st_ino
        || offset < 0 || offset > a.st_size - EXPERT_LAYOUT_RECORD_BYTES)
        return false;
    unsigned char record[EXPERT_LAYOUT_RECORD_BYTES];
    ssize_t n;
    do n = pread(reads, record, sizeof(record), offset);
    while (n < 0 && errno == EINTR);
    return n == (ssize_t)sizeof(record) && !memcmp(record, expected, sizeof(record));
}
