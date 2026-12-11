// Latency of one cold expert-sized read when it is issued as 1..4 concurrent chunks (F_NOCACHE, random offsets).
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
int main(int argc, char **argv)
{
    int fd = open(argv[1], O_RDONLY); fcntl(fd, F_NOCACHE, 1);
    struct stat st; fstat(fd, &st);
    const size_t size = atoi(argv[2]);  // expert bytes
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    char *buf = aligned_alloc(16384, 8 << 20);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    srand48(7);
    for (unsigned split = 1; split <= 4; ++split) {
        unsigned reps = 400; double *lat = malloc(reps * sizeof(double)), sum = 0;
        for (unsigned r = 0; r < reps; ++r) {
            off_t off = ((off_t)(drand48() * (st.st_size - size - 16384))) / 16384 * 16384;
            size_t part = (size / split + 16383) / 16384 * 16384;
            uint64_t a = mach_absolute_time();
            dispatch_apply(split, q, ^(size_t i) {
                size_t from = i * part, n = from >= size ? 0 : (size - from < part ? size - from : part);
                if (n) pread(fd, buf + from, n, off + from);
            });
            lat[r] = (double)(mach_absolute_time() - a) * tb.numer / tb.denom / 1e6; sum += lat[r];
            usleep(2000);  // an idle gap, like the decode between layers
        }
        for (unsigned i = 0; i < reps; ++i) for (unsigned j = i + 1; j < reps; ++j) if (lat[j] < lat[i]) { double t = lat[i]; lat[i] = lat[j]; lat[j] = t; }
        printf("split %u: mean %.3f ms  median %.3f  p95 %.3f  (%.2f GB/s mean)\n", split, sum / reps, lat[reps / 2], lat[reps * 95 / 100], size / (sum / reps) / 1e6);
    }
}
