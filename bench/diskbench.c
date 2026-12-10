/* Raw read throughput of the volume holding an expert file, with the access pattern of expert streaming:
 * uncached (F_NOCACHE) preads of one expert extent at random 16 KiB-aligned offsets, from QD threads at once.
 * Read-only. Build: clang -O2 -pthread bench/diskbench.c -o build/diskbench
 * Run: build/diskbench model.experts [extent_bytes=1687552] [reads_per_cell=1500] [rounds=3]
 * One extent is 1,687,552 bytes for a Qwen4 Q4 expert (gate, up, down), 103 pages of 16 KiB. The "pair" row reads
 * two adjacent extents with one pread, the saving a co-activation layout could give. Results depend on whether the
 * file's pages were already resident: an implausible rate (above about 6 GB/s here) means page-cache hits. */
#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int fd;
static size_t file_bytes, extent;
static _Atomic unsigned long next_read;
static unsigned long total_reads;
static uint64_t seed_base;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t mix(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct worker {
    size_t bytes;
    double busy;
};

static void *work(void *arg)
{
    struct worker *w = arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 16384, w->bytes)) return NULL;
    const size_t slots = (file_bytes - w->bytes) / 16384;
    for (unsigned long i; (i = atomic_fetch_add(&next_read, 1)) < total_reads;) {
        const off_t at = (off_t)(mix(seed_base + i) % slots) * 16384;
        const double t0 = now();
        if (pread(fd, buf, w->bytes, at) != (ssize_t)w->bytes) {
            perror("pread");
            exit(1);
        }
        w->busy += now() - t0;
    }
    free(buf);
    return NULL;
}

static double run(unsigned depth, size_t bytes, unsigned long reads, double *latency_ms)
{
    pthread_t thread[64];
    struct worker w[64] = {0};
    atomic_store(&next_read, 0);
    total_reads = reads;
    seed_base = mix((uint64_t)now() * 1000);
    const double t0 = now();
    for (unsigned i = 0; i < depth; ++i) {
        w[i].bytes = bytes;
        pthread_create(thread + i, NULL, work, w + i);
    }
    for (unsigned i = 0; i < depth; ++i) pthread_join(thread[i], NULL);
    const double seconds = now() - t0;
    double busy = 0;
    for (unsigned i = 0; i < depth; ++i) busy += w[i].busy;
    *latency_ms = busy / reads * 1e3;
    return (double)reads * bytes / seconds / 1e9;
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: diskbench FILE [extent_bytes] [reads] [rounds]\n"), 2;
    extent = argc > 2 ? strtoul(argv[2], 0, 10) : 1687552;
    const unsigned long reads = argc > 3 ? strtoul(argv[3], 0, 10) : 1500;
    const unsigned rounds = argc > 4 ? (unsigned)strtoul(argv[4], 0, 10) : 3;
    fd = open(argv[1], O_RDONLY);
    if (fd < 0 || fcntl(fd, F_NOCACHE, 1)) return perror("open"), 1;
    file_bytes = (size_t)lseek(fd, 0, SEEK_END);
    printf("file %zu bytes, extent %zu, %lu reads per cell, %u rounds\n", file_bytes, extent, reads, rounds);
    const size_t sizes[] = {extent, 2 * extent};
    const char *name[] = {"extent", "pair(2 adjacent, one pread)"};
    const unsigned depths[] = {1, 2, 3, 4, 6, 8, 12, 16};
    for (unsigned s = 0; s < 2; ++s)
        for (unsigned d = 0; d < sizeof depths / sizeof *depths; ++d) {
            double best = 0, worst = 1e9, latency = 0;
            for (unsigned r = 0; r < rounds; ++r) {
                double l;
                const double rate = run(depths[d], sizes[s], s ? reads / 2 : reads, &l);
                if (rate > best) best = rate, latency = l;
                if (rate < worst) worst = rate;
            }
            printf("%-28s depth %2u: %.2f GB/s (min %.2f), per-read latency %.2f ms\n", name[s], depths[d], best, worst, latency);
            fflush(stdout);
        }
    return 0;
}
