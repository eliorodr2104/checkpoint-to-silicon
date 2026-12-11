// Share of cold expert reads whose router weight is small, and the weight mass that skipping them would remove.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#define L 40
#define E 256
#define W 2048
#define K 8
#define REC (12 + K * 2 + K * 4 + W * 2)
int main(int argc, char **argv)
{
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const unsigned char *d = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    size_t T = st.st_size / REC / L; unsigned cap = atoi(argv[2]);
    // LRU by explicit recency list over L*E entries (simple O(n*cap) is too slow); use last-use stamps and a counting pass.
    // Cheap exact method: stamp array + for each access count entries with a larger stamp via sorted array of stamps.
    size_t n = (size_t)L * E; uint64_t *stamp = calloc(n, 8); uint64_t clock = 0;
    size_t N = T * L * K + 2; int *fen = calloc(N + 2, sizeof(int));
    #define ADD(i, v) for (size_t _i = (i) + 1; _i <= N; _i += _i & -_i) fen[_i] += (v)
    #define SUM(i, o) { o = 0; for (size_t _i = (i) + 1; _i > 0; _i -= _i & -_i) o += fen[_i]; }
    double taus[] = {0.01, 0.02, 0.03, 0.04, 0.06, 0.08}; double cnt[6] = {0}, mass[6] = {0}, visits_cut[6] = {0};
    double misses = 0, visits = 0, visits_miss = 0, sumw_all = 0;
    for (size_t t = 0; t < T; ++t) for (unsigned l = 0; l < L; ++l) {
        const unsigned char *r = d + (t * L + l) * REC; uint16_t id[K]; float w[K];
        memcpy(id, r + 12, 16); memcpy(w, r + 28, 32);
        double tot = 0; for (unsigned k = 0; k < K; ++k) tot += w[k]; sumw_all += tot; ++visits;
        unsigned hascold = 0; double dropped[6] = {0}; unsigned dropn[6] = {0}; unsigned coldn = 0;
        for (unsigned k = 0; k < K; ++k) {
            size_t key = (size_t)l * E + id[k]; int hit = 0;
            if (stamp[key]) { size_t b, u; SUM(clock, b); SUM(stamp[key] - 1, u); hit = b - u < cap; ADD(stamp[key] - 1, -1); }
            stamp[key] = ++clock; ADD(stamp[key] - 1, 1);
            if (!hit) { ++misses; ++coldn; hascold = 1;
                for (unsigned q = 0; q < 6; ++q) if (w[k] < taus[q]) { ++cnt[q]; mass[q] += w[k] / tot; ++dropn[q]; } }
        }
        visits_miss += hascold;
        for (unsigned q = 0; q < 6; ++q) if (coldn && dropn[q] == coldn) ++visits_cut[q];  // every cold expert of the visit dropped
    }
    printf("tokens %zu, misses/token %.1f, visits with a miss %.1f%%, mean weight sum %.3f\n", T, misses / T, 100 * visits_miss / visits, sumw_all / visits);
    for (unsigned q = 0; q < 6; ++q)
        printf("tau %.2f: %5.1f%% of misses dropped, %5.1f%% of miss-visits fully free, mean dropped mass per layer visit %.4f\n",
               taus[q], 100 * cnt[q] / misses, 100 * visits_cut[q] / visits_miss, mass[q] / visits);
}
