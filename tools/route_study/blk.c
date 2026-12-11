// Misses per verification block of k consecutive decode tokens (union of their experts per layer), LRU of cap entries.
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
    for (unsigned k = 1; k <= 8; k = k < 4 ? k + 1 : k + 2) {
        const unsigned NE = L * E; uint32_t *stamp = calloc(NE, 4), *list = malloc(cap * 4); unsigned char *in = calloc(NE, 1); unsigned n = 0;
        size_t blocks = 0, miss = 0, uses = 0, stalls = 0; uint32_t clock = 0;
        for (size_t t0 = 0; t0 + k <= T; t0 += k, ++blocks)
            for (unsigned l = 0; l < L; ++l) {
                uint16_t seen[E]; unsigned ns = 0; unsigned char mark[E] = {0}; int vm = 0;
                for (unsigned j = 0; j < k; ++j) {
                    uint16_t id[K]; memcpy(id, d + ((t0 + j) * L + l) * REC + 12, 16);
                    for (unsigned q = 0; q < K; ++q) { ++uses; if (!mark[id[q]]) mark[id[q]] = 1, seen[ns++] = id[q]; }
                }
                for (unsigned i = 0; i < ns; ++i) {
                    const unsigned key = l * E + seen[i];
                    if (!in[key]) {
                        ++miss; vm = 1;
                        if (n == cap) { unsigned w = 0; uint32_t ws = ~0u; for (unsigned a = 0; a < n; ++a) if (stamp[list[a]] < ws) ws = stamp[list[a]], w = a; in[list[w]] = 0; list[w] = list[--n]; }
                        in[key] = 1; list[n++] = key;
                    }
                    stamp[key] = ++clock;
                }
                stalls += vm;
            }
        printf("k=%u: distinct experts per layer visit %.2f of %u used; misses per block %.1f (%.1f per token-slot), stalled visits per block %.1f\n",
               k, (double)(uses) / (blocks * L) , k * K, (double)miss / blocks, (double)miss / blocks / k, (double)stalls / blocks);
    }
}
