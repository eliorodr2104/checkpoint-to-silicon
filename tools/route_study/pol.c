// Cache policies on the captured decode access stream: misses and stalled layer visits per token, plus Belady's bound.
#include <math.h>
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
static size_t T, A;  // accesses
static uint32_t *key, *nxt; static uint32_t *visit;  // per access: entry, next use, visit id
static const unsigned NE = L * E;
static void report(const char *name, size_t miss, size_t stalls) { printf("%-26s %6.2f misses/token  %5.2f stalled visits/token\n", name, (double)miss / T, (double)stalls / T); }
// generic scored cache: policy 0 LRU, 1 decayed LFU (decay per token), 2 OPT
static void run(const char *name, unsigned cap, int pol, double decay)
{
    unsigned char *in = calloc(NE, 1); double *score = calloc(NE, sizeof(double)); uint32_t *stamp = calloc(NE, 4);
    uint32_t *nu = calloc(NE, 4); uint32_t (*hist)[4] = calloc(NE, 16); unsigned *list = malloc(cap * sizeof(unsigned)); unsigned n = 0;
    size_t miss = 0, stalls = 0; double now_w = 1;  // LFU: increment grows instead of decaying everything
    uint32_t lastv = ~0u; int vmiss = 0;
    for (size_t a = 0; a < A; ++a) {
        const unsigned k = key[a];
        if (a % (L * K) == 0 && pol == 1) now_w /= decay;
        if (visit[a] != lastv) { stalls += vmiss; vmiss = 0; lastv = visit[a]; }
        if (!in[k]) {
            ++miss; vmiss = 1;
            if (n == cap) {
                unsigned worst = 0; double ws = 1e300;
                for (unsigned i = 0; i < n; ++i) {
                    const unsigned e = list[i]; double s = pol == 0 ? (double)stamp[e] : pol == 1 ? score[e] : pol == 2 ? -(double)nu[e] : pol == 3 ? (double)hist[e][1] + 1e-9 * stamp[e] : pol == 4 ? (double)hist[e][2] + 1e-9 * stamp[e] : (double)hist[e][1] * 0.5 + (double)stamp[e] * 0.5;
                    if (s < ws) ws = s, worst = i;
                }
                in[list[worst]] = 0; list[worst] = list[--n];
            }
            in[k] = 1; list[n++] = k;
        }
        hist[k][3] = hist[k][2], hist[k][2] = hist[k][1], hist[k][1] = hist[k][0]; hist[k][0] = (uint32_t)a + 1; stamp[k] = (uint32_t)a; score[k] += now_w; nu[k] = nxt[a];
        if (pol == 1 && now_w > 1e150) for (unsigned i = 0; i < NE; ++i) score[i] /= 1e100, now_w /= 1e100;
    }
    stalls += vmiss;
    report(name, miss, stalls);
}
int main(int argc, char **argv)
{
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const unsigned char *d = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    T = st.st_size / REC / L; A = T * L * K;
    key = malloc(A * 4); nxt = malloc(A * 4); visit = malloc(A * 4);
    for (size_t t = 0; t < T; ++t) for (unsigned l = 0; l < L; ++l) {
        const unsigned char *r = d + (t * L + l) * REC; uint16_t id[K]; memcpy(id, r + 12, 16);
        for (unsigned k = 0; k < K; ++k) { size_t a = (t * L + l) * K + k; key[a] = l * E + id[k]; visit[a] = t * L + l; }
    }
    uint32_t *seen = malloc(NE * 4); for (unsigned i = 0; i < NE; ++i) seen[i] = 0xffffffffu;
    for (size_t a = A; a-- > 0;) { nxt[a] = seen[key[a]]; seen[key[a]] = (uint32_t)a; }
    for (unsigned c = 1; c < argc - 1; ++c) {
        unsigned cap = atoi(argv[c + 1]); char nm[64];
        printf("-- capacity %u entries (%.1f%% of 10240)\n", cap, 100. * cap / 10240);
        run("LRU", cap, 0, 0);
        snprintf(nm, 64, "decayed LFU 0.95/token"); run(nm, cap, 1, 0.95);
        snprintf(nm, 64, "decayed LFU 0.99/token"); run(nm, cap, 1, 0.99);
        snprintf(nm, 64, "decayed LFU 0.999/token"); run(nm, cap, 1, 0.999);
        run("LRU-2 (2nd last use)", cap, 3, 0);
        run("LRU-3 (3rd last use)", cap, 4, 0);
        run("mix of LRU and LRU-2", cap, 5, 0);
        run("Belady OPT (bound)", cap, 2, 0);
    }
}
