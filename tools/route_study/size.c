// Expert cache with differently sized experts, on the captured decode stream: fixed slots (every slot the largest
// expert) against slots of the experts' real sizes, at equal bytes. LRU everywhere (decayed LFU read within a point of it).
//   size.c routes.bin sizes.txt PREFIX_BYTES SLOT_BYTES...      (sizes.txt: sizes.py; clang -O2)
// Experts in the mapped prefix (the first PREFIX_BYTES of the file, no ternary ones) never reach the cache; the rest
// go through a slot part of SLOT_BYTES bytes. Reported per token: misses, stalled layer visits (a visit with a miss),
// bytes read (file extents), and the cached experts at the end.
//   fixed      slots of the largest expert
//   classes    one pool per distinct size, bytes split by demand (alpha: weight of an expert's calibration uses)
//   mixed      slots of every size, an expert takes any slot at least as large (least recently used of those)
//   arena      16 KiB pages, an expert takes a run of pages; evict the least recently used until a run is free (arena-lru),
//              or the neighbouring group whose newest use is oldest (arena-win)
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
#define NE (L * E)
#define PAGE 16384
static struct { size_t off, ext, res, need; int tern; double uses; } ent[NE];
static unsigned char inpre[NE];
static size_t T, A, maxneed;
static uint32_t *key, *visit;
struct result { size_t miss, stalls, bytes; unsigned cached; };

static void report(const char *name, struct result r, const char *extra)
{
    printf("  %-22s %6.2f misses/token  %5.2f stalled visits/token  %6.1f MB read/token  %5u cached  %s\n", name, (double)r.miss / T,
           (double)r.stalls / T, r.bytes / 1e6 / T, r.cached, extra);
}

// Slots with sizes; mode 0: every slot fits (fixed), 1: an expert takes a slot at least as large, 2: of exactly its size.
static struct result run_slots(const size_t *size, unsigned n, int mode)
{
    long *owner = malloc(n * sizeof(long)); uint32_t *stamp = calloc(n, 4);
    int *slot_of = malloc(NE * sizeof(int)); uint32_t *vis = malloc(NE * 4);
    for (unsigned s = 0; s < n; ++s) owner[s] = -1;
    for (unsigned e = 0; e < NE; ++e) slot_of[e] = -1, vis[e] = ~0u;
    struct result r = {0};
    uint32_t lastv = ~0u; int vmiss = 0;
    for (size_t a = 0; a < A; ++a) {
        const unsigned k = key[a];
        if (inpre[k]) continue;
        if (visit[a] != lastv) r.stalls += vmiss, vmiss = 0, lastv = visit[a];
        vis[k] = visit[a];
        if (slot_of[k] >= 0) { stamp[slot_of[k]] = (uint32_t)a + 1; continue; }
        ++r.miss, vmiss = 1, r.bytes += ent[k].ext;
        int best = -1;
        for (unsigned s = 0; s < n; ++s) {
            if (mode == 1 ? size[s] < ent[k].need : mode == 2 ? size[s] != ent[k].need : 0) continue;
            if (owner[s] >= 0 && vis[owner[s]] == visit[a]) continue;  // held by this visit
            if (best < 0) { best = (int)s; continue; }
            const long ob = owner[best], os = owner[s];  // empty first, then the oldest, then the smaller slot
            if ((os < 0) != (ob < 0) ? os < 0 : stamp[s] != stamp[best] ? stamp[s] < stamp[best] : size[s] < size[best]) best = (int)s;
        }
        if (best < 0) continue;  // no slot may be used (does not happen with the plans below)
        if (owner[best] >= 0) slot_of[owner[best]] = -1;
        owner[best] = k, slot_of[k] = best, stamp[best] = (uint32_t)a + 1;
    }
    r.stalls += vmiss;
    for (unsigned s = 0; s < n; ++s) r.cached += owner[s] >= 0;
    free(owner), free(stamp), free(slot_of), free(vis);
    return r;
}

static int by_size(const void *a, const void *b) { size_t x = *(const size_t *)a, y = *(const size_t *)b; return (x > y) - (x < y); }

// Slots for `bytes`: class c gets about a share of D_c = sum of (uses + 1)^alpha over its non-prefix experts.
static unsigned plan(size_t bytes, double alpha, size_t *size, unsigned cap, unsigned *count)
{
    size_t sz[NE]; unsigned nc = 0;
    for (unsigned e = 0; e < NE; ++e) if (!inpre[e] && ent[e].need) sz[nc++] = ent[e].need;
    qsort(sz, nc, sizeof(size_t), by_size);
    size_t cls[16]; double D[16] = {0}; unsigned c = 0;
    for (unsigned i = 0; i < nc; ++i) if (!i || sz[i] != sz[i - 1]) cls[c++] = sz[i];
    for (unsigned e = 0; e < NE; ++e) if (!inpre[e] && ent[e].need) for (unsigned j = 0; j < c; ++j) if (cls[j] == ent[e].need) D[j] += alpha ? pow(ent[e].uses + 1, alpha) : 1;
    double den = 0; for (unsigned j = 0; j < c; ++j) den += D[j] * cls[j];
    const double lambda = bytes / den; size_t used = 0; unsigned n = 0; double rem[16];
    for (unsigned j = 0; j < c; ++j) {
        const double want = lambda * D[j]; count[j] = (unsigned)want, rem[j] = want - count[j], used += count[j] * cls[j];
    }
    for (;;) {  // the largest remainders take what is left
        int pick = -1;
        for (unsigned j = 0; j < c; ++j) if (used + cls[j] <= bytes && (pick < 0 || rem[j] > rem[pick])) pick = (int)j;
        if (pick < 0) break;
        ++count[pick], rem[pick] = -1, used += cls[pick];
    }
    for (unsigned j = 0; j < c; ++j) for (unsigned i = 0; i < count[j] && n < cap; ++i) size[n++] = cls[j];
    return n;
}

// Page arena: resident experts sorted by start page. victim 0: least recently used first, 1: a window of neighbours.
static struct result run_arena(size_t bytes, int window)
{
    const unsigned pages = (unsigned)(bytes / PAGE);
    unsigned cap = 8192, n = 0; unsigned *start = malloc(cap * 4), *len = malloc(cap * 4), *who = malloc(cap * 4);
    uint32_t *stamp = calloc(NE, 4), *vis = malloc(NE * 4); unsigned char *in = calloc(NE, 1);
    for (unsigned e = 0; e < NE; ++e) vis[e] = ~0u;
    struct result r = {0};
    uint32_t lastv = ~0u; int vmiss = 0;
    for (size_t a = 0; a < A; ++a) {
        const unsigned k = key[a];
        if (inpre[k]) continue;
        if (visit[a] != lastv) r.stalls += vmiss, vmiss = 0, lastv = visit[a];
        vis[k] = visit[a], stamp[k] = (uint32_t)a + 1;
        if (in[k]) continue;
        ++r.miss, vmiss = 1, r.bytes += ent[k].ext;
        const unsigned need = (unsigned)(ent[k].need / PAGE);
        for (;;) {
            unsigned at = ~0u, best = ~0u, ins = 0, prev = 0;  // smallest free run that fits
            for (unsigned i = 0; i <= n; ++i) {
                const unsigned end = i < n ? start[i] : pages;
                if (end - prev >= need && end - prev < best) best = end - prev, at = prev, ins = i;
                if (i < n) prev = start[i] + len[i];
            }
            if (at != ~0u) {
                if (n == cap) cap *= 2, start = realloc(start, cap * 4), len = realloc(len, cap * 4), who = realloc(who, cap * 4);
                memmove(start + ins + 1, start + ins, (n - ins) * 4), memmove(len + ins + 1, len + ins, (n - ins) * 4), memmove(who + ins + 1, who + ins, (n - ins) * 4);
                start[ins] = at, len[ins] = need, who[ins] = k, ++n, in[k] = 1;
                break;
            }
            int lo = -1, hi = -1;
            if (!window) {  // the least recently used expert not held by this visit
                for (unsigned i = 0; i < n; ++i) if (vis[who[i]] != visit[a] && (lo < 0 || stamp[who[i]] < stamp[who[lo]])) lo = (int)i;
                hi = lo;
            } else {  // neighbours i..j whose freed span fits, the group whose newest use is oldest (then the fewest)
                uint32_t bestnew = ~0u; unsigned bestcount = ~0u;
                for (unsigned i = 0; i < n; ++i) {
                    uint32_t newest = 0;
                    const unsigned from = i ? start[i - 1] + len[i - 1] : 0;
                    for (unsigned j = i; j < n; ++j) {
                        if (vis[who[j]] == visit[a]) break;
                        if (stamp[who[j]] > newest) newest = stamp[who[j]];
                        const unsigned to = j + 1 < n ? start[j + 1] : pages;
                        if (to - from >= need) {
                            if (newest < bestnew || (newest == bestnew && j - i + 1 < bestcount)) bestnew = newest, bestcount = j - i + 1, lo = (int)i, hi = (int)j;
                            break;
                        }
                    }
                }
            }
            if (lo < 0) break;  // nothing can go (does not happen with a sane size)
            for (int i = lo; i <= hi; ++i) in[who[i]] = 0;
            memmove(start + lo, start + hi + 1, (n - hi - 1) * 4), memmove(len + lo, len + hi + 1, (n - hi - 1) * 4), memmove(who + lo, who + hi + 1, (n - hi - 1) * 4);
            n -= hi - lo + 1;
        }
    }
    r.stalls += vmiss, r.cached = n;
    free(start), free(len), free(who), free(stamp), free(vis), free(in);
    return r;
}

int main(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "size routes.bin sizes.txt PREFIX_BYTES SLOT_BYTES...\n"), 1;
    FILE *f = fopen(argv[2], "r"); size_t prefix = strtoull(argv[3], NULL, 10);
    for (unsigned e = 0; e < NE; ++e) {
        double uses;
        if (fscanf(f, "%zu %zu %zu %zu %d %lf", &ent[e].off, &ent[e].ext, &ent[e].res, &ent[e].need, &ent[e].tern, &uses) != 6) return 1;
        ent[e].uses = uses, maxneed = ent[e].need > maxneed ? ent[e].need : maxneed;
        inpre[e] = ent[e].ext && !ent[e].tern && ent[e].off + ent[e].res <= prefix;
    }
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const unsigned char *d = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    T = st.st_size / REC / L; A = T * L * K;
    key = malloc(A * 4); visit = malloc(A * 4);
    for (size_t t = 0; t < T; ++t) for (unsigned l = 0; l < L; ++l) {
        const unsigned char *r = d + (t * L + l) * REC; uint16_t id[K]; memcpy(id, r + 12, 16);
        for (unsigned k = 0; k < K; ++k) { size_t a = (t * L + l) * K + k; key[a] = l * E + id[k]; visit[a] = (uint32_t)(t * L + l); }
    }
    unsigned inp = 0; size_t all = 0;
    for (unsigned e = 0; e < NE; ++e) inp += inpre[e], all += ent[e].need;
    size_t hit_pre = 0; for (size_t a = 0; a < A; ++a) hit_pre += inpre[key[a]];
    printf("%zu tokens; prefix %.2f GB holds %u of %u experts (%.1f%% of uses); mean need %.0f KB, largest %.0f KB\n", T, prefix / 1e9, inp, NE,
           100. * hit_pre / A, all / (double)NE / 1e3, maxneed / 1e3);
    for (int c = 4; c < argc; ++c) {
        const size_t B = strtoull(argv[c], NULL, 10); char ex[96];
        printf("-- slot part %.3f GB\n", B / 1e9);
        const unsigned n0 = (unsigned)(B / maxneed); size_t *fixed = malloc(n0 * sizeof(size_t));
        for (unsigned i = 0; i < n0; ++i) fixed[i] = maxneed;
        snprintf(ex, sizeof ex, "%u slots", n0); report("fixed", run_slots(fixed, n0, 0), ex);
        const double alphas[] = {0, 0.5, 1};
        for (unsigned i = 0; i < 3; ++i) {
            size_t *size = malloc(NE * 4 * sizeof(size_t)); unsigned count[16] = {0};
            const unsigned n = plan(B, alphas[i], size, NE * 4, count);
            char nm[48]; snprintf(ex, sizeof ex, "%u slots", n);
            snprintf(nm, sizeof nm, "classes alpha=%.1f", alphas[i]); report(nm, run_slots(size, n, 2), ex);
            snprintf(nm, sizeof nm, "mixed alpha=%.1f", alphas[i]); report(nm, run_slots(size, n, 1), ex);
            free(size);
        }
        report("arena-lru", run_arena(B, 0), ""); report("arena-win", run_arena(B, 1), "");
        free(fixed);
    }
}
