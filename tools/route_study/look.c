// Offline study of expert lookahead: how well can the cold experts of layer l+d be predicted from the FFN input x_l?
// usage: look routes.bin routers.bin CAP [train_fraction]
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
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

static const unsigned char *data;
static size_t T;  // tokens

static const unsigned char *rec(size_t t, unsigned l) { return data + (t * L + l) * REC; }
static void ids(size_t t, unsigned l, uint16_t *out) { memcpy(out, rec(t, l) + 12, K * 2); }
static void xrow(size_t t, unsigned l, float *out)
{
    const __fp16 *h = (const __fp16 *)(rec(t, l) + 12 + K * 6);
    for (unsigned i = 0; i < W; ++i) out[i] = h[i];
}
static float bf(const uint16_t *p) { uint32_t u = (uint32_t)*p << 16; float f; memcpy(&f, &u, 4); return f; }

static float *router[L];

static void topn(const float *s, unsigned n, const unsigned char *skip, unsigned *out, unsigned *got)
{  // the n best scores among entries not skipped
    unsigned c = 0;
    float best[K];
    for (unsigned e = 0; e < E; ++e) {
        if (skip && skip[e]) continue;
        unsigned j = c < n ? c++ : n;
        if (j == n && s[e] <= best[n - 1]) continue;
        if (j == n) j = n - 1;
        while (j && s[e] > best[j - 1]) best[j] = best[j - 1], out[j] = out[j - 1], --j;
        best[j] = s[e], out[j] = e;
    }
    *got = c;
}

int main(int argc, char **argv)
{
    int fd = open(argv[1], O_RDONLY);
    struct stat st; fstat(fd, &st);
    data = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    T = st.st_size / REC / L;
    FILE *rf = fopen(argv[2], "rb");
    for (unsigned l = 0; l < L; ++l) {
        uint16_t *raw = malloc((size_t)E * W * 2);
        if (fread(raw, 2, (size_t)E * W, rf) != (size_t)E * W) return 1;
        router[l] = malloc((size_t)E * W * sizeof(float));
        for (size_t i = 0; i < (size_t)E * W; ++i) router[l][i] = bf(raw + i);
        free(raw);
    }
    const unsigned cap = argc > 3 ? atoi(argv[3]) : 3000;
    const double frac = argc > 4 ? atof(argv[4]) : 0.75;
    const size_t train = (size_t)(T * frac);
    printf("tokens %zu train %zu test %zu cache %u entries\n", T, train, T - train, cap);

    // A. does the numpy-free router reproduce the recorded choice?
    size_t agree = 0, tot = 0;
    float *x = malloc(W * sizeof(float)), *lg = malloc(E * sizeof(float));
    for (size_t t = 0; t < T; t += 7)
        for (unsigned l = 0; l < L; ++l) {
            uint16_t id[K]; ids(t, l, id); xrow(t, l, x);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, E, W, 1, router[l], W, x, 1, 0, lg, 1);
            unsigned top[K], got; topn(lg, K, NULL, top, &got);
            for (unsigned a = 0; a < K; ++a) for (unsigned b = 0; b < K; ++b) if (top[a] == id[b]) { ++agree; break; }
            tot += K;
        }
    printf("router reproduces %.2f%% of the recorded experts\n", 100. * agree / tot);

    // B. LRU cache simulation over the entry stream; cold[t][l] = bitmask of the k-th expert being a miss;
    //    cached[t][l][e] is rebuilt on demand by replaying, so keep a per-entry last-use clock and a snapshot per (t,l).
    // To score predictions we need the cache state before (t, l): keep last-use stamps in time order and rank them.
    uint64_t *last = calloc((size_t)L * E, sizeof(uint64_t));
    unsigned char *cold = calloc(T * L, 1);  // bit k: k-th recorded expert missed
    unsigned char *cached_snap = NULL;       // filled per layer pass below
    (void)cached_snap;
    uint64_t clock = 0; size_t resident = 0, misses = 0, uses = 0;
    // exact LRU by counting: an entry is resident if fewer than `cap` distinct entries were used since its last use.
    // Approximate with the standard stack-distance rule using a global stamp ordering (O(n log n)): keep a Fenwick tree.
    size_t N = (size_t)T * L * K + 1;
    int *fen = calloc(N + 2, sizeof(int));
    uint64_t *pos = calloc((size_t)L * E, sizeof(uint64_t));  // position of the entry's latest use in the Fenwick order
    #define FADD(i, v) do { for (size_t _i = (i) + 1; _i <= N; _i += _i & -_i) fen[_i] += (v); } while (0)
    size_t FSUM_tmp;
    #define FSUM(i, out) do { FSUM_tmp = 0; for (size_t _i = (i) + 1; _i > 0; _i -= _i & -_i) FSUM_tmp += fen[_i]; (out) = FSUM_tmp; } while (0)
    (void)resident;
    for (size_t t = 0; t < T; ++t)
        for (unsigned l = 0; l < L; ++l) {
            uint16_t id[K]; ids(t, l, id);
            for (unsigned k = 0; k < K; ++k) {
                const size_t key = (size_t)l * E + id[k];
                ++uses;
                bool hit = false;
                if (pos[key]) {
                    size_t before; FSUM(clock, before);
                    size_t upto; FSUM(pos[key] - 1, upto);
                    hit = before - upto < cap;  // distinct entries used since (including itself)
                    FADD(pos[key] - 1, -1);
                }
                if (!hit) { cold[t * L + l] |= 1u << k; ++misses; }
                pos[key] = ++clock;
                FADD(pos[key] - 1, 1);
            }
        }
    printf("LRU(%u): %.2f misses per token, miss rate %.2f%%\n", cap, (double)misses / T, 100. * misses / uses);

    // C. predictors for the cold experts of layer l+d from x_l. Score = ridge map onto the router logits of the target
    //    (and the stale true router as baseline). Evaluate recall of cold experts within the n best non-resident candidates.
    //    Residency at prediction time is approximated by "was not a miss for the same entry in the last cap uses": we
    //    use the recorded miss flags of the target as the ground truth and, for the candidate filter, the LRU state at
    //    the target's turn, recomputed by a second pass that stores per-(t,l) the stamp of each entry's last use.
    // Re-run the simulation storing, for each layer l, the stamp order needed: instead keep a bitmap per (t, layer) of
    // resident experts of that layer BEFORE the layer's own accesses (256 bits) -- 152k * 32 B = 5 MB.
    uint8_t (*res)[32] = calloc(T * L, 32);
    memset(last, 0, (size_t)L * E * sizeof(uint64_t));
    memset(fen, 0, (N + 2) * sizeof(int)); memset(pos, 0, (size_t)L * E * sizeof(uint64_t)); clock = 0;
    for (size_t t = 0; t < T; ++t)
        for (unsigned l = 0; l < L; ++l) {
            uint16_t id[K]; ids(t, l, id);
            for (unsigned e = 0; e < E; ++e) {
                const size_t key = (size_t)l * E + e;
                if (!pos[key]) continue;
                size_t before, upto; FSUM(clock, before); FSUM(pos[key] - 1, upto);
                if (before - upto < cap) res[t * L + l][e >> 3] |= 1u << (e & 7);
            }
            for (unsigned k = 0; k < K; ++k) {
                const size_t key = (size_t)l * E + id[k];
                if (pos[key]) FADD(pos[key] - 1, -1);
                pos[key] = ++clock;
                FADD(pos[key] - 1, 1);
            }
        }

    float *X = malloc(T * (size_t)W * sizeof(float));
    float *Y = malloc(T * (size_t)E * sizeof(float));
    float *G = malloc((size_t)W * W * sizeof(float)), *B = malloc((size_t)W * E * sizeof(float));
    static const unsigned ns[] = {1, 2, 3, 4, 6, 8};
    for (unsigned d = 1; d <= 2; ++d) {
        double need[2][6] = {{0}}, got[2][6] = {{0}}, cand[2][6] = {{0}};  // [0]=stale true router, [1]=ridge
        double miss_total = 0, vis[2][6] = {{0}}, visits = 0;
        for (unsigned l = 0; l + d < L; ++l) {
            const unsigned tl = l + d;
            for (size_t t = 0; t < T; ++t) {
                xrow(t, l, X + t * W);
                xrow(t, tl, x);
                cblas_sgemv(CblasRowMajor, CblasNoTrans, E, W, 1, router[tl], W, x, 1, 0, Y + t * E, 1);  // target logits
            }
            // ridge: (X^T X + lam I) B = X^T Y on the training tokens
            cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, W, (int)train, 1, X, W, 0, G, W);
            double tr = 0; for (unsigned i = 0; i < W; ++i) tr += G[(size_t)i * W + i];
            const float lam = (float)(tr / W * 0.05);
            for (unsigned i = 0; i < W; ++i) G[(size_t)i * W + i] += lam;
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, W, E, (int)train, 1, X, W, Y, E, 0, B, E);
            // solve G B = B  (G symmetric positive definite; LAPACK is column-major, G upper row-major = lower col-major)
            char uplo = 'L'; int n = W, nrhs = E, info;
            // B is row-major W x E; as column-major it is E x W (transposed). Solve for B^T via G symmetric:
            // (G)(B) = RHS  <=>  RHS^T = B^T G ; use right-hand side as columns by transposing.
            float *Bt = malloc((size_t)W * E * sizeof(float));
            for (unsigned i = 0; i < W; ++i) for (unsigned j = 0; j < E; ++j) Bt[(size_t)j * W + i] = B[(size_t)i * E + j];
            float *Gc = malloc((size_t)W * W * sizeof(float));
            for (unsigned i = 0; i < W; ++i) for (unsigned j = 0; j <= i; ++j) Gc[(size_t)j * W + i] = G[(size_t)j * W + i];  // upper row-major
            for (unsigned i = 0; i < W; ++i) for (unsigned j = i; j < W; ++j) Gc[(size_t)i * W + j] = G[(size_t)i * W + j];
            // G is symmetric: fill the full matrix
            for (unsigned i = 0; i < W; ++i) for (unsigned j = 0; j < i; ++j) Gc[(size_t)i * W + j] = G[(size_t)j * W + i];
            sposv_(&uplo, &n, &nrhs, Gc, &n, Bt, &n, &info);
            if (info) { printf("sposv info %d at layer %u\n", info, l); return 1; }
            free(Gc);
            // evaluate on the test tokens
            float *s0 = malloc(E * sizeof(float)), *s1 = malloc(E * sizeof(float));
            for (size_t t = train; t < T; ++t) {
                const unsigned char m = cold[t * L + tl];
                if (!m) continue;
                uint16_t id[K]; ids(t, tl, id);
                unsigned char skip[E]; memset(skip, 0, E);
                for (unsigned e = 0; e < E; ++e) skip[e] = res[t * L + tl][e >> 3] >> (e & 7) & 1;
                xrow(t, l, x);
                cblas_sgemv(CblasRowMajor, CblasNoTrans, E, W, 1, router[tl], W, x, 1, 0, s0, 1);
                for (unsigned e = 0; e < E; ++e) s1[e] = cblas_sdot(W, x, 1, Bt + (size_t)e * W, 1);
                unsigned c0[K], c1[K], g0, g1;
                topn(s0, 8, skip, c0, &g0); topn(s1, 8, skip, c1, &g1);
                unsigned nm = __builtin_popcount(m);
                miss_total += nm;
                ++visits;
                for (unsigned q = 0; q < 6; ++q) {
                    const unsigned n6 = ns[q];
                    unsigned f0 = 0, f1 = 0;
                    for (unsigned k = 0; k < K; ++k) if (m >> k & 1) {
                        for (unsigned i = 0; i < n6 && i < g0; ++i) if (c0[i] == id[k]) { ++f0; break; }
                        for (unsigned i = 0; i < n6 && i < g1; ++i) if (c1[i] == id[k]) { ++f1; break; }
                    }
                    vis[0][q] += f0 == nm; vis[1][q] += f1 == nm;
                    for (unsigned k = 0; k < K; ++k) if (m >> k & 1) {
                        for (unsigned i = 0; i < n6 && i < g0; ++i) if (c0[i] == id[k]) { got[0][q] += 1; break; }
                        for (unsigned i = 0; i < n6 && i < g1; ++i) if (c1[i] == id[k]) { got[1][q] += 1; break; }
                    }
                    need[0][q] += nm, need[1][q] += nm;
                    cand[0][q] += n6 < g0 ? n6 : g0; cand[1][q] += n6 < g1 ? n6 : g1;
                }
            }
            free(s0); free(s1); free(Bt);
        }
        printf("\nlookahead d=%u (test tokens, cold experts of layer l+d; candidates are non-resident only)\n", d);
        printf("   N : stale-router recall  precision | ridge recall  precision\n");
        for (unsigned q = 0; q < 6; ++q)
            printf("  %2u : %5.1f%%  %5.1f%%          | %5.1f%%  %5.1f%%\n", ns[q], 100 * got[0][q] / need[0][q], 100 * got[0][q] / cand[0][q],
                   100 * got[1][q] / need[1][q], 100 * got[1][q] / cand[1][q]);
        printf("  cold experts in the test set: %.0f in %.0f layer visits with a miss (%.2f per visit)\n", miss_total, visits, miss_total / visits);
        for (unsigned q = 0; q < 6; ++q) printf("  N=%u: whole stall removed in %.1f%% (stale) / %.1f%% (ridge) of the miss visits\n", ns[q], 100 * vis[0][q] / visits, 100 * vis[1][q] / visits);
        fflush(stdout);
    }
    return 0;
}
