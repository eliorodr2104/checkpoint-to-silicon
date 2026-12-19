// The reference's parallel loops (DeltaNet, PLE gather and injection, hyper reads, the MoE of many rows) against their
// serial order, byte for byte. Usage: test_reference_parallel [--bench [T] | --stages [T [EMBED]]]
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "../src/common/json.h"
#include "../src/common/util.h"
#include "../src/frontend/recipes.h"
#include "../src/reference/bound_text.h"
#include "../src/reference/interpret.h"
#include "../src/reference/reference.h"
#include "../src/reference/tech_deltanet.h"
#include "../src/reference/tech_hyper.h"
#include "../src/reference/tech_ngram.h"

static unsigned long long seed = 88172645463325252ull;
static unsigned long long next(void)
{
    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
    return seed;
}
static float *randoms(size_t n, float scale)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) x[i] = scale * ((float)(next() >> 40) / (float)(1 << 24) - 0.5f);
    return x;
}
static double clock_of(clockid_t id)
{
    struct timespec t;
    clock_gettime(id, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static void same(const char *what, const void *a, const void *b, size_t bytes)
{
    if (memcmp(a, b, bytes)) {
        fprintf(stderr, "test_reference_parallel: %s differs\n", what);
        exit(1);
    }
    printf("test_reference_parallel: %s identical (%zu bytes)\n", what, bytes);
}

// The scan as it was before the heads ran side by side: tokens outermost, one thread.
static void scan_serial(const struct deltanet_shape *s, const float *qkv, const float *g, const float *beta, unsigned T,
                        float *state, float *out)
{
    const unsigned C = deltanet_channels(s), K = s->qk_heads * s->dk, ratio = s->v_heads / s->qk_heads;
    const unsigned dk = s->dk, dv = s->dv;
    float *delta = malloc(dv * sizeof(float));
    for (unsigned t = 0; t < T; ++t)
        for (unsigned h = 0; h < s->v_heads; ++h) {
            const float *q = qkv + (size_t)t * C + (h / ratio) * dk, *k = q + K;
            const float *v = qkv + (size_t)t * C + 2 * K + h * dv;
            const float decay = expf(g[(size_t)t * s->v_heads + h]), b = beta[(size_t)t * s->v_heads + h];
            float *S = state + (size_t)h * dk * dv, *o = out + ((size_t)t * s->v_heads + h) * dv;
            for (unsigned i = 0; i < dk * dv; ++i) S[i] *= decay;
            for (unsigned j = 0; j < dv; ++j) {
                float memory = 0;
                for (unsigned i = 0; i < dk; ++i) memory += S[i * dv + j] * k[i];
                delta[j] = (v[j] - memory) * b;
            }
            for (unsigned i = 0; i < dk; ++i)
                for (unsigned j = 0; j < dv; ++j) S[i * dv + j] += k[i] * delta[j];
            for (unsigned j = 0; j < dv; ++j) {
                float sum = 0;
                for (unsigned i = 0; i < dk; ++i) sum += S[i * dv + j] * q[i];
                o[j] = sum;
            }
        }
    free(delta);
}

static void test_deltanet(void)
{
    const struct deltanet_shape s = {64, 2, 8, 32, 32, 4, 1e-6f, true, 1, false, false};
    const unsigned T = 150, C = deltanet_channels(&s), V = s.v_heads * s.dv, back = s.taps - 1;
    float *qkv_w = randoms((size_t)C * s.width, 0.3f), *z_w = randoms((size_t)V * s.width, 0.3f);
    float *b_w = randoms((size_t)s.v_heads * s.width, 0.3f), *a_w = randoms((size_t)s.v_heads * s.width, 0.3f);
    float *conv = randoms((size_t)C * s.taps, 1), *a_log = randoms(s.v_heads, 1), *dt = randoms(s.v_heads, 1);
    float *norm = randoms(s.dv, 2), *out_w = randoms((size_t)s.width * V, 0.3f), *x = randoms((size_t)T * s.width, 2);
    const struct deltanet_weights w = {qkv_w, z_w, b_w, a_w, conv, a_log, dt, norm, out_w};

    // The scan alone, from a non-zero state.
    float *qkv = randoms((size_t)T * C, 1), *g = randoms((size_t)T * s.v_heads, 1), *beta = randoms((size_t)T * s.v_heads, 1);
    for (size_t i = 0; i < (size_t)T * s.v_heads; ++i) g[i] = -fabsf(g[i]), beta[i] = fabsf(beta[i]);
    const size_t SN = (size_t)s.v_heads * s.dk * s.dv;
    float *S0 = randoms(SN, 1), *S1 = malloc(SN * 4), *S2 = malloc(SN * 4);
    float *o1 = malloc((size_t)T * V * 4), *o2 = malloc((size_t)T * V * 4);
    memcpy(S1, S0, SN * 4), memcpy(S2, S0, SN * 4);
    scan_serial(&s, qkv, g, beta, T, S1, o1);
    reference_deltanet_scan(&s, qkv, g, beta, T, S2, o2);
    same("deltanet scan output against the token-major scan", o1, o2, (size_t)T * V * 4);
    same("deltanet scan state against the token-major scan", S1, S2, SN * 4);

    // The whole block: parallel loops against the same loops in order on one thread, state and ring carried.
    float *y[2], *state[2], *ring[2];
    for (int serial = 0; serial < 2; ++serial) {
        y[serial] = malloc((size_t)T * s.width * 4);
        seed = 12345;  // the same state and ring for both runs
        state[serial] = randoms(SN, 1), ring[serial] = randoms((size_t)back * C, 1);
        serial_apply = serial;
        reference_deltanet_tapped(&s, &w, x, T, state[serial], ring[serial], y[serial], NULL);
        serial_apply = false;
    }
    same("deltanet block output, parallel against serial order", y[0], y[1], (size_t)T * s.width * 4);
    same("deltanet block state, parallel against serial order", state[0], state[1], SN * 4);
    same("deltanet block conv ring, parallel against serial order", ring[0], ring[1], (size_t)back * C * 4);
}

// Randomized shapes and magnitudes against the frozen token-major scan: output and final state, bit for bit.
static void test_scan_random(void)
{
    // dk, dv, qk_heads, v_heads, T, qk scale, v scale, state scale, g scale (decay exp(-|x| * g scale)), g offset
    const struct { unsigned dk, dv, qk, vh, T; float qs, vs, ss, gs, go; } cases[] = {
        {16, 16, 1, 2, 1, 0.3f, 1, 1, 1, 0}, {16, 16, 2, 4, 37, 0.3f, 1, 1, 1, 0}, {64, 64, 2, 4, 200, 0.1f, 1, 1, 1e-6f, 0},
        {128, 128, 2, 4, 300, 0.1f, 1, 1, 1e-6f, 0}, {128, 128, 1, 2, 64, 0.1f, 1, 1, 50, 0},
        {5, 7, 1, 3, 40, 0.5f, 1, 1, 1, 0}, {13, 31, 1, 2, 90, 0.2f, 1, 1, 1, 0}, {33, 65, 3, 6, 120, 0.2f, 1, 1, 1, 0},
        {17, 129, 1, 2, 50, 0.2f, 1, 1, 0.01f, 0}, {128, 130, 1, 1, 33, 0.1f, 1, 1, 0.01f, 0},
        {64, 100, 2, 2, 150, 0.1f, 1e-30f, 1e-35f, 1, 0},   // denormal-ish values and state
        {64, 100, 2, 2, 150, 0.1f, 1e-30f, 1e-35f, 1, 80},  // decays that underflow to denormals and zero
        {128, 128, 1, 2, 200, 0.05f, 1e15f, 1e15f, 0.01f, 0}, {37, 41, 1, 2, 100, 0.1f, 1e18f, 1e18f, 1, 0},
        {20, 20, 1, 1, 300, 1, 1, 1, 1e-8f, 0},  // unnormalized k, unstable recurrence
    };
    unsigned total = 0;
    size_t nonfinite = 0;
    for (size_t n = 0; n < sizeof cases / sizeof *cases; ++n) {
        const struct deltanet_shape s = {16, cases[n].qk, cases[n].vh, cases[n].dk, cases[n].dv, 4, 1e-6f, true, 1, false, false};
        const unsigned T = cases[n].T, C = deltanet_channels(&s), V = s.v_heads * s.dv, K = s.qk_heads * s.dk;
        float *qkv = randoms((size_t)T * C, 1), *g = randoms((size_t)T * s.v_heads, 2), *beta = randoms((size_t)T * s.v_heads, 2);
        for (size_t t = 0; t < T; ++t) {
            for (unsigned i = 0; i < 2 * K; ++i) qkv[t * C + i] *= cases[n].qs;
            for (unsigned i = 0; i < s.v_heads * s.dv; ++i) qkv[t * C + 2 * K + i] *= cases[n].vs;
        }
        for (size_t i = 0; i < (size_t)T * s.v_heads; ++i)
            g[i] = -fabsf(g[i]) * cases[n].gs - cases[n].go * (float)(next() % 2), beta[i] = fabsf(beta[i]);
        const size_t SN = (size_t)s.v_heads * s.dk * s.dv;
        float *S0 = randoms(SN, 2 * cases[n].ss), *S1 = malloc(SN * 4), *S2 = malloc(SN * 4);
        float *o1 = malloc((size_t)T * V * 4), *o2 = malloc((size_t)T * V * 4);
        memcpy(S1, S0, SN * 4), memcpy(S2, S0, SN * 4);
        scan_serial(&s, qkv, g, beta, T, S1, o1);
        reference_deltanet_scan(&s, qkv, g, beta, T, S2, o2);
        if (memcmp(o1, o2, (size_t)T * V * 4) || memcmp(S1, S2, SN * 4)) {
            fprintf(stderr, "test_reference_parallel: random scan case %zu (dk %u dv %u T %u) differs\n", n, s.dk, s.dv, T);
            exit(1);
        }
        total += T;
        for (size_t i = 0; i < (size_t)T * V; ++i) nonfinite += !isfinite(o1[i]);
        free(qkv), free(g), free(beta), free(S0), free(S1), free(S2), free(o1), free(o2);
    }
    printf("test_reference_parallel: %zu random scan cases, %u tokens, output and state identical (%zu non-finite outputs)\n",
           sizeof cases / sizeof *cases, total, nonfinite);
}

static struct tensor part(uint64_t rows, uint64_t columns, const uint16_t *data)
{
    return (struct tensor){.name = "part", .dtype = DTYPE_BF16, .rank = 2, .shape = {rows, columns},
                           .data = (const uint8_t *)data, .bytes = rows * columns * 2};
}

static void test_gather(void)
{
    const uint64_t rows[3] = {1000, 1, 777}, columns = 96, total = rows[0] + rows[1] + rows[2];
    FILE *file = tmpfile();
    uint16_t *content = malloc(total * columns * 2);
    for (size_t i = 0; i < total * columns; ++i) content[i] = (uint16_t)next();
    if (!file || fwrite(content, 2, total * columns, file) != total * columns || fflush(file)) exit(1);
    const uint16_t *map = mmap(NULL, total * columns * 2, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (map == MAP_FAILED) exit(1);
    struct tensor tensors[3] = {part(rows[0], columns, map), part(rows[1], columns, map + rows[0] * columns),
                                part(rows[2], columns, map + (rows[0] + rows[1]) * columns)};
    const struct tensor *table[3] = {tensors, tensors + 1, tensors + 2};
    const size_t count = 5000;
    uint64_t *want = malloc(count * 8);
    for (size_t i = 0; i < count; ++i) want[i] = i % 7 == 0 ? 1000 : i % 11 == 0 ? total - 1 : next() % total;  // repeats, edges
    float *expected = malloc(count * columns * 4), *got = malloc(count * columns * 4);
    for (size_t i = 0; i < count; ++i) {  // the former path: one reference_widen per row
        uint64_t at = want[i];
        unsigned piece = 0;
        while (at >= table[piece]->shape[0]) at -= table[piece++]->shape[0];
        reference_widen(table[piece], at * columns, columns, expected + i * columns);
    }
    bound_text_gather_rows(table, 3, want, count, got);
    same("PLE gather, all threads against per-row widen", expected, got, count * columns * 4);
    serial_apply = true;
    memset(got, 0, count * columns * 4);
    bound_text_gather_rows(table, 3, want, count, got);
    serial_apply = false;
    same("PLE gather, serial order against per-row widen", expected, got, count * columns * 4);
    munmap((void *)map, total * columns * 2), fclose(file);
    free(content), free(want), free(expected), free(got);
}

static void bench(unsigned T)
{
    const struct deltanet_shape s = {128, 16, 32, 128, 128, 4, 1e-6f, true, 1, false, false};
    const unsigned C = deltanet_channels(&s), V = s.v_heads * s.dv;
    float *qkv = randoms((size_t)T * C, 1), *g = randoms((size_t)T * s.v_heads, 1), *beta = randoms((size_t)T * s.v_heads, 1);
    for (size_t i = 0; i < (size_t)T * s.v_heads; ++i) g[i] = -fabsf(g[i]), beta[i] = fabsf(beta[i]);
    float *S = calloc((size_t)s.v_heads * s.dk * s.dv, 4), *o = malloc((size_t)T * V * 4);
    for (int serial = 1; serial >= 0; --serial) {
        serial_apply = serial;
        const double wall = clock_of(CLOCK_MONOTONIC), busy = clock_of(CLOCK_PROCESS_CPUTIME_ID);
        reference_deltanet_scan(&s, qkv, g, beta, T, S, o);
        printf("test_reference_parallel: scan T=%u heads=%u dk=dv=%u, %s: wall %.2f s, cpu %.2f s\n", T, s.v_heads, s.dk,
               serial ? "one thread" : "all threads", clock_of(CLOCK_MONOTONIC) - wall, clock_of(CLOCK_PROCESS_CPUTIME_ID) - busy);
    }
    serial_apply = false;
}

// ---- Frozen oracles: reference_ngram and reference_hyper_read as they were, one token after another ----

static float oracle_sigmoid(float x) { return 1 / (1 + expf(-x)); }

static void oracle_group_norm(const float *x, unsigned groups, unsigned n, const float *weight, float eps, float *y)
{
    for (unsigned g = 0; g < groups; ++g) {
        float sum = 0;
        for (unsigned i = 0; i < n; ++i) sum += x[g * n + i] * x[g * n + i];
        const float inverse = 1 / sqrtf(sum / n + eps);
        for (unsigned i = 0; i < n; ++i) y[g * n + i] = x[g * n + i] * inverse * weight[g * n + i];
    }
}

static void ngram_oracle(const struct ngram_shape *s, const struct ngram_weights *w, float *H, const float *e, unsigned T,
                         float *ring)
{
    const unsigned n = s->streams, W = s->width, N = n * W, E = s->embed, back = (s->taps - 1) * s->dilation;
    float *key = malloc((size_t)T * N * sizeof(float)), *value = malloc((size_t)T * W * sizeof(float));
    float *kn = malloc(N * sizeof(float)), *qn = malloc(N * sizeof(float)), *u = malloc((size_t)T * N * sizeof(float));
    float *history = calloc((size_t)(back + T) * N, sizeof(float));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)N, (int)E, 1, e, (int)E, w->key, (int)E, 0, key, (int)N);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)W, (int)E, 1, e, (int)E, w->value, (int)E, 0, value,
                (int)W);
    if (ring) memcpy(history, ring, (size_t)back * N * sizeof(float));
    for (unsigned t = 0; t < T; ++t) {
        oracle_group_norm(key + (size_t)t * N, n, W, w->key_norm, s->eps, kn);
        oracle_group_norm(H + (size_t)t * N, n, W, w->query_norm, s->eps, qn);
        for (unsigned k = 0; k < n; ++k) {
            float a = 0;
            for (unsigned i = 0; i < W; ++i) a += kn[k * W + i] * qn[k * W + i];
            a /= sqrtf((float)W);
            a = (float)((a > 0) - (a < 0)) * sqrtf(fmaxf(fabsf(a), 1e-6f));
            for (unsigned i = 0; i < W; ++i) u[(size_t)t * N + k * W + i] = oracle_sigmoid(a) * value[(size_t)t * W + i];
        }
        oracle_group_norm(u + (size_t)t * N, n, W, w->conv_norm, s->eps, history + (size_t)(back + t) * N);
    }
    for (unsigned t = 0; t < T; ++t)
        for (unsigned c = 0; c < N; ++c) {
            float acc = 0;
            for (unsigned j = 0; j < s->taps; ++j) acc += w->conv[c * s->taps + j] * history[(size_t)(t + j * s->dilation) * N + c];
            H[(size_t)t * N + c] += u[(size_t)t * N + c] + acc * oracle_sigmoid(acc);
        }
    if (ring) memcpy(ring, history + (size_t)T * N, (size_t)back * N * sizeof(float));
    free(key), free(value), free(kn), free(qn), free(u), free(history);
}

static void hyper_read_oracle(const struct hyper_shape *s, const struct hyper_weights *w, const float *H, unsigned T,
                              float *x, float *weights)
{
    const unsigned n = s->streams, W = s->width, N = n * W, R = s->rank;
    float *hn = malloc((size_t)T * N * sizeof(float)), *d = malloc((size_t)T * R * sizeof(float));
    float *m = malloc((size_t)T * N * sizeof(float));
    for (size_t r = 0; r < (size_t)T * n; ++r) {
        const float *h = H + r * W;
        float sum = 0;
        for (unsigned i = 0; i < W; ++i) sum += h[i] * h[i];
        const float inverse = 1 / sqrtf(sum / W + s->eps);
        for (unsigned i = 0; i < W; ++i) hn[r * W + i] = h[i] * inverse * w->norm[(r % n) * W + i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)R, (int)N, 1, hn, (int)N, w->down, (int)N, 0, d, (int)R);
    for (size_t i = 0; i < (size_t)T * R; ++i) d[i] = d[i] / n * oracle_sigmoid(d[i] / n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)N, (int)R, 1, d, (int)R, w->up, (int)R, 0, m, (int)N);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned i = 0; i < W; ++i) {
            float sum = 0;
            for (unsigned k = 0; k < n; ++k) {
                const size_t at = (size_t)t * N + k * W + i;
                sum += oracle_sigmoid(m[at]) * hn[at];
            }
            x[(size_t)t * W + i] = sum / n;
        }
    if (w->inject)
        for (unsigned t = 0; t < T; ++t)
            for (unsigned k = 0; k < n; ++k) {
                float sum = 0;
                for (unsigned i = 0; i < N; ++i) sum += w->inject[(size_t)k * N + i] * hn[(size_t)t * N + i];
                weights[t * n + k] = 2 * oracle_sigmoid(sum / n);
            }
    free(hn), free(d), free(m);
}

// FNV-1a of the bytes, printed so runs under different MODELC_THREADS can be compared.
static uint64_t fnv(uint64_t h, const void *data, size_t bytes)
{
    for (size_t i = 0; i < bytes; ++i) h = (h ^ ((const uint8_t *)data)[i]) * 1099511628211ull;
    return h;
}
static uint64_t digest = 1469598103934665603ull;

// Every shape against the oracle, on all threads and in serial order; with and without the ring.
static void test_ngram(void)
{
    const struct { unsigned n, W, E, taps, dilation, T; } cases[] = {
        {4, 64, 24, 4, 3, 150}, {1, 5, 3, 1, 1, 1}, {3, 7, 5, 3, 2, 17}, {4, 128, 64, 4, 3, 512}, {2, 33, 16, 2, 5, 40},
    };
    for (size_t k = 0; k < sizeof cases / sizeof *cases; ++k) {
        const unsigned n = cases[k].n, W = cases[k].W, N = n * W, E = cases[k].E, T = cases[k].T;
        const struct ngram_shape s = {n, W, E, cases[k].taps, cases[k].dilation, 1e-6f};
        const size_t back = (size_t)(s.taps - 1) * s.dilation;
        float *key = randoms((size_t)N * E, 0.5f), *value = randoms((size_t)W * E, 0.5f), *norms = randoms(3 * (size_t)N, 2);
        float *conv = randoms((size_t)N * s.taps, 1), *H0 = randoms((size_t)T * N, 2), *e = randoms((size_t)T * E, 2);
        float *ring0 = randoms(back * N + 1, 1);
        const struct ngram_weights w = {key, value, norms, norms + N, norms + 2 * N, conv};
        for (int with_ring = 0; with_ring < 2; ++with_ring) {
            float *H[3], *ring[3];
            for (int v = 0; v < 3; ++v) {  // 0: oracle, 1: all threads, 2: serial order
                H[v] = malloc((size_t)T * N * 4), ring[v] = malloc(back * N * 4 + 4);
                memcpy(H[v], H0, (size_t)T * N * 4), memcpy(ring[v], ring0, back * N * 4 + 4);
                serial_apply = v == 2;
                if (v) reference_ngram(&s, &w, H[v], e, T, with_ring ? ring[v] : NULL);
                else ngram_oracle(&s, &w, H[v], e, T, with_ring ? ring[v] : NULL);
                serial_apply = false;
            }
            for (int v = 1; v < 3; ++v)
                if (memcmp(H[0], H[v], (size_t)T * N * 4) || memcmp(ring[0], ring[v], back * N * 4)) {
                    fprintf(stderr, "test_reference_parallel: ngram case %zu ring %d variant %d differs\n", k, with_ring, v);
                    exit(1);
                }
            digest = fnv(digest, H[1], (size_t)T * N * 4), digest = fnv(digest, ring[1], back * N * 4);
            for (int v = 0; v < 3; ++v) free(H[v]), free(ring[v]);
        }
        free(key), free(value), free(norms), free(conv), free(H0), free(e), free(ring0);
    }
    printf("test_reference_parallel: ngram, %zu shapes with and without ring, identical to the serial oracle\n",
           sizeof cases / sizeof *cases);
}

static void test_hyper_read(void)
{
    const struct { unsigned n, W, R, T; } cases[] = {{4, 64, 8, 150}, {1, 5, 1, 1}, {3, 7, 5, 17}, {4, 256, 32, 300}};
    for (size_t k = 0; k < sizeof cases / sizeof *cases; ++k) {
        const unsigned n = cases[k].n, W = cases[k].W, N = n * W, R = cases[k].R, T = cases[k].T;
        const struct hyper_shape s = {n, W, R, 1e-6f};
        float *norm = randoms(N, 2), *down = randoms((size_t)R * N, 0.3f), *up = randoms((size_t)N * R, 0.3f);
        float *inject = randoms((size_t)n * N, 0.3f), *H = randoms((size_t)T * N, 3);
        for (int with_inject = 0; with_inject < 2; ++with_inject) {
            const struct hyper_weights w = {norm, down, up, with_inject ? inject : NULL};
            float *x[3], *weights[3];
            for (int v = 0; v < 3; ++v) {
                x[v] = malloc((size_t)T * W * 4), weights[v] = calloc((size_t)T * n, 4);
                serial_apply = v == 2;
                if (v) reference_hyper_read(&s, &w, H, T, x[v], weights[v]);
                else hyper_read_oracle(&s, &w, H, T, x[v], weights[v]);
                serial_apply = false;
            }
            for (int v = 1; v < 3; ++v)
                if (memcmp(x[0], x[v], (size_t)T * W * 4) || memcmp(weights[0], weights[v], (size_t)T * n * 4)) {
                    fprintf(stderr, "test_reference_parallel: hyper read case %zu inject %d variant %d differs\n", k,
                            with_inject, v);
                    exit(1);
                }
            digest = fnv(digest, x[1], (size_t)T * W * 4), digest = fnv(digest, weights[1], (size_t)T * n * 4);
            for (int v = 0; v < 3; ++v) free(x[v]), free(weights[v]);
        }
        free(norm), free(down), free(up), free(inject), free(H);
    }
    printf("test_reference_parallel: hyper read, %zu shapes with and without inject, identical to the serial oracle\n",
           sizeof cases / sizeof *cases);
}

// ---- The bound block (PLE, hyper reads and writes, DeltaNet or attention, MoE with a shared expert) ----

#define Q4M "model.language_model."
#define Q4H(prefix) {prefix "hc_norm.weight", NW, 0, 0}, {prefix "input_mix_weight_down.weight", 8, NW, 0}, \
    {prefix "input_mix_weight_up.weight", NW, 8, 0}
#define Q4L(l) Q4M "layers." #l "."
#define Q4LAYER(l) Q4H(Q4L(l) "attn_hyper_connection."), {Q4L(l) "attn_hyper_connection.block_inject_weight.weight", 4, NW, 0}, \
    Q4H(Q4L(l) "mlp_hyper_connection."), {Q4L(l) "mlp_hyper_connection.block_inject_weight.weight", 4, NW, 0}, \
    {Q4L(l) "mlp.gate.weight", E, 64, 0}, {Q4L(l) "mlp.experts.gate_up_proj", E, 64, 64}, \
    {Q4L(l) "mlp.experts.down_proj", E, 64, 32}, {Q4L(l) "mlp.shared_expert.gate_proj.weight", 48, 64, 0}, \
    {Q4L(l) "mlp.shared_expert.up_proj.weight", 48, 64, 0}, {Q4L(l) "mlp.shared_expert.down_proj.weight", 64, 48, 0}, \
    {Q4L(l) "mlp.shared_expert_gate.weight", 1, 64, 0}, {Q4L(l) "ple.key_proj.weight", NW, 24, 0}, \
    {Q4L(l) "ple.value_proj.weight", 64, 24, 0}, {Q4L(l) "ple.norm_key.weight", NW, 0, 0}, \
    {Q4L(l) "ple.norm_query.weight", NW, 0, 0}, {Q4L(l) "ple.norm_conv.weight", NW, 0, 0}, \
    {Q4L(l) "ple.conv1d.weight", NW, 1, 4}

// Route counts per expert, and in rows of `length` tokens per row and expert (the sizes of the expert products).
struct route_counts { uint32_t *counts, *rows; unsigned top, experts; size_t length; };
static void count_routes(void *context, const uint32_t *chosen, size_t tokens)
{
    const struct route_counts *r = context;
    for (size_t i = 0; i < tokens * r->top; ++i) ++r->counts[chosen[i]];
    for (size_t i = 0; r->rows && i < tokens * r->top; ++i) ++r->rows[i / r->top / r->length * r->experts + chosen[i]];
}

struct capture { float *x; bool seen; };
static void capture_moe_input(void *context, int slot, const float *x, size_t tokens, size_t columns)
{
    struct capture *c = context;
    if (slot != TAP_MLP) return;
    memcpy(c->x, x, tokens * columns * sizeof(float));
    c->seen = true;
}

// Rows of a two-layer block (DeltaNet, then attention) applied row by row as bound_text_apply does, against the MoE
// inputs of every row, one tech_moe_rows of all rows and the rows again with their MoE output given.
static void test_bound_block(unsigned E, unsigned TOP)
{
    enum { W = 64, NW = 4 * W, ROWS = 5, L = 40, EMBED = 24 };
    const char *error = NULL;
    char text[2048];
    snprintf(text, sizeof text,
        "{\"model_type\":\"qwen4_moe\", \"text_config\":{"
        "\"model_type\":\"qwen4_moe_text\",\"layer_types\":[\"linear_attention\",\"full_attention\"],"
        "\"vocab_size\":50,\"hidden_size\":64,\"num_hidden_layers\":2,\"max_position_embeddings\":128,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,\"linear_key_head_dim\":16,"
        "\"linear_value_head_dim\":16,\"linear_conv_kernel_dim\":4,\"hc_count\":4,\"hc_lowrank\":8,"
        "\"hidden_act\":\"silu\",\"output_gate_type\":\"sigmoid\",\"mamba_ssm_dtype\":\"float32\","
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.5},"
        "\"num_experts\":%u,\"num_experts_per_tok\":%u,\"moe_intermediate_size\":32,\"shared_expert_intermediate_size\":48,"
        "\"ple_layer_ids\":[1,2],\"ple_embed_dim\":24,\"ple_conv_kernel_size\":4,\"ngram_size\":3,"
        "\"indexer_budget\":64,\"indexer_compress_ratio\":4}}", E, TOP);
    struct json *config = json_parse(text, &error);
    if (!config || error) fail("test_reference_parallel: fixture config: %s", error ? error : "?");
    const struct recipe *recipe = mixer_recipe(config);
    const struct { const char *name; unsigned a, b, c; } input[] = {
        {Q4M "embed_tokens.weight", 50, W, 0}, {"lm_head.weight", 50, W, 0}, Q4H(Q4M "hyper_connection_mixer."),
        Q4LAYER(0), Q4LAYER(1),
        {Q4L(0) "linear_attn.in_proj_qkv.weight", 128, W, 0}, {Q4L(0) "linear_attn.in_proj_z.weight", 64, W, 0},
        {Q4L(0) "linear_attn.in_proj_b.weight", 4, W, 0}, {Q4L(0) "linear_attn.in_proj_a.weight", 4, W, 0},
        {Q4L(0) "linear_attn.conv1d.weight", 128, 1, 4}, {Q4L(0) "linear_attn.A_log", 4, 0, 0},
        {Q4L(0) "linear_attn.dt_bias", 4, 0, 0}, {Q4L(0) "linear_attn.norm.weight", 16, 0, 0},
        {Q4L(0) "linear_attn.out_proj.weight", W, 64, 0},
        {Q4L(1) "self_attn.q_proj.weight", 128, W, 0}, {Q4L(1) "self_attn.k_proj.weight", 32, W, 0},
        {Q4L(1) "self_attn.v_proj.weight", 32, W, 0}, {Q4L(1) "self_attn.o_proj.weight", W, 64, 0},
        {Q4L(1) "self_attn.q_norm.weight", 16, 0, 0}, {Q4L(1) "self_attn.k_norm.weight", 16, 0, 0},
    };
    enum { COUNT = sizeof(input) / sizeof(*input) };
    struct tensor metadata[COUNT];
    for (size_t j = 0; j < COUNT; ++j) {
        const size_t elements = (size_t)input[j].a * (input[j].b ? input[j].b : 1) * (input[j].c ? input[j].c : 1);
        metadata[j] = (struct tensor){.name = (char *)input[j].name, .rank = 1u + !!input[j].b + !!input[j].c,
                                      .dtype = DTYPE_F32, .shape = {input[j].a, input[j].b, input[j].c},
                                      .data = (const uint8_t *)randoms(elements, 0.4f), .bytes = elements * 4};
    }
    struct model with_tensors = {.model_type = (char *)recipe->model_type, .tensors = metadata, .tensor_count = COUNT};
    struct composition *c = compose(&with_tensors, recipe, config, "reference parallel fixture");
    if (c->tensors_bound != COUNT || c->context < L || c->residual.kind != RESIDUAL_HYPER || c->run_count != 2)
        fail("test_reference_parallel: unexpected fixture composition");
    const size_t carry = (size_t)L * NW;
    float *start = randoms(ROWS * carry, 1), *embeddings = randoms((size_t)ROWS * L * EMBED, 2);
    float *oracle = malloc(ROWS * carry * 4), *rows = malloc(ROWS * carry * 4), *x = malloc((size_t)ROWS * L * W * 4);
    float *y = malloc((size_t)ROWS * L * W * 4), *scratch = malloc(carry * 4);
    memcpy(oracle, start, ROWS * carry * 4), memcpy(rows, start, ROWS * carry * 4);
    uint32_t *counts = calloc(2 * E, 4), *sizes = calloc((size_t)ROWS * E, 4);
    unsigned products[3] = {0};  // expert products of one token, of 2 to 15 tokens, of 16 or more
    for (unsigned visit = 0; visit < c->run_count; ++visit) {
        const struct application *a = c->run + visit;
        const struct block *k = c->blocks + a->block;
        struct matrix slots[SLOT_COUNT] = {{0}};
        const struct op *moe = NULL;
        for (unsigned j = 0; j < k->count; ++j)
            if (k->ops[j].tech == TECH_MOE) moe = k->ops + j;
        for (unsigned j = 0; j < k->bindings; ++j) {
            const struct tensor *t = c->bindings[a->layer][j].tensor;
            if (t) slots[j] = (struct matrix){(float *)t->data, t->shape[0], t->rank > 1 ? t->shape[1] : 1, false};
        }
        const struct stacked_expert_source source = {.gate_up = op_binding(c, moe, a->layer, SLOT_EXPERT_GATE_UP)->tensor,
                                                     .down = op_binding(c, moe, a->layer, SLOT_EXPERT_DOWN)->tensor};
        memset(counts, 0, 2 * E * 4), memset(sizes, 0, (size_t)ROWS * E * 4);
        struct route_counts route[2] = {{counts, NULL, TOP, E, L}, {counts + E, sizes, TOP, E, L}};
        for (size_t r = 0; r < ROWS; ++r) {  // the oracle: whole rows, one after another
            const struct layer_weights w = {.slot = slots, .expert = reference_stacked_expert, .context = &source,
                                            .ngram_embeddings = embeddings + r * L * EMBED};
            struct carry s = {.T = L, .L = L, .h = oracle + r * carry};
            interpret_application(c, a, &w, &s, &(struct interpret_taps){.route = count_routes, .context = route}, false);
        }
        for (size_t r = 0; r < ROWS; ++r) {  // the MoE inputs, from a copy of the row
            const struct layer_weights w = {.slot = slots, .expert = reference_stacked_expert, .context = &source,
                                            .ngram_embeddings = embeddings + r * L * EMBED};
            memcpy(scratch, rows + r * carry, carry * 4);
            struct capture capture = {x + r * L * W, false};
            struct carry s = {.T = L, .L = L, .h = scratch};
            interpret_moe_inputs(c, a, &w, &s, &(struct interpret_taps){.tap = capture_moe_input, .context = &capture});
            if (!capture.seen) fail("test_reference_parallel: no MoE input");
        }
        const struct layer_weights all = {.slot = slots, .expert = reference_stacked_expert, .context = &source};
        tech_moe_rows(&moe->p.moe, slots + moe->first, &all, false, false, x, ROWS * L, L, y,
                      &(struct interpret_taps){.route = count_routes, .context = route + 1});
        for (size_t r = 0; r < ROWS; ++r) {
            const struct layer_weights w = {.slot = slots, .expert = reference_stacked_expert, .context = &source,
                                            .ngram_embeddings = embeddings + r * L * EMBED, .moe_out = y + r * L * W};
            struct carry s = {.T = L, .L = L, .h = rows + r * carry};
            interpret_application(c, a, &w, &s, NULL, false);
        }
        if (memcmp(oracle, rows, ROWS * carry * 4) || memcmp(counts, counts + E, E * 4)) {
            fprintf(stderr, "test_reference_parallel: bound block layer %u (%u experts) differs\n", a->layer, E);
            exit(1);
        }
        for (size_t i = 0; i < (size_t)ROWS * E; ++i) products[sizes[i] >= 16 ? 2 : sizes[i] > 1] += sizes[i] > 0;
    }
    digest = fnv(digest, rows, ROWS * carry * 4);
    printf("test_reference_parallel: bound block, %u experts top %u, %d rows of %d through DeltaNet and attention, MoE of "
           "all rows at once identical to row by row (expert products of 1 / 2-15 / 16+ tokens: %u / %u / %u)\n", E, TOP,
           ROWS, L, products[0], products[1], products[2]);
    for (size_t j = 0; j < COUNT; ++j) free((void *)metadata[j].data);
    free(start), free(embeddings), free(oracle), free(rows), free(x), free(y), free(scratch), free(counts), free(sizes);
    composition_free(c);
    json_free(config);
}

// Wall and CPU seconds of `runs` calls of one stage, all threads (MODELC_THREADS) and then one thread.
#define TIME_STAGE(name, runs, call)                                                                                  \
    for (int serial_ = 0; serial_ < 2; ++serial_) {                                                                  \
        serial_apply = serial_;                                                                                      \
        const double wall_ = clock_of(CLOCK_MONOTONIC), busy_ = clock_of(CLOCK_PROCESS_CPUTIME_ID);                  \
        for (int run_ = 0; run_ < (runs); ++run_) call;                                                              \
        printf("bench: %-28s %s: wall %.4f s, cpu %.4f s per call\n", name, serial_ ? "one thread " : "all threads", \
               (clock_of(CLOCK_MONOTONIC) - wall_) / (runs), (clock_of(CLOCK_PROCESS_CPUTIME_ID) - busy_) / (runs));   \
        serial_apply = false;                                                                                        \
    }

// One calibration row (T tokens) through each stage of a hybrid block at the given widths: the share of each stage.
static void bench_stages(unsigned T, unsigned W, unsigned E)
{
    const unsigned n = 4, N = n * W, R = 32;
    {
        const struct ngram_shape s = {n, W, E, 4, 3, 1e-6f};
        float *key = randoms((size_t)N * E, 0.05f), *value = randoms((size_t)W * E, 0.05f), *norms = randoms(3 * (size_t)N, 2);
        float *conv = randoms((size_t)N * 4, 1), *H = randoms((size_t)T * N, 1), *e = randoms((size_t)T * E, 1);
        const struct ngram_weights w = {key, value, norms, norms + N, norms + 2 * N, conv};
        TIME_STAGE("ngram", 3, reference_ngram(&s, &w, H, e, T, NULL));
        free(key), free(value), free(norms), free(conv), free(H), free(e);
    }
    {
        const struct deltanet_shape s = {W, 16, 32, 128, 128, 4, 1e-6f, true, 1, false, false};
        const unsigned C = deltanet_channels(&s), V = s.v_heads * s.dv;
        float *qkv = randoms((size_t)C * W, 0.02f), *z = randoms((size_t)V * W, 0.02f), *b = randoms(32 * (size_t)W, 0.02f);
        float *a = randoms(32 * (size_t)W, 0.02f), *conv = randoms((size_t)C * 4, 1), *alog = randoms(32, 1), *dt = randoms(32, 1);
        float *norm = randoms(128, 2), *out = randoms((size_t)W * V, 0.02f), *x = randoms((size_t)T * W, 1), *y = malloc((size_t)T * W * 4);
        const struct deltanet_weights w = {qkv, z, b, a, conv, alog, dt, norm, out};
        TIME_STAGE("deltanet", 3, reference_deltanet_tapped(&s, &w, x, T, NULL, NULL, y, NULL));
        free(qkv), free(z), free(b), free(a), free(conv), free(alog), free(dt), free(norm), free(out), free(x), free(y);
    }
    {
        const struct hyper_shape s = {n, W, R, 1e-6f};
        float *norm = randoms(N, 2), *down = randoms((size_t)R * N, 0.05f), *up = randoms((size_t)N * R, 0.05f);
        float *inject = randoms((size_t)n * N, 0.05f), *H = randoms((size_t)T * N, 1), *x = malloc((size_t)T * W * 4);
        float *weights = malloc((size_t)T * n * 4);
        const struct hyper_weights w = {norm, down, up, inject};
        TIME_STAGE("hyper read", 3, reference_hyper_read(&s, &w, H, T, x, weights));
        TIME_STAGE("hyper write", 3, reference_hyper_write(&s, H, x, weights, T));
        free(norm), free(down), free(up), free(inject), free(H), free(x), free(weights);
    }
    {
        // A quarter of the experts at a quarter of top-k: the same tokens per expert, a quarter of the work.
        const unsigned experts = 64, F = 512;
        const struct moe_p p = {.experts = experts, .top_k = 2, .hidden = F, .shared_hidden = F, .score = SCORE_SOFTMAX,
                                .renormalize = true, .scale = 1};
        uint16_t *gate_up = malloc((size_t)experts * 2 * F * W * 2), *down = malloc((size_t)experts * W * F * 2);
        for (size_t i = 0; i < (size_t)experts * 2 * F * W; ++i) gate_up[i] = (uint16_t)(0x3c00 + next() % 0x200 - 0x100) ^ (next() & 0x8000);
        for (size_t i = 0; i < (size_t)experts * W * F; ++i) down[i] = (uint16_t)(0x3c00 + next() % 0x200 - 0x100) ^ (next() & 0x8000);
        const struct tensor gu = {.name = "gate_up", .dtype = DTYPE_BF16, .rank = 3, .shape = {experts, 2 * F, W},
                                  .data = (const uint8_t *)gate_up, .bytes = (uint64_t)experts * 2 * F * W * 2};
        const struct tensor dn = {.name = "down", .dtype = DTYPE_BF16, .rank = 3, .shape = {experts, W, F},
                                  .data = (const uint8_t *)down, .bytes = (uint64_t)experts * W * F * 2};
        const struct stacked_expert_source source = {.gate_up = &gu, .down = &dn};
        struct matrix slot[SLOT_READ_QUERIES - SLOT_ROUTER] = {{randoms((size_t)experts * W, 0.05f), experts, W, false}};
        slot[SLOT_SHARED_GATE - SLOT_ROUTER] = (struct matrix){randoms((size_t)F * W, 0.02f), F, W, false};
        slot[SLOT_SHARED_UP - SLOT_ROUTER] = (struct matrix){randoms((size_t)F * W, 0.02f), F, W, false};
        slot[SLOT_SHARED_DOWN - SLOT_ROUTER] = (struct matrix){randoms((size_t)W * F, 0.02f), W, F, false};
        slot[SLOT_SHARED_EXPERT_GATE - SLOT_ROUTER] = (struct matrix){randoms(W, 0.05f), 1, W, false};
        const struct layer_weights weights = {.expert = reference_stacked_expert, .context = &source};
        enum { ROWS = 8 };
        float *x = randoms((size_t)ROWS * T * W, 1), *out = malloc((size_t)ROWS * T * W * 4);
        TIME_STAGE("moe (64 of 256 experts)", 2, tech_moe(&p, slot, &weights, false, false, x, T, out, NULL));
        TIME_STAGE("moe, 8 rows one by one", 1,
                   for (int r = 0; r < ROWS; ++r) tech_moe(&p, slot, &weights, false, false, x + (size_t)r * T * W, T,
                                                           out + (size_t)r * T * W, NULL));
        TIME_STAGE("moe, 8 rows at once", 1, tech_moe_rows(&p, slot, &weights, false, false, x, ROWS * T, T, out, NULL));        for (int i = 0; i < 10; ++i) free(slot[i].data);
        free(gate_up), free(down), free(x), free(out);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "--stages")) {
        bench_stages(argc > 2 ? (unsigned)atoi(argv[2]) : 512, 2048, argc > 3 ? (unsigned)atoi(argv[3]) : 1024);
        return 0;
    }
    test_deltanet();
    test_scan_random();
    test_gather();
    test_ngram();
    test_hyper_read();
    test_bound_block(16, 4);
    test_bound_block(32, 2);  // mostly products of a few tokens: Accelerate's small-M paths
    test_bound_block(4, 4);   // every token at every expert: products of a whole row
    printf("test_reference_parallel: digest %016llx (the same under any MODELC_THREADS)\n", (unsigned long long)digest);
    if (argc > 1 && !strcmp(argv[1], "--bench")) bench(argc > 2 ? (unsigned)atoi(argv[2]) : 4096);
    puts("test_reference_parallel: ok");
    return 0;
}
