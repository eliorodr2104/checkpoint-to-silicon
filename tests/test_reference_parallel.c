// The reference's parallel loops (DeltaNet heads and rows, PLE row gather) against their serial order, byte for byte.
// Usage: test_reference_parallel [--bench]
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../src/common/util.h"
#include "../src/reference/bound_text.h"
#include "../src/reference/interpret.h"
#include "../src/reference/reference.h"
#include "../src/reference/tech_deltanet.h"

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
    const struct deltanet_shape s = {64, 2, 8, 32, 32, 4, 1e-6f, true};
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

static void bench(void)
{
    const struct deltanet_shape s = {128, 16, 32, 128, 128, 4, 1e-6f, true};
    const unsigned T = 4096, C = deltanet_channels(&s), V = s.v_heads * s.dv;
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

int main(int argc, char **argv)
{
    test_deltanet();
    test_gather();
    if (argc > 1 && !strcmp(argv[1], "--bench")) bench();
    puts("test_reference_parallel: ok");
    return 0;
}
