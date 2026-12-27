// The clipped attention's heads side by side against one thread, byte for byte, with the peak memory of their L x L
// scores. Usage: test_attention_scratch [L]   (default 8192: 256 MiB of scores per head). The hash printed is the same
// for every MODELC_THREADS.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#include "../src/common/util.h"
#include "../src/reference/interpret.h"

enum { W = 16, H = 8, KV = 2, D = 8, R = 4, X = 8, TAPS = 3 };

static float *randoms(size_t n)
{
    static unsigned long long seed = 88172645463325252ull;
    float *x = checked_malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        x[i] = (float)(seed >> 40) / (float)(1 << 24) - 0.5f;
    }
    return x;
}

static size_t peak(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (size_t)u.ru_maxrss;
}

int main(int argc, char **argv)
{
    const size_t big = argc > 1 ? (size_t)atol(argv[1]) : 8192;
    const struct attention_p p = {
        .heads = H, .kv_heads = KV, .head_dim = D, .inputs = 3, .rope = ROPE_NONE, .taps = TAPS, .d_rel = R, .extent = X,
        .qk_clip = 4, .relative_clip = 4, .log_floor = 16, .log_alpha = 0.1f, .eps = 1e-6f, .value_norm = true,
    };
#define M(s, rows, columns) [SLOT_##s - SLOT_Q] = {randoms((size_t)(rows) * (columns)), rows, columns, false}
    const struct matrix weights[SLOT_CONV_WEIGHT - SLOT_Q] = {
        M(Q, H * D, W), M(K, KV * D, W), M(V, KV * D, W), M(O, W, H * D), M(GATE, H * D, W), M(SINK, H, W),
        M(RELATIVE, H * R, W), M(Q_SCALE, H, D), M(RELATIVE_SCALE, H, R), M(RELATIVE_PROJ, R, X),
        M(K_CONV, KV * D, TAPS), M(V_CONV, KV * D, TAPS),
    };
    // {row length, rows}: the long row first (its peak is the check), then several short ones.
    const size_t shapes[][2] = {{big, 1}, {700, 3}};
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < 2; ++i) {
        const size_t L = shapes[i][0], T = L * shapes[i][1], bytes = T * W * sizeof(float);
        float *x = randoms(T * W), *out = checked_malloc(bytes), *other = checked_malloc(bytes);
        const float *const in[3] = {x, x, x};
        tech_attention(&p, weights, in, T, L, out, NULL, false);
        const size_t side_by_side = peak();
        memory_budget = 1;  // no room: one head at a time
        tech_attention(&p, weights, in, T, L, other, NULL, false);
        check(!memcmp(out, other, bytes), "L %zu: a budget changes the output", L);
        memory_budget = 0, serial_apply = true;
        tech_attention(&p, weights, in, T, L, other, NULL, false);
        check(!memcmp(out, other, bytes), "L %zu: threads change the output", L);
        serial_apply = false;
        for (size_t j = 0; j < bytes; ++j) hash = (hash ^ ((const unsigned char *)out)[j]) * 1099511628211ull;
        printf("test_attention_scratch: L %zu x %zu rows identical, peak %zu MiB\n", L, shapes[i][1], side_by_side >> 20);
        // 1 GiB of scores in flight and the rest of the process.
        if (!i) check(side_by_side < (size_t)1536 << 20, "peak memory %zu MiB: the scores are not bounded", side_by_side >> 20);
        free(x), free(out), free(other);
    }
    printf("test_attention_scratch: hash %016llx\n", (unsigned long long)hash);
    return 0;
}
