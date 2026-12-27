// xcrun clang -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Itests/fixtures/runtime tests/test_group32_sme.c -o build/test_group32_sme
#include <stddef.h>
#define MODEL_HYPER_STREAMS 4
#define MODEL_HYPER_RANK_MAX 256
#define MODEL_HYPER_BUFFERS 8
#define MODEL_MIXED_HYPER 1
#define MODEL_COMPACT_HYPER 1
#define MIX_RANK 256
#define MIX_CHANNELS 8192
static const struct mixed_projection { size_t source, down, up; unsigned db, ub; } mixed_rows[] = {{0, 0, 0, 8, 8}};
#define main runtime_main
#include "../runtime/native.c"
#undef main
#include <assert.h>

enum { C = MIX_CHANNELS, R = MIX_RANK, S = MODEL_HYPER_STREAMS, TMAX = 512, N = C * R };
static struct {
    uint16_t down[N], up[N], inject[S * C];
    unsigned char qd[N / 32 * 34], qu[N / 32 * 34], qi[S * C / 32 * 34];
} payload __attribute__((used, section("__MODEL,__weights")));
static float x[TMAX * C], down[TMAX * R], mix[TMAX * C], inject[TMAX * S], ref[TMAX * C];
static size_t offset(const void *p) { return (uintptr_t)p - (uintptr_t)weight_start; }

static unsigned random_byte(void)
{
    static unsigned state = 17;
    state = state * 1664525u + 1013904223u;
    return state >> 24;
}

static void matrix(unsigned char *q, unsigned n, unsigned bits, uint16_t *w)
{
    _Float16 *s = (_Float16 *)q;
    int8_t *codes = (int8_t *)(s + n / 32);
    for (unsigned g = 0; g < n / 32; ++g) s[g] = (1 + random_byte()) * (bits == 4 ? 1e-5f : 6e-7f);
    for (unsigned i = 0; i < n / 8 * bits; ++i) codes[i] = (int8_t)random_byte();
    if (w)
        for (unsigned i = 0; i < n; ++i) {
            float v = (float)s[i / 32] * codes[i];
            uint32_t u;
            memcpy(&u, &v, sizeof(u));
            w[i] = u >> 16;
        }
}

static void parity(unsigned bits, unsigned rows, unsigned cols, unsigned T)
{
    matrix(payload.qd, rows * cols, bits, NULL);
    const size_t at = offset(payload.qd);
    g32_product(at, bits, rows, cols, x, ref, T);
    memset(mix, 0xff, (T * rows + 1) * sizeof(float));
    const bool sme = hyper_uses_sme(T);
    g32_hyper_product(at, bits, rows, cols, x, mix, T, sme, 0, 0, NULL);
    if (!sme) assert(!memcmp(ref, mix, T * rows * sizeof(float)));
    assert(isnan(mix[T * rows]));
    float absolute = 0, relative = 0, peak = 0, at_max = 0;
    for (unsigned i = 0; i < T * rows; ++i) {
        float err = fabsf(mix[i] - ref[i]);
        assert(isfinite(err) && err <= 1e-4f * (1 + fabsf(ref[i])));
        absolute = fmaxf(absolute, err);
        float rel = err / fmaxf(1e-30f, fabsf(ref[i]));
        if (rel > relative) relative = rel, at_max = ref[i];
        peak = fmaxf(peak, fabsf(ref[i]));
    }
    if (sme) assert(absolute > 0 && absolute <= 1e-5f * peak);  // catch accidental NEON fallback on this fixture
    printf("Q%u T=%u %ux%u %s abs %.6g rel %.6g at %.6g abs/peak %.6g\n", bits, T, rows, cols, sme ? "SME" : "NEON",
           absolute, relative, at_max, absolute / peak);
}

static void paired(unsigned bits, unsigned T)
{
    matrix(payload.qd, N, bits, NULL);
    matrix(payload.qi, S * C, 8, NULL);
    g32_product(offset(payload.qd), bits, R, C, x, ref, T);
    g32_product(offset(payload.qi), 8, S, C, x, ref + T * R, T);
    const bool sme = hyper_uses_sme(T);
    g32_hyper_product(offset(payload.qd), bits, R, C, x, down, T, sme, offset(payload.qi), S, inject);
    for (unsigned i = 0; i < T * (R + S); ++i) {
        float v = i < T * R ? down[i] : inject[i - T * R];
        assert(sme ? fabsf(v - ref[i]) <= 1e-4f * (1 + fabsf(ref[i])) : v == ref[i]);
    }
}

#if SME_PREFILL
// Time the three projections only. All arms include packing/transposes, use the same inputs and reuse the pool.
static void projections(unsigned arm, unsigned T)
{
    if (!arm) {
        const size_t offsets[] = {offset(payload.down), offset(payload.inject), offset(payload.up)};
        const unsigned rows[] = {R, S, C};
        float *outputs[] = {down, inject, mix};
        bf16_multiply(2, offsets, rows, outputs, x, C, T);
        bf16_multiply(1, offsets + 2, rows + 2, outputs + 2, down, R, T);
    } else {
        const bool sme = arm == 2 && hyper_uses_sme(T);
        g32_hyper_product(offset(payload.qd), 8, R, C, x, down, T, sme, offset(payload.qi), S, inject);
        g32_hyper_product(offset(payload.qu), 8, C, R, down, mix, T, sme, 0, 0, NULL);
    }
}

static int order(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void benchmark(unsigned T)
{
    enum { PAIRS = 15 };
    double us[3][PAIRS];
    unsigned loops = T <= 5 ? 32 : T <= 64 ? 8 : 2;
    for (unsigned arm = 0; arm < 3; ++arm) projections(arm, T);
    for (unsigned i = 0; i < PAIRS; ++i) {
        for (unsigned j = 0; j < 6; ++j) {
            unsigned arm = ((j < 3 ? j : 5 - j) + i) % 3;
            uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            for (unsigned k = 0; k < loops; ++k) projections(arm, T);
            double time = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / (1000. * loops);
            us[arm][i] = j < 3 ? time : (us[arm][i] + time) / 2;
        }
    }
    for (unsigned arm = 0; arm < 3; ++arm) qsort(us[arm], PAIRS, sizeof(double), order);
    printf("T=%3u BF16 %.2f old Q8 %.2f new Q8 %.2f us\n", T, us[0][PAIRS / 2], us[1][PAIRS / 2], us[2][PAIRS / 2]);
}
#endif

int main(void)
{
    memory.bounded = true;
    memory.total = 256 << 20;
#if SME_PREFILL
    use_sme = sme_hyper = true;
    sme_tokens = 32;
#endif
    for (unsigned i = 32; i < TMAX * C; ++i) x[i] = ((int)random_byte() - 128) * .0073f;
    const unsigned tokens[] = {1, 5, 16, 32, 33, 64, 97, 256, 512};
    for (unsigned bits = 4; bits <= 8; bits *= 2) {
        for (unsigned i = 0; i < sizeof(tokens) / sizeof(*tokens); ++i) parity(bits, 67, 288, tokens[i]);
        parity(bits, 4, C, 65);
        parity(bits, R, C, 256);
        parity(bits, C, R, 256);
    }
    paired(4, 1);
    paired(4, 65);
    paired(8, 65);
#if SME_PREFILL
    sme_hyper = false;
    paired(8, 65);
    sme_hyper = true;
    matrix(payload.qd, N, 8, payload.down);
    matrix(payload.qu, N, 8, payload.up);
    matrix(payload.qi, S * C, 8, payload.inject);
    printf("ABBA median of 15 mirrored pairs, %u threads\n", workers + 1);
    benchmark(1);
    benchmark(5);
    benchmark(16);
    benchmark(64);
    benchmark(256);
#endif
}
