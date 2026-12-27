// clang -O3 -mcpu=apple-m4 -Wall -Wextra -Werror tests/test_kv_k8v4.c -o build/test_kv_k8v4
#include <assert.h>
#include <math.h>
#ifndef KV_K8V4_WIDTH
#define KV_K8V4_WIDTH 256
#endif
#include "../runtime/tech/kv_head_formats.h"
#include "../runtime/tech/kv_spill.h"

enum { N = K8V4_ROWS, D = K8V4_DIM, Q = 64 };
static struct k8v4_group group;
static float16_t keys[N * D];
static float values[N][D], decoded[N][D], restored[N][D];
static int8_t v8[N][D];
static float vs8[N];

static void layout(void)
{
    const size_t old = 2 * N * D + 4 * (N + D), bytes = sizeof(group);
    assert(bytes == old - N * D / 2);
    // Ten positional states, two heads each, two FP16 key groups resident.
    const size_t available = KV_SPILL_DEFAULT_HOT - 20 * 2 * N * D * sizeof(float16_t);
    const size_t before = available / (20 * old) * N, after = available / (20 * bytes) * N;
    if (D == 256) assert(before == 102144 && after == 135168);
    if (D == 128) assert(old == 33792 && bytes == 25600);
    printf("D=%u bytes %zu -> %zu bpw %.4f -> %.4f saving %.6f%% tokens %zu -> %zu\n",
           D, old, bytes, 4.0 * old / (N * D), 4.0 * bytes / (N * D), 100.0 * (old - bytes) / old, before, after);
}

static void spill(void)
{
    struct kv_spill s;
    struct kv_spill_lease l;
    assert(kv_spill_open(&s, ".", 1, 2, 2 * sizeof(group), 2 * sizeof(group)));
    for (unsigned i = 0; i < 2; ++i) {
        assert(kv_spill_write_acquire(&s, 0, i, &l));
        memcpy((char *)l.data + i * sizeof(group), &group, sizeof(group));
        kv_spill_release(&s, &l);
    }
    assert(kv_spill_acquire(&s, 0, 0, &l));
    assert(!memcmp(l.data, &group, sizeof(group)) && s.stats.read_bytes == 2 * sizeof(group));
    kv_spill_release(&s, &l);
    kv_spill_close(&s);
}

static void pack(void)
{
    k8v4_keys(&group, keys, D);
    for (unsigned i = 0; i < N; ++i) k8v4_value(&group, i, values[i]);
}

static void unpack(void)
{
    for (unsigned i = 0; i < N; ++i) k8v4_unpack(&group, i, restored[i], decoded[i]);
}

static void check(void)
{
    pack();
    unpack();
    for (unsigned j = 0; j < D; ++j) {
        float peak = 0;
        for (unsigned i = 0; i < N; ++i) peak = fmaxf(peak, fabsf(keys[i * D + j]));
        assert(group.ks[j] == peak / 127);
        for (unsigned i = 0; i < N; ++i) {
            float k = keys[i * D + j];
            assert(group.row[i].k[j] == nearbyintf(k * (peak ? 127 / peak : 0)));
            assert(fabsf(restored[i][j] - k) <= .50002f * group.ks[j]);
        }
    }
    for (unsigned i = 0; i < N; ++i) {
        float peak = 0;
        for (unsigned j = 0; j < D; ++j) peak = fmaxf(peak, fabsf(values[i][j]));
        assert(group.vs[i] == peak / 7);
        for (unsigned j = 0; j < D; ++j) {
            float v = values[i][j];
            assert(fabsf(decoded[i][j] - v) <= .500002f * group.vs[i]);
            assert(decoded[i][j] == nearbyintf(v * (peak ? 7 / peak : 0)) * group.vs[i]);
        }
    }
}

// KV5 row quantization with the same NEON rounding as native.c.
static void pack8(void)
{
    for (unsigned i = 0; i < N; ++i) {
        float32x4_t peak = vdupq_n_f32(0);
        for (unsigned j = 0; j < D; j += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(values[i] + j)));
        float top = vmaxvq_f32(peak), inv = top ? 127 / top : 0;
        vs8[i] = top / 127;
        for (unsigned j = 0; j < D; j += 8)
            vst1_s8(v8[i] + j, k8v4_round8(vmulq_n_f32(vld1q_f32(values[i] + j), inv),
                                          vmulq_n_f32(vld1q_f32(values[i] + j + 4), inv)));
    }
}

static float sample(void)
{
    static uint32_t seed = 7;
    seed = seed * 1664525u + 1013904223u;
    return (float16_t)(((int)(seed >> 8) - 8388608) * (1.7320508f / 8388608));
}

static void softmax(double *x)
{
    double peak = x[0], sum = 0;
    for (unsigned i = 1; i < N; ++i) peak = fmax(peak, x[i]);
    for (unsigned i = 0; i < N; ++i) sum += (x[i] = exp(x[i] - peak));
    for (unsigned i = 0; i < N; ++i) x[i] /= sum;
}

struct metrics { double max, err, ref, norm, dot, kl; };

static void compare(struct metrics *m, const float *ref, const float *out, const double *p, const double *q)
{
    for (unsigned j = 0; j < D; ++j) {
        double a = ref[j], b = out[j], d = a - b;
        m->max = fmax(m->max, fabs(d));
        m->err += d * d;
        m->ref += a * a;
        m->norm += b * b;
        m->dot += a * b;
    }
    for (unsigned i = 0; i < N; ++i) m->kl += p[i] * log(p[i] / q[i]);
}

static void attention(void)
{
    struct metrics m[3] = {0};
    pack8();
    for (unsigned t = 0; t < Q; ++t) {
        float query[D], fp[D] = {0}, eight[D] = {0}, four[D] = {0}, oracle[D] = {0};
        double p[N] = {0}, q[N];
        for (unsigned j = 0; j < D; ++j) query[j] = sample();
        for (unsigned i = 0; i < N; ++i) {
            double dot = 0;
            for (unsigned j = 0; j < D; ++j) {
                p[i] += query[j] * keys[i * D + j];
                dot += query[j] * restored[i][j];
            }
            p[i] /= sqrt(D);
            q[i] = k8v4_dot(&group, i, query, NULL) / sqrt(D);
            assert(fabs(q[i] - dot / sqrt(D)) < 3e-6);
        }
        softmax(p);
        softmax(q);
        for (unsigned i = 0; i < N; ++i) {
            k8v4_accumulate(&group, i, q[i], four);
            for (unsigned j = 0; j < D; ++j) {
                fp[j] += p[i] * values[i][j];
                eight[j] += q[i] * v8[i][j] * vs8[i];
                oracle[j] += q[i] * decoded[i][j];
            }
        }
        for (unsigned j = 0; j < D; ++j) assert(fabsf(four[j] - oracle[j]) < 1e-6f);
        compare(m, fp, eight, p, q);
        compare(m + 1, fp, four, p, q);
        compare(m + 2, eight, four, q, q);  // same probabilities: KL is tautologically 0, so only value error is meaningful
    }
    const char *names[] = {"8 vs fp16", "4 vs fp16", "4 vs 8 (value error only)"};
    for (unsigned i = 0; i < 3; ++i) {
        struct metrics a = m[i];
        double rel = sqrt(a.err / a.ref), cosine = a.dot / sqrt(a.ref * a.norm);
        if (i < 2) printf("%s max %.8g rel %.8g cosine %.9g KL %.8g\n", names[i], a.max, rel, cosine, a.kl / Q);
        else printf("%s max %.8g rel %.8g cosine %.9g\n", names[i], a.max, rel, cosine);
        assert(rel < (i ? .09 : .012) && cosine > .995 && (i == 2 || a.kl / Q < 1e-4));
    }
}

#define TIME(label, operation) do { \
    uint64_t start = kv_spill_now(); \
    for (unsigned rep = 0; rep < 4096; ++rep) { \
        operation; \
        __asm__ volatile("" ::: "memory"); \
    } \
    printf("%s %.2f ns/head-row\n", label, (kv_spill_now() - start) / (4096.0 * N)); \
} while (0)

int main(void)
{
    layout();
    check();
    keys[0] = values[1][8] = -65504;
    keys[D] = values[1][0] = .00001f;
    keys[7] = values[2][15] = -0x1p-24f;
    for (unsigned j = 0; j < 15; ++j) values[3][j] = (int)j - 7;
    check();
    for (unsigned i = 0; i < N * D; ++i) {
        keys[i] = sample();
        values[i / D][i % D] = sample();
    }
    check();
    spill();
    attention();
    TIME("K8/V4 pack", pack());
    TIME("K8/V4 unpack", unpack());
    TIME("V4 pack", for (unsigned i = 0; i < N; ++i) k8v4_value(&group, i, values[i]));
    TIME("V8 pack", pack8());
    TIME("V4 unpack", for (unsigned i = 0; i < N; ++i) {
        memset(decoded[i], 0, sizeof(decoded[i]));
        k8v4_accumulate(&group, i, 1, decoded[i]);
    });
    TIME("V8 unpack", for (unsigned i = 0; i < N; ++i)
        for (unsigned j = 0; j < D; ++j) decoded[i][j] = v8[i][j] * vs8[i]);
}
