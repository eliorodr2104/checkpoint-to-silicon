// The vectorized activations and the pooled passes of the technology kernels against the plain loops they stand for, bit
// for bit: tanhf_libm against libm's tanhf (a dense sample; `all`: every one of the 2^32 inputs), the expert, dense and
// message activations against the scalar formulas, the experts' input preparation, the streams carry and a DeltaNet
// block with several updates per token against one token at a time, and MX4 rows against one dot product at a time. The
// SME half of the DeltaNet scan (MODEL_SME_DELTA_SCAN) sums in another order: within a limit, and repeatable.
// `bench` times the activations. Build (no checkpoint):
//   xcrun clang -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function
//     -Itests/fixtures/runtime tests/test_tech_parity.c -o build/test_tech_parity
#define TEST_SME_OUTLIERS 1
#define MODEL_STREAMS 4
#define MODEL_DELTANET_STATES 2
#define MODEL_DELTANET_MAX_DK 32
#define MODEL_DELTANET_MAX_DV 32
#define MODEL_DELTANET_ROW_FLOATS 1948
#define main runtime_main
#include "../runtime/native.c"
#undef main
#include "../runtime/tech/mx4.h"

#include <assert.h>

enum { W = MODEL_WIDTH, H = 4, QK = 2, D = 32, U = 2, V = H * D, K = QK * D, CIN = K * (1 + U) + U * V, TAPS = 4, TOKENS = 69 };
static struct {
    uint16_t q[K * W], k[U * K * W], v[U * V * W], z[V * W], a[H * W], b[H * U * W], out[W * V];
    float conv[TAPS][CIN], a_log[H], dt_bias[H], norm[H][D], mix[4], write[4], retention[4], stream_norm[W];
} operands __attribute__((used, section("__MODEL,__weights"))) = {.norm = {{1}}};
#define OFF(name) ((uintptr_t)operands.name - (uintptr_t)weight_start)

static uint32_t seed = 12345;
static float spread(float scale)  // in [-scale, scale)
{
    seed = seed * 1664525u + 1013904223u;
    return ((float)(seed >> 8) * 0x1p-23f - 1) * scale;
}
static void bf16(uint16_t *y, size_t n, float scale)
{
    for (size_t i = 0; i < n; ++i) {
        const float x = spread(scale);
        uint32_t bits;
        memcpy(&bits, &x, 4), y[i] = (uint16_t)(bits >> 16);
    }
}
static void fill(float *y, size_t n, float scale) { for (size_t i = 0; i < n; ++i) y[i] = spread(scale); }
static void idle(const struct phase *p, unsigned u) { (void)p, (void)u; }

static void tanh_against_libm(uint32_t stride)
{
    __block _Atomic unsigned long bad = 0, seen = 0;
    dispatch_apply(1024, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        unsigned long mine = 0, count = 0;
        for (uint64_t b = (uint64_t)c << 22; b < (uint64_t)(c + 1) << 22; b += 4ull * stride, count += 4) {
            const uint32x4_t in = {(uint32_t)b, (uint32_t)(b + stride), (uint32_t)(b + 2 * stride), (uint32_t)(b + 3 * stride)};
            const float32x4_t x = vreinterpretq_f32_u32(in), got = tanhf_libm(x);
            const float32x4_t want = {tanhf(x[0]), tanhf(x[1]), tanhf(x[2]), tanhf(x[3])};
            for (unsigned j = 0; j < 4; ++j)
                mine += vreinterpretq_u32_f32(got)[j] != vreinterpretq_u32_f32(want)[j];
        }
        atomic_fetch_add(&bad, mine), atomic_fetch_add(&seen, count);
    });
    // Around every range limit, in all lanes together with other ranges.
    const float edge[] = {0, 0x1p-149f, 0x1p-126f, 0x1p-27f, .125f, .5f, .75f, 9.01f, 0x1.20596cp3f, 0x1.fffffep127f, INFINITY, NAN};
    for (unsigned i = 0; i < 12; ++i)
        for (int d = -3; d <= 3; ++d)
            for (unsigned s = 0; s < 2; ++s) {
                uint32_t bits;
                memcpy(&bits, edge + i, 4), bits = (bits + (uint32_t)d) ^ s << 31;
                float x, want;
                memcpy(&x, &bits, 4), want = tanhf(x);
                const float32x4_t got = tanhf_libm((float32x4_t){x, .3f, 2, -x});
                bad += memcmp(&got, &want, 4) != 0, ++seen;
            }
    printf("test_tech_parity: tanhf_libm: %lu of %lu inputs differ from libm\n", (unsigned long)bad, (unsigned long)seen);
    assert(!bad);
}

static void activations(void)
{
    enum { F = MODEL_HIDDEN };
    static float g[TOKENS][F], u[TOKENS][F], want[TOKENS][F], got[TOKENS][F], x[TOKENS][W];
    fill(g[0], TOKENS * F, 40), fill(u[0], TOKENS * F, 12);
    g[3][5] = NAN, g[4][6] = INFINITY, g[5][7] = -INFINITY, u[6][8] = 0;
    const struct moe_c capped = {.gate_cap = 7.5f, .up_cap = 3.25f}, gate_free = {.clamp = 5.5f};
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned i = 0; i < F; ++i)
            want[t][i] = tanhf(g[t][i] / 7.5f) * 7.5f * (1 / (1 + expf(-g[t][i]))) * (tanhf(u[t][i] / 3.25f) * 3.25f);
    memcpy(got, g, sizeof(g));
    expert_activate(&capped, got[0], u[0], TOKENS, F);
    assert(isnan(got[3][5]) && isnan(want[3][5]));
    got[3][5] = want[3][5] = 0;  // which NaN a product of two NaNs returns is the compiler's operand order
    assert(!memcmp(got, want, sizeof(got)));
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned i = 0; i < F; ++i) {
            const float r = 5.5f * fmaxf(tanhf(g[t][i] / 5.5f), 0);
            want[t][i] = r * r;
        }
    memcpy(got, g, sizeof(g));
    expert_activate(&gate_free, got[0], NULL, TOKENS, F);
    assert(!memcmp(got, want, sizeof(got)));
    memcpy(got, g, sizeof(g));
    relu2_rows(got[0], TOKENS * F - 3, 5.5f);  // a tail outside the vectors
    assert(!memcmp(got, want, sizeof(got) - 3 * sizeof(float)));

    float blend[W], expected[W];
    fill(x[0], TOKENS * W, 2);
    for (unsigned i = 0; i < W; ++i) {
        const float stay = (1 - tanhf(x[2][i])) * x[0][i], add = tanhf(x[3][i]) * x[1][i];
        expected[i] = stay + add;
    }
    message_blend(x[0], x[1], x[2], x[3], blend, W);
    assert(!memcmp(blend, expected, sizeof(blend)));

    static struct activations serial;
    for (unsigned residual = 0; residual < 2; ++residual) {
        quant_prepare(&serial, x[0], W, TOKENS, residual);
        memset(&group_x, 0, sizeof(group_x));
        expert_quant(x[0], TOKENS, residual);
        assert(group_x.cols == W && group_x.tokens == TOKENS && group_x.residual == residual);
        for (unsigned t = 0; t < TOKENS; ++t) {
            const size_t groups = W / QUANT_GROUP * sizeof(float);
            assert(!memcmp(group_x.q[t], serial.q[t], W) && (!residual || !memcmp(group_x.r[t], serial.r[t], W)));
            assert(!memcmp(group_x.scale[t], serial.scale[t], groups) && !memcmp(group_x.sums[t], serial.sums[t], groups));
            assert(!memcmp(group_x.rest[t], serial.rest[t], groups));
        }
    }
    printf("test_tech_parity: expert, dense and message activations and the experts' input: equal to the scalar loops\n");
}

static void streams(void)
{
    fill(operands.mix, 4, 3), fill(operands.write, 4, 3), fill(operands.retention, 4, 3), fill(operands.stream_norm, W, 1);
    const struct stream_c c = {MODEL_STREAMS, 1e-6f, .4f};
    const struct stream_read_w r = {OFF(mix), OFF(stream_norm)};
    const struct stream_write_w w = {OFF(write), OFF(retention)};
    static row_t x[TOKENS], y[TOKENS], read[2][TOKENS];
    enum { ROW = MODEL_STREAMS * W };
    static float carry[2][TOKENS * ROW];
    fill(x[0], TOKENS * W, 2), fill(y[0], TOKENS * W, 2);
    for (unsigned one = 0; one < 2; ++one)  // the whole block, then a token at a time (on main)
        for (unsigned t = 0, step = one ? 1 : TOKENS; t < TOKENS; t += step) {
            float *S = carry[one] + (size_t)t * ROW;
            memcpy(S, streams_begin(x + t, step), step * ROW * sizeof(float));
            stream_write(&c, &w, S, y + t, step);
            stream_read(&c, &r, carry[one], t, step, read[one] + t);
        }
    assert(!memcmp(carry[0], carry[1], sizeof(carry[0])) && !memcmp(read[0], read[1], sizeof(read[0])));
    for (unsigned i = 0; i < W; ++i) {  // the reference's arithmetic, on one token
        float sum = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const float keep = 1 - .4f * (1 / (1 + expf(operands.retention[j]))), gain = 2 * (1 / (1 + expf(-operands.write[j])));
            const float s = fmaf(y[20][i], gain, x[20][i] * keep);
            assert(s == carry[0][(20 * 4 + j) * W + i]);
            sum = fmaf(s, 1 / (1 + expf(-operands.mix[j])), sum);
        }
        (void)sum;
    }
    printf("test_tech_parity: streams carry: a pooled block equals one token at a time\n");
}

static double gap(const float *a, const float *b, size_t n)
{
    double most = 0, top = 0;
    for (size_t i = 0; i < n; ++i) most = fmax(most, fabs((double)a[i] - b[i])), top = fmax(top, fabs(b[i]));
    assert(top > 1e-4 && isfinite(most));
    return most / top;
}

static void deltanet(void)
{
    bf16(operands.q, K * W, .3f), bf16(operands.k, U * K * W, .3f), bf16(operands.v, U * V * W, .3f), bf16(operands.z, V * W, .3f);
    bf16(operands.a, H * W, .1f), bf16(operands.b, H * U * W, .1f), bf16(operands.out, W * V, .3f);
    fill(operands.conv[0], TAPS * CIN, .5f), fill(operands.a_log, H, .5f), fill(operands.dt_bias, H, 1), fill(operands.norm[0], V, 1);
    const struct deltanet_p p = {QK, H, D, D, TAPS, TAPS - 1, 1e-6f, true, U, true, true, true};
    assert(delta_row_floats(&p) == MODEL_DELTANET_ROW_FLOATS);
    const struct delta_w w = {{0}, {OFF(z), 0, false}, {OFF(a), 0, false}, {OFF(b), 0, false}, {OFF(out), 0, false}, OFF(conv),
                              OFF(a_log), OFF(dt_bias), OFF(norm), {OFF(q), 0, false}, {OFF(k), 0, false}, {OFF(v), 0, false}};
    static row_t x[TOKENS], step[TOKENS], block[TOKENS], again[TOKENS];
    fill(x[0], TOKENS * W, 1);
    const size_t state = V * D;
    for (unsigned t = 0; t < TOKENS; ++t) delta_block(&p, &w, 1, x + t, 1, t, step + t, 0);
    delta_direct_tokens = TOKENS;  // the same recurrence for the block: every pass around it is pooled
    delta_block(&p, &w, 0, x, TOKENS, 0, block, 0);
    assert(!memcmp(block, step, sizeof(step)) && !memcmp(delta_state[0].storage, delta_state[1].storage, delta_state[0].bytes));
    delta_direct_tokens = 1;
    printf("test_tech_parity: DeltaNet with %d updates: a pooled block equals one token at a time\n", U);
#if DELTANET_SME && SME_PREFILL
    int sme = 0;
    size_t size = sizeof(sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme, &size, NULL, 0) || !sme) return;
    use_sme = true, sme_tokens = 32;
    delta_block(&p, &w, 0, x, TOKENS, 0, block, 0);
    assert(delta_scan.sme == H / 2 && delta_scan.shards == 1 + H - H / 2);
    const double output = gap(block[0], step[0], TOKENS * W), kept = gap(delta_state[0].storage, delta_state[1].storage, state);
    float *first = malloc(state * sizeof(float));
    memcpy(first, delta_state[0].storage, state * sizeof(float));
    for (unsigned i = 0; i < 20; ++i) {
        delta_block(&p, &w, 0, x, TOKENS, 0, again, 0);
        assert(!memcmp(again, block, sizeof(block)) && !memcmp(first, delta_state[0].storage, state * sizeof(float)));
    }
    free(first);
    printf("test_tech_parity: DeltaNet scan with half of the heads on SME: gaps to the token steps %.2g output, %.2g state; repeatable\n",
           output, kept);
    assert(output < 2e-4 && kept < 2e-4);
    delta_block(&p, &w, 0, x, 20, 0, again, 0);  // under sme_tokens: NEON
    assert(!delta_scan.sme && delta_scan.shards == H);
    use_sme = false;
#endif
}

static void mx4(void)
{
    enum { ROWS = 8, COLS = 256, N = 21 };
    static uint8_t m[ROWS * COLS / 2 + ROWS * COLS / 32];
    static float x[N][COLS], y[N][ROWS];
    for (unsigned i = 0; i < sizeof(m); ++i) seed = seed * 1664525u + 1013904223u, m[i] = (uint8_t)(seed >> 24);
    for (unsigned i = ROWS * COLS / 2; i < sizeof(m); ++i) m[i] = (uint8_t)(120 + m[i] % 12);
    fill(x[0], N * COLS, 3);
    const float *rows[N];
    for (unsigned t = 0; t < N; ++t) rows[t] = x[t];
    mx4_rows(m, ROWS, COLS, rows, N, y[0], ROWS, 0, ROWS);
    static const float value[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned t = 0; t < N; ++t)
        for (unsigned r = 0; r < ROWS; ++r) {
            float32x4_t sum = vdupq_n_f32(0);
            for (unsigned c = 0; c < COLS; ++c) {
                const size_t at = (size_t)r * COLS + c;
                const unsigned code = m[at / 2] >> (at % 2 * 4) & 15;
                const float v = value[code & 7] * (code & 8 ? -1 : 1) * ldexpf(1, m[ROWS * COLS / 2 + at / 32] - 127);
                sum[c % 4] = fmaf(v, x[t][c], sum[c % 4]);
            }
            const float want = vaddvq_f32(sum);
            assert(!memcmp(&want, &y[t][r], sizeof(want)));
        }
    printf("test_tech_parity: MX4 rows equal one dot product at a time\n");
}

static void bench(void)
{
    enum { N = 32 * 4096 };
    float *g = malloc(N * 4), *u = malloc(N * 4), *y = malloc(N * 4);
    const struct moe_c capped = {.gate_cap = 7.5f, .up_cap = 3.25f};
    for (float scale = .5f; scale < 20; scale *= 6) {
        fill(g, N, scale), fill(u, N, scale);
        double best[3] = {1e9, 1e9, 1e9};
        for (unsigned rep = 0; rep < 30; ++rep)
            for (unsigned way = 0; way < 3; ++way) {
                memcpy(y, g, N * 4);
                const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (!way)
                    for (unsigned i = 0; i < N; i += 4) {  // what moe_activate was: expf in lanes, tanhf scalar
                        float e[4];
                        vst1q_f32(e, expf_libm(vnegq_f32(vld1q_f32(y + i))));
                        for (unsigned j = 0; j < 4; ++j)
                            y[i + j] = tanhf(y[i + j] / 7.5f) * 7.5f * (1 / (1 + e[j])) * (tanhf(u[i + j] / 3.25f) * 3.25f);
                    }
                else if (way == 1) moe_activate(&capped, y, u, N);
                else expert_activate(&capped, y, u, 32, N / 32);
                best[way] = fmin(best[way], (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start));
            }
        printf("bench: softcapped SwiGLU, 32 x 4096 values in +-%g: scalar tanhf %.3f ms, vector %.3f ms, vector in the pool %.3f ms\n",
               scale, best[0] / 1e6, best[1] / 1e6, best[2] / 1e6);
    }
    free(g), free(u), free(y);
}

int main(int argc, char **argv)
{
    setenv("MODEL_SME_DELTA_SCAN", "1", 1);
    tasks(idle, 1);  // starts the pool
    if (argc > 1 && !strcmp(argv[1], "bench")) return bench(), 0;
    tanh_against_libm(argc > 1 && !strcmp(argv[1], "all") ? 1 : 61);
    activations(), streams(), deltanet(), mx4();
    printf("test_tech_parity: ok\n");
    return 0;
}
