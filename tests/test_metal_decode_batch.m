// Verification batches on the GPU: 1 to 8 rows per weight read, whole layers chained in one command.
// Parity against the CPU's own tile, rotation and quantization code, then with `bench` the time per batch size.
//   make build/metal_ops.metallib
//   xcrun clang -O2 -mcpu=native -fobjc-arc -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function
//     tests/test_metal_decode_batch.m -framework Metal -framework Foundation
//     -Wl,-sectcreate,__TEXT,__metallib,build/metal_ops.metallib -o build/test_metal_decode_batch
//   build/test_metal_decode_batch [bench]
#include "../runtime/metal.m"
#include <arm_neon.h>
#include <math.h>
#include <sys/mman.h>

#undef assert
#define assert(x) ((x) ? (void)0 : (fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x), abort()))

enum { QUANT_GROUP = 64, BLOCK = 8, MAX_COLS = 2304, ROUTES = 8, LAYERS = 8, REPEATS = 25 };
static signed char signs[2][MAX_COLS] __attribute__((aligned(16)));  // width, hidden
static unsigned W, F;
static void check(bool ok, const char *message) { if (!ok) fprintf(stderr, "%s\n", message), abort(); }
static void rotation_of(unsigned n, unsigned *block, const signed char **s) { *block = n % 128 ? 64 : 128, *s = signs[n != W]; }
#include "../runtime/tech/tile_format.h"
#include "../runtime/tech/hadamard.h"
#include "../runtime/tech/affine_tile.h"

static uint64_t seed = 0x9e3779b97f4a7c15;
static uint64_t next(void) { return seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; }
static float uniform(void) { return (float)(next() >> 40) / (1 << 24); }

// runtime/native.c exp_neon and silu_up.
static float32x4_t exp_neon(float32x4_t x)
{
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88)), vdupq_n_f32(-88));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0.693359375f)), n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), vdupq_n_f32(1.9875691500e-4f), r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1)), p, vmulq_f32(r, r));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}

static void activate(float *g, const float *u, unsigned n, float gate_cap, float up_cap)
{
    for (unsigned i = 0; i < n; i += 4) {
        const float32x4_t v = vld1q_f32(g + i);
        if (gate_cap == 0)
            vst1q_f32(g + i, vmulq_f32(vdivq_f32(v, vaddq_f32(vdupq_n_f32(1), exp_neon(vnegq_f32(v)))), vld1q_f32(u + i)));
        else for (unsigned j = i; j < i + 4; ++j)
            g[j] = tanhf(g[j] / gate_cap) * gate_cap * (1 / (1 + expf(-g[j]))) * (tanhf(u[j] / up_cap) * up_cap);
    }
}

// runtime/tech/bf16.c dot_bf16.
static float dot_bf16(const uint16_t *w, const float *x, unsigned n)
{
    float32x4_t s[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
    for (unsigned i = 0; i < n; i += 4)
        s[i / 4 % 2] = vfmaq_f32(s[i / 4 % 2], vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w + i), 16)), vld1q_f32(x + i));
    return vaddvq_f32(vaddq_f32(s[0], s[1]));
}

static void cpu_bf16(const uint16_t *w, const float *x, unsigned rows, unsigned cols, unsigned T, float *y)
{
    for (unsigned t = 0; t < T; ++t)
        for (unsigned r = 0; r < rows; ++r) y[(size_t)t * rows + r] = dot_bf16(w + (size_t)r * cols, x + (size_t)t * cols, cols);
}

static size_t packed(unsigned rows, unsigned cols, unsigned bits) { return expert_matrix_size(rows, cols, bits); }

static void cpu_affine(const unsigned char *w, unsigned bits, const float *x, unsigned rows, unsigned cols, unsigned T, float *y)
{
    static struct activations in;
    quant_prepare(&in, x, cols, T, false);
    for (unsigned r = 0; r < rows; r += 4) quant_tile(w + packed(r, cols, bits), bits, &in, 0, T, false, y + r, rows);
}

static void cpu_experts(const struct gpu_batch_expert *e, unsigned count, unsigned T, float gate_cap, float up_cap,
                        const float *x, float *out)
{
    static float in[BLOCK * MAX_COLS], g[BLOCK * MAX_COLS], u[BLOCK * MAX_COLS], d[BLOCK * MAX_COLS];
    memset(out, 0, (size_t)T * W * sizeof(float));
    for (; count--; ++e) {
        for (unsigned j = 0; j < e->tokens; ++j) memcpy(in + (size_t)j * W, x + (size_t)e->token[j] * W, W * sizeof(float));
        cpu_affine(e->gate, e->gate_bits, in, F, W, e->tokens, g);
        cpu_affine(e->up, e->up_bits, in, F, W, e->tokens, u);
        activate(g, u, e->tokens * F, gate_cap, up_cap);
        cpu_affine(e->down, e->down_bits, g, W, F, e->tokens, d);
        for (unsigned j = 0; j < e->tokens; ++j)
            for (unsigned i = 0; i < W; ++i) out[(size_t)e->token[j] * W + i] += d[(size_t)j * W + i] * e->weight[j];
    }
}

static void cpu_ffn(const uint16_t *const w[3], unsigned hidden, unsigned T, const float *x, float *out)
{
    static float g[BLOCK * MAX_COLS], u[BLOCK * MAX_COLS];
    cpu_bf16(w[0], x, hidden, W, T, g), cpu_bf16(w[1], x, hidden, W, T, u);
    activate(g, u, T * hidden, 0, 0);
    cpu_bf16(w[2], g, W, hidden, T, out);
}

struct error { double abs, rel; };
static struct error compare(const float *a, const float *b, size_t n)
{
    double worst = 0, peak = 0;
    for (size_t i = 0; i < n; ++i) {
        assert(isfinite(a[i]) && isfinite(b[i]));
        worst = fmax(worst, fabs((double)a[i] - b[i])), peak = fmax(peak, fabs(b[i]));
    }
    assert(peak > 1e-3);
    return (struct error){worst, worst / peak};
}

// Random codes and scales, with units and zeros of a trained matrix's order so that activations stay near one.
static void fill_affine(unsigned char *p, unsigned rows, unsigned cols, unsigned bits)
{
    const size_t bytes = packed(rows, cols, bits), group = 4 * (2 + 8 * bits), stride = packed(4, cols, bits);
    for (size_t i = 0; i < bytes; i += 8) *(uint64_t *)(void *)(p + i) = next();
    const float unit = 0.04f / sqrtf(cols) / (1 << bits);
    for (size_t tile = 0; tile < bytes; tile += stride) {
        for (unsigned r = 0; r < 4; ++r) ((__fp16 *)(void *)(p + tile))[r] = (__fp16)(unit * (0.5f + uniform()));
        for (size_t g = tile + 8; g < tile + stride; g += group)
            for (unsigned r = 0; r < 4; ++r) p[g + 4 + r] = (unsigned char)((1 << bits) - 3 + next() % 5);
    }
}

static void fill_bf16(uint16_t *p, unsigned rows, unsigned cols)
{
    const float scale = 6 / sqrtf(cols);
    for (size_t i = 0; i < (size_t)rows * cols; ++i) {
        const union { float value; uint16_t half[2]; } v = {(uniform() - 0.5f) * scale};
        p[i] = v.half[1];
    }
}

static unsigned char *pool;
static size_t pool_bytes;
static id<MTLBuffer> pool_buffer;
static struct metal_loop_view pool_view(const void *p) { return (struct metal_loop_view){pool_buffer, (size_t)((const unsigned char *)p - pool)}; }

struct routes {
    unsigned count, token[BLOCK * ROUTES][BLOCK];
    float weight[BLOCK * ROUTES][BLOCK];
    struct gpu_batch_expert expert[BLOCK * ROUTES];
};

// T rows of ROUTES experts each. `fresh` experts of every row after the first are new to the visit.
static void route(struct routes *r, unsigned T, double fresh)
{
    *r = (struct routes){0};
    for (unsigned t = 0; t < T; ++t) {
        const unsigned known = r->count, want = t ? (unsigned)lround(ROUTES * (1 + fresh * t)) - known : ROUTES;
        for (unsigned i = 0; i < ROUTES; ++i) {
            unsigned e;
            if (i < want) e = r->count++;
            else do e = (unsigned)(next() % known); while (r->expert[e].tokens && r->token[e][r->expert[e].tokens - 1] == t);
            const unsigned j = r->expert[e].tokens++;
            r->token[e][j] = t, r->weight[e][j] = (0.5f + uniform()) / ROUTES;
        }
    }
    for (unsigned e = 0; e < r->count; ++e) r->expert[e].token = r->token[e], r->expert[e].weight = r->weight[e];
}

static size_t expert_bytes(const unsigned bits[3]) { return packed(F, W, bits[0]) + packed(F, W, bits[1]) + packed(W, F, bits[2]); }

static void place(struct gpu_batch_expert *e, const unsigned char *p, const unsigned bits[3])
{
    e->gate = p, e->up = e->gate + packed(F, W, bits[0]), e->down = e->up + packed(F, W, bits[1]);
    e->gate_bits = bits[0], e->up_bits = bits[1], e->down_bits = bits[2];
}

static void fill_expert(unsigned char *p, const unsigned bits[3])
{
    struct gpu_batch_expert e;
    place(&e, p, bits);
    fill_affine((unsigned char *)(uintptr_t)e.gate, F, W, bits[0]);
    fill_affine((unsigned char *)(uintptr_t)e.up, F, W, bits[1]);
    fill_affine((unsigned char *)(uintptr_t)e.down, W, F, bits[2]);
}

static float given[BLOCK * MAX_COLS], got[BLOCK * MAX_COLS], want[BLOCK * MAX_COLS];
static struct metal_batch_kernels kernels;

static void shape(unsigned width, unsigned hidden)
{
    W = width, F = hidden;
    for (unsigned i = 0; i < 2 * MAX_COLS; ++i) signs[0][i] = next() & 1 ? 1 : -1;
    for (unsigned i = 0; i < BLOCK * MAX_COLS; ++i) given[i] = 2 * uniform() - 1;
    given[3] = 40;  // an outlier group
    memset(given + 64, 0, 64 * sizeof(float));
    if (width % 128 == 0) memset(given + 64, 0, 192 * sizeof(float));  // a zero rotation block: peak 0
}

static void parity(unsigned width, unsigned hidden)
{
    static const unsigned mixes[][3] = {{2, 2, 2}, {3, 3, 3}, {4, 4, 4}, {4, 2, 3}};
    shape(width, hidden);
    for (unsigned capped = 0; capped < 2; ++capped) {
        const struct gpu_batch_config config = {W, F, ROUTES, capped ? 5 : 0, capped ? 3 : 0, signs[0], signs[1]};
        assert(!gpu_batch_open(&config, 4096));
        assert(gpu_batch_open(&config, SIZE_MAX));
        if (!batch_region[0].buffer) assert(gpu_batch_bind(pool, pool_bytes));
        for (unsigned m = 0; m < 4; ++m) {
            struct error worst = {0};
            for (unsigned T = 1; T <= BLOCK; ++T) {
                struct routes r;
                route(&r, T, 0.5);
                for (unsigned e = 0; e < r.count; ++e) {
                    const size_t at = (e % 5) * expert_bytes(mixes[m]);  // five experts: the arithmetic is under test
                    assert(at + expert_bytes(mixes[m]) <= pool_bytes);
                    if (e < 5 && T == 1) fill_expert(pool + at, mixes[m]);
                    place(r.expert + e, pool + at, mixes[m]);
                }
                assert(gpu_batch_experts(r.expert, r.count, T, given, got));
                cpu_experts(r.expert, r.count, T, config.gate_cap, config.up_cap, given, want);
                const struct error error = compare(got, want, (size_t)T * W);
                if (!capped) assert(!memcmp(got, want, (size_t)T * W * sizeof(float)));
                worst.abs = fmax(worst.abs, error.abs), worst.rel = fmax(worst.rel, error.rel);
            }
            assert(worst.rel < 2e-3);
            printf("| %u/%u | %u/%u/%u | %s | %.2g | %.2g |\n", W, F, mixes[m][0], mixes[m][1], mixes[m][2],
                   capped ? "capped" : "plain", worst.abs, worst.rel);
        }
    }
}

static id<MTLBuffer> rows_buffer, work_buffer;
static struct metal_loop_view state(unsigned i) { return (struct metal_loop_view){rows_buffer, i * sizeof(given)}; }
static struct metal_loop_view sign_view(unsigned i) { return (struct metal_loop_view){rows_buffer, 2 * sizeof(given) + i * sizeof(signs[0])}; }
static struct metal_loop_view work(void) { return (struct metal_loop_view){work_buffer, 0}; }

static bool encode_experts(id<MTLComputeCommandEncoder> e, const struct routes *r, unsigned T, unsigned from)
{
    struct metal_batch_expert list[BLOCK * ROUTES];
    for (unsigned i = 0; i < r->count; ++i)
        list[i] = (struct metal_batch_expert){pool_view(r->expert[i].gate), pool_view(r->expert[i].up), pool_view(r->expert[i].down), r->expert + i};
    const struct metal_batch_layer layer = {W, F, T, r->count, 0, 0, state(from), state(1 - from), sign_view(0), sign_view(1), work(), list};
    return metal_batch_experts(e, &kernels, &layer);
}

static bool encode_ffn(id<MTLComputeCommandEncoder> e, const uint16_t *const w[3], unsigned hidden, unsigned T, unsigned from)
{
    const struct metal_batch_ffn ffn = {W, hidden, T, pool_view(w[0]), pool_view(w[1]), pool_view(w[2]), state(from), state(1 - from), work()};
    return metal_batch_ffn(e, &kernels, &ffn);
}

static void load_rows(void)
{
    memcpy(rows_buffer.contents, given, sizeof(given));
    memcpy((unsigned char *)rows_buffer.contents + 2 * sizeof(given), signs, sizeof(signs));
}

// Four routed visits alternating with BF16 FFNs in one command, against the same chain on the CPU.
static void chain(unsigned width, unsigned hidden)
{
    static const unsigned bits[3] = {4, 3, 2};
    shape(width, hidden);
    const uint16_t *w[3];
    unsigned char *at = pool;
    for (unsigned i = 0; i < 3; ++i, at += (size_t)W * F * 2)
        fill_bf16((uint16_t *)(void *)at, i < 2 ? F : W, i < 2 ? W : F), w[i] = (const uint16_t *)(void *)at;
    for (unsigned i = 0; i < 5; ++i) fill_expert(at + i * expert_bytes(bits), bits);
    for (unsigned T = 1; T <= BLOCK; ++T) {
        struct routes r[4];
        load_rows();
        memcpy(want, given, sizeof(want));
        struct metal_pass pass = {0};
        id<MTLComputeCommandEncoder> e = metal_pass_begin(&pass, queue);
        for (unsigned l = 0; l < 4; ++l) {
            route(r + l, T, 0.5);
            for (unsigned i = 0; i < r[l].count; ++i) place(r[l].expert + i, at + ((i + l) % 5) * expert_bytes(bits), bits);
            // Mixing weights that keep every row near one, as a model's norms do. Metal flushes subnormals.
            cpu_experts(r[l].expert, r[l].count, T, 0, 0, want, got);
            float peak[BLOCK] = {0};
            for (size_t i = 0; i < (size_t)T * W; ++i) peak[i / W] = fmaxf(peak[i / W], fabsf(got[i]));
            for (unsigned i = 0; i < r[l].count; ++i)
                for (unsigned j = 0; j < r[l].expert[i].tokens; ++j) r[l].weight[i][j] *= 4 / peak[r[l].token[i][j]];
            assert(encode_experts(e, r + l, T, 0) && encode_ffn(e, w, F, T, 1));
            cpu_experts(r[l].expert, r[l].count, T, 0, 0, want, got);
            cpu_ffn(w, F, T, got, want);
        }
        assert(hybrid_finish(&pass, M_EXPERT, 0));
        compare(rows_buffer.contents, want, (size_t)T * W);
        assert(!memcmp(rows_buffer.contents, want, (size_t)T * W * sizeof(float)));
    }
    printf("chained %u/%u: 4 routed visits and 4 BF16 FFNs in one command equal the CPU bit for bit, 1 to 8 rows\n", W, F);
}

static void projections(void)
{
    // Row counts off the kernel's tile of 8, as the one-row mixing gate, with the input rows permuted.
    static const unsigned rows[] = {1, 3, 8, 13, 256}, cols[] = {8, 72, 2048};
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned T = 1; T <= BLOCK; ++T) {
                struct metal_batch_args a = {rows[i], cols[j], T, {0}};
                fill_bf16((uint16_t *)(void *)pool, a.rows, a.cols);
                load_rows();
                float *guard = (float *)(void *)((unsigned char *)rows_buffer.contents + sizeof(given)) + (size_t)T * a.rows;
                *guard = 1234;
                for (unsigned t = 0; t < T; ++t) {
                    a.row[t] = T - 1 - t;
                    cpu_bf16((const uint16_t *)(void *)pool, given + (size_t)a.row[t] * a.cols, a.rows, a.cols, 1, got + (size_t)t * a.rows);
                }
                struct metal_pass pass = {0};
                assert(metal_batch_bf16(metal_pass_begin(&pass, queue), &kernels, pool_view(pool), state(0), state(1), &a));
                assert(hybrid_finish(&pass, M_BF16, 1));
                assert(!memcmp((unsigned char *)rows_buffer.contents + sizeof(given), got, (size_t)T * a.rows * sizeof(float)) && *guard == 1234);
            }
    printf("BF16 projections of 1 to 256 rows equal the CPU's dot_bf16 bit for bit, 1 to 8 inputs\n");
}

static void rejects(void)
{
    static const unsigned bits[3] = {4, 4, 4}, wide[3] = {4, 5, 4};
    shape(128, 192);
    struct routes r;
    route(&r, 2, 0.5);
    for (unsigned e = 0; e < r.count; ++e) place(r.expert + e, pool, bits);
    const struct gpu_batch_config config = {W, F, ROUTES, 0, 0, signs[0], signs[1]}, narrow = {96, F, ROUTES, 0, 0, signs[0], signs[1]};
    const struct gpu_batch_config half = {W, F, ROUTES, 5, 0, signs[0], signs[1]};
    assert(!gpu_batch_open(&narrow, SIZE_MAX) && !gpu_batch_open(&half, SIZE_MAX) && gpu_batch_open(&config, SIZE_MAX));
    got[0] = 42;
    static unsigned char loose[1 << 17] __attribute__((aligned(16)));
    assert(!gpu_batch_experts(r.expert, r.count, 0, given, got) && !gpu_batch_experts(r.expert, r.count, BLOCK + 1, given, got));
    assert(!gpu_batch_experts(r.expert, r.count, 1, given, got));  // a route past the visit's rows
    struct gpu_batch_expert good = r.expert[0];
    place(r.expert, loose, bits), assert(!gpu_batch_experts(r.expert, r.count, 2, given, got));  // not bound
    place(r.expert, pool, wide), assert(!gpu_batch_experts(r.expert, r.count, 2, given, got));
    place(r.expert, pool + pool_bytes - 4096, bits), assert(!gpu_batch_experts(r.expert, r.count, 2, given, got));  // past the region
    r.expert[0] = good, r.expert[0].gate += 2, assert(!gpu_batch_experts(r.expert, r.count, 2, given, got));
    assert(!gpu_batch_bind(pool, 0) && !gpu_batch_bind((void *)vm_page_size, vm_page_size));
    assert(gpu_batch_bind(NULL, 0) && !gpu_batch_experts(r.expert, r.count, 2, given, got));
    assert(got[0] == 42 && gpu_hybrid_take_metrics().rejected[M_EXPERT] >= 7);

    struct metal_pass pass = {0};
    id<MTLComputeCommandEncoder> e = metal_pass_begin(&pass, queue);
    const struct metal_loop_view s = state(0), o = state(1), w = pool_view(pool);
    const struct metal_batch_args ok = {8, 64, 2, {0, 1}}, rows = {4, 64, 1, {0}}, cols = {8, 96, 1, {0}}, many = {8, 64, 9, {0}},
                                  far = {8, 64, 1, {1u << 30}}, last = {8, 64, 1, {UINT_MAX}};
    const struct metal_loop_view odd = {rows_buffer, 8};
    assert(metal_batch_affine(e, &kernels, 4, w, s, s, o, &ok) && !metal_batch_affine(e, &kernels, 5, w, s, s, o, &ok));
    assert(!metal_batch_affine(e, &kernels, 4, w, s, s, o, &rows) && !metal_batch_affine(e, &kernels, 4, w, s, s, o, &cols));
    assert(!metal_batch_affine(e, &kernels, 4, w, s, s, o, &many) && !metal_batch_affine(e, &kernels, 4, w, s, s, o, &far));
    assert(!metal_batch_affine(e, &kernels, 4, w, s, s, o, &last) && !metal_batch_affine(e, &kernels, 4, w, odd, s, o, &ok));
    assert(!metal_batch_bf16(e, &kernels, w, s, o, &many) && !metal_batch_bf16(e, &kernels, w, s, o, &far));
    struct metal_batch_ffn ffn = {W, F, 2, w, w, w, s, s, work()};
    assert(!metal_batch_ffn(e, &kernels, &ffn));  // output over the input
    ffn.output = o, ffn.scratch = o, assert(!metal_batch_ffn(e, &kernels, &ffn));
    ffn.scratch = work(), ffn.width = 100, assert(!metal_batch_ffn(e, &kernels, &ffn));
    metal_pass_cancel(&pass);
    printf("invalid shapes, ranges, widths, overlaps and unbound weights leave the visit to the CPU\n");
}

static int by_value(const void *a, const void *b)
{
    const double x0 = *(const double *)a, x1 = *(const double *)b;
    return (x0 > x1) - (x0 < x1);
}
static double median(double *v) { qsort(v, REPEATS, sizeof(*v), by_value); return v[REPEATS / 2]; }

struct timing { double gpu, wall; };  // microseconds
static struct timing timed(void (^encode)(id<MTLComputeCommandEncoder>, unsigned layer), unsigned layers, unsigned per_command)
{
    struct timing sum = {0};
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (unsigned l = 0; l < layers; l += per_command) {
        struct metal_pass pass = {0};
        id<MTLComputeCommandEncoder> e = metal_pass_begin(&pass, queue);
        for (unsigned i = l; i < l + per_command; ++i) encode(e, i);
        metal_pass_submit(&pass);
        [pass.command waitUntilCompleted];
        assert(pass.command.status == MTLCommandBufferStatusCompleted);
        sum.gpu += (pass.command.GPUEndTime - pass.command.GPUStartTime) * 1e6;
    }
    sum.wall = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e3;
    return sum;
}

static const unsigned batches[] = {1, 2, 3, 4, 8};
static size_t cursor;  // walks the pool, so weights come from DRAM
static const unsigned char *take(size_t bytes)
{
    if (cursor + bytes > pool_bytes) cursor = 0;
    const unsigned char *p = pool + cursor;
    cursor += bytes;
    return p;
}

// docs/measurements/qwen4-verify-batch-m4.md: 44,470 distinct experts in 64,000 routes at 2.94 rows per visit.
static const double fresh_share = 0.533;

// kind 0: every expert serves all T rows. 1: T rows with 8 routes each and the measured share of new experts per row.
// 2: BF16 gate, up and down. 3 and 4: independent projections only, of this path and of the shipped int8 kernels.
static void bench(const char *name, unsigned bits, unsigned kind)
{
    const unsigned *widths = (const unsigned[]){bits, bits, bits};
    const size_t bytes = kind == 2 ? (size_t)3 * W * F * 2 : expert_bytes(widths);
    static double gpu[5][REPEATS], wall[5][REPEATS];
    double units[5];
    const id<MTLComputePipelineState> single = expert_project, pair = expert_project_pair;
    for (unsigned n = 0; n < REPEATS; ++n)
        for (unsigned i = 0; i < 5; ++i) @autoreleasepool {
            const unsigned T = batches[i];
            static struct routes r;
            route(&r, T, kind == 1 ? fresh_share : 0);
            const unsigned count = kind == 2 ? 1 : r.count;
            for (unsigned e = 0; kind != 1 && e < r.count; ++e) {
                r.expert[e].tokens = T;
                for (unsigned t = 0; t < T; ++t) r.token[e][t] = t, r.weight[e][t] = 0.1f;
            }
            units[i] = count;
            load_rows();
            const struct timing t = timed(^(id<MTLComputeCommandEncoder> e, unsigned layer) {
                if (kind == 2) {
                    const uint16_t *w[3];
                    for (unsigned j = 0; j < 3; ++j) w[j] = (const uint16_t *)(const void *)take(bytes / 3);
                    assert(encode_ffn(e, w, F, T, layer % 2));
                    return;
                }
                for (unsigned j = 0; j < count; ++j) place(r.expert + j, take(bytes), widths);
                if (kind < 2) {
                    assert(encode_experts(e, &r, T, layer % 2));
                    return;
                }
                const struct metal_loop_view scratch = work();
                if (kind == 3) {
                    const struct metal_batch_args in = {F, W, T, {0, 1, 2, 3, 4, 5, 6, 7}}, out = {W, F, T, {0, 1, 2, 3, 4, 5, 6, 7}};
                    for (unsigned j = 0; j < count; ++j) {
                        const struct gpu_batch_expert *x0 = r.expert + j;
                        assert(metal_batch_affine(e, &kernels, bits, pool_view(x0->gate), state(0), state(0), scratch, &in)
                               && metal_batch_affine(e, &kernels, bits, pool_view(x0->up), state(0), state(0), scratch, &in)
                               && metal_batch_affine(e, &kernels, bits, pool_view(x0->down), state(0), state(0), scratch, &out));
                    }
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    return;
                }
                id<MTLComputePipelineState> project = T > 1 ? pair : single;
                [e setComputePipelineState:project];
                [e setBuffer:rows_buffer offset:0 atIndex:1];
                [e setBuffer:rows_buffer offset:0 atIndex:2];
                [e setBuffer:rows_buffer offset:0 atIndex:3];
                for (unsigned j = 0; j < 3 * count; ++j) {
                    const struct gpu_batch_expert *x0 = r.expert + j / 3;
                    const struct metal_expert_args a = {j % 3 < 2 ? F : W, j % 3 < 2 ? W : F, T, bits, 0, 1};
                    const struct metal_loop_view w = pool_view(j % 3 == 0 ? x0->gate : j % 3 == 1 ? x0->up : x0->down);
                    [e setBuffer:w.buffer offset:w.offset atIndex:0];
                    [e setBuffer:work_buffer offset:0 atIndex:4];
                    [e setBytes:&a length:sizeof(a) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((a.rows + 31) / 32, T > 1 ? (T + 1) / 2 : 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }, LAYERS, LAYERS);
            gpu[i][n] = t.gpu / LAYERS, wall[i][n] = t.wall / LAYERS;
        }
    static const char *const kinds[] = {"all rows", "routed", "BF16 FFN", "projections", "shipped projections"};
    double base = 0;
    for (unsigned i = 0; i < 5; ++i) {
        const double us = median(gpu[i]), w = median(wall[i]), rate = units[i] * (double)bytes / us / 1e3;
        if (!i) base = us;
        printf("| %s %u/%u | %s | %s%u | %u | %.0f | %.1f | %.2f | %.2f | %.1f | %.1f | %.1f |\n", name, W, F, kinds[kind],
               kind == 2 ? "BF" : "Q", kind == 2 ? 16 : bits, batches[i], units[i], us, us / base, us / base / batches[i], rate,
               kind == 1 ? rate * batches[i] * ROUTES / units[i] : rate * batches[i], w);
    }
    fflush(stdout);
}

// The same routed layers in one command and with a wait after each, as routing on the CPU needs.
static void bench_commands(void)
{
    static const unsigned widths[3] = {3, 3, 3};
    static double one[REPEATS], split[REPEATS];
    printf("\n| rows | one command, wall µs per layer | a command per layer | added per layer |\n|---:|---:|---:|---:|\n");
    for (unsigned i = 0; i < 5; ++i) {
        for (unsigned n = 0; n < REPEATS; ++n) @autoreleasepool {
            static struct routes r;
            route(&r, batches[i], fresh_share);
            load_rows();
            void (^encode)(id<MTLComputeCommandEncoder>, unsigned) = ^(id<MTLComputeCommandEncoder> e, unsigned layer) {
                for (unsigned j = 0; j < r.count; ++j) place(r.expert + j, take(expert_bytes(widths)), widths);
                assert(encode_experts(e, &r, batches[i], layer % 2));
            };
            one[n] = timed(encode, LAYERS, LAYERS).wall / LAYERS, split[n] = timed(encode, LAYERS, 1).wall / LAYERS;
        }
        const double a = median(one), b = median(split);
        printf("| %u | %.1f | %.1f | %.1f |\n", batches[i], a, b, b - a);
    }
}

int main(int argc, char **argv)
{
    const bool benchmark = argc > 1 && !strcmp(argv[1], "bench");
    @autoreleasepool {
        pool_bytes = benchmark ? (size_t)512 << 20 : (size_t)64 << 20;
        pool = mmap(NULL, pool_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(pool != MAP_FAILED);
        printf("| width/hidden | bits | SwiGLU | max abs error | relative |\n|---|---|---|---:|---:|\n");
        parity(128, 192), parity(192, 128), parity(2048, 512), parity(2304, 1152);

        id<MTLLibrary> library = open_library();
        assert(metal_batch_open(&kernels, ^(NSString *name) { return pipeline(library, name); }));
        assert(!metal_batch_open(&(struct metal_batch_kernels){0}, ^(NSString *name) { (void)name; return (id<MTLComputePipelineState>)nil; }));
        expert_project = pipeline(library, @"affine_expert_project"), expert_project_pair = pipeline(library, @"affine_expert_project_pair");
        pool_buffer = batch_region[0].buffer;
        rows_buffer = [device newBufferWithLength:2 * sizeof(given) + sizeof(signs) options:MTLResourceStorageModeShared];
        work_buffer = [device newBufferWithLength:metal_batch_experts_scratch(2304, 1152, BLOCK, BLOCK * ROUTES) options:MTLResourceStorageModePrivate];
        assert(rows_buffer && work_buffer);
        chain(2048, 512), chain(2304, 1152), projections(), rejects();
        if (!benchmark) return 0;

        printf("\nTimes are medians of %d interleaved commands of %d layers. Weight GB/s counts bytes read, served GB/s bytes times the rows using them.\n"
               "| shape | case | format | rows | experts | GPU µs per layer | time(T)/time(1) | per row | weight GB/s | served GB/s | wall µs |\n"
               "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n", REPEATS, LAYERS);
        for (unsigned s = 0; s < 2; ++s) {
            const char *name = s ? "Inkling" : "Qwen4";
            s ? shape(2304, 1152) : shape(2048, 512);
            for (unsigned bits = 4; bits >= 2; --bits) {
                const unsigned widths[3] = {bits, bits, bits};
                for (size_t at = 0, b = expert_bytes(widths); at + b <= pool_bytes; at += b) fill_expert(pool + at, widths);
                for (unsigned kind = 0; kind < 5; ++kind)
                    if (kind != 2) bench(name, bits, kind);
            }
            for (size_t at = 0, b = (size_t)W * F * 2; at + b <= pool_bytes; at += b) fill_bf16((uint16_t *)(void *)(pool + at), F, W);
            bench(name, 16, 2);
        }
        shape(2048, 512);
        static const unsigned widths[3] = {3, 3, 3};
        for (size_t at = 0, b = expert_bytes(widths); at + b <= pool_bytes; at += b) fill_expert(pool + at, widths);
        bench_commands();
    }
}
