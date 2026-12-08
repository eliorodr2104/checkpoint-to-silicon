#include <arm_neon.h>
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MODEL_WIDTH 2304
#define MODEL_LAYERS 24
#define MODEL_CONV_RING_SLOTS 32
#define BLOCK 2
#define DETAIL_CONV 1
#define DETAIL_RESIDUAL 2
#define MODEL_GPU_HYBRID_CONV 0
#define MODEL_GPU_HYBRID_RESIDUAL 0
#define MODEL_HYPER_STREAMS 0
#define check(condition, ...) assert(condition)

struct phase { int unused; };
static struct {
    bool add;
    size_t norm;
    float (*x)[MODEL_WIDTH], (*residual)[MODEL_WIDTH], (*normalized)[MODEL_WIDTH];
} step;

static void per_token(void (*task)(const struct phase *, unsigned), unsigned n)
{
    for (unsigned t = 0; t < n; ++t) task(NULL, t);
}

static uint64_t detail_start(void) { return 0; }
static void detail_end(int event, uint64_t mark) { (void)event; (void)mark; }
static const float *vector_f32(size_t offset) { return (const float *)offset; }
static void memory_charge(size_t bytes) { (void)bytes; }

// These unused dependencies let the fixture include the actual operators.
static void norm_half(const float *x, size_t offset, float *out)
{
    (void)x; (void)offset; (void)out;
    abort();
}
static float dot_f32(const float *x, const float *y, unsigned width)
{
    (void)x; (void)y; (void)width;
    abort();
}
static void rms_row(const float *x, unsigned width, float eps, const float *weight, float *out)
{
    (void)x; (void)width; (void)eps; (void)weight; (void)out;
    abort();
}

#include "tech/conv.c"
#include "tech/residual.c"

static bool overlap(const void *p, size_t n, const void *q, size_t m)
{
    const uintptr_t a = (uintptr_t)p, b = (uintptr_t)q;
    return a <= b ? b - a < n : a - b < m;
}

static bool eligible(const float *x, const float *base, const float *out, const float *ring,
                     const float *weights, unsigned channels, unsigned taps, unsigned tokens, bool partial)
{
    const size_t row = sizeof(row_t), history = CONV_RING * row;
    return channels == MODEL_WIDTH && MODEL_WIDTH % 4 == 0 && taps == 4 && tokens == 1 && !partial &&
           x && base && out && ring && weights &&
           !overlap(ring, history, x, row) && !overlap(ring, history, base, row) &&
           !overlap(ring, history, out, row) && !overlap(ring, history, weights, 4 * row) &&
           !overlap(out, row, x, row) && !overlap(out, row, weights, 4 * row) &&
           (out == base || !overlap(out, row, base, row));
}

static bool conv_write(const float *x, const float *base, float *out, float *ring, const float *weights,
                       unsigned channels, unsigned taps, unsigned tokens, bool partial, unsigned position)
{
    if (!eligible(x, base, out, ring, weights, channels, taps, tokens, partial)) return false;

    const unsigned first = position < 4 ? 3 - position : 0;
    const float *rows[4];
    for (unsigned j = first; j < 4; ++j) rows[j] = conv_input(x, ring, MODEL_WIDTH, position, 0, 3 - j);
    float *slot = ring + (size_t)(position % CONV_RING) * MODEL_WIDTH;
    const float32x4_t divisor = vdupq_n_f32(sqrtf(5.0f));
    for (unsigned c = 0; c < MODEL_WIDTH; c += 4) {
        const float32x4x4_t w = vld4q_f32(weights + 4 * c);
        float32x4_t sum = vdupq_n_f32(0);
        for (unsigned j = first; j < 4; ++j)
            sum = vaddq_f32(sum, vmulq_f32(w.val[j], vld1q_f32(rows[j] + c)));
        const float32x4_t current = vld1q_f32(x + c);
        const float32x4_t convolved = vdivq_f32(vaddq_f32(sum, current), divisor);
        const float32x4_t residual = vld1q_f32(base + c);
        vst1q_f32(slot + c, current);
        vst1q_f32(out + c, vaddq_f32(convolved, residual));
    }
    return true;
}

struct state {
    float ring[CONV_RING * MODEL_WIDTH];
    row_t output, scratch;
    struct carry carry;
};

struct input {
    row_t x[4], base;
    float weights[4 * MODEL_WIDTH];
};

static __attribute__((noinline)) void baseline(struct state *state, const struct input *input, unsigned position, bool aliased)
{
    row_t *base = aliased ? &state->output : (row_t *)&input->base;
    row_t *x = (row_t *)&input->x[position % 4];
    conv_rows(x, state->ring, (size_t)input->weights, 4, 1, position, &state->scratch);
    row_t *buffers[] = {&state->output, &state->scratch, base};
    residual_write(&state->carry, buffers, 1, 2, 0, false, position % 6 == 0, 1);
}

static __attribute__((noinline)) void fused(struct state *state, const struct input *input, unsigned position, bool aliased)
{
    const float *base = aliased ? state->output : input->base;
    assert(conv_write(input->x[position % 4], base, state->output, state->ring, input->weights,
                      MODEL_WIDTH, 4, 1, false, position));
}

static uint32_t random_state = 0xaa12729f;
static float sample(void)
{
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    const unsigned tag = random_state % 16;
    if (tag == 0) return 0.0f;
    if (tag == 1) return -0.0f;
    if (tag == 2) return -0x1p-145f;
    return (float)((int32_t)(random_state % 131071) - 65535) * 0x1p-17f;
}

static void fill(struct input *input, struct state *state)
{
    for (unsigned c = 0; c < MODEL_WIDTH; ++c) {
        for (unsigned j = 0; j < 4; ++j) {
            input->x[j][c] = sample();
            input->weights[j * MODEL_WIDTH + c] = sample();
        }
        input->base[c] = sample();
        state->output[c] = input->base[c];
        for (unsigned j = 0; j < CONV_RING; ++j) state->ring[j * MODEL_WIDTH + c] = sample();
    }
}

static void parity(void)
{
    struct input input, saved;
    struct state a = {0}, b;
    fill(&input, &a);
    saved = input;
    for (unsigned aliases = 0; aliases <= 1; ++aliases) {
        b = a;
        for (unsigned position = 0; position < 2 * CONV_RING + 13; ++position) {
            baseline(&a, &input, position, aliases);
            fused(&b, &input, position, aliases);
            assert(memcmp(a.output, b.output, sizeof a.output) == 0);
            assert(memcmp(a.ring, b.ring, sizeof a.ring) == 0);
            assert(memcmp(a.ring + (position % CONV_RING) * MODEL_WIDTH, input.x[position % 4], sizeof(row_t)) == 0);
            assert(memcmp(&a.carry, &b.carry, sizeof(a.carry)) == 0);
        }
    }
    assert(memcmp(&input, &saved, sizeof(input)) == 0);
    const struct state before = b;
    const float *x = input.x[0], *weights = input.weights, *base = input.base;
    float *out = b.output, *ring = b.ring;
    assert(!conv_write(x, base, out, ring, weights, MODEL_WIDTH, 4, 2, false, 0));
    assert(!conv_write(x, base, out, ring, weights, MODEL_WIDTH, 3, 1, false, 0));
    assert(!conv_write(x, base, out, ring, weights, MODEL_WIDTH - 1, 4, 1, false, 0));
    assert(!conv_write(x, base, out, ring, weights, 0, 4, 1, false, 0));
    assert(!conv_write(x, base, out, ring, weights, MODEL_WIDTH, 4, 1, true, 0));
    assert(!conv_write(x, base, input.x[0], ring, weights, MODEL_WIDTH, 4, 1, false, 0));
    assert(!conv_write(x, b.output + 1, out, ring, weights, MODEL_WIDTH, 4, 1, false, 0));
    assert(!conv_write(x, base, b.ring + MODEL_WIDTH, ring, weights, MODEL_WIDTH, 4, 1, false, 0));
    assert(!conv_write(x, base, input.weights, ring, weights, MODEL_WIDTH, 4, 1, false, 0));
    assert(memcmp(&before, &b, sizeof(b)) == 0);
    assert(memcmp(&input, &saved, sizeof(input)) == 0);
    printf("{\"parity\":true,\"positions_per_alias\":%u,\"alias_modes\":2,\"guard_rejections\":9}\n", 2 * CONV_RING + 13);
}

static uint64_t checksum(uint64_t hash, const void *data, size_t size)
{
    const unsigned char *p = data;
    for (size_t i = 0; i < size; ++i) hash = (hash ^ p[i]) * UINT64_C(1099511628211);
    return hash;
}

typedef void (*arm)(struct state *, const struct input *, unsigned, bool);

static void timed(void)
{
    struct input input;
    struct state seed = {0}, state;
    fill(&input, &seed);
    enum { WARMUP = 64, CALLS = 8192 };
    const arm arms[] = {baseline, fused, fused, baseline, fused, baseline, baseline, fused};
    uint64_t pin = 0;
    for (unsigned run = 0; run < sizeof(arms)/sizeof(*arms); ++run) {
        state = seed;
        for (unsigned pos = 0; pos < WARMUP; ++pos) arms[run](&state, &input, pos, false);
        const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        for (unsigned pos = WARMUP; pos < WARMUP + CALLS; ++pos) arms[run](&state, &input, pos, false);
        const uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const uint64_t content = checksum(checksum(0, state.output, sizeof(state.output)), state.ring, sizeof(state.ring));
        if (run == 0) pin = content;
        assert(content == pin);
        printf("{\"arm\":\"%s\",\"calls\":%d,\"warmup\":%d,\"wall_ns\":%llu,\"checksum\":\"%016llx\"}\n",
               arms[run] == baseline ? "baseline" : "fused", CALLS, WARMUP,
               (unsigned long long)(end - start), (unsigned long long)content);
    }
}

int main(int argc, char **argv)
{
    assert(argc == 1 || (argc == 2 && strcmp(argv[1], "--timed") == 0));
    parity();
    if (argc == 2) timed();
    return 0;
}
