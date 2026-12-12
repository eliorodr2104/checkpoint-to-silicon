// Hyper forward from a small embedding fixture through two residual mixers to the all-row and final-row readouts.
#define MODEL_HYPER_STREAMS 4
#define MODEL_HYPER_RANK_MAX 16
#define MODEL_HYPER_BUFFERS 8
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include "../src/reference/tech_hyper.h"
#include <assert.h>

enum { S = MODEL_HYPER_STREAMS, W = MODEL_WIDTH, N = S * W, R = MODEL_HYPER_RANK_MAX, L = 8, T = 40 };  // T: past a 32-token SME tile
struct read_weights {
    float norm[N];
    uint16_t down[R * N], up[N * R], inject[S * N];
};
static struct {
    struct read_weights read[3];
    uint16_t head[L * W];
} payload __attribute__((used, section("__MODEL,__weights"))) = {.read = {{.norm = {1}}}};
static float reference_head[L * W];

static float fixture(unsigned i, unsigned salt)
{
    uint32_t bits = (i + 1) * 2654435761u ^ (salt + 4) * 1664525u;
    return ((int)(bits >> 25) - 64) * .0078125f;
}

static void matrix(uint16_t *dst, float *reference, unsigned size, unsigned seed)
{
    for (unsigned i = 0; i < size; ++i) {
        float value = fixture(i, seed) * (i % 5 ? .125f : .25f);
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        dst[i] = (uint16_t)(bits >> 16);
        reference[i] = bf16_float(dst[i]);
    }
}

static size_t offset(const void *p) { return (uintptr_t)p - (uintptr_t)weight_start; }

static void mixer(const row_t *x, unsigned tokens, row_t *y, unsigned layer)
{
    for (unsigned t = 0; t < tokens; ++t)
        for (unsigned c = 0; c < W; ++c)
            y[t][c] = x[t][(c + 1 + layer) % W] * .625f - x[t][c] * .25f;
}

static float gap(const float *got, const float *expected, size_t count)
{
    float difference = 0, magnitude = 0;
    for (size_t j = 0; j < count; ++j) {
        assert(isfinite(got[j]) && isfinite(expected[j]));
        difference = fmaxf(difference, fabsf(got[j] - expected[j]));
        magnitude = fmaxf(magnitude, fabsf(expected[j]));
    }
    assert(magnitude > .0001f && difference <= magnitude * .0001f);
    return difference / magnitude;
}

static void idle(const struct phase *phase, unsigned unit) { (void)phase, (void)unit; }

static float *forward(const struct hyper_p *p, const struct hyper_w *w, const row_t *embedded, unsigned tokens)
{
    struct carry s = {.hyper = hyper_begin(embedded, tokens)};
    for (unsigned k = 0; k < 2; ++k) {
        float *scratch = hyper_rows_storage(2, 1, tokens);
        row_t *b[MODEL_HYPER_BUFFERS] = {[1] = (row_t *)scratch, [3] = (row_t *)scratch + tokens};
        float *inject[MODEL_HYPER_BUFFERS] = {[4] = scratch + tokens * 2 * W};
        hyper_read_rows(p + k, w + k, s.hyper, 0, tokens, b[1], inject[4]);
        mixer(b[1], tokens, b[3], k);
        hyper_write(p + k, s.hyper, b[3][0], inject[4], tokens);
    }
    return s.hyper;
}

static void logits(const struct hyper_p *p, const struct hyper_w *w, const float *carry, unsigned first, unsigned tokens, float *out)
{
    row_t *merged = (row_t *)hyper_rows_storage(1, 0, tokens);
    hyper_read_rows(p, w, carry, first, tokens, merged, NULL);
    const struct bf16_job readout = {payload.head, merged[0], out, L};
    bf16_neon(1, &readout, W, tokens);
}

int main(void)
{
    static float down[3][R * N], up[3][N * R], injection[2][S * N];
    struct hyper_w w[3];
    struct hyper_p p[3];
    struct hyper_shape shape[3];
    struct hyper_weights reference[3];
    for (unsigned k = 0; k < 3; ++k) {
        const unsigned rank = k == 1 ? R : R / 2;
        struct read_weights *r = payload.read + k;
        for (unsigned j = 0; j < N; ++j) r->norm[j] = 1 + fixture(j, k);
        matrix(r->down, down[k], rank * N, k + 1), matrix(r->up, up[k], N * rank, k + 2);
        if (k < 2) matrix(r->inject, injection[k], S * N, k + 3);
        w[k] = (struct hyper_w){offset(r->norm), offset(r->down), offset(r->up), k < 2 ? offset(r->inject) : SIZE_MAX};
        p[k] = (struct hyper_p){S, W, rank, 1e-6f};
        shape[k] = (struct hyper_shape){S, W, rank, 1e-6f};
        reference[k] = (struct hyper_weights){r->norm, down[k], up[k], k < 2 ? injection[k] : NULL};
    }
    matrix(payload.head, reference_head, L * W, 8);
    row_t embedded[T], x[T], y[T];
    float carry_ref[T * N], inject_ref[T * S], got[T][L], expected[T][L], last[L], replay[T][L];
    for (unsigned t = 0; t < T; ++t)
        for (unsigned j = 0; j < W; ++j) embedded[t][j] = fixture(t * W + j, t % 3 + 4);
    memory.bounded = true;
    memory.total = 8 * (1u << 20);
    reference_hyper_expand(shape, embedded[0], T, carry_ref);
    for (unsigned k = 0; k < 2; ++k) {
        reference_hyper_read(shape + k, reference + k, carry_ref, T, x[0], inject_ref);
        mixer(x, T, y, k);
        reference_hyper_write(shape + k, carry_ref, y[0], inject_ref, T);
    }
    reference_hyper_read(shape + 2, reference + 2, carry_ref, T, x[0], NULL);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned h = 0; h < L; ++h) {
            double acc = 0;
            for (unsigned j = 0; j < W; ++j) acc += x[t][j] * reference_head[h * W + j];
            expected[t][h] = (float)acc;
        }
    // MODEL_SME_HYPER is on by default. Pass 0: no SME (use_sme false) with the flag on, so NEON products, the bytes of the flag
    // off. Pass 1 (on a build with SME): the passes of 32 tokens and more use SME outer products, which sum in another order:
    // the logits stay within the same tolerance of the reference.
    for (unsigned pass = 0; pass < 2; ++pass) {
#if SME_PREFILL
        use_sme = pass, sme_hyper = true;
#else
        if (pass) break;
#endif
        float *carry = forward(p, w, embedded, T);
        logits(p + 2, w + 2, carry, 0, T, got[0]);
        logits(p + 2, w + 2, carry, T - 1, 1, last);
        if (!pass) assert(!memcmp(last, got[T - 1], sizeof(last)));  // one token and a pass of T: the same NEON sums
#if SME_PREFILL
        if (!pass) {  // the flag on without SME is the flag off
            static float off[T][L];
            sme_hyper = false;
            carry = forward(p, w, embedded, T);
            logits(p + 2, w + 2, carry, 0, T, off[0]);
            sme_hyper = true;
            assert(!memcmp(got, off, sizeof(off)));
        }
#endif
        const float relative = gap(got[0], expected[0], T * L);
        // The carry is block-local and is rebuilt on replay. A shorter pass can run after a full one.
        scratch_release_all();
        assert(!memory.scratch);
        carry = forward(p, w, embedded, 3);
        logits(p + 2, w + 2, carry, 0, 3, replay[0]);
        carry = forward(p, w, embedded + 3, T - 3);
        logits(p + 2, w + 2, carry, 0, T - 3, replay[3]);
        const float replay_error = gap(replay[0], expected[0], T * L);
        printf("test_hyper_native %s: relative logit error %.2g full, %.2g replay%s\n", pass ? "SME" : "NEON", relative,
               replay_error, pass ? "" : "; final row byte-identical");
    }
    // The elementwise passes in the pool (MODEL_ELEMENTWISE, default) leave the carry and the logits bit for bit those of
    // main alone, on the NEON products and, where there is SME, the SME ones.
    static float pooled_carry[T * N], serial_carry[T * N], pooled_logits[T][L], serial_logits[T][L];
    tasks(idle, 1);  // starts the pool
    for (unsigned pass = 0; pass < 2; ++pass) {
#if SME_PREFILL
        use_sme = pass, sme_hyper = true;
#else
        if (pass) break;
#endif
        const uint64_t phases_before = atomic_load(&ticket) >> 32;
        elementwise_pool = true;
        float *carry = forward(p, w, embedded, T);
        memcpy(pooled_carry, carry, sizeof(pooled_carry));
        logits(p + 2, w + 2, carry, 0, T, pooled_logits[0]);
        const uint64_t pooled_phases = (atomic_load(&ticket) >> 32) - phases_before;
        elementwise_pool = false;
        carry = forward(p, w, embedded, T);
        memcpy(serial_carry, carry, sizeof(serial_carry));
        logits(p + 2, w + 2, carry, 0, T, serial_logits[0]);
        const uint64_t serial_phases = (atomic_load(&ticket) >> 32) - phases_before - pooled_phases;
        elementwise_pool = true;
        assert(!memcmp(pooled_carry, serial_carry, sizeof(serial_carry)));
        assert(!memcmp(pooled_logits, serial_logits, sizeof(serial_logits)));
        assert(!workers || pooled_phases > serial_phases);  // the passes did run in the pool
        printf("test_hyper_native %s: pooled elementwise passes byte-identical (%llu pool phases, %llu on main alone)\n",
               pass ? "SME" : "NEON", (unsigned long long)pooled_phases, (unsigned long long)serial_phases);
    }
    // MODEL_HYPER_FUSE: one-token reads (decode) with the up product, sigmoid and stream sum in one pool phase are the bytes of the
    // up product into a tensor and the serial pass, injection and the readout included; the fused reads do run as pool phases.
    {
        static float fused_carry[N], plain_carry[N], fused_logits[L], plain_logits[L];
        use_sme = false;
#if SME_PREFILL
        use_sme = sme_hyper = true;  // the defaults on a machine with SME: one-token reads (under sme_tokens) still fuse
#endif
        for (unsigned token = 0; token < T; token += 13) {
            const uint64_t phases_before = atomic_load(&ticket) >> 32;
            hyper_fuse = false;
            float *carry = forward(p, w, embedded + token, 1);
            memcpy(plain_carry, carry, sizeof(plain_carry));
            logits(p + 2, w + 2, carry, 0, 1, plain_logits);
            const uint64_t plain_phases = (atomic_load(&ticket) >> 32) - phases_before;
            hyper_fuse = true, hyper_fuse_elements = 0;
            carry = forward(p, w, embedded + token, 1);
            memcpy(fused_carry, carry, sizeof(fused_carry));
            logits(p + 2, w + 2, carry, 0, 1, fused_logits);
            const uint64_t fused_phases = (atomic_load(&ticket) >> 32) - phases_before - plain_phases;
            hyper_fuse_elements = BF16_MAIN;
            assert(!memcmp(plain_carry, fused_carry, sizeof(fused_carry)) && !memcmp(plain_logits, fused_logits, sizeof(fused_logits)));
            assert(!workers || fused_phases == 3);  // the up product of the three reads, each now with its sigmoid and sum
        }
        hyper_fuse = true;
        printf("test_hyper_native: one-token reads fused with the stream mix are byte-identical to the serial pass\n");
    }
    return 0;
}
