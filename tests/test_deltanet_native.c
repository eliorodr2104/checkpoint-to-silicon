// Exercise the generated DeltaNet wrapper on a shape with grouped heads, convolution history and two WY chunks.
#define MODEL_DELTANET_STATES 2
#define MODEL_DELTANET_MAX_DK 32
#define MODEL_DELTANET_MAX_DV 32
#define MODEL_DELTANET_ROW_FLOATS (2 * (448 + 384 + 12))
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include "../src/reference/tech_deltanet.h"
#include <assert.h>
#include <sys/wait.h>

enum { H = 12, D = 32, V = H * D, C = 2 * D + V, TAPS = 4, TOKENS = 69 };
struct payload {
    uint16_t qkv[C * MODEL_WIDTH], z[V * MODEL_WIDTH], a[H * MODEL_WIDTH], b[H * MODEL_WIDTH], out[MODEL_WIDTH * V];
    float conv[TAPS][C], a_log[H], dt_bias[H], norm[D];
};
static struct payload operands __attribute__((used, section("__MODEL,__weights"))) = {.norm = {1}};

static float fixture(unsigned i, unsigned salt)
{
    uint32_t bits = (i + 1) * 2654435761u ^ (salt + 1) * 1664525u;
    return ((int)(bits >> 25) - 64) * .0078125f;
}

static void matrix(uint16_t *dst, float *reference, unsigned rows, unsigned columns, unsigned seed)
{
    for (unsigned i = 0; i < rows * columns; ++i) {
        const float value = fixture(i, seed) * (i % 7 ? .125f : .25f);
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        dst[i] = (uint16_t)(bits >> 16);
        reference[i] = bf16_float(dst[i]);
    }
}

static float relative_error(const float *got, const float *expected, size_t count)
{
    float gap = 0, maximum = 0;
    for (size_t j = 0; j < count; ++j) {
        assert(isfinite(got[j]) && isfinite(expected[j]));
        gap = fmaxf(gap, fabsf(got[j] - expected[j]));
        maximum = fmaxf(maximum, fabsf(expected[j]));
    }
    assert(maximum > .0001f && gap <= maximum * .0002f);
    return gap / maximum;
}

static void idle(const struct phase *phase, unsigned unit) { (void)phase, (void)unit; }

int main(void)
{
    memory.bounded = true;
    memory.total = 8 * (1u << 20);
    static float qkv[C * MODEL_WIDTH], z[V * MODEL_WIDTH], a[H * MODEL_WIDTH], b[H * MODEL_WIDTH], out[MODEL_WIDTH * V];
    matrix(operands.qkv, qkv, C, MODEL_WIDTH, 0), matrix(operands.z, z, V, MODEL_WIDTH, 1);
    matrix(operands.a, a, H, MODEL_WIDTH, 2), matrix(operands.b, b, H, MODEL_WIDTH, 3);
    matrix(operands.out, out, MODEL_WIDTH, V, 4);
    float conv[C * TAPS];
    for (unsigned t = 0; t < TAPS; ++t)
        for (unsigned c = 0; c < C; ++c) {
            const float coefficient = fixture(c, t + 5) * .375f + (t == TAPS - 1 ? 1 : 0);
            operands.conv[t][c] = conv[c * TAPS + t] = coefficient;
        }
    for (unsigned h = 0; h < H; ++h) operands.a_log[h] = -.7f + .3f * h, operands.dt_bias[h] = -.3f - .4f * h;
    for (unsigned j = 0; j < D; ++j) operands.norm[j] = 1 + fixture(j, 9);
    const struct deltanet_shape shape = {MODEL_WIDTH, 1, H, D, D, TAPS, 1e-6f, true, 1, false, false};
    const struct deltanet_weights reference = {qkv, z, b, a, conv, operands.a_log, operands.dt_bias, operands.norm, out};
    const struct deltanet_p config = {1, H, D, D, TAPS, TAPS - 1, shape.eps, shape.sigmoid_gate, 1, false, false, false};
#define OFF(name) ((uintptr_t)operands.name - (uintptr_t)weight_start)
    const struct delta_w w = {{OFF(qkv), 0, false}, {OFF(z), 0, false}, {OFF(a), 0, false}, {OFF(b), 0, false}, {OFF(out), 0, false},
                              OFF(conv), OFF(a_log), OFF(dt_bias), OFF(norm), {0, 0, false}, {0, 0, false}, {0, 0, false}};
#undef OFF
    row_t input[TOKENS], y[TOKENS], stepwise[TOKENS], expected[TOKENS], suffix[TOKENS];
    for (unsigned t = 0; t < TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j)
            input[t][j] = fixture(t * MODEL_WIDTH + j, t % 7 + 11);
    reference_deltanet(&shape, &reference, input[0], TOKENS, NULL, NULL, expected[0]);
    tasks(idle, 1);  // starts the pool, so the elementwise passes and the scan's unit per head run in it
    delta_block(&config, &w, 0, input, TOKENS, 0, y, 0);
    const float chunk_gap = relative_error(y[0], expected[0], TOKENS * MODEL_WIDTH);
    const size_t state_bytes = (H * D * D + C * (TAPS - 1)) * sizeof(float);
    {  // the pool's split of the passes and of the scan's units gives the same bytes on every run, output and state
        static row_t again[TOKENS];
        void *pooled_state = malloc(state_bytes);
        memcpy(pooled_state, delta_state[0].storage, state_bytes);
        delta_block(&config, &w, 0, input, TOKENS, 0, again, 0);
        assert(!memcmp(again, y, sizeof(again)) && !memcmp(pooled_state, delta_state[0].storage, state_bytes));
        free(pooled_state);
    }
    for (unsigned t = 0; t < TOKENS; ++t)  // one token at a time: the passes stay on main, one scan unit per head
        delta_block(&config, &w, 1, input + t, 1, t, stepwise + t, 0);
    void *stepwise_state = malloc(state_bytes);
    memcpy(stepwise_state, delta_state[1].storage, state_bytes);
    const float step_gap = relative_error(stepwise[0], expected[0], TOKENS * MODEL_WIDTH);

    delta_direct_tokens = TOKENS;
    delta_block(&config, &w, 0, input, TOKENS, 0, suffix, 0);
    assert(!memcmp(suffix, stepwise, sizeof(suffix)));
    assert(delta_scan.direct && delta_scan.shards == (workers ? H : 1));  // a unit per value head, however many threads
    // The pooled direct scan (a unit per value head) ends in the state of the token-by-token run, bit for bit.
    assert(!memcmp(stepwise_state, delta_state[0].storage, state_bytes));
    for (unsigned kept = 1; kept < 8; ++kept) {
        float rows[8 * 2 * (C + H)];
        delta_block(&config, &w, 0, input, 5, 0, suffix, 0);
        memcpy(stepwise_state, delta_state[0].storage, state_bytes);
        delta_trial[0].rows = rows;
        delta_block(&config, &w, 0, input + 5, 8, 5, suffix, 0);
        memcpy(delta_state[0].storage, stepwise_state, state_bytes);
        delta_commit_rows(0, 5, 8, kept);
        delta_trial[0].rows = NULL;
        delta_block(&config, &w, 1, input, 5 + kept, 0, suffix, 0);
        assert(!memcmp(delta_state[0].storage, delta_state[1].storage, state_bytes));
    }
    delta_block(&config, &w, 0, input, TOKENS, 0, suffix, 0);
    delta_block(&config, &w, 1, input, TOKENS, 0, suffix, 0);
    free(stepwise_state);
    delta_direct_tokens = 1;

    state_wrote(0, TOKENS);
    assert(restart_position(TOKENS, KV_FP16, 0) == TOKENS && !restart_position(6, KV_FP16, 0));
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        delta_block(&config, &w, 0, input + 6, 1, 6, suffix, 0);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) != 0);

    // Replay the shared prefix, but replace its suffix. An unrelated visit's old state must stay intact.
    for (unsigned t = 6; t < TOKENS; ++t)
        for (unsigned j = 0; j < MODEL_WIDTH; ++j)
            input[t][j] -= fixture(t * MODEL_WIDTH + j, 29);
    delta_block(&config, &w, 0, input, 6, 0, suffix, 0);
    delta_block(&config, &w, 0, input + 6, TOKENS - 6, 6, suffix + 6, 0);
    reference_deltanet(&shape, &reference, input[0], TOKENS, NULL, NULL, expected[0]);
    const float replay_gap = relative_error(suffix[0], expected[0], TOKENS * MODEL_WIDTH);
    assert(delta_state[1].end == TOKENS && delta_state[0].storage != delta_state[1].storage);
    scratch_release_all();
    assert(memory.scratch == 2 * page_bytes((H * D * D + C * (TAPS - 1)) * sizeof(float)));
    printf("test_deltanet_native: relative output errors %.2g chunk, %.2g step, %.2g replay; independent visit state\n",
           chunk_gap, step_gap, replay_gap);
    return 0;
}
