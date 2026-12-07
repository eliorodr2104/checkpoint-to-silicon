// Compare the two real NEON controller schedules without loading a checkpoint.
#define BF16_MAIN 4096
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { RANK = 24 };
static uint16_t down_weight[3][RANK * 2 * MODEL_WIDTH], gate_weight[3][2][MODEL_WIDTH * RANK];

static float fixture_value(void)
{
    static uint32_t seed = 41;
    seed = seed * 1664525u + 1013904223u;
    return ldexpf((float)((int)(seed >> 8) - (1 << 23)), (int)(seed & 7) - 30);
}

static void fill_weights(uint16_t *weight, unsigned n)
{
    for (unsigned i = 0; i < n; ++i) {
        const float value = fixture_value();
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        weight[i] = (uint16_t)(bits >> 16);
    }
}

static uint64_t dispatches(void)
{
    return atomic_load(&ticket) >> 32;
}

int main(void)
{
    setenv("MODEL_FUSE_MESSAGE", "0", 0);
    if (!getenv("MODEL_THREADS")) setenv("MODEL_THREADS", "2", 1);
    (void)next_phase();
    assert(workers == 1 || workers == 4);
    assert(6 * MODEL_WIDTH * RANK > BF16_MAIN);

    float input[3][2 * MODEL_WIDTH], ref_latent[3][RANK], new_latent[3][RANK];
    row_t hidden[3], message[3], reference[3], actual[3];
    struct bf16_job ref_down[3], new_down[3];
    struct message_gate_job expected[3], candidate[3];
    for (unsigned i = 0; i < 3; ++i) {
        fill_weights(down_weight[i], RANK * 2 * MODEL_WIDTH);
        fill_weights(gate_weight[i][0], MODEL_WIDTH * RANK);
        fill_weights(gate_weight[i][1], MODEL_WIDTH * RANK);
        for (unsigned j = 0; j < MODEL_WIDTH; ++j) {
            hidden[i][j] = fixture_value();
            message[i][j] = fixture_value();
        }
        rms_row(hidden[i], MODEL_WIDTH, 1e-6f, NULL, input[i]);
        rms_row(message[i], MODEL_WIDTH, 1e-6f, NULL, input[i] + MODEL_WIDTH);
        ref_down[i] = (struct bf16_job){down_weight[i], input[i], ref_latent[i], RANK};
        new_down[i] = (struct bf16_job){down_weight[i], input[i], new_latent[i], RANK};
        expected[i] = (struct message_gate_job){gate_weight[i][0], gate_weight[i][1], ref_latent[i], hidden[i], message[i], reference[i]};
        candidate[i] = (struct message_gate_job){gate_weight[i][0], gate_weight[i][1], new_latent[i], hidden[i], message[i], actual[i]};
    }

    const uint64_t baseline = dispatches();
    message_triplet_neon(ref_down, expected, RANK, false);
    assert(dispatches() == baseline + 2);
    const uint64_t chained = dispatches();
    message_triplet_neon(new_down, candidate, RANK, true);
    assert(dispatches() == chained + 1);
    assert(!memcmp(ref_latent, new_latent, sizeof(ref_latent)));
    assert(!memcmp(reference, actual, sizeof(actual)));

    const uint64_t in_place = dispatches();
    for (unsigned i = 0; i < 3; ++i) candidate[i].out = hidden[i];
    message_triplet_neon(new_down, candidate, RANK, true);
    assert(dispatches() == in_place + 1 && !memcmp(reference, hidden, sizeof(hidden)));

    candidate[0].out = hidden[1];
    const uint64_t overlapping = dispatches();
    message_triplet_neon(new_down, candidate, RANK, true);
    assert(dispatches() == overlapping + 2);
    printf("test_message_schedule: %u workers plus caller, identical BF16 latents and outputs, two dispatches reduced to one\n", workers);
    return 0;
}
