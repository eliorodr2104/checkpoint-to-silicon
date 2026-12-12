// Exercise the real routing, staging descriptors and CPU activation boundary.
// The mock executes each matrix on the CPU and counts command submissions.
#define TEST_METAL_GROUPS
#define GPU_HYBRID 1
#define MODEL_GPU_HYBRID 1
#define MODEL_GPU_HYBRID_RESIDUAL 0
#define MODEL_GPU_HYBRID_MESSAGE 0
#define MODEL_GPU_HYBRID_EXPERT 1
#include "test_expert_io.c"

static unsigned commands;
static bool batch, fail_down;

unsigned gpu_hybrid_expert_capacity(void) { return BLOCK; }
bool gpu_hybrid_expert_batching(void) { return batch; }

bool gpu_hybrid_expert_groups(const struct gpu_expert_input *inputs, const struct gpu_expert_matrix *matrices,
                              unsigned count, unsigned groups)
{
    ++commands;
    if (fail_down && count == 1) return false;
    static struct activations a;
    for (unsigned g = 0; g < groups; ++g) {
        const struct gpu_expert_input *in = inputs + g;
        a.cols = in->cols, a.tokens = in->tokens, a.residual = in->residual;
        for (unsigned t = 0; t < in->tokens; ++t) {
            unsigned row = in->select ? in->select[t] : t;
            assert(row < in->rows);
            memcpy(a.q[t], in->q + row * in->stride, in->cols);
            memcpy(a.r[t], in->r + row * in->stride, in->cols);
            memcpy(a.scale[t], in->scale + row * in->stat_stride, in->cols / 64 * 4);
            memcpy(a.sums[t], in->sum + row * in->stat_stride, in->cols / 64 * 4);
            memcpy(a.rest[t], in->rest + row * in->stat_stride, in->cols / 64 * 4);
        }
        for (unsigned j = 0; j < count; ++j) {
            const struct gpu_expert_matrix *m = matrices + g * count + j;
            struct weight w = {(uintptr_t)m->packed - (uintptr_t)weight_start, m->bits};
            quant_rows(w, m->rows, &a, m->out, 0, m->rows);
        }
    }
    return true;
}

bool gpu_hybrid_expert_project(const struct gpu_expert_input *in, const struct gpu_expert_matrix *m, unsigned count)
{
    return gpu_hybrid_expert_groups(in, m, count, 1);
}

bool gpu_hybrid_bf16(const float *x, unsigned c, unsigned t, unsigned n, const size_t *at, const unsigned *r,
                     float *const *out, bool sme)
{
    (void)x, (void)c, (void)t, (void)n, (void)at, (void)r, (void)out, (void)sme;
    abort();
}

int main(void)
{
    static row_t input[TOKENS], expected[TOKENS], actual[TOKENS];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    assert(!setenv("MODEL_THREADS", "2", 1));
    tier.prefix = packed;
    pack_fixture();
    for (int t = 0; t < TOKENS; ++t)
        for (int i = 0; i < MODEL_WIDTH; ++i) input[t][i] = (t & 1 ? -1.f : 1.f) * (t + i % 7 + 1) / 37;
    for (unsigned mode = 0; mode < 4; ++mode) {
        reset_slots(0, sizeof packed);
        commands = 0;
        hybrid_ops = HYBRID_EXPERT;
        hybrid_prefill = mode != 0;
        batch = mode >= 2;
        fail_down = mode == 3;
        moe_block(&moe_fixture, &router, NULL, 0, 0, input, TOKENS, actual, hidden, up, 0);
        if (!mode) memcpy(expected, actual, sizeof expected);
        else assert(!memcmp(expected, actual, sizeof actual));
        if (mode < 3) assert(commands == ((unsigned[]){0,4,2})[mode]);
    }
    puts("Metal mock: two groups, four commands to two, exact CPU bytes including down failure");
}
