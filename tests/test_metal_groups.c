// Exercise the real routing, staging descriptors and CPU activation boundary.
// The mock executes each matrix on the CPU and counts command submissions.
#define TEST_METAL_GROUPS
#define GPU_HYBRID 1
#define MODEL_GPU_HYBRID 1
#define MODEL_GPU_HYBRID_RESIDUAL 0
#define MODEL_GPU_HYBRID_MESSAGE 0
#define MODEL_GPU_HYBRID_EXPERT 1
#include "test_expert_io.c"

#ifndef TEST_METAL_DEVICE
enum completion { EARLY, LATE, SUBMIT_FAIL, JOIN_FAIL };
static enum completion completion;
static bool pending, ready_result;
static row_t gpu_down[TOKENS];
static float gpu_factor[TOKENS];

static void finish_shared(void)
{
    assert(pending && !ready_result);
    struct shared_job job = shared_job;
    shared_compute();
    memcpy(gpu_down, job.down, sizeof gpu_down);
    if (job.w->mix != SIZE_MAX)
        for (unsigned i = 0; i < TOKENS; ++i) gpu_factor[i] = 1 / (1 + expf(-job.mix[i]));
    memset(job.down, 0, sizeof gpu_down);
    shared_job = job;
    ready_result = true;
}

bool gpu_shared_begin(const float *x, unsigned T, unsigned F, size_t gate, size_t up, size_t down, size_t mix)
{
    const struct shared_moe_w *w = shared_job.w;
    assert(!pending && x == shared_job.x[0] && T == TOKENS && F == MODEL_MOE_SHARED_HIDDEN);
    assert(gate == w->gate && up == w->up && down == w->down && mix == w->mix);
    if (completion == SUBMIT_FAIL) return false;
    pending = true;
    if (completion == EARLY) finish_shared();
    return true;
}

bool gpu_shared_join(float *down, float *factors)
{
    assert(pending);
    if (completion == LATE) finish_shared();
    pending = false;
    if (completion == JOIN_FAIL) return false;
    assert(ready_result);
    memcpy(down, gpu_down, sizeof gpu_down);
    memcpy(factors, gpu_factor, sizeof gpu_factor);
    ready_result = false;
    return true;
}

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
            struct weight w = {(uintptr_t)m->packed - (uintptr_t)weight_start, m->bits, false};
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

#endif

static void shared_groups(row_t *input, float hidden[][MODEL_HIDDEN], float up[][MODEL_HIDDEN])
{
    enum { F = MODEL_MOE_SHARED_HIDDEN, W = MODEL_WIDTH };
    static row_t routed[TOKENS], expected[TOKENS], actual[TOKENS], branch[TOKENS];
    struct moe_c moe = moe_fixture;
    moe.shared_hidden = F;
    shared_matrix(core.gate[0], F * W, 1);
    shared_matrix(core.up[0], F * W, 2);
    shared_matrix(core.down[0], F * W, 3);
    hybrid_ops = HYBRID_SHARED;
    reset_slots(0, sizeof packed);
    moe_block(&moe, &router, NULL, 0, 0, input, TOKENS, routed, hidden, up, 0);
#ifdef TEST_METAL_DEVICE
    const struct gpu_hybrid_config cfg = {.weights=weight_start, .weight_bytes=sizeof core, .budget=1 << 20,
                                          .width=W, .capacity=TOKENS, .shared_hidden=F};
    assert(gpu_hybrid_open(&cfg));
#endif
    for (unsigned gated = 0; gated < 2; ++gated) {
        const struct shared_moe_w w = {offsetof(struct core_weights, gate), offsetof(struct core_weights, up),
                                       offsetof(struct core_weights, down), gated ? offsetof(struct core_weights, mix) : SIZE_MAX};
        hybrid_prefill = false;
        memcpy(expected, routed, sizeof expected);
        moe_add_shared(&moe, &w, input, TOKENS, expected);
        memcpy(branch, shared_job.down, sizeof branch);
        hybrid_prefill = true;
#ifndef TEST_METAL_DEVICE
        for (completion = EARLY; completion <= JOIN_FAIL; ++completion)
#endif
        {
            moe_shared_arm(&moe, &w, input, TOKENS);
#ifndef TEST_METAL_DEVICE
            assert((shared_job.state == SHARED_GPU) == (completion != SUBMIT_FAIL));
            assert(ready_result == (completion == EARLY));
#else
            assert(shared_job.state == SHARED_GPU);
#endif
            moe_block(&moe, &router, NULL, 0, 0, input, TOKENS, actual, hidden, up, 0);
            assert(!memcmp(actual, routed, sizeof routed));
            moe_add_shared(&moe, &w, input, TOKENS, actual);
            assert(shared_job.state == SHARED_NONE);
#ifdef TEST_METAL_DEVICE
            struct gpu_hybrid_metrics m = gpu_hybrid_take_metrics();
            assert(m.commands == 1 && m.dispatch[M_SHARED] == 4 + gated && !m.rejected[M_SHARED]);
            for (unsigned t = 0; t < TOKENS; ++t)
                for (unsigned j = 0; j < W; ++j) {
                    const float v = branch[t][j];
                    assert(fabsf(shared_job.down[t * W + j] - v) <= 1e-4f * (1 + fabsf(v)));
                    assert(fabsf(actual[t][j] - expected[t][j]) <= 1e-4f * (1 + fabsf(expected[t][j])));
                }
#else
            assert(!pending && !memcmp(actual, expected, sizeof actual) && !memcmp(branch, shared_job.down, sizeof branch));
#endif
        }
    }
    puts("Metal shared: gated and ungated branches added after CPU routed experts");
}

int main(void)
{
    static row_t input[TOKENS];
    static float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];
    assert(!setenv("MODEL_THREADS", "2", 1));
    tier.prefix = packed;
    pack_fixture();
    for (int t = 0; t < TOKENS; ++t)
        for (int i = 0; i < MODEL_WIDTH; ++i) input[t][i] = (t & 1 ? -1.f : 1.f) * (t + i % 7 + 1) / 37;
    shared_groups(input, hidden, up);
#ifndef TEST_METAL_DEVICE
    static row_t expected[TOKENS], actual[TOKENS];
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
#endif
}
