// Technologies without a checkpoint: Gated DeltaNet, gated hyper-connections, hashed n-gram embedding.
//   1. the FP32 references against tools/check_tech.py's pure-Python transcription of the vendor formulas (file argv[1]);
//   2. the run-time kernels (runtime/tech) against the references at the real shapes, random inputs: decode step,
//      FP16-state step, chunked prefill (also against the step), the row service on a temporary file;
//   3. `test_tech FILE bench`: short microbenchmarks (bytes moved and GB/s against the 120 GB/s bound);
//   4. runtime/tech/expf.h against libm's expf, bit for bit: every 7th float with |x| < 128 and the edges (`test_tech
//      FILE expf`: all 2.25 G of them).
#define ACCELERATE_NEW_LAPACK
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <Accelerate/Accelerate.h>

#include "../src/common/json.h"
#include "../src/common/util.h"
#include "../src/frontend/ple.h"
#include "../src/frontend/recipes.h"
#include "../src/reference/interpret.h"
#include "../src/reference/tech_deltanet.h"
#include "../src/reference/tech_dspark.h"
#include "../src/reference/tech_hyper.h"
#include "../src/reference/tech_ngram.h"
#define NGRAM_MAX_ORDER_REFERENCE NGRAM_MAX_ORDER
#undef NGRAM_MAX_ORDER
#undef NGRAM_MAX_HEADS
// These scalar/reference and NEON helpers have distinct signatures.
#define tech_rms native_tech_rms
#define tech_silu native_tech_silu
#include "../runtime/tech/deltanet.c"
#include "../runtime/tech/hyper.c"
#include "../runtime/tech/ngram.c"
#include "../runtime/tech/expf.h"
#undef tech_silu
#undef tech_rms

static bool failed;

// ---------------------------------------------------------------- records of tools/check_tech.py
static unsigned char *records;
static size_t records_size;

static const void *record(const char *name, char kind, unsigned *count)
{
    for (size_t at = 0; at + 24 <= records_size;) {
        unsigned n;
        memcpy(&n, records + at + 20, 4);
        const size_t bytes = (size_t)n * (records[at + 16] == 'f' ? 4 : 8);
        if (!strncmp((const char *)records + at, name, 16)) {
            assert(records[at + 16] == kind);
            if (count) *count = n;
            return records + at + 24;
        }
        at += 24 + bytes;
    }
    fprintf(stderr, "test_tech: record %s missing\n", name);
    exit(1);
}
static const float *F(const char *name) { return record(name, 'f', NULL); }

// Largest |a - b| relative to the largest |b|.
static double gap(const float *a, const float *b, size_t n)
{
    double worst = 0, scale = 1e-30;
    for (size_t i = 0; i < n; ++i) worst = fmax(worst, fabs((double)a[i] - b[i])), scale = fmax(scale, fabs((double)b[i]));
    return worst / scale;
}

static void expect(const char *what, double value, double limit)
{
    const bool ok = value <= limit;
    printf("test_tech: %-44s %.2e %s (limit %.0e)\n", what, value, ok ? "ok" : "FAILED", limit);
    if (!ok) failed = true;
}

static void gated_attention_against_python(void)
{
    enum { W = 6, H = 4, KV = 2, D = 8, T = 9 };
    const struct attention_p p = {
        .heads = H, .kv_heads = KV, .head_dim = D, .inputs = 1, .rope = ROPE_PLAIN,
        .rotary_dim = 4, .q_gate_packed = true, .qk_norm_offset = true, .theta = 10000000, .eps = 1e-6f,
    };
    const struct matrix weights[SLOT_CONV_WEIGHT - SLOT_Q] = {
        [SLOT_Q - SLOT_Q] = {(float *)F("gqa.q"), 2 * H * D, W, false},
        [SLOT_K - SLOT_Q] = {(float *)F("gqa.k"), KV * D, W, false},
        [SLOT_V - SLOT_Q] = {(float *)F("gqa.v"), KV * D, W, false},
        [SLOT_O - SLOT_Q] = {(float *)F("gqa.o"), W, H * D, false},
        [SLOT_Q_NORM - SLOT_Q] = {(float *)F("gqa.qn"), D, 1, false},
        [SLOT_K_NORM - SLOT_Q] = {(float *)F("gqa.kn"), D, 1, false},
    };
    const float *const input[3] = {F("gqa.x")};
    float out[T * W];
    tech_attention(&p, weights, input, T, T, out, NULL, false);
    expect("gated partial-RoPE GQA vs vendor math", gap(out, F("gqa.out"), T * W), 5e-6);
}

// The synthetic tensors retain the actual vendor names and dimensional relationships.
#define MIX_MODEL "model.language_model."
#define MIX_0 MIX_MODEL "layers.0."
#define MIX_1 MIX_MODEL "layers.1."
#define MIX_HYPER(prefix, record) \
    {prefix "hc_norm.weight", record ".norm", 18, 0, 0}, \
    {prefix "input_mix_weight_down.weight", record ".down", 5, 18, 0}, \
    {prefix "input_mix_weight_up.weight", record ".up", 18, 5, 0}
#define MIX_MOE(prefix) \
    {prefix "mlp.gate.weight", "sh.router", 3, 6, 0}, \
    {prefix "mlp.experts.gate_up_proj", "sh.gu", 3, 6, 6}, \
    {prefix "mlp.experts.down_proj", "sh.d", 3, 6, 3}, \
    {prefix "mlp.shared_expert.gate_proj.weight", "sh.gate", 4, 6, 0}, \
    {prefix "mlp.shared_expert.up_proj.weight", "sh.up", 4, 6, 0}, \
    {prefix "mlp.shared_expert.down_proj.weight", "sh.down", 6, 4, 0}, \
    {prefix "mlp.shared_expert_gate.weight", "sh.sg", 1, 6, 0}

static void decoder_fixture_routes(void *data, const uint32_t *chosen, size_t T)
{
    const uint8_t *gold = data;
    for (size_t j = 0; j < 2 * T; ++j) {
        uint64_t expected;
        memcpy(&expected, gold + j * sizeof(expected), sizeof(expected));
        assert(chosen[j] == expected);
    }
}
static void decoder_composition_against_python(bool omit_ple)
{
    enum { W = 6, T = 9, N = 3, V = 7 };
    const char *error = NULL;
    struct json *config = json_parse(
        "{\"model_type\":\"qwen4_moe\", \"text_config\":{"
        "\"model_type\":\"qwen4_moe_text\",\"layer_types\":[\"linear_attention\",\"full_attention\"],"
        "\"vocab_size\":7,\"hidden_size\":6,\"num_hidden_layers\":2,\"max_position_embeddings\":24,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,\"linear_key_head_dim\":4,"
        "\"linear_value_head_dim\":3,\"linear_conv_kernel_dim\":3,\"hc_count\":3,\"hc_lowrank\":5,"
        "\"hidden_act\":\"silu\",\"output_gate_type\":\"sigmoid\",\"mamba_ssm_dtype\":\"float32\","
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.5},"
        "\"num_experts\":3,\"num_experts_per_tok\":2,\"moe_intermediate_size\":3,\"shared_expert_intermediate_size\":4,"
        "\"ple_layer_ids\":[2],\"ple_embed_dim\":5,\"ple_conv_kernel_size\":3,\"ngram_size\":2,"
        "\"indexer_budget\":12,\"indexer_compress_ratio\":4}}", &error);
    assert(config && !error);
    const struct recipe *recipe = mixer_recipe(config);
    assert(recipe);
    const struct { const char *name, *record; unsigned a, b, c; } input[] = {
        {MIX_MODEL "embed_tokens.weight", "gqa.x", V, W, 0},
        {"lm_head.weight", "mh.out", V, W, 0},
        MIX_HYPER(MIX_MODEL "hyper_connection_mixer.", "mh2"),
        MIX_HYPER(MIX_0 "attn_hyper_connection.", "mh0"),
        {MIX_0 "attn_hyper_connection.block_inject_weight.weight", "mh0.inject", N, N * W, 0},
        MIX_HYPER(MIX_1 "attn_hyper_connection.", "mh1"),
        {MIX_1 "attn_hyper_connection.block_inject_weight.weight", "mh1.inject", N, N * W, 0},
        MIX_HYPER(MIX_0 "mlp_hyper_connection.", "mm0"),
        {MIX_0 "mlp_hyper_connection.block_inject_weight.weight", "mm0.inject", N, N * W, 0},
        MIX_HYPER(MIX_1 "mlp_hyper_connection.", "mm1"),
        {MIX_1 "mlp_hyper_connection.block_inject_weight.weight", "mm1.inject", N, N * W, 0},
        MIX_MOE(MIX_0), MIX_MOE(MIX_1),
        {MIX_1 "ple.key_proj.weight", "mp.key", N * W, 5, 0},
        {MIX_1 "ple.value_proj.weight", "mp.val", W, 5, 0},
        {MIX_1 "ple.norm_key.weight", "mp.kn", N * W, 0, 0},
        {MIX_1 "ple.norm_query.weight", "mp.qn", N * W, 0, 0},
        {MIX_1 "ple.norm_conv.weight", "mp.cn", N * W, 0, 0},
        {MIX_1 "ple.conv1d.weight", "mp.conv", N * W, 1, 3},
        {MIX_0 "linear_attn.in_proj_qkv.weight", "md.qkv", 28, W, 0},
        {MIX_0 "linear_attn.in_proj_z.weight", "md.z", 12, W, 0},
        {MIX_0 "linear_attn.in_proj_b.weight", "md.ab", 4, W, 0},
        {MIX_0 "linear_attn.in_proj_a.weight", "md.aa", 4, W, 0},
        {MIX_0 "linear_attn.conv1d.weight", "md.conv", 28, 1, 3},
        {MIX_0 "linear_attn.A_log", "md.al", 4, 0, 0},
        {MIX_0 "linear_attn.dt_bias", "md.dt", 4, 0, 0},
        {MIX_0 "linear_attn.norm.weight", "md.w", 3, 0, 0},
        {MIX_0 "linear_attn.out_proj.weight", "md.o", W, 12, 0},
        {MIX_1 "self_attn.q_proj.weight", "gqa.q", 64, W, 0},
        {MIX_1 "self_attn.k_proj.weight", "gqa.k", 16, W, 0},
        {MIX_1 "self_attn.v_proj.weight", "gqa.v", 16, W, 0},
        {MIX_1 "self_attn.o_proj.weight", "gqa.o", W, 32, 0},
        {MIX_1 "self_attn.q_norm.weight", "gqa.qn", 8, 0, 0},
        {MIX_1 "self_attn.k_norm.weight", "gqa.kn", 8, 0, 0},
    };
    enum { COUNT = sizeof(input) / sizeof(*input) };
    struct tensor metadata[COUNT];
    for (size_t j = 0; j < COUNT; ++j) {
        assert(recipe_binds_tensor(recipe, input[j].name));
        const unsigned rank = 1u + !!input[j].b + !!input[j].c;
        metadata[j] = (struct tensor){.name = (char *)input[j].name, .rank = rank, .dtype = DTYPE_F32,
                                      .shape = {input[j].a, input[j].b, input[j].c},
                                      .data = (const uint8_t *)F(input[j].record)};
    }
    struct model with_tensors = {.model_type = (char *)recipe->model_type, .tensors = metadata, .tensor_count = COUNT};
    struct composition *c = compose(&with_tensors, recipe, config, "vendor mixer fixture");
    assert(c->tensors_bound == COUNT && c->context == 12 && c->run_count == 2 && with_tensors.norm_topk_prob);
    assert(c->residual.kind == RESIDUAL_HYPER && c->residual.streams == N && !c->ngram_layer[0] && c->ngram_layer[1]);
    const unsigned counts[T + 1] = {T, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    double prefix_gap = 0;
    for (unsigned trial = 0; trial <= T; ++trial) {
        const unsigned tokens = counts[trial];
        float carry_values[T * N * W], logits[T * V], merged[T * W];
        struct carry s = {.T = tokens, .L = tokens, .h = carry_values};
        reference_hyper_expand(&(struct hyper_shape){N, W, 5, 1e-6f}, F("gqa.x"), tokens, carry_values);
        for (unsigned visit = 0; visit < c->run_count; ++visit) {
            const struct application *a = c->run + visit;
            const struct block *k = c->blocks + a->block;
            struct matrix slots[SLOT_COUNT] = {0};
            assert(k->bindings <= sizeof(slots) / sizeof(*slots));
            const struct op *moe = NULL;
            for (unsigned j = 0; j < k->count; ++j)
                if (k->ops[j].tech == TECH_MOE) moe = k->ops + j;
            assert(moe && moe->p.moe.renormalize);
            for (unsigned j = 0; j < k->bindings; ++j) {
                const struct tensor *t = c->bindings[a->layer][j].tensor;
                if (t) slots[j] = (struct matrix){(float *)t->data, t->shape[0], t->rank > 1 ? t->shape[1] : 1, false};
            }
            const struct stacked_expert_source source = {
                .gate_up = op_binding(c, moe, a->layer, SLOT_EXPERT_GATE_UP)->tensor,
                .down = op_binding(c, moe, a->layer, SLOT_EXPERT_DOWN)->tensor,
            };
            const struct layer_weights weights = {.slot = slots, .expert = reference_stacked_expert, .context = &source,
                                                  .ngram_embeddings = omit_ple ? NULL : F("mp.e")};
            const struct interpret_taps taps = {.route = decoder_fixture_routes,
                                                .context = (void *)record(visit ? "mm1.routes" : "mm0.routes", 'q', NULL)};
            interpret_application(c, a, &weights, &s, &taps, false);
            if (!trial)
                expect(visit ? "second decoder carry vs vendor math" : "first decoder carry vs vendor math",
                       gap(s.h, F(visit ? "mh1.carry" : "mh0.carry"), T * N * W), 5e-6);
        }
        const struct op *final = c->epilogue;
        struct matrix weights[4] = {0};
        for (enum slot slot = SLOT_HYPER_NORM; slot < SLOT_HYPER_INJECT; ++slot) {
            const struct tensor *t = op_binding(c, final, -1, slot)->tensor;
            weights[slot - SLOT_HYPER_NORM] = (struct matrix){(float *)t->data, t->shape[0], t->rank > 1 ? t->shape[1] : 1, false};
        }
        interpret_hyper_read(&final->p.hyper, weights, s.h, W, tokens, merged, NULL);
        const struct tensor *head = op_binding(c, final + 1, -1, SLOT_UNEMBED_WEIGHT)->tensor;
        tech_linear(merged, tokens, &(struct matrix){(float *)head->data, V, W, false}, NULL, logits);
        if (!trial) expect("decoder prefill logits vs vendor math", gap(logits, F("mh.logits"), T * V), 5e-6);
        else prefix_gap = fmax(prefix_gap, gap(logits + (tokens - 1) * V, F("mh.logits") + (tokens - 1) * V, V));
    }
    expect("decoder last token for every causal prefix", prefix_gap, 5e-6);
    composition_free(c);
    json_free(config);
}

enum { SHARED_EXPERTS = 3, SHARED_WIDTH = 6, ROUTED_FFN = 3, SHARED_FFN = 4, SHARED_TOP = 2, SHARED_TOKENS = 5 };
struct shared_fixture { const float *gate_up, *down; uint32_t *chosen; };

static struct matrix fixture_stacked_experts(const void *fixture, unsigned expert, int which, float *into)
{
    (void)into;
    const struct shared_fixture *source = fixture;
    if (which == 2) return (struct matrix){(float *)source->down + expert * SHARED_WIDTH * ROUTED_FFN, SHARED_WIDTH, ROUTED_FFN, false};
    assert(which == 0 || which == 1);
    const size_t row = (2 * expert + (unsigned)which) * ROUTED_FFN;
    return (struct matrix){(float *)source->gate_up + row * SHARED_WIDTH, ROUTED_FFN, SHARED_WIDTH, false};
}

static void fixture_shared_routes(void *fixture, const uint32_t *values, size_t T)
{
    const struct shared_fixture *source = fixture;
    memcpy(source->chosen, values, T * SHARED_TOP * sizeof(*values));
}

static void shared_moe_against_python(void)
{
    const struct matrix m[SLOT_READ_QUERIES - SLOT_ROUTER] = {
        [0] = {(float *)F("sh.router"), SHARED_EXPERTS, SHARED_WIDTH, false},
        [SLOT_SHARED_GATE - SLOT_ROUTER] = {(float *)F("sh.gate"), SHARED_FFN, SHARED_WIDTH, false},
        [SLOT_SHARED_UP - SLOT_ROUTER] = {(float *)F("sh.up"), SHARED_FFN, SHARED_WIDTH, false},
        [SLOT_SHARED_DOWN - SLOT_ROUTER] = {(float *)F("sh.down"), SHARED_WIDTH, SHARED_FFN, false},
        [SLOT_SHARED_EXPERT_GATE - SLOT_ROUTER] = {(float *)F("sh.sg"), 1, SHARED_WIDTH, false},
    };
    float out[SHARED_TOKENS * SHARED_WIDTH];
    uint32_t chosen[SHARED_TOKENS * SHARED_TOP];
    struct shared_fixture fixture = {F("sh.gu"), F("sh.d"), chosen};
    const struct layer_weights weights = {.slot = m, .expert = fixture_stacked_experts, .context = &fixture};
    struct interpret_taps taps = {.route = fixture_shared_routes, .context = &fixture};
    struct moe_p p = {.experts = SHARED_EXPERTS, .top_k = SHARED_TOP, .hidden = ROUTED_FFN,
                      .shared_hidden = SHARED_FFN, .score = SCORE_SOFTMAX, .renormalize = true, .scale = 1};
    const uint64_t *gold = record("sh.experts", 'q', NULL);
    tech_moe(&p, m, &weights, false, false, F("sh.x"), SHARED_TOKENS, out, &taps);
    for (unsigned j = 0; j < SHARED_TOKENS * SHARED_TOP; ++j) {
        uint64_t expected;
        memcpy(&expected, (const uint8_t *)gold + j * sizeof(expected), sizeof(expected));
        assert(chosen[j] == expected);
    }
    expect("shared MoE prefill vs vendor math", gap(out, F("sh.out"), SHARED_TOKENS * SHARED_WIDTH), 5e-6);
    float sequential[SHARED_TOKENS * SHARED_WIDTH];
    memcpy(sequential, out, sizeof(sequential));
    const size_t saved_budget = memory_budget;
    memory_budget = 256 << 20;
    tech_moe(&p, m, &weights, false, false, F("sh.x"), SHARED_TOKENS, out, NULL);
    memory_budget = saved_budget;
    assert(!memcmp(sequential, out, sizeof(sequential)));

    for (unsigned t = 0; t < SHARED_TOKENS; ++t)
        tech_moe(&p, m, &weights, false, false, F("sh.x") + t * SHARED_WIDTH, 1, out + t * SHARED_WIDTH, NULL);
    expect("shared MoE tokenwise vs vendor math", gap(out, F("sh.out"), SHARED_TOKENS * SHARED_WIDTH), 5e-6);
    p.renormalize = false;
    tech_moe(&p, m, &weights, false, false, F("sh.x"), SHARED_TOKENS, out, NULL);
    expect("shared MoE unnormalized routes vs vendor math", gap(out, F("sh.unscaled"), SHARED_TOKENS * SHARED_WIDTH), 5e-6);
}

static void reference_against_python(void)
{
    shared_moe_against_python();
    gated_attention_against_python();
    decoder_composition_against_python(false);
    // Gated DeltaNet: 20 tokens, then 17 more with the state and the convolution ring carried
    const struct deltanet_shape s = {24, 2, 4, 8, 8, 4, 1e-6f, true, 1, false, false};
    const struct deltanet_weights w = {F("dn.qkv"), F("dn.z"), F("dn.b"), F("dn.a"), F("dn.conv"), F("dn.a_log"),
                                       F("dn.dt_bias"), F("dn.norm"), F("dn.out")};
    const unsigned T = 37, C = deltanet_channels(&s);
    float y[37 * 24], state[4 * 8 * 8] = {0}, *ring = calloc((s.taps - 1) * C, sizeof(float));
    reference_deltanet(&s, &w, F("dn.x"), 20, state, ring, y);
    reference_deltanet(&s, &w, F("dn.x") + 20 * 24, T - 20, state, ring, y + 20 * 24);
    expect("deltanet reference vs python, output", gap(y, F("dn.y"), T * 24), 1e-5);
    expect("deltanet reference vs python, state", gap(state, F("dn.state"), 4 * 8 * 8), 1e-5);
    free(ring);

    // hyper-connections: read, write, final merge
    const struct hyper_shape h = {4, 16, 8, 1e-6f};
    const struct hyper_weights hw = {F("hc.norm"), F("hc.down"), F("hc.up"), F("hc.inject")}, merge = {F("hc.norm"), F("hc.down"), F("hc.up"), NULL};
    float H[3 * 64], x[3 * 16], weights[3 * 4], merged[3 * 16];
    memcpy(H, F("hc.H"), sizeof(H));
    reference_hyper_read(&h, &hw, H, 3, x, weights);
    reference_hyper_write(&h, H, F("hc.y"), weights, 3);
    reference_hyper_read(&h, &merge, H, 3, merged, NULL);
    expect("hyper reference vs python, read", gap(x, F("hc.x"), 48), 1e-5);
    expect("hyper reference vs python, weights", gap(weights, F("hc.w"), 12), 1e-5);
    expect("hyper reference vs python, write", gap(H, F("hc.Hout"), 192), 1e-5);
    expect("hyper reference vs python, merge", gap(merged, F("hc.merged"), 48), 1e-5);

    // n-gram hash with the real constants: exact
    struct ngram_hash hash;
    ngram_hash_setup(&hash, 3, 8, 248044, 248320, 10000000, 512, 1234, 0);
    unsigned count;
    const uint64_t *ids = record("ng.ids", 'q', &count), *rows = record("ng.rows", 'q', NULL), *meta = record("ng.meta", 'q', NULL);
    unsigned wrong = hash.rows != meta[0];
    for (unsigned i = 0; i < 3; ++i) wrong += hash.multiplier[i] != meta[1 + i];
    uint32_t context[NGRAM_MAX_ORDER_REFERENCE], runtime_context[NGRAM_MAX_ORDER_REFERENCE];
    ngram_context_start(&hash, context);
    memcpy(runtime_context, context, sizeof(context));
    struct ngram_hash_p fast = {hash.order, hash.heads_per, hash.eos, {0}, {0}, {0}};
    memcpy(fast.multiplier, hash.multiplier, sizeof(fast.multiplier));
    memcpy(fast.size, hash.size, sizeof(fast.size)), memcpy(fast.offset, hash.offset, sizeof(fast.offset));
    for (unsigned t = 0; t < count; ++t) {
        uint64_t mine[16], theirs[16];
        const uint32_t id = (uint32_t)ids[t];
        ngram_rows(&hash, context, id, mine);
        ngram_hash_rows(&fast, runtime_context, &id, 1, theirs);
        for (unsigned i = 0; i < 16; ++i) wrong += (mine[i] != rows[t * 16 + i]) + (theirs[i] != rows[t * 16 + i]);
    }
    printf("test_tech: n-gram hash vs python, %u tokens with eos, table rows %llu: %u wrong %s\n", count,
           (unsigned long long)hash.rows, wrong, wrong ? "FAILED" : "ok");
    failed |= wrong != 0;

    // n-gram injection: 7 tokens, then 6 with the ring carried
    const struct ngram_shape ps = {4, 16, 32, 4, 3, 1e-6f};
    const struct ngram_weights pw = {F("ple.key"), F("ple.value"), F("ple.key_norm"), F("ple.query_norm"), F("ple.conv_norm"), F("ple.conv")};
    float PH[13 * 64], pring[9 * 64] = {0};
    memcpy(PH, F("ple.H"), sizeof(PH));
    reference_ngram(&ps, &pw, PH, F("ple.e"), 7, pring);
    reference_ngram(&ps, &pw, PH + 7 * 64, F("ple.e") + 7 * 32, 6, pring);
    expect("n-gram injection reference vs python", gap(PH, F("ple.out"), 13 * 64), 1e-5);
}

// ---------------------------------------------------------------- run-time kernels against the references
static float uniform(void) { return (float)((double)rand() / RAND_MAX * 2 - 1); }
static float *randoms(size_t n, float scale)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) v[i] = uniform() * scale;
    return v;
}

// Inputs of the scan as the projections would give them: qkv raw [T][C], a, b [T][vh].
struct scan_inputs { float *qkv, *g, *beta; };
static struct scan_inputs scan_inputs(const struct deltanet_shape *s, const struct deltanet_weights *w, unsigned T)
{
    const unsigned C = deltanet_channels(s);
    struct scan_inputs in = {randoms((size_t)T * C, 1), malloc((size_t)T * s->v_heads * 4), malloc((size_t)T * s->v_heads * 4)};
    float *a = randoms((size_t)T * s->v_heads, 3), *b = randoms((size_t)T * s->v_heads, 3);
    reference_deltanet_inputs(s, w, in.qkv, a, b, T, in.g, in.beta);
    free(a), free(b);
    return in;
}

static void kernels_against_reference(void)
{
    const struct deltanet_shape s = {256, 16, 32, 128, 128, 4, 1e-6f, true, 1, false, false};
    const struct deltanet_p p = {16, 32, 128, 128, 4, 7, 1e-6f, true, 1, false, false, false};
    const unsigned C = deltanet_channels(&s), V = 32 * 128, T = 150;
    const size_t SN = (size_t)32 * 128 * 128;
    float *a_log = malloc(32 * 4), *dt_bias = randoms(32, 1), *norm = randoms(128, 1);
    for (unsigned h = 0; h < 32; ++h) a_log[h] = logf(0.01f + 16.0f * (h + 0.5f) / 32);  // the vendor's init range
    const struct deltanet_weights w = {NULL, NULL, NULL, NULL, NULL, a_log, dt_bias, norm, NULL};

    // convolution (ring of 7 slots, three calls) and the inputs
    float *conv_w = randoms((size_t)C * 4, 0.5f), *conv_t = malloc((size_t)C * 4 * 4), *mixed = randoms((size_t)T * C, 1);
    for (unsigned c = 0; c < C; ++c)
        for (unsigned j = 0; j < 4; ++j) conv_t[j * C + c] = conv_w[c * 4 + j];
    float *expected = malloc((size_t)T * C * 4), *got = malloc((size_t)T * C * 4), *ring = calloc(3 * C, 4), *fast_ring = calloc(7 * C, 4);
    reference_deltanet_conv(&s, conv_w, mixed, T, ring, expected);
    deltanet_conv(&p, conv_t, fast_ring, 0, mixed, 1, got);
    deltanet_conv(&p, conv_t, fast_ring, 1, mixed + C, 70, got + C);
    deltanet_conv(&p, conv_t, fast_ring, 71, mixed + 71 * C, T - 71, got + 71 * C);
    expect("deltanet conv + SiLU kernel vs reference", gap(got, expected, (size_t)T * C), 1e-6);
    float *a = randoms((size_t)T * 32, 3), *b = randoms((size_t)T * 32, 3);
    float *g0 = malloc(T * 32 * 4), *b0 = malloc(T * 32 * 4), *g1 = malloc(T * 32 * 4), *b1 = malloc(T * 32 * 4);
    memcpy(got, expected, (size_t)T * C * 4);
    reference_deltanet_inputs(&s, &w, expected, a, b, T, g0, b0);
    deltanet_inputs(&p, a_log, dt_bias, got, a, b, T, g1, b1);
    expect("deltanet inputs kernel vs reference", fmax(gap(got, expected, (size_t)T * C), fmax(gap(g1, g0, T * 32), gap(b1, b0, T * 32))), 1e-6);

    // the scan: reference over T tokens from a state of 40 tokens; step token by token; chunked
    struct scan_inputs in = scan_inputs(&s, &w, T + 40);
    float *S0 = calloc(SN, 4);
    float *scratch_out = malloc((size_t)40 * V * 4);
    reference_deltanet_scan(&s, in.qkv, in.g, in.beta, 40, S0, scratch_out);
    const float *qkv = in.qkv + (size_t)40 * C, *g = in.g + 40 * 32, *beta = in.beta + 40 * 32;
    float *S_ref = malloc(SN * 4), *S_step = malloc(SN * 4), *S_chunk = malloc(SN * 4), *S_sme = malloc(SN * 4);
    __fp16 *S_half = malloc(SN * 2);
    memcpy(S_ref, S0, SN * 4);
    deltanet_tile(&p, S0, S_step), memcpy(S_chunk, S_step, SN * 4), memcpy(S_sme, S_step, SN * 4);
    for (size_t i = 0; i < SN; ++i) S_half[i] = (__fp16)S_step[i];
    float *o_ref = malloc((size_t)T * V * 4), *o_step = malloc((size_t)T * V * 4), *o_chunk = malloc((size_t)T * V * 4);
    float *o_half = malloc((size_t)T * V * 4), *scratch = malloc(deltanet_scratch(&p) * 4);
    reference_deltanet_scan(&s, qkv, g, beta, T, S_ref, o_ref);
    for (unsigned t = 0; t < T; ++t) {
        deltanet_step(&p, S_step, qkv + (size_t)t * C, g + t * 32, beta + t * 32, o_step + (size_t)t * V, 0, 32);
        deltanet_step_half(&p, S_half, qkv + (size_t)t * C, g + t * 32, beta + t * 32, o_half + (size_t)t * V, 0, 32);
    }
    deltanet_chunk(&p, S_chunk, qkv, g, beta, T, o_chunk, 0, 32, scratch);
    deltanet_untile(&p, S_step, S0), memcpy(S_step, S0, SN * 4);
    deltanet_untile(&p, S_chunk, S0), memcpy(S_chunk, S0, SN * 4);
    expect("deltanet decode step vs reference, output", gap(o_step, o_ref, (size_t)T * V), 1e-5);
    expect("deltanet decode step vs reference, state", gap(S_step, S_ref, SN), 1e-5);
    expect("deltanet chunked prefill vs reference, output", gap(o_chunk, o_ref, (size_t)T * V), 1e-4);
    expect("deltanet chunked prefill vs reference, state", gap(S_chunk, S_ref, SN), 1e-4);
    expect("deltanet chunked prefill vs decode steps, output", gap(o_chunk, o_step, (size_t)T * V), 1e-4);
    expect("deltanet FP16-state step vs reference, output", gap(o_half, o_ref, (size_t)T * V), 1e-2);
#if DELTANET_SME
    float *o_sme = malloc((size_t)T * V * 4);
    deltanet_chunk_sme(&p, S_sme, qkv, g, beta, T, o_sme, 0, 32, scratch);
    deltanet_untile(&p, S_sme, S0), memcpy(S_sme, S0, SN * 4);
    expect("deltanet chunked prefill on SME vs reference, output", gap(o_sme, o_ref, (size_t)T * V), 1e-4);
    expect("deltanet chunked prefill on SME vs reference, state", gap(S_sme, S_ref, SN), 1e-4);
    free(o_sme);
#endif

    // gated norm
    float *z = randoms((size_t)T * V, 2), *y_ref = malloc((size_t)T * V * 4), *y = malloc((size_t)T * V * 4);
    for (size_t r = 0; r < (size_t)T * 32; ++r) {
        double sum = 0;
        for (unsigned j = 0; j < 128; ++j) sum += (double)o_ref[r * 128 + j] * o_ref[r * 128 + j];
        const double inverse = 1 / sqrt(sum / 128 + 1e-6);
        for (unsigned j = 0; j < 128; ++j)
            y_ref[r * 128 + j] = (float)(o_ref[r * 128 + j] * inverse * norm[j] / (1 + exp(-z[r * 128 + j])));
    }
    deltanet_gated_norm(&p, norm, o_ref, z, T, y);
    expect("deltanet gated norm kernel vs double", gap(y, y_ref, (size_t)T * V), 1e-5);

    // FP16 state over a long sequence: 2,048 tokens, 4 value heads
    {
        const struct deltanet_shape s4 = {256, 2, 4, 128, 128, 4, 1e-6f, true, 1, false, false};
        const struct deltanet_p p4 = {2, 4, 128, 128, 4, 3, 1e-6f, true, 1, false, false, false};
        const unsigned L = 2048, C4 = deltanet_channels(&s4), V4 = 4 * 128;
        struct scan_inputs l = scan_inputs(&s4, &w, L);
        float *S = calloc(4 * 128 * 128, 4), *o = malloc((size_t)L * V4 * 4), *oh = malloc((size_t)L * V4 * 4);
        __fp16 *Sh = calloc(4 * 128 * 128, 2);
        reference_deltanet_scan(&s4, l.qkv, l.g, l.beta, L, S, o);
        for (unsigned t = 0; t < L; ++t) deltanet_step_half(&p4, Sh, l.qkv + (size_t)t * C4, l.g + t * 4, l.beta + t * 4, oh + (size_t)t * V4, 0, 4);
        double last = 0;
        for (unsigned t = L - 256; t < L; ++t) last = fmax(last, gap(oh + (size_t)t * V4, o + (size_t)t * V4, V4));
        printf("test_tech: deltanet FP16 state, 2,048 tokens: worst output error relative to the token's largest %.2e "
               "(last 256 tokens %.2e)\n", gap(oh, o, (size_t)L * V4), last);
        free(S), free(o), free(oh), free(Sh), free(l.qkv), free(l.g), free(l.beta);
    }

    // hyper-connections at the real shape: kernels + BLAS products against the reference
    {
        const unsigned n = 4, W = 2048, R = 256, N = n * W, HT = 3;
        float *hnorm = randoms(N, 1), *down = randoms((size_t)R * N, 0.02f), *up = randoms((size_t)N * R, 0.1f), *inj = randoms(4 * N, 0.02f);
        for (unsigned i = 0; i < N; ++i) hnorm[i] += 1;
        const struct hyper_shape hs = {n, W, R, 1e-6f};
        const struct hyper_p hp = {n, W, R, 1e-6f};
        const struct hyper_weights hw = {hnorm, down, up, inj};
        float *H = randoms((size_t)HT * N, 1), *H2 = malloc((size_t)HT * N * 4), *x_ref = malloc((size_t)HT * W * 4), *x = malloc((size_t)HT * W * 4);
        float w_ref[12], inject[12], *Hn = malloc((size_t)HT * N * 4), *d = malloc((size_t)HT * R * 4), *m = malloc((size_t)HT * N * 4);
        float *yv = randoms((size_t)HT * W, 1);
        memcpy(H2, H, (size_t)HT * N * 4);
        reference_hyper_read(&hs, &hw, H, HT, x_ref, w_ref);
        reference_hyper_write(&hs, H, yv, w_ref, HT);
        hyper_norm(&hp, hnorm, H2, HT, Hn);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, HT, R, N, 1, Hn, N, down, N, 0, d, R);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, HT, n, N, 1, Hn, N, inj, N, 0, inject, n);
        hyper_mid(&hp, d, HT);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, HT, N, R, 1, d, R, up, R, 0, m, N);
        hyper_read(&hp, Hn, m, HT, x, inject);
        hyper_write(&hp, H2, yv, inject, HT);
        expect("hyper kernels vs reference, read", gap(x, x_ref, (size_t)HT * W), 1e-5);
        expect("hyper kernels vs reference, write", gap(H2, H, (size_t)HT * N), 1e-5);
        free(hnorm), free(down), free(up), free(inj), free(H), free(H2), free(x_ref), free(x), free(Hn), free(d), free(m), free(yv);
    }

    // n-gram injection: kernel (ring of 12 slots, two calls) against the reference
    {
        const unsigned n = 4, W = 256, E = 256, N = n * W, PT = 13;
        float *key = randoms((size_t)N * E, 0.1f), *value = randoms((size_t)W * E, 0.1f), *kn = randoms(N, 1), *qn = randoms(N, 1);
        float *cn = randoms(N, 1), *cw = randoms((size_t)N * 4, 0.5f), *cwt = malloc((size_t)N * 4 * 4), *e = randoms((size_t)PT * E, 1);
        for (unsigned c = 0; c < N; ++c)
            for (unsigned j = 0; j < 4; ++j) cwt[j * N + c] = cw[c * 4 + j];
        const struct ngram_shape ns = {n, W, E, 4, 3, 1e-6f};
        const struct ngram_p np_ = {n, W, 4, 3, 12, 1e-6f};
        const struct ngram_weights nw = {key, value, kn, qn, cn, cw};
        float *H = randoms((size_t)PT * N, 1), *H2 = malloc((size_t)PT * N * 4), *k = malloc((size_t)PT * N * 4), *v = malloc((size_t)PT * W * 4);
        float *r = calloc((size_t)12 * N, 4), *scratch2 = malloc((size_t)2 * N * 4);
        memcpy(H2, H, (size_t)PT * N * 4);
        reference_ngram(&ns, &nw, H, e, PT, NULL);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, PT, N, E, 1, e, E, key, E, 0, k, N);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, PT, W, E, 1, e, E, value, E, 0, v, W);
        ngram_mix(&np_, kn, qn, cn, cwt, r, 0, k, v, 5, H2, scratch2);
        ngram_mix(&np_, kn, qn, cn, cwt, r, 5, k + 5 * N, v + 5 * W, PT - 5, H2 + 5 * N, scratch2);
        expect("n-gram injection kernel vs reference", gap(H2, H, (size_t)PT * N), 1e-5);
        free(key), free(value), free(kn), free(qn), free(cn), free(cw), free(cwt), free(e), free(H), free(H2), free(k), free(v), free(r), free(scratch2);
    }
    free(a_log), free(dt_bias), free(norm), free(conv_w), free(conv_t), free(mixed), free(expected), free(got), free(ring), free(fast_ring);
    free(a), free(b), free(g0), free(b0), free(g1), free(b1), free(in.qkv), free(in.g), free(in.beta), free(S0), free(scratch_out);
    free(S_ref), free(S_step), free(S_chunk), free(S_sme), free(S_half), free(o_ref), free(o_step), free(o_chunk), free(o_half), free(scratch);
    free(z), free(y_ref), free(y);
}

// The row service on a temporary table: 65,536 rows of 256 bytes after a 4 KB header; row r holds r in each 8 bytes.
static void row_service(void)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/test_tech_rows.XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    const int fd = mkstemp(path);
    assert(fd >= 0);
    const uint64_t rows = 65536;
    uint64_t *data = calloc(rows * 32 + 512, 8);
    for (uint64_t r = 0; r < rows; ++r)
        for (unsigned i = 0; i < 32; ++i) data[512 + r * 32 + i] = r * 1000 + i;
    assert(write(fd, data, (rows * 32 + 512) * 8) == (ssize_t)((rows * 32 + 512) * 8));
    close(fd);
    struct ngram_table t;
    bool ok = ngram_open(&t, path, 4096, rows, 256, 4096);
    const unsigned n = 5000;  // > NGRAM_ROUND: two rounds; duplicates and the last row included
    uint64_t *want = malloc(n * 8), *out = malloc((size_t)n * 256), *out2 = malloc((size_t)n * 256);
    for (unsigned i = 0; i < n; ++i) want[i] = i && i % 7 == 0 ? want[i / 2] : (uint64_t)rand() % rows;
    want[n - 1] = rows - 1;
    ok = ok && ngram_fetch(&t, want, n, out);
    ngram_fetch_async(&t, want, n, out2);
    ok = ok && ngram_wait(&t);
    unsigned wrong = 0;
    for (unsigned i = 0; ok && i < n; ++i)
        for (unsigned j = 0; j < 32; ++j) wrong += (out[i * 32 + j] != want[i] * 1000 + j) + (out2[i * 32 + j] != want[i] * 1000 + j);
    uint64_t past = rows;
    const bool refused = !ngram_fetch(&t, &past, 1, out);
    printf("test_tech: n-gram row service, %u rows in %llu block reads: %s\n", 2 * n, (unsigned long long)t.stats.reads,
           ok && !wrong && refused ? "ok" : "FAILED");
    failed |= !(ok && !wrong && refused);
    ngram_close(&t);
    unlink(path);
    free(data), free(want), free(out), free(out2);
}

static void row_extents(void)
{
    enum { ROW = 256, ALIGN = 4096, A0 = 91, B0 = 53, A1 = A0 + 17 * ROW + 20 };
    const char *scratch = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    char a[1024], b[1024];
    snprintf(a, sizeof(a), "%s/test_ngram_a.XXXXXX", scratch);
    snprintf(b, sizeof(b), "%s/test_ngram_b.XXXXXX", scratch);
    const int fa = mkstemp(a), fb = mkstemp(b);
    assert(fa >= 0 && fb >= 0);
    unsigned char file_a[A1 + 5 * ROW + 63], file_b[B0 + 3 * ROW + 25];
    memset(file_a, 0x7f, sizeof(file_a)), memset(file_b, 0x7f, sizeof(file_b));
    for (unsigned r = 0; r < 17; ++r) memset(file_a + A0 + r * ROW, r, ROW);
    for (unsigned r = 0; r < 3; ++r) memset(file_b + B0 + r * ROW, 17 + r, ROW);
    for (unsigned r = 0; r < 5; ++r) memset(file_a + A1 + r * ROW, 20 + r, ROW);
    assert(write(fa, file_a, sizeof(file_a)) == (ssize_t)sizeof(file_a));
    assert(write(fb, file_b, sizeof(file_b)) == (ssize_t)sizeof(file_b));
    char same_path[sizeof(a)];
    strcpy(same_path, a);
    const struct ngram_part parts[] = {{a, A0, 17}, {b, B0, 3}, {same_path, A1, 2}, {a, A1 + 2 * ROW, 3}};
    const struct ngram_part overflow[] = {{a, A0, 17}, {b, B0, UINT64_MAX}};
    const struct ngram_part bad_new[] = {{a, A0, 17}, {same_path, A1, 2}, {b, INT64_MAX, 1}};
    const struct ngram_part bad_shared[] = {{a, A0, 17}, {b, B0, 3}, {same_path, A1, INT64_MAX / ROW}};
    int fd_slots[] = {dup(fa), dup(fa), dup(fa)};
    for (unsigned i = 0; i < 3; ++i) assert(fd_slots[i] >= 0);
    for (unsigned i = 0; i < 3; ++i) assert(!close(fd_slots[i]));
    struct ngram_table t;
    assert(!ngram_open_parts(&t, parts, 4, ROW, 0));
    assert(!ngram_open_parts(&t, overflow, 2, ROW, ALIGN));
    assert(!ngram_open(&t, a, -1, 17, ROW, ALIGN));
    assert(!ngram_open_parts(&t, bad_new, 3, ROW, ALIGN));
    for (unsigned i = 0; i < 3; ++i) assert(fcntl(fd_slots[i], F_GETFD) == -1 && errno == EBADF);
    assert(!ngram_open_parts(&t, bad_shared, 3, ROW, ALIGN));
    for (unsigned i = 0; i < 3; ++i) assert(fcntl(fd_slots[i], F_GETFD) == -1 && errno == EBADF);
    const uint64_t tail = 2;
    unsigned char single[ROW];
    assert(ngram_open(&t, b, B0, 3, ROW, ALIGN));
    assert(ngram_fetch(&t, &tail, 1, single) && !memcmp(single, file_b + B0 + tail * ROW, ROW));
    assert(t.stats.reads == 1 && t.stats.bytes == 3 * ROW);
    ngram_close(&t);
    assert(ngram_open_parts(&t, parts, 4, ROW, ALIGN));
    assert(t.extents[0].owns_fd && t.extents[1].owns_fd && !t.extents[2].owns_fd && !t.extents[3].owns_fd);
    assert(t.extents[0].fd == t.extents[2].fd && t.extents[0].fd == t.extents[3].fd);
    const int fd_a = t.extents[0].fd, fd_b = t.extents[1].fd;
    assert(fd_a != fd_b && fcntl(fd_slots[2], F_GETFD) == -1 && errno == EBADF);
    assert(!unlink(a) && !unlink(b));  // the opened file descriptors own the backing objects
    const uint64_t expected[] = {24, 17, 0, 16, 16, 20, 19, 15, 24};
    uint64_t rows[sizeof(expected) / sizeof(*expected)];
    unsigned char gathered[sizeof(expected) / sizeof(*expected)][ROW];
    const unsigned n = sizeof(rows) / sizeof(*rows);
    memcpy(rows, expected, sizeof(rows));
    ngram_fetch_async(&t, rows, n, gathered);
    memset(rows, 0, sizeof(rows));
    assert(ngram_wait(&t));
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < ROW; ++j) assert(gathered[i][j] == expected[i]);
    assert(t.stats.rows == n && t.stats.reads == 5 && t.stats.bytes == 25 * ROW);
    const uint64_t outside = 25, truncated = 19;
    assert(!ngram_fetch(&t, &outside, 1, gathered));
    assert(!ftruncate(fb, B0 + 3 * ROW - 1));
    assert(!ngram_fetch(&t, &truncated, 1, gathered));
    ngram_close(&t);
    assert(fcntl(fd_a, F_GETFD) == -1 && errno == EBADF);
    assert(fcntl(fd_b, F_GETFD) == -1 && errno == EBADF);
    assert(fcntl(fa, F_GETFD) >= 0 && fcntl(fb, F_GETFD) >= 0);
    close(fa), close(fb);
    puts("test_tech: n-gram extents reuse and close descriptors, preserve ordered rows, and reject truncation");
}

static void row_index(void)
{
    const uint64_t payload = (32768ULL + 1) * NGRAM_FILE_BLOCK;
    const size_t index = ngram_index_bytes(payload);  // One full read window and one digest.
    FILE *file = tmpfile();
    assert(file);
    const int fd = fileno(file);
    unsigned char *data = calloc(index, 1), digest[NGRAM_DIGEST_BYTES];
    assert(data);
    data[index - 1] = 7;
    const off_t last = (off_t)(payload + index - 1);
    assert(pwrite(fd, data + index - 1, 1, last) == 1);  // Sparse payload.
    CC_SHA256(data, (CC_LONG)index, digest);
    assert(ngram_read_index(fd, payload, index, digest, NULL));
    memset(data, 0xff, index);
    assert(ngram_read_index(fd, payload, index, digest, data) && !data[0] && data[index - 1] == 7);
    assert(pwrite(fd, data, 1, last) == 1);
    assert(!ngram_read_index(fd, payload, index, digest, NULL));
    assert(!ngram_read_index(fd, payload, index, digest, data));
    free(data);
    fclose(file);
}

static void ple_checkpoint_cut(const char *directory)
{
    char *path = path_join(directory, "config.json");
    char *text = read_text(path, NULL);
    struct json *config = json_parse(text, NULL);
    assert(config);
    struct ple_manifest manifest;
    assert(read_ple_checkpoint_metadata(directory, config, &manifest, NULL, NULL) == 2);
    assert(manifest.layer_count == 2 && manifest.count == 6);
    struct ngram_hash_p original, retained;
    load_ple_hash(&manifest, 0, &original);
    const size_t bytes = ple_bundle_bytes(&manifest);
    ple_manifest_cut(&manifest, 1);
    assert(manifest.layer_count == 1 && manifest.count == 3 && ple_bundle_bytes(&manifest) * 2 == bytes);
    for (unsigned i = 0; i < 3; ++i) assert(!manifest.parts[i].layer && manifest.parts[i].piece == i);
    load_ple_hash(&manifest, 0, &retained);
    assert(!memcmp(&retained, &original, sizeof(retained)));
    ple_manifest_cut(&manifest, 0);
    assert(!manifest.count && !manifest.layer_count && !ple_bundle_bytes(&manifest));
    ple_manifest_free(&manifest);
    json_free(config);
    free(text), free(path);
}

static void ple_checkpoint_export(const char *directory, const char *path, const char *source_pin)
{
    unsigned char digest[NGRAM_DIGEST_BYTES];
    assert(strlen(source_pin) == sizeof(digest) * 2 && ngram_decode_digest(source_pin, digest));
    struct model model;
    model_open(&model, directory);
    const struct ple_bundle bundle = export_ple_bundle(&model, path, NULL);
    assert(bundle.layer_count);
    printf("{\"schema\":1,\"producer\":\"test_tech export_ple_bundle\",\"source_manifest_sha256\":\"%s\","
           "\"row_bytes\":%u,\"payload_bytes\":%" PRIu64 ",\"index_sha256\":\"",
           source_pin, bundle.row_bytes, bundle.payload);
    for (unsigned i = 0; i < sizeof(bundle.digest); ++i) printf("%02x", bundle.digest[i]);
    fputs("\",\"layers\":[", stdout);
    for (unsigned i = 0; i < bundle.layer_count; ++i) {
        const struct ple_bundle_layer *layer = bundle.layers + i;
        printf("%s{\"layer\":%u,\"offset\":%" PRIu64 ",\"rows\":%" PRIu64 "}",
               i ? "," : "", layer->layer, layer->offset, layer->rows);
    }
    puts("]}");
    free(bundle.layers);
    model_close(&model);
}

static void ple_checkpoint_rows(const char *directory)
{
    char *config_path = path_join(directory, "config.json");
    char *text = read_text(config_path, NULL);
    struct json *config = json_parse(text, NULL);
    assert(config);
    struct ple_manifest manifest;
    assert(read_ple_checkpoint_metadata(directory, config, &manifest, NULL, NULL) == 2);
    assert(manifest.count == 3 && manifest.parts_per_layer == 3 && manifest.row_bytes == 256);
    struct ngram_hash_p hash;
    load_ple_hash(&manifest, 1, &hash);
    enum { TOKENS = 12, HEADS = 4, FIRST = 5 };
    assert(hash.order == 3 && hash.heads_per == 2 && hash.eos == 7);
    uint32_t ids[TOKENS];
    uint64_t expected[TOKENS * HEADS], packed[TOKENS * HEADS], indices[TOKENS * HEADS];
    for (unsigned i = 0; i < TOKENS; ++i) {
        assert(scanf("%" SCNu32, &ids[i]) == 1 && ids[i] < manifest.vocab);
    }
    for (unsigned i = 0; i < TOKENS * HEADS; ++i) assert(scanf("%" SCNu64, &expected[i]) == 1);
    for (unsigned i = 0; i < TOKENS * HEADS; ++i) assert(scanf("%" SCNu64, &packed[i]) == 1);
    uint32_t context[NGRAM_MAX_ORDER - 1];
    ngram_hash_reset(&hash, context);
    ngram_hash_rows(&hash, context, ids, TOKENS, indices);
    assert(!memcmp(expected, indices, sizeof(indices)));
    ngram_hash_reset(&hash, context);
    ngram_hash_rows(&hash, context, ids, 1, indices);
    ngram_hash_rows(&hash, context, ids + 1, FIRST - 1, indices + HEADS);
    for (unsigned i = FIRST; i < TOKENS; ++i) ngram_hash_rows(&hash, context, ids + i, 1, indices + i * HEADS);
    assert(!memcmp(expected, indices, sizeof(indices)));
    ngram_hash_reset(&hash, context);
    ngram_hash_rows(&hash, context, ids, FIRST, indices);
    ngram_hash_reset(&hash, context);
    ngram_hash_rows(&hash, context, ids + FIRST, TOKENS - FIRST, indices + FIRST * HEADS);
    assert(!memcmp(packed, indices, sizeof(indices)));
    struct ngram_part parts[3];
    for (unsigned i = 0; i < 3; ++i) {
        const struct ple_extent *part = manifest.parts + i;
        assert(part->layer == 1 && part->piece == i && part->offset <= INT64_MAX);
        parts[i] = (struct ngram_part){part->path, (off_t)part->offset, part->rows};
    }
    struct ngram_table table;
    assert(ngram_open_parts(&table, parts, 3, manifest.row_bytes, 4096));
    assert(table.extents[0].fd == table.extents[2].fd && table.extents[0].fd != table.extents[1].fd);
    unsigned char rows[TOKENS * HEADS][256];
    ngram_fetch_async(&table, indices, TOKENS * HEADS, rows);
    assert(ngram_wait(&table));
    for (unsigned i = 0; i < TOKENS * HEADS; ++i)
        for (unsigned b = 0; b < sizeof(rows[i]); ++b) assert(rows[i][b] == packed[i]);
    assert(table.stats.reads == 3 && table.stats.bytes == 32 * 256);
    ngram_close(&table);

    struct model mapped = {.directory = checked_strdup(directory), .ple = &manifest};
    read_checkpoint(&mapped);
    char *staging = path_join(directory, "weights.bin.ple"), *published = path_join(directory, "moved-bin.ple");
    struct file_hash *attested;
    struct ple_bundle bundle = export_ple_bundle(&mapped, staging, &attested);
    mapped.ple = NULL;
    model_close(&mapped);
    assert(bundle.layer_count == 1 && bundle.layers[0].layer == 1 && bundle.layers[0].offset == 0 &&
           bundle.layers[0].rows == 32 && bundle.payload == NGRAM_FILE_BLOCK &&
           bundle.bytes == NGRAM_FILE_BLOCK + NGRAM_DIGEST_BYTES);
    char actual[65], reported[65];
    sha256_file(staging, actual);
    assert(sha256_file_cached(staging, reported, attested) && !strcmp(actual, reported));
    // The full digest covers the sparse padding as well as the runtime's authenticated blocks.
    const int padding = open(staging, O_RDWR);
    const unsigned char marker = 0xff, zero = 0;
    const off_t first_padding = (off_t)(bundle.layers[0].rows * bundle.row_bytes);
    assert(padding >= 0 && pwrite(padding, &marker, 1, first_padding) == 1);
    assert(!sha256_fd_cached(padding, reported, attested) && !sha256_file_cached(staging, reported, attested));
    assert(pwrite(padding, &zero, 1, first_padding) == 1 && !close(padding));
    file_hash_free(attested);
    assert(!rename(staging, published));
    const struct ngram_part part = {published, 0, bundle.layers[0].rows};
    unsigned char bad_hash[NGRAM_DIGEST_BYTES] = {0};
    assert(!ngram_open_published(&table, &part, 1, bundle.row_bytes, 4, bundle.payload, bad_hash));
    assert(ngram_open_published(&table, &part, 1, bundle.row_bytes, 4, bundle.payload, bundle.digest));
    assert(table.round == 4 && !table.stats.reads);
    assert(ngram_fetch(&table, indices, TOKENS * HEADS, rows));
    for (unsigned i = 0; i < TOKENS * HEADS; ++i)
        for (unsigned b = 0; b < sizeof(rows[i]); ++b) assert(rows[i][b] == packed[i]);
    assert(table.stats.bytes == (size_t)TOKENS * HEADS / table.round * 32 * bundle.row_bytes);

    const int fd = open(published, O_RDWR);
    assert(fd >= 0);
    const unsigned char changed = rows[0][0] ^ 1;
    assert(pwrite(fd, &changed, 1, (off_t)(indices[0] * bundle.row_bytes)) == 1);
    assert(!ngram_fetch(&table, indices, 1, rows));
    ngram_close(&table);
    assert(!ftruncate(fd, (off_t)bundle.bytes - 1) && !close(fd));
    assert(!ngram_open_published(&table, &part, 1, bundle.row_bytes, 4, bundle.payload, bundle.digest));
    assert(!unlink(published));
    free(staging), free(published), free(bundle.layers);
    ple_manifest_cut(&manifest, 2);
    assert(manifest.layer_count == 1 && manifest.count == 3 && ple_bundle_bytes(&manifest) == bundle.bytes);
    ple_manifest_cut(&manifest, 1);
    assert(!manifest.layer_count && !manifest.count && !ple_bundle_bytes(&manifest));
    ple_manifest_free(&manifest);
    json_free(config);
    free(text), free(config_path);
    puts("test_tech: PLE checkpoint hash, split and reset agree with the oracle and fetch the BF16 rows");
    puts("test_tech: relocated PLE bundle authenticates its index and fetched rows");
}

// ---------------------------------------------------------------- microbenchmarks
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

static void bench(void)
{
    const struct deltanet_shape s = {256, 16, 32, 128, 128, 4, 1e-6f, true, 1, false, false};
    const struct deltanet_p p = {16, 32, 128, 128, 4, 3, 1e-6f, true, 1, false, false, false};
    const unsigned C = deltanet_channels(&s), V = 32 * 128, layers = 30;
    const size_t SN = (size_t)32 * 128 * 128;
    float *a_log = calloc(32, 4), *dt_bias = calloc(32, 4);
    const struct deltanet_weights w = {NULL, NULL, NULL, NULL, NULL, a_log, dt_bias, NULL, NULL};
    struct scan_inputs in = scan_inputs(&s, &w, 512);
    float *S = calloc(SN * layers, 4), *o = malloc((size_t)512 * V * 4);
    __fp16 *Sh = calloc(SN * layers, 2);
    // decode: 30 layers' states (60 MB FP32, 30 MB FP16: beyond the caches), one token per layer per round
    for (int threads = 1; threads <= 8; threads *= 2)
        for (int half = 0; half < 2; ++half) {
            const unsigned rounds = 20;
            double best = 1e9;
            for (unsigned rep = 0; rep < 3; ++rep) {
                const double start = now();
                for (unsigned r = 0; r < rounds; ++r)  // one dispatch per round: the pool's own sync is not measured
                    dispatch_apply((size_t)threads, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
                        const unsigned h0 = (unsigned)(32 * k / threads), h1 = (unsigned)(32 * (k + 1) / threads);
                        for (unsigned l = 0; l < layers; ++l)
                            if (half) deltanet_step_half(&p, Sh + SN * l, in.qkv, in.g, in.beta, o, h0, h1);
                            else deltanet_step(&p, S + SN * l, in.qkv, in.g, in.beta, o, h0, h1);
                    });
                best = fmin(best, (now() - start) / (rounds * layers));
            }
            const double bytes = 2.0 * SN * (half ? 2 : 4);
            printf("bench: deltanet decode step, %s state, %d thread%s: %.1f us per layer, %.1f MB moved, %.1f GB/s "
                   "(%.0f%% of 120)\n", half ? "FP16" : "FP32", threads, threads > 1 ? "s" : "", best * 1e6, bytes / 1e6,
                   bytes / best / 1e9, bytes / best / 1.2e9);
        }
    // prefill: 512 tokens, one layer, chunked, 1 and 8 threads
    for (int threads = 1; threads <= 8; threads *= 8) {
        float *scratch = malloc(deltanet_scratch(&p) * 4 * 8);
        double best = 1e9;
        for (unsigned rep = 0; rep < 3; ++rep) {
            memset(S, 0, SN * 4);
            const double start = now();
            dispatch_apply((size_t)threads, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
                deltanet_chunk(&p, S, in.qkv, in.g, in.beta, 512, o, (unsigned)(32 * k / threads), (unsigned)(32 * (k + 1) / threads),
                               scratch + deltanet_scratch(&p) * k);
            });
            best = fmin(best, now() - start);
        }
        // multiply-adds per chunk of 64 and head: kk^T, qk^T (2 x 64 64 128), solve (64^2/2 x 256), W S, Q S, K^T Vn
        // (3 x 64 128 128), P Vn (64 64 128)
        const double macs = 32.0 * 8 * (2.0 * 64 * 64 * 128 + 64.0 * 64 / 2 * 256 + 3.0 * 64 * 128 * 128 + 64.0 * 64 * 128);
        printf("bench: deltanet chunked prefill, 512 tokens, %d thread%s: %.2f ms per layer (%.1f us per token), %.0f "
               "GFLOP/s\n", threads, threads > 1 ? "s" : "", best * 1e3, best * 1e6 / 512, 2 * macs / best / 1e9);
        free(scratch);
    }
#if DELTANET_SME
    {
        float *scratch = malloc(deltanet_scratch(&p) * 4);
        double best = 1e9;
        for (unsigned rep = 0; rep < 3; ++rep) {
            memset(S, 0, SN * 4);
            const double start = now();
            deltanet_chunk_sme(&p, S, in.qkv, in.g, in.beta, 512, o, 0, 32, scratch);
            best = fmin(best, now() - start);
        }
        // as above, with (I + A)^-1 applied as a product (64 64 256) instead of substitution (64^2/2 256)
        const double macs = 32.0 * 8 * (2.0 * 64 * 64 * 128 + 64.0 * 64 * 256 + 3.0 * 64 * 128 * 128 + 64.0 * 64 * 128);
        printf("bench: deltanet chunked prefill on SME, 512 tokens, 1 thread: %.2f ms per layer (%.1f us per token), %.0f "
               "GFLOP/s\n", best * 1e3, best * 1e6 / 512, 2 * macs / best / 1e9);
        free(scratch);
        // SME on 16 heads from one thread while 7 NEON threads take the other 16
        float *scratches = malloc(deltanet_scratch(&p) * 4 * 8);
        best = 1e9;
        for (unsigned rep = 0; rep < 3; ++rep) {
            memset(S, 0, SN * 4);
            const double start = now();
            dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
                float *mine = scratches + deltanet_scratch(&p) * k;
                if (k == 0) deltanet_chunk_sme(&p, S, in.qkv, in.g, in.beta, 512, o, 0, 16, mine);
                else deltanet_chunk(&p, S, in.qkv, in.g, in.beta, 512, o, 16 + (unsigned)(16 * (k - 1) / 7), 16 + (unsigned)(16 * k / 7), mine);
            });
            best = fmin(best, now() - start);
        }
        printf("bench: deltanet chunked prefill, SME 16 heads + 7 NEON threads 16 heads: %.2f ms per layer (%.1f us per "
               "token)\n", best * 1e3, best * 1e6 / 512);
        free(scratches);
    }
#endif
    (void)C;
    free(a_log), free(dt_bias), free(in.qkv), free(in.g), free(in.beta), free(S), free(o), free(Sh);
}

// ---------------------------------------------------------------- runtime/tech/expf.h against libm
// The floats of both signs with |x| < 128 (bits below 0x43000000) at the given stride, then the edges around 128.
static void expf_against_libm(uint32_t stride)
{
    const uint32_t top = 0x43000000, chunks = 256;
    __block _Atomic unsigned long bad = 0, seen = 0;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
        const uint32_t lo = (uint32_t)(top / chunks * c), hi = c + 1 == chunks ? top : (uint32_t)(top / chunks * (c + 1));
        unsigned long mine = 0, count = 0;
        for (uint32_t sign = 0; sign < 2; ++sign)
            for (uint32_t b = lo; b < hi; b += 4 * stride) {
                uint32_t in[4], out[4];
                for (uint32_t j = 0; j < 4; ++j) in[j] = (b + j * stride < hi ? b + j * stride : hi - 1) | sign << 31;
                vst1q_u32(out, vreinterpretq_u32_f32(expf_libm(vreinterpretq_f32_u32(vld1q_u32(in)))));
                for (uint32_t j = 0; j < 4; ++j) {
                    float x, want;
                    memcpy(&x, in + j, 4);
                    want = expf(x);
                    mine += memcmp(&want, out + j, 4) != 0;
                }
                count += 4;
            }
        atomic_fetch_add(&bad, mine);
        atomic_fetch_add(&seen, count);
    });
    const float edges[] = {127.99999f, 128, -128, 200, -200, 88.72f, -103.98f, -87.4f, INFINITY, -INFINITY, NAN, 0, -0.0f};
    float row[13];
    memcpy(row, edges, sizeof(row));
    expf_rows(row, 13, 0);
    for (unsigned i = 0; i < 13; ++i) {
        const float want = expf(edges[i]);
        if (memcmp(&want, row + i, 4) && !(isnan(want) && isnan(row[i]))) ++bad;
    }
    printf("expf replica: %lu mismatches against libm over %lu floats (|x| < 128, stride %u) and the edges\n",
           (unsigned long)bad, (unsigned long)seen, stride);
    if (bad) failed = true;
}

static void dspark_reference(void)
{
    enum { RANK = 2, WIDTH = 2, TAPS = 4, VOCAB = 3, COLS = 2 * (RANK + WIDTH) };
    const uint16_t features[] = {0x4000, 0xbf80, 0xbf00, 0x3fa0, 0x3f90, 0x3e80, 0xc000, 0x4020};
    const uint16_t fuse[] = {0x3f00, 0xbf80, 0x3fa0, 0x3e00}, norm[] = {0x3fa0, 0xbf40};
    uint16_t mixed[WIDTH];
    dspark_mix(features, fuse, norm, TAPS, WIDTH, 1e-6f, mixed);
    assert(mixed[0] == 0x3fc8 && mixed[1] == 0xbefe);
    uint16_t projection[3 * RANK * COLS], offset[3 * RANK];
    for (int i = 0; i < 3 * RANK; ++i) {
        offset[i] = bfloat16_bits((i - 2) / 8.0f);
        for (int j = 0; j < COLS; ++j) projection[i * COLS + j] = bfloat16_bits(((i * 3 + j * 5) % 11 - 5) / 8.0f);
    }
    const uint16_t hidden[][WIDTH] = {{0x3fa0, 0xbf80}, {0xbec0, 0x3f00}};
    const uint16_t embeddings[][RANK] = {{0xbf40, 0x3fc0}, {0x3f90, 0xbf20}};
    const uint16_t folded[] = {0x3f40, 0xbfa0, 0x3e80, 0x3fc0, 0xbfc0, 0x3e80};
    const uint16_t bias[] = {0x3e80, 0xbe00, 0x3f40}, base[] = {0x3fa0, 0x3e00, 0xbfe0};
    const uint16_t expected_states[][RANK] = {{0xbdbf, 0x3ed2}, {0xbe86, 0x3f1a}};
    const uint16_t expected_latents[][RANK] = {{0x3f7d, 0xbed3}, {0x3e7f, 0xbeed}};
    const uint16_t expected_logits[][VOCAB] = {{0x3fe1, 0xbebc, 0xbfdc}, {0x3fd0, 0xbf1d, 0xbfa1}};
    uint16_t state[RANK] = {0};
    for (size_t step = 0; step < 2; ++step) {
        float context[3 * RANK];
        uint16_t next[RANK], latent[RANK], logits[VOCAB];
        dspark_markov_context(projection, offset, hidden[step], mixed, RANK, WIDTH, context);
        dspark_markov_step(projection, context, state, embeddings[step], RANK, WIDTH, next, latent);
        dspark_markov_logits(base, folded, bias, latent, VOCAB, RANK, 2, logits);
        assert(!memcmp(next, expected_states[step], sizeof(next)));
        assert(!memcmp(latent, expected_latents[step], sizeof(latent)));
        assert(!memcmp(logits, expected_logits[step], sizeof(logits)));
        memcpy(state, next, sizeof(state));
    }
    puts("test_tech: DSpark feature mix and two Markov steps match the BF16 fixture");
}

static void mixer_headers(const char *configuration, const char *const *headers, int count)
{
    char *text = read_text(configuration, NULL);
    const char *error = NULL;
    struct json *config = json_parse(text, &error);
    assert(config && !error);
    free(text);
    const struct recipe *recipe = mixer_recipe(config);
    assert(recipe);
    struct model model = {.model_type = (char *)recipe->model_type};
    for (int j = 0; j < count; ++j) {
        text = read_text(headers[j], NULL);
        struct json *header = json_parse(text, &error);
        assert(header && header->type == JSON_OBJECT);
        for (size_t i = 0; i < header->count; ++i) {
            const struct json *entry = header->items + i;
            if (!recipe_binds_tensor(recipe, entry->key)) continue;
            const char *dtype = json_string(entry, "dtype", "");
            assert(!strcmp(dtype, "BF16") || !strcmp(dtype, "F32"));
            const struct json *shape = json_get(entry, "shape");
            assert(shape && shape->type == JSON_ARRAY && shape->count <= MAX_RANK);
            struct tensor t = {.name = checked_strdup(entry->key), .rank = (unsigned)shape->count,
                               .dtype = !strcmp(dtype, "BF16") ? DTYPE_BF16 : DTYPE_F32};
            for (unsigned axis = 0; axis < t.rank; ++axis) {
                const struct json *d = shape->items + axis;
                assert(d->type == JSON_NUMBER && d->number > 0 && d->number < UINT32_MAX);
                t.shape[axis] = (uint64_t)d->number;
                assert(t.shape[axis] == d->number);
            }
            model.tensors = checked_realloc(model.tensors, (model.tensor_count + 1) * sizeof(t));
            model.tensors[model.tensor_count++] = t;
        }
        json_free(header);
        free(text);
    }
    struct composition *c = compose(&model, recipe, config, configuration);
    unsigned delta = 0, attention = 0;
    for (unsigned v = 0; v < c->run_count; ++v) {
        const struct block *k = c->blocks + c->run[v].block;
        for (unsigned i = 0; i < k->count; ++i) {
            if (k->ops[i].tech == TECH_DELTANET) ++delta;
            if (k->ops[i].tech == TECH_ATTENTION) ++attention;
        }
    }
    assert(c->width == 2048 && c->vocab == 248320 && c->context == 2048 && c->residual.streams == 4);
    assert(attention == 10 && delta == 30 && c->tensors_bound == 941 && c->ngram_layer[1]);
    for (unsigned j = 0; j < c->layers; ++j) assert(c->ngram_layer[j] == (j == 1));
    printf("test_tech: pinned headers bind %u DeltaNet and %u gated rotary mixers, %zu tensors\n", delta, attention, c->tensors_bound);
    composition_free(c);
    for (size_t i = 0; i < model.tensor_count; ++i) free(model.tensors[i].name);
    free(model.tensors);
    json_free(config);
}

int main(int argc, char **argv)
{
    if (argc == 5 && !strcmp(argv[1], "--export-ple")) {
        ple_checkpoint_export(argv[2], argv[3], argv[4]);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "--mixer-headers")) {
        mixer_headers(argv[2], (const char *const *)argv + 3, argc - 3);
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--dspark")) {
        dspark_reference();
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--ngram-rows")) {
        row_extents();
        row_index();
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--ple-cut")) {
        ple_checkpoint_cut(argv[2]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--ple-rows")) {
        ple_checkpoint_rows(argv[2]);
        return 0;
    }
    if (argc < 2) {
        fprintf(stderr, "usage: test_tech RECORDS [bench] | --dspark | --ngram-rows | --ple-rows DIR\n"
                        "  --decoder RECORDS | --mixer-headers CONFIG HEADER...\n"
                        "  RECORDS: tools/check_tech.py's output\n");
        return 2;
    }
    const bool gated_only = argc == 3 && !strcmp(argv[1], "--gated-attention");
    const bool decoder_only = argc == 3 && (!strcmp(argv[1], "--mixers") || !strcmp(argv[1], "--decoder")
                                             || !strcmp(argv[1], "--decoder-missing-ple"));
    const bool shared_only = argc == 3 && !strcmp(argv[1], "--shared-moe");
    FILE *f = fopen(gated_only || decoder_only || shared_only ? argv[2] : argv[1], "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    records_size = (size_t)ftell(f);
    rewind(f);
    records = malloc(records_size);
    assert(fread(records, 1, records_size, f) == records_size);
    fclose(f);
    if (gated_only) {
        gated_attention_against_python();
        return failed;
    }
    if (decoder_only) {
        decoder_composition_against_python(!strcmp(argv[1], "--decoder-missing-ple"));
        return failed;
    }
    if (shared_only) {
        shared_moe_against_python();
        return failed;
    }
    srand(1);
    if (argc > 2 && !strcmp(argv[2], "expf")) {
        expf_against_libm(1);
        return failed;
    }
    if (argc > 2 && !strcmp(argv[2], "bench")) {
        bench();
        return 0;
    }
    reference_against_python();
    dspark_reference();
    kernels_against_reference();
    row_service();
    row_extents();
    row_index();
    expf_against_libm(7);
    printf("test_tech: %s\n", failed ? "FAILED" : "ok");
    return failed;
}
