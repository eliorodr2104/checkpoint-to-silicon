// Frontend on the reference model (Qwen2.5-0.5B-Instruct): config, checkpoint, roles and shapes. Then the composition
// (compose(), the recipes) of every checkpoint present next to it (the tiny ones, Qwen3-30B-A3B, Inkling 2 Mini)
// against what struct model and the Inkling reference read from the same config: dimensions, op parameters, the role
// of every bound tensor, the run list and the widths order.
// Usage: test_model MODEL_DIR
#include <assert.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/ir/model.h"
#include "../src/quant/sequential.h"
#include "../src/reference/inkling.h"

// The slot a tagged role binds to.
static enum slot slot_of(enum role role)
{
    static const enum slot slots[ROLE_COUNT] = {
        [ROLE_EMBEDDING] = SLOT_EMBED_WEIGHT, [ROLE_HEAD] = SLOT_UNEMBED_WEIGHT, [ROLE_FINAL_NORM] = SLOT_NORM_WEIGHT,
        [ROLE_ATTENTION_NORM] = SLOT_NORM_WEIGHT, [ROLE_FFN_NORM] = SLOT_NORM_WEIGHT, [ROLE_Q] = SLOT_Q,
        [ROLE_K] = SLOT_K, [ROLE_V] = SLOT_V, [ROLE_O] = SLOT_O, [ROLE_Q_BIAS] = SLOT_Q_BIAS, [ROLE_K_BIAS] = SLOT_K_BIAS,
        [ROLE_V_BIAS] = SLOT_V_BIAS, [ROLE_O_BIAS] = SLOT_O_BIAS, [ROLE_Q_NORM] = SLOT_Q_NORM,
        [ROLE_K_NORM] = SLOT_K_NORM, [ROLE_GATE] = SLOT_FFN_GATE, [ROLE_UP] = SLOT_FFN_UP, [ROLE_DOWN] = SLOT_FFN_DOWN,
        [ROLE_ROUTER] = SLOT_ROUTER, [ROLE_EXPERT_GATE] = SLOT_EXPERT_GATE, [ROLE_EXPERT_UP] = SLOT_EXPERT_UP,
        [ROLE_EXPERT_DOWN] = SLOT_EXPERT_DOWN, [ROLE_SHARED_GATE] = SLOT_SHARED_GATE,
        [ROLE_SHARED_UP] = SLOT_SHARED_UP, [ROLE_SHARED_DOWN] = SLOT_SHARED_DOWN,
        [ROLE_SHARED_EXPERT_GATE] = SLOT_SHARED_EXPERT_GATE};
    return slots[role];
}

static void check_inkling(const struct model *m)
{
    const struct composition *c = m->composition;
    struct inkling k;
    inkling_open(&k, m);
    assert(c->run_count == inkling_applications(&k) && c->readout == k.unpadded && c->logit_cap == k.logit_cap);
    assert(c->loop.start == k.loop_start && c->loop.end == k.loop_end && c->loop.passes == k.passes);
    assert(c->residual.kind == RESIDUAL_BLOCK_ATTENTION && c->residual.block == k.block);
    for (unsigned a = 0; a < c->run_count; ++a) {
        const unsigned l = c->run[a].layer;
        const struct inkling_layer *y = k.layers + l;
        assert(l == inkling_layer_of(&k, a));
        const struct block *b = c->blocks + c->run[a].block;
        for (unsigned i = 0; i < b->count; ++i) {
            const struct op *o = b->ops + i;
            if (o->tech == TECH_ATTENTION) {
                const struct attention_p *p = &o->p.attention;
                assert(p->heads == y->heads && p->kv_heads == y->kv_heads && p->head_dim == y->head_dim);
                assert(!p->window == y->full && p->extent == y->extent && p->d_rel == k.d_rel && p->taps == k.taps);
                assert(p->qk_clip == k.qk_clip && p->relative_clip == k.relative_clip && p->rope == ROPE_NONE);
                assert(y->full ? p->log_floor == k.log_floor && p->log_alpha == k.log_alpha : !p->log_floor);
                assert(!y->full || p->inputs == 3);
            }
            if (o->tech == TECH_READ && i == 0)
                assert((op_binding(c, o, (int)l, SLOT_READ_QUERIES)->tensor ? o->p.read.queries : 0) == y->queries);
            if (o->tech == TECH_MOE)
                assert(o->p.moe.score == SCORE_SIGMOID && o->p.moe.scale == k.route_scale && o->p.moe.gate_cap == k.gate_cap
                       && o->p.moe.up_cap == k.up_cap
                       && (op_binding(c, o, (int)l, SLOT_EXPERT_GATE_UP)->source == SRC_NVFP4) == y->nvfp4);
            if (o->tech == TECH_MESSAGE) assert(y->loop && c->run[a].pass > 1 && o->p.message.rank == k.rank);
        }
    }
    inkling_close(&k);
}

static void check_composition(const char *directory)
{
    struct model m;
    model_open(&m, directory);
    const struct composition *c = m.composition;
    const bool inkling = !strcmp(m.model_type, "inkling2_loop");
    assert(!strcmp(c->model_type, m.model_type) && c->width == m.width && c->vocab == m.vocab && c->layers == m.layers);
    assert(c->tied == m.tied_embeddings && c->context == m.context);
    assert(c->tensors_bound + c->tensors_ignored == m.tensor_count);
    assert(c->matrix_count == matrix_count(&m));
    for (size_t i = 0; i < c->matrix_count; ++i) {
        char label[16];
        matrix_label(&m, i, label);
        assert(!strcmp(label, c->matrices[i].label) && c->matrices[i].binding->tensor);
    }
    size_t bound = 0;  // tagged tensors: each in the slot of its role, in its own layer
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *b = c->blocks + c->run[a].block;
        const int l = c->run[a].layer;
        for (unsigned i = 0; i < b->count; ++i) {
            const struct op *o = b->ops + i;
            if (o->tech == TECH_ATTENTION && !o->p.attention.window) {  // struct model holds the full layers' shape
                const struct attention_p *p = &o->p.attention;
                assert(p->heads == m.heads && p->kv_heads == m.kv_heads && p->head_dim == m.head_dim);
                assert(p->eps == m.norm_eps);
                if (p->rope != ROPE_NONE) {
                    assert(p->theta == (double)m.rope_theta && (int)p->rope == (int)m.rope_type + 1);
                    for (unsigned j = 0; j < p->head_dim / 2; ++j) assert(rope_frequency(p, j) == model_rope_frequency(&m, j));
                }
            }
            if (o->tech == TECH_FFN) assert(o->p.ffn.hidden == m.hidden);
            if (o->tech == TECH_MOE)
                assert(o->p.moe.experts == m.experts && o->p.moe.top_k == m.experts_per_token
                       && o->p.moe.hidden == m.expert_hidden && o->p.moe.renormalize == m.norm_topk_prob
                       && o->p.moe.shared_hidden == m.shared_expert_hidden);
            if (o->tech == TECH_NORM) assert(o->p.norm.eps == m.norm_eps);
            for (enum slot s = slot_first[o->tech]; !inkling && s < slot_first[o->tech + 1]; ++s) {
                const struct binding *x = op_binding(c, o, l, s);
                for (unsigned e = 0; x->tensor && e < (x->experts ? o->p.moe.experts : 1); ++e, ++bound) {
                    const struct tensor *t = x->experts ? x->experts[e] : x->tensor;
                    const struct tagged *g = m.tagged + (t - m.tensors);
                    assert(slot_of(g->role) == s && g->layer == l && g->expert == (x->experts ? (int)e : -1));
                }
            }
        }
    }
    if (!inkling) assert(bound + 2 + !m.tied_embeddings == m.tensor_count);  // + embedding, final norm, head
    if (inkling && m.tensor_count < 1000) check_inkling(&m);  // the tiny checkpoint: the reference opens it quickly
    printf("test_model: %s composition ok (%s, %u applications, %zu matrices)\n", m.model_type, directory, c->run_count,
           c->matrix_count);
    model_close(&m);
}

int main(int argc, char **argv)
{
    if (argc != 2) { fputs("usage: test_model MODEL_DIR\n", stderr); return 2; }
    struct model m;
    model_open(&m, argv[1]);
    assert(!strcmp(m.model_type, "qwen2") && m.layers == 24 && m.width == 896 && m.hidden == 4864);
    assert(m.heads == 14 && m.kv_heads == 2 && m.head_dim == 64 && m.vocab == 151936 && m.tied_embeddings);
    assert(m.tensor_count == 290 && !m.experts);  // 24 x 12 + embedding + final norm, no lm_head
    const struct tensor *k = model_find(&m, ROLE_K, 23, -1), *bias = model_find(&m, ROLE_Q_BIAS, 0, -1);
    assert(k && k->rank == 2 && k->shape[0] == 128 && k->shape[1] == 896 && k->dtype == DTYPE_BF16);
    assert(bias && bias->shape[0] == 896 && !model_find(&m, ROLE_HEAD, -1, -1) && !model_find(&m, ROLE_Q_NORM, 0, -1));
    uint64_t parameters = 0;
    for (size_t i = 0; i < m.tensor_count; ++i) parameters += tensor_elements(m.tensors + i);
    assert(parameters == 494032768);
    const struct composition *c = m.composition;
    assert(c->block_count == 1 && c->run_count == 24 && c->matrix_count == 169 && !strcmp(c->matrices[0].label, "word"));
    assert(c->blocks[0].count == 6 && c->blocks[0].ops[1].tech == TECH_ATTENTION && c->blocks[0].ops[4].tech == TECH_FFN);
    assert(op_binding(c, c->blocks[0].ops + 1, 23, SLOT_K)->tensor == k);
    // Dynamic YaRN of plain RoPE: from the config's context, x4, plain below it.
    const struct attention_p *a = &c->blocks[0].ops[1].p.attention;
    assert(a->yarn_original == 32768 && a->yarn_factor == 4 && yarn_scale(a, 32768) == 1 && yarn_scale(a, 32769) == 2
           && yarn_scale(a, 65536) == 2 && yarn_scale(a, 65537) == 4 && yarn_scale(a, 131073) == 0);
    model_close(&m);
    // Against transformers 5.26's _compute_yarn_parameters on Qwen3-30B-A3B's config with the model card's
    // rope_scaling {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768} and factor 2
    // (float32 there: within 2e-7). Pairs 0-23 stay plain, 41-63 are divided by s, the ramp is between.
    const struct attention_p q3 = {.rope = ROPE_PLAIN, .theta = 1e6, .head_dim = 128, .yarn_original = 32768,
                                   .yarn_factor = 4, .beta_fast = 32, .beta_slow = 1, .yarn_truncate = true};
    static const struct { double s; unsigned pair; double frequency; } hf[] = {
        {2, 0, 1.0}, {2, 23, 0.006978305988013744}, {2, 24, 0.005458018742501736}, {2, 30, 0.0012228827690705657},
        {2, 40, 8.891397010302171e-05}, {2, 63, 6.204688816069392e-07}, {4, 24, 0.005375321488827467},
        {4, 30, 0.0010643609566614032}, {4, 41, 3.582531644497067e-05}, {4, 63, 3.102344408034696e-07}};
    for (size_t i = 0; i < sizeof(hf) / sizeof(*hf); ++i)
        assert(fabs(yarn_frequency(&q3, hf[i].s, hf[i].pair) / hf[i].frequency - 1) < 2e-7);
    assert(fabs(yarn_attention(2) - 1.0693147180559945) < 1e-15 && fabs(yarn_attention(4) - 1.138629436111989) < 1e-15);
    puts("test_model: ok");

    char parent[1024];
    snprintf(parent, sizeof(parent), "%s", argv[1]);
    const char *models = dirname(parent);
    static const char *const others[] = {"qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct", "tiny-qwen2", "tiny-llama", "tiny-qwen3", "tiny-qwen3moe",
                                         "tiny-inkling2", "qwen3-30b-a3b", "inkling-2-mini"};
    int missing = 0;
    for (size_t i = 0; i < sizeof(others) / sizeof(*others); ++i) {
        char *directory = path_join(models, others[i]), *config = path_join(directory, "config.json");
        if (file_exists(config)) check_composition(directory);
        else { fprintf(stderr, "test_model: SKIPPED (missing %s)\n", config); missing = 1; }
        free(directory), free(config);
    }
    return missing && (!getenv("MODELC_ALLOW_SKIP") || strcmp(getenv("MODELC_ALLOW_SKIP"), "1"));
}
