// FP32 reference for the fixed-loop text checkpoint with stacked experts (transformers 5.26 Inkling 2).
// One forward over whole rows, no cache: each loop pass's attention sees that pass's own keys and values, as the
// vendor's per-pass cache layers give. Several rows run as one batch: token-wise steps over all of them, attention and
// the short convolutions row by row (each row its own sequence from position 0).
#include "inkling.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../frontend/nvfp4.h"
#include "../quant/quant.h"
#include "../quant/sequential.h"
#include "interpret.h"

static const struct tensor *named(const struct model *m, bool required, const char *format, ...)
    __attribute__((format(printf, 3, 4)));
static const struct tensor *named(const struct model *m, bool required, const char *format, ...)
{
    char name[160];
    va_list args;
    va_start(args, format);
    vsnprintf(name, sizeof(name), format, args);
    va_end(args);
    const struct tensor *t = model_tensor(m, name);
    check(t || !required, "inkling: checkpoint lacks %s", name);
    return t;
}

// Set while inkling_open checks every layer: widen makes its checks (shape, dtype) and widens nothing.
static _Thread_local bool check_only;

// The tensor widened to FP32; it must hold rows x columns values (columns 1: a vector).
static float *widen(const struct tensor *t, size_t rows, size_t columns)
{
    check(tensor_elements(t) == rows * columns, "inkling: %s has %llu values, expected %zu x %zu", t->name,
          (unsigned long long)tensor_elements(t), rows, columns);
    if (check_only) {
        reference_widen(t, 0, 0, NULL);  // the dtype check alone
        return NULL;
    }
    float *out = checked_malloc(rows * columns * sizeof(float));
    reference_widen(t, 0, rows * columns, out);
    return out;
}

static struct matrix matrix(const struct tensor *t, size_t rows, size_t columns)
{
    return (struct matrix){widen(t, rows, columns), rows, columns, false};
}

static unsigned count(const struct json *object, const char *key, double fallback)
{
    const double value = json_number(object, key, fallback);
    check(value >= 0 && value <= 1e9 && value == (unsigned)value, "inkling: config.json: bad %s", key);
    return (unsigned)value;
}

size_t inkling_matrix_count(const struct model *m) { return 2 + (size_t)m->layers * INKLING_MATRICES; }
size_t inkling_matrix(unsigned layer, int slot) { return 1 + (size_t)layer * INKLING_MATRICES + (size_t)slot; }

void inkling_matrix_label(const struct model *m, size_t i, char label[16])
{
    static const char *const names[INKLING_MATRICES] = {"q", "k", "v", "gate", "o", "experts"};
    if (!i) snprintf(label, 16, "head");
    else if (i + 1 == inkling_matrix_count(m)) snprintf(label, 16, "embedding");
    else snprintf(label, 16, "%zu.%s", (i - 1) / INKLING_MATRICES, names[(i - 1) % INKLING_MATRICES]);
}

unsigned inkling_padded(const struct model *m) { return (m->expert_hidden + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP; }

static void read_config(struct inkling *k, struct model const *m, bool *full)
{
    char *path = path_join(m->directory, "config.json");
    char *text = read_text(path, NULL);
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root, "%s: %s", path, error);
    const struct json *c = json_get(root, "text_config"), *loop = json_get(c, "loop_config");
    check(c && loop, "%s: no text_config.loop_config", path);
    k->taps = count(c, "sconv_kernel_size", 4);
    k->d_rel = count(c, "d_rel", 0);
    k->window = count(c, "sliding_window_size", 0);
    k->block = count(c, "n_layers_per_attn_res_block", 0);
    k->loop_start = m->composition->loop.start;
    k->loop_end = m->composition->loop.end;
    k->passes = m->composition->loop.passes;
    k->rank = count(loop, "gate_rank", 0);
    k->unpadded = count(c, "unpadded_vocab_size", m->vocab);
    k->qk_clip = (float)json_number(c, "qk_l2_clip_threshold", 0);
    k->relative_clip = (float)json_number(c, "rel_l2_clip_threshold", 0);
    k->log_floor = (float)json_number(c, "log_scaling_n_floor", 0);
    k->log_alpha = (float)json_number(c, "log_scaling_alpha", 0);
    k->gate_cap = (float)json_number(c, "mlp_gate_softcap", 0);
    k->up_cap = (float)json_number(c, "mlp_up_softcap", 0);
    k->route_scale = (float)json_number(c, "route_scale", 1);
    k->logit_cap = (float)json_number(c, "final_logit_softcapping", 0);
    check(k->taps && k->d_rel && k->window && k->block && k->passes && k->rank && k->qk_clip > 0
          && k->relative_clip > 0 && k->log_floor > 0 && k->gate_cap > 0 && k->up_cap > 0 && k->logit_cap > 0,
          "%s: missing Inkling keys", path);
    check(k->loop_start > 0 && k->loop_start < k->loop_end && k->loop_end <= m->layers && k->loop_start % k->block == 0
          && k->loop_end % k->block == 0, "%s: loop layers must be whole attention-residual blocks", path);
    check(k->unpadded <= m->vocab, "%s: unpadded_vocab_size above vocab_size", path);
    check(!json_bool(c, "q_bias", false) && !json_bool(c, "o_bias", false) && json_bool(c, "use_gate_bias", true)
          && json_bool(c, "use_value_norm_no_gamma", true) && json_bool(c, "attn_res_normalize_values", true)
          && !strcmp(json_string(c, "scoring_func", "sigmoid"), "sigmoid") && !json_bool(loop, "is_varloop", false),
          "%s: an Inkling variant this reference does not implement", path);
    // layer_types as transformers reads it (default: every 6th layer full); local_layer_ids, when given, must agree.
    const struct json *types = json_get(c, "layer_types"), *local = json_get(c, "local_layer_ids");
    check(!types || (types->type == JSON_ARRAY && types->count == m->layers), "%s: bad layer_types", path);
    check(!local || local->type == JSON_ARRAY, "%s: bad local_layer_ids", path);
    for (unsigned l = 0; l < m->layers; ++l) {
        const char *type = types && types->items[l].type == JSON_STRING ? types->items[l].string : "";
        full[l] = types ? !strcmp(type, "hybrid") : (l + 1) % 6 == 0;
        check(!types || full[l] || !strcmp(type, "hybrid_sliding"), "%s: layer type %u", path, l);
        bool is_local = false;
        for (size_t i = 0; local && i < local->count; ++i) is_local |= local->items[i].number == l;
        check(!local || is_local != full[l], "%s: local_layer_ids disagrees with layer_types at %u", path, l);
    }
    for (unsigned l = 0; l < m->layers; ++l) {
        struct inkling_layer *y = k->layers + l;
        y->full = full[l];
        y->heads = count(c, y->full ? "num_attention_heads" : "swa_num_attention_heads", m->heads);
        y->kv_heads = count(c, y->full ? "num_key_value_heads" : "swa_num_key_value_heads", m->kv_heads);
        y->head_dim = count(c, y->full ? "head_dim" : "swa_head_dim", m->head_dim);
        y->extent = y->full ? count(c, "rel_extent", 0) : k->window;
        y->loop = l >= k->loop_start && l < k->loop_end;
        y->queries = l == 0 ? 0 : y->full ? 3 : 1;
        check(y->heads && y->kv_heads && y->heads % y->kv_heads == 0 && y->head_dim && y->extent,
              "%s: bad attention shape of layer %u", path, l);
        y->nvfp4 = named(m, true, "model.llm.layers.%u.mlp.experts.w13_weight", l)->dtype == DTYPE_U8;
    }
    json_free(root);
    free(text);
    free(path);
}

// Rows x columns of quantized matrix i (inkling_matrix order) widened from its codes, or NULL when not quantized.
static float *from_codes(const struct inkling *k, size_t i, size_t rows, size_t columns)
{
    if (!k->packed || !k->packed[i]) return NULL;
    float *out = checked_malloc(rows * columns * sizeof(float));
    struct rotation rotation = rotation_make(columns);
    unpack_matrix(k->packed[i], rows, columns, k->bits[i], &rotation, out);
    rotation_free(&rotation);
    return out;
}

// A quantizable matrix: from its codes once quantized, else from the checkpoint.
static struct matrix coded(const struct inkling *k, unsigned l, int slot, const struct tensor *t, size_t rows, size_t columns)
{
    float *values = from_codes(k, inkling_matrix(l, slot), rows, columns);
    return values ? (struct matrix){values, rows, columns, false} : matrix(t, rows, columns);
}

void inkling_layer_open(const struct inkling *k, unsigned l, struct inkling_layer *y)
{
    const struct model *m = k->model;
    *y = k->layers[l];
    const size_t W = m->width, E = m->experts, R = k->d_rel, T = k->taps, H = y->heads, KV = y->kv_heads;
    const size_t D = y->head_dim, C = KV * D;
    const char *P = "model.llm.";
    char p[64];
    snprintf(p, sizeof(p), "%slayers.%u.", P, l);
    if (l) y->attention_queries = widen(named(m, true, "%sattn_res.attn_queries.%u", P, l - 1), y->queries, W);
    y->mlp_query = widen(named(m, true, "%sattn_res.mlp_queries.%u", P, l), W, 1);
    if (y->full) {
        static const char *const QKV[3] = {"q", "k", "v"};
        for (int i = 0; i < 3; ++i) y->norm[i] = widen(named(m, true, "%s%s_input_norm.weight", p, QKV[i]), W, 1);
        y->k_conv = widen(named(m, true, "%sattn.k_sconv.static_w", p), T, C);
        y->v_conv = widen(named(m, true, "%sattn.v_sconv.static_w", p), T, C);
        y->k_dynamic = matrix(named(m, true, "%sattn.k_sconv.weight_proj", p), KV * T, W);
        y->v_dynamic = matrix(named(m, true, "%sattn.v_sconv.weight_proj", p), KV * T, W);
    } else {
        y->norm[0] = widen(named(m, true, "%sattn_norm.weight", p), W, 1);
        y->k_conv = widen(named(m, true, "%sattn.k_sconv.weight", p), C, T);
        y->v_conv = widen(named(m, true, "%sattn.v_sconv.weight", p), C, T);
    }
    y->mlp_norm = widen(named(m, true, "%smlp_norm.weight", p), W, 1);
    y->q = coded(k, l, INKLING_Q, named(m, true, "%sattn.wq_du.weight", p), H * D, W);
    y->k = coded(k, l, INKLING_K, named(m, true, "%sattn.wk_dv.weight", p), C, W);
    y->v = coded(k, l, INKLING_V, named(m, true, "%sattn.wv_dv.weight", p), C, W);
    y->q_scale = widen(named(m, true, "%sattn.q_l2_clip.scale", p), H, D);
    y->relative = matrix(named(m, true, "%sattn.wr_du.weight", p), H * R, W);
    y->relative_scale = widen(named(m, true, "%sattn.rel_l2_clip.scale", p), H, R);
    y->relative_proj = widen(named(m, true, "%sattn.rel_logits_proj.proj", p), R, y->extent);
    y->sink = matrix(named(m, true, "%sattn.attn_sink_proj.weight", p), H, W);
    y->gate = coded(k, l, INKLING_GATE, named(m, true, "%sattn.gate_attn.weight", p), H * D, W);
    y->o = coded(k, l, INKLING_O, named(m, true, "%sattn.wo_ud.weight", p), W, H * D);
    y->attention_conv = widen(named(m, true, "%sattn_sconv.weight", p), W, T);
    y->mlp_conv = widen(named(m, true, "%smlp_sconv.weight", p), W, T);
    y->router = matrix(named(m, true, "%smlp.gate.weight", p), E, W);
    if (k->routers && k->routers[l]) memcpy(y->router.data, k->routers[l], E * W * sizeof(float));
    y->router_bias = widen(named(m, true, "%smlp.gate.bias", p), E, 1);
    static const char *const GATES[4] = {"attn", "k", "v", "mlp"};
    for (int g = 0; y->loop && g < 4; ++g) {
        y->controller[g][0] = matrix(named(m, true, "%scontrollers.%s.down_weight", p, GATES[g]), k->rank, 2 * W);
        y->controller[g][1] = matrix(named(m, true, "%scontrollers.%s.forget_weight", p, GATES[g]), W, k->rank);
        y->controller[g][2] = matrix(named(m, true, "%scontrollers.%s.gain_weight", p, GATES[g]), W, k->rank);
    }
}

void inkling_layer_close(struct inkling_layer *y)
{
    float *own[] = {y->attention_queries, y->mlp_query, y->norm[0], y->norm[1], y->norm[2], y->mlp_norm, y->q.data,
                    y->k.data, y->v.data, y->relative.data, y->sink.data, y->gate.data, y->o.data, y->router.data,
                    y->k_dynamic.data, y->v_dynamic.data, y->q_scale, y->relative_scale, y->relative_proj,
                    y->router_bias, y->k_conv, y->v_conv, y->attention_conv, y->mlp_conv};
    for (size_t i = 0; i < sizeof(own) / sizeof(*own); ++i) free(own[i]);
    for (int g = 0; g < 4; ++g)
        for (int i = 0; i < 3; ++i) free(y->controller[g][i].data);
}

static void expert_weights(const struct inkling *k, unsigned l, unsigned e, float *gate_up, float *down, bool reclaim)
{
    const struct model *m = k->model;
    const size_t i = inkling_matrix(l, INKLING_EXPERTS);
    if (!k->packed || !k->packed[i]) {
        if (reclaim) stacked_expert_reclaim(m, l, e, gate_up, down);
        else stacked_expert(m, l, e, gate_up, down);
        return;
    }
    // gate (Fp x W) | up (Fp x W) | down (W x Fp): the first F rows of gate and up, the first F columns of down.
    const size_t W = m->width, F = m->expert_hidden, Fp = inkling_padded(m), E = m->experts;
    const unsigned *widths = k->expert_bits ? k->expert_bits + (size_t)l * E : NULL, bits = widths ? widths[e] : k->bits[i];
    check(bits != WIDTH_PRUNED, "inkling: expert %u of layer %u is pruned", e, l);
    const uint8_t *at = k->packed[i];
    for (unsigned j = 0; j < e; ++j) at += expert_bytes(m, widths ? widths[j] : k->bits[i]);
    float *values = checked_malloc(Fp * W * sizeof(float));
    struct rotation rotation = rotation_make(W);
    const unsigned gate = expert_gate_width(bits);
    const size_t gate_bytes = pack_bytes(Fp, W, gate);
    for (int which = 0; which < 2; ++which) {
        unpack_matrix(at + which * gate_bytes, Fp, W, gate, &rotation, values);
        memcpy(gate_up + which * F * W, values, F * W * sizeof(float));
    }
    rotation_free(&rotation);
    rotation = rotation_make(Fp);
    unpack_matrix(at + 2 * gate_bytes, W, Fp, expert_down_width(bits), &rotation, values);
    for (size_t r = 0; r < W; ++r) memcpy(down + r * F, values + r * Fp, F * sizeof(float));
    rotation_free(&rotation);
    free(values);
}

void inkling_expert_weights(const struct inkling *k, unsigned l, unsigned e, float *gate_up, float *down)
{
    expert_weights(k, l, e, gate_up, down, false);
}

void inkling_expert_weights_reclaim(const struct inkling *k, unsigned l, unsigned e, float *gate_up, float *down)
{
    expert_weights(k, l, e, gate_up, down, true);
}

void inkling_open(struct inkling *k, const struct model *m)
{
    const struct composition *c = m->composition;
    check(c && c->checkpoint_layout == CHECKPOINT_LOOPED_TEXT_V1 && m->roles_absent,
          "reference: expected fixed-loop text checkpoint weight layout");
    check(c->residual.kind == RESIDUAL_BLOCK_ATTENTION && c->layers == m->layers && c->width == m->width
          && c->vocab == m->vocab && m->experts && m->experts_per_token && m->expert_hidden,
          "reference: incompatible fixed-loop text composition");
    memset(k, 0, sizeof(*k));
    k->model = m;
    k->layers = checked_malloc(m->layers * sizeof(*k->layers));
    memset(k->layers, 0, m->layers * sizeof(*k->layers));
    bool *full = checked_malloc(m->layers * sizeof(bool));
    read_config(k, m, full);
    free(full);
    const size_t W = m->width;
    const char *P = "model.llm.";
    k->embedding = named(m, true, "%sembed.weight", P);
    check(k->embedding->dtype == DTYPE_BF16 && tensor_elements(k->embedding) == (size_t)m->vocab * W,
          "inkling: embedding is not BF16 vocab x width");
    k->embedding_norm = widen(named(m, true, "%sembed_norm.weight", P), W, 1);
    k->final_norm = widen(named(m, true, "%snorm.weight", P), W, 1);
    k->output_query = widen(named(m, true, "%sattn_res.output_query", P), W, 1);
    k->head = named(m, true, "%sunembed.weight", P);
    check(tensor_elements(k->head) == (size_t)m->vocab * W, "inkling: unembedding is not vocab x width");
    const size_t loops = k->loop_end - k->loop_start;
    float *queries = widen(named(m, true, "%smiddle_cycle_cross_pass_queries", P), 2 * loops, W);
    float *kv = widen(named(m, true, "%smiddle_cycle_cross_pass_kv_queries", P), 2 * loops, W);
    k->message_queries = checked_malloc(loops * 4 * W * sizeof(float));
    for (size_t i = 0; i < loops; ++i) {  // per loop layer: q, k, v, mlp (Inkling2LoopMergeMessageQueries)
        memcpy(k->message_queries + (4 * i + 0) * W, queries + (2 * i) * W, W * sizeof(float));
        memcpy(k->message_queries + (4 * i + 1) * W, kv + (2 * i) * W, 2 * W * sizeof(float));
        memcpy(k->message_queries + (4 * i + 3) * W, queries + (2 * i + 1) * W, W * sizeof(float));
    }
    free(queries), free(kv);
    check_only = true;  // every layer's weights present, so a bad checkpoint fails at open
    for (unsigned l = 0; l < m->layers; ++l) {
        struct inkling_layer y;
        inkling_layer_open(k, l, &y);
        inkling_layer_close(&y);
    }
    check_only = false;
    model_drop_pages(m);
}

void inkling_close(struct inkling *k)
{
    if (!k->model) return;
    free(k->layers), free(k->embedding_norm), free(k->final_norm), free(k->output_query), free(k->message_queries);
    memset(k, 0, sizeof(*k));
}

unsigned inkling_applications(const struct inkling *k)
{
    return k->model->composition->run_count;
}

unsigned inkling_layer_of(const struct inkling *k, unsigned a)
{
    check(a < inkling_applications(k), "inkling: invalid application %u", a);
    return k->model->composition->run[a].layer;
}

static float *buffer(size_t floats) { return checked_malloc(floats * sizeof(float)); }

static void release_codes(const struct inkling *k, size_t first, size_t count)
{
    const struct quantized_model *q = k->code_owner;
    if (!q || k->packed != q->packed) return;
    for (size_t i = first; i < first + count; ++i) quantized_release(q, i);
}

void inkling_quantize_input(float *x, size_t rows, size_t columns, bool nvfp4) { moe_quantize_input(x, rows, columns, nvfp4); }

// The embedding row of id in FP32: from its codes once quantized (the tile of 4 rows holding it).
static void embed_row(const struct inkling *k, uint32_t id, float *x)
{
    const struct model *m = k->model;
    const size_t W = m->width, i = inkling_matrix_count(m) - 1;
    if (k->packed && k->packed[i]) {
        struct rotation rotation = rotation_make(W);
        unpack_rows(k->packed[i], id, 1, W, k->bits[i], &rotation, x);
        rotation_free(&rotation);
        return;
    }
    const uint16_t *row = (const uint16_t *)k->embedding->data + (size_t)id * W;
    for (size_t c = 0; c < W; ++c) {
        uint32_t bits = (uint32_t)row[c] << 16;
        memcpy(x + c, &bits, sizeof(bits));
    }
}

void inkling_begin(const struct inkling *k, struct inkling_state *s, const uint32_t *ids, size_t rows, size_t L)
{
    const struct model *m = k->model;
    const size_t W = m->width, T = rows * L;
    struct carry *c = &s->carry;
    memset(s, 0, sizeof(*s));
    c->T = T, c->L = L;
    // A block and its saved loop states can have dozens of live T x W matrices. Keep the same GEMM shape.
    const size_t bytes = T * W * sizeof(float);
    if (memory_budget && bytes > memory_budget / 64) c->mapped_bytes = bytes;
    c->B = checked_malloc((m->layers + 2) * sizeof(*c->B));
    c->h = carry_buffer(c, W);
    for (size_t t = 0; t < T; ++t) {  // Inkling2LoopNormedEmbedding
        check(ids[t] < m->vocab, "inkling: token %u outside the vocabulary", ids[t]);
        embed_row(k, ids[t], c->h + t * W);
    }
    release_codes(k, inkling_matrix_count(m) - 1, 1);
    tech_rms(c->h, T, W, m->norm_eps, k->embedding_norm, c->h);
}

// inkling_layer as an application's weights, by the block's op order: the norms before the attention (q, k, v inputs),
// the MLP's after it; the first read and convolution the attention's, the second the MLP's.
static void inkling_slots(const struct inkling *k, const struct block *b, unsigned l, const struct inkling_layer *y,
                          struct matrix *slot)
{
    const size_t W = k->model->width;
    unsigned norms = 0, reads = 0, convs = 0;
    bool after = false;
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        struct matrix *x = slot + o->first - slot_first[o->tech];  // indexed by enum slot
        switch (o->tech) {
        case TECH_NORM:
            if (!x[SLOT_NORM_WEIGHT].data) x[SLOT_NORM_WEIGHT] = (struct matrix){after ? y->mlp_norm : y->norm[norms++], W, 1, false};
            break;
        case TECH_ATTENTION:
            after = true;
            x[SLOT_Q] = y->q, x[SLOT_K] = y->k, x[SLOT_V] = y->v, x[SLOT_O] = y->o, x[SLOT_GATE] = y->gate;
            x[SLOT_SINK] = y->sink, x[SLOT_RELATIVE] = y->relative, x[SLOT_K_DYNAMIC] = y->k_dynamic;
            x[SLOT_V_DYNAMIC] = y->v_dynamic;
            x[SLOT_Q_SCALE].data = y->q_scale, x[SLOT_RELATIVE_SCALE].data = y->relative_scale;
            x[SLOT_RELATIVE_PROJ].data = y->relative_proj, x[SLOT_K_CONV].data = y->k_conv, x[SLOT_V_CONV].data = y->v_conv;
            break;
        case TECH_READ:
            x[SLOT_READ_QUERIES] = reads++ ? (struct matrix){y->mlp_query, 1, W, false} : (struct matrix){y->attention_queries, y->queries, W, false};
            break;
        case TECH_CONV: x[SLOT_CONV_WEIGHT].data = convs++ ? y->mlp_conv : y->attention_conv; break;
        case TECH_MOE: x[SLOT_ROUTER] = y->router, x[SLOT_ROUTER_BIAS].data = y->router_bias; break;
        case TECH_MESSAGE:
            for (int j = 0; j < 3; ++j) x[SLOT_MESSAGE_DOWN + j] = y->controller[o->p.message.index][j];
            x[SLOT_MESSAGE_QUERY].data = k->message_queries + ((l - k->loop_start) * 4 + o->p.message.index) * W;
            break;
        default: break;
        }
    }
}

struct retained_experts {
    float *buffer[INKLING_RETAINED_EXPERTS];
    unsigned id[INKLING_RETAINED_EXPERTS], slots, used;
    bool second_batch;
    struct inkling_batch_stats stats;
    pthread_mutex_t lock;  // the experts of one MoE are fetched by several workers at once
};

struct expert_source { const struct inkling *k; unsigned layer; struct retained_experts *retained; };

size_t inkling_expert_widening_bytes(const struct inkling *k)
{
    const size_t W = k->model->width, F = k->model->expert_hidden;
    return W > SIZE_MAX / 3 / sizeof(float) / F ? SIZE_MAX : 3 * F * W * sizeof(float);
}

static struct matrix expert(const void *context, unsigned e, int which, float *into)
{
    const struct expert_source *x = context;
    const size_t W = x->k->model->width, F = x->k->model->expert_hidden;
    check(which == 3, "inkling: experts widen gate | up and down together");
    struct retained_experts *r = x->retained;
    if (r) {
        float *held = NULL;
        pthread_mutex_lock(&r->lock);
        if (r->second_batch) {
            for (unsigned j = 0; j < r->used && !held; ++j)
                if (r->id[j] == e) held = r->buffer[j];
        } else if (r->used < r->slots) {
            into = r->buffer[r->used];
            r->id[r->used++] = e;
        }
        if (held) ++r->stats.expert_hits;
        else ++r->stats.expert_widens;
        pthread_mutex_unlock(&r->lock);
        if (held) return (struct matrix){held, 2 * F, W, false};
    }
    inkling_expert_weights(x->k, x->layer, e, into, into + 2 * F * W);
    return (struct matrix){into, 2 * F, W, false};
}

static void copy_feature(uint16_t *feature, size_t stride, const float *hidden, size_t rows, size_t width)
{
    for (size_t t = 0; t < rows; ++t)
        for (size_t j = 0; j < width; ++j) feature[t * stride + j] = bfloat16_bits(hidden[t * width + j]);
}

static void apply_visit(const struct inkling *k, struct inkling_state *s, const struct application *a, const struct inkling_layer *y,
                        const struct inkling_taps *taps, uint16_t *feature, size_t stride, struct retained_experts *retained)
{
    const struct composition *c = k->model->composition;
    const unsigned l = a->layer;
    check(!a->pass || a->pass == s->carry.pass + 1, "inkling: layer %u out of order in pass %u", l, a->pass);
    if (feature) {
        const float *input = a->control & CONTROL_RESTART ? s->carry.pre_h : s->carry.h;
        copy_feature(feature, stride, input, s->carry.T, c->width);
    }
    struct matrix *slot = calloc(c->blocks[0].bindings, sizeof(*slot));
    check(slot, "out of memory");
    inkling_slots(k, c->blocks + a->block, l, y, slot);
    const struct expert_source source = {k, l, retained};
    const struct interpret_taps t = {.tap = taps ? taps->tap : NULL, .route = taps ? taps->route : NULL,
                                     .context = taps ? taps->context : NULL};
    const unsigned *widths = k->packed && k->packed[inkling_matrix(l, INKLING_EXPERTS)] && k->expert_bits
                             ? k->expert_bits + (size_t)l * k->model->experts : NULL;
    interpret_application(c, a, &(struct layer_weights){.slot = slot, .expert = expert, .context = &source, .widths = widths}, &s->carry, &t, k->vendor);
    free(slot);
    release_codes(k, inkling_matrix(l, INKLING_Q), INKLING_MATRICES);
}

void inkling_apply(const struct inkling *k, struct inkling_state *s, const struct application *a, const struct inkling_layer *y,
                   const struct inkling_taps *taps)
{
    apply_visit(k, s, a, y, taps, NULL, 0, NULL);
}

float *inkling_finish(const struct inkling *k, struct inkling_state *s)
{
    const struct model *m = k->model;
    struct carry *c = &s->carry;
    const size_t W = m->width, T = c->T;
    float *final = buffer(T * W);
    c->B[c->n] = c->h;
    tech_attention_residual((const float *const *)c->B, c->n + 1, k->output_query, 1, T, W, &final);  // then the norm
    tech_rms(final, T, W, m->norm_eps, k->final_norm, final);
    inkling_state_free(k, s);
    return final;
}

void inkling_state_copy(const struct inkling *k, struct inkling_state *to, const struct inkling_state *from)
{
    carry_copy(&to->carry, &from->carry, k->model->width, k->model->layers);
}

void inkling_state_free(const struct inkling *k, struct inkling_state *s)
{
    (void)k;
    carry_free(&s->carry);
}

static float *forward(const struct inkling *k, const uint32_t *ids, size_t T, float *states,
                      const unsigned *visits, size_t taps, uint16_t *features)
{
    const struct composition *c = k->model->composition;
    const size_t W = k->model->width, applications = c->run_count;
    size_t tap = 0;
    struct inkling_state s;
    inkling_begin(k, &s, ids, 1, T);
    for (unsigned a = 0; a < applications; ++a) {
        const struct application *visit = c->run + a;
        struct inkling_layer y;
        inkling_layer_open(k, visit->layer, &y);
        uint16_t *feature = tap < taps && a == visits[tap] ? features + tap++ * W : NULL;
        apply_visit(k, &s, visit, &y, NULL, feature, taps * W, NULL);
        inkling_layer_close(&y);
        model_drop_pages(k->model);  // the checkpoint pages this application read stop counting against the process
        if (states) memcpy(states + a * T * W, s.carry.h, T * W * sizeof(float));
    }
    check(s.carry.pass == k->passes, "inkling: %u passes", s.carry.pass);
    float *final = inkling_finish(k, &s);
    if (tap < taps && visits[tap] == applications) copy_feature(features + tap * W, taps * W, final, T, W);
    return final;
}

float *inkling_forward(const struct inkling *k, const uint32_t *ids, size_t T, float *states)
{
    return forward(k, ids, T, states, NULL, 0, NULL);
}

float *inkling_dspark_features(const struct inkling *k, const uint32_t *ids, size_t T, const unsigned *visits,
                               size_t taps, uint16_t *features)
{
    check(T && taps && features && visits, "DSpark: empty target feature request");
    const unsigned applications = inkling_applications(k);
    for (size_t i = 0; i < taps; ++i)
        check(visits[i] <= applications && (!i || visits[i - 1] < visits[i]), "DSpark: invalid target visit %u", visits[i]);
    return forward(k, ids, T, NULL, visits, taps, features);
}

struct inkling_batch_stats inkling_rows_batches(const struct inkling *k, const uint32_t *const ids[2], size_t rows,
                                                size_t L, unsigned expert_slots, float *hidden[2])
{
    const struct composition *c = k->model->composition;
    const unsigned batches = ids[1] ? 2 : 1;
    struct retained_experts retained = {.lock = PTHREAD_MUTEX_INITIALIZER};
    const size_t bytes = inkling_expert_widening_bytes(k);
    if (batches == 2 && bytes != SIZE_MAX)
        while (retained.slots < expert_slots && retained.slots < INKLING_RETAINED_EXPERTS) {
            float *buffer = malloc(bytes);
            if (!buffer) break;
            retained.buffer[retained.slots++] = buffer;
        }
    struct inkling_state s[2];
    inkling_begin(k, s, ids[0], rows, L);
    if (batches == 2) {
        model_drop_pages(k->model);  // the first batch's embedding pages are no longer needed
        inkling_begin(k, s + 1, ids[1], rows, L);
    }
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct application *visit = c->run + a;
        struct inkling_layer y;
        inkling_layer_open(k, visit->layer, &y);
        ++retained.stats.layer_opens;
        retained.used = 0, retained.second_batch = false;
        apply_visit(k, s, visit, &y, NULL, NULL, 0, &retained);
        if (batches == 2) {
            // Drop checkpoint pages after each application, as in the one-batch path. Keep only the FP32 layer.
            model_drop_pages(k->model);
            retained.second_batch = true;
            apply_visit(k, s + 1, visit, &y, NULL, NULL, 0, &retained);
        }
        inkling_layer_close(&y);
        model_drop_pages(k->model);
    }
    for (unsigned i = 0; i < retained.slots; ++i) free(retained.buffer[i]);
    for (unsigned i = 0; i < batches; ++i) hidden[i] = inkling_finish(k, s + i);
    return retained.stats;
}

float *inkling_rows(const struct inkling *k, const uint32_t *ids, size_t rows, size_t L)
{
    float *hidden[2];
    inkling_rows_batches(k, (const uint32_t *const[2]){ids, NULL}, rows, L, 0, hidden);
    return hidden[0];
}

size_t inkling_head_tile_rows(size_t remaining)
{
    if (remaining <= INKLING_HEAD_BLOCK) return remaining;
    // Keep the tail out of Accelerate's narrow-matrix kernel, which can round differently.
    return remaining < INKLING_HEAD_BLOCK + INKLING_HEAD_BLOCK / 2 ? INKLING_HEAD_BLOCK / 2 : INKLING_HEAD_BLOCK;
}

void inkling_head_rows(const struct inkling *k, size_t first, size_t count, float *w)
{
    const size_t W = k->model->width;
    check(first <= k->unpadded && count <= k->unpadded - first, "inkling: invalid readout rows");
    if (k->packed && k->packed[0]) {
        struct rotation rotation = rotation_make(W);
        unpack_rows(k->packed[0], first, count, W, k->bits[0], &rotation, w);
        rotation_free(&rotation);
    } else {
        reference_widen(k->head, first * W, count * W, w);
    }
}

void inkling_head(const struct inkling *k, float *w)
{
    inkling_head_rows(k, 0, k->unpadded, w);
    if (!k->packed || !k->packed[0]) model_drop_pages(k->model);
    inkling_release_head(k);
}

void inkling_release_head(const struct inkling *k)
{
    release_codes(k, 0, 1);
}

// Rows [first, first + count) of the unembedding in FP32 times hidden (T x W): logits (T x count), softcapped.
static void head_block(const struct inkling *k, const float *hidden, size_t T, size_t first, size_t count, float *w,
                       float *logits)
{
    inkling_head_rows(k, first, count, w);
    tech_linear(hidden, T, &(struct matrix){w, count, k->model->width, false}, NULL, logits);
    for (size_t i = 0; i < T * count; ++i) logits[i] = tanhf(logits[i] / k->logit_cap) * k->logit_cap;
}

void inkling_logits(const struct inkling *k, const float *hidden, size_t T, float *logits)
{
    const size_t W = k->model->width, V = k->unpadded;
    float *w = buffer(INKLING_HEAD_BLOCK * W), *block = buffer(T * INKLING_HEAD_BLOCK);
    for (size_t first = 0; first < V; first += INKLING_HEAD_BLOCK) {
        const size_t count = V - first < INKLING_HEAD_BLOCK ? V - first : INKLING_HEAD_BLOCK;
        head_block(k, hidden, T, first, count, w, block);
        for (size_t t = 0; t < T; ++t) memcpy(logits + t * V + first, block + t * count, count * sizeof(float));
    }
    inkling_release_head(k);
    free(w), free(block);
}

// Over the unpadded vocabulary in blocks, per position: the running maximum (argmax: the first), the sum of exp(logit -
// maximum) in double, and the next token's logit.
struct score inkling_score(const struct inkling *k, const uint32_t *ids, size_t count)
{
    struct score score = {0, 0, 0, 0};
    if (count < 2) return score;
    const size_t W = k->model->width, V = k->unpadded, T = count - 1;
    float *hidden = inkling_forward(k, ids, T, NULL), *w = buffer(INKLING_HEAD_BLOCK * W), *block = buffer(T * INKLING_HEAD_BLOCK);
    float *peak = buffer(T), *target = buffer(T);
    double *total = checked_malloc(T * sizeof(double));
    size_t *best = checked_malloc(T * sizeof(size_t));
    for (size_t t = 0; t < T; ++t) {
        check(ids[t + 1] < V, "inkling: token %u outside the unpadded vocabulary", ids[t + 1]);
        peak[t] = -INFINITY, total[t] = 0, best[t] = 0;
    }
    for (size_t first = 0; first < V; first += INKLING_HEAD_BLOCK) {
        const size_t n = V - first < INKLING_HEAD_BLOCK ? V - first : INKLING_HEAD_BLOCK;
        head_block(k, hidden, T, first, n, w, block);
        for (size_t t = 0; t < T; ++t) {
            const float *row = block + t * n;
            for (size_t v = 0; v < n; ++v) {
                if (row[v] > peak[t]) total[t] *= exp((double)peak[t] - row[v]), peak[t] = row[v], best[t] = first + v;
                total[t] += exp((double)row[v] - peak[t]);
            }
            if (ids[t + 1] >= first && ids[t + 1] < first + n) target[t] = row[ids[t + 1] - first];
        }
    }
    inkling_release_head(k);
    for (size_t t = 0; t < T; ++t) {
        score.nll += peak[t] + log(total[t]) - target[t];
        score.hits += best[t] == ids[t + 1];
        ++score.tokens;
    }
    free(hidden), free(w), free(block), free(peak), free(target), free(total), free(best);
    return score;
}
