// compose(): a model's recipe (recipes.c) applied to its config.json and its tensors. Generic: every family-specific
// fact comes from the recipe; this file only reads config keys, binds tensor names and checks shapes.
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/json.h"
#include "../ir/model.h"
#include "recipes.h"
#include "../../runtime/tech/kv_head_formats.h"

const enum slot slot_first[TECH_COUNT + 1] = {
    [TECH_EMBED] = SLOT_EMBED_WEIGHT, [TECH_NORM] = SLOT_NORM_WEIGHT, [TECH_ATTENTION] = SLOT_Q,
    [TECH_CONV] = SLOT_CONV_WEIGHT, [TECH_FFN] = SLOT_FFN_GATE, [TECH_MOE] = SLOT_ROUTER,
    [TECH_READ] = SLOT_READ_QUERIES, [TECH_WRITE] = SLOT_WRITE_NONE, [TECH_MESSAGE] = SLOT_MESSAGE_DOWN,
    [TECH_UNEMBED] = SLOT_UNEMBED_WEIGHT, [TECH_HYPER_READ] = SLOT_HYPER_NORM,
    [TECH_HYPER_WRITE] = SLOT_HYPER_WRITE_NONE, [TECH_DELTANET] = SLOT_DELTA_QKV,
    [TECH_NGRAM] = SLOT_NGRAM_KEY, [TECH_STREAM_READ] = SLOT_STREAM_READ_LOGIT,
    [TECH_STREAM_WRITE] = SLOT_STREAM_WRITE_LOGIT, [TECH_COUNT] = SLOT_COUNT,
};

const char *tech_name(enum tech t)
{
    static const char *const names[TECH_COUNT] = {"embed", "norm", "attention", "conv", "ffn", "moe", "read", "write",
                                                  "message", "unembed", "hyper_read", "hyper_write", "deltanet", "ngram",
                                                  "stream_read", "stream_write"};
    return names[t];
}

const char *slot_label(enum slot s)
{
    static const char *const names[SLOT_COUNT] = {
        "weight", "weight", "q", "k", "v", "o", "q_bias", "k_bias", "v_bias", "o_bias", "q_norm", "k_norm", "gate",
        "sink", "relative", "q_scale", "relative_scale", "relative_proj", "k_conv", "v_conv", "k_dynamic", "v_dynamic",
        "index_qk", "index_q_norm", "index_k_norm", "index_q", "index_k", "index_weights", "index_q_bias", "index_k_bias",
        "weight", "gate", "up", "down", "router", "router_bias", "expert_gate", "expert_up", "expert_down",
        "expert_gate_up", "shared_gate", "shared_up", "shared_down", "shared_expert_gate", "latent_down", "latent_norm",
        "latent_up", "queries", "-", "down", "forget", "gain", "query", "weight", "norm", "down", "up", "inject", "-",
        "qkv", "z", "beta", "decay", "conv", "a_log", "dt_bias", "norm", "out", "q", "k", "v", "q_conv", "k_conv", "v_conv",
        "key", "value", "key_norm", "query_norm", "conv_norm", "conv", "read", "norm", "write", "retention"};
    return names[s];
}

double rope_frequency(const struct attention_p *a, unsigned i)
{
    const double base = pow(a->theta, -2.0 * i / rotary_dimensions(a));
    if (a->rope == ROPE_SCALED_LINEAR) return base / a->factor;
    if (a->rope != ROPE_SCALED_BANDS) return base;
    // Banded: long wavelengths slowed by the factor, short ones kept, a smooth blend between.
    const double wavelength = 2 * M_PI / base, low = a->original / a->low, high = a->original / a->high;
    if (wavelength < high) return base;
    if (wavelength > low) return base / a->factor;
    const double smooth = (a->original / wavelength - a->low) / (a->high - a->low);
    return (1 - smooth) * base / a->factor + smooth * base;
}

double yarn_frequency(const struct attention_p *a, double s, unsigned i)
{
    // transformers: find_correction_range(beta_fast, beta_slow) over the original context, linear_ramp_factor, then
    // interpolation (base / s) where the ramp is 1 and extrapolation (base) where it is 0.
    const double dim = rotary_dimensions(a), base = pow(a->theta, -2.0 * i / dim);
    double low = dim * log(a->yarn_original / (a->beta_fast * 2 * M_PI)) / (2 * log(a->theta));
    double high = dim * log(a->yarn_original / (a->beta_slow * 2 * M_PI)) / (2 * log(a->theta));
    if (a->yarn_truncate) low = floor(low), high = ceil(high);
    low = fmax(low, 0), high = fmin(high, dim - 1);
    if (low == high) high += 0.001;
    const double ramp = fmin(fmax((i - low) / (high - low), 0), 1);
    return base / s * ramp + base * (1 - ramp);
}

double yarn_attention(double s) { return s <= 1 ? 1 : 0.1 * log(s) + 1; }

double yarn_scale(const struct attention_p *a, size_t end)
{
    if (!a->yarn_original) return 0;
    if (end <= a->yarn_original) return 1;
    for (double s = 2;; s *= 2) {
        const double scale = s < a->yarn_factor ? s : a->yarn_factor;
        if (end <= scale * a->yarn_original) return scale;
        if (scale == a->yarn_factor) return 0;
    }
}

const struct json *rope_scaling(const struct json *config)
{
    static struct json *forced;
    const char *text = getenv("MODELC_ROPE_SCALING"), *error = NULL;
    if (text && !forced) check((forced = json_parse(text, &error)) && forced->type == JSON_OBJECT, "MODELC_ROPE_SCALING: %s",
                               error ? error : "not a JSON object");
    const struct json *s = text ? forced : json_get(config, "rope_scaling");
    return s && s->type == JSON_OBJECT ? s : NULL;
}

// The member at a '.'-separated path, or NULL.
static const struct json *member(const struct json *object, const char *path)
{
    char key[64];
    for (const char *dot; object && (dot = strchr(path, '.')); path = dot + 1) {
        snprintf(key, sizeof(key), "%.*s", (int)(dot - path), path);
        object = json_get(object, key);
    }
    return object ? json_get(object, path) : NULL;
}

static void read_fields(const struct recipe *r, const struct json *root, double *v, bool *given)
{
    for (const struct recipe_key *k = r->keys; k < r->keys + 48 && (k->keys || k->fallback); ++k) {
        v[k->field] = k->fallback, given[k->field] = !!k->keys;
        bool found = false;
        for (const char *key = k->keys; key && *key && !found;) {
            const char *bar = strchr(key, '|');
            char name[64];
            snprintf(name, sizeof(name), "%.*s", (int)(bar ? bar - key : (long)strlen(key)), key);
            const struct json *j = member(root, name);
            if (j && j->type == JSON_NUMBER) v[k->field] = j->number, found = true;
            else if (j && j->type == JSON_BOOL) v[k->field] = j->boolean, found = true;
            else check(!j || j->type == JSON_NULL, "config.json: %s is not a number", name);
            key = bar ? bar + 1 : "";
        }
        given[k->field] = found;
    }
    // The generic defaults (recipes.h).
    static const enum field from[][2] = {{F_KV_HEADS, F_HEADS}, {F_LOCAL_HEADS, F_HEADS}, {F_LOCAL_KV_HEADS, F_KV_HEADS},
                                         {F_EXPERT_HIDDEN, F_HIDDEN}, {F_READOUT, F_VOCAB}, {F_LOCAL_EXTENT, F_WINDOW}};
    for (size_t i = 0; i < sizeof(from) / sizeof(*from); ++i)
        if (!given[from[i][0]]) v[from[i][0]] = v[from[i][1]];
    if (!given[F_HEAD_DIM] && v[F_HEADS]) v[F_HEAD_DIM] = floor(v[F_WIDTH] / v[F_HEADS]);
    if (!given[F_LOCAL_HEAD_DIM]) v[F_LOCAL_HEAD_DIM] = v[F_HEAD_DIM];
}

static unsigned count_of(const double *v, enum field f)
{
    check(v[f] >= 0 && v[f] <= 1e9 && v[f] == (unsigned)v[f], "config.json: bad value %g (field %d)", v[f], f);
    return (unsigned)v[f];
}

// Plain RoPE gets dynamic YaRN: from the config's context with factor 4 and transformers' defaults unless the
// rope_scaling is "yarn", whose original context, factor and betas then apply (dynamically, not from token 0).
static struct attention_p rope_of(const struct json *root, unsigned context)
{
    struct attention_p a = {.rope = ROPE_PLAIN, .factor = 1, .yarn_original = context, .yarn_factor = 4, .beta_fast = 32,
                            .beta_slow = 1, .yarn_truncate = true};
    const struct json *s = rope_scaling(root);
    if (!s) return a;
    const char *type = json_string(s, "rope_type", json_string(s, "type", "default"));
    a.factor = json_number(s, "factor", 1);
    if (!strcmp(type, "yarn")) {
        a.factor = 1, a.yarn_factor = json_number(s, "factor", 0);
        a.yarn_original = json_number(s, "original_max_position_embeddings", context);
        a.beta_fast = json_number(s, "beta_fast", 32), a.beta_slow = json_number(s, "beta_slow", 1);
        a.yarn_truncate = json_bool(s, "truncate", true);
        check(a.yarn_factor > 1 && a.yarn_original >= 1 && a.beta_fast > a.beta_slow && a.beta_slow > 0,
              "config.json: yarn rope_scaling needs factor > 1, original_max_position_embeddings and beta_fast > beta_slow > 0");
        // Fixed attention factors are for static YaRN at one factor; the dynamic scales take 0.1 ln s + 1.
        check(!json_get(s, "attention_factor") && !json_get(s, "mscale") && !json_get(s, "mscale_all_dim"),
              "config.json: yarn with attention_factor or mscale is not supported (dynamic YaRN derives it per scale)");
        return a;
    }
    a.yarn_original = 0;
    if (!strcmp(type, "linear")) a.rope = ROPE_SCALED_LINEAR;
    else if (!strcmp(type, rope_banded)) {
        a.rope = ROPE_SCALED_BANDS;
        a.low = json_number(s, "low_freq_factor", 1), a.high = json_number(s, "high_freq_factor", 4);
        a.original = json_number(s, "original_max_position_embeddings", 8192);
        check(a.high > a.low, "config.json: banded rope_scaling needs high_freq_factor > low_freq_factor");
    } else {
        check(!strcmp(type, "default"), "config.json: unsupported rope_scaling type %s", type);
        a.yarn_original = context;
    }
    check(a.factor > 0, "config.json: invalid rope_scaling factor");
    return a;
}

static struct op make_op(const struct recipe_op *r, const double *v, const struct attention_p *rope)
{
    struct op o = {.tech = r->tech, .label = r->label};
    memcpy(o.in, r->in, 3), memcpy(o.out, r->out, 3);
    const bool local = r->flags & OP_LOCAL;
    const enum activation activation = r->flags & OP_RELU2 ? ACT_RELU2_TANH : ACT_SWIGLU;
    const float clamp = activation == ACT_RELU2_TANH ? (float)v[F_ACT_CLAMP] : 0;
    check(activation == ACT_SWIGLU || clamp > 0, "config.json: the squared ReLU needs a positive clamp scale");
    switch (r->tech) {
    case TECH_NORM: o.p.norm.eps = (float)v[F_EPS]; break;
    case TECH_ATTENTION: {
        struct attention_p *a = &o.p.attention;
        *a = *rope;
        if (r->flags & OP_NO_ROPE) a->rope = ROPE_NONE, a->yarn_original = 0;
        if (r->flags & OP_FIXED_ROPE) a->yarn_original = 0;
        a->theta = v[F_THETA];
        a->heads = count_of(v, local ? F_LOCAL_HEADS : F_HEADS), a->kv_heads = count_of(v, local ? F_LOCAL_KV_HEADS : F_KV_HEADS);
        a->head_dim = count_of(v, local ? F_LOCAL_HEAD_DIM : F_HEAD_DIM);
        a->inputs = r->flags & OP_THREE ? 3 : 1, a->window = local ? count_of(v, F_WINDOW) : 0;
        a->taps = count_of(v, F_TAPS), a->d_rel = count_of(v, F_D_REL);
        a->extent = count_of(v, local ? F_LOCAL_EXTENT : F_EXTENT);
        a->qk_clip = (float)v[F_QK_CLIP], a->relative_clip = (float)v[F_REL_CLIP];
        if (r->flags & OP_LOG_SCALE) a->log_floor = (float)v[F_LOG_FLOOR], a->log_alpha = (float)v[F_LOG_ALPHA];
        a->eps = (float)v[F_EPS], a->value_norm = r->flags & OP_VALUE_NORM;
        check(a->heads && a->kv_heads && a->head_dim && a->heads % a->kv_heads == 0, "config.json: bad attention shape");
        const double fraction = v[F_ROTARY_FRACTION];
        if (fraction) {
            check(a->rope != ROPE_NONE && fraction > 0 && fraction <= 1, "config.json: bad rotary prefix");
            a->rotary_dim = (unsigned)(fraction * a->head_dim);
            check(a->rotary_dim && a->rotary_dim % 2 == 0, "config.json: bad rotary dimension");
        }
        a->qk_norm_offset = r->flags & OP_QK_NORM_OFFSET;
        a->q_gate_packed = r->flags & OP_PACKED_Q_GATE;
        if ((r->flags & OP_QSA) && v[F_QSA_CONTEXT] && (r->flags & OP_INDEX_LAYER_NORM)) {
            a->index_heads = count_of(v, F_QSA_HEADS), a->index_dim = count_of(v, F_QSA_DIM);
            a->index_group = count_of(v, F_QSA_GROUP), a->index_budget = count_of(v, F_DENSE_INDEX_LIMIT);
            a->index_layer_norm = true, a->index_eps = (float)v[F_INDEX_EPS];
            check(count_of(v, F_QSA_KV_HEADS) == 1 && a->index_heads && a->index_dim && a->index_group == 1
                  && a->index_budget && a->index_budget <= QSA_MAX_CONTEXT && a->index_eps > 0 && a->rope == ROPE_NONE
                  && !a->window && a->inputs == 1,
                  "config.json: unsupported sparse attention geometry");
        } else if ((r->flags & OP_QSA) && v[F_QSA_CONTEXT]) {
            a->index_heads = count_of(v, F_QSA_HEADS), a->index_dim = count_of(v, F_QSA_DIM);
            a->index_group = count_of(v, F_QSA_GROUP), a->index_budget = count_of(v, F_DENSE_INDEX_LIMIT);
            check(count_of(v, F_QSA_KV_HEADS) == 1 && a->index_heads && a->index_dim >= rotary_dimensions(a) && !(a->index_dim % 4)
                  && a->index_group && a->index_group <= (unsigned)v[F_QSA_CONTEXT] && a->index_budget >= a->index_group && !(a->index_budget % a->index_group)
                  && a->index_budget <= QSA_MAX_CONTEXT
                  && (a->index_heads + 1ull) * a->index_dim <= INT_MAX
                  && (a->index_heads + 1ull) * a->index_dim <= ((uint64_t)a->heads + a->kv_heads) * a->head_dim
                  && a->rope == ROPE_PLAIN && !a->yarn_original && !a->window && a->inputs == 1,
                  "config.json: unsupported sparse attention geometry");
        }
        break;
    }
    case TECH_CONV: o.p.conv = (struct conv_p){count_of(v, F_WIDTH), count_of(v, F_TAPS)}; break;
    case TECH_FFN:
        o.p.ffn = (struct ffn_p){count_of(v, F_HIDDEN), activation, clamp};
        break;
    case TECH_MOE:
        o.p.moe = (struct moe_p){count_of(v, F_EXPERTS), count_of(v, F_TOP_K), count_of(v, F_EXPERT_HIDDEN),
                                 count_of(v, F_SHARED_HIDDEN), r->flags & OP_SIGMOID ? SCORE_SIGMOID : SCORE_SOFTMAX,
                                 v[F_RENORMALIZE] != 0, (float)v[F_ROUTE_SCALE], (float)v[F_GATE_CAP], (float)v[F_UP_CAP],
                                 r->flags & OP_SHARED_GATE, activation, clamp, count_of(v, F_LATENT), (float)v[F_EPS]};
        check(o.p.moe.experts && o.p.moe.top_k && o.p.moe.top_k <= o.p.moe.experts, "config.json: bad experts");
        break;
    case TECH_NGRAM:
        o.p.ngram = (struct ngram_injection_p){count_of(v, F_NGRAM_EMBED), count_of(v, F_NGRAM_TAPS), count_of(v, F_NGRAM_DILATION),
                                    (float)v[F_EPS]};
        if (!o.p.ngram.embed) o.p.ngram.embed = count_of(v, F_WIDTH);
        check(o.p.ngram.embed && o.p.ngram.taps && o.p.ngram.dilation, "config.json: invalid n-gram injection dimensions");
        break;
    case TECH_READ: o.p.read.queries = r->n; break;
    case TECH_WRITE: o.p.write.partial = r->flags & OP_PARTIAL; break;
    case TECH_MESSAGE: o.p.message = (struct message_p){count_of(v, F_RANK), r->n, (float)v[F_EPS]}; break;
    case TECH_HYPER_READ: case TECH_HYPER_WRITE:
        o.p.hyper = (struct hyper_connection_p){count_of(v, F_HYPER_STREAMS), count_of(v, F_HYPER_RANK), (float)v[F_EPS]};
        check(o.p.hyper.streams && o.p.hyper.rank && (uint64_t)o.p.hyper.streams * count_of(v, F_WIDTH) <= UINT32_MAX,
              "config.json: bad hyper-connection shape");
        break;
    case TECH_DELTANET: {
        struct delta_p *d = &o.p.delta;
        *d = (struct delta_p){count_of(v, F_DELTA_HEADS), count_of(v, F_DELTA_VALUE_HEADS), count_of(v, F_DELTA_KEY_WIDTH),
                              count_of(v, F_DELTA_VALUE_WIDTH), count_of(v, F_DELTA_TAPS), (float)v[F_EPS],
                              r->flags & OP_SIGMOID, v[F_DELTA_UPDATES] ? count_of(v, F_DELTA_UPDATES) : 1,
                              r->flags & OP_GATE_FIRST};
        check(d->qk_heads && d->v_heads && d->key_width && d->value_width && d->taps && d->v_heads % d->qk_heads == 0
              && d->updates && d->updates <= 16
              && (1ull + d->updates) * d->qk_heads * d->key_width + (uint64_t)d->updates * d->v_heads * d->value_width <= UINT32_MAX,
              "config.json: bad DeltaNet shape");
        break;
    }
    case TECH_STREAM_READ: case TECH_STREAM_WRITE:
        o.p.stream = (struct stream_p){count_of(v, F_HYPER_STREAMS), (float)v[F_EPS], (float)v[F_MAX_FORGET]};
        check(o.p.stream.streams && o.p.stream.max_forget >= 0 && o.p.stream.max_forget <= 1
              && (uint64_t)o.p.stream.streams * count_of(v, F_WIDTH) <= UINT32_MAX, "config.json: bad residual streams");
        break;
    default: break;
    }
    return o;
}

// Labels to binding offsets: ops with one label share their bindings.
struct labels { const char *name[64]; enum tech tech[64]; unsigned first[64], count; uint64_t blocks[64]; unsigned bindings; };

static unsigned label_first(struct labels *l, const struct op *o, unsigned block)
{
    unsigned i = 0;
    while (i < l->count && strcmp(l->name[i], o->label)) ++i;
    if (i == l->count) {
        check(l->count < 64, "compose: too many op labels");
        l->name[l->count++] = o->label, l->first[i] = l->bindings, l->tech[i] = o->tech;
        l->bindings += slot_first[o->tech + 1] - slot_first[o->tech];
    }
    check(l->tech[i] == o->tech, "compose: label %s on two technologies", o->label);
    l->blocks[i] |= 1ull << block;
    return l->first[i];
}

static const struct op *labelled(const struct op *ops, unsigned count, const char *label)
{
    for (unsigned i = 0; i < count; ++i)
        if (!strcmp(ops[i].label, label)) return ops + i;
    return NULL;
}

// Name against a pattern with %d fields: their values into numbers (at most 2); true on a whole match.
static bool match(const char *pattern, const char *name, int *numbers, int *found)
{
    *found = 0;
    while (*pattern) {
        if (pattern[0] == '%' && pattern[1] == 'd') {
            if (*name < '0' || *name > '9' || *found == 2) return false;
            int n = 0;
            while (*name >= '0' && *name <= '9') {
                const int digit = *name++ - '0';
                if (n > (INT_MAX - digit) / 10) return false;
                n = n * 10 + digit;
            }
            numbers[(*found)++] = n, pattern += 2;
        } else if (*pattern++ != *name++) return false;
    }
    return !*name;
}

bool recipe_binds_tensor(const struct recipe *r, const char *name)
{
    for (const struct recipe_tensor *p = r->tensors; p < r->tensors + RECIPE_TENSORS && p->pattern; ++p) {
        int numbers[2], found;
        if (match(p->pattern, name, numbers, &found)) return true;
    }
    return false;
}

const struct recipe *recipe_for_type(const char *type)
{
    for (unsigned i = 0; i < recipe_count; ++i)
        if (!strcmp(recipes[i].model_type, type)) return recipes + i;
    fail("compose: no recipe for model_type \"%s\"", type);
}

const struct binding *op_binding(const struct composition *c, const struct op *o, int layer, enum slot s)
{
    const struct binding *row = layer < 0 ? c->model_bindings : c->bindings[layer];
    return row + o->first + (s - slot_first[o->tech]);
}

static bool shaped(const struct tensor *t, uint64_t rows, uint64_t columns)
{
    return columns ? t->rank == 2 && t->shape[0] == rows && t->shape[1] == columns : t->rank == 1 && t->shape[0] == rows;
}

// The same in the binding's source format: MXFP4 stores two columns per byte.
static bool shaped_as(const struct binding *b, const struct tensor *t, uint64_t rows, uint64_t columns)
{
    return b->source == SRC_MXFP4 ? columns % 2 == 0 && shaped(t, rows, columns / 2) : shaped(t, rows, columns);
}

// A scaled binding's scales: rows x (columns / 32), E8M0 or FP32.
static void check_scale(const struct binding *b, const struct tensor *t, const struct tensor *scale)
{
    check(scale, "tensor %s: missing block scales", t->name);
    const uint64_t columns = t->rank == 2 ? t->shape[1] * (b->source == SRC_MXFP4 ? 2 : 1) : 0;
    check(b->source != SRC_NVFP4 && t->rank == 2 && scale->rank == 2 && scale->shape[0] == t->shape[0]
          && columns % 32 == 0 && scale->shape[1] == columns / 32 && (scale->dtype == DTYPE_U8 || scale->dtype == DTYPE_F32),
          "tensor %s: unsupported block scales %s", t->name, scale->name);
}

static bool index_slot(enum slot s) { return s >= SLOT_QSA_QK && s <= SLOT_QSA_K_NORM_BIAS; }

// The slots of the sparse index an attention op reads: its own projections or the packed one.
static bool index_used(const struct attention_p *a, enum slot s)
{
    if (!a->index_heads) return false;
    return a->index_layer_norm ? s != SLOT_QSA_QK : s == SLOT_QSA_QK || s == SLOT_QSA_Q_NORM || s == SLOT_QSA_K_NORM;
}

// A DeltaNet's separate q, k and v projections and convolutions, in place of the packed ones.
static bool delta_slot_used(const struct composition *c, const struct op *o, int layer, enum slot s)
{
    const bool separate = op_binding(c, o, layer, SLOT_DELTA_Q)->tensor;
    if (s >= SLOT_DELTA_Q) return separate;
    return !separate || (s != SLOT_DELTA_QKV && s != SLOT_DELTA_CONV);
}

// A convolution's weight: [channels][taps] or [channels][1][taps].
static bool conv_shaped(const struct tensor *t, uint64_t channels, unsigned taps)
{
    return t->shape[0] == channels && (t->rank == 2 ? t->shape[1] == taps : t->rank == 3 && t->shape[1] == 1 && t->shape[2] == taps);
}

// Required bindings and the shapes of the common slots; the other slots are checked where they are widened.
static void check_op(const struct composition *c, const struct op *o, int layer, const struct model *m)
{
    const uint64_t W = c->width;
    if (o->tech == TECH_ATTENTION && o->p.attention.q_gate_packed) {
        const struct binding *q = op_binding(c, o, layer, SLOT_Q);
        const struct attention_p *a = &o->p.attention;
        check(q->tensor && q->source == SRC_PLAIN && !q->stride && !q->row0
              && !op_binding(c, o, layer, SLOT_GATE)->tensor && !op_binding(c, o, layer, SLOT_Q_BIAS)->tensor
              && shaped(q->tensor, 2ull * a->heads * a->head_dim, W),
              "layer %d: %s needs one packed query and gate matrix and no query bias", layer, o->label);
    }
    for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
        const struct binding *b = op_binding(c, o, layer, s);
        if (o->tech == TECH_NGRAM && !(layer >= 0 && (unsigned)layer < c->layers && c->ngram_layer && c->ngram_layer[layer])) {
            check(!b->tensor, "layer %d: unexpected n-gram injection tensor %s", layer, b->tensor->name);
            continue;
        }
        const bool indexing = index_slot(s);
        const bool index_required = indexing && index_used(&o->p.attention, s);
        const bool swiglu = o->tech == TECH_FFN ? o->p.ffn.activation == ACT_SWIGLU : o->p.moe.activation == ACT_SWIGLU;
        if (o->tech == TECH_DELTANET && !delta_slot_used(c, o, layer, s)) {
            check(!b->tensor, "layer %d: %s binds both packed and separate projections (%s)", layer, o->label, slot_label(s));
            continue;
        }
        if (!swiglu && (s == SLOT_FFN_GATE || s == SLOT_EXPERT_GATE || s == SLOT_EXPERT_GATE_UP || s == SLOT_SHARED_GATE))
            check(!b->tensor, "tensor %s: a gate for an activation without one", b->tensor->name);
        if (o->tech == TECH_MOE && s >= SLOT_LATENT_DOWN && s <= SLOT_LATENT_UP)
            check(!b->tensor == !o->p.moe.latent, "layer %d: %s's latent experts need all their %s", layer, o->label,
                  o->p.moe.latent ? "projections" : "width");
        const bool required = index_required || s == SLOT_Q || s == SLOT_K || s == SLOT_V || s == SLOT_O
                              || (s == SLOT_FFN_GATE && swiglu)
                              || s == SLOT_FFN_UP || s == SLOT_FFN_DOWN || s == SLOT_ROUTER || s == SLOT_EXPERT_DOWN
                              || s == SLOT_CONV_WEIGHT || s == SLOT_EMBED_WEIGHT || s == SLOT_UNEMBED_WEIGHT
                              || o->tech == TECH_MESSAGE || o->tech == TECH_DELTANET || o->tech == TECH_NGRAM
                              || o->tech == TECH_STREAM_READ || o->tech == TECH_STREAM_WRITE
                              || (o->tech == TECH_MOE && o->p.moe.shared_gate_required
                                  && (s == SLOT_SHARED_GATE || s == SLOT_SHARED_UP || s == SLOT_SHARED_DOWN || s == SLOT_SHARED_EXPERT_GATE))
                              || (o->tech == TECH_HYPER_READ && (s != SLOT_HYPER_INJECT || layer >= 0))
                              || (o->tech == TECH_ATTENTION && o->p.attention.qk_norm_offset
                                  && (s == SLOT_Q_NORM || s == SLOT_K_NORM));
        check(b->tensor || !required, "layer %d: %s has no %s (%s)", layer, o->label, slot_label(s), m->model_type);
        if (!b->tensor) continue;
        if (indexing)
            check(index_required && !b->stride && !b->row0
                  && (o->p.attention.index_layer_norm ? b->source == SRC_PLAIN || b->scale
                                                      : b->source == SRC_PLAIN && b->tensor->dtype == DTYPE_BF16),
                  "tensor %s: expected a plain BF16 sparse index weight", b->tensor->name);
        if (o->tech == TECH_HYPER_READ || o->tech == TECH_DELTANET || o->tech == TECH_NGRAM || o->tech == TECH_STREAM_READ
            || o->tech == TECH_STREAM_WRITE)
            check(!b->stride && !b->row0 && !b->scale && (b->tensor->dtype == DTYPE_BF16 || b->tensor->dtype == DTYPE_F32),
                  "tensor %s: expected a plain BF16 or F32 mixer tensor", b->tensor->name);
        const bool scaled = b->scale || b->expert_scales;
        if (b->scale) check_scale(b, b->tensor, b->scale);
        for (unsigned e = 0; b->expert_scales && e < o->p.moe.experts; ++e) {
            check(b->experts && b->experts[e], "layer %d: expert %u has scales and no %s", layer, e, slot_label(s));
            check_scale(b, b->experts[e], b->expert_scales[e]);
        }
        if (b->stride || (b->source != SRC_PLAIN && !scaled)) continue;
        const struct attention_p *a = &o->p.attention;
        const uint64_t Q = (uint64_t)a->heads * a->head_dim, KV = (uint64_t)a->kv_heads * a->head_dim;
        const struct delta_p *d = &o->p.delta;
        const struct hyper_connection_p *h = &o->p.hyper;
        const uint64_t carry = o->tech == TECH_HYPER_READ ? W * h->streams : W * c->residual.streams;
        const uint64_t value = o->tech == TECH_DELTANET ? (uint64_t)d->v_heads * d->value_width : 0;
        const uint64_t key = o->tech == TECH_DELTANET ? (uint64_t)d->qk_heads * d->key_width : 0;
        const uint64_t qkv = 2 * key + value;
        const uint64_t expert_width = o->tech == TECH_MOE && o->p.moe.latent ? o->p.moe.latent : W;
        uint64_t rows = 0, columns = 0;  // 0 x 0: not checked here
        switch (s) {
        case SLOT_EMBED_WEIGHT: case SLOT_UNEMBED_WEIGHT: rows = c->vocab, columns = W; break;
        case SLOT_NORM_WEIGHT: rows = W; break;
        case SLOT_Q: rows = a->q_gate_packed ? 2 * Q : Q, columns = W; break;
        case SLOT_K: case SLOT_V: rows = KV, columns = W; break;
        case SLOT_O: rows = W, columns = Q; break;
        case SLOT_Q_BIAS: rows = Q; break;
        case SLOT_K_BIAS: case SLOT_V_BIAS: rows = KV; break;
        case SLOT_O_BIAS: rows = W; break;
        case SLOT_Q_NORM: case SLOT_K_NORM: rows = a->head_dim; break;
        case SLOT_QSA_QK: rows = (a->index_heads + 1ull) * a->index_dim, columns = W; break;
        case SLOT_QSA_Q_NORM: rows = a->index_layer_norm ? W : a->index_dim; break;
        case SLOT_QSA_K_NORM: case SLOT_QSA_K_NORM_BIAS: rows = a->index_dim; break;
        case SLOT_QSA_Q: rows = (uint64_t)a->index_heads * a->index_dim, columns = W; break;
        case SLOT_QSA_K: rows = a->index_dim, columns = W; break;
        case SLOT_QSA_WEIGHTS: rows = a->index_heads, columns = W; break;
        case SLOT_QSA_Q_NORM_BIAS: rows = W; break;
        case SLOT_FFN_GATE: case SLOT_FFN_UP: rows = o->p.ffn.hidden, columns = W; break;
        case SLOT_FFN_DOWN: rows = W, columns = o->p.ffn.hidden; break;
        case SLOT_ROUTER: rows = o->p.moe.experts, columns = W; break;
        case SLOT_ROUTER_BIAS: rows = o->p.moe.experts; break;
        case SLOT_LATENT_DOWN: rows = o->p.moe.latent, columns = W; break;
        case SLOT_LATENT_NORM: rows = o->p.moe.latent; break;
        case SLOT_LATENT_UP: rows = W, columns = o->p.moe.latent; break;
        case SLOT_STREAM_READ_LOGIT: case SLOT_STREAM_WRITE_LOGIT: case SLOT_STREAM_RETENTION: rows = o->p.stream.streams; break;
        case SLOT_STREAM_NORM: rows = W; break;
        case SLOT_SHARED_GATE: case SLOT_SHARED_UP: rows = o->p.moe.shared_hidden, columns = W; break;
        case SLOT_SHARED_DOWN: rows = W, columns = o->p.moe.shared_hidden; break;
        case SLOT_SHARED_EXPERT_GATE: rows = 1, columns = W; break;
        case SLOT_HYPER_NORM: rows = carry; break;
        case SLOT_HYPER_DOWN: rows = h->rank, columns = carry; break;
        case SLOT_HYPER_UP: rows = carry, columns = h->rank; break;
        case SLOT_HYPER_INJECT:
            check(layer >= 0, "tensor %s: the final hyper read has no injection", b->tensor->name);
            rows = h->streams, columns = carry;
            break;
        case SLOT_DELTA_QKV:
            check(d->updates == 1, "tensor %s: a packed projection with several delta updates", b->tensor->name);
            rows = qkv, columns = W;
            break;
        case SLOT_DELTA_Q: rows = key, columns = W; break;
        case SLOT_DELTA_K: rows = key * d->updates, columns = W; break;
        case SLOT_DELTA_V: rows = value * d->updates, columns = W; break;
        case SLOT_DELTA_Z: rows = value, columns = W; break;
        case SLOT_DELTA_A: rows = d->v_heads, columns = W; break;
        case SLOT_DELTA_B: rows = (uint64_t)d->v_heads * d->updates, columns = W; break;
        case SLOT_DELTA_A_LOG: case SLOT_DELTA_DT_BIAS: rows = d->v_heads; break;
        case SLOT_DELTA_NORM:  // one per value width, or per value head
            check(shaped(b->tensor, d->value_width, 0) || shaped(b->tensor, value, 0), "tensor %s: invalid gated norm shape",
                  b->tensor->name);
            break;
        case SLOT_DELTA_OUT: rows = W, columns = value; break;
        case SLOT_DELTA_Q_CONV: case SLOT_DELTA_K_CONV: case SLOT_DELTA_V_CONV: {
            const uint64_t channels = s == SLOT_DELTA_Q_CONV ? key : (s == SLOT_DELTA_K_CONV ? key : value) * d->updates;
            check(conv_shaped(b->tensor, channels, d->taps), "tensor %s: expected a [%llu,%u] convolution", b->tensor->name,
                  (unsigned long long)channels, d->taps);
            break;
        }
        case SLOT_NGRAM_KEY: rows = carry, columns = o->p.ngram.embed; break;
        case SLOT_NGRAM_VALUE: rows = W, columns = o->p.ngram.embed; break;
        case SLOT_NGRAM_KEY_NORM: case SLOT_NGRAM_QUERY_NORM: case SLOT_NGRAM_CONV_NORM: rows = carry; break;
        case SLOT_NGRAM_CONV:
            check(b->tensor->rank == 3 && b->tensor->shape[0] == carry
                  && b->tensor->shape[1] == 1 && b->tensor->shape[2] == o->p.ngram.taps,
                  "tensor %s: invalid n-gram convolution shape", b->tensor->name);
            break;
        case SLOT_DELTA_CONV:
            check(b->tensor->rank == 3 && b->tensor->shape[0] == qkv
                  && b->tensor->shape[1] == 1 && b->tensor->shape[2] == d->taps,
                  "tensor %s: expected [%llu,1,%u] DeltaNet convolution", b->tensor->name,
                  (unsigned long long)qkv, d->taps);
            break;
        default: break;
        }
        if (s == SLOT_EXPERT_GATE || s == SLOT_EXPERT_UP || s == SLOT_EXPERT_DOWN) {
            const bool down = s == SLOT_EXPERT_DOWN;
            const uint64_t E = expert_width;
            for (unsigned e = 0; b->experts && e < o->p.moe.experts; ++e)
                check(b->experts[e] && shaped_as(b, b->experts[e], down ? E : o->p.moe.hidden, down ? o->p.moe.hidden : E),
                      "layer %d: expert %u's %s is missing or does not match config.json", layer, e, slot_label(s));
            if (!b->experts)
                check(b->tensor->rank == 3 && b->tensor->shape[0] == o->p.moe.experts
                      && b->tensor->shape[1] == (down ? E : o->p.moe.hidden)
                      && b->tensor->shape[2] == (down ? o->p.moe.hidden : E),
                      "tensor %s: invalid stacked expert geometry", b->tensor->name);
        } else if (s == SLOT_EXPERT_GATE_UP) {
            check(b->tensor->rank == 3 && b->tensor->shape[0] == o->p.moe.experts
                  && b->tensor->shape[1] == 2ull * o->p.moe.hidden && b->tensor->shape[2] == W,
                  "tensor %s: invalid stacked gate and up geometry", b->tensor->name);
        } else if (rows) {
            check(shaped_as(b, b->tensor, rows, columns), "tensor %s: shape does not match config.json (expected %llu x %llu)",
                  b->tensor->name, (unsigned long long)rows, (unsigned long long)columns);
        }
    }
    if (o->tech == TECH_MOE && o->p.moe.shared_gate_required)
        check(o->p.moe.shared_hidden, "layer %d: missing shared expert width", layer);
    if (o->tech == TECH_MOE) {
        const struct binding *gate = op_binding(c, o, layer, SLOT_EXPERT_GATE), *up = op_binding(c, o, layer, SLOT_EXPERT_UP);
        check(o->p.moe.activation == ACT_SWIGLU ? op_binding(c, o, layer, SLOT_EXPERT_GATE_UP)->tensor || (gate->tensor && up->tensor)
                                                : up->tensor != NULL,
              "layer %d: no expert gate and up", layer);
    }
}

static void bind(struct binding *b, const struct tensor *t, const struct recipe_tensor *p, unsigned row0)
{
    check(!b->tensor, "tensor %s: a second tensor for one slot (%s)", t->name, b->tensor->name);
    b->tensor = t, b->row0 = row0, b->stride = p->stride;  // its scales may be bound already
    b->source = t->dtype == DTYPE_U8 ? SRC_NVFP4 : t->dtype == DTYPE_F8_E4M3 ? SRC_MXFP8 : SRC_PLAIN;
}

// A block-scale companion t of the tensor bound (or to be bound) at b; expert: its expert, -1 for a whole tensor.
static void attach_scale(struct binding *b, const struct tensor *t, int expert, unsigned experts)
{
    if (expert < 0) {
        check(!b->scale, "tensor %s: a second scale for one slot", t->name);
        b->scale = t;
        return;
    }
    check((unsigned)expert < experts, "tensor %s: expert out of range", t->name);
    if (!b->expert_scales) check((b->expert_scales = calloc(experts, sizeof(*b->expert_scales))), "out of memory");
    check(!b->expert_scales[expert], "tensor %s: duplicate expert scale", t->name);
    b->expert_scales[expert] = t;
}

// The source of a scaled binding from its values' dtype and its scales' (composition.h, enum source); round: the
// checkpoint's block-scaled matrices read dynamic FP8 block activations.
static void tag_source(struct binding *b, bool round)
{
    const struct tensor *scale = b->expert_scales ? b->expert_scales[0] : b->scale;
    check(b->tensor || (!b->scale && !b->expert_scales), "compose: block scales without their tensor");
    if (!b->tensor || !scale) return;
    b->round_input = round;
    const enum dtype values = b->tensor->dtype;
    b->source = values == DTYPE_U8 ? (scale->dtype == DTYPE_F8_E4M3 ? SRC_NVFP4 : SRC_MXFP4)
                : values == DTYPE_F8_E4M3 ? SRC_MXFP8 : SRC_E4M3_BLOCKS;
}


// A tensor of the draft head: its model-level ones bind into draft.model, its layer's into the row bindings[layers]
// under the name the same tensor has in a stored layer (draft_prefix swapped for layer_prefix).
static bool bind_draft(struct composition *c, const struct recipe *r, const struct tensor *t, const struct labels *labels,
                       bool indexed)
{
    if (!r->draft_prefix) return false;
    int numbers[2], found;
    for (const struct recipe_draft_tensor *d = r->draft_tensors; d < r->draft_tensors + 8 && d->pattern; ++d) {
        if (!match(d->pattern, t->name, numbers, &found)) continue;
        struct binding *b = c->draft.model + d->role;
        check(!b->tensor, "tensor %s: a second tensor for one draft slot (%s)", t->name, b->tensor->name);
        *b = (struct binding){.tensor = t};
        return true;
    }
    const char *at = strstr(r->draft_prefix, "%d"), *layer_at = strstr(r->layer_prefix, "%d");
    check(at && layer_at, "compose: draft prefixes need a layer number");
    const size_t head = (size_t)(at - r->draft_prefix), tail = strlen(at + 2);
    if (strncmp(t->name, r->draft_prefix, head) || t->name[head] < '0' || t->name[head] > '9') return false;
    const char *digits = t->name + head;
    unsigned n = 0;
    for (; *digits >= '0' && *digits <= '9'; ++digits) n = n * 10 + (unsigned)(*digits - '0');
    if (strncmp(digits, at + 2, tail)) return false;
    check(n == 0, "tensor %s: only one draft layer is supported", t->name);
    char name[256];
    const int length = snprintf(name, sizeof(name), "%.*s%u%s%s", (int)(layer_at - r->layer_prefix), r->layer_prefix, n,
                                layer_at + 2, digits + tail);
    check(length > 0 && (size_t)length < sizeof(name), "tensor %s: name too long", t->name);
    for (const struct recipe_tensor *p = r->tensors; p < r->tensors + RECIPE_TENSORS && p->pattern; ++p) {
        if (!match(p->pattern, name, numbers, &found) || found != 1 || numbers[0] != (int)n) continue;
        if (index_slot(p->slot) && !indexed) return true;
        unsigned j = 0;
        while (j < labels->count && strcmp(labels->name[j], p->label)) ++j;
        check(j < labels->count, "compose: no op %s", p->label);
        bind(c->bindings[c->layers] + labels->first[j] + (p->slot - slot_first[labels->tech[j]]), t, p, 0);
        return true;
    }
    fail("tensor %s: unknown draft layer tensor", t->name);
}

struct composition *compose(struct model *m, const struct recipe *r, const struct json *config, const char *path)
{
    struct composition *c = calloc(1, sizeof(*c));
    check(c, "out of memory");
    c->model_type = r->model_type;
    c->checkpoint_layout = r->checkpoint_layout;
    const struct json *root = r->root ? json_get(config, r->root) : config;
    check(root && root->type == JSON_OBJECT, "%s: no %s", path, r->root);
    double v[F_FIELDS] = {0};
    bool given[F_FIELDS] = {false};
    read_fields(r, root, v, given);
    m->norm_topk_prob = v[F_RENORMALIZE] != 0;
    c->layers = count_of(v, F_LAYERS), c->width = count_of(v, F_WIDTH), c->vocab = count_of(v, F_VOCAB);
    c->readout = count_of(v, F_READOUT), c->context = count_of(v, F_CONTEXT), c->tied = v[F_TIED] != 0;
    const unsigned dense_limit = count_of(v, F_DENSE_INDEX_LIMIT);
    const char *indexed_context = getenv("MODELC_QSA_CONTEXT");
    check(!indexed_context || dense_limit, "MODELC_QSA_CONTEXT: no sparse index in this composition");
    if (indexed_context) {
        const unsigned limit = c->context < QSA_MAX_CONTEXT ? c->context : QSA_MAX_CONTEXT;
        char *end;
        const unsigned long requested = strtoul(indexed_context, &end, 10);
        check(*indexed_context && *end == '\0' && strspn(indexed_context, "0123456789") == strlen(indexed_context)
              && requested && requested <= limit,
              "MODELC_QSA_CONTEXT: expected 1 to %u positions", limit);
        v[F_QSA_CONTEXT] = c->context = (unsigned)requested;
    } else if (dense_limit && c->context > dense_limit && !v[F_QSA_CONTEXT]) {  // dense within the index's budget
        c->context = dense_limit;
    }
    c->logit_cap = (float)v[F_LOGIT_CAP];
    check(c->layers && c->width && c->vocab && c->readout <= c->vocab, "%s: missing or inconsistent dimensions", path);
    // A layer pattern: stored[i], the stored layer of tensor index i (a joining character's is the one before it).
    const char *pattern = NULL;
    unsigned *stored = NULL;
    const unsigned indices = c->layers;
    if (r->pattern_key) {
        const struct json *p = member(root, r->pattern_key);
        check(p && p->type == JSON_STRING && strlen(p->string) == indices, "%s: %s does not have one character per layer",
              path, r->pattern_key);
        pattern = p->string, stored = checked_malloc(indices * sizeof(*stored)), c->layers = 0;
        for (unsigned i = 0; i < indices; ++i) {
            const bool joins = pattern[i] == r->pattern_join;
            check(!joins || i, "%s: %s starts with a joining layer", path, r->pattern_key);
            stored[i] = joins ? c->layers - 1 : c->layers++;
        }
    }
    const struct attention_p rope = rope_of(root, c->context);

    // Blocks, model-level ops and the binding offsets of their labels.
    struct labels layer_labels = {0}, model_labels = {0};
    while (c->block_count < RECIPE_BLOCKS && r->blocks[c->block_count].name) ++c->block_count;
    c->blocks = calloc(c->block_count, sizeof(*c->blocks));
    check(c->blocks, "out of memory");
    for (unsigned b = 0; b < c->block_count; ++b) {
        struct block *k = c->blocks + b;
        k->name = r->blocks[b].name;
        while (k->count < RECIPE_OPS && r->blocks[b].ops[k->count].label) ++k->count;
        k->ops = checked_malloc(k->count * sizeof(*k->ops));
        for (unsigned i = 0; i < k->count; ++i) {
            k->ops[i] = make_op(r->blocks[b].ops + i, v, &rope);
            k->ops[i].first = (uint16_t)label_first(&layer_labels, k->ops + i, b);
        }
    }
    for (unsigned b = 0; b < c->block_count; ++b) c->blocks[b].bindings = layer_labels.bindings;
    for (int end = 0; end < 2; ++end) {
        const struct recipe_op *ops = end ? r->epilogue : r->prologue;
        struct op *out = end ? c->epilogue : c->prologue;
        unsigned *count = end ? &c->epilogue_count : &c->prologue_count;
        for (*count = 0; *count < (end ? 3u : 2u) && ops[*count].label; ++*count) {
            out[*count] = make_op(ops + *count, v, &rope);
            out[*count].first = (uint16_t)label_first(&model_labels, out + *count, 0);
        }
    }
    check(model_labels.bindings <= sizeof(c->model_bindings) / sizeof(*c->model_bindings), "compose: model bindings");

    // Layer kinds, blocks and the run list.
    c->residual.kind = r->residual, c->residual.block = count_of(v, F_BLOCK);
    c->loop.passes = count_of(v, F_PASSES), c->loop.start = count_of(v, F_LOOP_START), c->loop.end = count_of(v, F_LOOP_END);
    check(!c->loop.passes || (c->loop.start < c->loop.end && c->loop.end <= c->layers), "%s: bad loop", path);
    check(c->residual.kind != RESIDUAL_BLOCK_ATTENTION || c->residual.block, "%s: no attention-residual block size", path);
    if (c->residual.kind == RESIDUAL_HYPER || c->residual.kind == RESIDUAL_STREAMS)
        c->residual.streams = count_of(v, F_HYPER_STREAMS);
    const struct json *types = r->kind_key ? member(root, r->kind_key) : NULL;
    const struct json *ids = r->ids_key ? member(root, r->ids_key) : NULL;
    check(!types || (types->type == JSON_ARRAY && types->count == c->layers), "%s: bad %s", path, r->kind_key);
    check(!ids || ids->type == JSON_ARRAY, "%s: bad %s", path, r->ids_key);
    c->block_of = checked_malloc(c->layers * sizeof(unsigned));
    unsigned *looped = checked_malloc(c->layers * sizeof(unsigned));
    for (unsigned l = 0; l < c->layers; ++l) {
        int kind = r->period && (l + 1) % r->period == 0;
        if (ids) {
            kind = 1;
            for (size_t i = 0; i < ids->count; ++i) kind &= ids->items[i].number != l;
        }
        if (types) {
            const struct json *t = types->items + l;
            kind = -1;
            for (int k = 0; k < 2 && t->type == JSON_STRING; ++k)
                if (r->kind_values[k] && !strcmp(t->string, r->kind_values[k])) kind = k;
            check(kind >= 0, "%s: layer type %u", path, l);
        }
        if (pattern) {  // the block whose characters are the stored layer's
            char group[8];
            unsigned n = 0;
            for (unsigned i = 0; i < indices; ++i)
                if (stored[i] == l && n + 1 < sizeof(group)) group[n++] = pattern[i];
            group[n] = '\0';
            unsigned b = 0;
            while (b < RECIPE_BLOCKS && (!r->pattern_blocks[b] || strcmp(r->pattern_blocks[b], group))) ++b;
            check(b < RECIPE_BLOCKS, "%s: no block runs layer pattern \"%s\" (stored layer %u)", path, group, l);
            c->block_of[l] = looped[l] = b;
            continue;
        }
        c->block_of[l] = (unsigned)r->block_of[kind][0], looped[l] = (unsigned)r->block_of[kind][1];
        check(c->block_of[l] < c->block_count && looped[l] < c->block_count, "compose: layer %u has no block", l);
    }
    const struct json *injections = r->ngram_layers_key ? member(root, r->ngram_layers_key) : NULL;
    if (injections && injections->type != JSON_NULL) {
        check(injections->type == JSON_ARRAY, "%s: invalid %s", path, r->ngram_layers_key);
        c->ngram_layer = calloc(c->layers, sizeof(*c->ngram_layer));
        check(c->ngram_layer, "out of memory");
        for (size_t j = 0; j < injections->count; ++j) {
            const struct json *layer = injections->items + j;
            check(layer->type == JSON_NUMBER && layer->number >= 1 && layer->number <= c->layers
                  && floor(layer->number) == layer->number, "%s: n-gram layers use indices from 1 to %u", path, c->layers);
            const unsigned at = (unsigned)layer->number - 1;
            check(!c->ngram_layer[at], "%s: repeated n-gram layer index %u", path, at + 1);
            c->ngram_layer[at] = true;
        }
    }
    const unsigned loops = c->loop.passes ? c->loop.end - c->loop.start : 0;
    c->run_count = c->layers + (c->loop.passes ? (c->loop.passes - 1) * loops : 0);
    c->run = checked_malloc(c->run_count * sizeof(*c->run));
    for (unsigned a = 0, l = 0, pass = 0; a < c->run_count; ++a) {
        const bool in_loop = loops && l >= c->loop.start && l < c->loop.end;
        if (in_loop && l == c->loop.start) ++pass;
        const uint8_t control = !in_loop || l != c->loop.start ? 0 : pass == 1 ? CONTROL_SAVE : CONTROL_RESTART;
        c->run[a] = (struct application){(uint16_t)(in_loop && pass > 1 ? looped[l] : c->block_of[l]), (uint16_t)l,
                                         (uint16_t)(in_loop ? pass : 0), control};
        l = in_loop && l + 1 == c->loop.end && pass < c->loop.passes ? c->loop.start : l + 1;
    }

    // Bindings: every tensor bound by the recipe's names, a companion of a bound one, or ignored.
    c->bindings = checked_malloc((c->layers + 1) * sizeof(*c->bindings));  // the last row: the draft layer
    for (unsigned l = 0; l <= c->layers; ++l) {
        c->bindings[l] = calloc(layer_labels.bindings ? layer_labels.bindings : 1, sizeof(struct binding));
        check(c->bindings[l], "out of memory");
    }
    const unsigned experts = given[F_EXPERTS] ? count_of(v, F_EXPERTS) : 0;
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const struct tensor *t = m->tensors + i;
        bool ignored = false, bound = false;
        if (bind_draft(c, r, t, &layer_labels, v[F_QSA_CONTEXT] != 0)) {
            ++c->tensors_bound;
            continue;
        }
        for (size_t k = 0; k < sizeof(r->ignored) / sizeof(*r->ignored) && r->ignored[k]; ++k)
            ignored |= !strncmp(t->name, r->ignored[k], strlen(r->ignored[k]));
        for (size_t j = 0; j < sizeof(r->external) / sizeof(*r->external) && r->external[j]; ++j) {
            int numbers[2], found;
            ignored |= match(r->external[j], t->name, numbers, &found);
        }
        if (ignored) { ++c->tensors_ignored; continue; }
        char stripped[256];
        const struct recipe_companion *companion = NULL;
        for (int pass = 0; pass < 2 && !bound; ++pass) {
            const char *name = t->name;
            if (pass) {  // a companion: the name of a bound tensor with a recipe suffix in place of its own
                name = NULL;
                for (const struct recipe_companion *k = r->companions; k < r->companions + 4 && k->suffix && !name; ++k) {
                    const size_t n = strlen(t->name), s = strlen(k->suffix);
                    if (n <= s || strcmp(t->name + n - s, k->suffix)) continue;
                    const int length = snprintf(stripped, sizeof(stripped), "%.*s%s", (int)(n - s), t->name, k->of ? k->of : "");
                    check(length > 0 && (size_t)length < sizeof(stripped), "tensor %s: name too long", t->name);
                    name = stripped, companion = k;
                }
                if (!name) break;
            }
            for (const struct recipe_tensor *p = r->tensors; p < r->tensors + RECIPE_TENSORS && p->pattern; ++p) {
                int n[2], found;
                if (!match(p->pattern, name, n, &found)) continue;
                if (index_slot(p->slot) && !v[F_QSA_CONTEXT]) {
                    bound = ignored = true;
                    break;
                }
                if (pass && !companion->scale) {
                    bound = true;
                    break;
                }
                int layer = found ? n[0] - p->layer_offset : -1;
                check(layer < (int)indices, "tensor %s: layer out of range", t->name);
                if (stored && layer >= 0) layer = (int)stored[layer];
                if (layer < 0 && !p->loop_stride) {
                    const struct op *o = labelled(c->prologue, c->prologue_count, p->label);
                    if (!o) o = labelled(c->epilogue, c->epilogue_count, p->label);
                    check(o, "compose: no model-level op %s", p->label);
                    struct binding *b = c->model_bindings + o->first + (p->slot - slot_first[o->tech]);
                    if (pass) attach_scale(b, t, -1, experts);
                    else bind(b, t, p, 0);
                    bound = true;
                    continue;
                }
                unsigned j = 0;
                while (j < layer_labels.count && strcmp(layer_labels.name[j], p->label)) ++j;
                check(j < layer_labels.count, "compose: no op %s", p->label);
                const unsigned first = layer_labels.first[j] + (p->slot - slot_first[layer_labels.tech[j]]);
                // One name may serve different ops by block (a projection of the recurrent or the attention mixer):
                // a stored layer binds it to the label its block has.
                if (layer >= 0 && !(layer_labels.blocks[j] & (1ull << c->block_of[layer] | 1ull << looped[layer]))) continue;
                for (unsigned l = layer < 0 ? c->loop.start : (unsigned)layer;
                     l < (layer < 0 ? c->loop.end : (unsigned)layer + 1); ++l) {
                    struct binding *b = c->bindings[l] + first;
                    if (pass) {
                        attach_scale(b, t, found == 2 ? n[1] : -1, experts);
                    } else if (found == 2) {  // one tensor per expert
                        check(n[1] >= 0 && (unsigned)n[1] < experts, "tensor %s: expert out of range", t->name);
                        if (!b->experts) b->experts = calloc(experts, sizeof(*b->experts)), b->tensor = t;
                        check(b->experts && !b->experts[n[1]], "tensor %s: duplicate expert", t->name);
                        b->experts[n[1]] = t;
                    } else {
                        bind(b, t, p, layer < 0 ? p->loop_stride * (l - c->loop.start) + p->loop_row : 0);
                    }
                }
                bound = true;
            }
        }
        check(bound, "tensor %s: unknown for model_type %s, or no op of its layer binds it", t->name, m->model_type);
        if (ignored) ++c->tensors_ignored;
        else ++c->tensors_bound;
    }
    free(looped), free(stored);
    for (unsigned l = 0; l <= c->layers; ++l)  // a scale can come before or after its tensor
        for (unsigned i = 0; i < layer_labels.bindings; ++i) tag_source(c->bindings[l] + i, v[F_ROUND_INPUTS] != 0);
    for (unsigned i = 0; i < model_labels.bindings; ++i) tag_source(c->model_bindings + i, v[F_ROUND_INPUTS] != 0);

    // The unembedding: its own tensor, else the embedding when tied.
    const struct op *embed = labelled(c->prologue, c->prologue_count, "embed"), *head = NULL;
    for (unsigned i = 0; i < c->epilogue_count; ++i)
        if (c->epilogue[i].tech == TECH_UNEMBED) head = c->epilogue + i;
    check(embed && head, "compose: %s has no embed or unembed op", r->model_type);
    struct binding *word = c->model_bindings + head->first;
    check(word->tensor || c->tied, "untied model without its head");
    if (!word->tensor) *word = *op_binding(c, embed, -1, SLOT_EMBED_WEIGHT);
    for (unsigned i = 0; i < c->prologue_count; ++i) check_op(c, c->prologue + i, -1, m);
    for (unsigned i = 0; i < c->epilogue_count; ++i) check_op(c, c->epilogue + i, -1, m);
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *k = c->blocks + c->run[a].block;
        for (unsigned i = 0; i < k->count; ++i) check_op(c, k->ops + i, c->run[a].layer, m);
    }

    // The draft head, when the checkpoint has one: complete, and its layer of the kind its config names.
    c->draft.present = false;
    for (unsigned k = 0; k < DRAFT_ROLES; ++k) c->draft.present |= c->draft.model[k].tensor != NULL;
    if (c->draft.present) {
        for (unsigned k = 0; k < DRAFT_ROLES; ++k) check(c->draft.model[k].tensor, "compose: the draft head lacks tensor %u", k);
        const struct json *kinds = r->draft_kinds_key ? member(root, r->draft_kinds_key) : NULL;
        check(kinds && kinds->type == JSON_ARRAY && kinds->count == 1 && kinds->items->type == JSON_STRING,
              "%s: bad %s", path, r->draft_kinds_key);
        int kind = -1;
        for (int k = 0; k < 2; ++k)
            if (r->kind_values[k] && !strcmp(kinds->items->string, r->kind_values[k])) kind = k;
        check(kind >= 0, "%s: draft layer type", path);
        c->draft.block = (unsigned)r->block_of[kind][0];
        check(c->draft.block < c->block_count, "compose: the draft layer has no block");
        const struct block *k = c->blocks + c->draft.block;
        for (unsigned i = 0; i < k->count; ++i) check_op(c, k->ops + i, (int)c->layers, m);
    }

    if (v[F_QSA_CONTEXT]) {
        bool indexed = false;
        for (unsigned a = 0; a < c->run_count; ++a) {
            const struct block *k = c->blocks + c->run[a].block;
            for (unsigned i = 0; i < k->count; ++i) {
                const struct op *o = k->ops + i;
                if (o->tech != TECH_ATTENTION) continue;
                check(o->p.attention.index_heads, "compose: unindexed attention at context %u", c->context);
                indexed = true;
            }
        }
        c->indexed_attention = indexed;  // false: no attention at all (a recurrent pattern), nothing to index
    }
    // The quantizable matrices: the unembedding, each layer's, the embedding when untied.
    size_t per_layer = 0;
    while (per_layer < sizeof(r->matrices) / sizeof(*r->matrices) && r->matrices[per_layer].name) ++per_layer;
    c->matrix_count = 1;
    c->matrices = calloc(1 + c->layers * per_layer + !c->tied, sizeof(*c->matrices));
    check(c->matrices, "out of memory");
    c->matrices[0] = (struct matrix_entry){"", -1, word};
    snprintf(c->matrices[0].label, 16, c->tied ? "word" : "head");
    for (unsigned l = 0; l < c->layers; ++l)
        for (size_t k = 0; k < per_layer; ++k) {
            const unsigned block = c->block_of[l];
            if (r->matrix_blocks[k] && !(r->matrix_blocks[k] & (1u << block))) continue;
            const struct recipe_matrix *x = r->matrices + k;
            const struct op *o = labelled(c->blocks[block].ops, c->blocks[block].count, x->label);
            struct matrix_entry *e = c->matrices + c->matrix_count++;
            check(o, "compose: no op %s for matrix %s", x->label, x->name);
            snprintf(e->label, 16, "%u.%s", l, x->name);
            e->layer = (int)l, e->binding = op_binding(c, o, (int)l, x->slot);
        }
    if (!c->tied) {
        struct matrix_entry *e = c->matrices + c->matrix_count++;
        *e = (struct matrix_entry){"embedding", -1, op_binding(c, embed, -1, SLOT_EMBED_WEIGHT)};
    }
    return c;
}

bool composition_rounds_inputs(const struct composition *c)
{
    for (unsigned l = 0; l <= c->layers; ++l)
        for (unsigned i = 0; i < c->blocks[0].bindings; ++i)
            if (c->bindings[l][i].round_input) return true;
    return false;
}

size_t composition_matrix_begin(const struct composition *c, unsigned layer)
{
    size_t lo = 1, hi = c->matrix_count - !c->tied;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (c->matrices[mid].layer < (int)layer) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

void composition_cut(struct composition *c, unsigned layers)
{
    if (layers >= c->layers) return;
    check(!c->loop.passes || layers <= c->loop.start, "compose: a cut inside or after the loop");
    const size_t end = composition_matrix_begin(c, layers);
    if (!c->tied) c->matrices[end] = c->matrices[c->matrix_count - 1];
    c->matrix_count = end + !c->tied;
    unsigned a = 0;
    while (a < c->run_count && c->run[a].layer < layers) ++a;
    c->run_count = a;
    for (unsigned l = layers; l <= c->layers; ++l) {  // the last row is the draft layer's: a cut model has no draft
        for (unsigned i = 0; i < c->blocks[0].bindings; ++i) free(c->bindings[l][i].experts), free(c->bindings[l][i].expert_scales);
        free(c->bindings[l]);
    }
    c->bindings[layers] = calloc(c->blocks[0].bindings ? c->blocks[0].bindings : 1, sizeof(struct binding));
    check(c->bindings[layers], "out of memory");
    memset(&c->draft, 0, sizeof(c->draft));
    c->layers = layers;
}

void composition_check_loop_passes(const struct composition *c, unsigned passes)
{
    if (!passes) return;
    check(passes >= 2 && passes <= 4, "--loop-passes: expected 2, 3 or 4");
    check(c->loop.passes >= 2 && c->loop.start < c->loop.end && c->loop.end <= c->layers,
          "--loop-passes: the composition does not have a fixed loop with a learned transition");
    const unsigned layers = c->loop.end - c->loop.start;
    const unsigned second = c->loop.end;
    check(c->run_count == c->layers + (c->loop.passes - 1) * layers, "--loop-passes: unexpected application layout");
    for (unsigned l = 0; l < layers; ++l) {
        const struct application *a = c->run + second + l;
        const uint8_t control = l ? 0 : CONTROL_RESTART;
        for (unsigned pass = 2; pass <= c->loop.passes; ++pass) {
            const struct application *each = a + (pass - 2) * layers;
            check(each->block == a->block && each->layer == c->loop.start + l && each->pass == pass && each->control == control,
                  "--loop-passes: layer %u has a pass-specific transition", a->layer);
        }
        const struct block *b = c->blocks + a->block;
        unsigned messages = 0;
        for (unsigned j = 0; j < b->count; ++j) {
            const struct op *o = b->ops + j;
            if (o->tech != TECH_MESSAGE) continue;
            ++messages;
            const struct binding *q = op_binding(c, o, a->layer, SLOT_MESSAGE_QUERY);
            unsigned rows = 0;
            for (unsigned k = 0; k < b->count; ++k)
                if (b->ops[k].tech == TECH_MESSAGE &&
                    op_binding(c, b->ops + k, a->layer, SLOT_MESSAGE_QUERY)->tensor == q->tensor) ++rows;
            check(q->tensor && q->source == SRC_PLAIN && !q->stride && rows && q->tensor->rank == 2
                  && q->tensor->shape[0] == (uint64_t)layers * rows && q->tensor->shape[1] == c->width
                  && q->row0 / rows == l,
                  "--loop-passes: layer %u's %s has no shared per-layer message query", a->layer, o->label);
        }
        check(messages, "--loop-passes: layer %u has no learned message transition", a->layer);
    }
}

void composition_set_loop_passes(struct composition *c, unsigned passes)
{
    composition_check_loop_passes(c, passes);
    if (!passes || passes == c->loop.passes) return;
    const unsigned layers = c->loop.end - c->loop.start;
    const unsigned second = c->loop.end, after = second + (passes - 1) * layers;
    const unsigned old_after = second + (c->loop.passes - 1) * layers, tail = c->run_count - old_after;
    struct application *run = checked_malloc((after + tail) * sizeof(*run));
    memcpy(run, c->run, second * sizeof(*run));
    for (unsigned a = second; a < after; ++a) {
        run[a] = c->run[second + (a - second) % layers];
        run[a].pass = (uint16_t)(2 + (a - second) / layers);
    }
    memcpy(run + after, c->run + old_after, tail * sizeof(*run));
    free(c->run);
    c->run = run, c->run_count = after + tail, c->loop.passes = passes;
}

void composition_free(struct composition *c)
{
    if (!c) return;
    for (unsigned b = 0; b < c->block_count; ++b) free(c->blocks[b].ops);
    for (unsigned l = 0; l <= c->layers; ++l) {
        for (unsigned i = 0; i < c->blocks[0].bindings; ++i) free(c->bindings[l][i].experts), free(c->bindings[l][i].expert_scales);
        free(c->bindings[l]);
    }
    free(c->blocks), free(c->block_of), free(c->run), free(c->ngram_layer), free(c->bindings), free(c->matrices), free(c);
}

static void print_op(FILE *out, const struct composition *c, const struct op *o, int layer)
{
    fprintf(out, "  %-9s %-10s", tech_name(o->tech), o->label);
    const struct attention_p *a = &o->p.attention;
    const struct moe_p *e = &o->p.moe;
    switch (o->tech) {
    case TECH_NORM: fprintf(out, " rms eps %g", o->p.norm.eps); break;
    case TECH_ATTENTION:
        fprintf(out, " gqa %u/%u, head %u, %u input%s", a->heads, a->kv_heads, a->head_dim, a->inputs, a->inputs > 1 ? "s" : "");
        if (a->rope != ROPE_NONE) fprintf(out, ", rope %s theta %g", a->rope == ROPE_PLAIN ? "plain" : a->rope == ROPE_SCALED_LINEAR ? "linear" : "banded", a->theta);
        if (a->yarn_original) fprintf(out, ", dynamic yarn past %g up to x%g", a->yarn_original, a->yarn_factor);
        if (a->window) fprintf(out, ", window %u", a->window);
        if (a->log_floor) fprintf(out, ", log scale %g/%g", a->log_floor, a->log_alpha);
        if (a->index_heads)
            fprintf(out, ", sparse index %u heads x %u%s, top %u of groups of %u", a->index_heads, a->index_dim,
                    a->index_layer_norm ? " (layernorm, head weights)" : "", a->index_budget, a->index_group);
        break;
    case TECH_CONV: fprintf(out, " %u channels, %u taps", o->p.conv.channels, o->p.conv.taps); break;
    case TECH_FFN:
        if (o->p.ffn.activation == ACT_SWIGLU) fprintf(out, " swiglu %u", o->p.ffn.hidden);
        else fprintf(out, " relu2 clamp %g, %u", o->p.ffn.clamp, o->p.ffn.hidden);
        break;
    case TECH_MOE:
        fprintf(out, " %u experts, top %u, %s%s, ", e->experts, e->top_k, e->score == SCORE_SOFTMAX ? "softmax" : "sigmoid",
                e->renormalize ? " renormalized" : "");
        if (e->activation == ACT_SWIGLU) fprintf(out, "swiglu %u", e->hidden);
        else fprintf(out, "relu2 clamp %g, %u", e->clamp, e->hidden);
        if (e->latent) fprintf(out, ", latent %u", e->latent);
        if (o->in[1]) fprintf(out, ", routed from a second input");
        if (e->scale != 1) fprintf(out, ", scale %g", e->scale);
        if (e->gate_cap) fprintf(out, ", caps %g/%g", e->gate_cap, e->up_cap);
        if (e->shared_hidden) fprintf(out, ", shared %u", e->shared_hidden);
        break;
    case TECH_READ: fprintf(out, " %u quer%s", o->p.read.queries, o->p.read.queries == 1 ? "y" : "ies"); break;
    case TECH_WRITE: fprintf(out, " %s", c->residual.kind == RESIDUAL_SUM ? "sum" : o->p.write.partial ? "partial" : "block"); break;
    case TECH_MESSAGE: fprintf(out, " gate %u, rank %u", o->p.message.index, o->p.message.rank); break;
    case TECH_HYPER_READ: case TECH_HYPER_WRITE:
        fprintf(out, " %u streams, rank %u", o->p.hyper.streams, o->p.hyper.rank);
        break;
    case TECH_DELTANET:
        fprintf(out, " %u query/key heads, %u value heads, %u/%u dims, %u taps", o->p.delta.qk_heads, o->p.delta.v_heads,
                o->p.delta.key_width, o->p.delta.value_width, o->p.delta.taps);
        if (o->p.delta.updates > 1) fprintf(out, ", %u updates", o->p.delta.updates);
        if (o->p.delta.gate_first) fprintf(out, ", gated then normed");
        break;
    case TECH_STREAM_READ: fprintf(out, " %u streams", o->p.stream.streams); break;
    case TECH_STREAM_WRITE: fprintf(out, " %u streams, max forget %g", o->p.stream.streams, o->p.stream.max_forget); break;
    default: break;
    }
    fputs("  [", out);
    bool any = false;
    for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1] && layer >= -1; ++s) {
        const struct binding *b = op_binding(c, o, layer, s);
        if (!b->tensor) continue;
        static const char *const sources[] = {"", ":nvfp4", ":mxfp8", ":mxfp4", ":e4m3"};
        fprintf(out, "%s%s%s%s", any ? " " : "", slot_label(s), b->experts ? "[e]" : "", sources[b->source]);
        any = true;
    }
    fputs("]\n", out);
}

void composition_print(FILE *out, const struct composition *c)
{
    fprintf(out, "composition  %s: width %u, vocab %u (readout %u), %u stored layers, %u applications, residual %s",
            c->model_type, c->width, c->vocab, c->readout, c->layers, c->run_count,
            c->residual.kind == RESIDUAL_SUM ? "sum" : c->residual.kind == RESIDUAL_HYPER ? "hyper streams"
            : c->residual.kind == RESIDUAL_STREAMS ? "streams" : "block attention");
    if (c->residual.kind == RESIDUAL_BLOCK_ATTENTION) fprintf(out, " (block %u)", c->residual.block);
    if (c->residual.streams) fprintf(out, " (%u)", c->residual.streams);
    if (c->loop.passes) fprintf(out, ", loop %u-%u x %u", c->loop.start, c->loop.end - 1, c->loop.passes);
    if (c->logit_cap) fprintf(out, ", logit cap %g", c->logit_cap);
    fprintf(out, "\nprologue\n");
    for (unsigned i = 0; i < c->prologue_count; ++i) print_op(out, c, c->prologue + i, -1);
    for (unsigned b = 0; b < c->block_count; ++b) {
        fprintf(out, "block %s, applications", c->blocks[b].name);
        int layer = -2;
        for (unsigned a = 0, first = 0; a <= c->run_count; ++a) {  // runs of consecutive layers
            const bool in = a < c->run_count && c->run[a].block == b;
            if (in && layer < 0) layer = c->run[a].layer;
            if (in && (a == 0 || c->run[a - 1].block != b || c->run[a - 1].layer + 1 != c->run[a].layer)) first = a;
            const bool ends = in && (a + 1 == c->run_count || c->run[a + 1].block != b || c->run[a + 1].layer != c->run[a].layer + 1);
            if (ends) fprintf(out, a == first ? " %u" : " %u-%u", first, a);
        }
        fprintf(out, "\n");
        for (unsigned i = 0; i < c->blocks[b].count; ++i) print_op(out, c, c->blocks[b].ops + i, layer < 0 ? -2 : layer);
    }
    fprintf(out, "epilogue\n");
    for (unsigned i = 0; i < c->epilogue_count; ++i) print_op(out, c, c->epilogue + i, -1);
    fprintf(out, "matrices     %zu: %s, %s ... %s; tensors bound %zu, ignored %zu\n", c->matrix_count, c->matrices[0].label,
            c->matrices[1].label, c->matrices[c->matrix_count - 1].label, c->tensors_bound, c->tensors_ignored);
}

struct tech_caps tech_caps(const struct op *o)
{
    struct tech_caps k = {0, NULL, true, false, false, false};
    switch (o->tech) {
    case TECH_ATTENTION: {
        const struct attention_p *a = &o->p.attention;
        k.kv_formats = a->window ? 0x1 : KV_HEAD_FORMATS(a->head_dim), k.state = a->window ? "window ring (FP16)" : "positional KV";
        k.restart = !a->window && !a->taps && !a->index_heads, k.sme = true;
        k.metal = !a->index_heads && !a->window && !a->taps && !a->d_rel && !a->qk_clip && !a->value_norm
                  && a->rope != ROPE_NONE && a->inputs == 1;
        break;
    }
    case TECH_CONV: k.state = "convolution ring", k.restart = false; break;
    case TECH_DELTANET: k.state = "recurrent state and convolution ring", k.restart = false; break;
    case TECH_FFN: k.sme = k.metal = true; break;
    case TECH_MOE: k.sme = k.expert_tiers = true; break;
    case TECH_MESSAGE: k.sme = true; break;
    case TECH_NORM: case TECH_WRITE: case TECH_EMBED: case TECH_UNEMBED: k.metal = true; break;
    default: break;
    }
    return k;
}

void composition_features(FILE *out, const struct composition *c)
{
    if (c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {  // the technologies selected and what the general driver lowers
        const struct op *delta = NULL, *ffn = NULL, *index = NULL, *moe = NULL, *attention = NULL;
        bool split = false;
        for (unsigned a = 0; a < c->run_count; ++a)
            for (const struct op *o = c->blocks[c->run[a].block].ops; o < c->blocks[c->run[a].block].ops + c->blocks[c->run[a].block].count; ++o) {
                if (o->tech == TECH_DELTANET) delta = o, split |= op_binding(c, o, (int)c->run[a].layer, SLOT_DELTA_Q)->tensor != NULL;
                if (o->tech == TECH_ATTENTION) attention = o;
                if (o->tech == TECH_FFN) ffn = o;
                if (o->tech == TECH_ATTENTION && o->p.attention.index_heads) index = o;
                if (o->tech == TECH_MOE) moe = o;
            }
        const bool streams = c->residual.kind == RESIDUAL_STREAMS;
        fprintf(out, "features\n  reference       contiguous text through %u positions\n", c->context);
        fprintf(out, "  residual        %s, %u streams\n", streams ? "streams (read mix and norm, write with retention)"
                : c->residual.kind == RESIDUAL_HYPER ? "hyper-connections" : "sum", c->residual.streams);
        if (delta)
            fprintf(out, "  delta rule      %u update%s per token%s%s; prefill chunked, updates as consecutive scan rows\n",
                    delta->p.delta.updates > 1 ? delta->p.delta.updates : 1, delta->p.delta.updates > 1 ? "s" : "",
                    delta->p.delta.gate_first ? ", gate then norm" : "", split ? ", separate projections" : "");
        if (ffn) fprintf(out, "  dense ffn       %s\n", ffn->p.ffn.activation == ACT_RELU2_TANH ? "squared ReLU" : "SwiGLU");
        if (index)
            fprintf(out, "  sparse index    top %u of groups of %u, %u heads x %u\n", index->p.attention.index_budget, index->p.attention.index_group,
                    index->p.attention.index_heads, index->p.attention.index_dim);
        const bool latent = moe && moe->p.moe.latent;
        fprintf(out, "  expert tiers    %s\n", !moe ? "refused: no MoE"
                : latent ? "applies: mapped and streamed within MODEL_BUDGET; widths explicit (--bits), gate-free experts are not measured"
                : "applies");
        fprintf(out, "  kv formats      %s\n", !attention ? "refused: no attention" : "applies: the runtime's formats (MODEL_KV)");
        fprintf(out, "  sme prefill     applies on SME targets: quantized products (NEON otherwise)\n");
        if (streams) fprintf(out, "  metal           refused: no Metal kernels for the streams residual (link builds none)\n");
        fprintf(out, "  native lowering %s\n", index ? "applies: CPU with sparse indexed attention (MODEL_QSA=1)"
                : attention ? "applies: CPU with dense-context attention" : "applies: CPU");
        return;
    }
    unsigned formats = 0, positional = 0, rings = 0, restart = 1, metal = !c->loop.passes && c->residual.kind == RESIDUAL_SUM;
    bool experts = false, attention = false;
    const char *no_metal = metal ? NULL : "loop or block residual";
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct block *b = c->blocks + c->run[a].block;
        for (unsigned i = 0; i < b->count; ++i) {
            const struct tech_caps k = tech_caps(b->ops + i);
            if (b->ops[i].tech == TECH_ATTENTION) {
                attention = true;
                if (k.kv_formats == 0x1) ++rings;
                else formats |= k.kv_formats, ++positional;
            }
            restart &= k.restart, experts |= k.expert_tiers;
            if (!k.metal && b->ops[i].tech != TECH_READ && !no_metal) no_metal = tech_name(b->ops[i].tech);
        }
    }
    fprintf(out, "features\n");
    if (positional) fprintf(out, "  kv formats      applies: 0x%x on %u positional states%s\n", formats, positional, rings ? "; window rings FP16" : "");
    else fprintf(out, "  kv formats      refused: %s\n", attention ? "only window rings (FP16)" : "no attention");
    fprintf(out, "  kivi default    %s\n", formats & 0x10 ? "applies: from 8,192 positions on SME targets" : "refused: no positional KV");
    fprintf(out, "  prompt reuse    applies%s\n", restart ? "" : ": within the rings' margin of the last turn's end");
    fprintf(out, "  sme prefill     applies: quantized and BF16 products%s\n", attention ? ", attention" : "");
    fprintf(out, "  drafts          applies: every state rewinds by position\n");
    fprintf(out, "  expert tiers    %s\n", experts ? "applies" : "refused: no MoE");
    fprintf(out, "  metal           %s%s\n", no_metal ? "refused: " : "applies", no_metal ? no_metal : "");
    fprintf(out, "  reconstruct     %s\n", experts || c->loop.passes || c->residual.kind != RESIDUAL_SUM ? "refused: experts, loop or block residual" : "applies");
    fprintf(out, "  vocabulary      %s\n", experts || c->residual.kind != RESIDUAL_SUM ? "refused: MoE or the general driver" : "applies");
}
