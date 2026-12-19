// Bind the Megatron hybrid layout to a text schedule. No payload reads during inspection.
#include "hybrid.h"
#include "safetensors.h"
#include "../common/json.h"
#include "../emit/link.h"
#include "../common/minifloat.h"
#include "../emit/draft_pack.h"
#include "../quant/quant.h"
#include "../reference/reference.h"
#include <unistd.h>

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool hybrid_source(const char *directory)
{
    char *params = path_join(directory, "params.json"), *config = path_join(directory, "config.json");
    bool found = file_exists(params) && !file_exists(config);
    free(params);
    free(config);
    return found;
}

struct location {
    struct tensor t;
    unsigned file;
    uint64_t offset;
    bool bound, omit;
    unsigned bits, fit;
    size_t hot;
    const struct location *scale;
};

struct layout {
    struct location *entries;
    size_t count, capacity;
    char **files;
    size_t nfiles;
    int layer;
    FILE *out;
    enum hybrid_mode mode;
    bool standalone;
    unsigned q4, q8, expert_counts[5];
    double expert_rms;
    struct hybrid_plan *plan;
    size_t unit, savings;
    unsigned fits;
    struct mapped *maps;
    size_t hot_bytes, trial_bytes;
};

static void collect(void *context, const struct tensor *t, const char *path, uint64_t offset)
{
    struct layout *l = context;
    if (!l->nfiles || strcmp(l->files[l->nfiles - 1], path)) {
        l->files = checked_realloc(l->files, (l->nfiles + 1) * sizeof(*l->files));
        l->files[l->nfiles++] = checked_strdup(path);
    }
    if (l->count == l->capacity) {
        l->capacity = l->capacity ? 2 * l->capacity : 1024;
        l->entries = checked_realloc(l->entries, l->capacity * sizeof(*l->entries));
    }
    struct location *e = &l->entries[l->count++];
    *e = (struct location){.t=*t, .file=(unsigned)l->nfiles-1, .offset=offset};
    e->t.name = checked_strdup(t->name);
}

static int by_name(const void *a, const void *b)
{
    return strcmp(((const struct location *)a)->t.name, ((const struct location *)b)->t.name);
}

static struct location *lookup(struct layout *l, const char *suffix)
{
    char name[256];
    if (l->layer >= 0) snprintf(name, sizeof(name), "layers.%d.%s", l->layer, suffix);
    else snprintf(name, sizeof(name), "%s", suffix);
    const struct location key = {.t.name = name};
    return bsearch(&key, l->entries, l->count, sizeof(*l->entries), by_name);
}

static struct location *require_tensor(struct layout *l, const char *key, enum dtype type, unsigned rows, unsigned cols)
{
    struct location *e = lookup(l, key);
    check(e, "hybrid layer %d: missing %s", l->layer, key);
    const struct tensor *t = &e->t;
    check(!e->bound && t->dtype == type && t->rank == (cols ? 2u : 1u) &&
          t->shape[0] == rows && (!cols || t->shape[1] == cols),
          "hybrid: invalid shape, type or reuse of %s (expected %s %u x %u)", t->name, dtype_name(type), rows, cols);
    e->bound = true;
    return e;
}

static void emit_ref(struct layout *l, struct location *e)
{
    if (!l->standalone) fprintf(l->out, "{%u,%llu,%zu}", e->file, (unsigned long long)e->offset, (size_t)e->t.bytes);
    else {
        e->hot = (l->hot_bytes+3) & ~(size_t)3;
        check(e->t.bytes <= INT64_MAX-e->hot, "hybrid: package too large");
        l->hot_bytes = e->hot + e->t.bytes;
        fprintf(l->out, "{HOT_FILE,%zu,%zu}", e->hot, (size_t)e->t.bytes);
    }
}

static void bind_tensor(struct layout *l, const char *key, enum dtype type, unsigned rows, unsigned cols)
{
    emit_ref(l, require_tensor(l, key, type, rows, cols));
}

static void vector(struct layout *l, const char *field, const char *key, unsigned n)
{
    fprintf(l->out, ".%s=", field);
    bind_tensor(l, key, DTYPE_BF16, n, 0);
    fputs(",\n", l->out);
}

static unsigned mixed_width(const struct mapped *files, const struct location *e, double tolerance);

static unsigned planned_width(struct layout *l, const struct location *weight, bool packed);

static void matrix(struct layout *l, const char *field, const char *name, unsigned rows, unsigned cols, bool packed)
{
    char key[160], scale[160];
    snprintf(key, sizeof(key), "%s.weight", name);
    snprintf(scale, sizeof(scale), "%s.%s", name, packed ? "weight_scale" : "qscale_weight");
    struct location *weight = lookup(l, key), *s = lookup(l, scale);
    bool fp8 = weight && weight->t.dtype == DTYPE_F8_E4M3;
    check(!(packed || fp8) || s, "hybrid: missing scale for %s", name);
    weight = require_tensor(l, key, packed ? DTYPE_U8 : fp8 ? DTYPE_F8_E4M3 : DTYPE_BF16, rows, packed ? cols/2 : cols);
    if (s) {
        check(!(cols % 32), "hybrid: incomplete MX block in %s", key);
        require_tensor(l, scale, packed || s->t.dtype == DTYPE_U8 ? DTYPE_U8 : DTYPE_F32, rows, cols/32);
        weight->scale = s;
    }
    if (packed && l->plan && rows%QUANT_GROUP == 0 && cols%QUANT_GROUP == 0 &&
        rows <= QUANT_MAX_GROUPS*QUANT_GROUP && cols <= QUANT_MAX_GROUPS*QUANT_GROUP)
        weight->fit = ++l->fits;
    unsigned bits = 0;
    bool dense = !fp8 && cols%32 == 0 && rows >= 32 && strcmp(field, "embedding") && strcmp(name, "gate");
    if (l->plan && (packed || dense)) {
        bits = planned_width(l, weight, packed);
    } else if (packed) {
        unsigned width = l->expert_rms ? mixed_width(l->maps, weight, l->expert_rms) : 4;
        // MX4 already uses fewer bytes than symmetric Q4 with FP16 scales.
        if (width < 4) bits = width;
    } else if (l->mode && dense) {
        bool ffn = !strcmp(field, "up") || !strcmp(field, "down");
        bits = l->mode == HYBRID_MIXED ? (ffn && mixed_width(l->maps, weight, .095) <= 4 ? 4 : 8) : (unsigned)l->mode;
    }
    if (packed) ++l->expert_counts[bits ? bits : 4];
    else if (bits == 4) ++l->q4;
    else if (bits == 8) ++l->q8;
    fprintf(l->out, ".%s={.rows=%u,.cols=%u,.data=", field, rows, cols);
    if (bits) {
        weight->bits = bits;
        if (s) s->omit = true;
        size_t mask = l->plan ? 3 : 1;
        weight->hot = (l->hot_bytes+mask) & ~mask;
        size_t bytes = (size_t)rows*cols/32*(2+4*bits);
        check(bytes <= INT64_MAX-weight->hot, "hybrid: packed weights too large");
        l->hot_bytes = weight->hot+bytes;
        l->trial_bytes += bytes;
        fprintf(l->out, "{HOT_FILE,%zu,%zu},.bits=%u", weight->hot, bytes, bits);
    } else emit_ref(l, weight);
    if (weight->fit) fprintf(l->out, ",.fit=%u", weight->fit);
    if (s) {
        if (!bits) {
            fprintf(l->out, ",.scale=");
            emit_ref(l, s);
        }
        fprintf(l->out, ",.e8=%d,.format=%s", s->t.dtype == DTYPE_U8, packed ? "MX4" : fp8 ? "MX8" : "BF_SCALED");
    }
    fputs("},\n", l->out);
}

static unsigned size_field(const struct json *p, const char *key, unsigned limit)
{
    double n = json_number(p, key, -1);
    check(n >= 1 && n <= limit && n == (unsigned)n, "hybrid: invalid %s", key);
    return (unsigned)n;
}

static double positive(const struct json *p, const char *key)
{
    double x = json_number(p, key, -1);
    check(x > 0 && x < 1e6 && isfinite(x) && (float)x > 0, "hybrid: invalid %s", key);
    return x;
}

static void connection(struct layout *l, const char *prefix, unsigned streams, unsigned width)
{
    char key[128];
    snprintf(key, sizeof(key), "%s_connection.reader.read_logit", prefix);
    vector(l, "read", key, streams);
    snprintf(key, sizeof(key), "%s_connection.writer.write_logit", prefix);
    vector(l, "write", key, streams);
    snprintf(key, sizeof(key), "%s_connection.writer.discount.retention_logit", prefix);
    vector(l, "retention", key, streams);
    snprintf(key, sizeof(key), "%s_norm.weight", prefix);
    vector(l, "norm", key, width);
}

static void feedforward(struct layout *l, const char *prefix, unsigned width, unsigned hidden, bool packed)
{
    char name[128];
    snprintf(name, sizeof(name), "%s.w1", prefix);
    matrix(l, "up", name, hidden, width, packed);
    snprintf(name, sizeof(name), "%s.w2", prefix);
    matrix(l, "down", name, width, hidden, packed);
}

static void bind_layers(struct layout *l, const struct json *p)
{
    const struct json *g = json_get(p, "gdp"), *m = json_get(p, "moe"), *d = json_get(p, "dsa");
    const struct json *wide = json_get(json_get(p, "residual"), "wide_residual");
    const struct json *quant = json_get(p, "quantization");
    const unsigned w = size_field(p, "dim", 32768), vocab = size_field(p, "vocab_size", 2000000);
    const unsigned layers = size_field(p, "n_layers", 1024), streams = size_field(wide, "num_residuals", 16);
    const unsigned h = size_field(g, "n_qk_heads", 256), k = size_field(g, "qk_head_dim", 512);
    const unsigned v = size_field(g, "v_head_dim", 512), steps = size_field(g, "num_householder", 16);
    const unsigned taps = size_field(g, "conv_kernel_size", 32), heads = size_field(p, "n_heads", 256);
    const unsigned dim = size_field(p, "head_dim", 512), dense = size_field(p, "hidden_dim", 131072);
    const unsigned experts = size_field(m, "num_experts", 4096), top = size_field(m, "num_experts_per_tok", experts);
    if (l->plan) l->plan->experts = experts;
    const unsigned latent = size_field(m, "expert_latent_dim", 32768), hidden = size_field(m, "expert_hidden_dim", 131072);
    const unsigned ih = size_field(d, "n_heads", 256), id = size_field(d, "head_dim", 512);
    const unsigned window = size_field(d, "topk", 65536), context = size_field(p, "max_position_embeddings", 16777216);
    const char *pattern = json_string(p, "hybrid_layer_pattern", "");
    double forget = positive(json_get(wide, "retention"), "max_forget");
    check(strlen(pattern) == layers && strchr(pattern, '*') && json_get(p, "hybrid_layer_pattern")->count == layers &&
          !strcmp(json_string(p, "layer_naming_convention", ""), "megatron") &&
          !json_bool(p, "tied_embeddings", true) && !json_bool(wide, "wide_embedding", true) && forget <= 1 &&
          !strcmp(json_string(p, "ffn_type", ""), "squared_relu") && !strcmp(json_string(p, "nope", ""), "nope") &&
          json_number(p, "n_kv_heads", 0) == 1 && json_number(d, "rope_head_dim", -1) == 0 &&
          !json_bool(d, "ssmax_scaling", true) && !json_bool(p, "ssmax_scaling", true) &&
          json_number(quant, "block_size_in", 0) == 32 && json_number(quant, "block_size_out", 0) == 1 &&
          !strcmp(json_string(quant, "qformat_weight", ""), "fp8_e4m3"), "hybrid: unsupported layout or attention");
    const struct json *decay = json_get(g, "decay"), *bound = json_get(decay, "lower_bound");
    check(json_number(g, "n_v_heads", 0) == h && !(k % 32 || v % 32 || w % 32 || dim % 16 || id % 16) &&
          !strcmp(json_string(g, "output_gate", ""), "mamba2") && (!bound || bound->type == JSON_NULL) &&
          !strcmp(json_string(decay, "activation", ""), "softplus"), "hybrid: unsupported delta product");
    check(json_number(m, "num_shared_experts", 0) == 1 && json_number(m, "num_expert_groups", 0) == 1 &&
          json_bool(m, "expert_latent_rms_norm", false) && json_bool(m, "shortcut_moe_pos1", false) &&
          json_bool(m, "use_load_balancing_bias", false) && !strcmp(json_string(m, "router_bias_space", ""), "score") &&
          !strcmp(json_string(m, "renorm_strategy", ""), "NORMALIZED_SIGMOID") &&
          json_bool(json_get(p, "converted"), "PackMxfp4RoutedExperts", false), "hybrid: unsupported routing");
    FILE *out = l->out;
    fprintf(out, "enum { WIDTH=%u,VOCAB=%u,LAYERS=%u,STREAMS=%u,GH=%u,DK=%u,DV=%u,STEPS=%u,TAPS=%u,"
                 "HEADS=%u,DIM=%u,DENSE=%u,EXPERTS=%u,TOP=%u,LATENT=%u,HIDDEN=%u,IH=%u,IDIM=%u,"
                 "WINDOW=%u,CONTEXT=%u };\n", w,vocab,layers,streams,h,k,v,steps,taps,heads,dim,dense,
                 experts,top,latent,hidden,ih,id,window,context);
    fprintf(out, "static const float eps=%a, ieps=%a, max_forget=%a, clamp_scale=%a, route_scale=%a;\n",
            positive(p, "norm_eps"), positive(d, "norm_eps"), forget, positive(p, "squared_relu_tanh_clamp_scale"),
            positive(m, "routed_scale"));
    fputs("static const struct endpoints ends={\n", out);
    l->layer = -1;
    matrix(l, "embedding", "tok_embeddings", vocab, w, false);
    check(lookup(l, "tok_embeddings.weight")->t.dtype == DTYPE_BF16 && !lookup(l, "tok_embeddings.qscale_weight"),
          "hybrid: expected BF16 embedding");
    matrix(l, "head", "output", vocab, w, false);
    vector(l, "read", "wide_residual_readout.read_logit", streams);
    vector(l, "norm", "norm.weight", w);
    fputs("};\nstatic const struct operation ops[LAYERS]={\n", out);
    unsigned counts[256] = {0};
    for (unsigned i = 0; i < layers; ++i) {
        const char op = pattern[i];
        bool mixer = op == 'M' || op == '*';
        check(mixer || ((op == '-' || op == 'E') && i && strchr("M*", pattern[i-1])), "hybrid: invalid op %u", i);
        counts[(unsigned char)op]++;
        l->layer = (int)i;
        if (op == 'E' && !lookup(l, "gate.weight")) l->layer--;
        fprintf(out, "{.kind='%c',\n", op);
        connection(l, mixer ? "attention" : "ffn", streams, w);
        if (mixer) {
            unsigned q = op == 'M' ? h*k : heads*dim, keys = op == 'M' ? h*k*steps : dim;
            unsigned values = op == 'M' ? h*v*steps : dim;
            matrix(l, "q", "attention.wq", q, w, false);
            matrix(l, "k", "attention.wk", keys, w, false);
            matrix(l, "v", "attention.wv", values, w, false);
            matrix(l, "o", "attention.wo", w, op == 'M' ? h*v : heads*dim, false);
            if (op == 'M') {
                matrix(l, "gate", "attention.wo_gate", h*v, w, false);
                matrix(l, "beta", "attention.w_beta", h*steps, w, false);
                matrix(l, "decay", "attention.w_decay", h, w, false);
                vector(l, "a", "attention.decay.A_log", h);
                vector(l, "dt", "attention.decay.dt_bias", h);
                vector(l, "onorm", "attention.o_norm.weight", h*v);
                fputs(".conv={", out);
                bind_tensor(l, "attention.q_conv1d.weight", DTYPE_BF16, q, taps);
                fputc(',', out);
                bind_tensor(l, "attention.k_conv1d.weight", DTYPE_BF16, keys, taps);
                fputc(',', out);
                bind_tensor(l, "attention.v_conv1d.weight", DTYPE_BF16, values, taps);
                fputs("},\n", out);
            } else {
                matrix(l, "iq", "attention.indexer.wq_b", ih*id, w, false);
                matrix(l, "ik", "attention.indexer.wk", id, w, false);
                matrix(l, "iw", "attention.indexer.weights_proj", ih, w, false);
                vector(l, "iqnorm", "attention.indexer.q_input_norm.weight", w);
                vector(l, "iqbias", "attention.indexer.q_input_norm.bias", w);
                vector(l, "iknorm", "attention.indexer.k_norm.weight", id);
                vector(l, "ikbias", "attention.indexer.k_norm.bias", id);
            }
        } else {
            fputs(".shared={", out);
            feedforward(l, op == '-' ? "ffn.ffn" : "shared_experts", w, op == '-' ? dense : hidden, false);
            fputs("},\n", out);
            if (op == 'E') {
                vector(l, "shortcut", "shortcut_moe_reader.read_logit", streams);
                vector(l, "pre", "shortcut_moe_pre_norm.weight", w);
                matrix(l, "gate", "gate", experts, w, false);
                fputs(".bias=", out);
                bind_tensor(l, "router_biases", DTYPE_F32, experts, 0);
                fputs(",\n", out);
                matrix(l, "reduce", "routed_expert_down_proj", latent, w, false);
                vector(l, "lnorm", "routed_expert_norm.weight", latent);
                matrix(l, "expand", "routed_expert_up_proj", w, latent, false);
                fputs(".experts=(const struct ffn[]){\n", out);
                for (unsigned j = 0; j < experts; ++j) {
                    char prefix[64];
                    snprintf(prefix, sizeof(prefix), "experts.%u", j);
                    fputs("{", out);
                    feedforward(l, prefix, latent, hidden, true);
                    fputs("},\n", out);
                }
                fputs("},\n", out);
            }
        }
        fputs("},\n", out);
    }
    fputs("};\n", out);
    printf("text: %u operations, width %u, vocab %u, GDP %u x %u updates, sparse MQA %u (top %u), "
           "dense %u, latent MoE %u (%u/%u)\n", layers,w,vocab,counts['M'],steps,counts['*'],window,
           counts['-'],counts['E'],top,experts);
}

static char *pending;

static void discard_pack(void)
{
    if (pending) unlink(pending);
    free(pending);
    pending = NULL;
}

static const uint8_t *payload(const struct mapped *files, const struct location *e)
{
    struct mapped f = files[e->file];
    check(e->offset <= f.size && e->t.bytes <= f.size-e->offset, "hybrid: truncated tensor");
    return f.data + e->offset;
}

static void widen_tile(const struct mapped *files, const struct location *e, size_t first, size_t count, float *values)
{
    struct tensor t = e->t;
    t.data = payload(files, e);
    const uint8_t *scales = e->scale ? payload(files, e->scale) : NULL;
    if (t.dtype == DTYPE_U8) {
        for (size_t i = 0; i < count; i += 32) {
            uint8_t exponent = scales[(first+i)/32];
            check(exponent != 255, "hybrid: invalid expert scale");
            float scale = ldexpf(1, (int)exponent-127);
            for (size_t j = 0; j < 32; j += 2) {
                unsigned pair = t.data[(first+i+j)/2];
                values[i+j] = E2M1[pair & 15]*scale;
                values[i+j+1] = E2M1[pair >> 4]*scale;
            }
        }
        return;
    }
    reference_widen(&t, first, count, values);
    // Match the source E4M3 rounding before fitting signed group32 codes.
    if (scales) for (size_t i = 0; i < count; i += 32) {
        size_t g = (first+i)/32;
        float scale;
        if (e->scale->t.dtype == DTYPE_U8) scale = ldexpf(1, (int)scales[g]-127);
        else memcpy(&scale, scales+4*g, sizeof(scale));
        check(isfinite(scale) && scale > 0, "hybrid: invalid weight scale");
        for (size_t j = i; j < i+32; ++j) {
            check(isfinite(values[j]), "hybrid: invalid weight");
            float x = values[j]/scale;
            values[j] = e4m3_round(fmaxf(-448, fminf(448, x)))*scale;
        }
    }
}

static size_t matrix_elements(const struct location *e)
{
    return tensor_elements(&e->t)*(e->t.dtype == DTYPE_U8 ? 2 : 1);
}

static float *matrix_sample(const struct mapped *files, const struct location *e, size_t *count)
{
    // Bound random SSD reads per expert by sampling eight short contiguous spans.
    bool expert = e->t.dtype == DTYPE_U8;
    size_t groups = matrix_elements(e)/32, limit = expert ? 128 : 4096;
    size_t take = groups < limit ? groups : limit;
    size_t span = groups == take ? take : expert ? 16 : 1;
    float *sample = checked_malloc(take*32*sizeof(float));
    for (size_t i = 0; i < take; i += span)
        widen_tile(files, e, (i*groups/take/(e->fit ? 2 : 1))*(e->fit ? 64 : 32), 32*span, sample+i*32);
    *count = take*32;
    return sample;
}

static unsigned mixed_width(const struct mapped *files, const struct location *e, double tolerance)
{
    size_t count;
    float *sample = matrix_sample(files, e, &count);
    unsigned bits = draft_width(sample, count, tolerance);
    free(sample);
    return bits;
}

static size_t aligned_size(size_t bytes)
{
    check(bytes <= INT64_MAX, "hybrid: invalid tensor size");
    return (bytes+3) & ~(size_t)3;
}

static unsigned planned_width(struct layout *l, const struct location *e, bool packed)
{
    struct hybrid_plan *p = l->plan;
    const unsigned widths[HYBRID_OPTIONS] = {packed ? 2u : 4u, packed ? 3u : 8u, 0};
    size_t u = l->unit++;
    if (p->choice) {
        check(u < p->count && p->choice[u] < HYBRID_OPTIONS, "hybrid: invalid allocation");
        return widths[p->choice[u]];
    }
    size_t groups = matrix_elements(e)/32, raw = aligned_size(e->t.bytes) + (e->scale ? aligned_size(e->scale->t.bytes) : 0);
    l->savings += raw - aligned_size(groups*(2+4*widths[0]));
    if (p->cost) {
        // Each expert binds its up and down projections consecutively in schedule order.
        p->expert[u] = packed ? 1 + p->routed++/2 : 0;
        size_t count;
        float *sample = matrix_sample(l->maps, e, &count);
        for (size_t i = 0; i < HYBRID_OPTIONS; ++i) {
            size_t index = u*HYBRID_OPTIONS+i;
            p->bytes[index] = widths[i] ? aligned_size(groups*(2+4*widths[i])) : raw;
            p->cost[index] = widths[i] && !e->fit ? draft_error(sample, count, widths[i]) : 0;
        }
        if (e->fit) {
            check(count == 4096, "compile: incomplete fit sample");
            p->samples[u] = sample;
        } else free(sample);
    }
    return 0;
}

static void prepare_fit(const struct hybrid_plan *plan, size_t index, struct prepared *fit)
{
    check(index < plan->fits, "compile: fit index outside calibration");
    const float *moment = plan->moments+index*QUANT_GROUP*QUANT_GROUP;
    double h[QUANT_GROUP*QUANT_GROUP];
    for (size_t j = 0; j < QUANT_GROUP*QUANT_GROUP; ++j) h[j] = moment[j];
    struct rotation rotation = rotation_make(QUANT_GROUP);
    quant_prepare(h, QUANT_GROUP, &rotation, fit);
    rotation_free(&rotation);
}

// Price the same GPTQ grid that will be emitted. Measure expected output error in the original basis.
static double activation_error(const float *w, const float *q, const float *moment)
{
    double signal = 0, error = 0;
    for (unsigned base = 0; base < 4096; base += QUANT_GROUP)
        for (unsigned i = 0; i < QUANT_GROUP; ++i) {
            double a = 0, b = 0;
            for (unsigned j = 0; j < QUANT_GROUP; ++j) {
                double h = moment[i*QUANT_GROUP+j];
                a += h*w[base+j];
                b += h*(w[base+j]-q[base+j]);
            }
            signal += a*w[base+i];
            error += b*(w[base+i]-q[base+i]);
        }
    check(isfinite(signal) && isfinite(error), "compile: invalid activation error");
    return signal > 0 ? fmax(error, 0)/signal : 0;
}

void hybrid_fit_costs(struct hybrid_plan *p)
{
    size_t index = 0;
    for (size_t i = 0; i < p->count; ++i) if (p->samples[i]) {
        struct prepared fit;
        prepare_fit(p, index, &fit);
        const float *h = p->moments+index*QUANT_GROUP*QUANT_GROUP;
        for (unsigned j = 0; j < 2; ++j) {
            float w[4096], fitted[4096];
            memcpy(w, p->samples[i], sizeof(w));
            quantize_prepared(w, 4096/QUANT_GROUP, &fit, j ? 3 : WIDTH_TERNARY, fitted, NULL);
            p->cost[i*HYBRID_OPTIONS+j] = activation_error(p->samples[i], fitted, h);
        }
        quant_prepared_free(&fit);
        free(p->samples[i]);
        ++index;
    }
    check(index == p->fits, "compile: missing fit samples");
    free(p->samples);
    p->samples = NULL;
}

// Group-local GPTQ. Reorder four matrix rows at a time so each 64-column group uses
// the existing native packer, with its own four FP16 row units and compact headers.
static void pack_fitted(FILE *file, const struct layout *l, const struct location *e)
{
    const size_t cols = e->t.shape[1]*2, rows = e->t.shape[0];
    const unsigned bits = e->bits == 2 ? WIDTH_TERNARY : e->bits;
    const size_t tile_rows = (1u<<20)/cols/4*4;
    const size_t capacity = (rows < tile_rows ? rows : tile_rows)*cols;
    struct prepared fit;
    prepare_fit(l->plan, e->fit-1, &fit);
    float *source = checked_malloc(2*capacity*sizeof(float)), *groups = source+capacity;
    uint8_t *packed = checked_malloc(pack_bytes(capacity/QUANT_GROUP, QUANT_GROUP, bits));
    check(!fseeko(file, e->hot, SEEK_SET), "hybrid: cannot seek to fitted weights");
    for (size_t first = 0; first < rows; first += tile_rows) {
        size_t n = rows-first < tile_rows ? rows-first : tile_rows;
        widen_tile(l->maps, e, first*cols, n*cols, source);
        for (size_t r = 0; r < n; r += 4)
            for (size_t c = 0; c < cols; c += QUANT_GROUP)
                for (size_t k = 0; k < 4; ++k)
                    memcpy(groups+r*cols+c*4+k*QUANT_GROUP, source+(r+k)*cols+c, QUANT_GROUP*sizeof(float));
        size_t count = n*cols/QUANT_GROUP;
        quantize_prepared(groups, count, &fit, bits, source, packed);
        size_t bytes = pack_bytes(count, QUANT_GROUP, bits);
        check(bytes == n*cols/32*(2+4*e->bits) && fwrite(packed, 1, bytes, file) == bytes, "hybrid: fitted write failed");
    }
    free(packed);
    free(source);
    quant_prepared_free(&fit);
}

static void pack_matrix_tiles(FILE *file, const struct mapped *files, const struct location *e, unsigned bits)
{
    const size_t total = matrix_elements(e);
    const size_t tile = 1u << 20;
    float *values = checked_malloc((total < tile ? total : tile)*sizeof(float));
    for (size_t first = 0; first < total; first += tile) {
        size_t count = total-first < tile ? total-first : tile;
        widen_tile(files, e, first, count, values);
        size_t bytes, header = count/16;
        uint8_t *packed = draft_quantize(values, count/32, 32, bits, &bytes);
        check(!fseeko(file, e->hot+first/16, SEEK_SET) && fwrite(packed, 1, header, file) == header &&
              !fseeko(file, e->hot+total/16+first*bits/8, SEEK_SET) &&
              fwrite(packed+header, 1, bytes-header, file) == bytes-header, "hybrid: packed write failed");
        free(packed);
    }
    free(values);
}

static int by_offset(const void *a, const void *b)
{
    const struct location *x = *(const struct location *const *)a, *y = *(const struct location *const *)b;
    return (x->hot > y->hot) - (x->hot < y->hot);
}

static void pack_dense(struct layout *l, const char *output)
{
    check(!file_exists(output), "hybrid: output exists");
    char *hot = checked_malloc(strlen(output)+5);
    sprintf(hot, "%s.hot", output);
    check(!file_exists(hot), "hybrid: packed output exists");
    free(hot);
    pending = path_sibling(output, ".hot-XXXXXX");
    int fd = mkstemp(pending);
    check(fd >= 0, "hybrid: cannot stage packed weights");
    check(!atexit(discard_pack), "hybrid: cannot register cleanup");
    FILE *file = fdopen(fd, "wb");
    check(file, "hybrid: cannot open packed output");
    struct location **order = checked_malloc(l->count*sizeof(*order));
    size_t count = 0;
    for (size_t i = 0; i < l->count; ++i) {
        struct location *e = l->entries+i;
        if (e->bits || (l->standalone && e->bound && !e->omit)) order[count++] = e;
    }
    qsort(order, count, sizeof(*order), by_offset);
    for (size_t i = 0; i < count; ++i) {
        const struct location *e = order[i];
        if (e->bits && e->fit) pack_fitted(file, l, e);
        else if (e->bits) pack_matrix_tiles(file, l->maps, e, e->bits);
        else check(!fseeko(file, e->hot, SEEK_SET) &&
                   fwrite(payload(l->maps, e), 1, e->t.bytes, file) == e->t.bytes, "hybrid: package write failed");
    }
    free(order);
    check(!fclose(file), "hybrid: packed close failed");
    struct mapped packed = map_file(pending);
    check(packed.size == l->hot_bytes, "hybrid: unexpected packed size");
    const size_t block = 1u << 20;
    fprintf(l->out, "enum { HOT_BLOCK=%zu };\nstatic const char hot_hashes[][65]={\n", block);
    for (size_t i = 0; i < packed.size; i += block) {
        size_t n = packed.size-i < block ? packed.size-i : block;
        char digest[65];
        sha256_bytes(packed.data+i, n, digest);
        fprintf(l->out, "\"%s\",\n", digest);
        if ((i+block) % (1u<<28) == 0) drop_range(packed, i+block-(1u<<28), 1u<<28);
    }
    fputs("};\n", l->out);
    unmap_file(packed);
}

void hybrid_check_source(const struct hybrid_plan *plan)
{
    char digest[65];
    for (size_t i = 0; i < plan->files; ++i)
        check(sha256_file_cached(plan->paths[i], digest, plan->versions[i]), "compile: source changed: %s", plan->paths[i]);
}

void hybrid_close_source(struct hybrid_plan *plan)
{
    for (size_t i = 0; i < plan->files; ++i) {
        file_hash_free(plan->versions[i]);
        free(plan->paths[i]);
    }
    free(plan->paths);
    free(plan->versions);
}

void hybrid_schedule(const char *directory, const char *output, enum hybrid_mode mode, bool standalone, double expert_rms,
                     struct hybrid_plan *plan)
{
    char *path = path_join(directory, "params.json");
    size_t bytes;
    char *text = read_text(path, &bytes);
    const char *error = NULL;
    struct json *p = json_parse(text, &error);
    check(p && p->type == JSON_OBJECT && !memchr(text, 0, bytes), "%s: invalid parameters", path);
    char *source = NULL;
    size_t length = 0;
    struct layout l = {.out = open_memstream(&source, &length), .mode = mode, .standalone = standalone, .expert_rms = expert_rms, .plan = plan};
    check(l.out, "hybrid: cannot open schedule");
    read_checkpoint_metadata(directory, collect, &l);
    qsort(l.entries, l.count, sizeof(*l.entries), by_name);
    fprintf(l.out, "static const struct shard shards[]={\n");
    for (size_t i = 0; i < l.nfiles; ++i) {
        const char *name = l.files[i] + strlen(directory);
        if (*name == '/') name++;
        for (const char *s = name; *s; ++s)
            check(isalnum((unsigned char)*s) || strchr("._-", *s), "hybrid: unsafe shard name");
        struct mapped file = map_file(l.files[i]);
        check(file.size >= 8, "hybrid: truncated shard");
        uint64_t header;
        memcpy(&header, file.data, sizeof(header));
        check(header <= file.size - 8 && header <= 100000000, "hybrid: invalid header");
        char digest[65];
        sha256_bytes(file.data, header + 8, digest);
        fprintf(l.out, "{\"%s\",%zu,%llu,\"%s\"},\n", name,file.size,(unsigned long long)header+8,digest);
        unmap_file(file);
    }
    fputs("};\n", l.out);
    fprintf(l.out, "enum { HOT_FILE=%zu };\n", l.nfiles+1);
    if (plan && plan->choice) hybrid_check_source(plan);
    if (plan && output && !plan->choice) {
        plan->files = l.nfiles;
        plan->versions = calloc(l.nfiles, sizeof(*plan->versions));
        check(plan->versions, "compile: cannot track checkpoint versions");
        plan->paths = checked_malloc(l.nfiles*sizeof(*plan->paths));
        char (*hash)[65] = checked_malloc(l.nfiles*sizeof(*hash));
        for (size_t i = 0; i < l.nfiles; ++i) {
            plan->paths[i] = checked_strdup(l.files[i]);
            sha256_file_reuse(l.files[i], hash[i], plan->versions+i);
        }
        sha256_bytes((const uint8_t *)hash, l.nfiles*sizeof(*hash), plan->checkpoint);
        free(hash);
        plan->expert = checked_malloc(l.count*sizeof(*plan->expert));
        plan->samples = calloc(l.count, sizeof(*plan->samples));
        check(plan->samples, "compile: cannot allocate samples");
        plan->cost = checked_malloc(l.count*HYBRID_OPTIONS*sizeof(double));
        plan->bytes = checked_malloc(l.count*HYBRID_OPTIONS*sizeof(double));
    }
    if (mode || (plan && output)) {
        l.maps = checked_malloc(l.nfiles*sizeof(*l.maps));
        for (size_t i = 0; i < l.nfiles; ++i) l.maps[i] = map_file(l.files[i]);
    }
    char params_hash[65], layout_hash[65];
    sha256_bytes((const uint8_t *)text, bytes, params_hash);
    fprintf(l.out, "// params %s\n", params_hash);
    check(!fflush(l.out), "hybrid: cannot read schedule header");
    sha256_bytes((const uint8_t *)source, length, layout_hash);
    fprintf(l.out, "static const char layout_hash[]=\"%s\";\n", layout_hash);
    if (plan && plan->choice) check(!strcmp(layout_hash, plan->layout), "hybrid: checkpoint layout changed");
    bind_layers(&l, p);
    struct rotation signs = rotation_make(QUANT_GROUP);
    fprintf(l.out, "enum { FIT_COUNT=%u };\nstatic const signed char fit_signs[]={", l.fits);
    for (size_t j = 0; j < QUANT_GROUP; ++j) fprintf(l.out, "%d,", (int)signs.signs[j]);
    fputs("};\n", l.out);
    rotation_free(&signs);
    if (plan && !plan->choice) plan->fits = l.fits;
    if (plan && plan->choice) check(plan->fits == l.fits && (!l.fits || plan->moments), "compile: missing calibration");
    size_t bound = 0;
    uint64_t payload = 0;
    for (size_t i = 0; i < l.count; ++i) {
        struct location *e = l.entries + i;
        const char *n = e->t.name;
        if (e->bound) ++bound, payload += e->t.bytes;
        else check(!strncmp(n,"mtp_",4) || !strncmp(n,"vision_encoder.",15) || !strncmp(n,"vision_language_adapter.",24)
                   || !strncmp(n,"patch_merger.",13) || !strcmp(n,"pre_mm_projector_norm.weight"),
                   "hybrid: unbound tensor %s", n);
    }
    fprintf(l.out, "enum { TERNARY_EXPERTS=%u,Q3_EXPERTS=%u,MX4_EXPERTS=%u };\n",
            l.expert_counts[2],l.expert_counts[3],l.expert_counts[4]);
    if (plan && !plan->choice) {
        memcpy(plan->layout, layout_hash, sizeof(plan->layout));
        plan->count = l.unit;
        for (size_t i = 0; i < l.count; ++i)
            if (l.entries[i].bound) plan->maximum += aligned_size(l.entries[i].t.bytes);
        plan->minimum = plan->maximum - l.savings;
        plan->fixed = plan->maximum;
        if (plan->bytes) for (size_t i = 0; i < plan->count; ++i)
            plan->fixed -= (size_t)plan->bytes[i*HYBRID_OPTIONS+2];
        printf("automatic allocation: %zu projections, %zu to %zu aligned weight bytes\n",
               plan->count, plan->minimum, plan->maximum);
    } else if (plan) {
        check(l.unit == plan->count && aligned_size(l.hot_bytes) == plan->payload, "hybrid: payload exceeds allocation");
        plan->payload = l.hot_bytes;
    }
    if (expert_rms || (plan && plan->choice))
        printf("expert projections: ternary=%u q3=%u mx4=%u; dense q4=%u q8=%u; payload_bytes=%zu trial_bytes=%zu\n",
               l.expert_counts[2],l.expert_counts[3],l.expert_counts[4],l.q4,l.q8,l.hot_bytes,l.trial_bytes);
    if (output && l.hot_bytes) pack_dense(&l, output);
    else fputs("enum { HOT_BLOCK=1 }; static const char hot_hashes[][65]={\"\"};\n", l.out);
    if (l.maps) {
        for (size_t i = 0; i < l.nfiles; ++i) unmap_file(l.maps[i]);
        free(l.maps);
    }
    fprintf(l.out, "enum { STANDALONE=%u, Q4_MATRICES=%u, Q8_MATRICES=%u };\n", standalone,l.q4,l.q8);
    fprintf(l.out, "static const unsigned dense_bits=%u;\nstatic const size_t hot_bytes=%zu;\n",
            mode == HYBRID_MIXED ? 0 : (unsigned)mode, l.hot_bytes);
    check(!ferror(l.out) && !fclose(l.out), "hybrid: schedule write failed");
    printf("%zu shards, %zu/%zu tensors bound, %llu text bytes, vision and MTP excluded\n",
           l.nfiles,bound,l.count,(unsigned long long)payload);
    if (output) link_mapped_text(output, source, length, pending);
    discard_pack();
    for (size_t i = 0; i < l.count; ++i) free(l.entries[i].t.name);
    for (size_t i = 0; i < l.nfiles; ++i) free(l.files[i]);
    free(l.files);
    free(l.entries);
    free(source);
    json_free(p);
    free(text);
    free(path);
}
