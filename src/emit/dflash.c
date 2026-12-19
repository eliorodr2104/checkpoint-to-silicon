// Compile a causal block drafter into the same read-only payload as its target.
#include "dflash.h"
#include "draft_pack.h"
#include "../common/json.h"
#include "../frontend/safetensors.h"
#include "../reference/reference.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static unsigned dimension(const struct json *config, const char *name, unsigned max)
{
    const double n = json_number(config, name, -1);
    check(n >= 1 && n <= max && floor(n) == n, "dflash: unsupported %s", name);
    return (unsigned)n;
}

static size_t emit_tensor(struct payload *payload, const struct model *draft, const char *prefix, const char *name, unsigned rows,
                          unsigned columns, unsigned bits, bool mixed, unsigned *selected)
{
    char full[128];
    snprintf(full, sizeof(full), "%s%s", prefix, name);
    const struct tensor *t = NULL;
    for (size_t i = 0; i < draft->tensor_count; ++i)
        if (!strcmp(full, draft->tensors[i].name)) {
            check(!t, "dflash: duplicate %s", full);
            t = draft->tensors + i;
        }
    check(t && t->dtype == DTYPE_BF16 &&
              (bits        ? t->rank == 2 && t->shape[0] == rows && t->shape[1] == columns
               : rows == 1 ? t->rank == 1 && t->shape[0] == columns
                           : t->rank == 3 && t->shape[0] == 2 && t->shape[1] == 2 && t->shape[2] == columns),
          "dflash: missing or incompatible %s", full);
    const size_t n = (size_t)rows * columns;
    float *f = checked_malloc(n * sizeof(float));
    reference_widen(t, 0, n, f);
    if (mixed && bits) {
        // Experimental budgets by role. Keep the conditioning projections tighter than the FFN.
        bits = draft_width(f, n, bits == 2 ? .445 : bits == 4 ? .20 : .105);
        fprintf(stderr, "draft width %u %s\n", bits, full);
    }
    *selected = bits;
    size_t bytes = n * sizeof(float);
    if (!bits)
        for (size_t i = 0; i < n; ++i)
            check(isfinite(f[i]), "dflash: non-finite %s", full);
    void *data = bits ? draft_quantize(f, rows, columns, bits, &bytes) : f;
    size_t off = append(payload, data, bytes);
    if (bits)
        free(data);
    free(f);
    return off;
}

void emit_dflash(const struct composition *target, const char *pin, struct payload *payload, FILE *out, char config_sha[65], unsigned compact)
{
    check(strspn(pin, "0123456789abcdef") == 64 && pin[64] == ':' && pin[65] == '/',
          "dflash: expected SHA256:/absolute/path/model.safetensors");
    const char *path = pin + 65;
    char *config = path_sibling(path, "config.json");
    sha256_file(config, config_sha);
    struct json *c = read_pinned_json(config, config_sha, NULL);
    free(config);
    const struct json *d = json_get(c, "dflash_config"), *taps = json_get(d, "target_layer_ids");
    const unsigned W = dimension(c, "hidden_size", 8192), F = dimension(c, "intermediate_size", 32768);
    const unsigned V = dimension(c, "vocab_size", 1048576), L = dimension(c, "num_hidden_layers", 32);
    const unsigned D = dimension(c, "head_dim", 256), H = dimension(c, "num_attention_heads", 128);
    const unsigned K = dimension(c, "num_key_value_heads", H), R = dimension(d, "selector_rank", 1024);
    const unsigned B = dimension(d, "block_size", 8), mask = dimension(d, "mask_token_id", V - 1);
    const unsigned window = dimension(c, "sliding_window", 8192);
    const double eps = json_number(c, "rms_norm_eps", 0), theta = json_number(c, "rope_theta", 0);
    check(target->residual.kind == RESIDUAL_HYPER && target->layers == target->run_count && !target->loop.passes &&
              target->width == W && target->vocab == V && target->readout == V && W == D * H && W % 256 == 0 && F % 32 == 0 &&
              D % 32 == 0 && R % 32 == 0 && H % K == 0 && V >= 16 && B >= 2 && window >= B && eps > 0 && eps < 1 && theta >= 1 &&
              theta <= 1e10 && taps && taps->type == JSON_ARRAY && taps->count && taps->count <= 16 &&
              json_bool(c, "is_causal", false) && json_bool(c, "is_neox_style", false) && !json_bool(c, "has_embed_tokens", true) &&
              !json_bool(c, "attention_bias", true) && !json_bool(c, "use_gemma_norm", true) &&
              json_number(c, "partial_rotary_factor", 0) == 1 && !strcmp(json_string(c, "hidden_act", ""), "silu") &&
              !strcmp(json_string(d, "attention_mode", ""), "gqa") && json_number(d, "selector_top_k", 0) == 16 &&
              json_number(d, "conv_kernel_size", 0) == 2 && json_number(d, "conv_group_size", 0) == 16 &&
              json_number(d, "output_multiplier", 0) == 1,
          "dflash: incompatible target, convolution, selector or attention");
    const struct json *types = json_get(c, "layer_types"), *rope = json_get(c, "rope_parameters");
    check(types && types->type == JSON_ARRAY && types->count == L && json_bool(c, "use_sliding_window", false) &&
              !json_bool(c, "attention_sink_bias", true) && !json_bool(d, "attention_sink_bias", true) &&
              json_number(c, "draft_vocab_size", 0) == V && json_number(c, "block_size", 0) == B &&
              json_number(c, "max_position_embeddings", 0) >= target->context &&
              !strcmp(json_string(rope, "rope_type", ""), "default") && !json_bool(rope, "use_fope", true) &&
              json_number(rope, "rope_theta", 0) == theta && json_number(rope, "partial_rotary_factor", 0) == 1 &&
              json_number(d, "attention_value_scale", 1) == 1 && json_number(d, "final_logit_softcapping", 0) == 0 &&
              (size_t)K * D * L * window <= (1u << 25),
          "dflash: unsupported window, vocabulary, logits or RoPE");
    for (unsigned i = 0; i < L; ++i)
        check(types->items[i].type == JSON_STRING && !strcmp(types->items[i].string, "sliding_attention"),
              "dflash: expected sliding attention");
    for (unsigned l = 0; l < target->run_count; ++l) {
        const struct block *b = target->blocks + target->run[l].block;
        unsigned reads = 0;
        for (unsigned i = 0; i < b->count; ++i)
            reads += b->ops[i].tech == TECH_HYPER_READ;
        check(reads == 2 && target->run[l].layer == l, "dflash: expected two ordered hyper reads per layer");
    }
    fprintf(out,
            "\n#define MODEL_DFLASH 1\nenum { DF_L=%u, DF_N=%zu, DF_B=%u, DF_F=%u, DF_D=%u, DF_H=%u,"
            " DF_K=%u, DF_R=%u, DF_WINDOW=%u, DF_MASK=%u };\n",
            L, taps->count, B, F, D, H, K, R, window, mask);
    fprintf(out, "static const float df_eps=%.9ef, df_theta=%.9ef;\nstatic const unsigned df_taps[]={", eps, theta);
    for (unsigned i = 0; i < taps->count; ++i) {
        const struct json *id = taps->items + i;
        check(id->type == JSON_NUMBER && id->number >= 0 && id->number < target->layers - 1 && floor(id->number) == id->number &&
                  (!i || id->number > taps->items[i - 1].number),
              "dflash: invalid target tap");
        fprintf(out, "%u,", (unsigned)id->number + 1);
    }
    fputs("};\n", out);
    char digest[65] = {0};
    memcpy(digest, pin, 64);
    struct model draft = {0};
    struct file_hash *proof = read_pinned_tensor_file(&draft, path, digest);
    check(draft.tensor_count == 6 + 15 * L, "dflash: unexpected tensor count");
    const char *prefix = "";
    unsigned selected;
#define T(name, rows, cols, bits) emit_tensor(payload, &draft, prefix, name, rows, cols, bits, compact == 1, &selected)
#define FIELD(field, name, rows, cols, bits) do { size_t off = T(name, rows, cols, bits); \
    fprintf(out, "static const size_t df_" #field "=%zu; enum { df_" #field "_bits=%u };\n", off, selected); } while (0)
    const unsigned ffn = compact == 1 ? 2 : compact ? compact : 4, table = compact ? 4 : 8;
    FIELD(fc, "fc.weight", W, W * taps->count, 8);
    FIELD(hidden, "hidden_norm.weight", 1, W, 0);
    FIELD(norm_weight, "norm.weight", 1, W, 0);
    FIELD(selector, "candidate_selector.hidden_projection.weight", R, W, 8);
    FIELD(prev, "candidate_selector.predecessor_codebook", V, R, table);
    FIELD(next, "candidate_selector.successor_codebook", V, R, table);
    fputs("static const struct df_layer {size_t in, post, qn, kn, ac, mc, ap, mp, q,k,v,o,gate,up,down; unsigned apb,mpb,qb,kb,vb,ob,gb,ub,db;} df_layers[]={\n", out);
    for (unsigned l = 0; l < L; ++l) {
        char layer[40];
        snprintf(layer, sizeof(layer), "layers.%u.", l);
        prefix = layer;
        fputs("{", out);
        unsigned widths[9], count = 0;
#define ROW(name, rows, cols, bits) do { fprintf(out, "%zu,", T(name, rows, cols, bits)); \
    if (selected) widths[count++] = selected; } while (0)
        ROW("input_layernorm.weight", 1, W, 0);
        ROW("post_attention_layernorm.weight", 1, W, 0);
        ROW("self_attn.q_norm.weight", 1, D, 0);
        ROW("self_attn.k_norm.weight", 1, D, 0);
        ROW("attention_conv.base_kernel", 4, W, 0);
        ROW("mlp_conv.base_kernel", 4, W, 0);
        ROW("attention_conv.kernel_projection.weight", W / 4, W, 8);
        ROW("mlp_conv.kernel_projection.weight", W / 4, W, 8);
        ROW("self_attn.q_proj.weight", W, W, 4);
        ROW("self_attn.k_proj.weight", K * D, W, 8);
        ROW("self_attn.v_proj.weight", K * D, W, 8);
        ROW("self_attn.o_proj.weight", W, W, 4);
        ROW("mlp.gate_proj.weight", F, W, ffn);
        ROW("mlp.up_proj.weight", F, W, ffn);
        ROW("mlp.down_proj.weight", W, F, ffn);
        check(count == 9, "draft: projection count");
        for (unsigned i = 0; i < count; ++i) fprintf(out, "%u,", widths[i]);
        fputs("},\n", out);
    }
    fputs("};\n", out);
    check(sha256_file_cached(path, digest, proof) && !strncmp(pin, digest, 64), "dflash: checkpoint changed during link");
    file_hash_free(proof);
    model_close(&draft);
    json_free(c);
}
