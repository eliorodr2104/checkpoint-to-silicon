// The recipes: per model_type, the config keys, the operation templates, the
// tensor names and the widths order. Data only; the one place in modelc that names a model family.
#include <math.h>
#include <string.h>

#include "../common/json.h"
#include "../common/util.h"
#include "recipes.h"

#pragma clang diagnostic ignored "-Wmissing-field-initializers"  // a table: absent fields are 0

// Buffers of a block: 0 the carry (BUFFER_CARRY), 1-7 scratch.
#define OP(tech, label, i0, i1, i2, o0, o1, o2, flags, n) {tech, label, {i0, i1, i2}, {o0, o1, o2}, flags, n}

// Llama-shaped decoders: RMSNorm, attention (RoPE, GQA), running sum; SwiGLU or MoE.
#define DECODER_KEYS                                                                                                   \
    {F_LAYERS, "num_hidden_layers", 0}, {F_WIDTH, "hidden_size", 0}, {F_VOCAB, "vocab_size", 0},                       \
    {F_CONTEXT, "max_position_embeddings", 0}, {F_HIDDEN, "intermediate_size", 0},                                     \
    {F_HEADS, "num_attention_heads", 0}, {F_KV_HEADS, "num_key_value_heads", 0}, {F_HEAD_DIM, "head_dim", 0},          \
    {F_EPS, "rms_norm_eps", 1e-6}, {F_THETA, "rope_theta", 10000}, {F_TIED, "tie_word_embeddings", 0},                 \
    {F_EXPERTS, "num_experts|num_local_experts", 0}, {F_TOP_K, "num_experts_per_tok", 0},                             \
    {F_EXPERT_HIDDEN, "moe_intermediate_size", 0}, {F_SHARED_HIDDEN, "shared_expert_intermediate_size", 0},           \
    {F_ROUTE_SCALE, NULL, 1}
#define DECODER_BLOCK(ffn)                                                                                             \
    {"decoder", {OP(TECH_NORM, "attn_norm", 0, 0, 0, 1, 0, 0, 0, 0), OP(TECH_ATTENTION, "attn", 1, 0, 0, 2, 0, 0, 0, 0), \
                 OP(TECH_WRITE, "write", 2, 0, 0, 0, 0, 0, 0, 0), OP(TECH_NORM, "ffn_norm", 0, 0, 0, 1, 0, 0, 0, 0),     \
                 OP(ffn, "mlp", 1, 0, 0, 2, 0, 0, 0, 0), OP(TECH_WRITE, "write", 2, 0, 0, 0, 0, 0, 0, 0)}}
#define DECODER_ENDS                                                                                                   \
    .prologue = {OP(TECH_EMBED, "embed", 0, 0, 0, 0, 0, 0, 0, 0)},                                                     \
    .epilogue = {OP(TECH_NORM, "norm", 0, 0, 0, 0, 0, 0, 0, 0), OP(TECH_UNEMBED, "head", 0, 0, 0, 0, 0, 0, 0, 0)}
#define L "model.layers.%d."
#define DECODER_TENSORS                                                                                                \
    {"model.embed_tokens.weight", "embed", SLOT_EMBED_WEIGHT}, {"lm_head.weight", "head", SLOT_UNEMBED_WEIGHT},        \
    {"model.norm.weight", "norm", SLOT_NORM_WEIGHT}, {L "input_layernorm.weight", "attn_norm", SLOT_NORM_WEIGHT},      \
    {L "post_attention_layernorm.weight", "ffn_norm", SLOT_NORM_WEIGHT},                                               \
    {L "self_attn.q_proj.weight", "attn", SLOT_Q}, {L "self_attn.k_proj.weight", "attn", SLOT_K},                      \
    {L "self_attn.v_proj.weight", "attn", SLOT_V}, {L "self_attn.o_proj.weight", "attn", SLOT_O},                      \
    {L "self_attn.q_proj.bias", "attn", SLOT_Q_BIAS}, {L "self_attn.k_proj.bias", "attn", SLOT_K_BIAS},                \
    {L "self_attn.v_proj.bias", "attn", SLOT_V_BIAS}, {L "self_attn.o_proj.bias", "attn", SLOT_O_BIAS},                \
    {L "self_attn.q_norm.weight", "attn", SLOT_Q_NORM}, {L "self_attn.k_norm.weight", "attn", SLOT_K_NORM}
#define DENSE_TENSORS                                                                                                  \
    DECODER_TENSORS, {L "mlp.gate_proj.weight", "mlp", SLOT_FFN_GATE}, {L "mlp.up_proj.weight", "mlp", SLOT_FFN_UP},  \
    {L "mlp.down_proj.weight", "mlp", SLOT_FFN_DOWN}
#define DENSE_MATRICES                                                                                                 \
    {"q", "attn", SLOT_Q}, {"k", "attn", SLOT_K}, {"v", "attn", SLOT_V}, {"o", "attn", SLOT_O},                        \
    {"gate", "mlp", SLOT_FFN_GATE}, {"up", "mlp", SLOT_FFN_UP}, {"down", "mlp", SLOT_FFN_DOWN}
// MoE layers keep the dense widths order: the gate slot holds all the experts' width, up and down follow it.
#define MOE_MATRICES                                                                                                   \
    {"q", "attn", SLOT_Q}, {"k", "attn", SLOT_K}, {"v", "attn", SLOT_V}, {"o", "attn", SLOT_O},                        \
    {"gate", "mlp", SLOT_EXPERT_GATE}, {"up", "mlp", SLOT_EXPERT_UP}, {"down", "mlp", SLOT_EXPERT_DOWN}
#define DENSE(type) {type, NULL, {DECODER_KEYS}, .blocks = {DECODER_BLOCK(TECH_FFN)}, DECODER_ENDS,                    \
                     .tensors = {DENSE_TENSORS}, .matrices = {DENSE_MATRICES}}
#define QWEN_MOE_TENSORS                                                                                               \
    DECODER_TENSORS, {L "mlp.gate.weight", "mlp", SLOT_ROUTER},                                                        \
    {L "mlp.experts.%d.gate_proj.weight", "mlp", SLOT_EXPERT_GATE},                                                    \
    {L "mlp.experts.%d.up_proj.weight", "mlp", SLOT_EXPERT_UP},                                                        \
    {L "mlp.experts.%d.down_proj.weight", "mlp", SLOT_EXPERT_DOWN},                                                    \
    {L "mlp.shared_expert.gate_proj.weight", "mlp", SLOT_SHARED_GATE},                                                 \
    {L "mlp.shared_expert.up_proj.weight", "mlp", SLOT_SHARED_UP},                                                     \
    {L "mlp.shared_expert.down_proj.weight", "mlp", SLOT_SHARED_DOWN},                                                 \
    {L "mlp.shared_expert_gate.weight", "mlp", SLOT_SHARED_EXPERT_GATE}

// Inkling 2 (transformers' Inkling2LoopForCausalLM): block attention residuals, a looped middle, sliding and full
// layers, MoE with sigmoid scores; no RoPE.
#define I "model.llm.layers.%d."
#define CONTROLLER(name, label)                                                                                        \
    {I "controllers." name ".down_weight", label, SLOT_MESSAGE_DOWN},                                                  \
    {I "controllers." name ".forget_weight", label, SLOT_MESSAGE_FORGET},                                              \
    {I "controllers." name ".gain_weight", label, SLOT_MESSAGE_GAIN}
#define INKLING_MLP(m0, m1, w1)                                                                                    \
    OP(TECH_MOE, "mlp", m0, 0, 0, m1, 0, 0, OP_SIGMOID, 0), OP(TECH_CONV, "mlp_conv", m1, 0, 0, m1, 0, 0, 0, 0),       \
    OP(TECH_WRITE, "write", m1, w1, 0, 0, 0, 0, 0, 0)
enum { SLIDING = OP_LOCAL | OP_NO_ROPE | OP_VALUE_NORM, FULL = OP_THREE | OP_NO_ROPE | OP_LOG_SCALE | OP_VALUE_NORM };

const char rope_banded[] = "llama3";

// Text decoder bindings. The bounded reference consumes these directly.
#define Q4 "model.language_model."
#define Q4L Q4 "layers.%d."
#define Q4_MIX_HYPER(path, label) \
    {path "hc_norm.weight", label, SLOT_HYPER_NORM}, {path "input_mix_weight_down.weight", label, SLOT_HYPER_DOWN}, \
    {path "input_mix_weight_up.weight", label, SLOT_HYPER_UP}
#define Q4_MIX_BLOCK(mixer, label, flags) \
    {OP(TECH_NGRAM, "ple", 0, 0, 0, 0, 0, 0, 0, 0), \
     OP(TECH_HYPER_READ, "hyper", 0, 0, 0, 1, 2, 0, 0, 0), OP(mixer, label, 1, 0, 0, 3, 0, 0, flags, 0), \
     OP(TECH_HYPER_WRITE, "inject", 3, 2, 0, 0, 0, 0, 0, 0), \
     OP(TECH_HYPER_READ, "mlp_hyper", 0, 0, 0, 1, 2, 0, 0, 0), OP(TECH_MOE, "mlp", 1, 0, 0, 3, 0, 0, OP_SHARED_GATE, 0), \
     OP(TECH_HYPER_WRITE, "inject", 3, 2, 0, 0, 0, 0, 0, 0)}

static const struct recipe qwen4_text_mixers = {
    "qwen4_moe", "text_config",
    {DECODER_KEYS,
     {F_THETA, "rope_parameters.rope_theta", 10000000}, {F_ROTARY_FRACTION, "rope_parameters.partial_rotary_factor", 1},
     {F_HYPER_STREAMS, "hc_count", 0}, {F_HYPER_RANK, "hc_lowrank", 0},
     {F_DELTA_HEADS, "linear_num_key_heads", 0}, {F_DELTA_VALUE_HEADS, "linear_num_value_heads", 0},
     {F_DELTA_KEY_WIDTH, "linear_key_head_dim", 0}, {F_DELTA_VALUE_WIDTH, "linear_value_head_dim", 0},
     {F_DELTA_TAPS, "linear_conv_kernel_dim", 0}, {F_DENSE_INDEX_LIMIT, "indexer_budget", 0},
     {F_QSA_HEADS, "indexer_n_heads", 0}, {F_QSA_KV_HEADS, "indexer_kv_heads", 0},
     {F_QSA_DIM, "indexer_head_dim", 0}, {F_QSA_GROUP, "indexer_compress_ratio", 0},
     {F_NGRAM_EMBED, "ple_embed_dim", 0}, {F_NGRAM_TAPS, "ple_conv_kernel_size", 4}, {F_NGRAM_DILATION, "ngram_size", 3},
     {F_RENORMALIZE, "norm_topk_prob", 1}},
    .kind_key = "layer_types", .kind_values = {"linear_attention", "full_attention"}, .ngram_layers_key = "ple_layer_ids",
    .block_of = {{0, 0}, {1, 1}},
    .blocks = {{"recurrent_mixer", Q4_MIX_BLOCK(TECH_DELTANET, "delta", OP_SIGMOID)},
               {"full_mixer", Q4_MIX_BLOCK(TECH_ATTENTION, "attn", OP_FIXED_ROPE | OP_QK_NORM_OFFSET | OP_PACKED_Q_GATE | OP_QSA)}},
    .prologue = {OP(TECH_EMBED, "embed", 0, 0, 0, 0, 0, 0, 0, 0)},
    .epilogue = {OP(TECH_HYPER_READ, "merge", 0, 0, 0, 1, 0, 0, 0, 0), OP(TECH_UNEMBED, "head", 1, 0, 0, 0, 0, 0, 0, 0)},
    .tensors = {
        {Q4 "embed_tokens.weight", "embed", SLOT_EMBED_WEIGHT}, {"lm_head.weight", "head", SLOT_UNEMBED_WEIGHT},
        Q4_MIX_HYPER(Q4 "hyper_connection_mixer.", "merge"),
        Q4_MIX_HYPER(Q4L "attn_hyper_connection.", "hyper"),
        {Q4L "attn_hyper_connection.block_inject_weight.weight", "hyper", SLOT_HYPER_INJECT},
        Q4_MIX_HYPER(Q4L "mlp_hyper_connection.", "mlp_hyper"),
        {Q4L "mlp_hyper_connection.block_inject_weight.weight", "mlp_hyper", SLOT_HYPER_INJECT},
        {Q4L "mlp.gate.weight", "mlp", SLOT_ROUTER},
        {Q4L "mlp.experts.gate_up_proj", "mlp", SLOT_EXPERT_GATE_UP},
        {Q4L "mlp.experts.down_proj", "mlp", SLOT_EXPERT_DOWN},
        {Q4L "mlp.shared_expert.gate_proj.weight", "mlp", SLOT_SHARED_GATE},
        {Q4L "mlp.shared_expert.up_proj.weight", "mlp", SLOT_SHARED_UP},
        {Q4L "mlp.shared_expert.down_proj.weight", "mlp", SLOT_SHARED_DOWN},
        {Q4L "mlp.shared_expert_gate.weight", "mlp", SLOT_SHARED_EXPERT_GATE},
        {Q4L "ple.key_proj.weight", "ple", SLOT_NGRAM_KEY}, {Q4L "ple.value_proj.weight", "ple", SLOT_NGRAM_VALUE},
        {Q4L "ple.norm_key.weight", "ple", SLOT_NGRAM_KEY_NORM}, {Q4L "ple.norm_query.weight", "ple", SLOT_NGRAM_QUERY_NORM},
        {Q4L "ple.norm_conv.weight", "ple", SLOT_NGRAM_CONV_NORM}, {Q4L "ple.conv1d.weight", "ple", SLOT_NGRAM_CONV},
        {Q4L "linear_attn.in_proj_qkv.weight", "delta", SLOT_DELTA_QKV},
        {Q4L "linear_attn.in_proj_z.weight", "delta", SLOT_DELTA_Z},
        {Q4L "linear_attn.in_proj_a.weight", "delta", SLOT_DELTA_A},
        {Q4L "linear_attn.in_proj_b.weight", "delta", SLOT_DELTA_B},
        {Q4L "linear_attn.conv1d.weight", "delta", SLOT_DELTA_CONV},
        {Q4L "linear_attn.A_log", "delta", SLOT_DELTA_A_LOG},
        {Q4L "linear_attn.dt_bias", "delta", SLOT_DELTA_DT_BIAS},
        {Q4L "linear_attn.norm.weight", "delta", SLOT_DELTA_NORM},
        {Q4L "linear_attn.out_proj.weight", "delta", SLOT_DELTA_OUT},
        {Q4L "self_attn.q_proj.weight", "attn", SLOT_Q}, {Q4L "self_attn.k_proj.weight", "attn", SLOT_K},
        {Q4L "self_attn.v_proj.weight", "attn", SLOT_V}, {Q4L "self_attn.o_proj.weight", "attn", SLOT_O},
        {Q4L "self_attn.q_norm.weight", "attn", SLOT_Q_NORM}, {Q4L "self_attn.k_norm.weight", "attn", SLOT_K_NORM},
        {Q4L "self_attn.indexer.index_qk_proj.weight", "attn", SLOT_QSA_QK},
        {Q4L "self_attn.indexer.q_layernorm.weight", "attn", SLOT_QSA_Q_NORM},
        {Q4L "self_attn.indexer.k_layernorm.weight", "attn", SLOT_QSA_K_NORM},
    },
    .layer_prefix = Q4L, .draft_prefix = "mtp.layers.%d.", .draft_kinds_key = "mtp.layer_types",
    .draft_tensors = {
        {"mtp.fc_embedding.weight", DRAFT_FC_EMBEDDING}, {"mtp.fc_hidden.weight", DRAFT_FC_HIDDEN},
        {"mtp.pre_fc_norm_embedding.weight", DRAFT_NORM_EMBEDDING}, {"mtp.pre_fc_norm_hidden.weight", DRAFT_NORM_HIDDEN},
        {"mtp.hyper_connection_mixer.hc_norm.weight", DRAFT_MIX_NORM},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", DRAFT_MIX_DOWN},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", DRAFT_MIX_UP},
    },
    .ignored = {"model.visual.", "mtp."},
    .external = {
        Q4L "ple.ple_embedding.layer_multipliers", Q4L "ple.ple_embedding.ngram_heads_offsets",
        Q4L "ple.ple_embedding.ngram_heads_vocab_sizes", Q4L "ple.ple_embedding.ngram_embedding.shard_%d.weight",
    },
    .matrices = {
        {"qkv", "delta", SLOT_DELTA_QKV}, {"z", "delta", SLOT_DELTA_Z},
        {"a", "delta", SLOT_DELTA_A}, {"b", "delta", SLOT_DELTA_B}, {"o", "delta", SLOT_DELTA_OUT},
        {"q", "attn", SLOT_Q}, {"k", "attn", SLOT_K}, {"v", "attn", SLOT_V}, {"o", "attn", SLOT_O},
        {"experts", "mlp", SLOT_EXPERT_GATE_UP},
    },
    .matrix_blocks = {1, 1, 1, 1, 1, 2, 2, 2, 2},
    .residual = RESIDUAL_HYPER, .checkpoint_layout = CHECKPOINT_BOUND_TEXT_V1,
};

const struct recipe *mixer_recipe(const struct json *config)
{
    const struct json *text = json_get(config, "text_config");
    if (strcmp(json_string(config, "model_type", ""), qwen4_text_mixers.model_type)
        || strcmp(json_string(text, "model_type", ""), "qwen4_moe_text") || !json_get(text, "layer_types")) return NULL;
    const struct json *rope = json_get(text, "rope_parameters");
    const double budget = json_number(text, "indexer_budget", 0), ratio = json_number(text, "indexer_compress_ratio", 0);
    check(!strcmp(json_string(text, "hidden_act", ""), "silu")
          && !strcmp(json_string(text, "output_gate_type", ""), "sigmoid")
          && !strcmp(json_string(text, "mamba_ssm_dtype", ""), "float32")
          && !json_bool(text, "attention_bias", false)
          && !strcmp(json_string(rope, "rope_type", ""), "default")
          && json_number(rope, "rope_theta", 0) > 0
          && json_number(rope, "partial_rotary_factor", 0) > 0
          && budget > 0 && budget <= UINT32_MAX && ratio > 0 && ratio <= budget
          && floor(budget) == budget && floor(ratio) == ratio && (unsigned)budget % (unsigned)ratio == 0,
          "config.json: unsupported recurrent mixer, full-attention or index geometry");
    return &qwen4_text_mixers;
}

// Megatron hybrid text decoders (params.json, layers.N. names): one hybrid_layer_pattern character per layer index,
// M a multi-update delta rule, * sparse-indexed attention without RoPE, - a squared clamped ReLU FFN, E a latent MoE
// whose router reads a shortcut of its mixer's input, stored with that mixer; a fixed-weight streams residual.
#define MG "layers.%d."
#define MG_READ(label, out) OP(TECH_STREAM_READ, label, 0, 0, 0, out, 0, 0, 0, 0)
#define MG_WRITE(label) OP(TECH_STREAM_WRITE, label, 2, 0, 0, 0, 0, 0, 0, 0)
#define MG_DELTA OP(TECH_DELTANET, "delta", 1, 0, 0, 2, 0, 0, OP_GATE_FIRST, 0)
#define MG_ATTENTION OP(TECH_ATTENTION, "attn", 1, 0, 0, 2, 0, 0, OP_NO_ROPE | OP_QSA | OP_INDEX_LAYER_NORM, 0)
#define MG_EXPERTS MG_READ("ffn_read", 1), OP(TECH_MOE, "moe", 1, 4, 0, 2, 0, 0, OP_SIGMOID | OP_RELU2, 0), MG_WRITE("ffn_write")
#define MG_STREAMS(kind, read, write)                                                                                  \
    {MG kind "_connection.reader.read_logit", read, SLOT_STREAM_READ_LOGIT}, {MG kind "_norm.weight", read, SLOT_STREAM_NORM}, \
    {MG kind "_connection.writer.write_logit", write, SLOT_STREAM_WRITE_LOGIT},                                       \
    {MG kind "_connection.writer.discount.retention_logit", write, SLOT_STREAM_RETENTION}

static const struct recipe megatron_hybrid = {
    "megatron_hybrid", NULL,
    {{F_LAYERS, "n_layers", 0}, {F_WIDTH, "dim", 0}, {F_VOCAB, "vocab_size", 0}, {F_CONTEXT, "max_position_embeddings", 0},
     {F_HIDDEN, "hidden_dim", 0}, {F_HEADS, "n_heads", 0}, {F_KV_HEADS, "n_kv_heads", 0}, {F_HEAD_DIM, "head_dim", 0},
     {F_EPS, "norm_eps", 1e-5}, {F_THETA, "rope_theta", 10000}, {F_TIED, "tied_embeddings", 0},
     {F_EXPERTS, "moe.num_experts", 0}, {F_TOP_K, "moe.num_experts_per_tok", 0},
     {F_EXPERT_HIDDEN, "moe.expert_hidden_dim", 0}, {F_SHARED_HIDDEN, "moe.expert_hidden_dim", 0},
     {F_LATENT, "moe.expert_latent_dim", 0}, {F_ROUTE_SCALE, "moe.routed_scale", 1}, {F_RENORMALIZE, NULL, 1},
     {F_ACT_CLAMP, "squared_relu_tanh_clamp_scale", 0},
     {F_DELTA_HEADS, "gdp.n_qk_heads", 0}, {F_DELTA_VALUE_HEADS, "gdp.n_v_heads", 0},
     {F_DELTA_KEY_WIDTH, "gdp.qk_head_dim", 0}, {F_DELTA_VALUE_WIDTH, "gdp.v_head_dim", 0},
     {F_DELTA_TAPS, "gdp.conv_kernel_size", 0}, {F_DELTA_UPDATES, "gdp.num_householder", 1},
     {F_HYPER_STREAMS, "residual.wide_residual.num_residuals", 0},
     {F_MAX_FORGET, "residual.wide_residual.retention.max_forget", 0},
     {F_DENSE_INDEX_LIMIT, "dsa.topk", 0}, {F_QSA_HEADS, "dsa.n_heads", 0}, {F_QSA_DIM, "dsa.head_dim", 0},
     {F_QSA_KV_HEADS, NULL, 1}, {F_QSA_GROUP, NULL, 1}, {F_QSA_CONTEXT, "max_position_embeddings", 0},
     {F_INDEX_EPS, "dsa.norm_eps", 1e-6}, {F_ROUND_INPUTS, "quantization.qdynamic_act", 0}},
    .pattern_key = "hybrid_layer_pattern", .pattern_blocks = {"M", "-", "ME", "*E"}, .pattern_join = 'E',
    .blocks = {{"recurrent", {MG_READ("attn_read", 1), MG_DELTA, MG_WRITE("attn_write")}},
               {"ffn", {MG_READ("ffn_read", 1), OP(TECH_FFN, "ffn", 1, 0, 0, 2, 0, 0, OP_RELU2, 0), MG_WRITE("ffn_write")}},
               {"recurrent_moe", {MG_READ("attn_read", 1), MG_READ("shortcut", 4), MG_DELTA, MG_WRITE("attn_write"), MG_EXPERTS}},
               {"attention_moe", {MG_READ("attn_read", 1), MG_READ("shortcut", 4), MG_ATTENTION, MG_WRITE("attn_write"),
                                  MG_EXPERTS}}},
    .prologue = {OP(TECH_EMBED, "embed", 0, 0, 0, 0, 0, 0, 0, 0)},
    .epilogue = {MG_READ("readout", 1), OP(TECH_UNEMBED, "head", 1, 0, 0, 0, 0, 0, 0, 0)},
    .tensors = {
        {"tok_embeddings.weight", "embed", SLOT_EMBED_WEIGHT}, {"output.weight", "head", SLOT_UNEMBED_WEIGHT},
        {"wide_residual_readout.read_logit", "readout", SLOT_STREAM_READ_LOGIT}, {"norm.weight", "readout", SLOT_STREAM_NORM},
        MG_STREAMS("attention", "attn_read", "attn_write"), MG_STREAMS("ffn", "ffn_read", "ffn_write"),
        {MG "shortcut_moe_reader.read_logit", "shortcut", SLOT_STREAM_READ_LOGIT},
        {MG "shortcut_moe_pre_norm.weight", "shortcut", SLOT_STREAM_NORM},
        {MG "attention.wq.weight", "delta", SLOT_DELTA_Q}, {MG "attention.wk.weight", "delta", SLOT_DELTA_K},
        {MG "attention.wv.weight", "delta", SLOT_DELTA_V}, {MG "attention.q_conv1d.weight", "delta", SLOT_DELTA_Q_CONV},
        {MG "attention.k_conv1d.weight", "delta", SLOT_DELTA_K_CONV},
        {MG "attention.v_conv1d.weight", "delta", SLOT_DELTA_V_CONV},
        {MG "attention.wo_gate.weight", "delta", SLOT_DELTA_Z}, {MG "attention.w_beta.weight", "delta", SLOT_DELTA_B},
        {MG "attention.w_decay.weight", "delta", SLOT_DELTA_A}, {MG "attention.decay.A_log", "delta", SLOT_DELTA_A_LOG},
        {MG "attention.decay.dt_bias", "delta", SLOT_DELTA_DT_BIAS}, {MG "attention.o_norm.weight", "delta", SLOT_DELTA_NORM},
        {MG "attention.wo.weight", "delta", SLOT_DELTA_OUT},
        {MG "attention.wq.weight", "attn", SLOT_Q}, {MG "attention.wk.weight", "attn", SLOT_K},
        {MG "attention.wv.weight", "attn", SLOT_V}, {MG "attention.wo.weight", "attn", SLOT_O},
        {MG "attention.indexer.wq_b.weight", "attn", SLOT_QSA_Q}, {MG "attention.indexer.wk.weight", "attn", SLOT_QSA_K},
        {MG "attention.indexer.weights_proj.weight", "attn", SLOT_QSA_WEIGHTS},
        {MG "attention.indexer.q_input_norm.weight", "attn", SLOT_QSA_Q_NORM},
        {MG "attention.indexer.q_input_norm.bias", "attn", SLOT_QSA_Q_NORM_BIAS},
        {MG "attention.indexer.k_norm.weight", "attn", SLOT_QSA_K_NORM},
        {MG "attention.indexer.k_norm.bias", "attn", SLOT_QSA_K_NORM_BIAS},
        {MG "ffn.ffn.w1.weight", "ffn", SLOT_FFN_UP}, {MG "ffn.ffn.w2.weight", "ffn", SLOT_FFN_DOWN},
        {MG "gate.weight", "moe", SLOT_ROUTER}, {MG "router_biases", "moe", SLOT_ROUTER_BIAS},
        {MG "experts.%d.w1.weight", "moe", SLOT_EXPERT_UP}, {MG "experts.%d.w2.weight", "moe", SLOT_EXPERT_DOWN},
        {MG "shared_experts.w1.weight", "moe", SLOT_SHARED_UP}, {MG "shared_experts.w2.weight", "moe", SLOT_SHARED_DOWN},
        {MG "routed_expert_down_proj.weight", "moe", SLOT_LATENT_DOWN},
        {MG "routed_expert_norm.weight", "moe", SLOT_LATENT_NORM},
        {MG "routed_expert_up_proj.weight", "moe", SLOT_LATENT_UP},
    },
    // The vision tower and its adapter; the multi-token-prediction head (not bound yet).
    .ignored = {"vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.", "mtp_"},
    .companions = {{".qscale_weight", ".weight", true}, {"_scale", NULL, true}},
    .matrices = {
        {"q", "delta", SLOT_DELTA_Q}, {"k", "delta", SLOT_DELTA_K}, {"v", "delta", SLOT_DELTA_V},
        {"z", "delta", SLOT_DELTA_Z}, {"o", "delta", SLOT_DELTA_OUT},
        {"q", "attn", SLOT_Q}, {"k", "attn", SLOT_K}, {"v", "attn", SLOT_V}, {"o", "attn", SLOT_O},
        {"up", "ffn", SLOT_FFN_UP}, {"down", "ffn", SLOT_FFN_DOWN}, {"experts", "moe", SLOT_EXPERT_UP},
        {"shared_up", "moe", SLOT_SHARED_UP}, {"shared_down", "moe", SLOT_SHARED_DOWN},
        {"latent_down", "moe", SLOT_LATENT_DOWN}, {"latent_up", "moe", SLOT_LATENT_UP}, {"index_q", "attn", SLOT_QSA_Q},
    },
    .matrix_blocks = {5, 5, 5, 5, 5, 8, 8, 8, 8, 2, 2, 12, 12, 12, 12, 12, 8},
    .residual = RESIDUAL_STREAMS, .checkpoint_layout = CHECKPOINT_BOUND_TEXT_V1,
};

static bool null_or(const struct json *object, const char *key, const char *value)
{
    const struct json *j = json_get(object, key);
    return !j || j->type == JSON_NULL || (value && j->type == JSON_STRING && !strcmp(j->string, value));
}

const struct recipe *params_recipe(const struct json *params)
{
    check(!strcmp(json_string(params, "layer_naming_convention", ""), "megatron") && json_get(params, "hybrid_layer_pattern"),
          "params.json: only Megatron-named hybrid_layer_pattern checkpoints are supported");
    const struct json *gdp = json_get(params, "gdp"), *dsa = json_get(params, "dsa"), *moe = json_get(params, "moe");
    const struct json *wide = json_get(json_get(params, "residual"), "wide_residual");
    check(!strcmp(json_string(params, "ffn_type", ""), "squared_relu") && json_number(params, "squared_relu_tanh_clamp_scale", 0) > 0
          && !strcmp(json_string(params, "nope", ""), "nope") && !json_bool(params, "ssmax_scaling", false)
          && !json_bool(params, "lerope", false) && !json_bool(params, "tied_embeddings", false)
          && null_or(params, "yarn", NULL) && null_or(params, "llama_4_scaling", NULL) && null_or(params, "kv_sharing", NULL)
          && null_or(params, "softmax_tanh_gating", NULL) && null_or(params, "q_lora_rank", NULL)
          && null_or(params, "ragged_attention", NULL),
          "params.json: unsupported FFN, positional or attention variant");
    check(gdp && !strcmp(json_string(gdp, "output_gate", ""), "mamba2")
          && !strcmp(json_string(json_get(gdp, "decay"), "activation", ""), "softplus")
          && null_or(json_get(gdp, "decay"), "lower_bound", NULL) && json_number(gdp, "num_householder", 1) >= 1,
          "params.json: unsupported delta-rule mixer (gdp)");
    check(moe && !strcmp(json_string(moe, "renorm_strategy", ""), "NORMALIZED_SIGMOID")
          && !strcmp(json_string(moe, "router_bias_space", ""), "score") && json_bool(moe, "use_load_balancing_bias", false)
          && json_bool(moe, "expert_latent_rms_norm", false) && json_bool(moe, "shortcut_moe_pos1", false)
          && json_number(moe, "num_shared_experts", 0) == 1 && json_number(moe, "num_expert_groups", 1) == 1
          && json_number(moe, "route_every_n", 1) == 1 && json_number(moe, "first_k_dense_replace", 0) == 0,
          "params.json: unsupported MoE routing (moe)");
    check(wide && !json_bool(wide, "wide_embedding", true) && null_or(json_get(params, "residual"), "residual_discount", NULL),
          "params.json: unsupported residual");
    check(dsa && json_number(dsa, "rope_head_dim", -1) == 0 && !json_bool(dsa, "ssmax_scaling", false),
          "params.json: unsupported sparse attention (dsa)");
    // Dynamic activations: those of the block-scaled matrices' products, FP8 E4M3 blocks of 32 under UE8M0 scales.
    const struct json *quantization = json_get(params, "quantization");
    check(!json_bool(quantization, "qdynamic_act", false)
          || (!strcmp(json_string(quantization, "qformat_act", ""), "fp8_e4m3")
              && !strcmp(json_string(quantization, "qscheme_act", ""), "BLOCK")
              && json_number(quantization, "block_size_in", 0) == 32 && json_bool(quantization, "use_ue8m0_for_qscales", false)),
          "params.json: unsupported dynamic activation quantization");
    // The index's selection is shared between attention layers by dsa.sharing: every attention layer computing its own
    // ("full") is supported; a layer reusing another's selection ("shared") is not.
    const struct json *sharing = json_get(dsa, "sharing");
    if (sharing && sharing->type != JSON_NULL) {
        const char *pattern = json_string(params, "hybrid_layer_pattern", ""), *at = json_string(dsa, "sharing", "");
        for (size_t i = 0; *at || pattern[i]; ++i) {
            const size_t n = strcspn(at, ",");
            check(pattern[i] && n, "params.json: dsa.sharing does not list one entry per layer");
            check(strncmp(at, "shared", n) || n != 6, "params.json: dsa.sharing \"shared\" (a reused index selection) is not supported");
            check(pattern[i] == '*' ? n == 4 && !strncmp(at, "full", 4) : n == 3 && !strncmp(at, "off", 3),
                  "params.json: dsa.sharing entry %zu does not match the layer pattern", i);
            at += n + (at[n] == ',');
        }
    }
    return &megatron_hybrid;
}

const struct recipe recipes[] = {
    DENSE("llama"), DENSE("mistral"), DENSE("qwen2"), DENSE("qwen3"),
    {"qwen2_moe", NULL, {DECODER_KEYS, {F_RENORMALIZE, "norm_topk_prob", 0}}, .blocks = {DECODER_BLOCK(TECH_MOE)},
     DECODER_ENDS, .tensors = {QWEN_MOE_TENSORS}, .matrices = {MOE_MATRICES}},
    {"qwen3_moe", NULL, {DECODER_KEYS, {F_RENORMALIZE, "norm_topk_prob", 0}}, .blocks = {DECODER_BLOCK(TECH_MOE)},
     DECODER_ENDS, .tensors = {QWEN_MOE_TENSORS}, .matrices = {MOE_MATRICES}},
    {"mixtral", NULL, {DECODER_KEYS, {F_RENORMALIZE, NULL, 1}}, .blocks = {DECODER_BLOCK(TECH_MOE)}, DECODER_ENDS,
     .tensors = {DECODER_TENSORS, {L "block_sparse_moe.gate.weight", "mlp", SLOT_ROUTER},
                 {L "block_sparse_moe.experts.%d.w1.weight", "mlp", SLOT_EXPERT_GATE},
                 {L "block_sparse_moe.experts.%d.w3.weight", "mlp", SLOT_EXPERT_UP},
                 {L "block_sparse_moe.experts.%d.w2.weight", "mlp", SLOT_EXPERT_DOWN}},
     .matrices = {MOE_MATRICES}},
    {"inkling2_loop", "text_config",
     {{F_LAYERS, "num_hidden_layers", 0}, {F_WIDTH, "hidden_size", 0}, {F_VOCAB, "vocab_size", 0},
      {F_READOUT, "unpadded_vocab_size", 0}, {F_CONTEXT, "model_max_length", 0}, {F_HIDDEN, "intermediate_size", 0},
      {F_HEADS, "num_attention_heads", 0}, {F_KV_HEADS, "num_key_value_heads", 0}, {F_HEAD_DIM, "head_dim", 0},
      {F_LOCAL_HEADS, "swa_num_attention_heads", 0}, {F_LOCAL_KV_HEADS, "swa_num_key_value_heads", 0},
      {F_LOCAL_HEAD_DIM, "swa_head_dim", 0}, {F_EPS, "rms_norm_eps", 1e-6}, {F_WINDOW, "sliding_window_size", 0},
      {F_EXTENT, "rel_extent", 0}, {F_EXPERTS, "n_routed_experts", 0}, {F_TOP_K, "num_experts_per_tok", 0},
      {F_RENORMALIZE, NULL, 1}, {F_ROUTE_SCALE, "route_scale", 1}, {F_GATE_CAP, "mlp_gate_softcap", 0},
      {F_UP_CAP, "mlp_up_softcap", 0}, {F_D_REL, "d_rel", 0}, {F_TAPS, "sconv_kernel_size", 4},
      {F_BLOCK, "n_layers_per_attn_res_block", 0}, {F_LOOP_START, "loop_config.core_start", 0},
      {F_LOOP_END, "loop_config.core_end", 0}, {F_PASSES, "loop_config.num_passes", 0},
      {F_RANK, "loop_config.gate_rank", 0}, {F_QK_CLIP, "qk_l2_clip_threshold", 0},
      {F_REL_CLIP, "rel_l2_clip_threshold", 0}, {F_LOG_FLOOR, "log_scaling_n_floor", 0},
      {F_LOG_ALPHA, "log_scaling_alpha", 0}, {F_LOGIT_CAP, "final_logit_softcapping", 0}},
     .kind_key = "layer_types", .kind_values = {"hybrid_sliding", "hybrid"}, .ids_key = "local_layer_ids", .period = 6,
     .block_of = {{0, 2}, {1, 3}},
     .blocks = {
         {"sliding", {OP(TECH_READ, "attn_res", 0, 0, 0, 1, 0, 0, 0, 1), OP(TECH_NORM, "attn_norm", 1, 0, 0, 2, 0, 0, 0, 0),
                      OP(TECH_ATTENTION, "attn", 2, 0, 0, 3, 0, 0, SLIDING, 0),
                      OP(TECH_CONV, "attn_conv", 3, 0, 0, 3, 0, 0, 0, 0),
                      OP(TECH_WRITE, "write", 3, 0, 0, 4, 0, 0, OP_PARTIAL, 0),
                      OP(TECH_READ, "mlp_res", 4, 0, 0, 1, 0, 0, 0, 1), OP(TECH_NORM, "mlp_norm", 1, 0, 0, 2, 0, 0, 0, 0),
                      INKLING_MLP(2, 3, 4)}},
         {"full", {OP(TECH_READ, "attn_res", 0, 0, 0, 1, 2, 3, 0, 3), OP(TECH_NORM, "q_norm", 1, 0, 0, 5, 0, 0, 0, 0),
                   OP(TECH_NORM, "k_norm", 2, 0, 0, 6, 0, 0, 0, 0), OP(TECH_NORM, "v_norm", 3, 0, 0, 7, 0, 0, 0, 0),
                   OP(TECH_ATTENTION, "attn", 5, 6, 7, 1, 0, 0, FULL, 0),
                   OP(TECH_CONV, "attn_conv", 1, 0, 0, 1, 0, 0, 0, 0),
                   OP(TECH_WRITE, "write", 1, 0, 0, 4, 0, 0, OP_PARTIAL, 0),
                   OP(TECH_READ, "mlp_res", 4, 0, 0, 2, 0, 0, 0, 1), OP(TECH_NORM, "mlp_norm", 2, 0, 0, 3, 0, 0, 0, 0),
                   INKLING_MLP(3, 1, 4)}},
         {"sliding looped", {OP(TECH_READ, "attn_res", 0, 0, 0, 1, 0, 0, 0, 1),
                             OP(TECH_MESSAGE, "ctl_q", 1, 0, 0, 5, 0, 0, 0, 0),
                             OP(TECH_MESSAGE, "ctl_k", 1, 0, 0, 6, 0, 0, 0, 1),
                             OP(TECH_MESSAGE, "ctl_v", 1, 0, 0, 7, 0, 0, 0, 2),
                             OP(TECH_NORM, "attn_norm", 5, 0, 0, 5, 0, 0, 0, 0),
                             OP(TECH_NORM, "attn_norm", 6, 0, 0, 6, 0, 0, 0, 0),
                             OP(TECH_NORM, "attn_norm", 7, 0, 0, 7, 0, 0, 0, 0),
                             OP(TECH_ATTENTION, "attn", 5, 6, 7, 2, 0, 0, SLIDING | OP_THREE, 0),
                             OP(TECH_CONV, "attn_conv", 2, 0, 0, 2, 0, 0, 0, 0),
                             OP(TECH_WRITE, "write", 2, 0, 0, 4, 0, 0, OP_PARTIAL, 0),
                             OP(TECH_READ, "mlp_res", 4, 0, 0, 1, 0, 0, 0, 1),
                             OP(TECH_MESSAGE, "ctl_mlp", 1, 0, 0, 2, 0, 0, 0, 3),
                             OP(TECH_NORM, "mlp_norm", 2, 0, 0, 2, 0, 0, 0, 0), INKLING_MLP(2, 3, 4)}},
         {"full looped", {OP(TECH_READ, "attn_res", 0, 0, 0, 1, 2, 3, 0, 3),
                          OP(TECH_MESSAGE, "ctl_q", 1, 0, 0, 5, 0, 0, 0, 0),
                          OP(TECH_MESSAGE, "ctl_k", 2, 0, 0, 6, 0, 0, 0, 1),
                          OP(TECH_MESSAGE, "ctl_v", 3, 0, 0, 7, 0, 0, 0, 2),
                          OP(TECH_NORM, "q_norm", 5, 0, 0, 5, 0, 0, 0, 0), OP(TECH_NORM, "k_norm", 6, 0, 0, 6, 0, 0, 0, 0),
                          OP(TECH_NORM, "v_norm", 7, 0, 0, 7, 0, 0, 0, 0),
                          OP(TECH_ATTENTION, "attn", 5, 6, 7, 1, 0, 0, FULL, 0),
                          OP(TECH_CONV, "attn_conv", 1, 0, 0, 1, 0, 0, 0, 0),
                          OP(TECH_WRITE, "write", 1, 0, 0, 4, 0, 0, OP_PARTIAL, 0),
                          OP(TECH_READ, "mlp_res", 4, 0, 0, 2, 0, 0, 0, 1),
                          OP(TECH_MESSAGE, "ctl_mlp", 2, 0, 0, 3, 0, 0, 0, 3),
                          OP(TECH_NORM, "mlp_norm", 3, 0, 0, 3, 0, 0, 0, 0), INKLING_MLP(3, 1, 4)}}},
     .prologue = {OP(TECH_EMBED, "embed", 0, 0, 0, 0, 0, 0, 0, 0), OP(TECH_NORM, "embed_norm", 0, 0, 0, 0, 0, 0, 0, 0)},
     .epilogue = {OP(TECH_READ, "out_res", 0, 0, 0, 0, 0, 0, 0, 1), OP(TECH_NORM, "norm", 0, 0, 0, 0, 0, 0, 0, 0),
                  OP(TECH_UNEMBED, "head", 0, 0, 0, 0, 0, 0, 0, 0)},
     .tensors = {{"model.llm.embed.weight", "embed", SLOT_EMBED_WEIGHT},
                 {"model.llm.embed_norm.weight", "embed_norm", SLOT_NORM_WEIGHT},
                 {"model.llm.norm.weight", "norm", SLOT_NORM_WEIGHT},
                 {"model.llm.unembed.weight", "head", SLOT_UNEMBED_WEIGHT},
                 {"model.llm.attn_res.output_query", "out_res", SLOT_READ_QUERIES},
                 {"model.llm.attn_res.attn_queries.%d", "attn_res", SLOT_READ_QUERIES, 0, -1},
                 {"model.llm.attn_res.mlp_queries.%d", "mlp_res", SLOT_READ_QUERIES},
                 {I "attn_norm.weight", "attn_norm", SLOT_NORM_WEIGHT},
                 {I "q_input_norm.weight", "q_norm", SLOT_NORM_WEIGHT},
                 {I "k_input_norm.weight", "k_norm", SLOT_NORM_WEIGHT},
                 {I "v_input_norm.weight", "v_norm", SLOT_NORM_WEIGHT},
                 {I "mlp_norm.weight", "mlp_norm", SLOT_NORM_WEIGHT},
                 {I "attn.wq_du.weight", "attn", SLOT_Q}, {I "attn.wk_dv.weight", "attn", SLOT_K},
                 {I "attn.wv_dv.weight", "attn", SLOT_V}, {I "attn.wo_ud.weight", "attn", SLOT_O},
                 {I "attn.gate_attn.weight", "attn", SLOT_GATE}, {I "attn.attn_sink_proj.weight", "attn", SLOT_SINK},
                 {I "attn.wr_du.weight", "attn", SLOT_RELATIVE},
                 {I "attn.q_l2_clip.scale", "attn", SLOT_Q_SCALE},
                 {I "attn.rel_l2_clip.scale", "attn", SLOT_RELATIVE_SCALE},
                 {I "attn.rel_logits_proj.proj", "attn", SLOT_RELATIVE_PROJ},
                 {I "attn.k_sconv.weight", "attn", SLOT_K_CONV}, {I "attn.v_sconv.weight", "attn", SLOT_V_CONV},
                 {I "attn.k_sconv.static_w", "attn", SLOT_K_CONV}, {I "attn.v_sconv.static_w", "attn", SLOT_V_CONV},
                 {I "attn.k_sconv.weight_proj", "attn", SLOT_K_DYNAMIC},
                 {I "attn.v_sconv.weight_proj", "attn", SLOT_V_DYNAMIC},
                 {I "attn_sconv.weight", "attn_conv", SLOT_CONV_WEIGHT},
                 {I "mlp_sconv.weight", "mlp_conv", SLOT_CONV_WEIGHT},
                 {I "mlp.gate.weight", "mlp", SLOT_ROUTER}, {I "mlp.gate.bias", "mlp", SLOT_ROUTER_BIAS},
                 {I "mlp.experts.w13_weight", "mlp", SLOT_EXPERT_GATE_UP, 2},
                 {I "mlp.experts.w2_weight", "mlp", SLOT_EXPERT_DOWN},
                 CONTROLLER("attn", "ctl_q"), CONTROLLER("k", "ctl_k"), CONTROLLER("v", "ctl_v"),
                 CONTROLLER("mlp", "ctl_mlp"),
                 {"model.llm.middle_cycle_cross_pass_queries", "ctl_q", SLOT_MESSAGE_QUERY, 0, 0, 2, 0},
                 {"model.llm.middle_cycle_cross_pass_queries", "ctl_mlp", SLOT_MESSAGE_QUERY, 0, 0, 2, 1},
                 {"model.llm.middle_cycle_cross_pass_kv_queries", "ctl_k", SLOT_MESSAGE_QUERY, 0, 0, 2, 0},
                 {"model.llm.middle_cycle_cross_pass_kv_queries", "ctl_v", SLOT_MESSAGE_QUERY, 0, 0, 2, 1}},
     .ignored = {"model.visual."}, .companions = {{"_scale"}, {"_amax"}, {"_outer_scale_denominator"}},
     .matrices = {{"q", "attn", SLOT_Q}, {"k", "attn", SLOT_K}, {"v", "attn", SLOT_V}, {"gate", "attn", SLOT_GATE},
                  {"o", "attn", SLOT_O}, {"experts", "mlp", SLOT_EXPERT_GATE_UP}},
     .residual = RESIDUAL_BLOCK_ATTENTION, .checkpoint_layout = CHECKPOINT_LOOPED_TEXT_V1},
};
const unsigned recipe_count = sizeof(recipes) / sizeof(*recipes);
