// The runtime of a compiled model: the lowering's schedule.h (dimensions, rotation signs, the offset and width of
// every operand) and a read-only __MODEL,__weights payload of 4-row quantized tiles and FP16 vectors. A MoE model's
// experts are in a file next to the binary (OUTPUT.experts).
#include <arm_neon.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <math.h>
#include <os/os_sync_wait_on_address.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>

#include "expert_format.h"
#include "expert_layout.h"
#include "tech/e4m3_blocks.h"
#include "tech/kv_head_formats.h"

// round_input: the matrix's products read their input rounded to E4M3 blocks (tech/e4m3_blocks.h; the composition's
// binding round_input, the checkpoint's dynamic FP8 activations), when MODEL_FP8_INPUTS=1 selects it (fp8_inputs).
struct weight { size_t offset; unsigned bits; bool round_input; };
// Off by default: on a 6-layer cut of the hybrid checkpoint the rounding moved the native logits further from the FP32
// reference (which rounds), KL 0.0088 against 0.0084 nats per token, since it turns the int8 activations' small
// differences into whole E4M3 steps; prefill +2%, decode +0.5%.
static bool fp8_inputs;
// Table-format widths (runtime/tech/table.c): bits = WEIGHT_TABLE | 3 or 4, the matrix's 16 int8 levels in the
// TABLE_PREFIX bytes before offset, rows in panels of TABLE_PANEL. The compiler's QUANT_TABLE, TABLE_PREFIX, TABLE_PANEL.
#define WEIGHT_TABLE 16
#define TABLE_PREFIX 16
#define TABLE_PANEL 32
// An expert kept in its checkpoint's MXFP4 (the compiler's WIDTH_MX4, runtime/tech/mx4.h); lower defines MODEL_EXPERT_MX4.
#define WEIGHT_MX4 9
// The technologies' weight rows: lower's schedule.h has per block kind a struct of its ops' rows, one per layer of the
// kind, built from the composition's bindings (src/lower/lower.c). Vectors are byte offsets of FP16 values (the dense
// driver) or F32 ones (the general driver: gate on, the attention options' vectors), SIZE_MAX when the model has none;
// sink, relative and the dynamic convolutions' projections are BF16 matrices (tech/bf16.c).
struct attention_w {
    struct weight q, k, v, o;
    size_t bias_q, bias_k, bias_v, q_norm, k_norm;
    struct weight gate;
    size_t sink, relative, q_scale, relative_scale, relative_proj, k_conv, v_conv, k_dynamic, v_dynamic;
};
// A sparse index (tech/qsa_driver.c): per token the budget / group key groups its heads score highest, shared by heads.
// Rotated (q.bits 0): one BF16 q | k projection qk, RMSNorm (q_norm, k_norm) and the rotary prefix. Weighted (q.bits):
// queries a quantized projection q of the input LayerNorm'ed (q_norm, q_bias), keys the BF16 projection qk
// [dim][width] LayerNorm'ed (k_norm, k_bias), per-token head weights the BF16 projection weights [heads][width], no
// rotation, groups of 1; eps the LayerNorms'.
struct qsa_c {
    unsigned heads, dim, group, budget;
    size_t qk, q_norm, k_norm;
    struct weight q;
    size_t q_bias, k_bias, weights;
    float eps;
};
struct delta_w {
    struct weight qkv, z, a, b, out;  // bits 0: a BF16 matrix kept in the core payload
    size_t conv, a_log, dt_bias, norm;
    struct weight q, k, v;  // deltanet_p.split: the input projections in place of qkv
};
struct hyper_w { size_t norm, down, up, inject; };
struct stream_read_w { size_t logit, norm; };          // F32 vectors of tech/streams.c
struct stream_write_w { size_t logit, retention; };
#include "tech/ngram_hash.h"
struct ple_w { size_t key, value, norm_key, norm_query, norm_conv, conv; };
struct ple_layer_desc { unsigned layer; uint64_t offset, rows; struct ngram_hash_p hash; };
struct ffn_w { struct weight gate, up, down; };
struct message_w { size_t down, forget, gain, query; };  // a message gate: BF16 down, forget, gain; its read's F32 query
struct moe_w { size_t router, bias; };  // the router (FP16, or BF16 with moe_c.bf16_router) [experts][width]; its F32
                                         // selection bias, SIZE_MAX: none
struct shared_moe_w { size_t gate, up, down, mix; };  // BF16 core matrices; mix SIZE_MAX means ungated
// An expert collection (schedule.h, one per collection of the composition: a MoE op over its stored layers; an MTP
// head's experts would be a second): per stored layer its experts' extents in the expert file. The expert-tier service
// below serves every collection from the one file, budget and slot pool; base is the collection's first entry in the
// service's per-expert state (entry = base + layer * count + expert).
struct expert_collection {
    unsigned layers, count, hidden;  // experts per layer, their inner width (whole quantization groups)
    size_t base;
    const struct weight *table;      // per entry (from base): offset in the expert file and width (0 pruned, 1 T1)
    const unsigned *uses;            // per entry: the calibration's routing uses (the file's order)
};
// A MoE op instance's parameters (forward.h: one static const per op, from the composition's moe_p; tech/moe.c).
// Router: softmax over all experts, the top_k renormalized when renormalize; or sigmoid scores, the top_k of score +
// selection bias (the bias only selects), renormalized (+1e-20) and times scale. Expert FFN: SwiGLU, softcapped when
// gate_cap is set: tanh(g / gate_cap) gate_cap sigmoid(g) tanh(u / up_cap) up_cap. shared_hidden: a shared expert's
// width, 0 for none.
struct moe_c {
    const struct expert_collection *experts;
    unsigned top_k;
    bool sigmoid, renormalize;
    float scale, gate_cap, up_cap;
    unsigned shared_hidden;
    bool bf16_router;  // the router stored as BF16 (tech/bf16.c), else FP16
    float clamp, eps;  // clamp: gate-free experts, relu2(z) = (clamp max(tanh(z / clamp), 0))^2; eps: the latent norm's
    bool round_inputs; // gate-free experts: up and down read their inputs rounded to E4M3 blocks (tech/e4m3_blocks.h)
};
// A gate-free MoE's quantized matrices outside the experts (tech/ffn.c moe_latent): the latent reduction and expansion
// (bits 0: none) with the latent sum's RMSNorm, and the shared expert (up, down).
struct latent_moe_w { struct weight down, up; size_t norm; struct ffn_w shared; };
// A matrix phase of the prefetch plan (schedule.h's model_plan: every matrix phase of a token in run order, then the
// readout): the matrices one pool phase reads, idle workers prefetch them. count 0: not known before the phase runs (a
// MoE layer's experts).
struct ahead { unsigned count, rows[4], cols; struct weight weight[4]; bool gated; };
// Lowering writes a weight's round_input (and a MoE's round_inputs) only where it is set; elsewhere it is false.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#include "schedule.h"
#pragma clang diagnostic pop
#ifndef MODEL_QSA
#define MODEL_QSA 0
#endif
#if MODEL_QSA != 0 && MODEL_QSA != 1
#error MODEL_QSA must be zero or one
#endif
#if defined(MODEL_QSA_HAS_ADDENDUM) && !MODEL_QSA
#error MODEL_QSA_HAS_ADDENDUM requires MODEL_QSA
#endif
#if MODEL_QSA && (MODEL_CONTEXT < 1 || MODEL_CONTEXT > 1048576)
#error MODEL_QSA context must be within 1..1048576 positions
#endif
static bool qsa_enabled;
#ifndef MODEL_PLE_FORMAT
#define MODEL_PLE_FORMAT 0
#endif
#if MODEL_PLE_FORMAT < 0 || MODEL_PLE_FORMAT > 5
#error Unsupported PLE sidecar format
#endif

#include "tech/expf.h"
// State sizes come from schedule.h: MODEL_KV_LAYERS positional KV states (one
// per application of an attention without a window, any KV format), MODEL_RING_STATES window rings of MODEL_RING_SLOTS
// FP16 rows (sliding attention), MODEL_CONV_FLOATS of convolution rings. A dense composition has one positional state
// per layer and neither ring.
#ifndef MODEL_KV_LAYERS
#define MODEL_KV_LAYERS MODEL_LAYERS
#endif
#ifndef MODEL_RING_STATES
#define MODEL_RING_STATES 0
#define MODEL_RING_SLOTS 0
#endif
// Vocabulary pruning (modelc --languages): the readout has MODEL_READOUT rows, the kept tokens; logits and sampling
// work on rows, and token ids cross over only here. A dropped token can be read (its embedding row stays when the
// word matrix is tied) but never generated.
#ifdef MODEL_READOUT
static unsigned token_of(unsigned row) { return model_token_of[row]; }
static unsigned row_of(unsigned id) { return model_row_of[id]; }  // >= MODEL_READOUT: dropped
#else
#define MODEL_READOUT MODEL_VOCAB
#define MODEL_EMBED_PERMUTED 0
static unsigned token_of(unsigned row) { return row; }
static unsigned row_of(unsigned id) { return id; }
#endif
// Settings come from MODEL_<NAME> in the environment, or from the old QWEN_<NAME>.
#define SETTING(name) (getenv("MODEL_" name) ? getenv("MODEL_" name) : getenv("QWEN_" name))
// Thresholds the compiler measured on the target (src/lower/tune.c); these defaults come from measurements on Apple M4.
#ifndef TUNE_THREADS
#define TUNE_THREADS 0  // pool threads including main, 0: all active cores
#endif
#ifndef TUNE_SME_UNITS
#define TUNE_SME_UNITS 2  // 2: the E cluster's SME unit helps the P cluster's in prefill GEMMs
#endif
#ifndef TUNE_GPU_TOKENS
#define TUNE_GPU_TOKENS 96  // auto without SME: fewest prompt tokens for a GPU pass, one request
#endif
#ifndef TUNE_GPU_TOKENS_SERVE
#define TUNE_GPU_TOKENS_SERVE 48  // the same in serve, where the weights are already mapped for the GPU
#endif
#ifndef TUNE_GPU_GROUPS
#define TUNE_GPU_GROUPS 48  // fewest threadgroups for a 64-row Metal matmul tile, else 32 rows (metal.m, tile_for)
#endif
#ifndef TUNE_GPU_SHORT
#define TUNE_GPU_SHORT 96  // longest GPU pass with 16- or 32-token matmul tiles
#endif
#ifndef TUNE_GPU_SPLIT
#define TUNE_GPU_SPLIT 0  // 1: split-K for the Metal down matmul with too few threadgroups (faster, not bit-exact)
#endif
#ifndef TUNE_GPU_STAGING
#define TUNE_GPU_STAGING 0  // Metal matmul staging: 0 64-column steps, 1 32 in 8x8 blocks, 2 the same double-buffered
#endif
#ifndef GPU_PREFILL
#define GPU_PREFILL 0  // 1: prefill and score run the decoder layers on the GPU (metal.m, prefill.metal)
#endif
#ifndef MODEL_DSPARK
#define MODEL_DSPARK 0  // a compatible general driver captures the DSpark target visits
#endif
// The Metal path exists only when every op of the composition has a Metal kernel: lower's capability rule writes
// MODEL_GPU, and MODEL_GPU_LACKS names the first op without one (info prints it; link builds no Metal kernels then).
#ifndef MODEL_GPU
#define MODEL_GPU 0
#define MODEL_GPU_LACKS "no capability rule in the schedule"
#endif
#if !MODEL_GPU
#undef GPU_PREFILL
#define GPU_PREFILL 0
#endif
#if MODEL_QSA && (GPU_PREFILL || defined(MODEL_YARN_ORIGINAL))
#error QSA requires the fixed rotary or unrotated CPU attention driver
#endif
#if !GPU_HYBRID || !MODEL_GPU_HYBRID
#undef MODEL_GPU_HYBRID
#undef MODEL_GPU_HYBRID_RESIDUAL
#undef MODEL_GPU_HYBRID_MESSAGE
#undef MODEL_GPU_HYBRID_CONV
#undef MODEL_GPU_HYBRID_EXPERT
#undef MODEL_GPU_HYBRID_ATTENTION
#define MODEL_GPU_HYBRID 0
#define MODEL_GPU_HYBRID_RESIDUAL 0
#define MODEL_GPU_HYBRID_MESSAGE 0
#endif
#ifndef MODEL_GPU_HYBRID_CONV
#define MODEL_GPU_HYBRID_CONV 0
#endif
#ifndef MODEL_GPU_HYBRID_EXPERT
#define MODEL_GPU_HYBRID_EXPERT 0
#endif
#ifndef MODEL_GPU_HYBRID_ATTENTION
#define MODEL_GPU_HYBRID_ATTENTION 0
#endif
#include "metal_metrics.h"
static struct metal_request metal_request = {.backend = "cpu"};
#if GPU_PREFILL || MODEL_GPU_HYBRID
#include "metal.h"
#include "metal_workspace.h"
static const char *metal_refusal;
#endif
#include "metal_plan.h"
#if MODEL_GPU_HYBRID
static bool hybrid_available, hybrid_prefill, hybrid_verifying;
static unsigned hybrid_ops;
static unsigned hybrid_residual_batches, hybrid_message_batches, hybrid_bf16_batches, hybrid_conv_batches;
static unsigned hybrid_expert_batches, hybrid_attention_full_batches, hybrid_attention_ring_batches, hybrid_attention_fallbacks;
// MODEL_GPU_BATCH=1: the routed experts of 1 to 8 rows in one Metal command, read in place (tech/moe.c expert_batch). main
// sets the calls when it opens, null otherwise. bound: the prefix and the active slots are mapped for the GPU (expert_unbind).
static struct {
    bool (*visit)(const struct gpu_batch_expert *experts, unsigned count, unsigned tokens, const float *x, float *out);
    bool (*bind)(const void *bytes, size_t length);
    void (*softcap)(float gate_cap, float up_cap);
    bool bound;
    unsigned visits;
} gpu_batch;
#endif
#define QUANT_GROUP 64
#define MAX_2(a, b) ((a) > (b) ? (a) : (b))
#ifdef MODEL_FFN_HIDDEN  // a dense FFN's down reads its own hidden, wider than the experts' (12288 against 4096)
#define MAX_COLS MAX_2(MAX_2(MAX_2(MODEL_HIDDEN, MODEL_WIDTH), MODEL_Q), MODEL_FFN_HIDDEN)
#else
#define MAX_COLS MAX_2(MAX_2(MODEL_HIDDEN, MODEL_WIDTH), MODEL_Q)  // matrix inputs: width, hidden, attention (o)
#endif
_Static_assert(MODEL_HEAD_WIDTH % 64 == 0 || (MODEL_HEAD_WIDTH < 64 && MODEL_HEAD_WIDTH % 16 == 0),
               "attention kernels take heads in slices of 64 dimensions, or one slice of 16, 32 or 48");

static void check(bool valid, const char *description)
{
    if (!valid) {
        fprintf(stderr, "%s\n", description);
        exit(EXIT_FAILURE);
    }
}

static unsigned number(const char *text, unsigned maximum, const char *description)
{
    char *end;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    check(!errno && end != text && *end == '\0' && value > 0 && value <= maximum, description);
    return (unsigned)value;
}

static double milliseconds(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6;
}

// e^x for |x| <= 88 (Cephes expf polynomial, relative error ~1e-7).
static inline float32x4_t exp_neon(float32x4_t x)
{
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88)), vdupq_n_f32(-88));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0.693359375f)), n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), vdupq_n_f32(1.9875691500e-4f), r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1)), p, vmulq_f32(r, r));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}

// silu(gate) * up, four rows at a time.
static inline float32x4_t silu_up(float32x4_t gate, float32x4_t up)
{
    return vmulq_f32(vdivq_f32(gate, vaddq_f32(vdupq_n_f32(1), exp_neon(vnegq_f32(gate)))), up);
}

// The KV cache holds FP16 keys and values (half the memory and the decode attention traffic of FP32), or rows of
// 8-bit values (int8, or e4m3 bits) with one scale per (position, KV head): KV_FORMAT, MODEL_KV=0..4 (FP16, int8,
// e4m3, int8 keys with FP16 values, KIVI keys). Per layer: keys [context][MODEL_KV], values [context][MODEL_KV], then
// for the 8-bit rows key and value scales [context][MODEL_KV_HEADS]. FP16 and KIVI have a Metal path.
// KIVI (MODEL_KV=4): FP16 keys and values, and beside them each complete group of KIVI_GROUP positions' keys in int8
// with one scale per (group, channel) (Qwen2.5's key outliers are per channel): after all layers' FP16 keys and values
// (the FP16 layout, which Metal prefill writes as it is), per layer codes [context][MODEL_KV], then scales
// [context / KIVI_GROUP][MODEL_KV]; none written while the context is at most KIVI_FROM positions. Decode reads the codes (SDOT, the
// channel scales folded into the query) from KIVI_FROM positions on; the FP16 keys serve the rest, the last open
// group and the SME prefill, so below KIVI_FROM decode equals FP16 bit for bit. The CPU fills the codes of complete
// groups in each layer's next block_step, after a GPU pass too (all its groups at once, at the first decode token).
// 0.5B, 11 rows of 4,096 tokens: NLL +0.0004 +- 0.0003 against FP16 (groups of 32: +0.0005 +- 0.0005), int8 rows +0.024.
// KIVI keeps the FP16 keys (+25% cache memory). Compact KV releases completed groups of FP16 keys.
// Compact (MODEL_KV=5): KIVI's int8 keys without the FP16 copy, and int8 values per (position, head), rotated as in
// format 1: about half of FP16. The layout is group-major: after a ring of FP16 keys, group g holds
// positions [g KIVI_GROUP, (g + 1) KIVI_GROUP) of every layer, per (layer, KV head) a block of KIVI_GROUP rows [key
// codes | value codes], then the keys' scales per channel and the values' per row. A position's address is computed
// from its group, so later tiers can page, spill and select whole groups. The ring holds each layer's FP16 keys of its
// last two groups (position mod 2 KIVI_GROUP): the open group, which decode reads in FP16, and the one before, so that
// a draft's rejected positions can reopen a group they completed. A group's keys go to codes when it completes (the
// CPU, from the ring); values go to int8 as they are stored. Metal reads FP16 only: a GPU pass runs on a transient
// FP16 copy, and the CPU packs what it wrote (shadow_open, shadow_pack); decode stays on the CPU.
typedef float16_t kv_t;
enum { KV_FP16, KV_INT8, KV_E4M3, KV_INT8_KEYS, KV_KIVI, KV_COMPACT };
#ifndef KIVI_GROUP
#define KIVI_GROUP 128
#endif
// The attention capability mask uses bit f for KV format f: tech/attention.c keeps all six. MODEL_KV outside them is refused
// (said on stderr, FP16), a KV_FORMAT outside them does not compile, and info prints them for tune.c, whose KV sweep
// takes only these.
#ifndef MODEL_KV_FORMATS
#define MODEL_KV_FORMATS 0x3f
#endif
#define ACTIVE_KV_FORMATS (MODEL_KV_FORMATS & KV_HEAD_FORMATS(MODEL_HEAD_WIDTH))
// Default state, the one home of the policy: without a measured KV_FORMAT (a binary from link alone, for another
// target, a tune that did not finish, or a tune whose sweep kept FP16, which then writes no KV knob) KIVI keys from
// 8,192 positions where the target has SME (on the 0.5B +0.0005 +- 0.0002 nat on
// 4,096-token rows for ~+20% decode at 16k); below 8,192 positions bit for bit FP16, and a cache of at most 8,192
// positions has no codes.
#if !defined(KV_FORMAT) && defined(__ARM_FEATURE_SME2) && (ACTIVE_KV_FORMATS & 0x10)
#define KV_FORMAT KV_KIVI
#ifndef KIVI_FROM
#define KIVI_FROM 8192
#endif
#endif
#ifndef KIVI_FROM
#define KIVI_FROM 1024
#endif
static unsigned kivi_from = KIVI_FROM;  // MODEL_KIVI_FROM

// The element type of the keys (side 0) or values (1) of a format: KV_FP16, KV_INT8 or KV_E4M3 (compact: FP16 keys
// in the ring, codes beside them as in KIVI).
static inline unsigned kv_side(unsigned format, unsigned side)
{
    return format == KV_INT8_KEYS ? (side ? KV_FP16 : KV_INT8) : format == KV_KIVI ? KV_FP16
           : format == KV_COMPACT ? (side ? KV_INT8 : KV_FP16) : format;
}

static inline size_t kv_bytes(unsigned type)
{
    return type == KV_FP16 ? sizeof(kv_t) : 1;
}
#ifndef KV_FORMAT
#define KV_FORMAT KV_FP16
#endif
_Static_assert(ACTIVE_KV_FORMATS >> KV_FORMAT & 1, "KV_FORMAT: not a format this model's attention keeps (ACTIVE_KV_FORMATS)");
#include "tech/kv_spill.h"
static struct kv_spill kv_spill;
static bool kv_spill_enabled;
static size_t kv_spill_hot_limit;
struct compiled_workspace {
    float logits[MODEL_READOUT], frequency[MODEL_HEAD_WIDTH / 2];
    void *cache;
};
static float rope_gain = 1;  // cos and sin times it: YaRN's attention factor at the current scale (rope_rotate)
// context: the layout's positions per layer, KV_POSITIONS (fixed: the cache is one reservation, see kv_reserve).
struct compiled_model { struct compiled_workspace *work; unsigned context, format; };

// One position of one layer, KIVI's codes aside.
static size_t kv_position_bytes(unsigned format)
{
    return MODEL_KV * (kv_bytes(kv_side(format, 0)) + kv_bytes(kv_side(format, 1)))
           + (format == KV_FP16 || format == KV_KIVI ? 0 : 2 * MODEL_KV_HEADS * sizeof(float));
}

// One layer's KIVI codes and channel scales: none unless decode can reach kivi_from.
static size_t kivi_bytes(unsigned format, unsigned context)
{
    return format == KV_KIVI && context > kivi_from
               ? (size_t)context * MODEL_KV + (size_t)(context / KIVI_GROUP) * MODEL_KV * sizeof(float) : 0;
}

// Compact: a row of key and value codes; a block (one group, layer and KV head) of rows, the keys' channel scales and
// the values' row scales; a group of all layers' blocks; the ring.
#define COMPACT_ROW (2 * MODEL_HEAD_WIDTH)
#define COMPACT_BLOCK ((size_t)KIVI_GROUP * COMPACT_ROW + (MODEL_HEAD_WIDTH + KIVI_GROUP) * sizeof(float))
#define COMPACT_GROUP ((size_t)MODEL_KV_LAYERS * MODEL_KV_HEADS * COMPACT_BLOCK)
#define COMPACT_RING ((size_t)MODEL_KV_LAYERS * 2 * KIVI_GROUP * MODEL_KV * sizeof(kv_t))
#define RING_BYTES ((size_t)MODEL_RING_STATES * 2 * MODEL_RING_SLOTS * MODEL_KV * sizeof(kv_t))

static size_t kv_cache_bytes(unsigned format, unsigned context)
{
    if (format == KV_COMPACT) return COMPACT_RING + (size_t)((context + KIVI_GROUP - 1) / KIVI_GROUP) * COMPACT_GROUP;
    return (size_t)MODEL_KV_LAYERS * ((size_t)context * kv_position_bytes(format) + kivi_bytes(format, context));
}

struct kv_layer {
    void *keys, *values;
    float *key_scales, *value_scales;
    int8_t *codes;       // KIVI: the int8 keys, key_scales their channel scales; compact: the layer's block of group 0
    unsigned quantized;  // KIVI: decode reads codes below this position; compact: at least below this one
    unsigned *ring;      // compact: the groups the two halves of the ring (keys) hold
};
static unsigned compact_ring[MODEL_KV_LAYERS][2];

static struct kv_layer compact_key_ring(void *cache, unsigned layer)
{
    return (struct kv_layer){.keys = (kv_t *)cache + (size_t)layer * 2 * KIVI_GROUP * MODEL_KV,
                             .ring = compact_ring[layer]};
}

static struct kv_layer kv_layer(void *cache, unsigned context, unsigned format, unsigned layer)
{
    if (format == KV_COMPACT) {
        struct kv_layer l = compact_key_ring(cache, layer);
        l.codes = (int8_t *)cache + COMPACT_RING + (size_t)layer * MODEL_KV_HEADS * COMPACT_BLOCK;
        return l;
    }
    unsigned char *keys = (unsigned char *)cache + (size_t)layer * context * kv_position_bytes(format);
    const size_t key_bytes = (size_t)context * MODEL_KV * kv_bytes(kv_side(format, 0));
    const size_t value_bytes = (size_t)context * MODEL_KV * kv_bytes(kv_side(format, 1));
    struct kv_layer l = {keys, keys + key_bytes, NULL, NULL, NULL, 0, NULL};
    if (kivi_bytes(format, context)) {
        l.codes = (int8_t *)cache + (size_t)MODEL_KV_LAYERS * context * kv_position_bytes(format) + layer * kivi_bytes(format, context);
        l.key_scales = (float *)(l.codes + (size_t)context * MODEL_KV);
    } else if (format == KV_INT8 || format == KV_E4M3 || format == KV_INT8_KEYS)
        l.key_scales = (float *)(keys + key_bytes + value_bytes), l.value_scales = l.key_scales + (size_t)context * MODEL_KV_HEADS;
    return l;
}

// The KV is one reservation for the binary's whole context. It grows by
// 16 KB page as positions are written, with no copy and no up-front size, and its addresses never move. Assumptions
// (Apple Silicon, macOS 14+, measured on the M4):
// - Anonymous mmap memory has no page until one is touched (zero fill on first write), so the reservation is address
//   space only and no mprotect is needed. mach_vm_allocate would give the same; mmap carries a vmmap tag.
// - The layout's stride is KV_POSITIONS, MODEL_CONTEXT rounded up to 8,192 positions, so each layer's FP16 key and
//   value regions (KV_POSITIONS x MODEL_KV x 2 B) start on a 16 KB page. Metal's newBufferWithBytesNoCopy needs a page
//   aligned pointer and length, and the GPU wraps each layer's used prefix only: Metal wires the whole range a command
//   buffer uses while it runs (a 4 GB wrap of an untouched range raised the system's wired pages by 4.1 GB), so it
//   must never wrap the reservation.
// - Truncation gives back the dead pages at the same virtual addresses. With a joint memory budget, remap them
//   so their resident bytes are available to the expert cache immediately. Without it, FREE_REUSABLE keeps the
//   address and FREE_REUSE marks the page in use again before it is written (kv_grow).
#define KV_POSITIONS (((unsigned)MODEL_CONTEXT + 8191) / 8192 * 8192)
static unsigned kv_valid, kv_released;  // positions below kv_valid may be written; [kv_valid, kv_released) released
static void kv_advise(const struct compiled_model *model, unsigned from, unsigned to, int advice);
static size_t kv_grown_bytes(const struct compiled_model *model);
static size_t kv_resident_bytes(const struct compiled_model *model, unsigned positions);
static void memory_fit(void);

// The process shares one memory budget. Reserve the core, workspace and fixed rings first;
// the resident KV grows out of the remaining budget for the expert prefix and slots. MODEL_BUDGET separately caps
// the experts. Memory pressure (or MODEL_PRESSURE=warn|critical[@position] to simulate one) halves the
// active slots on warn and takes them to that floor on critical; normal gives them back. None of this changes outputs:
// a slot only says where an expert's bytes are, and a miss blocks.
// Hook for 4b (ARC across the two caches, Megiddo and Modha 2003): each cache keeps ghosts of the last GHOST_BYTES it
// evicted, and a ghost hit adds the miss's cost to ghost_ms. Each time the KV grows by a group (memory_adapt, from kv_grow) GHOST_BYTES
// move to the cache whose ghosts were worth more. The experts' side is live; the KV's warm tier and its ghosts come with
// 4b, which adds its ghost hits to ghost_ms[1] and keeps its warm pages within kv_warm. Until then ghost_ms[1] stays 0
// and kv_warm 0, so every byte the resident KV leaves goes to the experts.
#define GHOST_BYTES (64ULL << 20)
static struct {
    size_t total;            // MODEL_MEMORY or its default; 0: no joint budget (MODEL_BUDGET alone)
    size_t fixed, scratch;   // loaded image and fixed rings; dynamic workspaces and transient allocations
    size_t kv, kv_warm;      // the KV's resident bytes (kv_grow, kv_rewind); the KV warm cache's share (4b)
    bool bounded;
    double ghost_ms[2];      // this window's ghost hits x miss cost: experts, KV
    _Atomic unsigned level;  // the last memory-pressure event: DISPATCH_MEMORYPRESSURE_NORMAL, _WARN or _CRITICAL
    unsigned simulate_at, simulate_level;  // MODEL_PRESSURE
} memory;

#if GPU_PREFILL || MODEL_GPU_HYBRID
static bool metal_pressure(void)
{
    return (memory.level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) != 0;
}
#endif

#if defined(MODEL_EXPERTS) || GPU_PREFILL || MODEL_GPU_HYBRID
static void memory_watch_pressure(void)
{
    static dispatch_source_t source;
    if (source) return;
    source = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                    DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                                    dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    if (!source) return;
    dispatch_source_set_event_handler(source, ^{ memory.level = (unsigned)dispatch_source_get_data(source); });
    dispatch_activate(source);
}
#endif

static void memory_adapt(void)
{
    const double expert = memory.ghost_ms[0], kv = memory.ghost_ms[1];
    if (kv > expert && memory.kv_warm + GHOST_BYTES <= memory.total) memory.kv_warm += GHOST_BYTES;
    else if (expert > kv) memory.kv_warm -= memory.kv_warm < GHOST_BYTES ? memory.kv_warm : GHOST_BYTES;
    memory.ghost_ms[0] = memory.ghost_ms[1] = 0;
}

// A size setting: a number with K, M or G (optionally followed by B or iB), powers of 1,024; a bare number counts
// `bare` bytes each.
#include "tech/serve_common.h"

static _Noreturn void memory_limit_error(const char *what, size_t minimum)
{
    fprintf(stderr, "MODEL_MEMORY: %s need at least %zu bytes; budget is %zu bytes\n", what, minimum, memory.total);
    exit(75);  // the compiler's benchmark driver can retry with one native child instead of two
}

static size_t memory_room(void)
{
    const size_t used = memory.fixed + memory.scratch + memory.kv + memory.kv_warm;
    if (used > memory.total) memory_limit_error("core, workspace and KV", used);
    return memory.total - used;
}

static void memory_charge(size_t bytes)
{
    if (!memory.bounded || !bytes) return;
    memory.scratch += page_bytes(bytes);
    memory_fit();
}

static void memory_uncharge(size_t bytes)
{
    if (memory.bounded) memory.scratch -= page_bytes(bytes);
}

static void memory_peak(size_t *reserved, size_t bytes)
{
    bytes = page_bytes(bytes);
    if (bytes <= *reserved) return;
    memory_charge(bytes - *reserved);
    *reserved = bytes;
}

// MODEL_MEMORY, or unset (and no MODEL_BUDGET): what the system can give now without paging (free, inactive,
// purgeable and speculative pages) less a 1 GiB margin. The core is charged once against either budget.
static void memory_open(void)
{
    vm_statistics64_data_t s;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (SETTING("MEMORY")) {
        memory.total = size_setting("MODEL_MEMORY", SETTING("MEMORY"), 1ULL << 30);
        memory.bounded = true;
    }
#ifdef MODEL_EXPERTS
    else if (!SETTING("BUDGET") && host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &n) == KERN_SUCCESS) {
        const size_t available = ((size_t)s.free_count + s.inactive_count + s.purgeable_count + s.speculative_count) * vm_kernel_page_size;
        memory.total = available > (1ULL << 30) ? available - (1ULL << 30) : 0;
        memory.bounded = true;
    }
#else
    (void)s, (void)n;
#endif
    if (memory.bounded) {
        // The image includes static activation workspaces and convolution rings, across the generated drivers.
        const struct mach_header_64 *image = (const struct mach_header_64 *)_dyld_get_image_header(0);
        const char *names[] = {"__MODEL", "__TEXT", "__DATA", "__DATA_CONST"};
        memory.fixed = 4ULL << 20;  // stacks, shared libraries and allocator/dispatch bookkeeping
        for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
            unsigned long bytes = 0;
            getsegmentdata(image, names[i], &bytes);
            memory.fixed += bytes;
        }
        memory_room();
    }
    const char *pressure = SETTING("PRESSURE");  // warn|critical[@position]: a simulated event (tests)
    if (pressure) {
        const char *at = strchr(pressure, '@');
        memory.simulate_level = !strncmp(pressure, "warn", 4) ? DISPATCH_MEMORYPRESSURE_WARN
                              : !strncmp(pressure, "critical", 8) ? DISPATCH_MEMORYPRESSURE_CRITICAL : 0;
        check(memory.simulate_level != 0, "MODEL_PRESSURE: warn or critical, optionally @position");
        memory.simulate_at = at ? number(at + 1, MODEL_CONTEXT, "MODEL_PRESSURE: @position") : 1;
    }
}

static void *kv_reserve(size_t bytes)
{
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1), 0);
    check(p != MAP_FAILED, "KV reservation failed");
    return p;
}

static void *temporary_workspace(size_t bytes)
{
    if (!bytes) return NULL;
    memory_charge(bytes);
    return memory.bounded ? kv_reserve(page_bytes(bytes)) : malloc(bytes);
}

static void temporary_workspace_free(void *workspace, size_t bytes)
{
    if (!workspace) return;
    if (memory.bounded) {
        check(!munmap(workspace, page_bytes(bytes)), "memory: could not release workspace");
        memory_uncharge(bytes);
    } else
        free(workspace);
}

static void release_pages(void *base, size_t bytes)
{
    if (memory.bounded) {
        // FREE_REUSABLE may leave pages resident until system pressure, even after their budget is reassigned.
        check(mmap(base, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED,
                   VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1), 0) != MAP_FAILED, "memory: could not release pages");
    } else
        madvise(base, bytes, MADV_FREE_REUSABLE);
}

// One region of a reservation from base, `units` units of `unit` bytes, one unit per `per` positions (1, or
// KIVI_GROUP for per-group data): positions [from, to) get the advice on their pages. Released inward (a page shared
// with live bytes or the next region stays), reused outward (reuse is a no-op on pages in use).
static void kv_region(void *base, size_t unit, unsigned per, size_t units, unsigned from, unsigned to, int advice)
{
    const uintptr_t page = vm_page_size, start = (uintptr_t)base, end = (start + units * unit) & ~(page - 1);
    uintptr_t a = start + (size_t)(from / per) * unit, b = start + (size_t)((to + per - 1) / per) * unit;
    if (advice == MADV_FREE_REUSABLE) {
        a = (start + (size_t)((from + per - 1) / per) * unit + page - 1) & ~(page - 1);
        b = (b + page - 1) & ~(page - 1), b = b < end ? b : end;
    } else
        a &= ~(page - 1), b = (b + page - 1) & ~(page - 1);
    if (b <= a) return;
    if (advice == MADV_FREE_REUSABLE) release_pages((void *)a, b - a);
    else if (!memory.bounded) check(!madvise((void *)a, b - a, advice), "KV: madvise failed");
}

// Scratch that grows with the context (the SME attention's widened cache and per-thread scores, the attention
// partials): one reservation each for the whole context, pages taken as written, so a grown buffer is never freed.
// Growing via reallocation left the smaller buffers in libmalloc, which kept the freed large
// blocks dirty (vmmap "Malloc Large (empty)": 361 MB in 71 blocks after a 32k serve session of the 0.5B). Their
// contents never outlive a pass, so kv_rewind releases them as it does the KV, and scratch_get re-marks released
// pages in use before they are written again (the same MADV_FREE_REUSABLE / MADV_FREE_REUSE protocol).
struct scratch { char *base; size_t bytes, used, released; bool charged; };
static struct scratch *scratches[128];
static _Atomic unsigned scratch_count;
#if !defined(MODEL_RUN) && !defined(MODEL_EXPERTS)
#define MODEL_DENSE_PAGE_SELECTION 1
static struct scratch attention_page_scratch;  // optional, rebuildable from positional FP16 keys
static struct scratch attention_superpage_scratch;  // secondary bounds can be dropped before the leaf summaries
#endif

#define FORWARD_COPY_MAX ((size_t)128 << 20)
static struct scratch forward_copy;  // tech/forward_lookup.h: the state copy and logits of a verification, idle between two
static struct scratch scan_scratch;  // tech/sme_attention.c: optional spilled-KV5 SME scan workspace, reclaimable
static bool forward_copy_busy;

static void *scratch_get(struct scratch *s, size_t bytes, size_t total)
{
    if (!s->base) {
        s->base = kv_reserve(s->bytes = total);
        const unsigned i = atomic_fetch_add(&scratch_count, 1);
        check(i < sizeof(scratches) / sizeof(*scratches), "too many scratch buffers");
        scratches[i] = s;
    }
    check(bytes <= s->bytes, "scratch past its reservation");
    if (bytes > s->used) {
        const size_t page = vm_page_size, a = s->used & ~(page - 1);
        const size_t b = ((bytes < s->released ? bytes : s->released) + page - 1) & ~(page - 1);
        if (b > a && !memory.bounded) check(!madvise(s->base + a, b - a, MADV_FREE_REUSE), "scratch: madvise failed");
        s->used = bytes;
    }
    return s->base;
}

// Main calls this before a phase may write its scratch. Workers' per-thread scratch is charged as a group.
static void *scratch_workspace(struct scratch *s, size_t bytes, size_t total)
{
    if (bytes > s->used) {
        memory_charge(page_bytes(bytes) - page_bytes(s->used));
        s->charged = true;
    }
    return scratch_get(s, bytes, total);
}

static void scratch_release(struct scratch *s)
{
    const size_t b = page_bytes(s->used);
    if (b) release_pages(s->base, b);
    if (s->charged) memory_uncharge(b);
    s->released = s->released > s->used ? s->released : s->used, s->used = 0;
}

// Between passes only (no task holds a scratch).
static void scratch_release_all(void)
{
    for (unsigned i = 0; i < scratch_count; ++i) scratch_release(scratches[i]);
}

static unsigned rope_scale;  // 0: plain RoPE; k + 1: YaRN at model_yarn_scale[k] (rope_rotate)
#ifdef MODEL_YARN_ORIGINAL
#define YARN_FROM MODEL_YARN_ORIGINAL  // the first position with YaRN
#else
#define YARN_FROM UINT_MAX
#endif
static void rope_rotate(const struct compiled_model *model, unsigned positions, unsigned scale);
#ifdef MODEL_EXPERTS
static void forget_expert_forecasts(void);
#endif
#if MODEL_QSA
static void qsa_cache_reset(void);
#endif
// Positions from keep on are dead (a rewound or new context): their pages leave the footprint.
static void kv_rewind(const struct compiled_model *model, unsigned keep)
{
#if MODEL_QSA
    if (!keep) qsa_cache_reset();
#endif
    if (kv_spill_enabled && keep) {
        check(kv_spill_keep(&kv_spill, (keep + KIVI_GROUP - 1) / KIVI_GROUP), "disk5: invalid retained prefix");
        kv_valid = keep;
    } else if (kv_spill_enabled) {
        check(kv_spill_reset(&kv_spill), "MODEL_KV_SPILL: cannot reset the KV session");
        memset(compact_ring, 0, sizeof(compact_ring));
        memory.kv = page_bytes(COMPACT_RING) + kv_spill_memory_bytes(&kv_spill);
        if (rope_scale) rope_rotate(model, 0, 0);
    }
#ifdef MODEL_EXPERTS
    forget_expert_forecasts();  // do not learn across requests or from rolled-back draft tokens
#endif
    if (keep >= kv_valid) return;
    scratch_release_all();
    if (kv_spill_enabled) {
        kv_released = kv_valid = 0;
        return;
    }
    if (rope_scale && keep <= YARN_FROM) rope_rotate(model, keep, 0);  // the kept keys back to plain RoPE
    kv_advise(model, keep, kv_valid, MADV_FREE_REUSABLE);
    kv_released = kv_released > kv_valid ? kv_released : kv_valid, kv_valid = keep;
    memory.kv = kv_resident_bytes(model, keep);
}

// Positions below end are about to be written: released pages among them are reused first, a group at a time so a
// decode step rarely makes a call.
static unsigned kv_round_end(const struct compiled_model *model, unsigned end)
{
    end = (end + KIVI_GROUP - 1) / KIVI_GROUP * KIVI_GROUP;
    return end < model->context ? end : model->context;
}

static void kv_grow(const struct compiled_model *model, unsigned end)
{
    if (end <= kv_valid) return;
    check(end <= model->context, "KV: position past the reservation");
    end = kv_round_end(model, end);
    if (!kv_spill_enabled) memory.kv = kv_resident_bytes(model, end);
    if (memory.simulate_at && end >= memory.simulate_at) memory.level = memory.simulate_level, memory.simulate_at = 0;
    memory_adapt();
    memory_fit();
    if (!kv_spill_enabled && kv_valid < kv_released) kv_advise(model, kv_valid, end, MADV_FREE_REUSE);
    kv_valid = end;
}

// e4m3 bits to FP16 bits: sign, then exponent and mantissa shifted into place, which is the e4m3 value / 256 for
// normal and subnormal e4m3 alike. A row stores e4m3(256 v / scale), so this is v / scale.
static inline float16x8_t e4m3_half(int8x8_t x)
{
    return vreinterpretq_f16_s16(vandq_s16(vshll_n_s8(x, 7), vdupq_n_s16((int16_t)0xBFFF)));
}

static unsigned kivi_done[MODEL_KV_LAYERS];  // KIVI: the layer's codes are current below this position

// KIVI: the groups from the one holding position on are being rewritten.
static void kivi_rewrite(unsigned layer, unsigned position)
{
    const unsigned g = position / KIVI_GROUP * KIVI_GROUP;
    kivi_done[layer] = kivi_done[layer] < g ? kivi_done[layer] : g;
}

// One head's row of MODEL_HEAD_WIDTH values to int8 or e4m3 (type) codes; returns the row's scale.
static float quantize_row(const float *v, int8_t *out, unsigned type)
{
    float32x4_t peak = vdupq_n_f32(0);
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(v + j)));
    const float top = vmaxvq_f32(peak), limit = type == KV_INT8 ? 127 : 448.0f / 256;
    const float inverse = top > 0 ? limit / top : 0;
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 8) {
        const float32x4_t a = vmulq_n_f32(vld1q_f32(v + j), inverse), b = vmulq_n_f32(vld1q_f32(v + j + 4), inverse);
        if (type == KV_INT8) {
            const int16x8_t n = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(a)), vqmovn_s32(vcvtnq_s32_f32(b)));
            vst1_s8(out + j, vqmovn_s16(n));
            continue;
        }
        // e4m3 of 256 x (a value within +-1.75): its FP16 bits rounded to 3 mantissa bits, to nearest even.
        const uint16x8_t u = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
        const uint16x8_t m = vandq_u16(u, vdupq_n_u16(0x7fff));
        const uint16x8_t odd = vandq_u16(vshrq_n_u16(m, 7), vdupq_n_u16(1));
        const uint16x8_t e = vminq_u16(vshrq_n_u16(vaddq_u16(m, vaddq_u16(odd, vdupq_n_u16(0x3f))), 7), vdupq_n_u16(0x7e));
        vst1_s8(out + j, vreinterpret_s8_u8(vorr_u8(vmovn_u16(e), vand_u8(vshrn_n_u16(u, 8), vdup_n_u8(0x80)))));
    }
    return top / limit;
}

// KIVI: eight channels of a complete group of FP16 keys (rows MODEL_KV apart) to int8 codes (rows stride apart), one
// scale per channel.
static void kivi_pack(const kv_t *k, int8_t *code, size_t stride, float *scale)
{
    float16x8_t peak = vdupq_n_f16(0);
    for (unsigned n = 0; n < KIVI_GROUP; ++n) peak = vmaxq_f16(peak, vabsq_f16(vld1q_f16(k + (size_t)n * MODEL_KV)));
    const float32x4_t top[2] = {vcvt_f32_f16(vget_low_f16(peak)), vcvt_high_f32_f16(peak)};
    float32x4_t inverse[2];
    for (unsigned h = 0; h < 2; ++h) {
        vst1q_f32(scale + 4 * h, vdivq_f32(top[h], vdupq_n_f32(127)));
        inverse[h] = vbslq_f32(vcgtq_f32(top[h], vdupq_n_f32(0)), vdivq_f32(vdupq_n_f32(127), top[h]), vdupq_n_f32(0));
    }
    for (unsigned n = 0; n < KIVI_GROUP; ++n) {
        const float16x8_t x = vld1q_f16(k + (size_t)n * MODEL_KV);
        const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(x)), inverse[0]));
        const int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vcvt_high_f32_f16(x), inverse[1]));
        vst1_s8(code + (size_t)n * stride, vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))));
    }
}

// Compact: the block of group g and KV head h, its keys' channel scales and its values' row scales.
static inline int8_t *compact_block(const struct kv_layer *l, unsigned g, unsigned h)
{
    return l->codes + (size_t)g * COMPACT_GROUP + (size_t)h * COMPACT_BLOCK;
}
static inline float *compact_key_scales(const int8_t *block)
{
    return (float *)(block + KIVI_GROUP * COMPACT_ROW);
}
static inline float *compact_value_scales(const int8_t *block)
{
    return compact_key_scales(block) + MODEL_HEAD_WIDTH;
}

// Compact: a layer's pass can start inside a group only while the ring holds that group's earlier keys.
static bool compact_resumable(unsigned position, unsigned layer)
{
    const unsigned g = position / KIVI_GROUP;
    return position % KIVI_GROUP == 0 || compact_ring[layer][g % 2] == g;
}

// Every value row is encoded immediately. Keys use this group's FP16 ring until it closes.
static void compact_store_row(const struct kv_layer *l, unsigned position, int8_t *blocks, const float *keys, const float *values)
{
    const unsigned g = position / KIVI_GROUP, n = position % KIVI_GROUP;
    if (!n) l->ring[g % 2] = g;
    kv_t *ring = (kv_t *)l->keys + (size_t)(position % (2 * KIVI_GROUP)) * MODEL_KV;
    for (unsigned i = 0; i < MODEL_KV; i += 4) vst1_f16(ring + i, vcvt_f16_f32(vld1q_f32(keys + i)));
    for (unsigned h = 0; h < MODEL_KV_HEADS; ++h) {
        int8_t *block = blocks + (size_t)h * COMPACT_BLOCK;
        compact_value_scales(block)[n] = quantize_row(values + h * MODEL_HEAD_WIDTH,
                                                      block + n * COMPACT_ROW + MODEL_HEAD_WIDTH, KV_INT8);
    }
    const kv_t *half = (const kv_t *)l->keys + (size_t)(g % 2) * KIVI_GROUP * MODEL_KV;
    for (unsigned h = 0; n == KIVI_GROUP - 1 && h < MODEL_KV_HEADS; ++h) {
        int8_t *block = blocks + (size_t)h * COMPACT_BLOCK;
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 8)
            kivi_pack(half + h * MODEL_HEAD_WIDTH + j, block + j, COMPACT_ROW, compact_key_scales(block) + j);
    }
}

#if GPU_PREFILL
static unsigned shadow_valid;  // the GPU shadow (shadow_open) holds the compact codes of every layer below this position
#endif

static void compact_store(const struct kv_layer *l, unsigned layer, unsigned position, unsigned T, const float *keys,
                          const float *values)
{
    check(compact_resumable(position, layer), "KV: a pass cannot start inside a group the ring no longer holds");
#if GPU_PREFILL
    const unsigned group = position / KIVI_GROUP * KIVI_GROUP;  // a group packed again gets new key scales
    if (shadow_valid > group) shadow_valid = group;
#endif
    for (unsigned t = 0; t < T; ++t) {
        const unsigned q = position + t;
        const size_t at = (size_t)t * MODEL_KV;
        compact_store_row(l, q, compact_block(l, q / KIVI_GROUP, 0), keys + at, values + at);
    }
}

#define KV_SPILL_COMPACT_BLOCK_BYTES ((size_t)MODEL_KV_HEADS * COMPACT_BLOCK)

static void kv_spill_finish(void)
{
    kv_spill_close(&kv_spill);
}

static void kv_spill_store_compact(const struct kv_layer *l, unsigned state, unsigned position, unsigned count,
                                   const float *keys, const float *values)
{
    check(compact_resumable(position, state), "KV: a pass cannot start inside a group the ring no longer holds");
    for (unsigned first = 0; first < count;) {
        const unsigned pos = position + first, group = pos / KIVI_GROUP, room = KIVI_GROUP - pos % KIVI_GROUP;
        const unsigned rows = room < count - first ? room : count - first;
        const size_t growth = kv_spill_write_growth(&kv_spill, state, group);
        check(growth != SIZE_MAX && growth <= SIZE_MAX - memory.kv, "MODEL_KV_SPILL: invalid group or budget overflow");
        if (growth) {
            memory.kv += growth;
            memory_fit();
        }
        struct kv_spill_lease lease;
        if (!kv_spill_write_acquire(&kv_spill, state, group, &lease)) {
            fprintf(stderr, "MODEL_KV_SPILL: KV store failed: %s\n", strerror(errno));
            exit(EXIT_FAILURE);
        }
        for (unsigned row = 0; row < rows; ++row) {
            const size_t at = (size_t)(first + row) * MODEL_KV;
            compact_store_row(l, pos + row, lease.data, keys + at, values + at);
        }
        kv_spill_release(&kv_spill, &lease);
        const size_t resident = page_bytes(COMPACT_RING) + kv_spill_memory_bytes(&kv_spill);
        check(resident <= memory.kv, "MODEL_KV_SPILL: service exceeded its reserved memory");
        memory.kv = resident;
        first += rows;
    }
}

// Compact: positions below this are read as codes by every token of a pass that stored [position, position + T),
// since the ring holds only its last two groups; each token reads codes for its own complete groups too.
static unsigned prefix_closed;  // quantized through the same complete groups as the unsplit prompt
static unsigned compact_closed(unsigned position, unsigned T)
{
    const unsigned last = (position + T - 1) / KIVI_GROUP;
    return last ? (last - 1) * KIVI_GROUP : 0;
}

// Positions [position, position + T) of one layer: x[t] are MODEL_KV values each.
static void kv_store(const struct kv_layer *l, unsigned format, unsigned layer, unsigned position, unsigned T,
                     const float *keys, const float *values)
{
    if (format == KV_COMPACT) {
        compact_store(l, layer, position, T, keys, values);
        return;
    }
    for (unsigned side = 0; side < 2; ++side) {
        const float *x = side ? values : keys;
        void *rows = side ? l->values : l->keys;
        const unsigned type = kv_side(format, side);
        if (type == KV_FP16) {
            for (size_t i = 0; i < (size_t)T * MODEL_KV; i += 4)
                vst1_f16((kv_t *)rows + (size_t)position * MODEL_KV + i, vcvt_f16_f32(vld1q_f32(x + i)));
            continue;
        }
        for (unsigned r = 0; r < T * MODEL_KV_HEADS; ++r)
            (side ? l->value_scales : l->key_scales)[(size_t)position * MODEL_KV_HEADS + r] =
                quantize_row(x + (size_t)r * MODEL_HEAD_WIDTH, (int8_t *)rows + (size_t)position * MODEL_KV + (size_t)r * MODEL_HEAD_WIDTH, type);
    }
}

// KIVI: each group complete below end and not in codes yet, from the FP16 keys (a rewritten group again from them).
// Only once decode can read codes (end past kivi_from), so a context of at most kivi_from positions has none in RAM.
static void kivi_fill(const struct kv_layer *l, unsigned layer, unsigned end)
{
    for (unsigned g = kivi_done[layer] / KIVI_GROUP; l->codes && !l->ring && end > kivi_from && (g + 1) * KIVI_GROUP <= end; ++g) {
        const kv_t *k = (const kv_t *)l->keys + (size_t)g * KIVI_GROUP * MODEL_KV;
        int8_t *code = l->codes + (size_t)g * KIVI_GROUP * MODEL_KV;
        float *scale = l->key_scales + (size_t)g * MODEL_KV;
        for (unsigned c = 0; c < MODEL_KV; c += 8) kivi_pack(k + c, code + c, MODEL_KV, scale + c);
        kivi_done[layer] = (g + 1) * KIVI_GROUP;
    }
}

// Fill one positional visit. Sliding attention owns a separate FP16 ring and never enters here.
static struct kv_layer attention_store(const struct compiled_model *model, unsigned state, unsigned position, unsigned T,
                                       const float *keys, const float *values)
{
    const unsigned format = model->format;
    struct kv_layer kv;
    if (kv_spill_enabled) {
        check(format == KV_COMPACT && state < MODEL_KV_LAYERS, "MODEL_KV_SPILL: unsupported positional KV state");
        kv = compact_key_ring(model->work->cache, state);
        kv_spill_store_compact(&kv, state, position, T, keys, values);
    } else {
        kv = kv_layer(model->work->cache, model->context, format, state);
        kv_store(&kv, format, state, position, T, keys, values);
        kivi_fill(&kv, state, position + T);
    }
    kv.quantized = format == KV_COMPACT ? compact_closed(position, T) : position >= kivi_from ? kivi_done[state] : 0;
    if (kv_spill_enabled && prefix_closed > kv.quantized) kv.quantized = prefix_closed;
    return kv;
}

extern const unsigned char weight_start[] __asm("section$start$__MODEL$__weights");
extern const unsigned char weight_end[] __asm("section$end$__MODEL$__weights");

static const uint16_t *operand(size_t offset)
{
    return (const uint16_t *)(weight_start + offset);
}

// A matrix's first byte. An expert outside the payload (the expert file's mapped prefix or a slot) has the offset
// of its address from weight_start, modulo 2^64: unsigned arithmetic, so it wraps without undefined behaviour.
static inline const unsigned char *weight_base(struct weight w)
{
    return (const unsigned char *)((uintptr_t)weight_start + w.offset);
}

static float fp16(uint16_t word)
{
    _Float16 result;
    memcpy(&result, &word, sizeof(result));
    return (float)result;
}

#include "tech/hadamard.h"

static void rotation_of(unsigned n, unsigned *block, const signed char **signs)
{
#if MODEL_Q != MODEL_WIDTH && MODEL_Q != MODEL_HIDDEN
    if (n == MODEL_Q) {
        *block = MODEL_ROTATION_BLOCK_Q, *signs = rotation_q;
        return;
    }
#endif
#ifdef MODEL_ROTATIONS
    for (unsigned i = 0; i < MODEL_ROTATIONS; ++i)  // the other input widths of quantized matrices (lower)
        if (n == rotation_extra[i].n) {
            *block = rotation_extra[i].block, *signs = rotation_extra[i].signs;
            return;
        }
#endif
    check(n == MODEL_WIDTH || n == MODEL_HIDDEN, "rotation needs a model dimension");
    *block = n == MODEL_WIDTH ? MODEL_ROTATION_BLOCK_WIDTH : MODEL_ROTATION_BLOCK_HIDDEN;
    *signs = n == MODEL_WIDTH ? rotation_width : rotation_hidden;
}

// R^T x for an input vector: block Hadamard, then the column signs.
static void rotate_input(float *v, unsigned n)
{
    unsigned block;
    const signed char *signs;
    rotation_of(n, &block, &signs);
    hadamard(v, n, block);
    float scale = 1.0f / sqrtf((float)block);
    for (unsigned i = 0; i < n; ++i) v[i] *= scale * signs[i];
}

// R q for a stored row (the embedding lookup): column signs, then block Hadamard.
static void rotate_row(float *v, unsigned n)
{
    unsigned block;
    const signed char *signs;
    rotation_of(n, &block, &signs);
    for (unsigned i = 0; i < n; ++i) v[i] *= signs[i];
    hadamard(v, n, block);
    float scale = 1.0f / sqrtf((float)block);
    for (unsigned i = 0; i < n; ++i) v[i] *= scale;
}

// int8 KV rows: queries, keys and values are rotated per head (fixed signs, then Hadamard), which leaves q.k as it
// is and spreads an outlier dimension (Qwen2.5's key biases) over the head; the attention output is rotated back.
// Not for e4m3, whose error is relative to each value: spread outliers make every value's error large (0.5B, 20
// tokens at 2k: NLL +0.15 nat unrotated, +1.1 rotated; int8 +0.06 unrotated, +0.007 rotated).
static void rotate_kv_heads(float *x, unsigned heads, unsigned width, bool back)
{
    const uint64_t signs = 0x9e3779b97f4a7c15ULL;
    const unsigned n = heads * width, sign_mask = width < 64 ? width - 1 : 63;
    // Width is a power of two. Each query head and its shared KV head use the same local column signs.
    for (unsigned i = 0; i < n && !back; ++i)
        if (signs >> (i & sign_mask) & 1) x[i] = -x[i];
    hadamard(x, n, width);
    const float scale = 1 / sqrtf(width);
    for (unsigned i = 0; i < n; ++i) x[i] *= back && signs >> (i & sign_mask) & 1 ? -scale : scale;
}

static void rotate_kv(float *x, unsigned heads, bool back)
{
    rotate_kv_heads(x, heads, MODEL_HEAD_WIDTH, back);
}

static size_t quant_row_bytes(unsigned bits, unsigned cols)
{
#if MODEL_EXPERT_MX4
    if (bits == WEIGHT_MX4) return cols / 2 + cols / 32;  // the scales after all rows' values: the same total
#endif
    if (bits & WEIGHT_TABLE) return 2 + (size_t)cols * (bits & ~WEIGHT_TABLE) / 8;  // no group headers
    return 2 + (size_t)(cols / QUANT_GROUP) * (2 + 8 * bits);
}

// A matrix's bytes in a payload or an expert extent: its rows and, for the table format, its levels before them.
static size_t matrix_bytes(unsigned bits, unsigned rows, unsigned cols)
{
    return (bits & WEIGHT_TABLE ? TABLE_PREFIX : 0) + (size_t)rows * quant_row_bytes(bits, cols);
}

#include "tech/tile_format.h"

// Bit planes: byte j, bit 2i + h holds code 16i + 8h + j. With the 8 bytes repeated in both halves,
// lane l of vector i finds its bit in byte l % 8 at 2i + l / 8 and one per-lane USHL moves it to `target`.
static inline uint8x16_t plane_bit(uint8x16_t bytes, unsigned part, int target)
{
    static const int8_t upper[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    int8x16_t shift = vsubq_s8(vdupq_n_s8((int8_t)(target - 2 * (int)part)), vld1q_s8(upper));
    return vandq_u8(vshlq_u8(bytes, shift), vdupq_n_u8((uint8_t)(1u << target)));
}

static inline uint8x16_t plane_bytes(const unsigned char *p)
{
    return vreinterpretq_u8_u64(vld1q_dup_u64((const uint64_t *)(const void *)p));
}

static inline uint8x16_t crumbs(uint8x16_t packed, unsigned part)
{
    switch (part) {
    case 0: return vandq_u8(packed, vdupq_n_u8(3));
    case 1: return vandq_u8(vshrq_n_u8(packed, 2), vdupq_n_u8(3));
    case 2: return vandq_u8(vshrq_n_u8(packed, 4), vdupq_n_u8(3));
    default: return vshrq_n_u8(packed, 6);
    }
}

// One group of 64 codes as four vectors of 16 consecutive values.
static inline void decode_group(const unsigned char *p, unsigned bits, uint8x16_t c[4])
{
    if (bits == 8) {
        for (unsigned i = 0; i < 4; ++i) c[i] = vld1q_u8(p + 16 * i);
    } else if (bits >= 4) {
        uint8x16_t n0 = vld1q_u8(p), n1 = vld1q_u8(p + 16), low = vdupq_n_u8(15);
        c[0] = vandq_u8(n0, low);
        c[1] = vandq_u8(n1, low);
        c[2] = vshrq_n_u8(n0, 4);
        c[3] = vshrq_n_u8(n1, 4);
        if (bits == 5) {
            uint8x16_t high = plane_bytes(p + 32);
            for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], plane_bit(high, i, 4));
        }
        if (bits == 6) {
            uint8x16_t high = vld1q_u8(p + 32);
            for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], vshlq_n_u8(crumbs(high, i), 4));
        }
    } else {
        uint8x16_t packed = vld1q_u8(p);
        for (unsigned i = 0; i < 4; ++i) c[i] = crumbs(packed, i);
        if (bits == 3) {
            uint8x16_t high = plane_bytes(p + 16);
            for (unsigned i = 0; i < 4; ++i) c[i] = vorrq_u8(c[i], plane_bit(high, i, 2));
        }
    }
}

// Activations as int8 per group of 64 (scale = peak / 127) for USDOT with the u8 codes. A second
// int8 plane keeps the rounding residual: x = scale * (q + r / 254), about 16-bit precision for
// four more USDOT per group. The offset term uses the exact float group sums.
// RESIDUAL_INPUTS: inputs that keep the residual plane, one bit each (see enum input).
enum input { INPUT_QKV = 1, INPUT_O = 2, INPUT_GATE_UP = 4, INPUT_DOWN = 8, INPUT_READOUT = 16, INPUT_OTHER = 32 };
#ifndef RESIDUAL_INPUTS
#define RESIDUAL_INPUTS 0  // none: with the centered correction, KL 4e-4 nat against the full plane, prefill x1.4
#endif
// MoE prefill: a prompt of up to 1,024 tokens runs layer by layer as one block, so each expert past the budget is read
// once per prompt, not once per 256 tokens, and gets enough tokens for SME. 8-layer Qwen3-30B-A3B cut, 1,024 tokens:
// prefill 355 -> 570-700 tok/s at a 0.5 GB budget (5.6 -> 1.65 GB read), 820-940 -> 900-1,050 resident (load ~10).
#if !defined(BLOCK) && defined(MODEL_EXPERTS)
#define BLOCK 1024
#endif
#ifndef BLOCK
#define BLOCK 256  // tokens per block pass: 8 -> 16 -> 32 -> 64 gave prefill x1.15, x1.05, x1.04 (USDOT); 64 -> 256: SME x1.2
#endif
enum { DRAFT_MAX = 7 };
#if MODEL_DFLASH
#include "tech/verify_batch.h"
static struct verify_batch verify_batch;
#if defined(MODEL_QSA_HAS_ADDENDUM) && MODEL_DELTANET_STATES && MODEL_KV_LAYERS
#define VERIFY_FORK 1
// Branches share projections, never the input history of a stateful op.
static struct {
    bool active;
    const unsigned char *delta[MODEL_DELTANET_STATES], *qsa[MODEL_KV_LAYERS];
#if MODEL_PLE_FORMAT
    const unsigned char *ple[MODEL_PLE_LAYERS];
#endif
} verify_fork;
#endif
#endif
#include "tech/affine_tile.h"

#include "tech/neon_quant.h"
_Static_assert(WEIGHT_TABLE == NEON_TABLE_FLAG, "runtime NEON table tag");
#include "tech/table.c"

#if MODEL_EMITTED_Q4 && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_SME2)
#define C2SI_Q4_KERNELS_ONLY
#include "forward.h"
#undef C2SI_Q4_KERNELS_ONLY
#define USE_EMITTED_Q4 1
#else
#define USE_EMITTED_Q4 0
#endif
static bool generated_q4 = USE_EMITTED_Q4;

// y[t * rows + i] for rows [begin, end) and the tokens [first, first + tokens) of in (t counted from first), in
// slices of up to 8 tokens; width and T are constants per case. A token's sums do not depend on its slice.
static void quant_rows_at(struct weight weight, unsigned rows, const struct activations *in, unsigned first,
                          unsigned tokens, float *y, unsigned begin, unsigned end)
{
    if (weight.bits & WEIGHT_TABLE) {
        table_rows(weight, rows, in, first, tokens, y, begin, end);
        return;
    }
    const unsigned char *base = weight_base(weight);
    check(begin % 4 == 0 && end % 4 == 0, "quantized rows come in tiles of 4");
#if USE_EMITTED_Q4
    if (weight.bits == 4 && tokens == 1 && !in->residual && generated_q4 && emitted_q4_rows(base, in, first, y, begin, end)) return;
#endif
    const size_t stride = quant_row_bytes(weight.bits, in->cols);  // a tile of 4 rows takes 4 strides
#if MODEL_DFLASH
    // Select the tile once per span. Mixed expert batches often contain only two routed rows.
    if (verify_batch.active && verify_batch.specialize && !in->residual) {
#define VERIFY_ROWS(B,N) case N: \
        for (unsigned i = begin; i < end; i += 4) \
            quant_tile(base + i * stride, B, in, first, N, false, y+i, rows); \
        return
#if NEON_QUANT_TAGS & (1u << 4)
        if (weight.bits == 4 && (tokens != 2 || verify_batch.specialize == 2)) {
            switch (tokens) {
                VERIFY_ROWS(4,2);
                VERIFY_ROWS(4,3);
                VERIFY_ROWS(4,4);
                VERIFY_ROWS(4,5);
            }
        }
#endif
#if NEON_QUANT_TAGS & (1u << 2)
        if (verify_batch.specialize == 2 && weight.bits == 2)
            switch (tokens) { VERIFY_ROWS(2,2); VERIFY_ROWS(2,3); }
#endif
#if NEON_QUANT_TAGS & (1u << 3)
        if (verify_batch.specialize == 2 && weight.bits == 3)
            switch (tokens) { VERIFY_ROWS(3,2); VERIFY_ROWS(3,3); }
#endif
#undef VERIFY_ROWS
    }
#endif
    for (unsigned t0 = 0; t0 < tokens; t0 += TILE_TOKENS)  // a slice's activations stay in L1
        for (unsigned i = begin; i < end; i += 4) {
            const unsigned char *tile = base + i * stride;
            float *out = y + (size_t)t0 * rows + i;
            const unsigned T = tokens - t0 < TILE_TOKENS ? tokens - t0 : TILE_TOKENS;
#define TILE(B, T) if (in->residual) quant_tile(tile, B, in, first + t0, T, true, out, rows); \
                   else quant_tile(tile, B, in, first + t0, T, false, out, rows); break;
#define WIDTH(B) case B: switch (T) { case 1: TILE(B, 1) case 2: TILE(B, 2) case 3: TILE(B, 3) case 4: TILE(B, 4) \
                                      case 5: TILE(B, 5) case 6: TILE(B, 6) case 7: TILE(B, 7) default: TILE(B, 8) } break;
            switch (weight.bits) {
#if NEON_QUANT_TAGS & (1u << 2)
            WIDTH(2)
#endif
#if NEON_QUANT_TAGS & (1u << 3)
            WIDTH(3)
#endif
#if NEON_QUANT_TAGS & (1u << 4)
            WIDTH(4)
#endif
#if NEON_QUANT_TAGS & (1u << 5)
            WIDTH(5)
#endif
#if NEON_QUANT_TAGS & (1u << 6)
            WIDTH(6)
#endif
#if NEON_QUANT_TAGS & (1u << 8)
            WIDTH(8)
#endif
            default:
#if (NEON_QUANT_TAGS & NEON_AFFINE_TAGS) != NEON_AFFINE_TAGS
                // An additional packed matrix can still use the same arithmetic with dynamic width and token count.
                check(weight.bits <= 8 && (NEON_AFFINE_TAGS & (1u << weight.bits)), "unsupported width");
                quant_tile(tile, weight.bits, in, first + t0, T, in->residual, out, rows);
#else
                check(false, "unsupported width");
#endif
            }
#undef WIDTH
#undef TILE
        }
}

static void quant_rows(struct weight weight, unsigned rows, const struct activations *in, float *y,
                       unsigned begin, unsigned end)
{
#if MODEL_HEAD_Q3_AFTER
    if (weight.offset == head.offset && weight.bits == 4 && rows == MODEL_READOUT && end > MODEL_HEAD_Q3_AFTER) {
        if (begin < MODEL_HEAD_Q3_AFTER) {
            quant_rows_at(weight, rows, in, 0, in->tokens, y, begin, MODEL_HEAD_Q3_AFTER);
            begin = MODEL_HEAD_Q3_AFTER;
        }
        weight.offset += MODEL_HEAD_Q3_AFTER * (quant_row_bytes(4, MODEL_WIDTH) - quant_row_bytes(3, MODEL_WIDTH));
        weight.bits = 3;
    }
#endif
    quant_rows_at(weight, rows, in, 0, in->tokens, y, begin, end);
}

// Persistent pool. A phase is a list of units: the rows of up to three matrices that share an input, in units of
// p->unit rows, or tasks. Thread w (main is 0) owns the contiguous slice [slice[w], slice[w + 1]) sized by its
// measured speed (P and E cores differ by a stable factor) and takes it from the front: one long stream that the
// hardware prefetcher follows, and no shared word to claim on. A thread whose slice is empty steals single units
// from the back of the others, so a preempted thread cannot stall a phase and the tail is one small unit. The phase
// ends when every unit is done. Each slice is one word, tag << 44 | front << 22 | back, claimed by CAS; the tag is
// the phase's generation (20 bits), so a claim by a thread still holding an older generation fails. Phase data
// alternates between two slots and a slot is rewritten only after the phase that used it two generations ago ended.
// Idle threads prefetch the head of their slice of the next phase (hints) into L2, spin briefly, then sleep on
// the ticket word. Speeds: each thread's share of the units it ran, averaged over the matrix phases.
// The settings below are measured on the 0.5B decode (M4, 8 threads) and can be overridden as MODEL_<NAME>.
#define POOL_MAX 64
#ifndef SPIN_NS
#define SPIN_NS 20000ULL  // MODEL_SPIN_US
#endif
#ifndef UNIT_BYTES
#define UNIT_BYTES 16384  // MODEL_UNIT_BYTES: weight bytes per unit, the most a stolen unit adds to a tail
#endif
#ifndef PREFETCH_BYTES
#define PREFETCH_BYTES (4u << 20)  // MODEL_PREFETCH_KB: lookahead of all threads; the 1.5B's gate + up (14.6 MB)
#endif                             // would evict the 16 MB L2 still in use
// MODEL_SMALL_KB, MODEL_ATTEND_MAIN: one-token matrix phases up to this many bytes (the 0.5B's q/k/v and o: 1024 KB),
// and one-token attention up to this many positions, run on main alone while the workers prefetch. Off: on a loaded
// machine (load 7-11) main alone took 25-45 us for q/k/v instead of 13 on the pool, +2.3 ms per token.
#ifndef SMALL_BYTES
#define SMALL_BYTES 0
#endif
#ifndef ATTEND_MAIN
#define ATTEND_MAIN 0
#endif
static unsigned unit_bytes = UNIT_BYTES, prefetch_bytes = PREFETCH_BYTES, small_bytes = SMALL_BYTES, attend_main = ATTEND_MAIN;
// The next pool phase's matrices, which idle threads prefetch.
struct phase {
    struct score_normalizer *normalizers;
    float logit_cap;
    unsigned count, rows[4], first[5];  // first[count] = units in the phase
    unsigned unit;                      // matrix phases: rows per unit
    struct weight weight[4];
    float *y[4];
    const struct activations *in;
    void (*task)(const struct phase *, unsigned);  // when set, unit c runs task(phase, c) instead
    const float *keys, *values, *query;
    struct kv_layer kv;  // attend_group: the layer's cache, in kv_format
    unsigned kv_format;
    struct partial *partials;
    unsigned position, chunks;
    unsigned by_chunk, chunk_from;  // attend_group: tokens of a phase in chunk order from chunk_from on (0: in token order)
#if MODEL_QSA
    const uint16_t *qsa_mask;  // [query row][positional tile], one bit per retained key/value pair
    unsigned qsa_stride;
    bool qsa_partials;
#endif
    unsigned kv_spill_state;  // positional state plus one when using the paged store
    bool kv_spill_hot_only;
#ifdef MODEL_DENSE_PAGE_SELECTION
    const uint8_t *attention_pages;  // optional [positional page][KV head] read mask for one token
#endif
    // Attention options (tech/attention.c; zero for plain causal attention): a window of positions (window), the
    // state a ring of slots rows (row = position % slots), keys widened from position start (SME), per token and head a
    // sink logit (sinks: T x heads) and a relative bias r . proj[:, distance] for distances below extent (relative:
    // T x heads x d_rel, proj: d_rel x extent).
    unsigned window, slots, start, extent, d_rel;
    const float *sinks, *relative, *proj;
#if MODEL_GPU_HYBRID_ATTENTION
    struct gpu_qk_view hybrid_qk;
#endif
    unsigned cols, tokens;  // SME phases: activations of x into sme and matrix k into panels[k], scales[k]; acc[k] to y[k]
    uint32_t *panels[3];
    float *scales[3], *middles[3];
    int32_t *acc[3];
    const float *x;
    struct sme_input *sme;
    const struct moe_c *sme_capped_gate;  // optional softcapped activation in the fused SME epilogue
    bool gated;  // weights gate and up: unit c computes the same rows of both, then gate = silu(gate) * up
    struct activations *next;  // gated: the units also prepare silu(gate) * up as the next input, block rows at a time
    unsigned block;
    _Atomic unsigned *ready;   // per block, its rows done
    struct best { float value; unsigned row; } *best;  // readout of up to TILE_TOKENS tokens: unit c keeps the
                                                       // maximum logit of token t and its row at best[c * tokens + t]
    bool sme_split;                    // an SME phase (fused_unit): split by sme_shares
    double task_bytes;  // task phases: the weight bytes they read, for MODEL_PROFILE
    double flops;       // task phases: the multiply-adds (2 per) they do, for MODEL_PROFILE=kernels
};
static struct phase phases[2];
static _Atomic uint64_t ticket;
// Each phase slot's announcement of the pool phase after it, for the threads that have run out of units: they read it
// while main may already be writing a later phase. Hence outside struct phase, in atomic words, and hint_read keeps a copy
// only if the ticket has not moved since (a slot is rewritten only once the ticket is past the phase that used it).
struct hint { struct ahead ahead; unsigned rows[POOL_MAX + 1]; };  // thread w prefetches rows [rows[w], rows[w + 1])
enum { HINT_WORDS = (sizeof(struct hint) + 3) / 4 };
static struct { _Alignas(128) _Atomic bool live; _Atomic uint32_t word[HINT_WORDS]; } hints[2];

static void hint_write(unsigned slot, const struct hint *h)  // NULL: nothing announced
{
    if (!h) {
        if (atomic_load_explicit(&hints[slot].live, memory_order_relaxed)) atomic_store_explicit(&hints[slot].live, false, memory_order_relaxed);
        return;
    }
    uint32_t word[HINT_WORDS] = {0};
    memcpy(word, h, sizeof(*h));
    atomic_thread_fence(memory_order_release);  // after the ticket of the phase in between, for hint_read's check
    for (unsigned i = 0; i < HINT_WORDS; ++i) atomic_store_explicit(&hints[slot].word[i], word[i], memory_order_relaxed);
    atomic_store_explicit(&hints[slot].live, true, memory_order_relaxed);
}

// The announcement of the phase `seen`; false: none, or the ticket moved on while it was read.
static bool hint_read(uint64_t seen, struct hint *h)
{
    const unsigned slot = (seen >> 32) & 1;
    if (!atomic_load_explicit(&hints[slot].live, memory_order_relaxed)) return false;
    uint32_t word[HINT_WORDS];
    for (unsigned i = 0; i < HINT_WORDS; ++i) word[i] = atomic_load_explicit(&hints[slot].word[i], memory_order_relaxed);
    atomic_thread_fence(memory_order_acquire);
    if (atomic_load_explicit(&ticket, memory_order_relaxed) != seen) return false;
    memcpy(h, word, sizeof(*h));
    return true;
}
static _Atomic unsigned completed, sleepers;
static unsigned workers;
static __thread unsigned pool_index;  // 0 on main, the worker's index in the pool otherwise
static bool pool_initialized;
static uint64_t spin_ticks;
static uint64_t wfet_spin_ticks;
static struct { _Alignas(128) _Atomic uint64_t word; } slices[POOL_MAX], ran[POOL_MAX];  // ran: generation << 32 | units
// Per thread, its share of the units of decode's matrix phases and of SME phases, learned from the units it ran: SME
// phases share each cluster's one SME unit, whose P:E ratio is not decode's bandwidth ratio.
static float shares[POOL_MAX], sme_shares[POOL_MAX];
// MODEL_PROFILE=kernels|detail: phase_timed is set for the passes whose pool phases are timed (decoded tokens, and with
// kernel_profile the multi-token ones); the threads that ran units then add their busy time to busy[]. See kernel_add.
static bool kernel_profile;
static _Atomic bool phase_timed;  // a worker with no unit to run may read it as main sets it for the next pass
static struct { _Alignas(128) uint64_t ticks; } busy[POOL_MAX];
#define SLICE_TAG 44
#define SLICE_FRONT 22
#define SLICE_FIELD ((1ULL << 22) - 1)

// The first row of [begin, end) with the largest logit, per token, for best_token.
static void unit_maximum(const struct phase *p, unsigned c, unsigned begin, unsigned end)
{
    for (unsigned t = 0; t < p->in->tokens; ++t) {
        const float *y = p->y[0] + (size_t)t * p->rows[0];
        float32x4_t top = vdupq_n_f32(-INFINITY);
        for (unsigned i = begin; i < end; i += 4) top = vmaxq_f32(top, vld1q_f32(y + i));
        const float best = vmaxvq_f32(top);
        unsigned i = begin;
        while (i + 1 < end && y[i] != best) ++i;
#if MODEL_HEAD_LAYOUT
        for (unsigned j = i+1; j < end; ++j)
            if (y[j] == best && token_of(j) < token_of(i)) i = j;
#endif
        p->best[c * p->in->tokens + t] = (struct best){best, i};
    }
}

static void run_unit(const struct phase *p, unsigned u)
{
    if (p->task) {
        p->task(p, u);
        return;
    }
    unsigned k = 0;
    while (u >= p->first[k + 1]) ++k;
    const unsigned rows = p->rows[k], begin = (u - p->first[k]) * p->unit, end = begin + p->unit < rows ? begin + p->unit : rows;
    quant_rows(p->weight[k], rows, p->in, p->y[k], begin, end);
    if (p->best) unit_maximum(p, u, begin, end);
    if (!p->gated) return;
    quant_rows(p->weight[1], rows, p->in, p->y[1], begin, end);
    for (unsigned t = 0; t < p->in->tokens; ++t) {
        float *gate = p->y[0] + (size_t)t * rows, *up = p->y[1] + (size_t)t * rows;
        for (unsigned i = begin; i < end; i += 4) vst1q_f32(gate + i, silu_up(vld1q_f32(gate + i), vld1q_f32(up + i)));
    }
    if (!p->next) return;
    // The thread that completes a rotation block prepares its columns of the next input (silu(gate) * up).
    const unsigned block = p->block, first = begin / block * block;
    if (atomic_fetch_add_explicit(p->ready + begin / block, end - begin, memory_order_acq_rel) + (end - begin) == block)
        for (unsigned t = 0; t < p->in->tokens; ++t) prepare_span(p->next, p->y[0] + (size_t)t * rows, t, first, first + block);
}

// One unit of thread w's slice: from the front (its owner) or the back (a thief).
static bool claim(unsigned w, uint64_t tag, bool front, unsigned *unit)
{
    uint64_t v = atomic_load_explicit(&slices[w].word, memory_order_acquire);
    for (;;) {
        const unsigned f = (unsigned)(v >> SLICE_FRONT & SLICE_FIELD), b = (unsigned)(v & SLICE_FIELD);
        if (v >> SLICE_TAG != tag || f >= b) return false;
        if (atomic_compare_exchange_weak_explicit(&slices[w].word, &v, front ? v + (1ULL << SLICE_FRONT) : v - 1,
                                                  memory_order_acquire, memory_order_acquire)) {
            *unit = front ? f : b - 1;
            return true;
        }
    }
}

static void run_phase(uint64_t seen, unsigned me)
{
    const uint32_t generation = (uint32_t)(seen >> 32);
    const uint64_t tag = generation & ((1u << (64 - SLICE_TAG)) - 1);
    const struct phase *p = phases + (generation & 1);
    unsigned unit, done = 0;
    const uint64_t timed = phase_timed ? mach_absolute_time() : 0;
    while (claim(me, tag, true, &unit)) run_unit(p, unit), ++done;
    for (unsigned i = 1; i <= workers; ++i)
        while (claim((me + i) % (workers + 1), tag, false, &unit)) run_unit(p, unit), ++done;
    atomic_store_explicit(&ran[me].word, (uint64_t)generation << 32 | done, memory_order_relaxed);
    if (done && timed) busy[me].ticks += mach_absolute_time() - timed;  // before the release below: main reads it after
    if (done) atomic_fetch_add_explicit(&completed, done, memory_order_release);
}

// prfm over the head of thread me's slice of the next phase, at most its share of prefetch_bytes; stops early when a
// new phase starts. Rows of a matrix are stride bytes apart in tiles of 4, so rows [a, b) are bytes [a, b) * stride.
static void prefetch_ahead(unsigned me, uint64_t seen)
{
    struct hint hint;
    if (!hint_read(seen, &hint)) return;
    const struct ahead *a = &hint.ahead;
    const unsigned r0 = hint.rows[me], r1 = hint.rows[me + 1];
    if (r0 >= r1) return;
    size_t budget = (size_t)((double)prefetch_bytes * (r1 - r0) / hint.rows[workers + 1]);
    for (unsigned k = 0, base = 0; k < a->count && budget; base += a->gated ? 0 : a->rows[k], ++k) {
        const unsigned lo = r0 > base ? r0 - base : 0, hi = r1 - base < a->rows[k] ? r1 - base : a->rows[k];
        if (r1 <= base || lo >= hi) continue;
        const size_t stride = quant_row_bytes(a->weight[k].bits, a->cols);
        size_t bytes = (hi - lo) * stride, most = a->gated ? budget / (2 - k) : budget;
        bytes = bytes < most ? bytes : most;
        const unsigned char *at = weight_base(a->weight[k]) + lo * stride;
        for (size_t i = 0; i < bytes; i += 128) {
            __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(at + i));
            if (i % 8192 == 0 && atomic_load_explicit(&ticket, memory_order_relaxed) != seen) return;
        }
        budget -= bytes;
    }
}

static void park_worker(uint64_t generation)
{
    atomic_fetch_add(&sleepers, 1);
    if (atomic_load(&ticket) == generation)
        os_sync_wait_on_address(&ticket, generation, sizeof(ticket), OS_SYNC_WAIT_ON_ADDRESS_NONE);
    atomic_fetch_sub(&sleepers, 1);
}

static uint64_t virtual_counter(void)
{
    uint64_t count;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(count));
    return count;
}

// The exclusive monitor is an early-wake hint only. WFET's virtual-counter deadline bounds a lost or spurious event.
// The normal C atomics still publish the phase and its results. Long waits use the existing kernel wake protocol.
__attribute__((target("wfxt"))) static void wait_wfet(uint64_t generation)
{
    while (atomic_load(&ticket) == generation) {
        const uint64_t deadline = virtual_counter() + wfet_spin_ticks;
        do {
            uint64_t observed;
            __asm__ volatile("ldaxr %0, [%1]\n\t"
                             "cmp %0, %2\n\t"
                             "b.ne 1f\n\t"
                             "wfet %3\n"
                             "1:\tclrex"
                             : "=&r"(observed) : "r"(&ticket), "r"(generation), "r"(deadline) : "cc", "memory");
            if (observed != generation) return;
        } while (atomic_load(&ticket) == generation && virtual_counter() < deadline);
        park_worker(generation);
    }
}

static void *pool_worker(void *index)
{
    const unsigned me = (unsigned)(uintptr_t)index;
    pool_index = me;
    for (;;) {
        uint64_t v = atomic_load(&ticket);
        run_phase(v, me);
        if (prefetch_bytes) prefetch_ahead(me, v);
        if (wfet_spin_ticks) {
            wait_wfet(v);
            continue;
        }
        // The spin window bounds polling between worker phases.
        uint64_t idle = mach_absolute_time();
        while (atomic_load(&ticket) == v) {
            __asm__ volatile("yield");
            if (mach_absolute_time() - idle < spin_ticks) continue;
            park_worker(v);
            idle = mach_absolute_time();
        }
    }
    return NULL;
}

static unsigned setting(const char *name, unsigned value, unsigned maximum)
{
    char key[32];
    snprintf(key, sizeof(key), "MODEL_%s", name);
    return getenv(key) ? (strcmp(getenv(key), "0") ? number(getenv(key), maximum, key) : 0) : value;
}

static struct phase *next_phase(void)
{
    if (!pool_initialized) {
        int cores = 1;
        size_t size = sizeof(cores);
        sysctlbyname("hw.activecpu", &cores, &size, NULL, 0);
        if (TUNE_THREADS) cores = TUNE_THREADS;
        if (SETTING("THREADS")) cores = (int)number(SETTING("THREADS"), POOL_MAX, "invalid MODEL_THREADS");
        cores = cores > POOL_MAX ? POOL_MAX : cores;
        workers = cores > 1 ? (unsigned)cores - 1 : 0;
        for (unsigned w = 0; w <= workers; ++w) shares[w] = sme_shares[w] = 1.0f / (workers + 1);
        unit_bytes = setting("UNIT_BYTES", unit_bytes, 1u << 30);
        prefetch_bytes = setting("PREFETCH_KB", prefetch_bytes >> 10, 1u << 20) << 10;
        small_bytes = setting("SMALL_KB", small_bytes >> 10, 1u << 20) << 10;
        attend_main = setting("ATTEND_MAIN", attend_main, MODEL_CONTEXT);
        mach_timebase_info_data_t base;
        mach_timebase_info(&base);
        const unsigned spin_us = setting("SPIN_US", SPIN_NS / 1000, 1000000);
        spin_ticks = spin_us * 1000ULL * base.denom / base.numer;
        if (workers && spin_us && setting("POOL_WFET", 0, 1)) {
            int supported = 0;
            size_t supported_size = sizeof(supported);
            check(!sysctlbyname("hw.optional.arm.FEAT_WFxT", &supported, &supported_size, NULL, 0) && supported,
                  "MODEL_POOL_WFET=1 requires FEAT_WFxT");
            uint64_t frequency;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
            check(frequency && frequency <= UINT32_MAX, "MODEL_POOL_WFET: invalid virtual timer frequency");
            wfet_spin_ticks = (spin_us * frequency + 999999) / 1000000;
        }
        // Main runs the serial parts between phases: spinning workers must not outrank it.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        for (unsigned i = 0; i < workers; ++i) {
            pthread_attr_t attr;
            pthread_t thread;
            check(pthread_attr_init(&attr) == 0 && pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0) == 0
                  && pthread_create(&thread, &attr, pool_worker, (void *)(uintptr_t)(i + 1)) == 0 && pthread_detach(thread) == 0,
                  "could not start the worker pool");
        }
        pool_initialized = true;
    }
    struct phase *p = phases + (((uint32_t)(atomic_load(&ticket) >> 32) + 1) & 1);
    p->task = NULL;
    p->sme_split = false;
    hint_write((unsigned)(p - phases), NULL);
    p->task_bytes = p->flops = 0;
    return p;
}

// edge[w], w = 0..threads: n items split by the threads' speed shares, in multiples of step.
static void split(const float *shares, unsigned n, unsigned step, unsigned *edge)
{
    float total = 0, sum = 0;
    for (unsigned w = 0; w <= workers; ++w) total += shares[w];
    edge[0] = 0;
    for (unsigned w = 0; w <= workers; ++w) {
        sum += shares[w];
        unsigned e = w == workers ? n : (unsigned)(n / step * (sum / total) + 0.5f) * step;
        edge[w + 1] = e < edge[w] ? edge[w] : e > n ? n : e;
    }
}

// MODEL_PROFILE=1: per phase of a decoded token (one-token prefill), its wall time, the main thread's wait for the
// last units after it ran out of units to claim (tail), the serial time on main before it, and the weight bytes it
// reads; printed to stderr at exit. Phases are numbered in the order a token runs them; "main" ran on main alone.
// 1024 holds a 48-layer MoE token (~6 phases per layer); a longer token's later phases are dropped, and said so.
enum { PROFILE_PHASES = 1024 };
static struct profile_phase {
    uint64_t calls, wall, tail, serial, units;
    double bytes;
    const void *task;
    bool gated, here, mixed;
} profile[PROFILE_PHASES];
static bool profiling;

// MODEL_PROFILE=kernels (or detail): per kernel class and weight layout, what the pool phases that ran it cost. Decode
// (one-token passes, per token) and multi-token passes (prefill) are kept apart. A caller names the class around the
// phases it starts with kscope_set; quant_multiply_many names it from its input kind when no caller has. Unnamed phases
// are K_OTHER. Beyond the matrix kinds: shared_* the MoE's always-on branch, hyper the hyper-connection read products,
// ple the per-layer embedding key/value products, indexer the QSA index projection and selection, norm the per-token
// residual add and norm passes, block_residual the block attention residual mix, linear_prep a DeltaNet layer's
// convolution, gate inputs and gated norm (its scan is linear_core), attn_aux the attention's BF16 side products (relative
// bias, sinks, dynamic taps), loop_message a looped model's message products, hyper_mix the hyper
// connections' elementwise passes on main (expand, norm, mix, read). Per entry: wall time of the phases (the main
// thread's view), the busy time summed over the threads that ran units, the weight bytes the layout says they read, and
// the multiply-adds. Off: kscope is a plain store.
enum kclass {
    K_OTHER, K_EXPERT_GATE_UP, K_EXPERT_DOWN, K_FFN_GATE_UP, K_FFN_DOWN, K_ATTN_QKV, K_ATTN_O, K_LINEAR_PROJ, K_ROUTER,
    K_LM_HEAD, K_EMBED, K_ATTN_CORE, K_LINEAR_CORE,
    K_SHARED_GATE_UP, K_SHARED_DOWN, K_HYPER, K_PLE, K_INDEXER, K_NORM, K_BLOCK_RESIDUAL, K_LINEAR_PREP, K_ATTN_AUX,
    K_LOOP_MESSAGE, K_HYPER_MIX, K_CLASSES
};
enum { KBITS_BF16 = 31, KBITS_SLOTS = 32 };  // layout slot: 0 unknown, weight.bits (table format: WEIGHT_TABLE | bits), BF16
struct kscope { enum kclass class; unsigned bits; };
static _Thread_local struct kscope kscope;  // a task may name its own work (kernel_add reads the caller's)
static struct kernel_total { uint64_t calls, wall, busy; double bytes, flops; } kernel_decode[K_CLASSES][KBITS_SLOTS],
    kernel_prefill[K_CLASSES][KBITS_SLOTS];
static uint64_t kernel_prefill_ticks, kernel_prefill_tokens;
static bool profile_prefill;
// Time the main thread spends outside the pool phases, by cause, and the phases' tails (main out of units, waiting for
// the last ones; inside the phases' wall time). Index 0: decoded tokens, 1: multi-token passes.
enum outside { OUT_SSD, OUT_PLE, OUT_KINDS };
static uint64_t outside_ticks[2][OUT_KINDS], tail_ticks[2];

static inline struct kscope kscope_set(enum kclass class, unsigned bits)
{
    const struct kscope before = kscope;
    kscope = (struct kscope){class, bits};
    return before;
}

static void kernel_add(uint64_t wall, uint64_t busy_ticks, double bytes, double flops)
{
    struct kernel_total *t = &(profiling ? kernel_decode : kernel_prefill)[kscope.class][kscope.bits % KBITS_SLOTS];
    t->calls += 1, t->wall += wall, t->busy += busy_ticks, t->bytes += bytes, t->flops += flops;
}

// Work on the main thread outside the pool (small BF16 products, the router, an embedding row, the SME multiply).
static inline uint64_t kernel_begin(void)
{
    return phase_timed ? mach_absolute_time() : 0;
}

static inline void kernel_end(uint64_t start, double bytes, double flops)
{
    if (!start) return;
    const uint64_t ticks = mach_absolute_time() - start;
    kernel_add(ticks, ticks, bytes, flops);
}

// A wait or read on main that no pool phase covers: expert reads from the SSD (OUT_SSD), the PLE table (OUT_PLE).
static inline void outside_end(enum outside kind, uint64_t start)
{
    if (start) outside_ticks[profiling ? 0 : 1][kind] += mach_absolute_time() - start;
}

static uint64_t busy_total(void)
{
    uint64_t sum = 0;
    for (unsigned w = 0; w <= workers; ++w) sum += busy[w].ticks;
    return sum;
}

// MODEL_PROFILE=detail instruments short decode sections independently of phase numbers. Attention accumulates
// task time across lanes; the other counters measure the caller's elapsed time and exclude named pool phases.
enum detail_stage {
    DETAIL_QUANT, DETAIL_CONV, DETAIL_RESIDUAL, DETAIL_MESSAGE, DETAIL_BF16,
    DETAIL_ROUTE, DETAIL_EXPERT_ISSUE, DETAIL_EXPERT_WAIT, DETAIL_ATTENTION_PREPARE, DETAIL_ATTENTION_MERGE,
    DETAIL_ATTENTION_SETUP, DETAIL_ATTENTION_QK, DETAIL_ATTENTION_BIAS, DETAIL_ATTENTION_SOFTMAX, DETAIL_ATTENTION_PV,
    DETAIL_STAGES
};
static bool profile_detail;
static _Atomic uint64_t detail_ticks[DETAIL_STAGES];

static inline uint64_t detail_start(void)
{
    return profile_detail && profiling ? mach_absolute_time() : 0;
}

static inline void detail_end(enum detail_stage stage, uint64_t start)
{
    if (start) atomic_fetch_add_explicit(&detail_ticks[stage], mach_absolute_time() - start, memory_order_relaxed);
}

static inline uint64_t detail_lap(uint64_t start, uint64_t *total)
{
    if (!start) return 0;
    const uint64_t now = mach_absolute_time();
    *total += now - start;
    return now;
}
// MODEL_PROFILE=1 also times the stages of SME prefill passes (more than one token), in ms over all passes.
enum { SME_CONVERT, SME_GEMM, SME_FINISH, SME_ATTEND, SME_STAGES };
static bool sme_profiling;
static uint64_t sme_ticks[SME_STAGES], sme_pass_ticks, sme_passes, sme_pass_tokens;

static uint64_t sme_stage(unsigned stage, uint64_t since)
{
    const uint64_t now = sme_profiling ? mach_absolute_time() : 0;
    if (sme_profiling && stage < SME_STAGES) sme_ticks[stage] += now - since;
    return now;
}

static void sme_report(void)
{
    if (!sme_passes) return;
    mach_timebase_info_data_t base;
    mach_timebase_info(&base);
    const double ms = (double)base.numer / base.denom / 1e6;
    uint64_t stages = 0;
    for (unsigned i = 0; i < SME_STAGES; ++i) stages += sme_ticks[i];
    fprintf(stderr, "profile: SME prefill, %llu passes, %llu tokens, ms: conversion %.1f, GEMM %.1f, finish %.1f, attention %.1f, "
                    "other %.1f, total %.1f\n", (unsigned long long)sme_passes, (unsigned long long)sme_pass_tokens,
            sme_ticks[SME_CONVERT] * ms, sme_ticks[SME_GEMM] * ms, sme_ticks[SME_FINISH] * ms, sme_ticks[SME_ATTEND] * ms,
            (sme_pass_ticks - stages) * ms, sme_pass_ticks * ms);
}
static unsigned profile_at;
static bool profile_truncated;
static uint64_t profile_last, profile_tokens, profile_token_ticks, profile_end_serial;

static void profile_phase(const struct phase *p, uint64_t start, uint64_t claimed, uint64_t done, bool here, uint64_t busy_ticks)
{
    if (kernel_profile) {
        double bytes = p->task_bytes, flops = p->flops;
        if (!p->task) {
            bytes = 0;
            for (unsigned k = 0; k < (p->gated ? 2 : p->count); ++k) {
                const double rows = p->rows[p->gated ? 0 : k];
                bytes += rows * quant_row_bytes(p->weight[k].bits, p->in->cols);
                flops += 2.0 * rows * p->in->cols * p->in->tokens;
            }
        }
        kernel_add(done - start, here ? done - start : busy_ticks, bytes, flops);
        tail_ticks[profiling ? 0 : 1] += done - claimed;
    }
    if (!profiling) return;
    if (profile_at >= PROFILE_PHASES) {
        profile_truncated = true;
        return;
    }
    struct profile_phase *e = profile + profile_at++;
    const void *task = (const void *)p->task;
    e->mixed |= e->calls && (e->task != task || e->gated != p->gated || e->here != here);
    e->calls += 1, e->wall += done - start, e->tail += done - claimed, e->serial += start - profile_last;
    e->units += p->first[p->count], e->task = task, e->gated = p->gated, e->here = here;
    if (!p->task)
        for (unsigned k = 0; k < (p->gated ? 2 : p->count); ++k)
            e->bytes += (double)p->rows[p->gated ? 0 : k] * quant_row_bytes(p->weight[k].bits, p->in->cols);
    else e->bytes += p->task_bytes;
    profile_last = done;
}

static const char *const kernel_names[K_CLASSES] = {
    "other", "expert_gate_up", "expert_down", "ffn_gate_up", "ffn_down", "attn_qkv", "attn_o", "linear_proj", "router",
    "lm_head", "embed", "attn_core", "linear_core", "shared_gate_up", "shared_down", "hyper", "ple", "indexer", "norm",
    "block_residual", "linear_prep", "attn_aux", "loop_message", "hyper_mix"
};

// "name" or "name:layout": 4b, t4b (table format), bf16 or 16b.
static const char *kernel_label(unsigned class, unsigned bits, char *out, size_t size)
{
    if (!bits) snprintf(out, size, "%s", kernel_names[class]);
    else if (bits == KBITS_BF16) snprintf(out, size, "%s:bf16", kernel_names[class]);
    else if (bits > WEIGHT_TABLE) snprintf(out, size, "%s:t%ub", kernel_names[class], bits & (WEIGHT_TABLE - 1));
    else snprintf(out, size, "%s:%ub", kernel_names[class], bits);
    return out;
}

// One line per used class and layout, per decoded token: the greppable "profile: kernel name=... " lines.
//   calls   pool phases (or main-thread runs) per token       mb      weight MB read per token
//   wall_us the phases' wall time per token                   worker_us  the threads' busy time summed, per token
//   gbps    mb over wall_us (the rate the main thread saw)    gbps_worker  mb over worker_us (per busy thread-second)
static void kernel_report_decode(double us_per_tick)
{
    double wall = 0, bytes = 0;
    for (unsigned c = 0; c < K_CLASSES; ++c)
        for (unsigned b = 0; b < KBITS_SLOTS; ++b) {
            const struct kernel_total *t = &kernel_decode[c][b];
            if (!t->calls) continue;
            char name[48];
            const double w = (double)t->wall * us_per_tick / profile_tokens, u = (double)t->busy * us_per_tick / profile_tokens,
                         mb = t->bytes / 1e6 / profile_tokens;
            fprintf(stderr, "profile: kernel name=%s calls=%.1f mb=%.3f wall_us=%.1f worker_us=%.1f gbps=%.1f gbps_worker=%.1f\n",
                    kernel_label(c, b, name, sizeof(name)), (double)t->calls / profile_tokens, mb, w, u,
                    w ? mb * 1e3 / w : 0.0, u ? mb * 1e3 / u : 0.0);
            wall += w, bytes += mb;
        }
    fprintf(stderr, "profile: kernel-total mb=%.3f wall_us=%.1f token_us=%.1f threads=%u\n", bytes, wall,
            (double)profile_token_ticks * us_per_tick / profile_tokens, workers + 1);
    fprintf(stderr, "profile: kernel-outside ssd_wait_us=%.1f ple_read_us=%.1f tail_us=%.1f\n",
            (double)outside_ticks[0][OUT_SSD] * us_per_tick / profile_tokens,
            (double)outside_ticks[0][OUT_PLE] * us_per_tick / profile_tokens, (double)tail_ticks[0] * us_per_tick / profile_tokens);
}

// Multi-token passes, totals over the run: tokens, ms, and per class the effective rates (weights counted once per call).
static void kernel_report_prefill(void)
{
    if (!kernel_prefill_tokens) return;
    mach_timebase_info_data_t base;
    mach_timebase_info(&base);
    const double ms = (double)base.numer / base.denom / 1e6;
    fprintf(stderr, "profile: prefill-total tokens=%llu ms=%.2f threads=%u\n", (unsigned long long)kernel_prefill_tokens,
            (double)kernel_prefill_ticks * ms, workers + 1);
    uint64_t kernels = 0;
    for (unsigned c = 0; c < K_CLASSES; ++c)
        for (unsigned b = 0; b < KBITS_SLOTS; ++b) {
            const struct kernel_total *t = &kernel_prefill[c][b];
            if (!t->calls) continue;
            char name[48];
            const double wall = (double)t->wall * ms, busy_ms = (double)t->busy * ms;
            kernels += t->wall;
            fprintf(stderr, "profile: prefill-kernel name=%s calls=%llu mb=%.1f ms=%.2f worker_ms=%.2f gbps=%.1f gflops=%.1f\n",
                    kernel_label(c, b, name, sizeof(name)), (unsigned long long)t->calls, t->bytes / 1e6, wall, busy_ms,
                    wall ? t->bytes / 1e6 / wall : 0.0, wall ? t->flops / 1e6 / wall : 0.0);
        }
    // Where the prefill's wall time went: the profiled kernels, main waiting for expert reads (ssd_wait) and for the PLE
    // table (ple_read), and the rest, main alone between the phases (serial). tail is part of the kernels' time: the
    // main thread out of units, waiting for the last ones of a phase.
    const uint64_t *out = outside_ticks[1], total = kernel_prefill_ticks;
    const uint64_t serial = total > kernels + out[OUT_SSD] + out[OUT_PLE] ? total - kernels - out[OUT_SSD] - out[OUT_PLE] : 0;
    const struct { const char *name; uint64_t ticks; } parts[] = {
        {"kernels", kernels}, {"ssd_wait", out[OUT_SSD]}, {"ple_read", out[OUT_PLE]}, {"serial", serial}, {"tail", tail_ticks[1]}};
    for (unsigned i = 0; i < sizeof(parts) / sizeof(*parts); ++i)
        fprintf(stderr, "profile: prefill-outside name=%s ms=%.2f pct=%.1f\n", parts[i].name, (double)parts[i].ticks * ms,
                total ? 100.0 * (double)parts[i].ticks / (double)total : 0.0);
}

static void profile_report(void)
{
    if (kernel_profile) kernel_report_prefill();
    if (!profile_tokens) return;
    mach_timebase_info_data_t base;
    mach_timebase_info(&base);
    const double us = (double)base.numer / base.denom / 1e3 / (double)profile_tokens;
    double wall = 0, tail = 0, serial = profile_end_serial * us, bytes = 0;
    fprintf(stderr, "profile: %llu decoded tokens, per token (us); task: offset in the image (atos -o BINARY -l 0x100000000)\n"
                    "phase   wall   tail serial-before  units     MB   GB/s  task\n", (unsigned long long)profile_tokens);
    for (unsigned i = 0; i < PROFILE_PHASES && profile[i].calls; ++i) {
        const struct profile_phase *e = profile + i;
        Dl_info info = {0};
        const unsigned long offset = !e->mixed && e->task && dladdr(e->task, &info)
                                         ? (unsigned long)((const char *)e->task - (const char *)info.dli_fbase) : 0;
        const double per_token_bytes = e->bytes / profile_tokens;
        fprintf(stderr, "%5u %6.1f %6.1f %13.1f %6llu %6.2f %6.1f  %s%s%#lx\n", i, e->wall * us, e->tail * us, e->serial * us,
                (unsigned long long)(e->units / e->calls), per_token_bytes / 1e6, per_token_bytes / (e->wall * us * 1e3),
                !e->mixed && e->here ? "main " : "", e->mixed ? "mixed phases " : e->gated ? "gated " : e->task ? "" : "matrix ",
                offset ? 0x100000000UL + offset : 0UL);
        wall += e->wall * us, tail += e->tail * us, serial += e->serial * us, bytes += per_token_bytes;
    }
    fprintf(stderr, "profile: token %.1f us = phases %.1f (of which tail %.1f) + serial %.1f; %.1f MB of weights, %.1f GB/s over the "
                    "token, %.1f GB/s inside the phases\n", profile_token_ticks * us, wall, tail, serial, bytes / 1e6,
            bytes / (profile_token_ticks * us * 1e3), bytes / (wall * 1e3));
    if (profile_truncated) fprintf(stderr, "profile: a token ran more than %u phases; the rest are not listed\n", PROFILE_PHASES);
    if (kernel_profile) kernel_report_decode((double)base.numer / base.denom / 1e3);
    if (profile_detail) {
        static const char *const names[DETAIL_STAGES] = {
            "quant_prepare", "convolution", "residual_read", "message_blend", "bf16_on_main",
            "router_select", "expert_issue_excluding_wait", "expert_wait", "attention_prepare", "attention_merge",
            "attention_task_setup", "attention_qk", "attention_bias_mask", "attention_softmax", "attention_pv"
        };
        for (unsigned i = 0; i < DETAIL_STAGES; ++i)
            fprintf(stderr, "profile: detail %-27s %8.2f %s/token\n", names[i], (double)detail_ticks[i] * us,
                    i >= DETAIL_ATTENTION_SETUP ? "worker-us" : "us");
    }
}

// The pool phase after the next one to start, set by block_step: idle threads prefetch it.
static struct ahead upcoming;

static void announce(const struct phase *p)
{
    struct hint h = {.ahead = upcoming};
    upcoming.count = 0;
    unsigned total = 0;
    for (unsigned k = 0; k < h.ahead.count; ++k) total += h.ahead.gated && k ? 0 : h.ahead.rows[k];
    if (total) split(shares, total, 4, h.rows);
    hint_write((unsigned)(p - phases), total ? &h : NULL);
}

static void run_pool(const struct phase *p)
{
    const uint64_t profile_start = phase_timed ? mach_absolute_time() : 0;
    const uint64_t busy_before = phase_timed ? busy_total() : 0;
    const unsigned units = p->first[p->count];
    unsigned edge[POOL_MAX + 1];
    float *own = p->sme_split ? sme_shares : shares;
    split(own, units, 1, edge);
    atomic_store_explicit(&completed, 0, memory_order_relaxed);
    uint64_t start = ((atomic_load(&ticket) >> 32) + 1) << 32;
    check(phases + ((start >> 32) & 1) == p && units <= SLICE_FIELD, "phase slot mismatch");
    const uint64_t tag = (start >> 32) & ((1u << (64 - SLICE_TAG)) - 1);
    for (unsigned w = 0; w <= workers; ++w)
        atomic_store_explicit(&slices[w].word, tag << SLICE_TAG | (uint64_t)edge[w] << SLICE_FRONT | edge[w + 1], memory_order_relaxed);
    atomic_store(&ticket, start);
    if (atomic_load(&sleepers)) os_sync_wake_by_address_all(&ticket, sizeof(ticket), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    run_phase(start, 0);
    const uint64_t claimed = phase_timed ? mach_absolute_time() : 0;
    while (atomic_load_explicit(&completed, memory_order_acquire) < units) __asm__ volatile("yield");
    // Speeds from matrix and SME phases, where every thread works to the end on units of one size.
    if ((!p->task || p->sme_split) && units >= 4 * (workers + 1))
        for (unsigned w = 0; w <= workers; ++w) {
            const uint64_t r = atomic_load_explicit(&ran[w].word, memory_order_relaxed);
            const float share = (uint32_t)(r >> 32) == (uint32_t)(start >> 32) ? (float)(uint32_t)r / units : 0;
            own[w] += (share - own[w]) / 8;
        }
    if (phase_timed) profile_phase(p, profile_start, claimed, mach_absolute_time(), false, busy_total() - busy_before);
}

// A small phase on main alone, while the workers prefetch what the last pool phase announced.
static void run_here(const struct phase *p)
{
    const uint64_t profile_start = phase_timed ? mach_absolute_time() : 0;
    for (unsigned u = 0; u < p->first[p->count]; ++u) run_unit(p, u);
    if (phase_timed) {
        const uint64_t done = mach_absolute_time();
        profile_phase(p, profile_start, done, done, true, 0);
    }
}

// count units of task on the pool.
static void tasks(void (*task)(const struct phase *, unsigned), unsigned count)
{
    struct phase *p = next_phase();
    *p = (struct phase){.task = task, .first = {count}};
    run_pool(p);
}

// Elementwise prefill passes (hyper carry, DeltaNet convolution, gates and norm) over T tokens, or over channel groups
// where tokens depend on each other, cut into a few ranges per thread. Every range reads and writes its own part, so the
// result is bit for bit what one call over everything gives. A pass below `minimum` items, or without workers, runs on main.
static struct {
    void (*run)(void *context, unsigned first, unsigned last);
    void *context;
    unsigned count, units;
} span_job;

static void span_task(const struct phase *phase, unsigned unit)
{
    (void)phase;
    span_job.run(span_job.context, (unsigned)((uint64_t)unit * span_job.count / span_job.units),
                 (unsigned)((uint64_t)(unit + 1) * span_job.count / span_job.units));
}

// run(context, first, last) for the items [first, last) of count; a pass of fewer than `minimum` items stays on main.
static void span_run(void (*run)(void *, unsigned, unsigned), void *context, unsigned count, unsigned minimum)
{
    if (!workers || count < minimum || count < 2) {
        const uint64_t at = kernel_begin();
        run(context, 0, count);
        kernel_end(at, 0, 0);
        return;
    }
    const struct ahead keep = upcoming;  // the announcement is for the matrix phase that follows, not for this one
    upcoming.count = 0;
    span_job.run = run, span_job.context = context, span_job.count = count;
    span_job.units = count < 4 * (workers + 1) ? count : 4 * (workers + 1);
    tasks(span_task, span_job.units);
    upcoming = keep;
}

// SME prefill (M4 and later). Per matrix phase the pool turns the codes into int16 panels with one scale and middle
// per row and the activations into int16 with one scale per token and span; one thread then multiplies them with
// SMOPA (int16 products, int32 sums in ZA; 2 T multiply-adds/s at the unit's peak, half the int8 rate; inputs
// outside SME_INT16 take int8 operands at the full rate); the pool
// applies the scales (and SiLU) afterwards. Attention uses FMOPA in FP32, one pool task per query head and
// 32 tokens. Streaming SVE vector instructions are slow on M4 (~1 per ns), so everything but MOPA, loads and
// ZA stores runs outside streaming mode (kernels/smebench.c measures the unit).
#ifndef SME_PREFILL
#ifdef __ARM_FEATURE_SME2
#define SME_PREFILL 1
#else
#define SME_PREFILL 0
#endif
#endif
#ifndef TUNE_SME_TOKENS
#define TUNE_SME_TOKENS (SME_PREFILL ? 32 : 0)
#endif
#if SME_PREFILL
#include <arm_sme.h>
// Inputs wider than SME_WIDE columns (down: SiLU * up, with outliers) are cut into the fewest equal spans of whole
// groups up to SME_WIDE, one activation scale per token and span (0.5B down: 4 x 1216). The span also bounds the
// int16 levels (span * levels^2 < 2^31): 1,548 at 896 columns, 1,328 at 1,216. One span of 4,864 (664 levels) gave
// twice the KL (still half NEON's); each span costs a ZA store and an int32 plane per token and row.
#ifndef SME_WIDE
#define SME_WIDE 2048
#endif
#if SME_WIDE < QUANT_GROUP
#error "SME_WIDE must be at least one quantization group: it sets the int16 spans and levels"
#endif
#define SME_SPANS (MAX_COLS / QUANT_GROUP)
// SME_INT16: the inputs (enum input bits: q/k/v 1, o 2, gate/up 4, down 8) whose phases run in int16; the others
// run in int8 at twice the rate, around the same middles and in the same spans. tune.c measures each input in int8
// (time and NLL) and keeps int8 where the NLL does not get worse; without it, all int16. 0.5B, 62 x 512 tokens,
// NLL against all int16: int8 down EN -0.0002 / IT +0.0021, q/k/v +0.0001 / +0.0008, gate/up -0.0002 / +0.0007,
// o +0.0007 / -0.0004, all four +0.0001 / +0.0041 (SE 0.0003-0.0009). int16 down only in the layers with
// attention-sink spikes (2, 3, 21) lost IT +0.0024, and per-layer output errors in int8 are flat (within 2x):
// the choice is per input, not per layer.
#ifndef SME_INT16
#define SME_INT16 15
#endif
static unsigned sme_wide = SME_WIDE, sme_int16 = SME_INT16;
static bool use_sme, sme_outliers;
#ifdef MODEL_EXPERTS
static bool sme_capped_epilogue;
static uint64_t sme_capped_batches;
static uint64_t sme_expert_batches, sme_mixed_expert_batches;  // experts run on SME, and those of them with a projection descriptor
#endif
static unsigned sme_tokens = TUNE_SME_TOKENS;  // MODEL_SME_TOKENS overrides it
struct sme_input {
    unsigned cols, tokens, span, spans;
    bool narrow;   // int8 operands (levels 127), 4 columns per word
    float levels;  // int16 operands in [-levels, levels]: span * levels^2 < 2^31, so the int32 sums cannot overflow
    float scale[(BLOCK + 31) / 32 * 32][SME_SPANS];        // per token and span: peak / levels
    float sum[(BLOCK + 31) / 32 * 32];                     // per token: the sum of its rotated input, for the row middles
    uint32_t words[(BLOCK + 31) / 32][MAX_COLS / 2][32];  // word 32 q + t: token t, columns 2q, 2q+1 in int16 (int8: 4q..4q+3)
};

// Panel of 32 rows in int16 around each row's middle, with one scale per row: w = middle + scale * q, |q| <= levels
// (middle and range from the group headers). Block b of a tile's group holds 4 rows x 4 columns, lane 4r + j; the
// SMOPA layout wants word 32 q + r = row r, columns 2q and 2q + 1. int8 here (one scale per row, no middle) gave
// 3.5x NEON's KL to the GPU path: the requantization error alone matched NEON's whole error, and on the first
// token of a sequence, whose down input reaches ~1,500, it decided the token (KL 0.45-0.64 nat, NEON 0.016).
// narrow: int8 around the same middles, word 32 q + r = row r, columns 4q..4q+3, which is block b's own layout.
// The panel's rows: units, middles and inverse scales from the group headers of all its groups (scales, middles: the
// 32 rows' scale and middle, for the finish).
struct panel_rows { float32x4_t units[8], middle[8], inverse[8]; };
static inline __attribute__((always_inline)) void dequant_rows(const unsigned char *base, size_t stride, unsigned bits,
                                                               unsigned cols, float levels, struct panel_rows *r,
                                                               float *scales, float *middles)
{
    const size_t group = 4 * (2 + 8 * bits);
    const float top = (float)((1u << bits) - 1);
    float32x4_t low[8], high[8];
    for (unsigned tile = 0; tile < 8; ++tile) {
        r->units[tile] = tile_units(base + 4 * tile * stride);
        low[tile] = vdupq_n_f32(INFINITY), high[tile] = vdupq_n_f32(-INFINITY);
    }
    for (unsigned g = 0; g < cols / QUANT_GROUP; ++g)
        for (unsigned tile = 0; tile < 8; ++tile) {
            float32x4_t lo, scale;
            tile_header(base + 4 * tile * stride + 8 + g * group, r->units[tile], &lo, &scale);
            const float32x4_t hi = vfmaq_n_f32(lo, scale, top);
            low[tile] = vminq_f32(low[tile], vminq_f32(lo, hi)), high[tile] = vmaxq_f32(high[tile], vmaxq_f32(lo, hi));
        }
    for (unsigned tile = 0; tile < 8; ++tile) {
        const float32x4_t half = vmulq_n_f32(vsubq_f32(high[tile], low[tile]), 0.5f);
        const float32x4_t scale = vbslq_f32(vceqzq_f32(half), vdupq_n_f32(1), vdivq_f32(half, vdupq_n_f32(levels)));
        r->middle[tile] = vmulq_n_f32(vaddq_f32(low[tile], high[tile]), 0.5f);
        r->inverse[tile] = vdivq_f32(vdupq_n_f32(1), scale);
        vst1q_f32(scales + 4 * tile, scale);
        vst1q_f32(middles + 4 * tile, r->middle[tile]);
    }
}

// Groups [g0, g1) of the panel into out, group g at its offset from g0.
static inline __attribute__((always_inline)) void dequant_groups(const unsigned char *base, size_t stride, unsigned bits,
                                                                 bool narrow, unsigned g0, unsigned g1,
                                                                 const struct panel_rows *r, uint32_t *out)
{
    const size_t group = 4 * (2 + 8 * bits);
    for (unsigned g = g0; g < g1; ++g)
        for (unsigned tile = 0; tile < 8; ++tile) {
            const unsigned char *t = base + 4 * tile * stride + 8 + g * group;
            float32x4_t lows, scales;
            tile_header(t, r->units[tile], &lows, &scales);
            const float32x4_t lo = vmulq_f32(vsubq_f32(lows, r->middle[tile]), r->inverse[tile]), step = vmulq_f32(scales, r->inverse[tile]);
            const float32x4_t lo0 = vdupq_laneq_f32(lo, 0), lo1 = vdupq_laneq_f32(lo, 1), lo2 = vdupq_laneq_f32(lo, 2), lo3 = vdupq_laneq_f32(lo, 3);
            const float32x4_t s0 = vdupq_laneq_f32(step, 0), s1 = vdupq_laneq_f32(step, 1), s2 = vdupq_laneq_f32(step, 2), s3 = vdupq_laneq_f32(step, 3);
#pragma clang loop unroll(full)
            for (unsigned b = 0; b < 16; ++b) {
                const uint8x16_t c = tile_block(t + 8, bits, b);
                const uint16x8_t c01 = vmovl_u8(vget_low_u8(c)), c23 = vmovl_high_u8(c);
                const int32x4_t q0 = vcvtnq_s32_f32(vfmaq_f32(lo0, s0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c01)))));
                const int32x4_t q1 = vcvtnq_s32_f32(vfmaq_f32(lo1, s1, vcvtq_f32_u32(vmovl_high_u16(c01))));
                const int32x4_t q2 = vcvtnq_s32_f32(vfmaq_f32(lo2, s2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c23)))));
                const int32x4_t q3 = vcvtnq_s32_f32(vfmaq_f32(lo3, s3, vcvtq_f32_u32(vmovl_high_u16(c23))));
                const int16x8_t h01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)), h23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                if (narrow) {
                    vst1q_s8((int8_t *)(out + (size_t)(16 * (g - g0) + b) * 32 + 4 * tile), vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23)));
                    continue;
                }
                // words: row r, columns (0, 1) then (2, 3)
                const uint32x4_t w01 = vreinterpretq_u32_s16(h01), w23 = vreinterpretq_u32_s16(h23);
                uint32_t *o = out + (size_t)(32 * (g - g0) + 2 * b) * 32 + 4 * tile;
                vst1q_u32(o, vuzp1q_u32(w01, w23));
                vst1q_u32(o + 32, vuzp2q_u32(w01, w23));
            }
        }
}

static inline __attribute__((always_inline)) void dequant_panel(const unsigned char *base, size_t stride, unsigned bits,
                                                                bool narrow, unsigned cols, float levels, uint32_t *out,
                                                                float *scales, float *middles)
{
    struct panel_rows r;
    dequant_rows(base, stride, bits, cols, levels, &r, scales, middles);
    dequant_groups(base, stride, bits, narrow, 0, cols / QUANT_GROUP, &r, out);
}

// One token's rotated int16 (narrow: int8) activations, row-major in pairs (cols / 2 words, narrow cols / 4), with one
// scale per span and the sum of the rotated input. Per token and nothing else: an input prepared once is the same
// whichever tile and position it is placed at (sme_place), which is how an SME expert reuses a token's row.
static inline void sme_prepare_row(const struct sme_input *in, const float *x, uint32_t *pairs, float *scales, float *sum_out)
{
    const unsigned cols = in->cols;
    float rotated[MAX_COLS];
    memcpy(rotated, x, cols * sizeof(float));
    rotate_input(rotated, cols);
    float32x4_t sum = vdupq_n_f32(0);
    for (unsigned c = 0; c < in->spans; ++c) {
        const float *v = rotated + c * in->span;
        float32x4_t peak = vdupq_n_f32(0);
        for (unsigned j = 0; j < in->span; j += 4) {
            const float32x4_t a = vld1q_f32(v + j);
            peak = vmaxq_f32(peak, vabsq_f32(a)), sum = vaddq_f32(sum, a);
        }
        float top = vmaxvq_f32(peak), scale = top > 0 ? top / in->levels : 1, inverse = 1 / scale;
        scales[c] = scale;
        for (unsigned j = 0; j < in->span; j += 8) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j), inverse));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j + 4), inverse));
            const int16x8_t h = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            if (in->narrow) vst1_s8((int8_t *)pairs + c * in->span + j, vqmovn_s16(h));
            else vst1q_s16((int16_t *)pairs + c * in->span + j, h);
        }
    }
    *sum_out = vaddvq_f32(sum);
}

// Four tokens' rows transposed 4 tokens x 4 words at a time into tile t0 / 32 of in->words, at columns t0 % 32.
static inline void sme_place(struct sme_input *in, const uint32_t *const rows[4], unsigned t0)
{
    const unsigned words = in->narrow ? in->cols / 4 : in->cols / 2;
    uint32_t (*out)[32] = in->words[t0 / 32];
    for (unsigned q = 0; q < words; q += 4) {
        uint32x4_t a = vld1q_u32(rows[0] + q), b = vld1q_u32(rows[1] + q);
        uint32x4_t c = vld1q_u32(rows[2] + q), d = vld1q_u32(rows[3] + q);
        uint64x2_t ab0 = vreinterpretq_u64_u32(vtrn1q_u32(a, b)), ab1 = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
        uint64x2_t cd0 = vreinterpretq_u64_u32(vtrn1q_u32(c, d)), cd1 = vreinterpretq_u64_u32(vtrn2q_u32(c, d));
        vst1q_u32(out[q] + t0 % 32, vreinterpretq_u32_u64(vtrn1q_u64(ab0, cd0)));
        vst1q_u32(out[q + 1] + t0 % 32, vreinterpretq_u32_u64(vtrn1q_u64(ab1, cd1)));
        vst1q_u32(out[q + 2] + t0 % 32, vreinterpretq_u32_u64(vtrn2q_u64(ab0, cd0)));
        vst1q_u32(out[q + 3] + t0 % 32, vreinterpretq_u32_u64(vtrn2q_u64(ab1, cd1)));
    }
}

// Rotated int16 (narrow: int8) activations of tokens t0..t0+3, one scale per token and span, transposed 4 tokens
// x 4 words at a time; tokens past the block are zero.
static void sme_prepare(struct sme_input *in, const float *x, unsigned t0)
{
    const unsigned words = in->narrow ? in->cols / 4 : in->cols / 2;
    uint32_t pairs[4][MAX_COLS / 2];
    for (unsigned u = 0; u < 4; ++u) {
        if (t0 + u >= in->tokens) {
            memset(pairs[u], 0, words * sizeof(uint32_t));
            for (unsigned c = 0; c < in->spans; ++c) in->scale[t0 + u][c] = 0;
            in->sum[t0 + u] = 0;
            continue;
        }
        sme_prepare_row(in, x + (size_t)(t0 + u) * in->cols, pairs[u], in->scale[t0 + u], &in->sum[t0 + u]);
    }
    const uint32_t *const rows[4] = {pairs[0], pairs[1], pairs[2], pairs[3]};
    sme_place(in, rows, t0);
}

// Chunks [0, first[0]): activations of 4 tokens each; then panels of 32 rows, matrix k from first[k].
static void sme_dequant(const struct phase *p, unsigned c)
{
    if (c < p->first[0]) {
        sme_prepare(p->sme, p->x, 4 * c);
        return;
    }
    unsigned k = 0;
    while (c >= p->first[k + 1]) ++k;
    const unsigned panel = c - p->first[k], bits = p->weight[k].bits, cols = p->cols;
    const size_t stride = quant_row_bytes(bits, cols);
    const float levels = p->sme->levels;
    const unsigned char *base = weight_base(p->weight[k]) + (size_t)32 * panel * stride;
    const bool narrow = p->sme->narrow;
    uint32_t *out = p->panels[k] + (size_t)panel * (narrow ? 8 : 16) * cols;
    float *scales = p->scales[k] + 32 * panel, *middles = p->middles[k] + 32 * panel;
    if (bits & WEIGHT_TABLE) {  // the levels are the operands: row scale = unit, middle 0
        table_units(base, scales, middles);
        const int8x16_t table = table_levels(p->weight[k]);
        if (bits == (WEIGHT_TABLE | 4)) narrow ? table_span(base, 4, true, cols, 0, cols / QUANT_GROUP, table, out)
                                               : table_span(base, 4, false, cols, 0, cols / QUANT_GROUP, table, out);
        else narrow ? table_span(base, 3, true, cols, 0, cols / QUANT_GROUP, table, out)
                    : table_span(base, 3, false, cols, 0, cols / QUANT_GROUP, table, out);
        return;
    }
#define DEQUANT(b) narrow ? dequant_panel(base, stride, b, true, cols, levels, out, scales, middles) \
                          : dequant_panel(base, stride, b, false, cols, levels, out, scales, middles)
    switch (bits) {
    case 2: DEQUANT(2); break;
    case 3: DEQUANT(3); break;
    case 4: DEQUANT(4); break;
    case 5: DEQUANT(5); break;
    case 6: DEQUANT(6); break;
    default: DEQUANT(8); break;
    }
#undef DEQUANT
}

// The int32 sums of 32 rows (chunk c) to y = (sum over spans of sum * token scale) * row scale + row middle * token
// sum; gated: y[0] = silu(gate) * up. Span s of the sums of matrix k is at acc[k] + s * tokens * rows.
static inline float32x4_t sme_rows(const struct phase *p, unsigned k, unsigned t, unsigned i)
{
    const unsigned rows = p->rows[k], spans = p->sme->spans;
    const size_t at = (size_t)t * rows + i, span = (size_t)p->tokens * rows;
    const float *token = p->sme->scale[t];
    float32x4_t v = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(p->acc[k] + at)), token[0]);
    for (unsigned s = 1; s < spans; ++s) v = vfmaq_n_f32(v, vcvtq_f32_s32(vld1q_s32(p->acc[k] + s * span + at)), token[s]);
    return vfmaq_n_f32(vmulq_f32(v, vld1q_f32(p->scales[k] + i)), vld1q_f32(p->middles[k] + i), p->sme->sum[t]);
}

static void sme_finish(const struct phase *p, unsigned c)
{
    unsigned k = 0;
    while (c >= p->first[k + 1]) ++k;
    const unsigned rows = p->rows[k], begin = 32 * (c - p->first[k]);
    for (unsigned t = 0; t < p->tokens; ++t)
        for (unsigned i = begin; i < begin + 32; i += 4) {
            float32x4_t v = sme_rows(p, k, t, i);
            if (p->gated) v = silu_up(v, sme_rows(p, 1, t, i));  // up has the same spans as gate
            vst1q_f32(p->y[k] + (size_t)t * rows + i, v);
        }
}

// GEMM jobs: one per matrix phase, its panels claimed one at a time by the main thread (the P cluster's unit) and
// a helper thread at background QoS, which macOS keeps on the E cores (the E cluster's unit, ~1/6 of the P one).
// Integer sums are exact, so the split never changes the result. sme_ticket = generation << 32 | next panel, as for
// the pool; the job slot alternates with the generation, so a stale claim fails before it reads the slot.
struct sme_job {
    const struct sme_input *in;
    unsigned count, first[4], rows[3];
    const uint32_t *panels[3];
    int32_t *acc[3];
};
static struct sme_job sme_jobs[2];
static _Atomic uint64_t sme_ticket;
static _Atomic unsigned sme_completed;

// acc[s * tokens * rows + t * rows + i] for all spans, rows and tokens: per panel, tile of 32 tokens and span,
// ZA tiles 0..3 hold (rows 0-15, 16-31) x (tokens 0-15, 16-31); a vertical slice is 16 rows of one token.
__arm_locally_streaming __arm_new("za") static void sme_claim(uint32_t generation)
{
    const svbool_t bytes = svptrue_b8(), halves = svptrue_b16(), words = svptrue_b32();
    const struct sme_job *job = sme_jobs + (generation & 1);
    for (;;) {
        uint64_t v = atomic_load_explicit(&sme_ticket, memory_order_acquire);
        const unsigned c = (unsigned)v;
        if ((uint32_t)(v >> 32) != generation || c >= job->first[job->count]) return;
        if (!atomic_compare_exchange_weak_explicit(&sme_ticket, &v, v + 1, memory_order_acquire, memory_order_relaxed))
            continue;
        unsigned k = 0;
        while (c >= job->first[k + 1]) ++k;
        const struct sme_input *in = job->in;
        const unsigned cols = in->cols, rows = job->rows[k], row0 = 32 * (c - job->first[k]);
        const unsigned per = in->narrow ? 4 : 2;  // columns per word
        const uint32_t *w = job->panels[k] + (size_t)row0 * cols / per;
        for (unsigned tile = 0; tile < (in->tokens + 31) / 32; ++tile)
        for (unsigned s = 0; s < in->spans; ++s) {
            const uint32_t (*x)[32] = in->words[tile];
            int32_t *sums = job->acc[k] + (size_t)s * in->tokens * rows;
            svzero_za();
            if (in->narrow)
                for (unsigned q = s * in->span / 4; q < (s + 1) * in->span / 4; ++q) {
                    svint8_t w0 = svreinterpret_s8_u32(svld1_u32(words, w + 32 * q));
                    svint8_t w1 = svreinterpret_s8_u32(svld1_u32(words, w + 32 * q + 16));
                    svint8_t x0 = svreinterpret_s8_u32(svld1_u32(words, x[q]));
                    svint8_t x1 = svreinterpret_s8_u32(svld1_u32(words, x[q] + 16));
                    svmopa_za32_s8_m(0, bytes, bytes, w0, x0);
                    svmopa_za32_s8_m(1, bytes, bytes, w1, x0);
                    svmopa_za32_s8_m(2, bytes, bytes, w0, x1);
                    svmopa_za32_s8_m(3, bytes, bytes, w1, x1);
                }
            else
            for (unsigned q = s * in->span / 2; q < (s + 1) * in->span / 2; ++q) {
                svint16_t w0 = svreinterpret_s16_u32(svld1_u32(words, w + 32 * q));
                svint16_t w1 = svreinterpret_s16_u32(svld1_u32(words, w + 32 * q + 16));
                svint16_t x0 = svreinterpret_s16_u32(svld1_u32(words, x[q]));
                svint16_t x1 = svreinterpret_s16_u32(svld1_u32(words, x[q] + 16));
                svmopa_za32_s16_m(0, halves, halves, w0, x0);
                svmopa_za32_s16_m(1, halves, halves, w1, x0);
                svmopa_za32_s16_m(2, halves, halves, w0, x1);
                svmopa_za32_s16_m(3, halves, halves, w1, x1);
            }
            const unsigned left = in->tokens - 32 * tile;
            for (unsigned j = 0; j < 16 && j < left; ++j) {
                int32_t *o = sums + (size_t)(32 * tile + j) * rows + row0;
                svst1_ver_za32(0, j, words, o);
                svst1_ver_za32(1, j, words, o + 16);
            }
            for (unsigned j = 0; j < 16 && 16 + j < left; ++j) {
                int32_t *o = sums + (size_t)(32 * tile + 16 + j) * rows + row0;
                svst1_ver_za32(2, j, words, o);
                svst1_ver_za32(3, j, words, o + 16);
            }
        }
        atomic_fetch_add_explicit(&sme_completed, 1, memory_order_release);
    }
}

static void *sme_helper(void *unused)
{
    (void)unused;
    uint64_t seen = 0;
    for (;;) {
        uint64_t v;
        while (((v = atomic_load(&sme_ticket)) >> 32) == seen >> 32)
            os_sync_wait_on_address(&sme_ticket, v, sizeof(sme_ticket), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        seen = v;
        sme_claim((uint32_t)(v >> 32));
    }
    return NULL;
}

static bool sme_second_unit;  // MODEL_SME_UNITS=1: the P cluster's unit only

static void sme_gemm(const struct sme_job *job)
{
    static bool started;
    if (!started && sme_second_unit) {
        pthread_attr_t attr;
        pthread_t thread;
        check(pthread_attr_init(&attr) == 0 && pthread_attr_set_qos_class_np(&attr, QOS_CLASS_BACKGROUND, 0) == 0
              && pthread_create(&thread, &attr, sme_helper, NULL) == 0 && pthread_detach(thread) == 0,
              "could not start the SME helper");
        started = true;
    }
    const uint32_t generation = (uint32_t)(atomic_load(&sme_ticket) >> 32) + 1;
    sme_jobs[generation & 1] = *job;
    atomic_store_explicit(&sme_completed, 0, memory_order_relaxed);
    atomic_store(&sme_ticket, (uint64_t)generation << 32);
    if (sme_second_unit) os_sync_wake_by_address_any(&sme_ticket, sizeof(sme_ticket), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    sme_claim(generation);
    while (atomic_load_explicit(&sme_completed, memory_order_acquire) < job->first[job->count]) __asm__ volatile("yield");
}

static unsigned sme_input_spans(unsigned cols)
{
    unsigned spans = (cols + sme_wide - 1) / sme_wide;
    while (cols % (spans * QUANT_GROUP)) ++spans;
    return spans;
}

static unsigned sme_int16_levels(unsigned span)
{
    unsigned levels = (unsigned)fminf(floorf(sqrtf(2147483647.0f / span)), 32767);
    // The FP32 quotient and square root can round up to an unsafe endpoint, for example 4096 at span 128.
    while ((uint64_t)span * levels * levels > INT32_MAX) --levels;
    return levels;
}

// An input's spans and levels.
static void sme_shape(struct sme_input *in, unsigned cols, unsigned tokens, bool narrow)
{
    in->cols = cols;
    in->tokens = tokens;
    in->spans = sme_input_spans(cols);
    in->span = cols / in->spans;
    in->narrow = narrow;
    in->levels = narrow ? 127 : sme_int16_levels(in->span);
}

#include "tech/sme_fused.c"

static uint32_t *sme_panels;
static float *sme_scales, *sme_middles;
static int32_t *sme_acc;
static size_t sme_panel_capacity, sme_row_capacity;

static void sme_panel_reserve(unsigned rows, unsigned cols, unsigned spans)
{
    const size_t panels = (size_t)rows * cols * 2, data = (size_t)rows * spans;
    if (panels > sme_panel_capacity) {
        if (sme_panels) munmap(sme_panels, page_bytes(sme_panel_capacity));
        memory_uncharge(sme_panel_capacity);
        memory_charge(panels);
        sme_panels = kv_reserve(page_bytes(panels));
        sme_panel_capacity = panels;
    }
    if (data > sme_row_capacity) {
        const size_t stride = sizeof(*sme_acc) * BLOCK + 2 * sizeof(*sme_scales);
        if (sme_acc) munmap(sme_acc, page_bytes(sme_row_capacity * stride));
        memory_uncharge(sme_row_capacity * stride);
        memory_charge(data * stride);
        sme_acc = kv_reserve(page_bytes(data * stride));
        sme_scales = (float *)(sme_acc + data * BLOCK);
        sme_middles = sme_scales + data;
        sme_row_capacity = data;
    }
}

static void sme_multiply_many(unsigned count, const struct weight *weight, float *const *y, const unsigned *rows,
                              const float *x, unsigned cols, unsigned tokens, bool gated, bool narrow)
{
    static struct sme_input input;
    unsigned total = 0;
    for (unsigned k = 0; k < count; ++k) {
        check(weight[k].bits && rows[k] % 32 == 0, "SME phases take quantized matrices of 32-row panels");
        total += rows[k];
    }
    check(cols % QUANT_GROUP == 0 && cols <= MAX_COLS && tokens && tokens <= BLOCK, "invalid SME input");
    if (sme_fused) {
        sme_fused_many(count, weight, y, rows, x, cols, tokens, gated, narrow, NULL);
        return;
    }
    sme_shape(&input, cols, tokens, narrow);
    sme_panel_reserve(total, cols, input.spans);
    struct phase *p = next_phase();
    p->task = sme_dequant;
    p->count = count;
    p->cols = cols;
    p->tokens = tokens;
    p->x = x;
    p->sme = &input;
    p->gated = false;
    p->first[0] = (tokens + 31) / 32 * 8;  // groups of 4 tokens, whole tiles of 32
    for (unsigned k = 0, row = 0; k < count; row += rows[k], ++k) {
        p->weight[k] = weight[k];
        p->rows[k] = rows[k];
        p->y[k] = y[k];
        p->panels[k] = sme_panels + (size_t)row * cols / 2;
        p->scales[k] = sme_scales + row;
        p->middles[k] = sme_middles + row;
        p->acc[k] = sme_acc + (size_t)row * input.spans * BLOCK;
        p->first[k + 1] = p->first[k] + rows[k] / 32;
    }
    for (unsigned k = 0; k < count; ++k)  // the conversion phase reads the weights; the GEMM's multiply-adds go to it too
        p->task_bytes += (double)rows[k] * quant_row_bytes(weight[k].bits, cols), p->flops += 2.0 * rows[k] * cols * tokens;
    uint64_t at = sme_stage(SME_STAGES, 0);
    run_pool(p);
    at = sme_stage(SME_CONVERT, at);
    struct sme_job job = {.in = &input, .count = count};
    for (unsigned k = 0; k < count; ++k) {
        job.rows[k] = rows[k], job.panels[k] = p->panels[k], job.acc[k] = p->acc[k];
        job.first[k + 1] = job.first[k] + rows[k] / 32;
    }
    const uint64_t gemm_start = kernel_begin();
    sme_gemm(&job);
    kernel_end(gemm_start, 0, 0);
    at = sme_stage(SME_GEMM, at);
    struct phase *f = next_phase();
    *f = *p;
    f->task_bytes = f->flops = 0;
    f->task = sme_finish;
    f->gated = gated;
    f->count = gated ? 1 : count;
    check(!gated || (count == 2 && rows[0] == rows[1]), "a gated phase takes gate and up");
    f->first[0] = 0;
    for (unsigned k = 0; k < f->count; ++k) f->first[k + 1] = f->first[k] + rows[k] / 32;
    run_pool(f);
    sme_stage(SME_FINISH, at);
}
#endif

static size_t phase_bytes(const struct ahead *a)
{
    size_t bytes = 0;
    for (unsigned k = 0; k < a->count; ++k) bytes += (size_t)a->rows[a->gated ? 0 : k] * quant_row_bytes(a->weight[k].bits, a->cols);
    return bytes;
}

// One-token matrix phases up to small_bytes run on main: a pool round costs about as much as one P core's stream.
// gate/up (whose units prepare the next input in the other slot) and the readout always use the pool.
static bool on_main(const struct ahead *a, unsigned tokens)
{
    return tokens == 1 && !a->gated && a->rows[0] != MODEL_READOUT && phase_bytes(a) <= small_bytes;
}

// The first matrix phase on the pool after entry `at` of the plan (model_plan): the prefetch plan of a token, which
// wraps from the readout to the next token's first phase. An entry of unknown matrices (count 0) ends the walk:
// nothing to prefetch for experts the router has not chosen yet. The walk ends: gate/up (gated) and the readout never
// run on main.
static struct ahead pool_after(unsigned at, unsigned tokens)
{
    for (;;) {
        at = at + 1 < MODEL_PLAN ? at + 1 : 0;
        const struct ahead a = model_plan[at];
        if (!a.count || !on_main(&a, tokens)) return a;
    }
}

// The unit maxima of the last readout, for best_token; logits is NULL when there are none.
static struct argmax { const float *logits; unsigned tokens, chunks; const struct best *best; } argmax;

#if SME_PREFILL
static bool sme_outlier_span(const float *span, unsigned length)
{
    float32x4_t peak = vdupq_n_f32(0), power = vdupq_n_f32(0);
    for (unsigned j = 0; j < length; j += 4) {
        const float32x4_t v = vld1q_f32(span + j);
        peak = vmaxq_f32(peak, vabsq_f32(v));
        power = vfmaq_f32(power, v, v);
    }
    const double top = vmaxvq_f32(peak), sum = vaddvq_f32(power);
    // Experimental threshold on the rotated span: peak / RMS > 8. Keep the existing path on nonfinite inputs.
    return sum > 0 && isfinite(sum) && top * top * length > 64 * sum;
}

static bool sme_outlier_tile(const float *x, unsigned stride, unsigned cols, unsigned span, unsigned tokens, bool rotated)
{
    float scratch[MAX_COLS];
    for (unsigned t = 0; t < tokens; ++t) {
        const float *v = x + (size_t)t * stride;
        if (!rotated) {
            memcpy(scratch, v, cols * sizeof(float));
            rotate_input(scratch, cols);
            v = scratch;
        }
        for (unsigned j = 0; j < cols; j += span)
            if (sme_outlier_span(v + j, span)) return true;
    }
    return false;
}

// SMOPA consumes one operand width per 32-token tile. Widen a tile with an outlier and coalesce adjacent tiles
// of the same width so a clean block still takes one projection. The packed weights and existing kernels are shared.
static void sme_down_outliers(const struct weight *weight, float *y, unsigned rows, const float *x, unsigned cols, unsigned tokens)
{
    check(cols && cols % QUANT_GROUP == 0 && cols <= MAX_COLS && tokens <= BLOCK, "invalid SME input");
    const unsigned span = cols / sme_input_spans(cols), tiles = (tokens + 31) / 32;
    bool wide[(BLOCK + 31) / 32];
    const bool ready = sme_fused && x == chain_ready && chain.in.cols == cols && chain.in.tokens == tokens && chain.in.narrow;
    const unsigned stride = ready ? MAX_COLS : cols;
    const float *source = ready ? chain.rotated[0] : x;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        const unsigned first = tile * 32, count = tokens - first < 32 ? tokens - first : 32;
        wide[tile] = sme_outlier_tile(source + (size_t)first * stride, stride, cols, span, count, ready);
    }
    for (unsigned tile = 0, end; tile < tiles; tile = end) {
        for (end = tile + 1; end < tiles && wide[end] == wide[tile]; ++end) {}
        const unsigned first = tile * 32, last = end == tiles ? tokens : end * 32;
        float *out = y + (size_t)first * rows;
        sme_multiply_many(1, weight, &out, &rows, x + (size_t)first * cols, cols, last - first, false, !wide[tile]);
    }
}
#endif

#if SME_PREFILL
// MODEL_SME_DELTA4 (on by default, =0 for NEON): four ungated matrices of 32-row panels on the fused SME path (the phase holds
// four weights; the materialized panels three). DeltaNet's input projection submits four (qkv, z and two small ones); numerics:
// SME operands where NEON had the residual-free int8 products. Only reached with use_sme and a pass of SME_TOKENS tokens or
// more (quant_multiply_run): without SME and in decode the NEON phase takes it, as with the flag off.
static bool sme_delta4;
// Whether a phase of `count` matrices of `rows` rows goes to SME: the path holds three matrices of 32-row panels.
static bool sme_takes(unsigned count, const unsigned *rows, bool gated, enum input kind)
{
    bool panels = count <= 3 || (sme_delta4 && sme_fused && count == 4 && !gated && kind == INPUT_OTHER);
    for (unsigned k = 0; k < count; ++k) panels &= rows[k] % 32 == 0;
    return panels;
}
#endif

#define COMPACT_HEAD_AVAILABLE (MODEL_DELTANET_STATES && MODEL_HYPER_STREAMS)
#if COMPACT_HEAD_AVAILABLE
#include "tech/compact_head.h"

static bool compact_available(void)
{
    return head.bits == 4 && MODEL_READOUT % 4 == 0 && MODEL_READOUT >= 16;
}
#endif

// A block's rows prepared in the pool: a row reads and writes only its own planes, so the bits are quant_prepare's. A row
// takes about 1 us per 1,000 columns; below PREPARE_POOL values (and always for one token) it stays on the caller.
#define PREPARE_POOL 8192
struct quant_prepare_job { struct activations *in; const float *x; };

static void quant_prepare_span(void *context, unsigned first, unsigned last)
{
    const struct quant_prepare_job *job = context;
    const unsigned cols = job->in->cols;
    for (unsigned t = first; t < last; ++t) prepare_span(job->in, job->x + (size_t)t * cols, t, 0, cols);
}

static bool quant_prepare_pools(unsigned cols, unsigned tokens)
{
    return workers && tokens > 1 && (size_t)tokens * cols >= PREPARE_POOL;
}

static void quant_prepare_pool(struct activations *in, const float *x, unsigned cols, unsigned tokens, bool residual)
{
    check(cols % QUANT_GROUP == 0 && cols <= MAX_COLS && tokens <= BLOCK, "invalid quantized input");
    in->cols = cols, in->tokens = tokens, in->residual = residual;
    struct quant_prepare_job job = {in, x};
    const struct kscope outer = kscope_set(K_OTHER, 0);
    span_run(quant_prepare_span, &job, tokens, 2);
    kscope = outer;
}

static void quant_multiply_run(unsigned count, const struct weight *weight, float *const *y, const unsigned *rows,
                               const float *x, unsigned cols, unsigned tokens, bool gated, enum input kind)
{
    unsigned rounding = 0;
    for (unsigned k = 0; fp8_inputs && k < count; ++k) rounding += weight[k].round_input;
    if (rounding && rounding < count) {  // one input read both as it is and rounded: a run for each
        enum { MOST = 8 };
        struct weight w[2][MOST];
        float *out[2][MOST];
        unsigned r[2][MOST], n[2] = {0, 0};
        check(!gated && count <= MOST, "a gated pair, or over 8 matrices, reading one input both ways");
        for (unsigned k = 0; k < count; ++k) {
            const unsigned b = weight[k].round_input;
            w[b][n[b]] = weight[k], out[b][n[b]] = y[k], r[b][n[b]++] = rows[k];
        }
        quant_multiply_run(n[0], w[0], out[0], r[0], x, cols, tokens, false, kind);
        quant_multiply_run(n[1], w[1], out[1], r[1], x, cols, tokens, false, kind);
        return;
    }
    if (rounding) {  // a private copy: the caller's input stays as it is
        static struct scratch rounded;
        float *copy = scratch_workspace(&rounded, (size_t)tokens * cols * sizeof(float), (size_t)BLOCK * MAX_COLS * sizeof(float));
        memcpy(copy, x, (size_t)tokens * cols * sizeof(float));
        e4m3_blocks(copy, (size_t)tokens * cols);
        x = copy;
    }
#if SME_PREFILL
    if (use_sme && tokens >= sme_tokens && kind != INPUT_READOUT && sme_takes(count, rows, gated, kind)) {
        // Four matrices (DeltaNet's input projection, MODEL_SME_DELTA4): the precision of q/k/v, the nearest input in the mask.
        const bool narrow = !(sme_int16 & (count == 4 ? INPUT_QKV : kind));
        if (sme_outliers && narrow && kind == INPUT_DOWN && count == 1 && !gated && tokens > 1
            && ((weight[0].bits >= 2 && weight[0].bits <= 6) || weight[0].bits == 8))
            sme_down_outliers(weight, y[0], rows[0], x, cols, tokens);
        else sme_multiply_many(count, weight, y, rows, x, cols, tokens, gated, narrow);
        return;
    }
#endif
    static struct activations in[2];
    static struct activations *prepared;  // the input a gated phase's units already prepared, for the next phase
    static const float *prepared_x;
    static _Atomic unsigned ready[2][MAX_COLS / 4];
    struct phase *p = next_phase();
    struct activations *input = in + (p - phases);
    if (x != prepared_x || input != prepared || input->cols != cols || input->tokens != tokens) {
        const uint64_t at = detail_start();
        const bool residual = (RESIDUAL_INPUTS & kind) != 0;
        if (quant_prepare_pools(cols, tokens)) {  // a phase of its own: the products' phase takes the other slot and input
            input = in + (1 - (p - phases));
            quant_prepare_pool(input, x, cols, tokens, residual);
            p = next_phase();
        } else quant_prepare(input, x, cols, tokens, residual);
        detail_end(DETAIL_QUANT, at);
    }
    prepared = NULL, prepared_x = NULL;
    p->count = count;
    p->in = input;
    p->first[0] = 0;
#if COMPACT_HEAD_AVAILABLE
    if (kind == INPUT_READOUT && compact_head.k) {
        *p = (struct phase){.in = input};
        compact_project(p, y[0]);
        return;
    }
#endif
    // Units of about unit_bytes of weights, whole tiles of 4 rows; whole panels of 32 with a table-format matrix, so one-
    // token decode streams them through table_panel4.
    size_t row_bytes = 0;
    bool table = false;
    for (unsigned k = 0; k < count; ++k) {
        const size_t b = quant_row_bytes(weight[k].bits, cols);
        row_bytes = gated ? row_bytes + b : b > row_bytes ? b : row_bytes;
        table |= (weight[k].bits & WEIGHT_TABLE) != 0;
    }
    const unsigned tile = table ? TABLE_PANEL : 4;
    p->unit = (unsigned)(unit_bytes / row_bytes) / tile * tile;
    p->unit = p->unit < tile ? tile : p->unit;
    p->next = NULL;
    struct ahead self = {.count = count, .cols = cols, .gated = gated};
    for (unsigned k = 0; k < count; ++k) self.rows[k] = rows[k], self.weight[k] = weight[k];
    const bool here = kind != INPUT_READOUT && on_main(&self, tokens);
    if (gated && rows[0] <= MAX_COLS) {
        // gate/up: units inside rotation blocks; the last unit of a block prepares the down input (silu(gate) * up).
        const signed char *signs;
        rotation_of(rows[0], &p->block, &signs);
        if (rows[0] % p->block == 0 && p->block % 4 == 0 && p->block / 4 <= MAX_COLS / 4) {
            unsigned unit = 4;
            while (unit * 2 <= p->unit && p->block % (unit * 2) == 0) unit *= 2;
            p->unit = unit;
            p->next = in + (1 - (p - phases));
            p->next->cols = rows[0], p->next->tokens = tokens, p->next->residual = (RESIDUAL_INPUTS & INPUT_DOWN) != 0;
            p->ready = ready[p - phases];
            for (unsigned b = 0; b < rows[0] / p->block; ++b) atomic_store_explicit(p->ready + b, 0, memory_order_relaxed);
            prepared = p->next, prepared_x = y[0];
        }
    }
    for (unsigned k = 0; k < count; ++k) {
        check(weight[k].bits, "pool phases take quantized operands");
        p->weight[k] = weight[k];
        p->y[k] = y[k];
        p->rows[k] = rows[k];
        p->first[k + 1] = p->first[k] + (rows[k] + p->unit - 1) / p->unit;
    }
    p->gated = gated;
    if (gated) {
        check(count == 2 && rows[0] == rows[1], "a gated phase takes gate and up");
        p->count = 1;
    }
    // Readout of a few tokens: every unit keeps its maximum per token, so best_token needs no pass over the logits.
    static struct best *best;
    static unsigned best_capacity;
    static size_t best_charge;
    p->best = NULL;
    argmax.logits = NULL;
    if (kind == INPUT_READOUT && count == 1 && tokens <= TILE_TOKENS) {
        if (p->first[1] * tokens > best_capacity) {
            free(best);
            best_capacity = p->first[1] * tokens;
            memory_peak(&best_charge, best_capacity * sizeof(*best));
            best = malloc(best_capacity * sizeof(*best));
            check(best != NULL, "readout allocation failed");
        }
        p->best = best;
    }
    if (here) run_here(p);
    else {
        announce(p);
        run_pool(p);
    }
    if (p->best) argmax = (struct argmax){y[0], tokens, p->first[1], best};
}

// The class of a quantized matrix phase, from its input kind unless the caller named one (the experts, the shared branch).
static void quant_multiply_many(unsigned count, const struct weight *weight, float *const *y, const unsigned *rows,
                                const float *x, unsigned cols, unsigned tokens, bool gated, enum input kind)
{
    static const enum kclass of_kind[] = {[INPUT_QKV] = K_ATTN_QKV, [INPUT_O] = K_ATTN_O, [INPUT_GATE_UP] = K_FFN_GATE_UP,
                                          [INPUT_DOWN] = K_FFN_DOWN, [INPUT_READOUT] = K_LM_HEAD, [INPUT_OTHER] = K_LINEAR_PROJ};
    const struct kscope before = kscope;
    if (!before.class) kscope = (struct kscope){of_kind[kind], weight[0].bits};
    quant_multiply_run(count, weight, y, rows, x, cols, tokens, gated, kind);
    kscope = before;
}

static void quant_lookup(struct weight weight, unsigned id, float *x, unsigned cols)
{
    if (weight.bits & WEIGHT_TABLE) {
        table_lookup(weight, id, x, cols);
        return;
    }
    const unsigned char *tile = weight_start + weight.offset + (size_t)(id / 4) * 4 * quant_row_bytes(weight.bits, cols);
    const unsigned r = id % 4, chunks = 2 * weight.bits;
    uint16_t bits16;
    memcpy(&bits16, tile + 2 * r, 2);
    const float unit = fp16(bits16);
    tile += 8;
    for (unsigned g = 0; g < cols / QUANT_GROUP; ++g, tile += 4 * (2 + 8 * weight.bits)) {
        const float scale = unit * (float)tile[r], offset = -((float)(int8_t)tile[4 + r] * 0.5f) * scale;
        unsigned char row[8 * 8];  // the row's payload, gathered from the tile
        for (unsigned k = 0; k < chunks; ++k) memcpy(row + 4 * k, tile + 8 + 16 * k + 4 * r, 4);
        uint8x16_t c[4];
        decode_group(row, weight.bits, c);
        uint8_t codes[QUANT_GROUP];
        for (unsigned i = 0; i < 4; ++i) vst1q_u8(codes + 16 * i, c[i]);
        for (unsigned j = 0; j < QUANT_GROUP; ++j) x[g * QUANT_GROUP + j] = codes[j] * scale + offset;
    }
    rotate_row(x, cols);
}

#include "tech/bf16.c"

#ifdef MODEL_EXPERTS
#include "tech/adaptive_expert_prefetch.h"
#include "tech/expert_speculation.h"
#ifndef MODEL_EXPERT_WIDTH
#define MODEL_EXPERT_WIDTH MODEL_WIDTH  // the experts' input and output width: a latent MoE's latent
#endif
#ifndef MODEL_EXPERT_MATRICES
#define MODEL_EXPERT_MATRICES 3  // gate, up, down; 2: gate-free experts, up and down
#endif
#define EXPERT_FIRST (3 - MODEL_EXPERT_MATRICES)  // the `which` (0 gate, 1 up, 2 down) of an expert's first stored matrix
// The expert-tier service reads each expert into a slot on demand or maps it in place. It knows extents and widths only; the router and
// the expert FFN are the MoE technology's (tech/moe.c). Expert e of a collection's layer is one extent at its table
// entry: gate (none for gate-free experts), up (hidden rows each), down (MODEL_EXPERT_WIDTH rows), all at its width. With MODEL_EXPERT_LOW_WIDTHS a width
// can be 0, a pruned expert (no extent: the router masks it), or 1, a ternary expert stored base-3 (T1, below). A
// projection descriptor (expert_format.h) can have a ternary gate/up or down: only those matrices are T1.
#define MOE_K MODEL_EXPERTS_PER_TOKEN  // the most experts a token takes in any MoE op (lower: the largest top-k)
static size_t expert_entry(const struct expert_collection *c, unsigned layer, unsigned e) { return c->base + (size_t)layer * c->count + e; }
static struct weight expert_extent(const struct expert_collection *c, unsigned layer, unsigned e)
{
    return c->table[(size_t)layer * c->count + e];
}

static unsigned expert_layout(unsigned bits) { return expert_compute_format(bits); }  // a ternary matrix runs as 2-bit codes

static bool projected_expert(unsigned bits)
{
#ifdef MODEL_EXPERT_PROJECTION_V1
    return (bits & EXPERT_PROJECTION_FORMAT_V1) != 0;
#else
    (void)bits;
    return false;
#endif
}

static struct weight expert_matrix(const struct expert_collection *c, struct weight gate, unsigned which)  // 0 gate, 1 up, 2 down
{
    if (projected_expert(gate.bits)) {
        const unsigned width = expert_gate_width(gate.bits);
        const size_t offset = gate.offset + (which - EXPERT_FIRST) * matrix_bytes(width, c->hidden, MODEL_EXPERT_WIDTH);
        return (struct weight){offset, which == 2 ? expert_down_width(gate.bits) : width, false};
    }
    const size_t levels = gate.bits & WEIGHT_TABLE ? TABLE_PREFIX : 0;  // each matrix's table before its rows
    return (struct weight){gate.offset + (which - EXPERT_FIRST) * matrix_bytes(gate.bits, c->hidden, MODEL_EXPERT_WIDTH) + levels,
                           gate.bits, false};  // the MoE rounds its experts' inputs itself (moe_c round_inputs)
}

// The expert file groups extents by per-layer routing rank. The expert budget is split between a clean mapped prefix
// and slots for on-demand pread with F_NOCACHE. MODEL_BUDGET accepts bytes or K, M or G suffixes (powers of 1,024).
// Misses can be read in parallel. The kernels wait for the bytes they use to give identical output across budgets
// with all selected experts enabled. MODEL_EXPERT_FILE overrides the file path.
// MODEL_SLOTS overrides the slot count (in slots of the largest expert's size). Without tuning the slots take the whole
// budget, with at least one token's experts when slots are needed: bytes in slots miss 21% less than bytes in a prefix
// fixed by calibration (docs/measurements/qwen4-expert-residency-m4.md). The slots take the
// experts' real sizes (expert_slots_open; MODEL_EXPERT_COMPACT=0: all of the largest's), so the same bytes hold more
// experts when sizes differ. Replacement uses decayed routing counts and recency, excluding slots held by the current
// batch. MODEL_DECAY=0 selects LRU. The LRU scan took about 10 us at 6,000 slots on the measured full model.
// On an 8-layer Qwen3-30B-A3B cut (EN, 256 decode tokens), at 0.48 / 0.8 / 1.2 GB the hit rate was 51 / 76 / 91%
// with one tenth in slots and 61 / 79 / 93% with half. At 0.8 GB and 94% in slots it was still 79% (IT: equal or
// one point higher). Those measurements describe the tested split and token sequence.
// At open, msync with MS_INVALIDATE evicts the nonresident tail from the page cache. F_NOCACHE still serves pages
// already resident, which would otherwise mask reads and hold memory outside the budget.
static size_t expert_size(const struct expert_collection *c, unsigned bits)
{
    const unsigned layout = expert_compute_format(bits);  // the slot's layout: a ternary matrix is unpacked to 2-bit
    const unsigned gate = projected_expert(layout) ? expert_gate_width(layout) : layout;
    const unsigned down = projected_expert(layout) ? expert_down_width(layout) : layout;
    const size_t bytes = (MODEL_EXPERT_MATRICES - 1) * matrix_bytes(gate, c->hidden, MODEL_EXPERT_WIDTH)
                         + matrix_bytes(down, MODEL_EXPERT_WIDTH, c->hidden);
    return (bytes + 16383) / 16384 * 16384;  // extents are 16 KB-aligned in the file
}

#ifdef MODEL_EXPERT_LOW_WIDTHS
// T1 (quant.c t1_pack, the format there): per tile the 4 units, per group the 4 scale codes and 52 bytes of trits
// (bytes 16m + l: trit vectors 5m + d, digit d of 5; the 4 tail bytes i: trit vector 15 at lanes 4d + i); digit d of a
// byte q is (uint8_t)(q 3^d) x 3 >> 8; trit vector p lane l is the 2-bit code at crumb byte 16 (p / 4) + l, crumb p % 4.
// The 2-bit group is 16 bytes longer (the 4 zeros, all 2, and 64 crumb bytes for 52 trit bytes). Unpacked forward in
// place: the extent sits at the end of the slot, at least 16 bytes per group past the output's start (lower sizes the
// slots so), so a group's stores never reach input not yet loaded. Unsafe by design: in and out alias; each group is
// loaded whole before it is stored, and the pointers carry no restrict so the compiler keeps that order. Assumes
// rows % 4 == 0 and cols % QUANT_GROUP == 0, as every quantized matrix.
static size_t t1_size(unsigned rows, unsigned cols) { return (size_t)rows / 4 * (8 + cols / QUANT_GROUP * 56); }
// A matrix of an expert with a ternary matrix as the file stores it: T1, or the affine bytes as they are.
static size_t file_matrix_bytes(unsigned width, unsigned rows, unsigned cols)
{
    return width == 1 ? t1_size(rows, cols) : matrix_bytes(width, rows, cols);
}
// The file extent (16 KB aligned) of an expert with a ternary matrix, and what unpacking adds to its raw bytes.
static size_t t1_extent(const struct expert_collection *c, unsigned bits)
{
    const size_t bytes = (MODEL_EXPERT_MATRICES - 1) * file_matrix_bytes(expert_gate_width(bits), c->hidden, MODEL_EXPERT_WIDTH)
                         + file_matrix_bytes(expert_down_width(bits), MODEL_EXPERT_WIDTH, c->hidden);
    return (bytes + 16383) / 16384 * 16384;
}
static size_t t1_growth(const struct expert_collection *c, unsigned bits)
{
    const unsigned gate = expert_gate_width(bits), down = expert_down_width(bits);
    const unsigned W = MODEL_EXPERT_WIDTH;
    return (MODEL_EXPERT_MATRICES - 1) * (gate == 1 ? matrix_bytes(2, c->hidden, W) - t1_size(c->hidden, W) : 0)
           + (down == 1 ? matrix_bytes(2, W, c->hidden) - t1_size(W, c->hidden) : 0);
}

static inline uint8x16_t trit_digits(uint8x16_t q, uint8x16_t power)
{
    const uint8x16_t t = vmulq_u8(q, power), three = vdupq_n_u8(3);
    return vuzp2q_u8(vreinterpretq_u8_u16(vmull_u8(vget_low_u8(t), vget_low_u8(three))), vreinterpretq_u8_u16(vmull_high_u8(t, three)));
}

static const unsigned char *t1_unpack(const unsigned char *in, unsigned rows, unsigned cols, unsigned char **out)
{
    static const uint8_t tail_powers[16] = {1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27};
    const uint8x16_t tails = vld1q_u8(tail_powers);
    unsigned char *o = *out;
    for (unsigned tile = 0; tile < rows / 4; ++tile) {
        uint64_t units;
        memcpy(&units, in, 8), memcpy(o, &units, 8), in += 8, o += 8;
        for (unsigned g = 0; g < cols / QUANT_GROUP; ++g, in += 56, o += 72) {
            uint32_t scales, tail;
            memcpy(&scales, in, 4), memcpy(&tail, in + 52, 4);
            const uint8x16_t q[3] = {vld1q_u8(in + 4), vld1q_u8(in + 20), vld1q_u8(in + 36)};
            uint8x16_t crumbs[4] = {vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0)};
#pragma clang loop unroll(full)
            for (unsigned p = 0, power = 1; p < 15; ++p, power = p % 5 ? power * 3 : 1) {
                const uint8x16_t d = trit_digits(q[p / 5], vdupq_n_u8((uint8_t)power));
                switch (p % 4) {  // shifts take constants
                case 0: crumbs[p / 4] = vorrq_u8(crumbs[p / 4], d); break;
                case 1: crumbs[p / 4] = vorrq_u8(crumbs[p / 4], vshlq_n_u8(d, 2)); break;
                case 2: crumbs[p / 4] = vorrq_u8(crumbs[p / 4], vshlq_n_u8(d, 4)); break;
                default: crumbs[p / 4] = vorrq_u8(crumbs[p / 4], vshlq_n_u8(d, 6)); break;
                }
            }
            crumbs[3] = vorrq_u8(crumbs[3], vshlq_n_u8(trit_digits(vreinterpretq_u8_u32(vdupq_n_u32(tail)), tails), 6));
            const uint32_t zeros = 0x02020202;
            memcpy(o, &scales, 4), memcpy(o + 4, &zeros, 4);
            for (unsigned j = 0; j < 4; ++j) vst1q_u8(o + 8 + 16 * j, crumbs[j]);
        }
    }
    *out = o;
    return in;
}
#endif

// The service's state, one for all collections: the file, the mapped prefix, the slot pool and the per-entry state.
static struct {
    int fd;  // F_NOCACHE
    const unsigned char *prefix;
    size_t prefix_bytes, budget;
    unsigned char *slots;
    // Slot s is bytes [slot_off[s], slot_off[s + 1]) of slots; NULL: every slot is MODEL_EXPERT_SLOT_BYTES (fixed). A slot
    // takes an expert of its class or a smaller one (class: index of the size among the experts' distinct slot needs).
    size_t *slot_off;
    unsigned slot_n, classes;                  // the slots slot_off describes; size classes (1: fixed slots)
    unsigned char *slot_class, entry_class[MODEL_EXPERT_ENTRIES];
    unsigned count, active;                    // normal slot ceiling; slots in use now (expert_fit)
    bool locked;                               // serve wired the slots (keep_weights)
    uint64_t evicted, *ghost;                  // bytes evicted so far; per entry: evicted at its eviction + 1, 0: none
    int slot_of[MODEL_EXPERT_ENTRIES];         // per entry: its slot, -1: in no slot
    long *owner;                               // per slot: its entry, -1: empty
    uint64_t *used, stamp;                     // per slot: stamp of the last batch that used it
    double score[MODEL_EXPERT_ENTRIES], gain, decay;  // per entry: uses, older ones fading by decay per token (MODEL_DECAY)
    size_t ahead;                              // block pass: the first entry of the layers it has not reached, else 0 (slot_value)
    _Atomic uint32_t *ready;                   // per slot: 0 while a read into it is in flight
    bool *fetched;                             // per slot: prefetched and not used yet
    double calibration_hit;                    // share of the calibration's routing events in the prefix
    pthread_mutex_t lock;                      // reads in flight and the time the SSD had one
    pthread_cond_t completed;
    bool waiting_any;                          // only the group consumer waits on completed
    unsigned inflight, prefetch;               // prefetch: MODEL_PREFETCH, predicted experts read ahead per layer
    uint64_t busy_since;
    _Atomic uint64_t busy_ticks;                // total durations of completed intervals with reads in flight
    float skip;                                // MODEL_SKIP
} tier = {.lock = PTHREAD_MUTEX_INITIALIZER, .completed = PTHREAD_COND_INITIALIZER};

static struct {
    unsigned capacity;                          // virtual slot ceiling during decode (0: disabled)
    bool decode;
    struct {
        unsigned prefill_slots, peak_slots;
        size_t scratch_bytes;
        uint64_t revoked, pressure_revoked, uses, ready_hits;
        double revoke_ms;
    } metrics;
} expert_borrow;

// Where slot s is in tier.slots and how many bytes it has.
static size_t slot_at(unsigned s) { return tier.slot_off ? tier.slot_off[s] : (size_t)s * MODEL_EXPERT_SLOT_BYTES; }
static size_t slot_bytes(unsigned s) { return slot_at(s + 1) - slot_at(s); }
// The active slots in slots of the largest expert's size, rounded up (the unit of MODEL_SLOTS and the tuned slot count).
static unsigned expert_active_equivalent(void)
{
    return (unsigned)((slot_at(tier.active) + MODEL_EXPERT_SLOT_BYTES - 1) / MODEL_EXPERT_SLOT_BYTES);
}

// The most slots (up to limit) that fit in `bytes`: the first n slots take slot_at(n) bytes.
static unsigned expert_slots_fit(size_t bytes, unsigned limit)
{
    if (!tier.slot_off) {
        const size_t fit = bytes / MODEL_EXPERT_SLOT_BYTES;
        return fit < limit ? (unsigned)fit : limit;
    }
    unsigned low = 0, high = limit < tier.slot_n ? limit : tier.slot_n;  // slot_at(low) <= bytes
    while (low < high) {
        const unsigned mid = low + (high - low + 1) / 2;
        if (slot_at(mid) <= bytes) low = mid;
        else high = mid - 1;
    }
    return low;
}

static unsigned expert_slot_limit(size_t room, size_t prefix, unsigned limit)
{
    return expert_slots_fit(room > prefix ? room - prefix : 0, limit);
}

// Per expert use: in the prefix (hits), in a slot (slot_hits), read on demand (misses); prefetches: reads of predicted
// experts, prefetch_hits: those used by the next layer; skipped: cold uses dropped (MODEL_SKIP); bytes: all reads;
// Only the main thread updates these per-request counters, including its wait for reads.
static bool expert_pairs, expert_cost, expert_recent;
static unsigned expert_joined;
static struct expert_stats {
    uint64_t hits, slot_hits, misses, rounds, bytes, prefetches, prefetch_hits, skipped;
    double wait_ms;
    unsigned multi_waits, bypasses;
    unsigned groups, windows, merged;
    uint64_t coalesce_ns;
} expert_stats;

static struct {
    bool enabled, explicit_depth;
    struct expert_prefetch_policy policy;
    enum expert_prefetch_basis basis;
    size_t effective_bytes;
    unsigned depth;
    // Speculative admission (adaptive default, tech/expert_speculation.h); predicted: probe candidates awaiting their layer's routes.
    // displaced: per entry, evicted by a speculative read and not loaded since; busy_ticks, clock: the last busy sample.
    struct expert_speculation spec;
    struct {
        const struct expert_collection *c;
        unsigned layer, count, expert[MOE_K];
        bool cold[MOE_K];
    } predicted;
    bool displaced[MODEL_EXPERT_ENTRIES];
    uint64_t busy_ticks, clock;
    struct {
        uint64_t mode[EXPERT_PREFETCH_MODES], pressure, useful, waste, tuned, unmeasured;
        uint64_t spec_considered, spec_issued, spec_denied_demand, spec_denied_value, spec_denied_protected, spec_scored, spec_used;
    } metrics;
} adaptive_experts;

#ifdef MODEL_EXPERT_SCHEDULE_V1
static struct {
    bool enabled, decode;
    // Main-thread state. Visit indices are one-based here so zero can mean absent.
    unsigned visit, previous, leading;
    uint64_t previous_end;
    double ticks_per_run;
    unsigned next_group[MODEL_LAYERS];         // nearest visit for each resident collection group
    struct {
        const struct moe_c *config;
        const struct moe_w *weights;
        unsigned source, count, experts[MOE_K];
        unsigned predicted_count, predicted[MOE_K], method;
        double hits[2][MOE_K], trials[2][MOE_K], arrival_ticks;
    } routes[MODEL_EXPERT_VISITS];
    // All fields shared with an I/O worker are protected by tier.lock.
    bool job;
    unsigned queued_slot;                      // slot + 1 until the speculative read starts
    unsigned samples;
    double dispatch_ticks, ticks_per_byte;
    uint64_t started_bytes, started_reads;      // transfer to the main-thread counters at phase boundaries
    struct {
        uint64_t visits, considered, started, read_bytes, cancelled_for_demand, cancelled, denied_busy, denied_value, retained;
    } metrics;
} expert_scheduler;

static unsigned expert_visit_distance(unsigned from, unsigned to)
{
    const unsigned a = model_expert_visits[from - 1].run, b = model_expert_visits[to - 1].run;
    const unsigned runs = to > from ? b - a : MODEL_EXPERT_RUNS - a + b;
    return runs ? runs : 1;
}

// A cancelled closure still owns its queue ticket but cannot read or touch a slot after this point.
static void expert_scheduler_flush(bool demand)
{
    if (!expert_scheduler.enabled) return;
    pthread_mutex_lock(&tier.lock);
    const unsigned pending = expert_scheduler.queued_slot;
    if (pending) {
        expert_scheduler.queued_slot = 0;
        expert_scheduler.metrics.cancelled_for_demand += demand;
        expert_scheduler.metrics.cancelled += !demand;
    }
    const uint64_t reads = expert_scheduler.started_reads;
    expert_stats.bytes += expert_scheduler.started_bytes;
    expert_stats.prefetches += reads;
    expert_scheduler.metrics.started += reads;
    expert_scheduler.metrics.read_bytes += expert_scheduler.started_bytes;
    expert_scheduler.started_reads = expert_scheduler.started_bytes = 0;
    pthread_mutex_unlock(&tier.lock);
    if (pending) {
        const unsigned s = pending - 1;
        tier.slot_of[tier.owner[s]] = -1;
        tier.owner[s] = -1, tier.fetched[s] = false;
        atomic_store_explicit(tier.ready + s, 1, memory_order_release);
    }
}

static void expert_scheduler_reset(void)
{
    expert_scheduler_flush(false);
    expert_scheduler.visit = expert_scheduler.previous = 0;
    expert_scheduler.previous_end = 0;
    expert_scheduler.ticks_per_run = 0;
    memset(expert_scheduler.routes, 0, sizeof(expert_scheduler.routes));
}

static double expert_average(double previous, double sample)
{
    return previous > 0 ? previous + (sample - previous) / 8 : sample;
}
#endif

static const struct expert_prefetch_tuning expert_tuning = {
#ifdef TUNE_EXPERT_BUDGET
    TUNE_EXPERT_BUDGET, TUNE_EXPERT_BUDGET_LIMIT, TUNE_EXPERT_SLOTS, TUNE_EXPERT_PREFETCH
#else
    0
#endif
};

static size_t expert_effective_bytes(void)
{
    return tier.prefix_bytes + slot_at(tier.active);
}

static unsigned expert_prefetch_limit(unsigned spare_slots)
{
    if (!adaptive_experts.enabled) return tier.prefetch;
    const size_t bytes = expert_effective_bytes();
    const enum expert_prefetch_basis basis = expert_prefetch_basis(&expert_tuning, bytes, expert_active_equivalent(), adaptive_experts.explicit_depth);
    if (basis != adaptive_experts.basis) {
        expert_prefetch_rebase(&adaptive_experts.policy, basis);
        adaptive_experts.basis = basis;
    }
    unsigned depth = tier.prefetch;
    if (basis == EXPERT_PREFETCH_TUNED) depth = expert_tuning.depth, ++adaptive_experts.metrics.tuned;
    if (basis == EXPERT_PREFETCH_UNMEASURED) {
        depth = spare_slots < MOE_K ? spare_slots : MOE_K;
        ++adaptive_experts.metrics.unmeasured;
    }
    const unsigned level = atomic_load_explicit(&memory.level, memory_order_relaxed);
    const bool warning = (level & DISPATCH_MEMORYPRESSURE_WARN) != 0;
    const bool critical = (level & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0;
    if (warning || critical || adaptive_experts.policy.pressure_hold) ++adaptive_experts.metrics.pressure;
    const enum expert_prefetch_mode mode = expert_prefetch_choose(&adaptive_experts.policy, warning, critical);
    ++adaptive_experts.metrics.mode[mode];
    adaptive_experts.effective_bytes = bytes;
    adaptive_experts.depth = expert_prefetch_cap(mode, depth);
    return adaptive_experts.depth;
}

static void expert_prefetch_outcome(unsigned slot, bool useful)
{
    // Demand that finds an unfinished prefetch may still get partial overlap. Leave it out of the decision.
    if (!adaptive_experts.enabled || !atomic_load_explicit(tier.ready + slot, memory_order_acquire)) return;
    if (useful) ++adaptive_experts.metrics.useful;
    else ++adaptive_experts.metrics.waste;
    expert_prefetch_observe(&adaptive_experts.policy, useful);
}

static bool in_prefix_of(const struct expert_collection *c, unsigned layer, unsigned e, size_t prefix_bytes)
{
    const struct weight w = expert_extent(c, layer, e);
    // pruned experts never, and none with a ternary matrix (T1 is unpacked into a slot)
    return w.bits >= 2 && !expert_has_ternary(w.bits) && w.offset + expert_size(c, w.bits) <= prefix_bytes;
}

static bool in_prefix(const struct expert_collection *c, unsigned layer, unsigned e)
{
    return in_prefix_of(c, layer, e, tier.prefix_bytes);
}

// In memory now: mapped in the prefix or held by a slot (MODEL_SKIP keeps those, prefetch skips them).
static bool expert_resident(const struct expert_collection *c, unsigned layer, unsigned e)
{
    return in_prefix(c, layer, e) || tier.slot_of[expert_entry(c, layer, e)] >= 0;
}


static void expert_calibration(void)
{
    double inside = 0, total = 0;
    for (unsigned k = 0; k < MODEL_EXPERT_COLLECTIONS; ++k) {
        const struct expert_collection *c = model_collections + k;
        for (unsigned l = 0; l < c->layers; ++l)
            for (unsigned e = 0; e < c->count; ++e) {
                const unsigned uses = c->uses[(size_t)l * c->count + e];
                total += uses, inside += in_prefix(c, l, e) ? uses : 0;
            }
    }
    tier.calibration_hit = total ? inside / total : 0;
}

// The bytes a slot needs for an expert: its resident layout (expert_size). An expert with a ternary matrix is read into
// the slot's end and unpacked forward, so the slot also holds its extent plus the unpacking's growth (the compiler's
// MODEL_EXPERT_SLOT_BYTES is the largest of these).
static size_t expert_slot_need(const struct expert_collection *c, unsigned bits)
{
    size_t need = expert_size(c, bits);
#ifdef MODEL_EXPERT_LOW_WIDTHS
    if (expert_has_ternary(bits)) {
        const size_t unpack = (t1_extent(c, bits) + t1_growth(c, bits) + 16383) / 16384 * 16384;
        need = unpack > need ? unpack : need;
    }
#endif
    return need;
}

// Compact slots: experts differ in size (widths per projection, ternary matrices), so a slot of the largest size wastes
// the difference. Every expert gets a class, the smallest of at most EXPERT_CLASSES distinct slot sizes that holds its
// need (more distinct needs merge into the next larger size, the cheapest first), and the slots come in the classes'
// proportions of the demand of the experts outside the prefix (the root of calibration uses + 1), interleaved so that any run of
// slots from the first has about that mix. An expert takes any slot of its class or a larger one (victim_slot_for).
// The first MOE_K slots are of the largest class: a batch of the largest experts always fits.
enum { EXPERT_CLASSES = 8 };

struct expert_need { size_t bytes; unsigned count; };

static int expert_need_order(const void *a, const void *b)
{
    const size_t x = ((const struct expert_need *)a)->bytes, y = ((const struct expert_need *)b)->bytes;
    return (x > y) - (x < y);
}

// Distinct needs ascending with their counts: while more than EXPERT_CLASSES remain, merge the class whose experts waste
// the least in the next larger slot into it. Returns the number left.
static unsigned expert_need_merge(struct expert_need *need, unsigned n)
{
    while (n > EXPERT_CLASSES) {
        unsigned cheapest = 0;
        double least = INFINITY;
        for (unsigned i = 0; i + 1 < n; ++i) {
            const double waste = (double)need[i].count * (double)(need[i + 1].bytes - need[i].bytes);
            if (waste < least) least = waste, cheapest = i;
        }
        need[cheapest + 1].count += need[cheapest].count;
        memmove(need + cheapest, need + cheapest + 1, (n - cheapest - 1) * sizeof(*need));
        --n;
    }
    return n;
}

// Fills tier.entry_class and class_bytes[0..n) ascending; returns n.
static unsigned expert_classes_open(size_t class_bytes[EXPERT_CLASSES])
{
    struct expert_need *need = malloc(MODEL_EXPERT_ENTRIES * sizeof(*need));
    check(need != NULL, "expert class allocation failed");
    unsigned n = 0, all = 0;
    for (unsigned k = 0; k < MODEL_EXPERT_COLLECTIONS; ++k) {
        const struct expert_collection *c = model_collections + k;
        for (unsigned l = 0; l < c->layers; ++l)
            for (unsigned e = 0; e < c->count; ++e) {
                const struct weight w = expert_extent(c, l, e);
                if (w.bits) need[all++] = (struct expert_need){expert_slot_need(c, w.bits), 1};
            }
    }
    qsort(need, all, sizeof(*need), expert_need_order);
    for (unsigned i = 0; i < all; ++i) {  // distinct sizes with their counts
        if (n && need[n - 1].bytes == need[i].bytes) ++need[n - 1].count;
        else need[n++] = need[i];
    }
    n = expert_need_merge(need, n);
    if (!n) n = 1, need[0].bytes = MODEL_EXPERT_SLOT_BYTES;
    for (unsigned i = 0; i < n; ++i) class_bytes[i] = need[i].bytes;
    free(need);
    memset(tier.entry_class, 0, sizeof(tier.entry_class));
    for (unsigned k = 0; k < MODEL_EXPERT_COLLECTIONS; ++k) {
        const struct expert_collection *c = model_collections + k;
        for (unsigned l = 0; l < c->layers; ++l)
            for (unsigned e = 0; e < c->count; ++e) {
                const struct weight w = expert_extent(c, l, e);
                if (!w.bits) continue;
                const size_t bytes = expert_slot_need(c, w.bits);
                unsigned cls = 0;
                while (class_bytes[cls] < bytes) ++cls;
                tier.entry_class[expert_entry(c, l, e)] = (unsigned char)cls;
            }
    }
    return n;
}

// Compact slots for the experts outside a prefix of prefix_bytes. A uniform package keeps the fixed slots.
static size_t expert_transfer_bytes(const struct expert_collection *, struct weight);
// The whole budget (NULL or auto) unless a slot count was asked for or measured.
static size_t expert_slot_target(size_t budget, size_t slot, unsigned tuned, const char *request)
{
    if (request && strcmp(request, "auto"))
        return slot * number(request, MODEL_EXPERT_ENTRIES, "MODEL_SLOTS: auto or 1 to every expert");
    if (tuned) return slot * tuned;
    return budget;
}

static void expert_slots_open(size_t prefix_bytes)
{
    size_t class_bytes[EXPERT_CLASSES];
    const unsigned classes = expert_classes_open(class_bytes);
    tier.classes = classes;
    if (classes == 1 && class_bytes[0] == MODEL_EXPERT_SLOT_BYTES) return;
    double demand[EXPERT_CLASSES] = {0}, total = 0;
    for (unsigned k = 0; k < MODEL_EXPERT_COLLECTIONS; ++k) {
        const struct expert_collection *c = model_collections + k;
        for (unsigned l = 0; l < c->layers; ++l)
            for (unsigned e = 0; e < c->count; ++e)
                if (expert_extent(c, l, e).bits && !in_prefix_of(c, l, e, prefix_bytes)) {
                    double uses = sqrt(1.0 + c->uses[(size_t)l * c->count + e]);  // replayed on captured decode streams: better than 1 or the plain count
                    if (expert_cost) {
                        const struct weight w = expert_extent(c, l, e);
                        uses *= 0.35 + expert_transfer_bytes(c, w) / 3.4e6;
                    }
                    demand[tier.entry_class[expert_entry(c, l, e)]] += uses, total += uses;
                }
    }
    if (!total) demand[classes - 1] = total = 1;
    const unsigned n = MODEL_EXPERT_ENTRIES;
    tier.slot_off = malloc((n + 1) * sizeof(*tier.slot_off)), tier.slot_class = malloc(n);
    check(tier.slot_off && tier.slot_class, "expert slot allocation failed");
    unsigned placed[EXPERT_CLASSES] = {0};
    tier.slot_off[0] = 0;
    for (unsigned s = 0; s < n; ++s) {
        unsigned pick = classes - 1;
        if (s >= MOE_K) {  // the class furthest behind its share
            double behind = -INFINITY;
            for (unsigned i = 0; i < classes; ++i) {
                const double lag = demand[i] / total * (s + 1) - placed[i];
                if (demand[i] > 0 && lag > behind) behind = lag, pick = i;
            }
        }
        ++placed[pick], tier.slot_class[s] = (unsigned char)pick, tier.slot_off[s + 1] = tier.slot_off[s] + class_bytes[pick];
    }
    tier.slot_n = n;
}

static void open_experts(const struct compiled_model *model, bool borrow)
{
    char path[PATH_MAX + 16];
    uint32_t size = PATH_MAX;
    if (SETTING("EXPERT_FILE")) snprintf(path, sizeof(path), "%s", SETTING("EXPERT_FILE"));
    else check(_NSGetExecutablePath(path, &size) == 0 && strlen(path) + 9 <= sizeof(path), "cannot find the executable's path");
    if (!SETTING("EXPERT_FILE")) strcat(path, ".experts");
    tier.fd = open(path, O_RDONLY);
    const int mapped = open(path, O_RDONLY);
    off_t end = tier.fd >= 0 ? lseek(tier.fd, 0, SEEK_END) : -1;
    if (end != (off_t)MODEL_EXPERT_FILE_BYTES || mapped < 0) {
        fprintf(stderr, "%s: missing, or not this model's expert file (%lld bytes, expected %zu)\n", path, (long long)end,
                (size_t)MODEL_EXPERT_FILE_BYTES);
        exit(EXIT_FAILURE);
    }
#ifdef MODEL_EXPERT_LAYOUT_OFFSET
    check(expert_layout_matches(tier.fd, mapped, MODEL_EXPERT_LAYOUT_OFFSET, model_expert_layout_record),
          "expert sidecar layout does not match the compiled schedule");
#endif
    check(!fcntl(tier.fd, F_NOCACHE, 1), "could not enable uncached expert reads");
    // Leave room for the first 4,096 positions where possible, with the selected KV layout.
    const size_t slot = MODEL_EXPERT_SLOT_BYTES, floor = MOE_K * slot;
    size_t budget = 0, cap = SIZE_MAX;
    if (memory.bounded) {
        // Per-entry state in the image is already charged. These are the dynamic slot tables and eviction ghosts.
        const size_t entries = MODEL_EXPERT_ENTRIES;
        const size_t tables = page_bytes(entries * sizeof(*tier.owner)) + page_bytes(entries * sizeof(*tier.used)) +
                              page_bytes(entries * sizeof(*tier.ready)) + page_bytes(entries * sizeof(*tier.fetched)) +
                              page_bytes(entries * sizeof(*tier.ghost));
        memory_charge(tables);
        const size_t room = memory_room();
        size_t kv = kv_resident_bytes(model, MODEL_CONTEXT < 4096 ? MODEL_CONTEXT : 4096);
        if (kv_spill_enabled) {
            const size_t hot = kv_spill_hot_limit - page_bytes(RING_BYTES);
            if (kv > hot) kv = hot;
            kv -= page_bytes(COMPACT_RING);  // the fixed key ring and store metadata are already charged
        } else
            kv -= memory.kv;
        if (room >= floor) budget = room - (kv < room - floor ? kv : room - floor);
        else {
            if (room < MODEL_EXPERT_FILE_BYTES)
                memory_limit_error("core and one token's expert slots", memory.total - room +
                                   (floor < MODEL_EXPERT_FILE_BYTES ? floor : MODEL_EXPERT_FILE_BYTES));
            budget = MODEL_EXPERT_FILE_BYTES;
        }
    }
    if (SETTING("BUDGET")) {
        cap = size_setting("MODEL_BUDGET", SETTING("BUDGET"), 1);
        budget = memory.bounded && budget < cap ? budget : cap;
    }
    tier.budget = budget;
    expert_recent = setting("EXPERT_RECENT", 0, 1);
    expert_cost = setting("EXPERT_COST", 0, 1);
    expert_pairs = setting("EXPERT_PAIR", 0, 1);
    tier.skip = SETTING("SKIP") ? strtof(SETTING("SKIP"), NULL) : 0;
    unsigned prefetch = MOE_K, slots_default = 0;
    // The sweep used this cap with all experts eligible. An approximate skip policy depends on residency.
    if (!tier.skip && expert_prefetch_tuned_budget(&expert_tuning, budget) && budget < MODEL_EXPERT_FILE_BYTES)
        prefetch = expert_tuning.depth, slots_default = expert_tuning.slots;
    tier.prefetch = setting("PREFETCH", prefetch, MOE_K);
    adaptive_experts.explicit_depth = SETTING("PREFETCH") != NULL;
    tier.decay = SETTING("DECAY") ? strtod(SETTING("DECAY"), NULL) : 0.95, tier.gain = 1;
    check(tier.decay >= 0 && tier.decay <= 1, "MODEL_DECAY: 0 (LRU) or a fraction up to 1");
#ifdef MODEL_EXPERT_LOW_WIDTHS
    const bool slotless = false;  // ternary experts are always read into slots
#else
    const bool slotless = budget >= MODEL_EXPERT_FILE_BYTES;
#endif
    if (slotless) tier.prefix_bytes = MODEL_EXPERT_FILE_BYTES;
    if (!slotless || (memory.bounded && memory_room() >= floor)) {
        const char *request = SETTING("SLOTS");
        size_t target = expert_slot_target(budget, slot, slots_default, request);
        const size_t slot_limit = request && strcmp(request, "auto") ? target / slot : MODEL_EXPERT_ENTRIES;
        if (memory.bounded && target > budget) target = budget;
        // Slots of the experts' real sizes (MODEL_EXPERT_COMPACT=0: every slot the largest expert's size).
        if (!slotless && setting("EXPERT_COMPACT", 1, 1))
            expert_slots_open(budget > target ? (budget - target) / 16384 * 16384 : 0);
        tier.count = expert_slots_fit(target, MODEL_EXPERT_ENTRIES);
        tier.count = tier.count < MOE_K ? MOE_K : tier.count > MODEL_EXPERT_ENTRIES ? MODEL_EXPERT_ENTRIES : tier.count;
        if (slotless) tier.count = MOE_K;  // dormant until the growing KV needs the prefix's space
        else {
            if (memory.bounded) {
                const size_t room = memory_room();
                if (room < floor) memory_limit_error("core and one token's expert slots", memory.total - room + floor);
            }
            tier.prefix_bytes = budget > slot_at(tier.count) ? (budget - slot_at(tier.count)) / 16384 * 16384 : 0;
            if (tier.prefix_bytes > MODEL_EXPERT_FILE_BYTES) tier.prefix_bytes = MODEL_EXPERT_FILE_BYTES;
        }
        unsigned reserve = tier.count;
        if (borrow && memory.bounded && !slotless && !tier.skip) {
            const size_t room = memory_room();
            const unsigned fit = expert_slot_limit(room < cap ? room : cap, tier.prefix_bytes, expert_slots_fit((size_t)slot_limit * slot, MODEL_EXPERT_ENTRIES));
            if (fit > reserve) reserve = fit;
            expert_borrow.capacity = reserve;
        }
        void *slots = mmap(NULL, slot_at(reserve), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        tier.owner = malloc(reserve * sizeof(*tier.owner)), tier.used = calloc(reserve, sizeof(*tier.used));
        tier.ready = malloc(reserve * sizeof(*tier.ready)), tier.fetched = calloc(reserve, sizeof(*tier.fetched));
        check(slots != MAP_FAILED && tier.owner && tier.used && tier.ready && tier.fetched, "expert slot allocation failed");
        tier.slots = slots;
        for (unsigned s = 0; s < reserve; ++s) tier.owner[s] = -1, atomic_init(tier.ready + s, 1);
        tier.active = slotless ? 0 : tier.count;
        check((tier.ghost = calloc(MODEL_EXPERT_ENTRIES, sizeof(*tier.ghost))) != NULL, "expert ghost allocation failed");
        // The system's memory-pressure events, on a queue of their own; expert_fit reads the level at the next batch.
        memory_watch_pressure();
    }
    // One shared mapping of the whole file: the tail is evicted through it, the prefix stays mapped for the kernels.
    unsigned char *map = mmap(NULL, MODEL_EXPERT_FILE_BYTES, PROT_READ, MAP_SHARED, mapped, 0);
    check(map != MAP_FAILED, "cannot map the expert file");
    close(mapped);
    if (tier.prefix_bytes < MODEL_EXPERT_FILE_BYTES) {
        msync(map + tier.prefix_bytes, MODEL_EXPERT_FILE_BYTES - tier.prefix_bytes, MS_INVALIDATE);
        munmap(map + tier.prefix_bytes, MODEL_EXPERT_FILE_BYTES - tier.prefix_bytes);
    }
    if (tier.prefix_bytes) madvise(map, tier.prefix_bytes, MADV_WILLNEED);
    tier.prefix = map;
    for (size_t i = 0; i < MODEL_EXPERT_ENTRIES; ++i) tier.slot_of[i] = -1;
    expert_calibration();
}

static struct weight at_address(const unsigned char *address, unsigned bits)
{
    return (struct weight){(size_t)((uintptr_t)address - (uintptr_t)weight_start), bits, false};  // weight_base undoes it
}

#include "tech/demand_trace.h"

static size_t expert_transfer_bytes(const struct expert_collection *c, struct weight w)
{
#ifdef MODEL_EXPERT_LOW_WIDTHS
    if (expert_has_ternary(w.bits)) return t1_extent(c, w.bits);
#endif
    return expert_size(c, w.bits);
}

#ifdef MODEL_EXPERT_SCHEDULE_V1
// Use the last route at the group’s next visit as evidence of reuse. Proximity discounts later uses.
// Legacy decay/recency still orders equal costs, including groups with no route evidence.
static double expert_reuse(const struct expert_collection *c, unsigned s)
{
    if (tier.owner[s] < 0 || !expert_scheduler.visit) return 0;
    const unsigned entry = (unsigned)tier.owner[s], next = expert_scheduler.next_group[entry / c->count];
    if (!next) return 0;
    const typeof(expert_scheduler.routes[0]) *r = expert_scheduler.routes + next - 1;
    for (unsigned i = 0; i < r->count; ++i)
        if (r->experts[i] == entry % c->count)
            return 0.5 / expert_visit_distance(expert_scheduler.visit, next);
    return 0;
}

static double expert_slot_cost(const struct expert_collection *c, unsigned s)
{
    const double reuse = expert_reuse(c, s);
    if (!reuse) return 0;
    const unsigned entry = (unsigned)tier.owner[s];
    return reuse * expert_transfer_bytes(c, expert_extent(c, entry / c->count, entry % c->count));
}
#endif

// Reads run on the global queue, many at a time (the SSD probe reached 3.4 GB/s at queue depth 4 or higher); a slot's ready word
// turns 1 when its read is in, and its waiters wake.
// The extent of an expert with a ternary matrix is read into the slot's end and unpacked forward in place (t1_unpack,
// and a plain copy for its affine matrices).
// The compiler rounds each extent to a 16 KiB boundary. Padding can hold a layout
// record and must never become part of the second expert.
static __attribute__((noinline)) void read_pair(int fd, off_t offset, void *first, size_t bytes,
                                                 size_t gap, void *second, size_t extra)
{
    unsigned char padding[16384];
    check(gap < sizeof(padding), "invalid expert alignment");
    struct iovec vec[] = {{first, bytes}, {padding, gap}, {second, extra}};
    if (preadv(fd, vec, 3, offset) != (ssize_t)(bytes + gap + extra))
        check(pread(fd, first, bytes, offset) == (ssize_t)bytes &&
              pread(fd, second, extra, offset+bytes+gap) == (ssize_t)extra, "paired expert read failed");
}

static void read_extent(unsigned s, const struct expert_collection *c, struct weight w, bool speculative,
                        struct demand_expert *demand, unsigned second, size_t gap, size_t extra)
{
    if (demand) demand->submit = demand_tick();
    unsigned char *slot = tier.slots + slot_at(s);
    const off_t offset = (off_t)w.offset;
    const unsigned F = c->hidden;
#ifdef MODEL_EXPERT_LOW_WIDTHS
    const bool ternary = expert_has_ternary(w.bits);
    const size_t room = slot_bytes(s), bytes = ternary ? t1_extent(c, w.bits) : expert_size(c, w.bits);
    const size_t at = ternary && room >= bytes ? room - bytes : 0, growth = ternary ? t1_growth(c, w.bits) : 0;
    check(!ternary || (room >= bytes && at >= growth), "expert slots too small to unpack T1 in place");
#else
    const size_t room = slot_bytes(s), bytes = expert_size(c, w.bits), at = 0;
    (void)F;
#endif
    check(room >= expert_size(c, w.bits), "expert slot too small for its expert");
    if (extra) {
        check(extra <= slot_bytes(second) && s != second, "invalid paired expert slots");
        atomic_store_explicit(tier.ready + second, 0, memory_order_relaxed);
        ++expert_joined;
    }
    atomic_store_explicit(tier.ready + s, 0, memory_order_relaxed);
#ifdef MODEL_EXPERT_SCHEDULE_V1
    const bool sample = expert_scheduler.enabled;
    const uint64_t submitted = sample ? mach_absolute_time() : 0;
    if (speculative) {
        pthread_mutex_lock(&tier.lock);
        expert_scheduler.job = true, expert_scheduler.queued_slot = s + 1;
        pthread_mutex_unlock(&tier.lock);
    } else
#else
    (void)speculative;
#endif
    {
        expert_stats.bytes += bytes + gap + extra;
        pthread_mutex_lock(&tier.lock);
        if (tier.inflight++ == 0) tier.busy_since = mach_absolute_time();
        pthread_mutex_unlock(&tier.lock);
    }
    dispatch_async(dispatch_get_global_queue(speculative ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INTERACTIVE, 0), ^{
#ifdef MODEL_EXPERT_SCHEDULE_V1
        if (speculative) {
            pthread_mutex_lock(&tier.lock);
            if (!expert_scheduler.queued_slot) {
                expert_scheduler.job = false;
                pthread_mutex_unlock(&tier.lock);
                return;
            }
            expert_scheduler.queued_slot = 0;
            ++expert_scheduler.started_reads;
            expert_scheduler.started_bytes += bytes;
            if (tier.inflight++ == 0) tier.busy_since = mach_absolute_time();
            pthread_mutex_unlock(&tier.lock);
        }
        const uint64_t started = sample ? mach_absolute_time() : 0;
#endif
        if (demand) demand->read_start = demand_tick();
        if (extra) {
            read_pair(tier.fd, offset, slot + at, bytes, gap, tier.slots + slot_at(second), extra);
        } else check(pread(tier.fd, slot + at, bytes, offset) == (ssize_t)bytes, "expert read failed");
        if (demand) demand->read_end = demand_tick();
#ifdef MODEL_EXPERT_LOW_WIDTHS
        if (ternary) {
            unsigned char *out = slot;
            const unsigned char *in = slot + at;
            for (unsigned which = EXPERT_FIRST; which < 3; ++which) {
                const unsigned width = which == 2 ? expert_down_width(w.bits) : expert_gate_width(w.bits);
                const unsigned rows = which == 2 ? MODEL_EXPERT_WIDTH : F, columns = which == 2 ? F : MODEL_EXPERT_WIDTH;
                if (width == 1) in = t1_unpack(in, rows, columns, &out);
                else {  // affine: the bytes move forward, behind the input
                    const size_t n = matrix_bytes(width, rows, columns);
                    memmove(out, in, n), in += n, out += n;
                }
            }
        }
#endif
#ifdef MODEL_EXPERT_SCHEDULE_V1
        const uint64_t finished = sample ? mach_absolute_time() : 0;
#endif
        pthread_mutex_lock(&tier.lock);
#ifdef MODEL_EXPERT_SCHEDULE_V1
        if (sample && !speculative) {
            expert_scheduler.dispatch_ticks = expert_average(expert_scheduler.dispatch_ticks, started - submitted);
            expert_scheduler.ticks_per_byte = expert_average(expert_scheduler.ticks_per_byte, (double)(finished - started) / (bytes + gap + extra));
            if (expert_scheduler.samples < 8) ++expert_scheduler.samples;
        }
        if (speculative) expert_scheduler.job = false;
#endif
        if (--tier.inflight == 0)
            atomic_fetch_add_explicit(&tier.busy_ticks, mach_absolute_time() - tier.busy_since, memory_order_relaxed);
        if (demand) demand->ready = demand_tick();
        atomic_store_explicit(tier.ready + s, 1, memory_order_release);
        if (extra) atomic_store_explicit(tier.ready + second, 1, memory_order_release);
        if (tier.waiting_any) pthread_cond_signal(&tier.completed);
        pthread_mutex_unlock(&tier.lock);
        if (extra) os_sync_wake_by_address_all(tier.ready + second, sizeof(*tier.ready), OS_SYNC_WAKE_BY_ADDRESS_NONE);
        os_sync_wake_by_address_all(tier.ready + s, sizeof(*tier.ready), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    });
}

static void read_slot(unsigned s, const struct expert_collection *c, struct weight w, bool speculative, struct demand_expert *demand)
{
    read_extent(s, c, w, speculative, demand, 0, 0, 0);
}

struct expert_read { struct weight w; unsigned slot; };

static int by_expert_offset(const void *x, const void *y)
{
    const size_t a = ((const struct expert_read *)x)->w.offset, b = ((const struct expert_read *)y)->w.offset;
    return (a > b) - (a < b);
}

static void expert_wait_record(_Atomic uint32_t *ready, struct demand_expert *demand)  // NULL: in the prefix
{
    if (!ready || atomic_load_explicit(ready, memory_order_acquire)) return;
    const uint64_t mark = detail_start(), outside = kernel_begin();
    const double start = milliseconds();
    if (demand) demand->wait_start = demand_tick();
    while (!atomic_load_explicit(ready, memory_order_acquire))
        os_sync_wait_on_address(ready, 0, sizeof(*ready), OS_SYNC_WAIT_ON_ADDRESS_NONE);
    if (demand) demand->wait_end = demand_tick();
    expert_stats.wait_ms += milliseconds() - start;
    detail_end(DETAIL_EXPERT_WAIT, mark);
    outside_end(OUT_SSD, outside);
}

static void expert_wait(_Atomic uint32_t *ready) { expert_wait_record(ready, NULL); }

// What replacing slot s costs, for the comparison below only. An expert of a layer the current block pass has not reached
// (tier.ahead) outranks every expert behind it: the pass visits each layer once and uses most of its experts.
static double slot_value(unsigned s)
{
    if (tier.owner[s] < 0) return -1;
    const double score = tier.score[tier.owner[s]];
    return tier.ahead && (size_t)tier.owner[s] >= tier.ahead ? 1e100 * (1 + score) : score;
}

// Slot replacement: the least frequently used slot the current batch does not hold,
// the least recently used among equals; -1 when there is none. Frequency: uses per entry, a prompt's routing counts
// included (the seed), older uses fading by MODEL_DECAY per token (default 0.95; 0: plain LRU). Replayed on 8,192
// tokens per language (tools/simulate_tiers.py --policy lfu), it reads 3 / 7 / 25% fewer bytes per EN token than LRU at
// 4.7 / 6 / 8 GiB, 12 / 17 / 52% fewer IT (decay 0.9-0.99 within 1-2 points of each other).
static int victim_slot_for(const struct expert_collection *c, bool ready_only, bool demand, unsigned class)
{
    int s = -1;
#ifdef MODEL_EXPERT_SCHEDULE_V1
    int scheduled = -1;
    double minimum = 0;
#else
    (void)c, (void)demand;
#endif
    for (unsigned i = 0; i < tier.active; ++i) {
        if (tier.used[i] == tier.stamp || (ready_only && !atomic_load_explicit(tier.ready + i, memory_order_relaxed))) continue;
        if (tier.slot_class && tier.slot_class[i] < class) continue;  // too small for the expert
        const double a = slot_value(i);
#ifdef MODEL_EXPERT_SCHEDULE_V1
        if (expert_scheduler.visit) {
            const double cost = expert_slot_cost(c, i);
            const double b = scheduled < 0 ? -1 : slot_value((unsigned)scheduled);
            if (scheduled < 0 || cost < minimum ||
                (cost == minimum && (a < b || (a == b && tier.used[i] < tier.used[scheduled]))))
                scheduled = (int)i, minimum = cost;
        }
#endif
        const double b = s < 0 ? -1 : slot_value((unsigned)s);
        // equal scores: the least recently used; between empty slots the smaller one
        const bool smaller = s >= 0 && a < 0 && tier.slot_class && tier.slot_class[i] != tier.slot_class[s];
        if (s < 0 || a < b || (a == b && (smaller ? tier.slot_class[i] < tier.slot_class[s] : tier.used[i] < tier.used[s]))) s = (int)i;
    }
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (scheduled >= 0) {
        expert_scheduler.metrics.retained += demand && s != scheduled;
        return scheduled;
    }
#endif
    return s;
}

// Any slot (the smallest class): the victim for experts of every size.
__attribute__((unused)) static int victim_slot(const struct expert_collection *c, bool ready_only, bool demand)
{
    return victim_slot_for(c, ready_only, demand, 0);
}

// tokens[e]: uses of the collection's expert e in layer. The decay advances once per token, at the first layer of the
// first collection (the trunk's, which every token runs first).
static void count_uses(const struct expert_collection *c, unsigned layer, const unsigned *tokens, unsigned T)
{
    if (!tier.decay) return;
    if (!layer && !c->base) {
        if (tier.gain > 1e20) {
            for (size_t i = 0; i < MODEL_EXPERT_ENTRIES; ++i) tier.score[i] /= tier.gain;
            tier.gain = 1;
        }
        tier.gain /= pow(tier.decay, T);
    }
    // The block's uses fade like decoded ones, spread evenly over its tokens (recent_uses has their real order).
    const double fade = T > 1 && tier.decay < 1 ? (1 - pow(tier.decay, T)) / ((1 - tier.decay) * T) : 1;
    for (unsigned e = 0; e < c->count; ++e) tier.score[expert_entry(c, layer, e)] += tokens[e] * tier.gain * fade;
}

// Slot s forgets its expert, which becomes a ghost (memory_adapt).
static void evict_slot(unsigned s)
{
    if (tier.owner[s] < 0) return;
    if (tier.fetched[s]) expert_prefetch_outcome(s, false);
    tier.slot_of[tier.owner[s]] = -1;
    tier.evicted += slot_bytes(s), tier.ghost[tier.owner[s]] = tier.evicted + 1;
    tier.owner[s] = -1, tier.fetched[s] = false;
}

static void assign_slot(unsigned s, const struct expert_collection *c, unsigned layer, unsigned e)
{
    evict_slot(s);
    tier.owner[s] = (long)expert_entry(c, layer, e), tier.slot_of[tier.owner[s]] = (int)s;
    tier.used[s] = tier.stamp, tier.fetched[s] = false;
    adaptive_experts.displaced[tier.owner[s]] = false;
}

// Before a range the GPU reads is remapped or unmapped. The next Metal visit binds what is left (expert_batch).
// ponytail: drops the unchanged prefix too, whose pages Metal wires again (about 12 ms per GiB on an M4). Bind and drop
// the slots on their own if a growing KV shrinks them often.
static void expert_unbind(void)
{
#if MODEL_GPU_HYBRID
    if (gpu_batch.bound) gpu_batch.bind(NULL, 0);
    gpu_batch.bound = false;
#endif
}

// The active slots for the budget and the pressure now (see memory above), at the start of a batch, when no kernel uses
// a slot. Dropped slots wait for their reads, give their experts up as ghosts and their pages back.
// The prefix only shrinks when even the slot floor no longer fits; its remaining extents stay in place.
// Drop the highest-numbered slots so the remaining slots keep their addresses. Explicit page release under memory
// pressure avoids toggling purgeable state on each slot for each layer and checking for asynchronous purges.
static void expert_fit(void)
{
    size_t slots = SIZE_MAX;
    if (memory.bounded) {
        const size_t room = memory_room(), floor = (size_t)MOE_K * MODEL_EXPERT_SLOT_BYTES;
        if (!tier.active && tier.prefix_bytes == MODEL_EXPERT_FILE_BYTES && tier.prefix_bytes <= room) return;
        if (!tier.count || room < floor)
            memory_limit_error("core, workspace, KV and one token's experts", memory.total - room +
                               (tier.count ? floor : MODEL_EXPERT_FILE_BYTES));
        if (tier.prefix_bytes > room - floor) {
            const size_t prefix = (room - floor) / 16384 * 16384, bytes = tier.prefix_bytes - prefix;
            const unsigned char *tail = tier.prefix + prefix;
            expert_unbind();
            if (tier.locked) munlock(tail, bytes);
            msync((void *)tail, bytes, MS_INVALIDATE);
            check(!munmap((void *)tail, bytes), "expert prefix release failed");
            tier.prefix_bytes = prefix;
            expert_calibration();
        }
        slots = expert_slots_fit(room - tier.prefix_bytes, UINT_MAX);
    }
    const unsigned level = atomic_load_explicit(&memory.level, memory_order_relaxed);
    const bool pressure = level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL);
    const unsigned limit = expert_borrow.decode && !pressure ? expert_borrow.capacity : tier.count;
    unsigned want = slots < limit ? (unsigned)slots : limit;
    want = level & DISPATCH_MEMORYPRESSURE_CRITICAL ? 0 : level & DISPATCH_MEMORYPRESSURE_WARN ? want / 2 : want;
    want = want < MOE_K ? MOE_K : want;
    want = want < limit ? want : limit;
    if (want == tier.active) return;
    expert_unbind();
    const bool shrink = want < tier.active;
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (shrink) expert_scheduler_flush(false);
#endif
    const unsigned from = shrink ? want : tier.active, to = shrink ? tier.active : want;
    unsigned char *const at = tier.slots + slot_at(from);
    const size_t bytes = slot_at(to) - slot_at(from);
    for (unsigned s = from; shrink && s < to; ++s) expert_wait(tier.ready + s), evict_slot(s);
    if (shrink && tier.locked) munlock(at, bytes);  // wired pages (serve) are not released otherwise
    if (shrink) release_pages(at, bytes);
    else if (!memory.bounded) madvise(at, bytes, MADV_FREE_REUSE);
    if (!shrink && tier.locked && mlock(at, bytes)) {
        // Above the wired limit: stop growing slots instead of running unlocked slots in the compressor.
        tier.count = tier.active < MOE_K ? MOE_K : tier.active;
        return;
    }
    if (expert_borrow.capacity && shrink && tier.active > tier.count) {
        const unsigned removed = tier.active - (want > tier.count ? want : tier.count);
        expert_borrow.metrics.revoked += removed;
        if (pressure) expert_borrow.metrics.pressure_revoked += removed;
    }
    tier.active = want;
    if (expert_borrow.decode && want > expert_borrow.metrics.peak_slots) expert_borrow.metrics.peak_slots = want;
}

// Kernels and their workers have finished with prefill scratch. Committed KV, model state and the mapped expert
// prefix retain their usual charges. Slot pages are touched only when the existing service fills them.
static void expert_borrow_begin(void)
{
    if (!expert_borrow.capacity) return;
    expert_borrow.metrics = (typeof(expert_borrow.metrics)){.prefill_slots = tier.active, .peak_slots = tier.active};
    if (expert_borrow.capacity <= tier.count || tier.locked) return;
    expert_borrow.decode = true;
    const unsigned level = atomic_load_explicit(&memory.level, memory_order_relaxed);
    if (!(level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))) {
        size_t reclaimable = 0;
        for (unsigned i = 0; i < scratch_count; ++i)
            if (scratches[i]->charged) reclaimable += page_bytes(scratches[i]->used);
        const size_t room = memory_room();
        const unsigned available = expert_slot_limit(room, tier.prefix_bytes, expert_borrow.capacity);
        const unsigned after_release = expert_slot_limit(room + reclaimable, tier.prefix_bytes, expert_borrow.capacity);
        if (after_release > available && after_release > tier.count) {
            const size_t before = memory.scratch;
            for (unsigned i = 0; i < scratch_count; ++i)
                if (scratches[i]->charged) scratch_release(scratches[i]);
            expert_borrow.metrics.scratch_bytes = before - memory.scratch;
        }
    }
    expert_fit();
}

static void expert_borrow_end(void)
{
    if (!expert_borrow.decode) return;
    const double start = milliseconds();
    expert_borrow.decode = false;
    expert_fit();
    expert_borrow.metrics.revoke_ms = milliseconds() - start;
}

// At open: the most used experts of the calibration (the file's first quarter of the budget) into slots, in the
// background, so that the first prompt does not start cold.
static void seed_slots(void)
{
    if (!tier.active || !tier.slots) return;
    ++tier.stamp;
    for (unsigned k = 0; k < MODEL_EXPERT_COLLECTIONS; ++k) {
        const struct expert_collection *c = model_collections + k;
        for (unsigned l = 0; l < c->layers; ++l)
            for (unsigned e = 0; e < c->count; ++e) {
                const struct weight w = expert_extent(c, l, e);
                if (!w.bits || expert_resident(c, l, e) || !in_prefix_of(c, l, e, tier.budget / 4)) continue;
                const int s = victim_slot_for(c, true, false, tier.entry_class[expert_entry(c, l, e)]);
                if (s < 0 || tier.owner[s] >= 0) continue;
                assign_slot((unsigned)s, c, l, e);
                read_slot((unsigned)s, c, w, false, NULL);
            }
    }
    memset(&expert_stats, 0, sizeof(expert_stats));
}

// Where the experts list[0..n) of a collection's layer are, into where[], and their slots' ready words into pending[]
// (NULL: in the prefix): the longest head of the list whose experts outside the prefix fit the slots at once, with its
// misses' reads started. The unheld slots are the only ones a speculative read could use. Wait with expert_wait before
// using an expert.
struct expert_batch { unsigned count, spare_slots; };
static void reserve_expert_forecasts(void);

static struct expert_batch issue_experts(const struct expert_collection *c, unsigned layer, const unsigned *list, unsigned n,
                                         struct weight *where, _Atomic uint32_t **pending, bool forecast_next)
{
    const uint64_t mark = detail_start();
    const uint64_t waited = mark ? atomic_load_explicit(&detail_ticks[DETAIL_EXPERT_WAIT], memory_order_relaxed) : 0;
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (expert_scheduler.decode) expert_scheduler_flush(true);
#endif
    expert_fit();
    if (forecast_next) reserve_expert_forecasts();
    ++tier.stamp;
    struct expert_read reads[MODEL_EXPERTS];
    unsigned taken = 0, held = 0, missed = 0, queued = 0;
    unsigned cold = 0;
    for (unsigned i = 0; i < n && cold < tier.active; ++i) {
        if (in_prefix(c, layer, list[i])) continue;
        ++cold;  // protect only cached experts in the batch that fits the active slots
        const int s = tier.slot_of[expert_entry(c, layer, list[i])];
        if (s >= 0) tier.used[s] = tier.stamp;
    }
    for (; taken < n; ++taken) {
        const unsigned e = list[taken];
        const struct weight w = expert_extent(c, layer, e);
        pending[taken] = NULL;
        struct demand_expert *demand = demand_for(e);
        if (in_prefix(c, layer, e)) {
            if (demand) demand->issue = demand_tick(), demand->bytes = expert_transfer_bytes(c, w), demand->source = DEMAND_PREFIX;
            where[taken] = at_address(tier.prefix + w.offset, w.bits), ++expert_stats.hits;
            continue;
        }
        if (held == tier.active) break;
        int s = tier.slot_of[expert_entry(c, layer, e)];
        if (demand) {
            demand->issue = demand_tick();
            demand->bytes = expert_transfer_bytes(c, w);
            demand->source = s < 0 ? DEMAND_MISS : atomic_load_explicit(tier.ready + s, memory_order_acquire)
                              ? DEMAND_SLOT_READY : DEMAND_SLOT_BUSY;
        }
        const bool borrowed_hit = expert_borrow.decode && s >= (int)tier.count &&
                                  atomic_load_explicit(tier.ready + s, memory_order_acquire);
        if (s >= 0) {
            ++expert_stats.slot_hits;
            if (tier.fetched[s]) {
                ++expert_stats.prefetch_hits;
                expert_prefetch_outcome((unsigned)s, true);
                tier.fetched[s] = false;
            }
            tier.used[s] = tier.stamp;
        } else {
            const unsigned class = tier.entry_class[expert_entry(c, layer, e)];
            s = victim_slot_for(c, true, true, class);
            if (s < 0) {
                // Every unheld slot is being filled. Wait for the normal replacement victim and leave other reads running.
                s = victim_slot_for(c, false, true, class);
                // Compact slots can run out of a size class before the batch runs out of slots.
                if (s < 0 && held) break;
                if (s < 0) {
                    // Only later hits are protected. Release their reservations to make progress.
                    ++tier.stamp;
                    s = victim_slot_for(c, false, true, class);
                }
                check(s >= 0, "expert batch has no slot large enough");
                expert_wait(tier.ready + s);
            }
            const uint64_t ghost = tier.ghost[expert_entry(c, layer, e)];  // a miss GHOST_BYTES more slots would have saved
            // Evicted by a speculative read and demanded again within one cache turnover: that read cost this miss.
            if (adaptive_experts.displaced[expert_entry(c, layer, e)] && ghost &&
                tier.evicted + 1 - ghost <= slot_at(tier.active))
                expert_speculation_regret(&adaptive_experts.spec);
            if (ghost && tier.evicted + 1 - ghost < GHOST_BYTES)
                memory.ghost_ms[0] += 0.35 + expert_transfer_bytes(c, w) / 3.4e6;  // a read round + the bytes at 3.4 GB/s from the SSD probe
            assign_slot((unsigned)s, c, layer, e);
            if (expert_pairs && !demand) reads[queued++] = (struct expert_read){w, (unsigned)s};
            else read_slot((unsigned)s, c, w, false, demand);
            ++expert_stats.misses, ++missed;
        }
        if (expert_borrow.decode && (unsigned)s >= tier.count) {
            ++expert_borrow.metrics.uses;
            expert_borrow.metrics.ready_hits += borrowed_hit;
        }
        ++held;
        pending[taken] = tier.ready + s;
        where[taken] = at_address(tier.slots + slot_at((unsigned)s), expert_layout(w.bits));
    }
    // Change the I/O order only. The kernels still consume the original expert list.
    if (queued > 1) qsort(reads, queued, sizeof(*reads), by_expert_offset);
    for (unsigned i = 0; i < queued; ++i) {
        struct expert_read a = reads[i];
        const size_t end = a.w.offset + expert_transfer_bytes(c, a.w);
        if (i+1 < queued && reads[i+1].w.offset - end < 16384
#ifdef MODEL_EXPERT_LOW_WIDTHS
            && !expert_has_ternary(reads[i+1].w.bits)
#endif
        ) {
            struct expert_read b = reads[++i];
            read_extent(a.slot, c, a.w, false, NULL, b.slot, b.w.offset - end, expert_transfer_bytes(c, b.w));
        } else read_slot(a.slot, c, a.w, false, NULL);
    }
    expert_stats.rounds += missed > 0;
    if (mark) {
        const uint64_t blocked = atomic_load_explicit(&detail_ticks[DETAIL_EXPERT_WAIT], memory_order_relaxed) - waited;
        atomic_fetch_add_explicit(&detail_ticks[DETAIL_EXPERT_ISSUE], mach_absolute_time() - mark - blocked, memory_order_relaxed);
    }
    return (struct expert_batch){taken, tier.active - held};
}

static unsigned load_experts(const struct expert_collection *c, unsigned layer, const unsigned *list, unsigned n,
                             struct weight *where)  // blocking
{
    _Atomic uint32_t *pending[MODEL_EXPERTS];
    const unsigned taken = issue_experts(c, layer, list, n, where, pending, false).count;
    for (unsigned i = 0; i < taken; ++i) expert_wait(pending[i]);
    return taken;
}

static unsigned speculation_layer(const struct expert_collection *c, unsigned layer)
{
    return (unsigned)(expert_entry(c, layer, 0) / c->count);
}

// The predicted layer's next application has its routes: score each cold candidate by rank, read or denied.
// actual: its experts (NULL for a block of tokens); unmatched candidates are dropped.
static void speculation_resolve(const struct expert_collection *c, unsigned layer, const unsigned *actual, unsigned n)
{
    const typeof(adaptive_experts.predicted) *p = &adaptive_experts.predicted;
    if (actual && p->count && p->c == c && p->layer == layer)
        for (unsigned k = 0; k < p->count; ++k) {
            if (!p->cold[k]) continue;
            bool used = false;
            for (unsigned i = 0; i < n; ++i) used |= actual[i] == p->expert[k];
            expert_speculation_observe(&adaptive_experts.spec, speculation_layer(c, layer), k, used);
            ++adaptive_experts.metrics.spec_scored, adaptive_experts.metrics.spec_used += used;
        }
    adaptive_experts.predicted.count = 0;
}

// Share of the time since the last call with a read in flight (tier.busy_ticks counts completed intervals).
static void speculation_sample_busy(void)
{
    const uint64_t now = mach_absolute_time(), busy = atomic_load_explicit(&tier.busy_ticks, memory_order_relaxed);
    if (adaptive_experts.clock && now > adaptive_experts.clock)
        expert_speculation_busy(&adaptive_experts.spec, (double)(busy - adaptive_experts.busy_ticks) / (double)(now - adaptive_experts.clock));
    adaptive_experts.clock = now, adaptive_experts.busy_ticks = busy;
}

// Reads the cold ones of the predicted experts list[0..n) of a collection's layer into free slots now, behind the
// reads already issued (next-layer prefetch: tech/moe.c predicts them), so that they overlap the current layer's
// experts and the next layer's attention. Stops when no slot is free.
// Adaptive default: a candidate is read only if its gain is positive, with fewer than SPEC_DEMAND_INFLIGHT reads in
// flight, into a slot holding nothing more used than it. An explicit depth keeps every cold candidate up to it.
static void prefetch_experts(const struct expert_collection *c, unsigned layer, const unsigned *list, unsigned n)
{
    const bool gated = adaptive_experts.enabled && !adaptive_experts.explicit_depth;
    const unsigned long long issued = expert_stats.prefetches;
    unsigned inflight = 0;
    if (gated) {
        typeof(adaptive_experts.metrics) *m = &adaptive_experts.metrics;
        typeof(adaptive_experts.predicted) *p = &adaptive_experts.predicted;
        speculation_sample_busy();
        pthread_mutex_lock(&tier.lock);
        inflight = tier.inflight;
        pthread_mutex_unlock(&tier.lock);
        p->c = c, p->layer = layer, p->count = n < MOE_K ? n : MOE_K;
        for (unsigned k = 0; k < p->count; ++k) {
            p->expert[k] = list[k];
            p->cold[k] = !expert_resident(c, layer, list[k]);
            m->spec_considered += p->cold[k];
        }
    }
    for (unsigned k = 0; k < n; ++k) {
        const unsigned e = list[k];
        if (expert_resident(c, layer, e)) continue;
        const int s = victim_slot_for(c, true, false, tier.entry_class[expert_entry(c, layer, e)]);
        if (s < 0) break;
        bool displaces = false;
        if (gated) {
            typeof(adaptive_experts.metrics) *m = &adaptive_experts.metrics;
            displaces = tier.owner[s] >= 0 && !tier.fetched[s];
            if (inflight >= SPEC_DEMAND_INFLIGHT) { ++m->spec_denied_demand; continue; }
            if (expert_speculation_gain(&adaptive_experts.spec, speculation_layer(c, layer), k, displaces) <= 0) {
                ++m->spec_denied_value;
                continue;
            }
            if (displaces && tier.decay && tier.score[tier.owner[s]] >= tier.score[expert_entry(c, layer, e)]) {
                ++m->spec_denied_protected;
                continue;
            }
            ++m->spec_issued;
        }
        if (displaces) {
            adaptive_experts.displaced[tier.owner[s]] = true;
            expert_speculation_displace(&adaptive_experts.spec);
        }
        assign_slot((unsigned)s, c, layer, e);
        tier.fetched[s] = true;
        read_slot((unsigned)s, c, expert_extent(c, layer, e), false, NULL);
        ++expert_stats.prefetches;
    }
    if (gated) expert_prefetch_issued(&adaptive_experts.policy, expert_stats.prefetches > issued);
}

// The dedicated route capture performs file I/O. Its timings must never enter calibration.
enum { BENCH_ROUTE_MAX_TOKENS = 512, BENCH_ROUTE_MAX_BYTES = 4 << 20 };
static FILE *bench_routes;
static size_t bench_route_bytes;

static void bench_route_write(const void *p, size_t n)
{
    check(n <= BENCH_ROUTE_MAX_BYTES - bench_route_bytes &&
          fwrite(p, 1, n, bench_routes) == n, "MODEL_BENCH_ROUTES: trace exceeds its limit or cannot be written");
    bench_route_bytes += n;
}

static void bench_route_open(const char *path, const unsigned *ids, unsigned count, unsigned prompt)
{
    check(count <= BENCH_ROUTE_MAX_TOKENS && MODEL_EXPERTS <= 256 && MODEL_EXPERT_COLLECTIONS == 1,
          "MODEL_BENCH_ROUTES: needs at most 512 tokens and one collection of up to 256 experts");
    check(tier.prefetch == 0 && tier.skip == 0 && tier.decay == 0 && !adaptive_experts.enabled,
          "MODEL_BENCH_ROUTES: requires LRU with prefetch, expert skipping and adaptation disabled");
    bench_routes = fopen(path, "wbx");
    check(bench_routes, "MODEL_BENCH_ROUTES: cannot create the route file");
    const uint32_t shape[] = {count, prompt};
    uint8_t input_hash[CC_SHA256_DIGEST_LENGTH];
    // Both the native input words and trace POD fields use little-endian uint32 on the Apple arm64 target.
    CC_SHA256(ids, count * sizeof(*ids), input_hash);
    bench_route_write("C2ROUTE1", 8);
    bench_route_write(shape, sizeof(shape));
    bench_route_write(input_hash, sizeof(input_hash));
}

#if MODEL_EXPERT_MX4
#include "tech/mx4.h"
#endif
#include "tech/moe.c"
#endif

static void memory_fit(void)
{
    if (!memory.bounded) return;
#ifdef MODEL_DENSE_PAGE_SELECTION
    if (attention_superpage_scratch.used && memory.fixed + memory.scratch + memory.kv + memory.kv_warm > memory.total)
        scratch_release(&attention_superpage_scratch);
    if (attention_page_scratch.used && memory.fixed + memory.scratch + memory.kv + memory.kv_warm > memory.total)
        scratch_release(&attention_page_scratch);
#endif
    size_t kept = 0;
#ifdef MODEL_EXPERTS
    kept = tier.prefix_bytes + (tier.count ? (size_t)MOE_K * MODEL_EXPERT_SLOT_BYTES : 0);
#endif
    if (forward_copy.used && !forward_copy_busy
        && memory.fixed + memory.scratch + memory.kv + memory.kv_warm + kept > memory.total) scratch_release(&forward_copy);
    if (scan_scratch.used && memory.fixed + memory.scratch + memory.kv + memory.kv_warm + kept > memory.total)
        scratch_release(&scan_scratch);
    memory_room();
#ifdef MODEL_EXPERTS
    if (tier.prefix || tier.slots) expert_fit();
#endif
}

#if GPU_PREFILL
static bool split_waiting;  // a split pass: each layer's attention waits for the GPU's earlier tokens (split_layers)
static bool split_failed;
static double split_wait_ms;

// Compact: Metal reads and writes FP16 keys and values, so a GPU pass runs on a transient FP16 cache, the shadow
// (shadow_open: the earlier positions dequantized into it); the CPU then packs the pass's positions [shadow_from,
// shadow_from + shadow_tokens) of each layer into the compact cache, after the pass or, in a split pass, as the CPU's
// part reaches the layer. The shadow costs FP16's memory for the pass's context while it runs. Without a memory budget it
// stays mapped for the next pass, which then dequantizes only the groups closed since (shadow_valid); in between its
// pages are volatile: out of the footprint, and the system's to take, after which the next pass starts from nothing.
static void *shadow;
static unsigned shadow_context, shadow_from, shadow_tokens;
static const void *shadow_of;  // the compact cache it copies

static void shadow_pack(struct compiled_model *model, unsigned layer)
{
    static float keys[BLOCK][MODEL_KV], values[BLOCK][MODEL_KV];
    const struct kv_layer from = kv_layer(shadow, shadow_context, KV_FP16, layer);
    const struct kv_layer to = kv_layer(model->work->cache, model->context, KV_COMPACT, layer);
    for (unsigned i = 0; i < shadow_tokens; i += BLOCK) {
        const unsigned T = shadow_tokens - i < BLOCK ? shadow_tokens - i : BLOCK;
        for (unsigned t = 0; t < T; ++t) {
            const size_t at = (size_t)(shadow_from + i + t) * MODEL_KV;
            for (unsigned c = 0; c < MODEL_KV; c += 4) {
                vst1q_f32(keys[t] + c, vcvt_f32_f16(vld1_f16((const kv_t *)from.keys + at + c)));
                vst1q_f32(values[t] + c, vcvt_f32_f16(vld1_f16((const kv_t *)from.values + at + c)));
            }
            rotate_kv(values[t], MODEL_KV_HEADS, false);
        }
        compact_store(&to, layer, shadow_from + i, T, keys[0], values[0]);
    }
}
#endif

// The block's buffers, which the driver (forward.h's block_step) declares, and the per-token work between its matrix
// phases: one pool unit per token from SPREAD_TOKENS tokens on (fewer:
// on main, where a pool round costs more than the loop). Every token's operations are unchanged, so either way is
// bit-identical.
#define SPREAD_TOKENS 16
static struct {
    const struct attention_w *attention;  // step_qkv's weights
    const unsigned *ids;
    unsigned position, format;
    size_t norm;  // pre-/post-norm of step_norm, SIZE_MAX: none
    bool add;     // step_norm: x += residual first
    const float *frequency;
    float (*x)[MODEL_WIDTH], (*normalized)[MODEL_WIDTH], (*residual)[MODEL_WIDTH], (*query)[MODEL_Q], (*mixed)[MODEL_Q];
    float (*key)[MODEL_KV], (*value)[MODEL_KV], (*cosine)[MODEL_HEAD_WIDTH / 2], (*sine)[MODEL_HEAD_WIDTH / 2];
    float (*hidden)[MODEL_HIDDEN], (*up)[MODEL_HIDDEN];
} step;

static void step_embed(const struct phase *p, unsigned t);  // tech/embed.c

static void per_token(void (*task)(const struct phase *, unsigned), unsigned T)
{
    if (T >= SPREAD_TOKENS) {
        const struct kscope before = kscope;  // the generated driver's embedding step: name its phase
        if (!before.class && task == step_embed) kscope = (struct kscope){K_EMBED, embedding.bits};
        tasks(task, T);
        kscope = before;
    } else
        for (unsigned t = 0; t < T; ++t) task(NULL, t);
}

#include "tech/norm.c"
#include "tech/residual.c"
#include "tech/embed.c"
#include "tech/conv.c"

// Score profiling uses the attention driver's timers without enabling the other decode timers or pool phase report.
static bool profile_score_attention;

static inline uint64_t attention_detail_start(void)
{
    return profile_score_attention ? mach_absolute_time() : detail_start();
}

#include "tech/attention.c"
#ifndef MODEL_DELTANET_STATES
#define MODEL_DELTANET_STATES 0
#endif
#if MODEL_DELTANET_STATES
#include "tech/deltanet_driver.c"
#endif
#if MODEL_HYPER_STREAMS
#if MODEL_DFLASH || MODEL_MIXED_HYPER
#include "tech/group32.h"
#endif
#if MODEL_MIXED_HYPER && !MODEL_COMPACT_HYPER
static bool mixed_hyper;
#endif
#if MODEL_DFLASH
static void df_capture(row_t *x, unsigned T);
static bool df_captures(void);
static void df_block(unsigned position);
#endif
#include "tech/hyper_driver.c"
#endif
#if MODEL_PLE_FORMAT
#include "tech/ngram_driver.c"
#endif
#ifdef MODEL_STREAMS
#include "tech/streams.c"
#endif
#define MODEL_FORWARD_ONLY (MODEL_DELTANET_STATES || MODEL_PLE_FORMAT || MODEL_QSA)
#include "tech/sme_attention.c"
#include "tech/ffn.c"
#include "tech/loop.c"

// Dynamic YaRN uses the composition’s rotary tables: plain RoPE below
// MODEL_YARN_ORIGINAL positions, so a context that never reaches it runs bit for bit as without YaRN. A pass never
// straddles it (rope_pass splits it). Before the first pass past it the stored keys are re-rotated in place, once, to
// the smallest scale that covers the request's end (rope_end), and again if a session outgrows that scale; a rewind
// to MODEL_YARN_ORIGINAL or below rotates the kept keys back to plain. Positions never move, so a key is unrotated
// with its old angles and gain and rotated with the new ones (cos and sin times the gain, as transformers does), its
// 8-bit row or group requantized; KIVI's codes are refilled from the rotated FP16 keys by the next pass.
// MODEL_YARN=0: plain RoPE past it too (the model's native behavior, for comparison).
static unsigned rope_end;       // the current request's last position (a score row's length, prompt + limit)
static bool yarn_on __attribute__((unused)) = true;  // unused by a looped model (no score variants, no YaRN)
#if GPU_PREFILL
static bool gpu_opened;
#endif
#ifdef MODEL_YARN_ORIGINAL
static struct {
    const struct compiled_model *model;
    unsigned positions;
    const float *from, *to;  // frequencies
    float from_gain, to_gain;
} rerope;

// Pair j of every head of one position's keys (MODEL_KV values): from rerope.from's angles to rerope.to's.
static void rerope_row(float *key, const float *c0, const float *s0, const float *c1, const float *s1, float ratio)
{
    for (unsigned h = 0; h < MODEL_KV_HEADS; ++h) {
        float *head = key + h * MODEL_HEAD_WIDTH;
        for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 2; ++j) {
            const float a = head[j], b = head[j + MODEL_HEAD_WIDTH / 2];
            const float x = a * c0[j] + b * s0[j], y = b * c0[j] - a * s0[j];  // the inverse rotation
            head[j] = (x * c1[j] - y * s1[j]) * ratio, head[j + MODEL_HEAD_WIDTH / 2] = (y * c1[j] + x * s1[j]) * ratio;
        }
    }
}

static void rerope_angles(unsigned n, const float *f, float *c, float *s)
{
    for (unsigned j = 0; j < MODEL_HEAD_WIDTH / 2; ++j) {
        const float angle = n * f[j];  // step_embed's expression
        c[j] = cosf(angle), s[j] = sinf(angle);
    }
}

// Unit u: positions [u KIVI_GROUP, (u + 1) KIVI_GROUP) below rerope.positions, every layer.
static void rerope_task(const struct phase *p, unsigned u)
{
    (void)p;
    const struct compiled_model *model = rerope.model;
    const unsigned format = model->format, n0 = u * KIVI_GROUP, N = rerope.positions;
    const unsigned n1 = n0 + KIVI_GROUP < N ? n0 + KIVI_GROUP : N;
    const float ratio = rerope.to_gain / rerope.from_gain;
    static __thread float c0[KIVI_GROUP][MODEL_HEAD_WIDTH / 2], s0[KIVI_GROUP][MODEL_HEAD_WIDTH / 2];
    static __thread float c1[KIVI_GROUP][MODEL_HEAD_WIDTH / 2], s1[KIVI_GROUP][MODEL_HEAD_WIDTH / 2];
    for (unsigned n = n0; n < n1; ++n)
        rerope_angles(n, rerope.from, c0[n - n0], s0[n - n0]), rerope_angles(n, rerope.to, c1[n - n0], s1[n - n0]);
    float key[MODEL_KV];
    for (unsigned layer = 0; layer < MODEL_KV_LAYERS; ++layer) {
        const struct kv_layer l = kv_spill_enabled ? compact_key_ring(model->work->cache, layer)
                                                  : kv_layer(model->work->cache, model->context, format, layer);
        if (format == KV_COMPACT) {
            // A complete group's codes: dequantized, rotated, packed again from FP16 as at its close (kivi_pack).
            if (n1 - n0 == KIVI_GROUP) {
                struct kv_spill_lease lease = {0};
                if (kv_spill_enabled) {
                    check(u < kv_spill.ends[layer], "MODEL_KV_SPILL: missing KV group during YaRN rerotation");
                    if (!kv_spill_write_acquire(&kv_spill, layer, u, &lease)) {
                        fprintf(stderr, "MODEL_KV_SPILL: KV rerotation failed: %s\n", strerror(errno));
                        exit(EXIT_FAILURE);
                    }
                }
                for (unsigned h = 0; h < MODEL_KV_HEADS; ++h) {
                    int8_t *block = lease.data ? (int8_t *)lease.data + (size_t)h * COMPACT_BLOCK : compact_block(&l, u, h);
                    const float *scale = compact_key_scales(block);
                    static __thread kv_t group[KIVI_GROUP][MODEL_KV];  // one head's channels, at kivi_pack's stride
                    for (unsigned n = 0; n < KIVI_GROUP; ++n) {
                        for (unsigned c = 0; c < MODEL_KV; ++c) key[c] = 0;
                        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j)
                            key[h * MODEL_HEAD_WIDTH + j] = block[n * COMPACT_ROW + j] * scale[j];
                        rerope_row(key, c0[n], s0[n], c1[n], s1[n], ratio);
                        for (unsigned j = 0; j < MODEL_HEAD_WIDTH; ++j) group[n][j] = (kv_t)key[h * MODEL_HEAD_WIDTH + j];
                    }
                    for (unsigned j = 0; j < MODEL_HEAD_WIDTH; j += 8) kivi_pack(group[0] + j, block + j, COMPACT_ROW, (float *)scale + j);
                }
                if (lease.data) kv_spill_release(&kv_spill, &lease);
            }
            // The ring's FP16 rows of this group, if it still holds them.
            if (l.ring[u % 2] == u)
                for (unsigned n = n0; n < n1; ++n) {
                    kv_t *row = (kv_t *)l.keys + (size_t)(n % (2 * KIVI_GROUP)) * MODEL_KV;
                    for (unsigned c = 0; c < MODEL_KV; ++c) key[c] = row[c];
                    rerope_row(key, c0[n - n0], s0[n - n0], c1[n - n0], s1[n - n0], ratio);
                    for (unsigned c = 0; c < MODEL_KV; ++c) row[c] = (kv_t)key[c];
                }
            continue;
        }
        const unsigned type = kv_side(format, 0);
        for (unsigned n = n0; n < n1; ++n) {
            if (type == KV_FP16) {
                kv_t *row = (kv_t *)l.keys + (size_t)n * MODEL_KV;
                for (unsigned c = 0; c < MODEL_KV; ++c) key[c] = row[c];
                rerope_row(key, c0[n - n0], s0[n - n0], c1[n - n0], s1[n - n0], ratio);
                for (unsigned c = 0; c < MODEL_KV; ++c) row[c] = (kv_t)key[c];
                continue;
            }
            int8_t *codes = (int8_t *)l.keys + (size_t)n * MODEL_KV;
            float *scales = l.key_scales + (size_t)n * MODEL_KV_HEADS;
            for (unsigned c = 0; c < MODEL_KV; c += 8) {
                float32x4_t v[2];
                value_row(type, codes, c, v);
                const float scale = scales[c / MODEL_HEAD_WIDTH];
                vst1q_f32(key + c, vmulq_n_f32(v[0], scale)), vst1q_f32(key + c + 4, vmulq_n_f32(v[1], scale));
            }
            if (type == KV_INT8) rotate_kv(key, MODEL_KV_HEADS, true);  // step_qkv's rotation of int8 keys
            rerope_row(key, c0[n - n0], s0[n - n0], c1[n - n0], s1[n - n0], ratio);
            if (type == KV_INT8) rotate_kv(key, MODEL_KV_HEADS, false);
            for (unsigned h = 0; h < MODEL_KV_HEADS; ++h)
                scales[h] = quantize_row(key + h * MODEL_HEAD_WIDTH, codes + h * MODEL_HEAD_WIDTH, type);
        }
    }
}
#endif

// The stored positions [0, positions) of model's cache go from the current RoPE (rope_scale) to scale (0: plain).
static void rope_rotate(const struct compiled_model *model, unsigned positions, unsigned scale)
{
#ifdef MODEL_YARN_ORIGINAL
    if (scale == rope_scale) return;
    const float *to = scale ? model_yarn_frequency[scale - 1] : model_frequency;
    const float to_gain = scale ? model_yarn_gain[scale - 1] : 1;
    float from[MODEL_HEAD_WIDTH / 2];
    memcpy(from, model->work->frequency, sizeof(from));
    rerope = (typeof(rerope)){model, positions, from, to, rope_gain, to_gain};
    const unsigned groups = (positions + KIVI_GROUP - 1) / KIVI_GROUP;
    if (kv_spill_enabled) {
        // This rare pass visits each cold group once and keeps only one writable lease pinned.
        for (unsigned g = 0; g < groups; ++g) rerope_task(NULL, g);
    } else if (groups) tasks(rerope_task, groups);
    for (unsigned l = 0; l < MODEL_KV_LAYERS && model->format == KV_KIVI; ++l) kivi_rewrite(l, 0);  // refilled from FP16
    memcpy(model->work->frequency, to, sizeof(from));
    rope_gain = to_gain, rope_scale = scale;
#if GPU_PREFILL
    shadow_valid = 0;
    if (gpu_opened) gpu_rope(model->work->frequency, rope_gain);
#endif
#else
    (void)model, (void)positions, (void)scale;
#endif
}

// How many of the T tokens from position one pass may take, and the RoPE they need (rope_rotate first if the
// stored keys must change scale). Every pass goes through it: prefill, score, decode and verification steps.
static unsigned rope_pass(const struct compiled_model *model, unsigned position, unsigned T)
{
#ifdef MODEL_YARN_ORIGINAL
    if (!yarn_on) return T;
    if (position < MODEL_YARN_ORIGINAL) return position + T > MODEL_YARN_ORIGINAL ? MODEL_YARN_ORIGINAL - position : T;
    const unsigned end = rope_end > position + T ? rope_end : position + T;
    unsigned k = 0;
    while (k + 1 < MODEL_YARN_SCALES && end > model_yarn_scale[k] * MODEL_YARN_ORIGINAL) ++k;
    if (k + 1 > rope_scale) rope_rotate(model, position, k + 1);
#else
    (void)model, (void)position;
#endif
    return T;
}

// Restart at a position during serve's prompt reuse: every state class says whether it can. Positional
// KV truncates (compact: at its group, below); a ring of either kind holds its last positions, so it restarts only
// within MODEL_RESTART_MARGIN of the furthest position written since the sequence began (rows of earlier positions
// are overwritten past that).
static unsigned state_written;
#ifndef MODEL_RESTART_MARGIN
#define MODEL_RESTART_MARGIN UINT_MAX  // no ring
#endif
#ifndef MODEL_PREFIX_RESTART_MARGIN
#define MODEL_PREFIX_RESTART_MARGIN MODEL_RESTART_MARGIN
#endif
static unsigned restart_position(unsigned position, unsigned format, unsigned margin)
{
    // A compact group boundary works for every layer, even after the layer's earlier FP16 keys were overwritten.
    for (unsigned l = 0; l < MODEL_KV_LAYERS && format == KV_COMPACT; ++l)
        if (!compact_resumable(position, l)) {
            position = position / KIVI_GROUP * KIVI_GROUP;
            break;
        }
    // DeltaNet keeps only the terminal state. An earlier boundary needs a full replay.
    if (MODEL_FORWARD_ONLY && position != state_written) return 0;
    // The compact adjustment can move the restart outside a convolution or sliding-attention ring.
    if (position < state_written && state_written - position > margin) return 0;
    return position;
}
static void draft_block(unsigned position, unsigned T);  // tech/draft.c
#ifdef MODEL_EXPERTS
static void lookup_trim(void);
#endif
static void state_wrote(unsigned position, unsigned T)
{
#ifdef MODEL_EXPERTS
    static unsigned rows;  // embedding rows read since the last trim (covers multi-row score too)
    if ((rows += T) > BLOCK) lookup_trim(), rows = T;
#endif
    draft_block(position, T);
#if MODEL_DFLASH
    df_block(position);
#endif
    if (!position) state_written = 0;
    state_written = position + T > state_written ? position + T : state_written;
}

#include "tech/mtp.c"
struct score_pass;
static void score_readout(float (*x)[MODEL_WIDTH], unsigned T, float cap, struct score_pass *score);
#if MODEL_HAS_BLOCK_PROGRAM
enum block_code { BC_READ, BC_NORM, BC_CONV, BC_MESSAGE, BC_TRIPLET, BC_WRITE, BC_ATTENTION, BC_MOE };
struct block_op {
    enum block_code code;
    unsigned char in[3], out[3];
    unsigned char slot[3], scratch;  // 1-based output slots, total scratch rows on the first instruction
    size_t field[3], ring;
    unsigned plan, arg;
    float eps;
    bool partial;
    const void *params;
};
struct run_entry;
static bool use_block_program;
static void interpret_block(struct carry *, const struct run_entry *, struct compiled_model *, unsigned, unsigned,
                            const struct block_op *, unsigned, const unsigned char *);
#endif
static bool use_workspace_plan = true;
static inline __attribute__((unused)) bool workspace_plan_selected(void)
{
#ifdef MODEL_EXPERTS
    return use_workspace_plan && !(tier.skip > 0);
#else
    return use_workspace_plan;
#endif
}
// How many rows of a T-token pass, its last ones, the last visit computes after its state is written (feed-forward op,
// final read, readout): 0 when nothing reads them. Two, not one: a one-token pass is decode, with its own paths; and
// where the T rows would run on the SME unit enough rows to stay there, so the logits keep their bits. An expert's unit
// follows its token count, which fewer rows change, so an SME pass keeps every row of a MoE op.
static __attribute__((unused)) unsigned last_rows(unsigned T, bool read, bool all, bool moe)
{
    (void)moe;
    if (T == 1 || (read && all)) return T;
#ifdef MODEL_EXPERTS
    if (moe && (bench_routes || demand_trace.file || tier.skip > 0)) return T;  // MODEL_SKIP keeps the experts the prompt loaded
#endif
#if MODEL_HYPER_STREAMS
    if (hyper_after_write) return T;  // the draft keeps the final streams of every row
#endif
#if MODEL_DFLASH
    if (df_captures()) return T;
#endif
#if MODEL_GPU_HYBRID
    if (read && hybrid_prefill) return T;
#endif
    if (!read) return 0;
    unsigned rows = 2;
#if SME_PREFILL
    if (use_sme && T >= sme_tokens) {
        if (moe || sme_outliers) return T;
        if (sme_tokens > rows) rows = sme_tokens;
    }
#endif
    return rows < T ? rows : T;
}
// The general driver's: whether the block function runs the last visit, the rows it keeps, and those it dropped.
static __attribute__((unused)) struct { bool here; unsigned rows, cut; } last_visit;
#include "forward.h"  // lower's driver: block_step for the model's composition, the Metal layer table
#ifndef MODEL_HAS_WORKSPACE_PLAN
#define MODEL_HAS_WORKSPACE_PLAN 0
#endif
#if MODEL_HAS_BLOCK_PROGRAM
#include "tech/block_program.c"
#endif
#ifndef MODEL_SCORE_READOUT
#define MODEL_SCORE_READOUT 0
#endif

static unsigned read_ids(unsigned *ids)
{
    unsigned count;
    int status = scanf("%u", &count);
    if (status == EOF) return 0;
    check(status == 1 && count && count <= MODEL_CONTEXT, "expected a valid token count");
    for (unsigned i = 0; i < count; ++i)
        check(scanf("%u", ids + i) == 1 && ids[i] < MODEL_VOCAB, "invalid token ID");
    return count;
}

#define CACHE_PAGE 16384
static size_t cache_bytes(unsigned context, unsigned format)
{
    return (kv_cache_bytes(format, context) + CACHE_PAGE - 1) & ~(size_t)(CACHE_PAGE - 1);
}

// The positional states, then the rings (pages as written; never released: bounded and rewritten).
static void kv_open(struct compiled_model *model)
{
    model->context = KV_POSITIONS;
    const size_t sliding = page_bytes(RING_BYTES);
    memory.fixed += sliding;
    if (kv_spill_enabled) {
        const size_t ring = page_bytes(COMPACT_RING);
        const unsigned groups = (model->context + KIVI_GROUP - 1) / KIVI_GROUP;
        check(model->format == KV_COMPACT && kv_spill_hot_limit > sliding && kv_spill_hot_limit - sliding > ring,
              "MODEL_KV_SPILL: the hot budget must fit the FP16 rings and a compact group");
        const size_t hot = kv_spill_hot_limit - sliding - ring;
        const size_t metadata = kv_spill_open_bytes(MODEL_KV_LAYERS, groups, KV_SPILL_COMPACT_BLOCK_BYTES, hot);
        if (metadata == SIZE_MAX || metadata > SIZE_MAX - ring) {
            fprintf(stderr, "MODEL_KV_SPILL: invalid hot budget or geometry: %s\n", strerror(errno));
            exit(EXIT_FAILURE);
        }
        memory.kv = ring + metadata;
        memory_fit();
        if (!kv_spill_open(&kv_spill, SETTING("KV_SPILL"), MODEL_KV_LAYERS, groups, KV_SPILL_COMPACT_BLOCK_BYTES, hot)) {
            fprintf(stderr, "MODEL_KV_SPILL: cannot open KV store: %s\n", strerror(errno));
            exit(EXIT_FAILURE);
        }
        check(!atexit(kv_spill_finish), "MODEL_KV_SPILL: cannot register store cleanup");
        check(kv_spill_memory_bytes(&kv_spill) == metadata, "MODEL_KV_SPILL: store metadata exceeded its reservation");
        model->work->cache = kv_reserve(ring);
    } else {
        memory.kv = kv_resident_bytes(model, 0);
        memory_fit();
        model->work->cache = kv_reserve(cache_bytes(model->context, model->format));
    }
    if (MODEL_RING_STATES) ring_base = kv_reserve(sliding);
}

static size_t kv_resident_bytes(const struct compiled_model *model, unsigned positions)
{
    const unsigned f = model->format;
    if (f == KV_COMPACT) return page_bytes(kv_cache_bytes(f, positions));
    const size_t n = positions;
    size_t layer = page_bytes(n * MODEL_KV * kv_bytes(kv_side(f, 0))) + page_bytes(n * MODEL_KV * kv_bytes(kv_side(f, 1)));
    if (f > KV_FP16 && f < KV_KIVI) layer += 2 * page_bytes(n * MODEL_KV_HEADS * sizeof(float));
    if (f == KV_KIVI && positions > kivi_from)
        layer += page_bytes(n * MODEL_KV) + page_bytes(n / KIVI_GROUP * MODEL_KV * sizeof(float));
    return MODEL_KV_LAYERS * layer;
}

// The bytes of the positions grown to (METRICS' kv_capacity_bytes); the reservation holds KV_POSITIONS.
static size_t kv_grown_bytes(const struct compiled_model *model)
{
    const size_t rows = kv_valid < MODEL_RING_SLOTS ? kv_valid : MODEL_RING_SLOTS;
    size_t bytes = kv_cache_bytes(model->format, kv_valid) + (size_t)MODEL_RING_STATES * 2 * rows * MODEL_KV * sizeof(kv_t);
#if MODEL_QSA
    bytes += qsa_cache_bytes();
#endif
    return bytes;
}

// Positions [from, to) of every region of the cache: per layer its keys, values and 8-bit rows' scales, KIVI's codes
// and their group scales; compact's groups (its ring is never released).
static void kv_advise(const struct compiled_model *model, unsigned from, unsigned to, int advice)
{
    const unsigned C = model->context, f = model->format;
    if (f == KV_COMPACT) {
        kv_region((char *)model->work->cache + COMPACT_RING, COMPACT_GROUP, KIVI_GROUP, (C + KIVI_GROUP - 1) / KIVI_GROUP, from,
                  to, advice);
        return;
    }
    for (unsigned layer = 0; layer < MODEL_KV_LAYERS; ++layer) {
        const struct kv_layer l = kv_layer(model->work->cache, C, f, layer);
        kv_region(l.keys, MODEL_KV * kv_bytes(kv_side(f, 0)), 1, C, from, to, advice);
        kv_region(l.values, MODEL_KV * kv_bytes(kv_side(f, 1)), 1, C, from, to, advice);
        if (l.codes) {
            // Below the threshold the keys are available in FP16. Recreate the codes if a later request needs them.
            const bool drop_codes = memory.bounded && advice == MADV_FREE_REUSABLE && from <= kivi_from;
            const unsigned start = drop_codes ? 0 : from;
            kv_region(l.codes, MODEL_KV, 1, C, start, to, advice);
            kv_region(l.key_scales, MODEL_KV * sizeof(float), KIVI_GROUP, C / KIVI_GROUP, start, to, advice);
            if (drop_codes) kivi_done[layer] = 0;
        } else if (l.key_scales) {
            kv_region(l.key_scales, MODEL_KV_HEADS * sizeof(float), 1, C, from, to, advice);
            kv_region(l.value_scales, MODEL_KV_HEADS * sizeof(float), 1, C, from, to, advice);
        }
    }
}

static bool readout_better(float score, unsigned row, float best, unsigned prior)
{
#if MODEL_HEAD_LAYOUT
    if (score == best) return token_of(row) < token_of(prior);
#else
    (void)row;
    (void)prior;
#endif
    return score > best;
}

static unsigned best_token(const float *logits)
{
    const uintptr_t at = (uintptr_t)logits - (uintptr_t)argmax.logits, row = at / (MODEL_READOUT * sizeof(float));
    if (argmax.logits && at % (MODEL_READOUT * sizeof(float)) == 0 && row < argmax.tokens) {
        // Chunks in row order, each with its first maximum: the same row as the scan below.
        const struct best *b = argmax.best + row;
        unsigned best = 0;
        for (unsigned c = 1; c < argmax.chunks; ++c)
            if (readout_better(b[c * argmax.tokens].value, b[c * argmax.tokens].row,
                               b[best * argmax.tokens].value, b[best * argmax.tokens].row)) best = c;
        return token_of(b[best * argmax.tokens].row);
    }
    unsigned best = 0;
    for (unsigned j = 1; j < MODEL_READOUT; ++j)
        if (readout_better(logits[j], j, logits[best], best)) best = j;
    return token_of(best);
}

struct sampler { float temperature, top_p; unsigned top_k; uint64_t state; };

static float uniform(struct sampler *s)
{
    s->state ^= s->state >> 12;
    s->state ^= s->state << 25;
    s->state ^= s->state >> 27;
    return (float)((s->state * 2685821657736338717ULL) >> 40) / (float)(1 << 24);
}

// The sampling distribution: top-k, then top-p, at the given temperature. Fills the kept ids with their weights and
// returns the kept mass.
enum { SAMPLE_LIMIT = 64 };
enum { DISK_REWIND_DRAFT_MAX = MODEL_FORWARD_ONLY ? 0 :
       (MODEL_RESTART_MARGIN < DRAFT_MAX ? MODEL_RESTART_MARGIN : DRAFT_MAX) };
static float distribution(const float *logits, const struct sampler *s, unsigned *ids, float *weights, unsigned *keep)
{
    unsigned k = s->top_k && s->top_k < SAMPLE_LIMIT ? s->top_k : SAMPLE_LIMIT, n = 0;
    float values[SAMPLE_LIMIT];
    for (unsigned j = 0; j < MODEL_READOUT; ++j) {
        if (n == k && logits[j] <= values[n - 1]) continue;
        unsigned i = n < k ? n++ : n - 1;
        while (i && values[i - 1] < logits[j]) {
            values[i] = values[i - 1];
            ids[i] = ids[i - 1];
            --i;
        }
        values[i] = logits[j];
        ids[i] = token_of(j);
    }
    float total = 0;
    for (unsigned i = 0; i < n; ++i) total += weights[i] = expf((values[i] - values[0]) / s->temperature);
    float kept = 0;
    *keep = 0;
    while (*keep < n) {
        kept += weights[(*keep)++];
        if (kept >= s->top_p * total) break;
    }
    return kept;
}

// A draw from the kept ids without `skip` (mass: their weights without skip's).
static unsigned draw(struct sampler *s, const unsigned *ids, const float *weights, unsigned keep, float mass,
                     unsigned skip)
{
    float r = uniform(s) * mass;
    unsigned last = skip;
    for (unsigned i = 0; i < keep; ++i) {
        if (ids[i] == skip) continue;
        last = ids[i];
        if ((r -= weights[i]) <= 0) return ids[i];
    }
    return last;
}

// Greedy at temperature 0; otherwise a draw from the distribution.
static unsigned next_token(const float *logits, struct sampler *s)
{
    if (s->temperature <= 0) return best_token(logits);
    unsigned ids[SAMPLE_LIMIT], keep;
    float weights[SAMPLE_LIMIT], mass = distribution(logits, s, ids, weights, &keep);
    return draw(s, ids, weights, keep, mass, UINT_MAX);
}

// Speculative check of a drafted token against the model's logits at its position. The draft is a point mass, so
// it is kept with probability p(draft) and otherwise replaced by a draw from p without it: the output follows p
// exactly (greedy: kept when it is the argmax).
static unsigned check_draft(const float *logits, struct sampler *s, unsigned draft)
{
    if (s->temperature <= 0) return best_token(logits);
    unsigned ids[SAMPLE_LIMIT], keep;
    float weights[SAMPLE_LIMIT], mass = distribution(logits, s, ids, weights, &keep), own = 0;
    for (unsigned i = 0; i < keep; ++i)
        if (ids[i] == draft) own = weights[i];
    if (uniform(s) * mass < own) return draft;
    return draw(s, ids, weights, keep, mass - own, draft);
}

// Prompt lookup: the tokens that followed the latest earlier occurrence of the context's last n tokens, n = 4..2
// (*match = n).
static unsigned lookup_draft(const unsigned *context, unsigned length, unsigned *draft, unsigned most, unsigned *match)
{
    for (unsigned n = 4; n >= 2; --n) {
        if (length <= n) continue;
        const unsigned *tail = context + length - n;
        for (unsigned j = length - n; j-- > 0;)
            if (!memcmp(context + j, tail, n * sizeof(*context))) {
                unsigned k = 0;
                for (; k < most && j + n + k < length; ++k) draft[k] = context[j + n + k];
                *match = n;
                return k;
            }
    }
    return 0;
}

// Draft depth per step (ds4 and colibri's gate): per match length, a running estimate of the chance that draft i is
// kept given that drafts 1..i-1 were (prior 1/2, weight 1/16); the depth k maximizes the pass's expected tokens,
// 1 + a1 + a1 a2 + ... + a1..ak, over its cost verify_costs(position)[k] (a pass of k + 1 tokens over one decode
// token, measured by tune.c after 256 and after TUNE_VERIFY_LONG tokens, linear in between: at long context a pass
// adds attention for k + 1 tokens to one read of the weights, so the costs move with the position). Every pass also shows the token after the kept drafts, so the draft after the chosen depth is
// always observed and the depth can grow one draft at a time. The estimates live as long as the process (a serve
// session learns across requests). tools/replay.py runs the same rule on greedy answers.
#if defined(TUNE_VERIFY_COST) && defined(TUNE_VERIFY_LONG)
#define HOST_TUNED_PREFILL 1  // these results are emitted only after host measurement
#else
#define HOST_TUNED_PREFILL 0
#endif
#ifndef TUNE_VERIFY_COST
#define TUNE_VERIFY_COST 1.000, 1.104, 1.195, 1.381, 1.540, 1.802, 1.960, 2.187  // 0.5B, M4, load 8-10
#endif
#ifndef TUNE_VERIFY_COST_LONG  // unmeasured: the short costs at every position
#define TUNE_VERIFY_COST_LONG TUNE_VERIFY_COST
#define TUNE_VERIFY_LONG 4096
#endif
static const double verify_cost[2][DRAFT_MAX + 1] = {{TUNE_VERIFY_COST}, {TUNE_VERIFY_COST_LONG}};

// MoE: a pass of k + 1 tokens reads the union of their experts (at small budgets several times a token's misses), so
// the compiled costs are only the prior: once a pass of a size has run, its cost is the mean wall time of such passes
// over that of a one-token step (the first ones averaged, then weight 1/16). A depth whose reads cost more than its
// tokens gain is then no longer chosen.
static double pass_ms[DRAFT_MAX + 2];
static unsigned pass_seen[DRAFT_MAX + 2];
#if MODEL_DSPARK
static double mtp_step_ms;
#endif

static void learn_pass(unsigned tokens, double ms)
{
    const unsigned n = pass_seen[tokens] < 16 ? ++pass_seen[tokens] : 16;
    pass_ms[tokens] += (ms - pass_ms[tokens]) / n;
}

static void verify_costs(unsigned position, double cost[DRAFT_MAX + 1])
{
    const double f = position <= 256 ? 0 : position >= TUNE_VERIFY_LONG ? 1 : (position - 256.0) / (TUNE_VERIFY_LONG - 256);
    for (unsigned k = 0; k <= DRAFT_MAX; ++k) cost[k] = verify_cost[0][k] + f * (verify_cost[1][k] - verify_cost[0][k]);
#ifdef MODEL_EXPERTS
    for (unsigned k = 1; k <= DRAFT_MAX && pass_seen[1]; ++k)
        if (pass_seen[k + 1]) cost[k] = pass_ms[k + 1] / pass_ms[1];
#endif
}
#define HALVES {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}
static double keep_rate[5][DRAFT_MAX] = {HALVES, HALVES, HALVES, HALVES, HALVES};  // [match length][draft]
#undef HALVES

static unsigned choose_depth(unsigned match, unsigned available, unsigned position)
{
    unsigned best = 0;
    double value = 1, expected = 1, chain = 1, cost[DRAFT_MAX + 1];
    verify_costs(position, cost);
    for (unsigned k = 1; k <= available; ++k) {
        chain *= keep_rate[match][k - 1];
        expected += chain;
#if MODEL_DSPARK
        if (!match && pass_seen[1]) cost[k] += mtp_step_ms / pass_ms[1];  // DSpark has its own acceptance and proposal cost
#endif
        if (expected / cost[k] > value) best = k, value = expected / cost[k];
    }
    return best;
}

// The first `known` drafts have an outcome now, and the first `kept` of them were right.
static void learn_depth(unsigned match, unsigned known, unsigned kept)
{
    for (unsigned i = 0; i < known && i <= kept; ++i) keep_rate[match][i] += ((i < kept) - keep_rate[match][i]) / 16;
}

// auto by preference (MODEL_PREFER=eco|speed, default TUNE_PREFER: 0 eco, 1 speed): the fewest prompt tokens for a GPU
// pass (0: never) and for the SME path, per preference, as tune.c measured them. Without them, eco is the old rule:
// with SME never the GPU (~40% less energy), without SME the speed thresholds.
#ifndef TUNE_PREFER
#define TUNE_PREFER 0
#endif
#ifndef TUNE_SME_TOKENS_ECO
#define TUNE_SME_TOKENS_ECO TUNE_SME_TOKENS
#endif
#ifndef TUNE_GPU_TOKENS_ECO
#define TUNE_GPU_TOKENS_ECO (SME_PREFILL ? 0 : TUNE_GPU_TOKENS)
#endif
#ifndef TUNE_GPU_TOKENS_ECO_SERVE
#define TUNE_GPU_TOKENS_ECO_SERVE (SME_PREFILL ? 0 : TUNE_GPU_TOKENS_SERVE)
#endif

// Split prefill across SME and Metal: from TUNE_SPLIT_TOKENS prompt tokens (per preference and for serve, as for
// the GPU; 0: never) the GPU takes the first TUNE_SPLIT_SHARE of them, the CPU the rest, as tune.c measured them.
#ifndef TUNE_SPLIT_TOKENS
#define TUNE_SPLIT_TOKENS 0
#endif
#ifndef TUNE_SPLIT_TOKENS_SERVE
#define TUNE_SPLIT_TOKENS_SERVE 0
#endif
#ifndef TUNE_SPLIT_TOKENS_ECO
#define TUNE_SPLIT_TOKENS_ECO 0
#endif
#ifndef TUNE_SPLIT_TOKENS_ECO_SERVE
#define TUNE_SPLIT_TOKENS_ECO_SERVE 0
#endif
#ifndef TUNE_SPLIT_SHARE
#define TUNE_SPLIT_SHARE 0.6
#endif

#if GPU_PREFILL
#include "tech/adaptive_prefill.h"
// MODEL_PREFILL=auto (default) | cpu | neon | gpu | split, MODEL_DECODE=cpu (default) | gpu. auto: by preference (above).
// gpu_threshold: fewest prompt tokens for a GPU pass, 0: none. In auto without SME, 96 for one request (it pays the ~30 ms that
// map the weights for the GPU), 48 in serve mode (a pass costs ~30 ms up to 64 tokens: ~300 dispatches, 64-token
// matmul tiles); MODEL_GPU_TOKENS overrides it. GPU decode runs ~140 tok/s against ~230 on the CPU.
static unsigned gpu_threshold;
static bool gpu_decode;
// split_threshold: fewest prompt tokens for a split pass, 0: none (MODEL_PREFILL=split: up to 512, MODEL_SPLIT_TOKENS
// overrides it). gpu_share follows the two units' measured token rates pass by pass; MODEL_GPU_SHARE fixes it.
static unsigned split_threshold;
static double gpu_share = TUNE_SPLIT_SHARE;
static bool share_fixed;
static bool adaptive_prefill_enabled, adaptive_cpu_prefill;
static struct adaptive_prefill adaptive_state;

static bool gpu_bulk(unsigned count)
{
    return count > 1 && gpu_threshold && count >= gpu_threshold;
}

static bool adaptive_prefill_auto(const char *prefill_on, const char *decode_on, unsigned gpu, unsigned split)
{
    // Split would also need room for the CPU's concurrent scratch, while holding the Metal buffers.
    return HOST_TUNED_PREFILL && !strcmp(prefill_on, "auto") && !strcmp(decode_on, "cpu") && gpu && !split
        && !SETTING("GPU_TOKENS") && !SETTING("SPLIT_TOKENS") && !SETTING("GPU_SHARE") && !SETTING("GPU_TILE")
        && !SETTING("GPU_GROUPS") && !SETTING("GPU_SHORT") && !SETTING("GPU_SPLIT") && !SETTING("GPU_STAGING");
}

static bool open_gpu(const struct compiled_model *model, bool bounded_setup)
{
    static struct gpu_layer layers[MODEL_LAYERS];
    gpu_weights(layers);  // forward.h: the composition's weights as metal.m's layer table
    const struct gpu_model m = {weight_start, OPERAND_BYTES, MODEL_LAYERS, MODEL_WIDTH, MODEL_HIDDEN, MODEL_HEADS, MODEL_KV,
                                MODEL_ROTATION_BLOCK_WIDTH, MODEL_ROTATION_BLOCK_HIDDEN, rotation_width, rotation_hidden,
                                model->work->frequency, layers, TUNE_GPU_GROUPS, TUNE_GPU_SHORT, TUNE_GPU_SPLIT, TUNE_GPU_STAGING};
    size_t budget = memory.bounded ? memory_room() : SIZE_MAX;
    if (bounded_setup && memory.bounded) {
        const size_t room = memory_room(), first = kv_resident_bytes(model, kv_round_end(model, 1));
        const size_t extra = first > memory.kv ? first - memory.kv : 0;
        if (extra >= room) {
            fputs("adaptive prefill: memory budget cannot cover Metal setup and initial KV\n", stderr);
            return false;
        }
        budget = room - extra;
    }
    return gpu_open(&m, memory_charge, budget);
}

// Compact: the shadow of a GPU pass of T tokens from position, the earlier positions dequantized into it. Its stride
// is rounded as KV_POSITIONS is, so its layers start on pages for the GPU's wrap; the untouched tails take no RAM.
static size_t shadow_bytes(unsigned end)
{
    return (size_t)MODEL_LAYERS * 2 * page_bytes((size_t)end * MODEL_KV * sizeof(kv_t));
}

struct shadow_job { struct compiled_model *model; unsigned first, rows, closed; };

// Items: `rows` positions from `first` of layer 0, then of layer 1, ...
static void shadow_span(void *context, unsigned from_item, unsigned to_item)
{
    const struct shadow_job *job = context;
    for (unsigned i = from_item; i < to_item; ++i) {
        const unsigned layer = i / job->rows, n = job->first + i % job->rows;
        const struct kv_layer from = kv_layer(job->model->work->cache, job->model->context, KV_COMPACT, layer);
        const struct kv_layer to = kv_layer(shadow, shadow_context, KV_FP16, layer);
        float key[MODEL_KV], value[MODEL_KV];
        for (unsigned c = 0; c < MODEL_KV; ++c) {
            const unsigned h = c / MODEL_HEAD_WIDTH, j = c % MODEL_HEAD_WIDTH;
            const int8_t *block = compact_block(&from, n / KIVI_GROUP, h), *row = block + n % KIVI_GROUP * COMPACT_ROW;
            key[c] = n < job->closed ? row[j] * compact_key_scales(block)[j]
                                     : ((const kv_t *)from.keys)[(size_t)(n % (2 * KIVI_GROUP)) * MODEL_KV + c];
            value[c] = row[MODEL_HEAD_WIDTH + j] * compact_value_scales(block)[n % KIVI_GROUP];
        }
        rotate_kv(value, MODEL_KV_HEADS, true);
        for (unsigned c = 0; c < MODEL_KV; c += 4) {
            vst1_f16((kv_t *)to.keys + (size_t)n * MODEL_KV + c, vcvt_f16_f32(vld1q_f32(key + c)));
            vst1_f16((kv_t *)to.values + (size_t)n * MODEL_KV + c, vcvt_f16_f32(vld1q_f32(value + c)));
        }
    }
}

static void shadow_drop(void)
{
    check(!munmap(shadow, cache_bytes(shadow_context, KV_FP16)), "KV: could not release the GPU shadow");
    shadow = NULL;
}

// The pages of a kept shadow, volatile between passes and not during one. False: this mapping cannot (over 4 GB).
static bool shadow_purgeable(bool idle, bool *emptied)
{
    int state = idle ? VM_PURGABLE_VOLATILE : VM_PURGABLE_NONVOLATILE;
    if (vm_purgable_control(mach_task_self(), (vm_address_t)shadow, VM_PURGABLE_SET_STATE, &state) != KERN_SUCCESS) return false;
    if (emptied) *emptied = (state & VM_PURGABLE_STATE_MASK) == VM_PURGABLE_EMPTY;
    return true;
}

static void *shadow_open(struct compiled_model *model, unsigned position, unsigned T)
{
    bool emptied = false;
    // ponytail: past its 8,192-position stride the shadow is mapped and filled again, once per 8,192 positions.
    if (shadow && (position + T > shadow_context || shadow_of != model->work->cache || !shadow_purgeable(false, &emptied))) shadow_drop();
    if (!shadow || emptied) shadow_valid = 0;
    if (!shadow) {
        shadow_context = (position + T + 8191) / 8192 * 8192, shadow_of = model->work->cache;
        const size_t bytes = cache_bytes(shadow_context, KV_FP16);
        const int tag = VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1);
        shadow = memory.bounded ? MAP_FAILED : mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, tag | VM_FLAGS_PURGABLE, 0);
        if (shadow == MAP_FAILED) shadow = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, tag, 0);
        if (shadow == MAP_FAILED) { shadow = NULL; metal_refusal = "allocation"; return NULL; }
    }
    shadow_from = position, shadow_tokens = T;
    memory_charge(shadow_bytes(position + T));
    for (unsigned layer = 0; layer < MODEL_LAYERS; ++layer)
        check(compact_resumable(position, layer), "KV: a pass cannot start inside a group the ring no longer holds");
    const unsigned closed = position / KIVI_GROUP * KIVI_GROUP, first = shadow_valid < closed ? shadow_valid : closed;
    struct shadow_job job = {model, first, position - first, closed};
    if (job.rows) span_run(shadow_span, &job, MODEL_LAYERS * job.rows, 64);
    shadow_valid = closed;  // the open group's keys come from the ring, and the pass writes its rows as the GPU has them
    return shadow;
}

static void shadow_close(void)
{
    memory_uncharge(shadow_bytes(shadow_from + shadow_tokens));
    if (memory.bounded || metal_pressure() || !shadow_purgeable(true, NULL)) shadow_drop();
}

// The GPU's view of a pass ending at position end: each layer's FP16 keys and values (KIVI's FP16 part has FP16's
// layout), wrapped for the pages of end positions only (metal.h). The returned bytes are a page multiple and stay
// inside each region: the stride is a multiple of 8,192 positions.
static size_t gpu_spans(void *cache, unsigned context, unsigned format, unsigned end, void **keys, void **values)
{
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) {
        const struct kv_layer kv = kv_layer(cache, context, format, l);
        keys[l] = kv.keys, values[l] = kv.values;
        check(((uintptr_t)kv.keys | (uintptr_t)kv.values) % CACHE_PAGE == 0, "KV: a GPU region is not page aligned");
    }
    return ((size_t)end * MODEL_KV * sizeof(kv_t) + CACHE_PAGE - 1) & ~(size_t)(CACHE_PAGE - 1);
}

// Reserve only after both the temporary rows and KV growth fit. A failed
// mapping leaves the pass untouched, so the existing CPU path can take over.
static void *metal_temporary(const struct compiled_model *model, unsigned rows, unsigned position, unsigned end)
{
    const size_t page = vm_page_size, bytes = (size_t)rows * MODEL_WIDTH * sizeof(float);
    const size_t kv = kv_resident_bytes(model, kv_round_end(model, end));
    struct metal_workspace plan = {page, SIZE_MAX, memory.bounded ? memory_room() : SIZE_MAX, 0, metal_pressure()};
    size_t rounded;
    if (!metal_reserve(&plan, 1, bytes, &rounded)
        || !metal_reserve(&plan, 1, kv > memory.kv ? kv - memory.kv : 0, NULL)
        || (model->format == KV_COMPACT && !metal_reserve(&plan, 1, shadow_bytes(position + rows), NULL))) {
        metal_refusal = plan.pressure ? "pressure" : "budget";
        return NULL;
    }
    void *ptr = memory.bounded ? mmap(NULL, rounded, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
                                       VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1), 0) : malloc(bytes);
    if (!ptr || ptr == MAP_FAILED) { metal_refusal = "allocation"; return NULL; }
    memory_charge(rounded);
    return ptr;
}

// The decoder layers on the GPU for ids[0..T) from position: x gets the T hidden states before the output norm.
static float (*gpu_layers(struct compiled_model *model, const unsigned *ids, unsigned T, unsigned position))[MODEL_WIDTH]
{
    float (*x)[MODEL_WIDTH] = metal_temporary(model, T, position, position + T);
    if (!x) return NULL;
    for (unsigned t = 0; t < T; ++t) embed(ids[t], x[t]);
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) kivi_rewrite(l, position);  // codes again in the next block_step
    kv_grow(model, position + T);
    const bool compact = model->format == KV_COMPACT;
    void *cache = compact ? shadow_open(model, position, T) : model->work->cache, *keys[MODEL_LAYERS], *values[MODEL_LAYERS];
    if (!cache) { temporary_workspace_free(x, (size_t)T * sizeof(*x)); return NULL; }
    const size_t bytes = compact ? gpu_spans(cache, shadow_context, KV_FP16, position + T, keys, values)
                                 : gpu_spans(cache, model->context, model->format, position + T, keys, values);
    if (!gpu_forward(x[0], T, position, keys, values, bytes)) {
        if (compact) shadow_valid = 0, shadow_close();
        temporary_workspace_free(x, (size_t)T * sizeof(*x));
        return NULL;
    }
    for (unsigned l = 0; l < MODEL_LAYERS && compact; ++l) shadow_pack(model, l);
    if (compact) shadow_close();
    return x;
}

// The GPU's tokens of a split pass of count, 0: no split. Passes up to SPLIT_MOST tokens, one GPU pass (metal.m's
// CAPACITY). Longer prompts use a single backend.
#define SPLIT_MOST 512
static unsigned split_count(unsigned count)
{
    if (!split_threshold || count < split_threshold || count > SPLIT_MOST) return 0;
    const unsigned g = (unsigned)(gpu_share * count + 0.5);
    return g < count ? g : 0;
}

static size_t adaptive_gpu_scratch(const struct compiled_model *model, unsigned position, unsigned end)
{
    size_t peak = 0;
    while (position < end) {
        unsigned count = end - position;
        if (yarn_on && position < YARN_FROM && end > YARN_FROM) count = YARN_FROM - position;
        if (gpu_bulk(count)) {
            const size_t hidden = page_bytes((size_t)count * MODEL_WIDTH * sizeof(float));
            const size_t scratch = hidden + (model->format == KV_COMPACT ? shadow_bytes(position + count) : 0);
            if (scratch > peak) peak = scratch;
        }
        position += count;
    }
    return peak;
}

static struct adaptive_prefill_choice adaptive_request(const struct compiled_model *model, unsigned prompt, unsigned reused)
{
    size_t scratch = adaptive_gpu_scratch(model, reused, prompt);
    if (!scratch) return adaptive_choose(&adaptive_state, 0, 0, false, reused);
    if (reused && adaptive_state.cached_cpu) {
        // A return to the tuned route will discard this prefix. Reserve enough to prefill the whole prompt.
        const size_t cold = adaptive_gpu_scratch(model, 0, prompt);
        if (cold > scratch) scratch = cold;
    }
    const unsigned end = kv_round_end(model, prompt);
    const unsigned pressure = atomic_load_explicit(&memory.level, memory_order_relaxed);
    const bool constrained = (pressure & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))
                             || (memory.simulate_at && end >= memory.simulate_at);
    const size_t room = memory.bounded ? memory_room() + memory.kv : SIZE_MAX;
    const size_t kv = memory.bounded ? kv_resident_bytes(model, end) : 0;
    return adaptive_choose(&adaptive_state, scratch + kv, room, constrained, reused);
}

// One split pass: the GPU runs ids[0..g) through all layers while the CPU runs ids[g..count) in blocks, each CPU layer
// waiting for the GPU's keys and values of that layer (block_step). Only the last token's logits land in w->logits.
// Then the share moves a quarter of the way to the one that would have balanced the two units' token rates; the
// CPU's rate leaves out its waits, so a slow GPU moves tokens to the CPU and a busy CPU moves them to the GPU.
static bool split_layers(struct compiled_model *model, const unsigned *ids, unsigned count, unsigned g, unsigned position)
{
    float (*x)[MODEL_WIDTH] = metal_temporary(model, g, position, position + count);
    if (!x) return false;
    for (unsigned t = 0; t < g; ++t) embed(ids[t], x[t]);
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) kivi_rewrite(l, position);
    kv_grow(model, position + count);
    const bool compact = model->format == KV_COMPACT;
    void *cache = compact ? shadow_open(model, position, g) : model->work->cache;  // packed by block_step
    void *keys[MODEL_LAYERS], *values[MODEL_LAYERS];
    if (!cache) { temporary_workspace_free(x, (size_t)g * sizeof(*x)); return false; }
    const size_t bytes = compact ? gpu_spans(cache, shadow_context, KV_FP16, position + g, keys, values)
                                 : gpu_spans(cache, model->context, model->format, position + g, keys, values);
    const double start = milliseconds();
    if (!gpu_begin(x[0], g, position, keys, values, bytes)) {
        if (compact) shadow_close();
        temporary_workspace_free(x, (size_t)g * sizeof(*x));
        return false;
    }
    split_waiting = true, split_failed = false, split_wait_ms = 0;
    for (unsigned i = g; i < count && !split_failed;) {
        const unsigned T = count - i < BLOCK ? count - i : BLOCK;
        block_step(model, ids + i, T, position + i, i + T == count ? model->work->logits : NULL, false);
        i += T;
    }
    split_waiting = false;
    const double cpu = milliseconds() - start - split_wait_ms, gpu = gpu_end(x[0], g);
    temporary_workspace_free(x, (size_t)g * sizeof(*x));
    if (split_failed || !(gpu >= 0)) {
        // The CPU starts over at position: the open group's keys, whose ring rows later groups may have taken, are in the shadow.
        const unsigned g = position / KIVI_GROUP, open = position % KIVI_GROUP;
        for (unsigned l = 0; l < MODEL_LAYERS && compact && open; ++l) {
            const struct kv_layer from = kv_layer(shadow, shadow_context, KV_FP16, l);
            const struct kv_layer to = kv_layer(model->work->cache, model->context, KV_COMPACT, l);
            memcpy((kv_t *)to.keys + (size_t)(g % 2) * KIVI_GROUP * MODEL_KV,
                   (const kv_t *)from.keys + (size_t)g * KIVI_GROUP * MODEL_KV, (size_t)open * MODEL_KV * sizeof(kv_t));
            to.ring[g % 2] = g;
        }
        if (compact) shadow_valid = 0, shadow_close();
        return false;
    }
    if (compact) shadow_close();
    if (share_fixed || !(cpu > 0 && gpu > 0)) return true;
    const double gpu_rate = g / gpu, cpu_rate = (count - g) / cpu;
    gpu_share += (gpu_rate / (gpu_rate + cpu_rate) - gpu_share) / 4;
    gpu_share = gpu_share < 0.1 ? 0.1 : gpu_share > 0.95 ? 0.95 : gpu_share;  // both units keep a slice to be measured
    return true;
}
#endif

// Logits after ids[0..count) starting at position; only the last token's logits land in w->logits.
static void prefill(struct compiled_model *model, const unsigned *ids, unsigned count, unsigned position)
{
    const unsigned first = rope_pass(model, position, count);  // YaRN's crossing: two passes
    if (first < count) {
        prefill(model, ids, first, position);
        prefill(model, ids + first, count - first, position + first);
        return;
    }
#if GPU_PREFILL
    const unsigned split = count > 1 ? split_count(count) : 0;
    if (split) {
        if (split_layers(model, ids, count, split, position)) return;
    } else if (count == 1 ? gpu_decode : !adaptive_cpu_prefill && gpu_bulk(count)) {
        float (*x)[MODEL_WIDTH] = gpu_layers(model, ids, count, position);
        if (x) {
            readout_rows(x + count - 1, 1, model->work->logits);
            temporary_workspace_free(x, (size_t)count * sizeof(*x));
            return;
        }
    }
#endif
    static int wanted = -1;
    if (wanted < 0) {
        const char *profile_on = SETTING("PROFILE");
        wanted = profile_on && strcmp(profile_on, "score-attention");
        profile_detail = profile_on && !strcmp(profile_on, "detail");
        kernel_profile = profile_detail || (profile_on && !strcmp(profile_on, "kernels"));
        if (kernel_profile) atexit(profile_report);
    }
    const bool profile_token = count == 1 && wanted;
    const bool profile_kernels = count > 1 && kernel_profile;
    const uint64_t start = profile_token || profile_kernels ? mach_absolute_time() : 0;
    if (profile_token) {
        if (!profile_tokens && !kernel_profile) atexit(profile_report);
        profiling = true, profile_at = 0, profile_last = start;
    }
    profile_prefill = profile_kernels;
    phase_timed = profile_token || profile_kernels;
#if SME_PREFILL
    sme_profiling = wanted && use_sme && count > 1 && count >= sme_tokens;
    if (sme_profiling && !sme_passes) atexit(sme_report);
    const uint64_t pass_start = sme_stage(SME_STAGES, 0);
#endif
    for (unsigned i = 0; i < count;) {
        unsigned T = count - i < BLOCK ? count - i : BLOCK;
        block_step(model, ids + i, T, position + i, i + T == count ? model->work->logits : NULL, false);
        i += T;
    }
#if SME_PREFILL
    if (sme_profiling) sme_pass_ticks += sme_stage(SME_STAGES, 0) - pass_start, sme_passes += 1, sme_pass_tokens += count;
    sme_profiling = false;
#endif
    if (profile_token) {
        const uint64_t end = mach_absolute_time();
        profiling = false, profile_tokens += 1, profile_token_ticks += end - start, profile_end_serial += end - profile_last;
    }
    if (profile_kernels) kernel_prefill_ticks += mach_absolute_time() - start, kernel_prefill_tokens += count;
    profile_prefill = phase_timed = false;
}

struct score_normalizer { unsigned best; double log_mass; };

// Each worker owns a complete vocabulary row. The FP64 sum retains vocabulary order.
static void normalize_score_row(const float *logits, struct score_normalizer *out)
{
    out->best = best_token(logits);
    const double maximum = logits[row_of(out->best)];
    double mass = 0;
    for (unsigned j = 0; j < MODEL_READOUT; ++j) mass += exp((double)logits[j] - maximum);
    out->log_mass = log(mass);
}

static void score_normalizer_task(const struct phase *p, unsigned t)
{
    normalize_score_row(p->x + (size_t)t * MODEL_READOUT, p->normalizers + t);
}

static void score_total(double loss, unsigned tokens, unsigned hits, unsigned dropped)
{
    check(tokens && isfinite(loss), "empty or nonfinite score");
    printf("SCORE %.12f %u %u", loss / tokens, tokens, hits);
    if (MODEL_READOUT < MODEL_VOCAB) printf(" %u dropped", dropped);
    putchar('\n');
}

struct score_pass {
    float *block;
    const unsigned *next;
    FILE *top;
    unsigned top_count, hits, tokens, agree, dropped;
    double loss, kl;
};

static void score_logits(struct score_pass *s, const float *block, unsigned T)
{
    struct score_normalizer normalizers[BLOCK];
    if (T > 1 && (size_t)T * MODEL_READOUT >= 32768 && workers) {
        struct phase *phase = next_phase();
        phase->count = 0, phase->first[0] = T, phase->x = block;
        phase->task = score_normalizer_task, phase->normalizers = normalizers;
        run_pool(phase);
    } else {
        for (unsigned t = 0; t < T; ++t) normalize_score_row(block + (size_t)t * MODEL_READOUT, normalizers + t);
    }
    for (unsigned t = 0; t < T; ++t) {
        const unsigned id = *s->next++;
        const float *logits = block + (size_t)t * MODEL_READOUT;
        const unsigned best = normalizers[t].best, target = row_of(id);
        const double maximum = logits[row_of(best)], log_mass = normalizers[t].log_mass;
        // A token the readout dropped (pruned vocabulary) cannot be generated: scored as a uniform guess.
        if (target < MODEL_READOUT) s->loss += maximum + log_mass - logits[target];
        else s->loss += log(MODEL_VOCAB), ++s->dropped;
        s->hits += best == id;
        ++s->tokens;
        if (!s->top) continue;
        uint32_t top_ids[64];
        float top_logp[64];
        check(fread(top_ids, sizeof(*top_ids), s->top_count, s->top) == s->top_count
              && fread(top_logp, sizeof(*top_logp), s->top_count, s->top) == s->top_count, "MODEL_SCORE_TOP too short");
        double p_in = 0, q_in = 0;
        for (unsigned k = 0; k < s->top_count; ++k) {
            check(top_ids[k] < MODEL_VOCAB, "invalid token ID in MODEL_SCORE_TOP");
            if (k && top_ids[k] == top_ids[0] && top_logp[k] == -INFINITY) continue;  // short-vocabulary padding
            if (row_of(top_ids[k]) >= MODEL_READOUT) continue;  // dropped: its mass goes to the rest bin
            const double p = exp((double)top_logp[k]), log_q = logits[row_of(top_ids[k])] - maximum - log_mass;
            s->kl += p * (top_logp[k] - log_q), p_in += p, q_in += exp(log_q);
        }
        if (p_in < 1) s->kl += (1 - p_in) * log((1 - p_in) / fmax(1 - q_in, 1e-12));
        s->agree += best == top_ids[0];
    }
}

// The general readout already projects these chunks. Only its last chunk can be small enough for cached argmax.
_Static_assert(READOUT_CHUNK > TILE_TOKENS, "score readout must preserve the bulk readout's argmax path");
static void score_readout(float (*x)[MODEL_WIDTH], unsigned T, float cap, struct score_pass *s)
{
    for (unsigned first = 0; first < T; first += READOUT_CHUNK) {
        const unsigned n = T - first < READOUT_CHUNK ? T - first : READOUT_CHUNK;
        readout_capped(x + first, n, s->block, cap);
        score_logits(s, s->block, n);
    }
}

static void score_plan(struct compiled_model *model, unsigned *ids)
{
    // MODEL_SCORE_STEP=1: one token at a time through the decode path (MODEL_DECODE applies), as generation runs.
    const bool stepwise = SETTING("SCORE_STEP") != NULL;
#if MODEL_GPU_HYBRID
    hybrid_prefill = hybrid_available && !stepwise && !metal_pressure();
#endif
    // MODEL_SCORE_TOP=FILE: the reference's most likely tokens per position (their count, then per token the ids and
    // log-probabilities), from the compiler's gate. Each ROW line then adds the KL from the reference on those tokens
    // plus one bin for the rest, and how many argmaxes agree.
    struct score_pass s = {.top = SETTING("SCORE_TOP") ? fopen(SETTING("SCORE_TOP"), "rb") : NULL};
    uint32_t top_count = 0;
    check(!SETTING("SCORE_TOP") || (s.top && fread(&top_count, sizeof(top_count), 1, s.top) == 1 && top_count && top_count <= 64),
          "cannot read MODEL_SCORE_TOP");
    s.top_count = top_count;
    unsigned count;
    const char *group_size = getenv("MODELC_SCORE_GROUP_ROWS");
    const unsigned group = group_size ? number(group_size, UINT_MAX, "MODELC_SCORE_GROUP_ROWS") : 0;
    unsigned rows = 0;
    // Keep the full buffer available for same-binary parity and memory comparisons.
    bool streamed = MODEL_SCORE_READOUT && !GPU_PREFILL && !stepwise && !setting("SCORE_FULL_READOUT", 0, 1);
#ifdef MODEL_EXPERTS
    // A one-token tail may skip experts based on which slots the score workspace left resident.
    if (tier.skip > 0) streamed = false;
#endif
    const unsigned block_rows = streamed && BLOCK > READOUT_CHUNK ? READOUT_CHUNK : BLOCK;
    const size_t block_bytes = stepwise ? 0 : sizeof(float) * block_rows * MODEL_READOUT;
    s.block = stepwise ? model->work->logits : temporary_workspace(block_bytes);
    check(s.block, "score allocation failed");
    const char *profile = SETTING("PROFILE");
    const bool attention_profile = profile && !strcmp(profile, "score-attention");
    unsigned long long attention_rows = 0, scored_positions = 0, bulk_positions = 0, bulk_blocks = 0;
    unsigned max_context = 0;
    if (profile && !strcmp(profile, "score-workspace"))
        fprintf(stderr, "score: logits workspace %u rows (%zu bytes)\n", stepwise ? 1 : block_rows, block_bytes);
    while ((count = read_ids(ids))) {
        const double before = s.loss, kl_before = s.kl;
        const unsigned row_start = s.tokens, agree_before = s.agree;
        s.next = ids + 1;
        kv_rewind(model, 0);  // a new row: the last one's positions are dead
        rope_end = count - 1;
        if (attention_profile) {
            ++attention_rows;
            scored_positions += count - 1;
            if (count - 1 > max_context) max_context = count - 1;
        }
        float (*hidden)[MODEL_WIDTH] = NULL;
        unsigned hidden_rows = 0;  // GPU rows: all, or a split pass's first ones (run before the CPU's: same numbers)
#if GPU_PREFILL
        // Use CPU for a row past the YaRN boundary, since a single GPU pass would straddle it.
        const bool gpu_row = !stepwise && rope_pass(model, 0, count - 1) == count - 1;
        if (gpu_row && (hidden_rows = split_count(count - 1))) hidden = gpu_layers(model, ids, hidden_rows, 0);
        else if (gpu_row && gpu_threshold && count - 1 >= gpu_threshold)
            hidden = gpu_layers(model, ids, count - 1, 0), hidden_rows = count - 1;
        if (!hidden) hidden_rows = 0;
#endif
        for (unsigned i = 0, T; i + 1 < count; i += T) {
            T = stepwise ? 1 : count - 1 - i < BLOCK ? count - 1 - i : BLOCK;
            if (i < hidden_rows && i + T > hidden_rows) T = hidden_rows - i;
            if (!stepwise && i >= hidden_rows) T = rope_pass(model, i, T);
            if (attention_profile) {
                profile_score_attention = T > 1 && i >= hidden_rows;
                if (profile_score_attention) ++bulk_blocks, bulk_positions += T;
            }
#if MODEL_SCORE_READOUT
            if (streamed) {
                block_run(model, ids + i, T, i, NULL, true, &s);
                continue;
            }
#endif
            if (stepwise) prefill(model, ids + i, 1, i);
            else if (i < hidden_rows) readout_rows(hidden + i, T, s.block);
            else block_step(model, ids + i, T, i, s.block, true);
            score_logits(&s, s.block, T);
        }
        if (attention_profile) profile_score_attention = false;
        temporary_workspace_free(hidden, (size_t)hidden_rows * MODEL_WIDTH * sizeof(float));
        if (s.top) printf("ROW %.12f %u %.12f %u\n", s.loss - before, s.tokens - row_start, s.kl - kl_before, s.agree - agree_before);
        else printf("ROW %.12f %u\n", s.loss - before, s.tokens - row_start);  // per row, for the gate's paired error
        if (group && ++rows % group == 0) {
            score_total(s.loss, s.tokens, s.hits, s.dropped);
            s.loss = s.kl = 0, s.tokens = s.hits = s.agree = s.dropped = 0;
        }
    }
    if (s.top) fclose(s.top);
#if MODEL_GPU_HYBRID
    hybrid_prefill = false;
    if (hybrid_available) {
        const struct gpu_hybrid_metrics metal = gpu_hybrid_take_metrics();
        fprintf(stderr, "metal: hybrid score ran %u residual reads, %u message gates, %u BF16 projection batches,"
                        " %u convolutions, %u experts and %u positional/%u window attention batches in %u commands (%.3f ms device);"
                        " %u attention fallbacks\n", hybrid_residual_batches, hybrid_message_batches, hybrid_bf16_batches,
                hybrid_conv_batches, hybrid_expert_batches, hybrid_attention_full_batches, hybrid_attention_ring_batches,
                metal.commands, metal.device_ms, hybrid_attention_fallbacks);
    }
#endif
    if (!stepwise) temporary_workspace_free(s.block, block_bytes);
    if (group) check(rows && rows % group == 0, "incomplete score group");
    else score_total(s.loss, s.tokens, s.hits, s.dropped);
    if (attention_profile) {
        mach_timebase_info_data_t base;
        mach_timebase_info(&base);
        const double ms = (double)base.numer / base.denom / 1e6;
        fprintf(stderr, "profile: score-attention %llu rows, %llu scored positions, max context %u, "
                        "%llu CPU bulk blocks (%llu positions)\n"
                        "profile: score-attention worker-ms: prepare %.3f, task setup %.3f, QK %.3f, bias/mask %.3f, "
                        "softmax %.3f, PV %.3f; merge %.3f elapsed ms\n",
                attention_rows, scored_positions, max_context, bulk_blocks, bulk_positions,
                detail_ticks[DETAIL_ATTENTION_PREPARE] * ms, detail_ticks[DETAIL_ATTENTION_SETUP] * ms,
                detail_ticks[DETAIL_ATTENTION_QK] * ms, detail_ticks[DETAIL_ATTENTION_BIAS] * ms,
                detail_ticks[DETAIL_ATTENTION_SOFTMAX] * ms, detail_ticks[DETAIL_ATTENTION_PV] * ms,
                detail_ticks[DETAIL_ATTENTION_MERGE] * ms);
    }
}

#if MODEL_RESTART_MARGIN == UINT_MAX && !MODEL_QSA  // score variants require restarting from a stored prefix
// Multi-variant score, MODEL_SCORE_VARIANTS=V,V,...: each row is "COUNT TARGET ID ...",
// its last TARGET tokens the target span. One prefill of the prefix per row, in FP16 (dense, uncompressed); then per
// variant the target span is scored from that stored prefix: the prefix's keys and values copied into a cache of the
// variant's KV format (kvN, made from the FP16 rows as a pass stores them) and re-rotated to its RoPE (yarn0: plain
// past the crossing, yarn1: dynamic YaRN), then the span's passes run under the variant. A variant is settings joined
// by '+' ("kv5+yarn0"); "dense" is the prefix's own. Approximations: the prefix's hidden states are the dense ones
// (formats then differ only from the span on; a YaRN variant of a prefix past the crossing also keeps the hidden states
// the prefill computed). "selected" applies the opt-in FP16 page selector to the target span only.
// MODEL_SCORE_STEP=1 scores the span one token at a time, the decode path generation runs (the
// only one that reads KIVI's codes). Prints "ROW VARIANT NLL TOKENS HITS" per row and variant (hits == tokens: the greedy answer
// is the target), then "SCORE VARIANT NLL/TOKEN TOKENS HITS" per variant.
struct variant { char name[32]; unsigned format; bool yarn, selected; double loss; unsigned tokens, hits; };

static bool score_variant_selected(const char *name, bool stepwise)
{
    if (strcmp(name, "selected")) return false;
#ifdef MODEL_DENSE_PAGE_SELECTION
    check(stepwise && attention_pages.enabled, "MODEL_SCORE_VARIANTS=selected: requires MODEL_SCORE_STEP and an active FP16 page policy");
#else
    (void)stepwise;
    check(false, "MODEL_SCORE_VARIANTS=selected: requires the simple dense driver");
#endif
    return true;
}

// The FP16 positions [0, N) of base into the empty cache of v, stored as a pass stores them (kv_store).
static void kv_convert(const struct compiled_model *base, const struct compiled_model *v, unsigned N)
{
    static float keys[BLOCK][MODEL_KV], values[BLOCK][MODEL_KV];
    for (unsigned layer = 0; layer < MODEL_LAYERS; ++layer) {
        const struct kv_layer from = kv_layer(base->work->cache, base->context, KV_FP16, layer);
        const struct kv_layer to = kv_layer(v->work->cache, v->context, v->format, layer);
        for (unsigned n0 = 0; n0 < N; n0 += BLOCK) {
            const unsigned T = N - n0 < BLOCK ? N - n0 : BLOCK;
            for (unsigned t = 0; t < T; ++t) {
                const size_t at = (size_t)(n0 + t) * MODEL_KV;
                for (unsigned c = 0; c < MODEL_KV; c += 4) {
                    vst1q_f32(keys[t] + c, vcvt_f32_f16(vld1_f16((const kv_t *)from.keys + at + c)));
                    vst1q_f32(values[t] + c, vcvt_f32_f16(vld1_f16((const kv_t *)from.values + at + c)));
                }
                if (kv_side(v->format, 0) == KV_INT8) rotate_kv(keys[t], MODEL_KV_HEADS, false);  // as step_qkv
                if (kv_side(v->format, 1) == KV_INT8) rotate_kv(values[t], MODEL_KV_HEADS, false);
            }
            kv_store(&to, v->format, layer, n0, T, keys[0], values[0]);
        }
        kivi_done[layer] = 0;  // KIVI: codes from the FP16 keys in the span's first pass
    }
}

static void score_variants(struct compiled_model *model, unsigned *ids, const char *spec)
{
    check(model->format == KV_FP16, "score variants: the prefix is stored in FP16");
    const bool stepwise = SETTING("SCORE_STEP") != NULL;  // the span one token at a time: the decode path (KIVI's codes)
    struct variant variants[16];
    unsigned count = 0;
    for (const char *at = spec; *at && count < 16; ++count) {
        const size_t length = strcspn(at, ",");
        struct variant *v = variants + count;
        *v = (struct variant){.format = KV_FP16, .yarn = yarn_on};
        snprintf(v->name, sizeof(v->name), "%.*s", (int)length, at);
        v->selected = score_variant_selected(v->name, stepwise);
        for (char *setting = v->name; !v->selected && *setting;) {
            const size_t n = strcspn(setting, "+");
            if (!strncmp(setting, "kv", 2) && n == 3 && setting[2] >= '0' && setting[2] <= '5') v->format = setting[2] - '0';
            else if (!strncmp(setting, "yarn", 4) && n == 5 && (setting[4] == '0' || setting[4] == '1')) v->yarn = setting[4] == '1';
            else check(n == 5 && !strncmp(setting, "dense", 5),
                       "MODEL_SCORE_VARIANTS: dense, kv0..kv5, yarn0|yarn1 joined by '+', or selected");
            setting += n + (setting[n] == '+');
        }
        check(ACTIVE_KV_FORMATS >> v->format & 1, "MODEL_SCORE_VARIANTS: a KV format this model's attention does not keep");
#ifndef MODEL_YARN_ORIGINAL
        check(v->yarn == yarn_on, "MODEL_SCORE_VARIANTS: this model has no dynamic YaRN (no RoPE, or RoPE scaled otherwise)");
#endif
        at += length + (at[length] == ',');
    }
    check(count, "MODEL_SCORE_VARIANTS: no variant");
#ifdef MODEL_DENSE_PAGE_SELECTION
    attention_pages.enabled = false;  // the common prefix uses exact dense attention
#endif
    const size_t block_bytes = sizeof(float) * BLOCK * MODEL_READOUT;
    float *block = temporary_workspace(block_bytes);
    struct compiled_workspace *work = temporary_workspace(sizeof(*work));
    check(block && work, "score allocation failed");
    unsigned total, target;
    while (scanf("%u", &total) == 1) {
        check(scanf("%u", &target) == 1 && total <= MODEL_CONTEXT && target && target < total, "expected COUNT TARGET IDS");
        for (unsigned i = 0; i < total; ++i) check(scanf("%u", ids + i) == 1 && ids[i] < MODEL_VOCAB, "invalid token ID");
        const unsigned prefix = total - target - 1;  // positions stored once; the span's passes run from there
        kv_rewind(model, 0);
        rope_end = total - 1;
        if (prefix) prefill(model, ids, prefix, 0);
        const bool saved_yarn = yarn_on;
        const size_t saved_kv = memory.kv;
        const unsigned saved_scale = rope_scale, saved_valid = kv_valid, saved_released = kv_released;
        const float saved_gain = rope_gain;
        unsigned saved_done[MODEL_LAYERS], saved_ring[MODEL_LAYERS][2];
        memcpy(saved_done, kivi_done, sizeof(saved_done)), memcpy(saved_ring, compact_ring, sizeof(saved_ring));
        for (struct variant *v = variants; v < variants + count; ++v) {
            // The prefix's own cache only when nothing would change it: same format, and no pass can cross YaRN.
            const bool copy = v->format != model->format || total - 1 > YARN_FROM;
            struct compiled_model run = *model;
            if (copy) {
                memcpy(work, model->work, sizeof(*work));
                work->cache = kv_reserve(cache_bytes(model->context, v->format));
                run = (struct compiled_model){work, model->context, v->format};
                kv_valid = kv_released = 0;
                memory.kv = kv_resident_bytes(&run, 0);
                memory_charge(saved_kv);  // the original prefix is still live while scoring the copy
                memset(compact_ring, 0, sizeof(compact_ring));
                kv_grow(&run, prefix);
                kv_convert(model, &run, prefix);
            }
            yarn_on = v->yarn;
#ifdef MODEL_YARN_ORIGINAL
            if (copy && v->yarn != saved_yarn && prefix > MODEL_YARN_ORIGINAL) {
                unsigned k = 0;  // the scale rope_pass would take for the row
                while (v->yarn && k + 1 < MODEL_YARN_SCALES && total - 1 > model_yarn_scale[k] * MODEL_YARN_ORIGINAL) ++k;
                rope_rotate(&run, prefix, v->yarn ? k + 1 : 0);
            }
#endif
            const double loss_before = v->loss;
            const unsigned tokens_before = v->tokens, hits_before = v->hits;
#ifdef MODEL_DENSE_PAGE_SELECTION
            const size_t selected_before = attention_pages.applied;
            attention_pages.enabled = v->selected;
#endif
            for (unsigned i = prefix; i + 1 < total;) {
                unsigned T = stepwise ? 1 : total - 1 - i < BLOCK ? total - 1 - i : BLOCK;
                T = rope_pass(&run, i, T);
                block_step(&run, ids + i, T, i, block, true);
                for (unsigned t = 0; t < T; ++t, ++i) {
                    const float *logits = block + (size_t)t * MODEL_READOUT;
                    const unsigned best = best_token(logits), next = row_of(ids[i + 1]);
                    double maximum = logits[row_of(best)], mass = 0;
                    for (unsigned j = 0; j < MODEL_READOUT; ++j) mass += exp((double)logits[j] - maximum);
                    v->loss += next < MODEL_READOUT ? maximum + log(mass) - logits[next] : log(MODEL_VOCAB);
                    v->tokens += 1, v->hits += best == ids[i + 1];
                }
            }
            printf("ROW %s %.12f %u %u\n", v->name, v->loss - loss_before, v->tokens - tokens_before, v->hits - hits_before);
            fflush(stdout);
#ifdef MODEL_DENSE_PAGE_SELECTION
            if (v->selected) {
                fprintf(stderr, "score: page selection applied to %zu/%u target positions\n",
                        attention_pages.applied - selected_before, target);
                scratch_release(&attention_superpage_scratch);
                scratch_release(&attention_page_scratch);
                attention_pages.enabled = false;
            }
#endif
            if (copy) {
                check(!munmap(work->cache, cache_bytes(model->context, v->format)), "KV: could not release the score variant");
                memory_uncharge(saved_kv);
            } else if (memory.bounded && kv_valid > saved_valid)
                kv_advise(&run, saved_valid, kv_valid, MADV_FREE_REUSABLE);
            yarn_on = saved_yarn, kv_valid = saved_valid, kv_released = saved_released, memory.kv = saved_kv;
            memcpy(kivi_done, saved_done, sizeof(saved_done)), memcpy(compact_ring, saved_ring, sizeof(saved_ring));
            if (rope_scale != saved_scale || rope_gain != saved_gain) {
                rope_scale = saved_scale, rope_gain = saved_gain;
#if GPU_PREFILL
                if (gpu_opened) gpu_rope(model->work->frequency, rope_gain);
#endif
            }
        }
    }
    temporary_workspace_free(block, block_bytes);
    temporary_workspace_free(work, sizeof(*work));
    for (const struct variant *v = variants; v < variants + count; ++v) {
        check(v->tokens && isfinite(v->loss), "empty or nonfinite score");
        printf("SCORE %s %.12f %u %u\n", v->name, v->loss / v->tokens, v->tokens, v->hits);
    }
}
#endif

static bool end_token(unsigned id)
{
    for (size_t i = 0; i < sizeof(model_stop_ids) / sizeof(*model_stop_ids); ++i)
        if (id == model_stop_ids[i]) return true;
    return false;
}

static void trace_attention(struct compiled_model *model, unsigned *ids, unsigned layer)
{
    const unsigned count = read_ids(ids);
    check(count && count <= 256 && (size_t)count * (2 * MODEL_Q + 2 * MODEL_KV) <= 262144,
          "attention-trace: expected 1 to 256 tokens and at most 262144 values");
#ifdef MODEL_YARN_ORIGINAL
    check(!yarn_on || count <= MODEL_YARN_ORIGINAL, "attention-trace: dynamic YaRN would change cached keys");
#endif
    const unsigned capacity = count < ATTENTION_TILE ? ATTENTION_TILE : count;
    printf("{\"schema\":1,\"capacity\":%u,\"query_heads\":%u,\"kv_heads\":%u,\"width\":%u,\"page_tokens\":%u,"
           "\"window\":0,\"scale\":%.9g,\"layer\":%u,\"visit\":%u,\"backend\":\"neon\",\"kv_format\":\"fp16\"}\n",
           capacity, (unsigned)MODEL_HEADS, (unsigned)MODEL_KV_HEADS, (unsigned)MODEL_HEAD_WIDTH, (unsigned)ATTENTION_TILE,
           (double)MODEL_ATTENTION_SCALE, layer, layer);
    attention_trace = (typeof(attention_trace)){true, layer, 0};
    rope_end = count;
    for (unsigned i = 0; i < count; ++i) {
        rope_pass(model, i, 1);
        check(!rope_scale, "attention-trace: unexpected dynamic RoPE");
        block_step(model, ids + i, 1, i, NULL, false);
        check(attention_trace.written == i + 1, "attention-trace: layer must have exactly one attention visit per token");
    }
    attention_trace.active = false;
    check(fflush(stdout) == 0 && !ferror(stdout), "attention-trace: could not write JSONL");
}

static void trace_logits(struct compiled_model *model, unsigned *ids, unsigned prefix)
{
    unsigned count = read_ids(ids);
    check(prefix && prefix <= count, "invalid trace prefix");
    rope_end = count;
    for (unsigned i = 0; i < count; ++i) {
        bool output = i + 1 >= prefix;
        rope_pass(model, i, 1);
        block_step(model, ids + i, 1, i, output ? model->work->logits : NULL, false);
        static float all[MODEL_VOCAB];  // the whole vocabulary, dropped tokens at -inf
        for (unsigned id = 0; output && id < MODEL_VOCAB; ++id)
            all[id] = row_of(id) < MODEL_READOUT ? model->work->logits[row_of(id)] : -INFINITY;
        if (output)
            check(fwrite(all, sizeof(float), MODEL_VOCAB, stdout) == MODEL_VOCAB, "could not write logits");
    }
    check(fflush(stdout) == 0, "could not flush logits");
}

static void dump_prompt_logits(const float *logits, unsigned prompt)
{
    write_prompt_logits(logits, prompt, MODEL_READOUT);
}

// serve keeps the weights resident: the pool reads one byte of every page (parallel faults, so the first request
// does not take them one by one), then mlock wires them, so an idle server under memory pressure keeps its pages
// (MODEL_LOCK=0: no mlock). A refused mlock is reported and serve runs on.
// Keep a MoE model's expert prefix and slots resident the same way.
#define TOUCH_BYTES (4u << 20)
static const unsigned char *touch_start, *touch_end;
static void touch_weights(const struct phase *p, unsigned c)
{
    (void)p;
    const unsigned char *at = touch_start + (size_t)c * TOUCH_BYTES;
    const unsigned char *end = touch_end - at < TOUCH_BYTES ? touch_end : at + TOUCH_BYTES;
    unsigned sum = 0;
    for (; at < end; at += 16384) sum += *(const volatile unsigned char *)at;
    (void)sum;
}

// The bytes from begin that are now locked (all of them under MODEL_LOCK=0, which does not try).
static size_t keep_range(const unsigned char *begin, const unsigned char *end, const char *what)
{
    if (begin == end) return 0;
    touch_start = begin, touch_end = end;
    struct phase *p = next_phase();
    *p = (struct phase){.task = touch_weights, .first = {(unsigned)((end - begin + TOUCH_BYTES - 1) / TOUCH_BYTES)}};
    run_pool(p);
    if (SETTING("LOCK") && !strcmp(SETTING("LOCK"), "0")) return (size_t)(end - begin);
    // In chunks: one call past the system's wired limit locks nothing, and the compressor then takes the whole range.
    const uintptr_t page = 16384, chunk = 64 << 20;
    for (uintptr_t at = (uintptr_t)begin & ~(page - 1), stop = (uintptr_t)end; at < stop; at += chunk)
        if (mlock((const void *)at, stop - at < chunk ? stop - at : chunk)) {
            fprintf(stderr, "serve: could not lock %zu of %zu MiB of the %s in memory (%s); idle, they may be paged out\n",
                    (size_t)(stop - at) >> 20, (size_t)(end - begin) >> 20, what, strerror(errno));
            return at > (uintptr_t)begin ? at - (uintptr_t)begin : 0;
        }
    return (size_t)(end - begin);
}

#ifdef MODEL_EXPERTS
// The image's static workspaces hold a whole block pass and are charged whole. After a prompt, what no pass so far has
// touched is lent to the experts, until a longer block runs. rows: the tokens about to run; 0: the prompt is in.
static void workspace_loan(unsigned rows)
{
    static unsigned longest;
    static size_t lent;
    if (!memory.bounded) return;
    rows = rows < BLOCK ? rows : BLOCK;
    if (rows > longest) {
        longest = rows, memory.fixed += lent, lent = 0;
        memory_fit();
    }
    if (rows) return;
    memory.fixed += lent, lent = 0;
    unsigned long bytes = 0;
    uint8_t *data = getsegmentdata((const struct mach_header_64 *)_dyld_get_image_header(0), "__DATA", &bytes);
    const size_t margin = 4 << 20, pages = bytes / 16384;  // margin: what decoding touches first
    char *state = malloc(pages);
    size_t idle = 0;
    if (state && data && !mincore(data, pages * 16384, state))
        for (size_t i = 0; i < pages; ++i) idle += !(state[i] & (MINCORE_INCORE | MINCORE_PAGED_OUT));
    free(state);
    if (idle * 16384 > margin) memory.fixed -= lent = idle * 16384 - margin;
}

// The embedding table is read one row per token. Its pages stay clean, unlocked and backed by the file, so the budget
// charges LOOKUP_RESERVE of them and leaves the rest to the experts. A tied head reads every row: no table then.
// ponytail: a prompt with more distinct token pages than the reserve passes it until the next request (16 KiB each);
// charge the prompt's pages if that ever matters.
#define LOOKUP_RESERVE ((size_t)16 << 20)
static struct { unsigned char *base; size_t bytes; int fd; off_t offset; } lookup;

static void lookup_open(void)
{
    if (!memory.bounded || embedding.offset == head.offset) return;
    const uintptr_t page = 16384, begin = ((uintptr_t)weight_base(embedding) + page - 1) & ~(page - 1);
    const uintptr_t end = ((uintptr_t)weight_base(embedding) + matrix_bytes(embedding.bits, MODEL_VOCAB, MODEL_WIDTH)) & ~(page - 1);
    if (end < begin + 2 * LOOKUP_RESERVE) return;
    char path[PATH_MAX];
    uint32_t size = sizeof(path);
    unsigned long bytes;
    const struct mach_header_64 *image = (const struct mach_header_64 *)_dyld_get_image_header(0);
    const uint8_t *data = getsegmentdata(image, "__MODEL", &bytes);
    const struct segment_command_64 *segment = (const struct segment_command_64 *)(image + 1);
    for (unsigned i = 0; i < image->ncmds && (segment->cmd != LC_SEGMENT_64 || strcmp(segment->segname, "__MODEL")); ++i)
        segment = (const struct segment_command_64 *)((const char *)segment + segment->cmdsize);
    if (_NSGetExecutablePath(path, &size) || (lookup.fd = open(path, O_RDONLY | O_CLOEXEC)) < 0) return;
    lookup.base = (unsigned char *)begin, lookup.bytes = end - begin;
    lookup.offset = (off_t)segment->fileoff + (off_t)(begin - (uintptr_t)data);
    memory.fixed -= lookup.bytes - LOOKUP_RESERVE;
}

// Metal wires the whole weight segment while it runs: charge the table again.
static void lookup_close(void)
{
    if (!lookup.bytes) return;
    memory.fixed += lookup.bytes - LOOKUP_RESERVE;
    lookup.bytes = 0;
}

// Between requests: a fresh mapping of the same bytes, so that the rows of past tokens leave the process.
static void lookup_trim(void)
{
    if (lookup.bytes)
        check(mmap(lookup.base, lookup.bytes, PROT_READ, MAP_PRIVATE | MAP_FIXED, lookup.fd, lookup.offset) == lookup.base,
              "could not map the embedding table again");
}
#endif

#define LOCK_MARGIN ((size_t)256 << 20)
static void keep_weights(void)
{
#ifdef MODEL_EXPERTS
    const unsigned char *after = lookup.bytes ? lookup.base + lookup.bytes : weight_start;
    if (lookup.bytes) keep_range(weight_start, lookup.base, "weights");
    keep_range(after, weight_end, "weights");
    if (tier.prefix_bytes) keep_range(tier.prefix, tier.prefix + tier.prefix_bytes, "resident experts");
    if (tier.active) {
        // Near the system's wired limit the slots that do not lock end in the compressor, where using one costs more than
        // its SSD read while memory_pressure stays normal: drop them, and leave LOCK_MARGIN under the limit for what the
        // system wires later. When little locks, something else is wrong: keep all.
        const size_t locked = keep_range(tier.slots, tier.slots + slot_at(tier.active), "expert slots");
        if (locked < slot_at(tier.active) && locked > slot_at(tier.active) / 2 + LOCK_MARGIN) {
            const unsigned fit = expert_slots_fit(locked - LOCK_MARGIN, tier.active);
            tier.count = fit < MOE_K ? MOE_K : fit;
            fprintf(stderr, "serve: %u expert slots instead of %u: the rest of the budget is above what this Mac can lock\n", tier.count, tier.active);
            if (tier.count < tier.active) {
                const size_t from = slot_at(tier.count), to = slot_at(tier.active);
                for (unsigned s = tier.count; s < tier.active; ++s) evict_slot(s);
                if (from < locked) munlock(tier.slots + from, locked - from);
                release_pages(tier.slots + from, to - from);
                tier.active = tier.count;
            }
        }
    }
    tier.locked = !(SETTING("LOCK") && !strcmp(SETTING("LOCK"), "0"));
#else
    keep_range(weight_start, weight_end, "weights");
#endif
}

// serve: the tokens of the previous generate request whose keys and values are still in the cache.
static unsigned *history, cached;
static struct { unsigned prompt, limit, first; bool exact; } last_request;
static struct { unsigned prompt, count; } verify_prefix;

static void ensure_history(void)
{
    if (!history) {
        memory_charge(MODEL_CONTEXT * sizeof(*history));
        history = malloc(MODEL_CONTEXT * sizeof(*history));
    }
    check(history, "history allocation failed");
}

static bool verify_prefix_safe(const struct compiled_model *model, unsigned prompt, unsigned count)
{
    if (MODEL_FORWARD_ONLY) return false;
    // Keep only immutable positional rows. A KIVI group must already be complete, and changing YaRN can
    // rotate retained keys in place. Compact also has a two-group FP16 working ring.
    if (model->format == KV_COMPACT || (model->format == KV_KIVI && prompt % KIVI_GROUP)
        || (yarn_on && count > YARN_FROM) || restart_position(prompt, model->format, MODEL_PREFIX_RESTART_MARGIN) != prompt)
        return false;
#if GPU_PREFILL
    if (split_threshold && prompt >= split_threshold) return false;  // split share can adapt after a prefill
#endif
#ifdef MODEL_EXPERTS
    // Each depth has its own warmup. A mapped full file leaves no depth-dependent expert slots to carry over.
    if (tier.prefix_bytes != MODEL_EXPERT_FILE_BYTES || tier.active || tier.skip > 0 || SETTING("PRESSURE")
        || (memory.level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))) return false;
#endif
    return true;
}

// Exact repeat keeps the prompt's committed KV/convolution boundary and its original greedy decision. A suffix
// prefill can see different key precision (KIVI selects it by pass start), or run with a different batch shape.
static bool exact_prompt_replay(const char *drafts, const struct sampler *sampler)
{
    const char *prefill_on = SETTING("PREFILL");
    if (MODEL_PREFIX_RESTART_MARGIN == MODEL_RESTART_MARGIN || sampler->temperature > 0
        || !prefill_on || strcmp(prefill_on, "neon") || !drafts || strcmp(drafts, "0"))
        return false;
#ifdef MODEL_YARN_ORIGINAL
    if (yarn_on) return false;
#endif
#if GPU_PREFILL
    if (gpu_decode) return false;
#endif
#ifdef MODEL_EXPERTS
    if (tier.skip > 0) return false;
#endif
    return true;
}

// The medium KV trial is a complete first prefill block of the long one. Extend only while the prompt's committed
// state is intact and bypassing that block cannot skip a change in expert residency.
static bool exact_block_extension(const struct compiled_model *model, unsigned prefix, unsigned end)
{
    if (prefix % BLOCK || (model->format >= KV_KIVI && prefix % KIVI_GROUP)
        || restart_position(prefix, model->format, MODEL_RESTART_MARGIN) != prefix) return false;
#ifdef MODEL_EXPERTS
    if (tier.prefix_bytes != MODEL_EXPERT_FILE_BYTES || tier.active || SETTING("PRESSURE")
        || (memory.level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))) return false;
    if (memory.bounded) {
        end = (end + KIVI_GROUP - 1) / KIVI_GROUP * KIVI_GROUP;
        const size_t kv = kv_resident_bytes(model, end < model->context ? end : model->context);
        const size_t extra = kv > memory.kv ? kv - memory.kv : 0, room = memory_room();
        if (tier.prefix_bytes > room || extra > room - tier.prefix_bytes) return false;
    }
#else
    (void)end;
#endif
    return true;
}

// XNU's getrusage reports Mach pageins as ru_majflt, and its other faults as ru_minflt. These are process events,
// separate from resident/compressed memory and the expert service's explicit reads. Mach's counters saturate at INT32_MAX.
static void profile_vm(const char *phase, unsigned tokens, const struct rusage *from, const struct rusage *to)
{
    const long minor = to->ru_minflt - from->ru_minflt, pageins = to->ru_majflt - from->ru_majflt;
    printf(",\"%s_vm\":", phase);
    if (minor < 0 || pageins < 0 || to->ru_minflt + to->ru_majflt >= INT32_MAX || to->ru_majflt >= INT32_MAX) {
        fputs("null", stdout);
        return;
    }
    const long faults = minor + pageins;
    const double system_ms = 1000.0 * (to->ru_stime.tv_sec - from->ru_stime.tv_sec)
                             + 0.001 * (to->ru_stime.tv_usec - from->ru_stime.tv_usec);
    printf("{\"tokens\":%u,\"faults\":%ld,\"minor_faults\":%ld,\"pageins\":%ld,\"system_cpu_ms\":%.3f",
           tokens, faults, minor, pageins, system_ms);
    if (tokens)
        printf(",\"faults_per_token\":%.6f,\"pageins_per_token\":%.6f", (double)faults / tokens, (double)pageins / tokens);
    else
        fputs(",\"faults_per_token\":null,\"pageins_per_token\":null", stdout);
    putchar('}');
}

#include "tech/draft.c"
#if MODEL_DFLASH
#include "tech/dflash.c"
#include "tech/weight_residency.h"
#endif
#if defined(MODEL_RUN) && MODEL_DELTANET_STATES && MODEL_HYPER_STREAMS && !MODEL_RING_STATES && MODEL_CONV_FLOATS == 1
#define FORWARD_LOOKUP_AVAILABLE 1
#include "tech/forward_lookup.h"
#include "tech/turn_cache.h"
#else
#define FORWARD_LOOKUP_AVAILABLE 0
#endif

static void run_tokens(struct compiled_model *model, unsigned *ids, unsigned limit, bool bench, unsigned verify_step,
                       struct sampler *sampler)
{
    unsigned count = read_ids(ids);
    check(count && limit && (bench ? limit < count : limit <= MODEL_CONTEXT - count), "invalid context");
    const unsigned prompt = bench ? limit : count;
#ifdef MODEL_EXPERTS
    lookup_trim();
    expert_ready_first = setting("EXPERT_READY", 0, 2);
    expert_coalesce_ns = setting("EXPERT_COALESCE_US", 0, 32) * 1000;
    check(!expert_coalesce_ns || expert_ready_first == 2, "MODEL_EXPERT_COALESCE_US requires MODEL_EXPERT_READY=2");
    expert_joined = expert_ready_batches = 0;
    const char *route_path = getenv("MODEL_BENCH_ROUTES");
    if (route_path) bench_route_open(route_path, ids, count, prompt);
    const char *demand_path = SETTING("BENCH_DEMAND_TRACE");
    if (demand_path) demand_open(demand_path, ids, count, prompt);
#endif
    // A chat's next turn skips its shared prefix and prefills at least its final token. Identical requests with an
    // exact boundary can skip the whole prompt. bench never reuses or keeps prompt state.
    const char *drafts = !bench ? SETTING("DRAFT") : NULL;
    const char *mtp_dir = !bench && limit > 1 && (!drafts || strcmp(drafts, "0")) ? SETTING("MTP_DIR") : NULL;
    if (MODEL_FORWARD_ONLY) {
        check(!mtp_dir || !*mtp_dir, "MODEL_MTP_DIR: this model state cannot rewind speculative tokens");
    }
    const unsigned forward_wanted = MODEL_FORWARD_ONLY && drafts && strcmp(drafts, "0")
                                   ? number(drafts, DRAFT_MAX, "MODEL_DRAFT: 0..7") : 0;
    unsigned forward_depth = 0;
    bool head_drafts = false;
    const bool adapt_draft = forward_wanted && setting("DRAFT_ADAPT", 0, 1);
    const bool mix_lookup = forward_wanted && setting("DRAFT_LOOKUP", 0, 1);
    const bool use_df = !bench && setting("DFLASH", 0, 1);
#if FORWARD_LOOKUP_AVAILABLE
    struct forward_lookup_stats forward_stats = {0};
#ifdef MODEL_EXPERTS
    const unsigned residency = forward_wanted ? setting("DRAFT_RESIDENCY", 0, 3) : 0;
    struct draft_budget draft_budget = {0};
#if MODEL_DRAFT_COLD
    if (residency == 3) draft_budget.profile = draft_cold_profile;
#else
    check(residency != 3, "MODEL_DRAFT_RESIDENCY=3 requires --draft-routes with --residency calibration");
#endif
#if MODEL_DRAFT_ROUTES
    if (residency >= 2) draft_budget.fraction = draft_new_fraction;
#else
    check(residency < 2, "MODEL_DRAFT_RESIDENCY>=2 requires link-staged --draft-routes");
#endif
#endif
    const char *head_path = SETTING("MTP");
    const bool want_head = head_path && *head_path && strcmp(head_path, "0");
    draft_repair = setting("DRAFT_REPAIR", 0, 1);
    if (forward_wanted) forward_depth = forward_lookup_depth(model, sampler, forward_wanted);
    compact_head.greedy = !bench && !verify_step && !getenv("MODEL_DUMP_LOGITS") && sampler->temperature <= 0 && setting("HEAD_GREEDY", 0, 1);
    compact_head.ms = compact_head.calls = 0;
    check(!compact_head.greedy || compact_available(), "compact head requires a full-tile Q4 readout");
#if MODEL_DFLASH
    struct df_window window = {0};
    const unsigned automatic = use_df ? setting("DFLASH_AUTO", 0, 3) : 0;
    window.predictive = automatic >= 2;
    selector = (typeof(selector)){.scale = use_df ? setting("DFLASH_SELECTOR_PCT", 100, 200) : 100,
                                  .audit = use_df && setting("DFLASH_AUDIT", 0, 1)};
    df.fused = use_df && setting("DFLASH_FUSED", 0, 1);
    check(!df.fused || compact_available(),
          "compact head requires a full-tile Q4 readout");
    df.rows = use_df ? setting("DFLASH_ROWS", 0, MODEL_READOUT) : 0;
    df.clusters = use_df && setting("DFLASH_CLUSTERS", 0, 1);
    check(!df.rows || (df.fused && df.rows >= 16 && !(df.rows % 4)), "MODEL_DFLASH_ROWS requires fused readout and whole tiles >=16");
    check(!df.clusters || df.rows, "MODEL_DFLASH_CLUSTERS requires MODEL_DFLASH_ROWS");
#if !MODEL_HEAD_LAYOUT
    check(!df.rows, "MODEL_DFLASH_ROWS requires a profile with --vocabulary");
#endif
    policy = (struct df_policy){.confidence = use_df && setting("DFLASH_CONF", 0, 1),
                                .suffix = use_df && setting("DFLASH_SUFFIX", 0, 1),
                                .tree = use_df ? setting("DFLASH_TREE", 0, 2) : 0};
    const char *fixed = use_df ? getenv("MODEL_VERIFY_FIXED") : NULL;
    const bool adaptive_kernel = fixed && !strcmp(fixed, "auto");
    verify_batch = (struct verify_batch){
        .adaptive = adaptive_kernel, .meter_reads = automatic == 3,
        .specialize = adaptive_kernel ? 1 : use_df ? setting("VERIFY_FIXED", 0, 2) : 0,
        .share = use_df && setting("VERIFY_SHARE", 0, 1),
        .marginal = use_df ? setting("VERIFY_MARGINAL", 0, 2) : 0};
#ifndef MODEL_EXPERTS
    check(automatic != 3, "MODEL_DFLASH_AUTO=3 needs routed experts");
    check(!verify_batch.marginal, "MODEL_VERIFY_MARGINAL needs routed experts");
    check(!adaptive_kernel, "MODEL_VERIFY_FIXED=auto needs routed experts");
#else
    check(verify_batch.marginal != 2 || residency == 3, "MODEL_VERIFY_MARGINAL=2 needs MODEL_DRAFT_RESIDENCY=3");
#endif
#if !VERIFY_FORK
    check(policy.tree != 2, "MODEL_DFLASH_TREE=2 requires a QSA addendum with recurrent states");
#endif
    check(!automatic || !(adapt_draft
#ifdef MODEL_EXPERTS
                          || residency
#endif
                          || policy.confidence || verify_batch.marginal),
          "MODEL_DFLASH_AUTO cannot combine depth controllers");
    df.active = use_df;
    df.half = use_df && setting("DFLASH_KV16", 0, 1);
    df.prompt = prompt;
    df.pipeline = use_df && limit > 1 ? setting("DFLASH_PIPELINE", 0, 2) : 0;
    g32_specialize = use_df && setting("DFLASH_FAST", 0, 1);
    df.proposed = df.due = 0;
    df.early_rows = df.io_rows = df.io_calls = df.io_pending = 0;
    df.ms = df.early_ms = df.io_ms = df.inject_ms = df.ffn_ms = df.readout_ms = 0;
    check(!use_df || (forward_depth && !want_head), "MODEL_DFLASH requires greedy CPU forward drafts and no MODEL_MTP");
#endif
    // The head reads the streams every pass leaves: open it before the prompt's prefill.
    head_drafts = forward_depth && want_head && draft_open();
    if (head_drafts) {
        dr.steps = dr.proposed = dr.commit_rows = 0;
        dr.ms = 0;
        memset(dr.phase, 0, sizeof(dr.phase));
    }
#endif
#if !MODEL_DFLASH || !FORWARD_LOOKUP_AVAILABLE
    check(!use_df, "MODEL_DFLASH requires a drafter embedded by link-staged --dflash");
#endif
    bool using_mtp = false;
    if (mtp_dir && *mtp_dir) {
#if MODEL_DSPARK
        const unsigned initial = mtp_depth(count, limit - 1 < DRAFT_MAX ? limit - 1 : DRAFT_MAX);
        const bool eligible = initial && (drafts || ((limit > 2 || pass_seen[1]) && choose_depth(0, initial, count)));
        using_mtp = eligible && mtp_wanted(mtp_dir);
        if (!using_mtp && !drafts) mtp_close();
#else
        check(false, "MODEL_MTP_DIR: this binary has no compatible DSpark target configuration");
#endif
    }
    const char *reuse = SETTING("REUSE");
    const bool turn_mode = reuse && (!strcmp(reuse, "turn") || !strcmp(reuse, "aligned"));
    const bool may_reuse = !turn_mode && !MODEL_FORWARD_ONLY && !kv_spill_enabled && !bench && !using_mtp && (!reuse || strcmp(reuse, "0"));
    const bool exact_block = reuse && !strcmp(reuse, "exact-block");
    const bool exact_only = exact_block || (reuse && !strcmp(reuse, "exact"));
    const bool exact = may_reuse && exact_prompt_replay(drafts, sampler);
    unsigned reused = 0;
    if (may_reuse)
        reused = common_prompt(ids, count, history, cached);
    const unsigned previous = last_request.prompt;
    const bool extended = exact_block && exact && last_request.exact && last_request.limit == limit
                       && previous && previous < count && reused >= previous && exact_block_extension(model, previous, count + limit);
    if (extended) reused = previous;
    else if (exact_only || (reused == count && previous == count && MODEL_PREFIX_RESTART_MARGIN < MODEL_RESTART_MARGIN)) {
        if (!exact || reused != count || previous != count || !last_request.exact || last_request.limit != limit
            || restart_position(count, model->format, MODEL_RESTART_MARGIN) != count)
            reused = 0;
    } else {
        if (reused == count) --reused;
        reused = restart_position(reused, model->format, MODEL_PREFIX_RESTART_MARGIN);
    }
    if (verify_step && verify_prefix.prompt == prompt && verify_prefix.count == count
        && !memcmp(history, ids, (size_t)prompt * sizeof(*ids)) && verify_prefix_safe(model, prompt, count)) reused = prompt;
#if GPU_PREFILL
    struct adaptive_prefill_choice choice = {ADAPTIVE_SHAPE, false, reused};
    if (adaptive_prefill_enabled) {
        choice = adaptive_request(model, prompt, reused);
        reused = choice.reused;
    }
#endif
    double restore_ms = 0;
#if FORWARD_LOOKUP_AVAILABLE
    const char *cut = turn_mode && !strcmp(reuse, "aligned") ? getenv("MODEL_ALIGNED_PREFIX") : NULL;
    unsigned aligned_prefix = 0;
    if (cut && !strcmp(cut, "auto")) {
        // Prefer the existing split even when a longer tail completes another KV group.
        aligned_prefix = turn_cut(prompt, turn_prefix.position);
        if (!aligned_prefix || turn_prefix.closed != compact_closed(0, prompt))
            aligned_prefix = aligned_prompt_cut(prompt, KIVI_GROUP);
    } else if (cut) aligned_prefix = setting("ALIGNED_PREFIX", 0, BLOCK);
    const bool turn = turn_mode && kv_spill_enabled && memory.bounded && !bench && !verify_step &&
                      (use_df ? !strcmp(reuse, "aligned") : !forward_wanted) && !using_mtp && sampler->temperature <= 0 &&
                      (aligned_prefix || !getenv("MODEL_DUMP_LOGITS")) && !rope_scale && (!yarn_on || count + limit <= YARN_FROM);
    const bool aligned = turn && !strcmp(reuse, "aligned");
    const unsigned prefix = aligned ? turn_cut(prompt, aligned_prefix) : turn ? setting("TURN_PREFIX", 0, MODEL_CONTEXT) : 0;
    if (aligned && turn_prefix.position &&
        (prefix != turn_prefix.position || turn_prefix.closed != compact_closed(0, prompt))) turn_drop(&turn_prefix);
    const bool half_turn = turn && !aligned && setting("TURN_FP16", 0, 1);
    if (turn) {
        const double t = milliseconds();
        reused = turn_resume(model, ids, count, aligned, half_turn);
        restore_ms = milliseconds() - t;
    }
#if MODEL_DFLASH
    // Both models must resume at the same target position or start cold.
    if (use_df) reused = df_rewind(reused);
    else df_rewind(0);
    const unsigned df_reused = df.committed;
#endif
    if (!reused) turn_drop(&turn_cache);
    if (reused < turn_prefix.position) turn_drop(&turn_prefix);
#endif
    verify_prefix.prompt = 0;
    const bool replay = reused == prompt;
    kv_rewind(model, reused);
    cached = 0;
    unsigned steps = 0, drafted = 0;
    unsigned disk_lookup_depth = 0, disk_lookup_trials = 0, disk_lookup_rejections = 0, disk_lookup_crossings = 0;
#if MODEL_DSPARK
    unsigned mtp_proposed = 0;
    double mtp_proposal_ms = 0, mtp_verify_ms = 0;
    if (using_mtp) mtp_request_begin(mtp_dir, model->format, count + limit);
    const size_t mtp_weight_bytes = using_mtp ? mtp.weight_bytes : 0;
#endif
    rope_end = bench ? count : count + limit;
    const bool page_profile = SETTING("PROFILE") != NULL;
    struct rusage before_prefill, after_prefill;
    unsigned decode_tokens = count - prompt;
    if (page_profile) check(getrusage(RUSAGE_SELF, &before_prefill) == 0, "could not measure prefill start faults");
#ifdef MODEL_EXPERTS
    const uint64_t expert_begin = atomic_load_explicit(&tier.busy_ticks, memory_order_relaxed);
#endif
    double start = milliseconds();
#if MODEL_GPU_HYBRID
    hybrid_residual_batches = hybrid_message_batches = hybrid_bf16_batches = hybrid_conv_batches = 0;
    hybrid_expert_batches = hybrid_attention_full_batches = hybrid_attention_ring_batches = hybrid_attention_fallbacks = 0;
    gpu_batch.visits = 0;
    hybrid_prefill = hybrid_available && !metal_pressure();
#endif
#if GPU_PREFILL
    adaptive_cpu_prefill = choice.cpu;
#endif
    // Bound the sample to prefill, including early dense returns and excluding GPU decode.
    struct gpu_hybrid_metrics metal = {0};
#if GPU_PREFILL || MODEL_GPU_HYBRID
    metal_refusal = NULL;
#if MODEL_GPU_HYBRID
    if (hybrid_available && !hybrid_prefill) metal_refusal = "pressure";
#endif
    (void)gpu_hybrid_take_metrics();
#endif
#ifdef MODEL_EXPERTS
    if (!replay && prompt > reused) workspace_loan(prompt - reused);
#endif
#if FORWARD_LOOKUP_AVAILABLE
    // Keep block shapes identical to a cold prefill in aligned mode.
    const unsigned boundary = aligned && prompt > BLOCK ? (prompt - 1) / BLOCK * BLOCK : prompt;
    if (turn && boundary > reused) {
        if (boundary < prompt) {
            for (unsigned i = reused; i < boundary; i += BLOCK)
                block_step(model, ids+i, BLOCK, i, NULL, false);
        } else {
            unsigned start_at = reused;
            if (prefix && reused <= prefix && prefix < prompt && !turn_prefix.position) {
                // Only force the cold block's cutoff while computing its prefix. Every group
                // below it has already been fully supplied by this part of the prompt.
                prefix_closed = aligned ? compact_closed(0, prompt) : 0;
                if (prefix > reused) {
                    // turn_cut guarantees one block. The checkpoint stores state only, and the tail supplies logits.
                    if (aligned) block_step(model, ids + reused, prefix - reused, reused, NULL, false);
                    else prefill(model, ids + reused, prefix - reused, reused);
                }
                turn_prefix.closed = prefix_closed;
                prefix_closed = 0;
                if (!turn_transfer(model, &turn_prefix, prefix, false, half_turn)) turn_drop(&turn_prefix);
                start_at = prefix;
            }
            prefill(model, ids + start_at, prompt - start_at, start_at);
        }
        if (!turn_transfer(model, &turn_cache, boundary, false, half_turn)) turn_drop(&turn_cache);
        if (boundary < prompt) prefill(model, ids + boundary, prompt - boundary, boundary);
    } else
#endif
    if (!replay) prefill(model, ids + reused, prompt - reused, reused);
#ifdef MODEL_EXPERTS
    workspace_loan(0);
#endif
#if GPU_PREFILL || MODEL_GPU_HYBRID
    metal = gpu_hybrid_take_metrics();
    if (metal_refusal) metal.failure = metal_refusal;
#endif
#ifdef MODEL_EXPERTS
    if (bench_routes) {
        const uint32_t end_prefill[4] = {UINT32_MAX, 0, 0, 0};
        bench_route_write(end_prefill, sizeof(end_prefill));
    }
#endif
#if GPU_PREFILL
    adaptive_cpu_prefill = false;
#endif
#if MODEL_GPU_HYBRID
    hybrid_prefill = false;
#endif
    double prefill_ms = milliseconds() - start + restore_ms;
    if (!replay) dump_prompt_logits(model->work->logits, prompt);
#if MODEL_PLE_FORMAT
    const uint64_t ple_reads_before_decode = ple_table.stats.reads, ple_bytes_before_decode = ple_table.stats.bytes;
#endif
#if MODEL_DFLASH
    const bool watch = setting("WEIGHT_RESIDENCY", 0, 1);
    struct weight_sample samples[9] = {0};
    if (watch) {
        samples[0] = weight_region("target", weight_start, df_fc);
        samples[1] = weight_region("embedding", weight_base(embedding), matrix_bytes(embedding.bits, MODEL_VOCAB, MODEL_WIDTH));
        samples[2] = weight_region("head", weight_base(head), matrix_bytes(head.bits, MODEL_READOUT, MODEL_WIDTH));
        samples[3] = weight_region("projection", weight_start + df_fc, df_prev - df_fc);
        samples[4] = weight_region("selector", weight_start + df_prev, df_layers[0].in - df_prev);
        samples[5] = weight_region("layers", weight_start + df_layers[0].in, OPERAND_BYTES - df_layers[0].in);
#ifdef MODEL_EXPERTS
        samples[6] = weight_region("prefix", tier.prefix, tier.prefix_bytes);
        samples[7] = weight_region("slots", tier.slots, slot_at(tier.active));
#endif
        sample_weights(samples, true);
    }
#endif
    if (page_profile) check(getrusage(RUSAGE_SELF, &after_prefill) == 0, "could not measure prefill end faults");
#ifdef MODEL_EXPERTS
    const struct expert_stats prefill_experts = expert_stats;
    const uint64_t expert_prefilled = atomic_load_explicit(&tier.busy_ticks, memory_order_relaxed);
#endif
#ifdef MODEL_EXPERT_SCHEDULE_V1
    expert_scheduler.decode = expert_scheduler.enabled;
#endif
    start = milliseconds();
#ifdef MODEL_EXPERTS
    // DFlash's captured features are live across prefill and verification. Borrowing can release scratch pages.
    if (!use_df && (bench || limit > 1)) expert_borrow_begin();
    else expert_borrow.metrics = (typeof(expert_borrow.metrics)){0};
#endif
    const bool check_bench = bench && SETTING("BENCH_VERIFY_CHECK");
    uint64_t bench_checksum = 14695981039346656037ULL;
    if (bench) {
        // MODEL_BENCH_STEP=K: decode as speculative verification steps of K tokens, logits for each of them.
        const unsigned step = verify_step ? verify_step : SETTING("BENCH_STEP") ? number(SETTING("BENCH_STEP"), BLOCK, "MODEL_BENCH_STEP") : 1;
        const size_t bytes = step > 1 ? sizeof(float) * step * MODEL_READOUT : 0;
        float *rows = temporary_workspace(bytes);
        check(step == 1 || rows, "bench allocation failed");
#ifdef MODEL_EXPERTS
        workspace_loan(step);
#endif
        for (unsigned i = prompt, T; i < count; i += T, ++steps) {
#ifdef MODEL_EXPERTS
            if (demand_trace.file) demand_trace.decode = true, demand_trace.position = i;
#endif
            if ((T = step) == 1) {
#if MODEL_PLE_FORMAT
                ple_prefetch_begin(ids[i], i);
#endif
                prefill(model, ids + i, 1, i);
#if MODEL_PLE_FORMAT
                ple_prefetch_end();
#endif
            } else block_step(model, ids + i, T = rope_pass(model, i, count - i < step ? count - i : step), i, rows, true);
            if (check_bench) {
                const unsigned char *logits = (const unsigned char *)(step == 1 ? model->work->logits : rows);
                for (size_t b = 0; b < (size_t)T * MODEL_READOUT * sizeof(float); ++b)
                    bench_checksum = (bench_checksum ^ logits[b]) * 1099511628211ULL;
            }
        }
        temporary_workspace_free(rows, bytes);
    } else {
        // Speculative decoding with prompt lookup: when the last tokens occurred before, the tokens that followed are
        // verified in one pass of draft + 1 tokens (~1.4x a token at 4 drafts). Their number is chosen per step
        // (choose_depth); MODEL_DRAFT=N takes N whenever the lookup finds them, 0: off.
        unsigned most = MODEL_FORWARD_ONLY || (kv_spill_enabled && !drafts) ? 0 : !drafts ? DRAFT_MAX
                        : !strcmp(drafts, "0") ? 0 : number(drafts, DRAFT_MAX, "MODEL_DRAFT: 0..7");
        if (kv_spill_enabled && most) {
            const char *prefill_on = SETTING("PREFILL");
            if (!prefill_on || strcmp(prefill_on, "neon") || generated_q4 || sampler->temperature > 0) {
                fputs("MODEL_DRAFT: disk lookup on the rewinding driver requires greedy NEON and generic kernels\n", stderr);
                most = 0;
            } else if (most > DISK_REWIND_DRAFT_MAX) most = DISK_REWIND_DRAFT_MAX;
            disk_lookup_depth = most;
        }
#if GPU_PREFILL
        if (gpu_decode) most = 0;
#endif
        const size_t bytes = most ? sizeof(float) * (most + 1) * MODEL_READOUT : 0;
        float *rows = temporary_workspace(bytes);
        check(!most || rows, "draft allocation failed");
        const unsigned first = replay ? last_request.first : next_token(model->work->logits, sampler);
        unsigned produced = 0, draft[DRAFT_MAX], next = first;
        double depth_ms[DRAFT_MAX + 1] = {0};
        unsigned observations[DRAFT_MAX + 1] = {0};
        last_request = (typeof(last_request)){prompt, limit, first, exact && (!reused || replay || extended)};
        for (bool done = false; !done;) {
            const unsigned at = prompt + produced;  // next goes here
            ids[at] = next;
            const bool stop = end_token(next);
#if MODEL_PLE_FORMAT
            // PLE compositions are forward-only. Only the accepted token that will enter this pass can issue reads.
            if (produced + 1 < limit && !stop) ple_prefetch_begin(next, at);
#endif
            printf("TOKEN %u\n", next);
            fflush(stdout);
            if (stop || ++produced == limit) break;
            ++steps;
            unsigned match = 0;
            const unsigned depth = MODEL_FORWARD_ONLY ? forward_depth : most;
            unsigned room = depth < limit - produced ? depth : limit - produced;
            const double trial_start = adapt_draft ? milliseconds() : 0;
            if (adapt_draft && room) {
                unsigned best = 0;
                for (unsigned d = 0; d <= room; ++d) {
                    if (observations[d] < 2) { best = d; break; }
                    if (depth_ms[d] < depth_ms[best]) best = d;
                }
                // Refresh the baseline and occasionally probe another depth as expert residency changes.
                if (steps % 16 == 0) best = (steps / 16 - 1) % (room + 1);
                room = best;
            }
#if FORWARD_LOOKUP_AVAILABLE && defined(MODEL_EXPERTS)
            const uint64_t before_reads = expert_stats.bytes;
            if (residency) draft_cold_curve(&draft_budget, room);
            // Reprobe periodically so a change of topic can reopen a previously expensive depth.
            if (residency && room && steps % 16
#if MODEL_DFLASH
                && verify_batch.marginal != 2
#endif
            ) room = draft_budget_depth(&draft_budget, room);
#endif
#if MODEL_DFLASH
#ifdef MODEL_EXPERTS
            const double before_wait = expert_stats.wait_ms;
            if (verify_batch.adaptive)
                verify_batch.specialize = verify_kernel(&verify_batch, expert_effective_bytes(), MODEL_EXPERT_FILE_BYTES);
            if (verify_batch.marginal) {
                double prior[DRAFT_MAX+1];
                verify_costs(at, prior);
                room = verify_depth(&verify_batch, room, steps, prior,
                                    verify_batch.marginal == 2 ? draft_budget.estimate : NULL);
            }
#endif
            if (watch && steps % 8 == 0) sample_weights(samples, false);
            if (automatic && !df_try(&window, produced)) room = 0;
            if (automatic == 3) room = df_read_depth(&window, room, limit - produced);
            const double draft_start = verify_batch.marginal || automatic ? milliseconds() : 0;
            policy.source = DF_LOOKUP;
            // Learn a plain-step reference before deciding how much verification to buy.
            if (policy.confidence && (steps == 1 || steps % 16 == 15)) room = 0;
#endif
            unsigned available = 0;
#if MODEL_DSPARK
            if (using_mtp) available = mtp_capture_active() ? mtp_depth(at, room) : 0;
            else
#endif
            if (room) {
                if ((!use_df && !head_drafts) || mix_lookup) available = lookup_draft(ids, at + 1, draft, room, &match);
#if MODEL_DFLASH
                if (use_df && (!available || match < 4)) available = df_propose(ids, at, room, draft, steps % 8 == 2);
#endif
                if (head_drafts && (!available || match < 4)) {
                    available = draft_propose(ids, at, mix_lookup ? 1 : room, draft);
                    if (mix_lookup && available && room > 1) {
                        ids[at + 1] = draft[0];
                        unsigned more = lookup_draft(ids, at + 2, draft + 1, room - 1, &match);
                        if (match == 4) available += more;
                    }
                }
            }
            unsigned k = drafts ? available : choose_depth(match, available, at);
#if MODEL_DSPARK
            const bool mtp_declined = using_mtp && available && !drafts && !k && pass_seen[1] && mtp_step_ms > 0;
            if (using_mtp && !drafts && !pass_seen[1]) k = 0;  // measure a one-token step before timing its alternative
            if (mtp_declined) {
                mtp_request_end();
                mtp_close();
            } else if (using_mtp && !available && mtp_capture_active()) mtp_request_end();
#endif
            if (k) k = rope_pass(model, at, k + 1) - 1;  // a verification pass never straddles YaRN's crossing
#if MODEL_DSPARK
            double proposal_cost = 0;
            if (using_mtp && k) {
                const double started = milliseconds();
                mtp_propose(next, at, k, draft);
                proposal_cost = milliseconds() - started;
                mtp_proposal_ms += proposal_cost;
                mtp_proposed += k;
            }
#endif
#if FORWARD_LOOKUP_AVAILABLE
            if (forward_depth && k) {
                unsigned accepted;
                memcpy(ids + at + 1, draft, k * sizeof(*ids));
#if MODEL_DFLASH
                const double verify_begin = use_df ? milliseconds() : 0;
#endif
                if (forward_lookup_trial(model, ids + at, at, k, limit - produced, &accepted, &next, &forward_stats)) {
#ifdef MODEL_EXPERTS
                    if (residency) {
                        draft_measure(&draft_budget, k, expert_stats.bytes - before_reads);
                        draft_observe(&draft_budget, k, accepted);
                    }
#endif
#if MODEL_DFLASH
                    if (use_df) {
                        const bool sibling = accepted && ids[at+1] != draft[0];
                        const double elapsed = milliseconds()-verify_begin;
                        if (automatic) df_measure(&window, produced, true, accepted, milliseconds()-draft_start,
                                                  automatic == 3 ? verify_waste(&verify_batch, accepted) : 0);
                        if (!sibling) df_audit(k, accepted, draft, next);
                        df_learn(&policy, k, sibling ? 0 : accepted, elapsed);
                        if (sibling) {
                            policy.tree_kept += accepted-1;
                            memcpy(draft, ids+at+1, accepted*sizeof(*draft));
                        }
#ifdef MODEL_EXPERTS
                        if (verify_batch.adaptive)
                            verify_kernel_time(&verify_batch, elapsed, expert_stats.wait_ms-before_wait);
                        if (verify_batch.marginal) {
                            // Attribute any additional cold experts on the sibling to the fork decision.
                            for (unsigned j = k+1; j <= DRAFT_MAX; ++j) {
                                verify_batch.cold[k] += verify_batch.cold[j];
                                verify_batch.cold[j] = 0;
                            }
                            verify_observe(&verify_batch, k, accepted, elapsed, expert_stats.wait_ms-before_wait,
                                           verify_begin-draft_start);
                        }
#endif
                        if (policy.source == DF_NEURAL && policy.forked && !accepted && next == policy.alternative) {
                            policy.pending_at = at+1;
                            policy.pending_id = next;
                            ++policy.hits;
                        }
                    }
#endif
                    if (adapt_draft) {
                        const double cost = (milliseconds() - trial_start) / (1 + accepted);
                        depth_ms[room] += (cost - depth_ms[room]) / (observations[room] < 8 ? ++observations[room] : 8);
                    }
#if MODEL_PLE_FORMAT
                    ple_prefetch_end();
#endif
                    for (unsigned j = 0; j < accepted; ++j) {
                        printf("TOKEN %u\n", draft[j]);
                        ++drafted;
                        done = end_token(draft[j]) || ++produced == limit;
                    }
                    fflush(stdout);
                    continue;
                }
                k = 0;
            }
#endif
            const double pass_start = milliseconds();
            if (!k) {
#if MODEL_DFLASH && defined(MODEL_EXPERTS)
                verify_batch.active = verify_batch.marginal;
#endif
                prefill(model, &next, 1, at);
#if MODEL_DFLASH && defined(MODEL_EXPERTS)
                verify_batch.active = false;
                if (verify_batch.marginal)
                    verify_observe(&verify_batch, 0, 0, milliseconds()-pass_start,
                                   expert_stats.wait_ms-before_wait, 0);
#endif
#if FORWARD_LOOKUP_AVAILABLE && defined(MODEL_EXPERTS)
                if (residency) draft_measure(&draft_budget, 0, expert_stats.bytes - before_reads);
#endif
#if MODEL_PLE_FORMAT
                ple_prefetch_end();
#endif
#if MODEL_DFLASH
                if (automatic) df_measure(&window, produced, room != 0, 0, milliseconds()-draft_start, 0);
                if (use_df && policy.source == DF_LOOKUP) df_learn(&policy, 0, 0, milliseconds()-pass_start);
#endif
                learn_pass(1, milliseconds() - pass_start);
                if (adapt_draft)
                    depth_ms[room] += (milliseconds() - trial_start - depth_ms[room]) /
                                      (observations[room] < 8 ? ++observations[room] : 8);
                next = next_token(model->work->logits, sampler);
                if (!using_mtp && available && !drafts) learn_depth(match, 1, next == draft[0]);
                continue;
            }
            memcpy(ids + at + 1, draft, k * sizeof(*ids));
            if (disk_lookup_depth) {
                ++disk_lookup_trials;
                if (at % KIVI_GROUP + k + 1 > KIVI_GROUP) ++disk_lookup_crossings;
            }
#if MODEL_DSPARK
            if (using_mtp) mtp.trial = true;
#endif
            block_step(model, ids + at, k + 1, at, rows, true);  // rejected positions are rewritten later
            const double verify_ms = milliseconds() - pass_start;
            learn_pass(k + 1, verify_ms);
#if MODEL_DSPARK
            if (using_mtp) mtp_verify_ms += verify_ms;
#endif
            unsigned j = 0;
            for (; j < k && !done; ++j) {
                next = check_draft(rows + (size_t)j * MODEL_READOUT, sampler, draft[j]);
                if (next != draft[j]) break;
                printf("TOKEN %u\n", next);
                drafted += 1;
                done = end_token(next) || ++produced == limit;
            }
            if (disk_lookup_depth && j < k && !done) ++disk_lookup_rejections;
            fflush(stdout);
            if (j == k && !done) next = next_token(rows + (size_t)k * MODEL_READOUT, sampler);
#if MODEL_DSPARK
            if (using_mtp) {
                mtp.trial = false;
                const double started = milliseconds();
                mtp_commit(at, j + 1);
                if (j < k) {
                    const unsigned committed = at + j + 1;
                    check(restart_position(committed, model->format, MODEL_RESTART_MARGIN) == committed,
                          "DSpark: rejected tokens exceeded the target rollback margin");
                    kv_rewind(model, committed);
                }
                const double extra = proposal_cost + (milliseconds() - started);
                mtp_step_ms = mtp_step_ms > 0 ? mtp_step_ms + (extra - mtp_step_ms) / 16 : extra;
            }
#endif
            const unsigned observed = using_mtp ? k : available;
            if (!done && !drafts) learn_depth(match, j < observed ? j + 1 : observed, j + (j < observed && next == draft[j]));
        }
        temporary_workspace_free(rows, bytes);
#if MODEL_DSPARK
        if (using_mtp) mtp_request_end();
#endif
        // Every token but the last one emitted went through a pass (produced does not count an end token): their keys
        // and values stay for the next request.
        decode_tokens = produced - (produced == limit);  // emitted tokens after the prefill's first token
        ensure_history();
        cached = prompt + produced - (produced == limit);
        memcpy(history, ids, cached * sizeof(*ids));
    }
    double decode = milliseconds() - start;
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (expert_scheduler.enabled) expert_scheduler_reset();
    expert_scheduler.decode = false;
#endif
#ifdef MODEL_EXPERTS
    expert_borrow_end();
    if (bench_routes) {
        check(!fclose(bench_routes), "MODEL_BENCH_ROUTES: could not close trace");
        bench_routes = NULL;
    }
    if (demand_trace.file) demand_close();
    const uint64_t expert_decoded = atomic_load_explicit(&tier.busy_ticks, memory_order_relaxed);
#endif
    if (verify_step && verify_prefix_safe(model, prompt, count)) {
        ensure_history();
        if (reused != prompt) memcpy(history, ids, (size_t)prompt * sizeof(*ids));
        if (verify_prefix_safe(model, prompt, count)) verify_prefix = (typeof(verify_prefix)){prompt, count};
    }
    struct rusage u;
    check(getrusage(RUSAGE_SELF, &u) == 0, "could not measure memory");
    task_vm_info_data_t vm;
    mach_msg_type_number_t vm_n = TASK_VM_INFO_COUNT;
    check(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vm_n) == KERN_SUCCESS, "could not measure current memory");
    printf("METRICS {\"prompt_tokens\":%u,\"reused_tokens\":%u,\"decode_steps\":%u,\"accepted_drafts\":%u,\"prefill_ms\":%.6f,"
           "\"decode_ms\":%.6f,\"peak_rss_bytes\":%ld,\"footprint_bytes\":%zu,\"kv_capacity_bytes\":%zu,\"weights_bytes\":%zu",
           prompt, reused, steps, drafted, prefill_ms, decode, u.ru_maxrss, (size_t)vm.phys_footprint,
           kv_grown_bytes(model), (size_t)OPERAND_BYTES);
#ifdef MODEL_RUN
    printf(",\"block_row_pool_buffers\":%u,\"block_row_pool_bytes\":%zu", allocated_row_buffers,
           allocated_row_buffers * sizeof(row_t) * BLOCK);
#endif
#if FORWARD_LOOKUP_AVAILABLE
#if MODEL_DFLASH
    if (turn && use_df) printf(",\"dflash_reused_kv\":%u", df_reused);
#endif
    if (turn) printf(",\"turn_cache\":{\"position\":%u,\"bytes\":%zu,\"restore_ms\":%.6f,"
                     "\"prefix\":%u,\"prefix_bytes\":%zu,\"fp16\":%s}",
                     turn_cache.position, turn_cache.position ? turn_cache.file.record_bytes : 0, restore_ms,
                     turn_prefix.position, turn_prefix.position ? turn_prefix.file.record_bytes : 0, half_turn ? "true" : "false");
#endif
    if (verify_step) printf(",\"verify_reusable\":%s", verify_prefix.prompt ? "true" : "false");
#if MODEL_DFLASH
    if (watch) report_weights(samples);
    if (automatic) printf(",\"dflash_auto\":{\"plain\":%u,\"pauses\":%u,\"probes\":%u}", window.plain, window.pauses, window.probes);
    if (automatic == 3) printf(",\"dflash_reads\":{\"pauses\":%u,\"tail_cuts\":%u,\"cold_bytes\":%llu,\"rejected_bytes\":%llu}",
                               window.read_pauses, window.tail_cuts, verify_batch.cold_total, verify_batch.rejected);
    if (selector.audit) {
        printf(",\"dflash_audit\":{\"judged\":%u,\"raw\":%u,\"selected\":%u,\"top16\":%u,\"by_depth\":[",
               selector.judged, selector.raw, selector.selected, selector.covered);
        for (unsigned i = 0; i < DRAFT_MAX && selector.samples[i]; ++i) {
            printf("%s{\"n\":%u,\"hits_pct_0_50_100_150_200\":[", i ? "," : "", selector.samples[i]);
            for (unsigned j = 0; j < 5; ++j) printf("%s%u", j ? "," : "", selector.hits[i][j]);
            printf("]}");
        }
        printf("]}");
    }
#endif
#if FORWARD_LOOKUP_AVAILABLE
    if (compact_head.greedy) printf(",\"compact_head_ms\":%.6f,\"compact_head_calls\":%u", compact_head.ms, compact_head.calls);
#endif
    if (forward_wanted) {
#if MODEL_GPU_HYBRID
        if (hybrid_verifying) {
            const struct gpu_hybrid_metrics v = gpu_hybrid_take_metrics();
            printf(",\"verify_metal_commands\":%u,\"verify_metal_qk\":%u,\"verify_metal_expert\":%u,\"verify_metal_wait_ms\":%.6f",
                   v.commands, v.dispatch[M_QK], v.dispatch[M_EXPERT], v.wait_ms);
        }
#endif
        printf(",\"forward_lookup_depth\":%u", forward_depth);
#if FORWARD_LOOKUP_AVAILABLE
        printf(",\"forward_lookup_trials\":%u,\"forward_lookup_rejections\":%u,"
               "\"forward_lookup_replays\":%u,\"forward_lookup_declined\":%u,\"forward_lookup_kv_crossings\":%u",
               forward_stats.trials, forward_stats.rejected, forward_stats.replays, forward_stats.declined,
               forward_stats.compact_crossings);
        printf(",\"forward_lookup_repairs\":%u,\"forward_lookup_repair_ms\":%.6f", forward_stats.repairs, forward_stats.repair_ms);
#ifdef MODEL_EXPERTS
        if (residency)
            printf(",\"draft_budget_checks\":%u,\"draft_budget_limited\":%u,\"draft_anchor_est_bytes\":%.0f,\"draft_block_est_bytes\":%.0f,"
                   "\"draft_measured\":%u,\"draft_actual_bytes\":%.0f,\"draft_raw_bytes\":%.0f,"
                   "\"draft_abs_error_bytes\":%.0f,\"draft_raw_abs_error_bytes\":%.0f",
                   draft_budget.checks, draft_budget.limited, draft_budget.anchor, draft_budget.block,
                   draft_budget.measured, draft_budget.actual, draft_budget.unadjusted, draft_budget.absolute_error, draft_budget.raw_error);
#endif
#if MODEL_DFLASH

        if (use_df) {
            const struct verify_batch *v = &verify_batch;
            printf(",\"verify_batch\":{\"fixed\":[%u,%u,%u],\"routes\":%llu,\"unique\":%llu,\"direct\":%llu,"
                   "\"checks\":%u,\"limited\":%u,\"probes\":%u,\"parallel\":%u,\"alternate\":%u,\"cold_bytes\":[",
                   v->fixed[2], v->fixed[3], v->fixed[4], (unsigned long long)v->routes, (unsigned long long)v->unique,
                   (unsigned long long)v->direct, v->trials, v->limited, v->probes, policy.parallel, policy.alternate);
            for (unsigned d = 0; d <= DRAFT_MAX; ++d) printf("%s%.0f", d ? "," : "", v->bytes[d]);
            printf("],\"samples\":[");
            for (unsigned d = 0; d <= DRAFT_MAX; ++d) printf("%s%u", d ? "," : "", v->samples[d]);
            printf("]");
            if (v->adaptive) printf(",\"kernel_steps\":[%u,%u]", v->kernel_steps[0], v->kernel_steps[1]);
            printf("}");
        }
        if (use_df) printf(",\"dflash_policy\":{\"cuts\":%u,\"verified\":%u,\"extensions\":%u,\"suffix_tokens\":%u,"
                           "\"suffix_kept\":%u,\"branches\":%u,\"hits\":%u,\"reused\":%u,\"tree_kept\":%u}",
                           policy.cuts, policy.verified, policy.extensions, policy.extended,
                           policy.suffix_kept, policy.branches, policy.hits, policy.reused, policy.tree_kept);
        if (use_df) printf(",\"dflash_proposed\":%u,\"dflash_ms\":%.6f,\"dflash_kv_bytes\":%zu,"
                           "\"dflash_feature_bytes\":%zu,\"dflash_workspace_bytes\":%zu",
                           df.proposed, df.ms, df.cache.used, df.features.used + df.scales.used,
                           df.workspace.used + df.logits.used);
        if (use_df) printf(",\"dflash_timing\":{\"inject_ms\":%.6f,\"ffn_ms\":%.6f,\"readout_ms\":%.6f,"
                           "\"prefill_ms\":%.6f,\"prefill_rows\":%u,\"io_ms\":%.6f,\"io_rows\":%u,\"io_calls\":%u,\"io_pending\":%u}",
                           df.inject_ms, df.ffn_ms, df.readout_ms, df.early_ms, df.early_rows,
                           df.io_ms, df.io_rows, df.io_calls, df.io_pending);
#endif
        if (head_drafts)
            printf(",\"head_steps\":%lu,\"head_proposed\":%lu,\"head_ms\":%.6f,\"head_commit_rows\":%lu,\"head_phase_ms\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]",
                   dr.steps, dr.proposed, dr.ms, dr.commit_rows, dr.phase[0], dr.phase[1], dr.phase[2], dr.phase[3], dr.phase[4], dr.phase[5], dr.phase[6], dr.phase[7], dr.phase[8]);
#endif
    }
    if (kv_spill_enabled && !MODEL_FORWARD_ONLY && drafts)
        printf(",\"disk_lookup_depth\":%u,\"disk_lookup_trials\":%u,\"disk_lookup_rejections\":%u,\"disk_lookup_kv_crossings\":%u",
               disk_lookup_depth, disk_lookup_trials, disk_lookup_rejections, disk_lookup_crossings);
    if (check_bench) printf(",\"bench_checksum\":\"%016llx\"", (unsigned long long)bench_checksum);
    printf(",\"qsa\":%s", qsa_enabled ? "true" : "false");
#if MODEL_QSA
    printf(",\"qsa_index_bytes\":%zu", qsa_cache_bytes());
#endif
    if (kv_spill_enabled) {
        const struct kv_spill_stats stats = kv_spill_snapshot(&kv_spill), *m = &stats;
        printf(",\"kv_spill\":{\"hot_limit_bytes\":%zu,\"hot_bytes\":%zu,\"ring_bytes\":%zu,"
               "\"sliding_ring_bytes\":%zu,\"resident_bytes\":%zu,\"block_bytes\":%zu,\"file_open\":%s,"
               "\"read_ops\":%llu,\"read_bytes\":%llu,\"read_ms\":%.6f,"
               "\"write_ops\":%llu,\"write_bytes\":%llu,\"write_ms\":%.6f,"
               "\"hot_hits_after_spill\":%llu,\"misses\":%llu,\"evictions\":%llu,\"wait_ms\":%.6f}",
               kv_spill_hot_limit, kv_spill_hot_bytes(&kv_spill), page_bytes(COMPACT_RING), page_bytes(RING_BYTES),
               page_bytes(COMPACT_RING) + page_bytes(RING_BYTES) + kv_spill_memory_bytes(&kv_spill), KV_SPILL_COMPACT_BLOCK_BYTES,
               kv_spill.fd >= 0 ? "true" : "false", (unsigned long long)m->read_ops, (unsigned long long)m->read_bytes,
               m->read_ticks / 1e6, (unsigned long long)m->write_ops, (unsigned long long)m->write_bytes, m->write_ticks / 1e6,
               (unsigned long long)m->hot_hits, (unsigned long long)m->misses, (unsigned long long)m->evictions,
               m->wait_ticks / 1e6);
    }
#if GPU_PREFILL
    if (adaptive_prefill_enabled) {
        static const char *const reasons[] = {"tuned-shape", "tuned-backend", "memory-pressure", "memory-budget", "recovery"};
        printf(",\"adaptive_prefill\":\"%s\",\"adaptive_prefill_reason\":\"%s\"", choice.cpu ? "cpu" : "tuned",
               reasons[choice.reason]);
    }
#endif
#if MODEL_DSPARK
    if (using_mtp) printf(",\"mtp_proposed\":%u,\"mtp_proposal_ms\":%.6f,\"mtp_verify_ms\":%.6f,"
                          "\"mtp_context_ms\":%.6f,\"mtp_weight_bytes\":%zu",
                          mtp_proposed, mtp_proposal_ms, mtp_verify_ms, mtp.context_ms, mtp_weight_bytes);
#endif
    metal_report(stdout, metal_request, metal);
#if MODEL_GPU_HYBRID
    printf(",\"hybrid_residual_batches\":%u,\"hybrid_message_batches\":%u,\"hybrid_bf16_batches\":%u,\"hybrid_conv_batches\":%u"
           ",\"hybrid_expert_batches\":%u,\"hybrid_attention_full_batches\":%u,\"hybrid_attention_ring_batches\":%u,"
           "\"hybrid_attention_fallbacks\":%u,\"hybrid_metal_commands\":%u,\"hybrid_metal_ms\":%.6f",
           hybrid_residual_batches, hybrid_message_batches, hybrid_bf16_batches, hybrid_conv_batches, hybrid_expert_batches,
           hybrid_attention_full_batches, hybrid_attention_ring_batches, hybrid_attention_fallbacks, metal.commands, metal.device_ms);
    if (gpu_batch.visit) printf(",\"gpu_batch_visits\":%u", gpu_batch.visits);
#endif
    // Process memory accounting: resident (the mapped core and prefix included) plus
    // compressed. Assumption (XNU): a task's compressed ledger keeps counting its pages while their compressor segments
    // sit in swap, so compressed_bytes includes the swapped ones and memory_bytes is RSS + compressed + swapped.
    printf(",\"rss_bytes\":%llu,\"compressed_bytes\":%llu,\"memory_bytes\":%llu,\"memory_budget_bytes\":%zu,\"memory_pressure\":%u",
           (unsigned long long)vm.resident_size, (unsigned long long)vm.compressed,
           (unsigned long long)(vm.resident_size + vm.compressed), memory.total, (unsigned)memory.level);
#if MODEL_PLE_FORMAT
    printf(",\"ple_rows\":%llu,\"ple_reads\":%llu,\"ple_read_bytes\":%llu,\"ple_read_ms\":%.3f",
           (unsigned long long)ple_table.stats.rows, (unsigned long long)ple_table.stats.reads,
           (unsigned long long)ple_table.stats.bytes, ple_table.stats.ms);
    printf(",\"ple_decode_reads\":%llu,\"ple_decode_read_bytes\":%llu,"
           "\"ple_decode_wait_ms\":%.6f,\"ple_prefetch_memory_bytes\":%zu,\"ple_prefetch_issued\":%u,"
           "\"ple_prefetch_used\":%u,\"ple_prefetch_ready\":%u,\"ple_prefetch_failed\":%u,"
           "\"ple_prefetch_discarded\":%u,\"ple_prefetch_lead_ms\":%.6f",
           (unsigned long long)(ple_table.stats.reads - ple_reads_before_decode),
           (unsigned long long)(ple_table.stats.bytes - ple_bytes_before_decode),
           ple_prefetch.stats.wait_ms, page_bytes(ple_prefetch.bytes), ple_prefetch.stats.issued, ple_prefetch.stats.used,
           ple_prefetch.stats.ready, ple_prefetch.stats.failed, ple_prefetch.stats.discarded, ple_prefetch.stats.lead_ms);
    memset(&ple_prefetch.stats, 0, sizeof(ple_prefetch.stats));
    memset(&ple_table.stats, 0, sizeof(ple_table.stats));
#endif
    if (page_profile) {
        profile_vm("prefill", prompt - reused, &before_prefill, &after_prefill);
        profile_vm("decode", decode_tokens, &after_prefill, &u);
    }
#ifdef MODEL_EXPERTS
    if (route_path) fputs(",\"experimental_route_trace\":true", stdout);
    // Expert uses of the prefill (one per expert, layer and block) and of the decode (one per expert, layer and token).
    // rounds: batches of parallel reads (a decode layer with at least one miss is one).
    // Attribute each continuous busy interval to the phase in which its last read completes. An interval can span
    // phases or requests. Intervals that finish between requests are outside these counters.
    mach_timebase_info_data_t base;
    mach_timebase_info(&base);
    const double tick_ms = (double)base.numer / base.denom / 1e6;
    const uint64_t expert_ticks[] = {expert_prefilled - expert_begin, expert_decoded - expert_prefilled};
    if (expert_pairs) printf(",\"expert_joined\":%u", expert_joined);
    if (expert_ready_first) printf(",\"expert_ready_batches\":%u", expert_ready_batches);
    const struct expert_stats *a = &prefill_experts, *b = &expert_stats;
    const struct expert_stats d[2] = {*a, {b->hits - a->hits, b->slot_hits - a->slot_hits, b->misses - a->misses,
                                           b->rounds - a->rounds, b->bytes - a->bytes, b->prefetches - a->prefetches,
                                           b->prefetch_hits - a->prefetch_hits, b->skipped - a->skipped, b->wait_ms - a->wait_ms,
                                           b->multi_waits - a->multi_waits, b->bypasses - a->bypasses,
                                           b->groups - a->groups, b->windows - a->windows, b->merged - a->merged,
                                           b->coalesce_ns - a->coalesce_ns}};
    if (expert_ready_first)
        for (unsigned i = 0; i < 2; ++i)
            printf(",\"%s_expert_groups\":{\"groups\":%u,\"windows\":%u,\"merged\":%u,\"coalesce_ms\":%.6f}",
                   i ? "decode" : "prefill", d[i].groups, d[i].windows, d[i].merged, d[i].coalesce_ns / 1e6);
    if (expert_ready_first == 2)
        printf(",\"expert_wait_any\":{\"prefill\":%u,\"prefill_bypasses\":%u,\"decode\":%u,\"decode_bypasses\":%u}",
               d[0].multi_waits, d[0].bypasses, d[1].multi_waits, d[1].bypasses);
    printf(",\"expert_budget_bytes\":%zu,\"expert_prefix_bytes\":%zu,\"expert_slots\":%u,\"expert_slots_active\":%u,"
           "\"expert_slot_bytes\":%zu,\"expert_slot_classes\":%u,\"expert_calibration_hit\":%.4f", tier.budget, tier.prefix_bytes,
           tier.count, tier.active, slot_at(tier.count), tier.slot_off ? tier.classes : 1u, tier.calibration_hit);
    if (expert_borrow.capacity) {
        const typeof(expert_borrow.metrics) *m = &expert_borrow.metrics;
        const unsigned peak = m->peak_slots > tier.count ? m->peak_slots - tier.count : 0;
        printf(",\"expert_borrow\":{\"slot_ceiling\":%u,\"prefill_slots\":%u,\"decode_peak_slots\":%u,"
               "\"peak_loan_bytes\":%zu,\"released_scratch_bytes\":%zu,\"revoked_slots\":%llu,\"pressure_revoked_slots\":%llu,"
               "\"loan_slot_uses\":%llu,\"loan_slot_ready_hits\":%llu,\"end_revoke_ms\":%.3f}",
               expert_borrow.capacity, m->prefill_slots, m->peak_slots, slot_at(peak + tier.count) - slot_at(tier.count),
               m->scratch_bytes, (unsigned long long)m->revoked, (unsigned long long)m->pressure_revoked,
               (unsigned long long)m->uses, (unsigned long long)m->ready_hits, m->revoke_ms);
    }
#if SME_PREFILL
    if (sme_capped_epilogue) printf(",\"sme_capped_batches\":%llu", (unsigned long long)sme_capped_batches);
    sme_capped_batches = 0;
    printf(",\"sme_expert_batches\":%llu,\"sme_mixed_expert_batches\":%llu", (unsigned long long)sme_expert_batches,
           (unsigned long long)sme_mixed_expert_batches);
    sme_expert_batches = sme_mixed_expert_batches = 0;
#endif
    for (unsigned i = 0; i < 2; ++i)
        printf(",\"%s_experts\":{\"hits\":%llu,\"slot_hits\":%llu,\"misses\":%llu,\"rounds\":%llu,\"read_bytes\":%llu,"
               "\"prefetches\":%llu,\"prefetch_hits\":%llu,\"skipped\":%llu,\"read_ms\":%.3f,\"wait_ms\":%.3f}", i ? "decode" : "prefill",
               (unsigned long long)d[i].hits, (unsigned long long)d[i].slot_hits, (unsigned long long)d[i].misses,
               (unsigned long long)d[i].rounds, (unsigned long long)d[i].bytes, (unsigned long long)d[i].prefetches,
               (unsigned long long)d[i].prefetch_hits, (unsigned long long)d[i].skipped, expert_ticks[i] * tick_ms, d[i].wait_ms);
    if (forecast.rows) {
        printf(",\"history_expert_predictions\":%llu,\"history_expert_matches\":%llu",
               forecast.predictions, forecast.matches);
        forecast.predictions = forecast.matches = 0;
    }
    if (adaptive_experts.enabled) {
        const typeof(adaptive_experts.metrics) *m = &adaptive_experts.metrics;
        printf(",\"adaptive_expert_prefetch\":{\"normal\":%llu,\"reduced\":%llu,\"off\":%llu,"
               "\"pressure_or_recovery\":%llu,\"ready_used\":%llu,\"unused_evictions\":%llu,"
               "\"tuned\":%llu,\"unmeasured\":%llu,\"explicit_depth\":%s,\"last_depth\":%u,\"last_effective_bytes\":%zu,"
               "\"spec_considered\":%llu,\"spec_issued\":%llu,\"spec_denied_demand\":%llu,\"spec_denied_value\":%llu,"
               "\"spec_denied_protected\":%llu,\"spec_scored\":%llu,\"spec_used\":%llu,"
               "\"spec_contention\":%.3f,\"spec_displacement\":%.3f}",
               (unsigned long long)m->mode[EXPERT_PREFETCH_FULL], (unsigned long long)m->mode[EXPERT_PREFETCH_REDUCED],
               (unsigned long long)m->mode[EXPERT_PREFETCH_OFF], (unsigned long long)m->pressure,
               (unsigned long long)m->useful, (unsigned long long)m->waste, (unsigned long long)m->tuned,
               (unsigned long long)m->unmeasured, adaptive_experts.explicit_depth ? "true" : "false",
               adaptive_experts.depth, adaptive_experts.effective_bytes, (unsigned long long)m->spec_considered,
               (unsigned long long)m->spec_issued, (unsigned long long)m->spec_denied_demand,
               (unsigned long long)m->spec_denied_value, (unsigned long long)m->spec_denied_protected,
               (unsigned long long)m->spec_scored, (unsigned long long)m->spec_used, adaptive_experts.spec.contention,
               expert_speculation_displacement(&adaptive_experts.spec));
        memset(&adaptive_experts.metrics, 0, sizeof(adaptive_experts.metrics));
        adaptive_experts.depth = 0;
        adaptive_experts.effective_bytes = 0;
    }
#ifdef MODEL_EXPERT_SCHEDULE_V1
    if (expert_scheduler.enabled) {
        const typeof(expert_scheduler.metrics) *m = &expert_scheduler.metrics;
        printf(",\"expert_scheduler\":{\"visits\":%llu,\"considered\":%llu,\"started\":%llu,\"read_bytes\":%llu,"
               "\"cancelled_for_demand\":%llu,\"cancelled\":%llu,\"denied_busy\":%llu,\"denied_value\":%llu,\"retained\":%llu}",
               (unsigned long long)m->visits, (unsigned long long)m->considered, (unsigned long long)m->started,
               (unsigned long long)m->read_bytes, (unsigned long long)m->cancelled_for_demand, (unsigned long long)m->cancelled,
               (unsigned long long)m->denied_busy, (unsigned long long)m->denied_value, (unsigned long long)m->retained);
        memset(&expert_scheduler.metrics, 0, sizeof(expert_scheduler.metrics));
    }
#endif
    memset(&expert_stats, 0, sizeof(expert_stats));
#endif
#if FORWARD_LOOKUP_AVAILABLE
    compact_head.greedy = false;
#endif
    puts("}");
}

#ifndef MODEL_POSITIONAL_KV_STATES
// Old general schedules reserved one state even without global attention. Dense and indexed drivers have
// positional states by construction. A legacy general count above one supplies an unambiguous positive count.
#if !defined(MODEL_RUN) || MODEL_QSA || MODEL_KV_LAYERS > 1
#define MODEL_POSITIONAL_KV_STATES MODEL_KV_LAYERS
#else
#define MODEL_POSITIONAL_KV_STATES 0
#endif
#endif
#define KV_SPILL_AVAILABLE (MODEL_POSITIONAL_KV_STATES && (ACTIVE_KV_FORMATS & 0x20))
int main(int argc, char **argv)
{
    const char *workspace = SETTING("REUSE_WORKSPACE");
    if (workspace) {
        check(!strcmp(workspace, "0") || !strcmp(workspace, "1"), "MODEL_REUSE_WORKSPACE: expected 0 or 1");
        check(MODEL_HAS_WORKSPACE_PLAN, "runtime has no switchable block workspace plan");
        use_workspace_plan = *workspace == '1';
    }
    if (SETTING("BLOCK_PROGRAM")) {
        const char *value = SETTING("BLOCK_PROGRAM");
        check(!strcmp(value, "0") || !strcmp(value, "1"), "MODEL_BLOCK_PROGRAM: expected 0 or 1");
#if MODEL_HAS_BLOCK_PROGRAM
        use_block_program = *value == '1';
#else
        check(*value == '0', "runtime was lowered without MODELC_BLOCK_PROGRAM=1");
#endif
    }
    if (argc == 1 || (argc == 2 && !strcmp(argv[1], "--help"))) {
        puts("qwen score | generate MAX_TOKENS [TEMPERATURE TOP_K TOP_P SEED] | bench PREFILL_TOKENS"
             " | logits PREFIX_TOKENS | attention-trace LAYER | serve | info\n"
             "stdin: token count followed by token IDs. score accepts multiple sequences.\n"
             "MODEL_BENCH_ROUTES=FILE: capture expert choices in a dedicated NEON bench, up to 512 tokens.\n"
             "MODEL_BENCH_DEMAND_TRACE=FILE: capture expert and QSA demand in up to 16 NEON/FP16 decode steps.\n"
             "MODEL_BENCH_ROUTER_PROBE=1: capture early successor-router predictions in a demand trace on scheduled MoE packages.\n"
             "MODEL_ROUTE_DUMP=FILE: append each decode MoE application's experts, weights and FFN input (f16) for offline studies.\n"
             "MODEL_DUMP_LOGITS=FILE: append the logits at each prompt's last position after its prefill (u32 readout, u32 tokens, FP32 values).\n"
             "logits: raw FP32 vocabulary scores after the prefix and each supplied continuation token.\n"
             "serve: stays loaded (weights mapped once, also for the GPU) and answers requests until EOF, each\n"
             "\"generate MAX_TOKENS\" or \"bench PREFILL_TOKENS\" followed by its token count and IDs; every\n"
             "answer ends with its METRICS line. Greedy. A generate request reuses the keys and values of the previous one\n"
             "up to their longest common token prefix (a chat's earlier turns are not prefilled again); MODEL_REUSE=0: off.\n"
             "MODEL_REUSE=turn resumes disk5 chat state without drafts. aligned also supports embedded DFlash until its ring wraps. CPU serve.\n"
             "In turn mode MODEL_TURN_PREFIX=N saves a shared prefix and MODEL_TURN_FP16=1 rounds DeltaNet checkpoints. Both may change outputs.\n"
             "MODEL_ALIGNED_PREFIX=N or auto: second FP32 checkpoint for single-block NEON disk5 prompts with the same KV cutoff.\n"
             "MODEL_REUSE=exact only replays identical eligible greedy requests.\n"
             "serve faults the weights in with all threads at start and locks them in memory (MODEL_LOCK=0: no lock).\n"
             "MODEL_VERBOSE prints the prompt reuse limit for models with rings at serve startup.\n"
             "MoE: experts in BINARY.experts (MODEL_EXPERT_FILE); MODEL_BUDGET=BYTES|NK|NM|NG keeps that much of them in\n"
             "memory, in slots read from the SSD on a miss. MODEL_SLOTS=N keeps N slots and maps the most used experts in the rest.\n"
             "MODEL_MEMORY=N|NK|NM|NG (bare N: GiB) budgets total process memory: core, workspace, rings, KV and experts.\n"
             "MoE default: available memory less 1 GiB, unless MODEL_BUDGET is set alone. Expert caches shrink to make room.\n"
             "MODEL_EXPERT_BORROW=1: lend unused runtime budget to streamed expert slots during exact decode.\n"
             "Respects MODEL_SLOTS and MODEL_BUDGET. For serve, use MODEL_LOCK=0.\n"
             "METRICS reports memory_bytes (resident plus compressed, including swapped) and memory_budget_bytes.\n"
             "attention-trace: JSONL for one 1-based dense layer, up to 256 tokens from one input row.\n"
             "Requires MODEL_KV=0 MODEL_PREFILL=neon MODEL_DECODE=cpu, with fixed RoPE.\n"
             "MODEL_KV=0..5: the KV cache in FP16, int8 rows, e4m3 rows, int8 keys with FP16 values (1-3: no Metal path),\n"
             "KIVI (FP16 plus int8 keys per 128-position group, read by decode from MODEL_KIVI_FROM positions on), or compact\n"
             "(5: KIVI's int8 keys without the FP16 copy and int8 values, about half of FP16; Metal prefill runs on a\n"
             "transient FP16 copy of the pass's context, decode stays on the CPU).\n"
             "MODEL_QSA=1 enables sparse indexed attention on supported builds. Default 0 keeps full attention.\n"
             "MODEL_KV_SPILL=/directory enables the compact KV5 store for supported positional CPU attention.\n"
             "Hot pages and FP16 rings share a 1 GiB budget; the backing file opens on eviction.\n"
             "MODEL_KV_SPILL_RAM overrides the hot budget. MODEL_MEMORY still governs total runtime memory.\n"
             "Where it runs: MODEL_PREFILL=auto|cpu|neon|gpu. cpu: the SME matrix unit from MODEL_SME_TOKENS prompt\n"
             "tokens where present (M4), else NEON; neon: NEON only; gpu: Metal. auto: cpu with SME (~40% less energy than\n"
             "the GPU), otherwise GPU from a prompt length measured at compile time; MODEL_GPU_TOKENS sets a GPU threshold.\n"
             "MODEL_DELTANET_DIRECT_TOKENS=N uses the direct FP32 DeltaNet scan in blocks of at most N tokens.\n"
#if MODEL_QSA && MODEL_DELTANET_STATES
             "This indexed build uses the direct scan for all blocks by default.\n"
#else
             "Default 1 keeps the chunked scan for larger blocks. Tune the threshold for the deployed CPU and shape.\n"
#endif
             "MODEL_PREFILL=hybrid offloads residual reads, message gates and BF16 projections where available.\n"
             "MODEL_HYBRID_OPS selects residual reads (1), message projections (2), BF16 projections (4),\n"
             "convolutions (8), expert projections (16), and FP16 query-key dots (32). Default 0 keeps the CPU path.\n"
             "Entire message gates (64) and FP16 attention (128) use experimental Metal nonlinear arithmetic.\n"
             "In hybrid mode MODEL_METAL_BF16_TILED=1 tiles bit 4. MODEL_METAL_SHARED=1 submits the shared expert before routing.\n"
             "MODEL_METAL_HYPER=1 runs complete hyper reads. Both branches use tiled FP32 products independently of bit 4.\n"
             "Attention and convolution state, expert dispatch and decode stay on the CPU.\n"
             "MODEL_GPU_BATCH=1 (experimental, default 0): the routed experts of 1 to 8 rows, decode included, in one Metal command.\n"
             "MODEL_PREFER=eco|speed: auto's unit by prompt length, least energy or fastest, as measured at compile time.\n"
             "MODEL_ADAPTIVE_PLAN=1: for measured auto prefill, use CPU when Metal scratch will not fit or under memory pressure.\n"
             "Exact MoE decode adapts expert read-ahead to the available expert bytes, pressure and completed reads by default.\n"
             "An explicit MODEL_PREFETCH is a fixed depth (the ceiling with MODEL_ADAPTIVE_PLAN=1). MODEL_ADAPTIVE_PLAN=0: no filter.\n"
             "MODEL_EXPERT_SCHEDULER=1: deadline-based expert read-ahead during exact one-token decode on supported schedules.\n"
             "MODEL_DECODE=cpu|gpu (cpu: ~230 tok/s; gpu: ~140 tok/s, ~22% less energy).\n"
             "MODEL_REUSE_WORKSPACE=0 uses the row pool without planning when info's workspace_plan_available is true.\n"
             "Default 1 uses the generated workspace plan where supported. MODEL_SKIP disables the plan.\n"
             "MODEL_GENERATED_Q4=0 uses the generic Q4 kernel. Default 1 uses generated kernels where available.\n"
             "MODEL_ATTN_TOP_PAGES=N: experimental FP16 dense selection on MODEL_ATTN_PAGE_LAYER (1-based, default last).\n"
             "Only NEON/CPU one-token steps with MODEL_DRAFT=0. MODEL_ATTN_MIN_TOKENS (default 2048),\n"
             "MODEL_ATTN_RECENT_PAGES (default 1), MODEL_ATTN_TOP_PAGES=all uses full attention. Serve requires MODEL_REUSE=0.\n"
             "MODEL_ATTN_PREFETCH=1 hints reads of the selected layer's previous optional pages after the preceding FFN.\n"
             "MODEL_ATTN_HIERARCHY=1 tries 512-token superpages with the same shortlist and budget-aware flat fallback.\n"
             "MODEL_PLE_PREFETCH=1 overlaps the next PLE-table read during one-token decode (experimental, default 0).\n"
             "MODEL_THREADS=N: pool threads (default: all cores). MODEL_SME_UNITS=1: SME GEMM on the P cluster's unit only\n"
             "(default 2: also the E cluster's; panel path only). MODEL_SME_FUSED=0: SME through int8/int16 panels in memory\n"
             "(default: each pool unit converts and multiplies its own rows); MODEL_SME_CHAIN=0: down's input not from gate/up.\n"
             "MODEL_FP8_INPUTS=1: products of matrices whose checkpoint declares dynamic FP8 activations read their inputs\n"
             "rounded to E4M3 blocks of 32, as the reference does (default 0).\n"
             "MODEL_SME_OUTLIERS=1: experimental int16 promotion for outlier tiles of SME down projections running in int8.\n"
             "MODEL_SME_CAPPED=1: apply the softcapped expert activation in the fused SME worker epilogue.\n"
             "MODEL_SME_HYPER=0: hyper-connection products of SME_TOKENS tokens or more on NEON dot products, not FP32 outer\n"
             "products on SME (default 1 where there is SME; the sums come in another order, so other last bits).\n"
             "MODEL_SME_SHARED=0: the shared expert's BF16 products of SME_TOKENS tokens or more on NEON dot products, not FP32\n"
             "outer products on SME (default 1 where there is SME; the sums come in another order, so other last bits).\n"
             "MODEL_SME_DELTA4=0: DeltaNet's four-matrix input projection of SME_TOKENS tokens or more on NEON, not on the fused SME\n"
             "path in the precision of q/k/v (default 1 where there is SME; the sums come in another order, so other numbers).\n"
             "MODEL_SME_DECODE=0: decode scores of int8 keys by SDOT instead of SMOPA (same bits); MODEL_SME_INT8_FROM=N:\n"
             "SME prefill attention scores in int8 from N cached positions (default 8192; 0: always).\n"
             "Eco: taskpolicy -b qwen ... runs on the E cores, ~45 tok/s at ~1/6 of the energy.\n"
             "MODEL_DRAFT=0..7: speculative decoding on the CPU with drafts from the context (prompt lookup), as many per\n"
             "pass as the lookup finds up to this number; unset: chosen per step from their acceptance and the measured cost\n"
             "of a pass (info's verify); 0: off.\n"
             "On the rewinding driver: exact for greedy and sampling.\n"
             "With disk KV5, explicitly request a depth and use greedy NEON and generic kernels.\n"
             "Forward-only DeltaNet/hyper: off if unset. Explicit greedy lookup needs bounded memory, NEON/CPU,\n"
             "FP16 RAM KV or compact KV5 in RAM or on disk, affine NEON kernels, and direct DeltaNet.\n"
             "Use MODEL_DELTANET_DIRECT_TOKENS=N+1 for N drafts. Other arithmetic paths take ordinary steps.\n"
#if MODEL_COMPACT_HYPER
             "Compact hyper projections are always active. MODEL_HYPER_MIXED=0 requires a paired --hyper mixed link.\n"
#else
             "MODEL_HYPER_MIXED=1: enable the optional --hyper mixed projections (changes model numerics).\n"
#endif
             "MODEL_VERIFY_METAL=1: hybrid ops during forward verification only (neon prefill, default HYBRID_OPS=32).\n"
             "MODEL_EXPERT_RECENT=1 weights routes by token age and active slot capacity.\n"
             "MODEL_EXPERT_PAIR=1 pairs adjacent expert reads. MODEL_EXPERT_COST=1 weights slot demand by transfer cost.\n"
             "MODEL_EXPERT_READY=1: execute ready batches. 2: wait for any pending expert in the group.\n"
             "MODEL_EXPERT_COALESCE_US=0..32: with READY=2, poll briefly for peers of a single ready row.\n"
             "MODEL_DFLASH_PIPELINE=1: prepare prompt KV per block. 2: prepare confirmed rows during expert reads.\n"
             "MODEL_HEAD_GREEDY=1: reduce the Q4 target head in worker-local tiles during greedy generation.\n"
             "MODEL_DFLASH_FUSED=1: merge local top-16 candidates instead of materializing draft logits.\n"
             "MODEL_DFLASH_ROWS=N: dynamic shortlist of N rows. MODEL_DFLASH_CLUSTERS=1: include centroid-ranked groups.\n"
             "MODEL_DFLASH_AUTO=1: probe CPU cost. 2 forecasts acceptance against measured break-even.\n"
             "MODEL_DFLASH_AUTO=3: pause for rejected cold reads and cap drafts by remaining output.\n"
             "MODEL_DFLASH_AUDIT=1: count causal top-16 hits and reranking hits by depth at 0/50/100/150/200%. MODEL_DFLASH_SELECTOR_PCT=0..200 scales reranking.\n"
             "MODEL_WEIGHT_RESIDENCY=1: sample embedded draft and target mappings every eight steps.\n"
             "MODEL_DFLASH_CONF=1: confidence and measured cost. MODEL_DFLASH_SUFFIX=1: extend by four-gram lookup.\n"
             "MODEL_DFLASH_TREE=1: lazy alternate child. 2: pack both depth-two paths when eligible.\n"
             "MODEL_VERIFY_FIXED=1: specialize Q4 verification and attention. 2 adds short Q2/Q3/Q4 spans. auto uses expert memory and wait.\n"
             "MODEL_VERIFY_SHARE=1: use contiguous rows directly for routed experts.\n"
             "MODEL_VERIFY_MARGINAL=1: price measured cold routes. 2 uses live estimates with MODEL_DRAFT_RESIDENCY=3.\n"
             "MODEL_DFLASH_FAST=1: specialize ternary and batch-8 kernels and share gate/up input packing.\n"
             "MODEL_DFLASH_KV16=1: store the embedded drafter's confirmed K/V in FP16.\n"
             "MODEL_DFLASH=1: embedded block drafter with shared embedding and readout (greedy CPU, MODEL_DRAFT=1..7).\n"
             "For SME prompt prefill use MODEL_PREFILL=cpu MODEL_SME_DECODE=0 with MODEL_SME_TOKENS above the verification size.\n"
             "MODEL_DRAFT_RESIDENCY=1: estimate cold bytes from frequencies. 2 uses --draft-routes correlations. 3 adds residency calibration.\n"
             "Forward-only greedy trials: MODEL_DRAFT_REPAIR=1 repairs rejected state locally, MODEL_DRAFT_ADAPT=1\n"
             "measures cost per token up to MODEL_DRAFT, MODEL_DRAFT_LOOKUP=1 mixes 4-gram lookup with the head.\n"
             "MODEL_MTP_DIR=DIR uses DSpark on compatible builds (info's dspark). DIR contains config.json,\n"
             "mtp.safetensors, and the original BF16 model readout. Requires MODEL_KV=0. Requests start with a new\n"
             "draft context. MODEL_DRAFT=0 disables it. Without the sidecar, generation uses prompt lookup.\n"
             "MODEL_YARN=0: plain RoPE past the model's native context (default: dynamic YaRN from there, info's yarn_original).\n"
             "score with MODEL_SCORE_VARIANTS=dense,kv5,yarn0,...: rows \"COUNT TARGET IDS\"; the last TARGET tokens scored under\n"
             "each variant from one FP16 prefill of the rest (ROW/SCORE lines name the variant).\n"
             "The defaults were measured on the target at compile time (info prints them). QWEN_* names are still accepted.");
        return argc == 1;
    }
    check((uintptr_t)weight_end - (uintptr_t)weight_start == OPERAND_BYTES, "invalid embedded operand size");
#if MODEL_COMPACT_HYPER
    check(setting("HYPER_MIXED", 1, 1), "MODEL_HYPER_MIXED=0: compact hyper has no BF16 fallback");
#endif
    const char *qsa = SETTING("QSA");
    check(!qsa || !strcmp(qsa, "0") || !strcmp(qsa, "1"), "MODEL_QSA: expected 0 or 1");
    qsa_enabled = qsa && *qsa == '1';
    check(!qsa_enabled || MODEL_QSA, "MODEL_QSA: this executable has no sparse indexer");
    const char *q4 = SETTING("GENERATED_Q4");
    check(!q4 || !strcmp(q4, "0") || !strcmp(q4, "1"), "MODEL_GENERATED_Q4: expected 0 or 1");
    generated_q4 = USE_EMITTED_Q4 && (!q4 || q4[0] == '1');
    int i8mm = 0;
    size_t i8mm_size = sizeof(i8mm);
    check(!sysctlbyname("hw.optional.arm.FEAT_I8MM", &i8mm, &i8mm_size, NULL, 0) && i8mm,
          "this binary needs FEAT_I8MM (USDOT): Apple M2 or later");
    if (argc == 2 && !strcmp(argv[1], "info")) {
        const bool fast = SETTING("PREFER") ? !strcmp(SETTING("PREFER"), "speed") : TUNE_PREFER;
#if MODEL_HAS_BLOCK_PROGRAM
        fputs("{\"block_program_available\":true,", stdout);
#else
        fputs("{\"block_program_available\":false,", stdout);
#endif
        printf("\"workspace_plan_available\":%s,\"kv_spill_available\":%s,\"kv_spill_default_hot_bytes\":%zu,",
               MODEL_HAS_WORKSPACE_PLAN ? "true" : "false", KV_SPILL_AVAILABLE ? "true" : "false", KV_SPILL_DEFAULT_HOT);
#if KV_SPILL_AVAILABLE
        printf("\"kv_spill_format\":%u,\"compact_kv_fixed_bytes\":%zu,\"compact_kv_group_bytes\":%zu,\"compact_kv_group_tokens\":%u,",
               KV_COMPACT, COMPACT_RING, COMPACT_GROUP, (unsigned)KIVI_GROUP);
#endif
#if MODEL_DFLASH
        printf("\"dflash\":true,");
        if (FORWARD_LOOKUP_AVAILABLE && KV_SPILL_AVAILABLE) printf("\"disk5_dflash_replay\":true,");
#endif
#if MODEL_MIXED_HYPER
        printf("\"mixed_hyper\":true,");
#if MODEL_COMPACT_HYPER
        printf("\"compact_hyper\":true,");
#endif
#endif
        unsigned lookup_formats = 0;
#if FORWARD_LOOKUP_AVAILABLE
        if (compact_available()) {
            printf("\"compact_greedy_q4\":true,");
#if MODEL_DFLASH && MODEL_HEAD_LAYOUT
            if (MODEL_READOUT >= 16384) printf("\"draft_shortlist\":true,");
#endif
        }
        lookup_formats = forward_lookup_formats();
#endif
        if (FORWARD_LOOKUP_AVAILABLE && KV_SPILL_AVAILABLE)
            printf("\"disk5_turn_reuse\":true,\"disk5_aligned_replay\":true,\"disk5_auto_prefix\":true,");
        printf("\"forward_lookup_available\":%s,\"forward_lookup_kv_formats\":%u,\"forward_lookup_disk5_available\":%s,",
               lookup_formats ? "true" : "false", lookup_formats,
               KV_SPILL_AVAILABLE && (lookup_formats & (1u << KV_COMPACT)) ? "true" : "false");
        printf("\"legacy_lookup_disk5_available\":%s,",
               KV_SPILL_AVAILABLE && DISK_REWIND_DRAFT_MAX >= 2 ? "true" : "false");
        printf("\"ple_prefetch_available\":%s,", MODEL_PLE_FORMAT ? "true" : "false");
#ifdef MODEL_EXPERTS
        fputs("\"expert_borrow_available\":true,", stdout);
#else
        fputs("\"expert_borrow_available\":false,", stdout);
#endif
#if MODEL_PLE_FORMAT
        printf("\"ple_file_bytes\":%zu,\"ple_layers\":%u,\"ple_index_sha256\":\"%s\",",
               (size_t)MODEL_PLE_FILE_BYTES, (unsigned)MODEL_PLE_LAYERS, MODEL_PLE_INDEX_SHA256);
#if MODEL_PLE_FORMAT != 1
        printf("\"ple_bits\":%u,", ngram_packed_bits(MODEL_PLE_FORMAT));
#if MODEL_PLE_FORMAT == NGRAM_PLE_MIXED
        fputs("\"ple_mixed\":true,", stdout);
#endif
#endif
#endif
#ifdef MODEL_EXPERT_PROJECTION_V1
#ifdef MODEL_EXPERT_PROJECTION_V2
        fputs("\"expert_projection_version\":2,\"mixed_expert_backend\":\"neon_sme\",", stdout);
#else
        fputs("\"expert_projection_version\":1,\"mixed_expert_backend\":\"neon_sme\",", stdout);
#endif
#endif
        // The mask encoding matches search_cohort_hash in eval.c: LE32 version and vocabulary, then one byte per ID.
        const uint32_t mask_header[] = {1, MODEL_VOCAB};
        CC_SHA256_CTX mask_sha;
        CC_SHA256_Init(&mask_sha);
        CC_SHA256_Update(&mask_sha, mask_header, sizeof(mask_header));
        uint8_t mask[4096], mask_hash[CC_SHA256_DIGEST_LENGTH];
        for (size_t first = 0; first < MODEL_VOCAB; first += sizeof(mask)) {
            const size_t remaining = MODEL_VOCAB - first, count = remaining < sizeof(mask) ? remaining : sizeof(mask);
            for (size_t i = 0; i < count; ++i) mask[i] = row_of((unsigned)(first + i)) < MODEL_READOUT;
            CC_SHA256_Update(&mask_sha, mask, (CC_LONG)count);
        }
        CC_SHA256_Final(mask_hash, &mask_sha);
        fputs("\"readout_mask_sha256\":\"", stdout);
        for (size_t i = 0; i < sizeof(mask_hash); ++i) printf("%02x", mask_hash[i]);
        fputs("\",", stdout);
#if MODEL_METAL_PLAN_VERSION == 1
        printf("\"metal_plan_version\":1,\"metal_full_driver\":%s,\"metal_op_mask\":%u,",
               MODEL_METAL_HAS_FULL_DRIVER ? "true" : "false", MODEL_METAL_OP_MASK);
#endif
        printf("\"qsa_available\":%s,\"qsa\":%s,\"qsa_default\":false,",
               MODEL_QSA ? "true" : "false", qsa_enabled ? "true" : "false");
        fputs("\"stop_ids\":[", stdout);
        for (size_t j = 0; j < sizeof(model_stop_ids) / sizeof(*model_stop_ids); ++j)
            printf("%s%u", j ? "," : "", model_stop_ids[j]);
        printf("],\"weights_bytes\":%zu,\"vocab_size\":%u,\"readout_rows\":%u,\"layers\":%u,\"context_limit\":%u,\"sme\":%s,\"sme_tokens\":%u,\"sme_units\":%u,"
               "\"threads\":%u,\"gpu_tokens\":%u,\"gpu_tokens_serve\":%u,\"gpu\":%s,\"gpu_hybrid\":%s,"
               "\"gpu_hybrid_residual\":%s,\"gpu_hybrid_message\":%s,\"gpu_hybrid_conv\":%s,"
               "\"gpu_hybrid_expert\":%s,\"gpu_hybrid_attention\":%s,\"prefer\":\"%s\",\"sme_tokens_eco\":%u,"
               "\"gpu_tokens_eco\":%u,\"gpu_tokens_eco_serve\":%u,\"kv\":%u,\"verify\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],"
               "\"verify_long\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],\"verify_at\":%u,\"gpu_lacks\":\"%s\",\"kv_formats\":%u,"
               "\"expert_file_bytes\":%zu,\"expert_collections\":%u,\"generated_q4_available\":%s,\"generated_q4\":%s,"
               "\"dspark\":%s,\"expert_schedule_available\":%s,\"yarn_original\":%u}\n",
               (size_t)OPERAND_BYTES, (unsigned)MODEL_VOCAB, (unsigned)MODEL_READOUT, MODEL_LAYERS, MODEL_CONTEXT,
               SME_PREFILL ? "true" : "false", (unsigned)TUNE_SME_TOKENS, (unsigned)TUNE_SME_UNITS,
               (unsigned)TUNE_THREADS, (unsigned)TUNE_GPU_TOKENS, (unsigned)TUNE_GPU_TOKENS_SERVE,
               GPU_PREFILL && (KV_FORMAT == KV_FP16 || KV_FORMAT >= KV_KIVI) ? "true" : "false",
               MODEL_GPU_HYBRID ? "true" : "false", MODEL_GPU_HYBRID_RESIDUAL ? "true" : "false", MODEL_GPU_HYBRID_MESSAGE ? "true" : "false",
               MODEL_GPU_HYBRID_CONV ? "true" : "false", MODEL_GPU_HYBRID_EXPERT ? "true" : "false",
               MODEL_GPU_HYBRID_ATTENTION ? "true" : "false",
               fast ? "speed" : "eco", (unsigned)TUNE_SME_TOKENS_ECO,
               (unsigned)TUNE_GPU_TOKENS_ECO, (unsigned)TUNE_GPU_TOKENS_ECO_SERVE, (unsigned)KV_FORMAT, verify_cost[0][0], verify_cost[0][1],
               verify_cost[0][2], verify_cost[0][3], verify_cost[0][4], verify_cost[0][5], verify_cost[0][6], verify_cost[0][7],
               verify_cost[1][0], verify_cost[1][1], verify_cost[1][2], verify_cost[1][3], verify_cost[1][4], verify_cost[1][5],
               verify_cost[1][6], verify_cost[1][7], (unsigned)TUNE_VERIFY_LONG, MODEL_GPU_LACKS, (unsigned)ACTIVE_KV_FORMATS,
#ifdef MODEL_EXPERTS  // the MoE technology's record: the expert tiers serve these collections, their settings apply
               (size_t)MODEL_EXPERT_FILE_BYTES, (unsigned)MODEL_EXPERT_COLLECTIONS,
#else
               (size_t)0, 0u,
#endif
               USE_EMITTED_Q4 ? "true" : "false", generated_q4 ? "true" : "false", MODEL_DSPARK ? "true" : "false",
#ifdef MODEL_EXPERT_SCHEDULE_V1
               "true",
#else
               "false",
#endif
#ifdef MODEL_YARN_ORIGINAL
               (unsigned)MODEL_YARN_ORIGINAL);
#else
               0u);
#endif
        return 0;
    }
#if MODEL_DELTANET_STATES
    // QSA can turn small changes in the recurrent inputs into a different sparse mask.
    delta_direct_tokens = setting("DELTANET_DIRECT_TOKENS", MODEL_QSA ? BLOCK : 1, BLOCK);
    check(delta_direct_tokens, "MODEL_DELTANET_DIRECT_TOKENS: use at least one token");
#endif
    memory_open();
#ifdef MODEL_EXPERTS
    lookup_open();
#endif
    bool bench = !strcmp(argv[1], "bench");
    bool generate = !strcmp(argv[1], "generate");
    bool score = !strcmp(argv[1], "score");
    bool logits = !strcmp(argv[1], "logits");
    bool attn_trace = !strcmp(argv[1], "attention-trace");
    bool serve = !strcmp(argv[1], "serve");
    check(((score || serve) && argc == 2) || ((bench || generate || logits || attn_trace) && argc == 3) || (generate && argc == 7),
          "see qwen --help");
    const char *spill_path = SETTING("KV_SPILL"), *spill_ram = SETTING("KV_SPILL_RAM");
    check(!spill_ram || spill_path, "MODEL_KV_SPILL_RAM: requires MODEL_KV_SPILL");
    if (spill_path) {
        check(KV_SPILL_AVAILABLE && !attn_trace, "MODEL_KV_SPILL: requires a positional CPU attention state with compact KV");
        const char *prefill = SETTING("PREFILL"), *decode = SETTING("DECODE"), *kv = SETTING("KV");
        const char *reuse = SETTING("REUSE"), *skip = SETTING("SKIP");
        check(*spill_path && (!prefill || !strcmp(prefill, "auto") || !strcmp(prefill, "cpu") || !strcmp(prefill, "neon") ||
              (MODEL_GPU_HYBRID && !strcmp(prefill, "hybrid"))) &&
              (!decode || !strcmp(decode, "cpu")) && (!kv || !strcmp(kv, "5")), "MODEL_KV_SPILL: requires CPU and compact KV (MODEL_KV=5)");
        const bool turns = FORWARD_LOOKUP_AVAILABLE && serve && reuse &&
                           (!strcmp(reuse, "turn") || !strcmp(reuse, "aligned"));
        check((!reuse || !strcmp(reuse, "0") || turns) &&
              (!skip || !strcmp(skip, "0")) && !SETTING("MTP_DIR") && !SETTING("SCORE_VARIANTS") &&
              !SETTING("BENCH_DEMAND_TRACE"),
              "MODEL_KV_SPILL: unsupported reuse, skip, MTP, score variants or demand trace");
        kv_spill_hot_limit = spill_ram ? size_setting("MODEL_KV_SPILL_RAM", spill_ram, 1) : KV_SPILL_DEFAULT_HOT;
        kv_spill_enabled = true;
    }
    if (SETTING("BENCH_DEMAND_TRACE")) {
#ifdef MODEL_EXPERTS
        const char *prefill = SETTING("PREFILL"), *decode = SETTING("DECODE"), *step = SETTING("BENCH_STEP"), *kv = SETTING("KV");
        check(bench && prefill && !strcmp(prefill, "neon") && decode && !strcmp(decode, "cpu") && kv && !strcmp(kv, "0") &&
              (!step || !strcmp(step, "1")) && !getenv("MODEL_BENCH_ROUTES"),
              "MODEL_BENCH_DEMAND_TRACE: requires direct bench with NEON, CPU, FP16 KV and one-token decode");
#else
        check(false, "MODEL_BENCH_DEMAND_TRACE: requires a compiled MoE model");
#endif
    }
    if (getenv("MODEL_BENCH_ROUTES")) {
#ifdef MODEL_EXPERTS
        const char *prefill = SETTING("PREFILL"), *decode = SETTING("DECODE"), *step = SETTING("BENCH_STEP");
        check(bench && prefill && !strcmp(prefill, "neon") && decode && !strcmp(decode, "cpu") &&
              (!step || !strcmp(step, "1")), "MODEL_BENCH_ROUTES: requires direct bench with NEON prefill and CPU stepwise decode");
#else
        check(false, "MODEL_BENCH_ROUTES: requires a compiled MoE model");
#endif
    }
    if (attn_trace) {
#if defined(MODEL_RUN) || defined(MODEL_EXPERTS)
        check(false, "attention-trace: requires the simple dense driver");
#endif
        const char *kv = SETTING("KV"), *prefill = SETTING("PREFILL"), *decode = SETTING("DECODE");
        check(kv && !strcmp(kv, "0") && (ACTIVE_KV_FORMATS & 1) && prefill && !strcmp(prefill, "neon") &&
              decode && !strcmp(decode, "cpu"), "attention-trace: set MODEL_KV=0 MODEL_PREFILL=neon MODEL_DECODE=cpu");
    }
    struct sampler sampler = {0, 1, 0, 0x9e3779b97f4a7c15ULL};
    if (argc == 7) {
        sampler.temperature = strtof(argv[3], NULL);
        sampler.top_k = number(argv[4], 1000000, "invalid top-k");
        sampler.top_p = strtof(argv[5], NULL);
        sampler.state ^= strtoull(argv[6], NULL, 10) * 0xbf58476d1ce4e5b9ULL;
        check(sampler.temperature >= 0 && sampler.top_p > 0 && sampler.top_p <= 1 && sampler.state,
              "invalid sampling parameters");
    }
    memory_charge(sizeof(struct compiled_workspace));
    memory_charge((size_t)MODEL_CONTEXT * sizeof(unsigned));
    struct compiled_model model = {.work = calloc(1, sizeof(struct compiled_workspace))};
    unsigned *ids = malloc(MODEL_CONTEXT * sizeof(*ids));
    check(model.work && ids, "workspace allocation failed");
    for (unsigned i = 0; i < MODEL_HEAD_WIDTH / 2; ++i)
        model.work->frequency[i] = model_frequency[i];
    model.format = setting("KV", spill_path ? KV_COMPACT : KV_FORMAT, KV_COMPACT);  // MODEL_KV
    if (score && SETTING("SCORE_VARIANTS")) {  // the prefix in FP16; the variants name their formats
        if (SETTING("KV")) fputs("MODEL_KV: score variants store the prefix in FP16 (name formats as variants: kvN)\n", stderr);
        model.format = KV_FP16;
    }
    if (!(ACTIVE_KV_FORMATS >> model.format & 1)) {
        fprintf(stderr, "MODEL_KV=%u: this model's attention keeps only the KV formats of mask 0x%x; it runs in FP16\n",
                model.format, ACTIVE_KV_FORMATS);
        model.format = KV_FP16;
    }
    const char *reuse_for_selection = SETTING("REUSE");
    const bool independent_requests = !serve || (reuse_for_selection && !strcmp(reuse_for_selection, "0"));
    attention_pages_open(model.format, independent_requests && !attn_trace);
#ifndef MODEL_EXPERTS  // the expert tiers' settings mean nothing here: said, not silently dropped
    static const char *const EXPERT_SETTINGS[] = {"MODEL_BUDGET", "MODEL_SLOTS", "MODEL_SKIP", "MODEL_DECAY", "MODEL_PREFETCH", "MODEL_PREFETCH_HISTORY",
                                                  "MODEL_EXPERT_FILE", "MODEL_SME_CAPPED", "MODEL_EXPERT_SCHEDULER", "MODEL_EXPERT_BORROW"};
    for (size_t i = 0; i < sizeof(EXPERT_SETTINGS) / sizeof(*EXPERT_SETTINGS); ++i)
        if (getenv(EXPERT_SETTINGS[i])) fprintf(stderr, "%s: this model has no experts; ignored\n", EXPERT_SETTINGS[i]);
#endif
    kivi_from = setting("KIVI_FROM", kivi_from, MODEL_CONTEXT);
#ifdef MODEL_YARN_ORIGINAL
    yarn_on = setting("YARN", 1, 1);  // MODEL_YARN=0: plain RoPE past MODEL_YARN_ORIGINAL too
#else
    if (SETTING("YARN")) fputs("MODEL_YARN: this model has no dynamic YaRN (no RoPE, or RoPE scaled otherwise); ignored\n", stderr);
#endif
    kv_open(&model);  // after kivi_from: KIVI's layout depends on it
#if MODEL_PLE_FORMAT
    ple_open();
    // Cached rows would leave less for the expert tier under a tight cap: only where they are a small part of what is left.
    if (!memory.bounded || memory_room() / 64 >= NGRAM_CACHE_BYTES) memory_charge(ngram_cache_open(&ple_table));
    ple_prefetch.measure = SETTING("PLE_PREFETCH") && (bench || generate || serve);
    if (setting("PLE_PREFETCH", 0, 1) && ple_prefetch.measure) {
        unsigned order[MODEL_PLE_LAYERS], count = 0;
#ifdef MODEL_RUN
        for (unsigned i = 0; i < MODEL_RUN; ++i) {
            const unsigned at = ple_layer_index(model_run[i].layer);
            if (at == MODEL_PLE_LAYERS) continue;
            if (count < MODEL_PLE_LAYERS) order[count] = at;
            ++count;
        }
#endif
        if (ple_prefetch_open(order, count)) atexit(ple_prefetch_close);
        else fputs("MODEL_PLE_PREFETCH: unsupported visit order or no buffer budget; reading on demand\n", stderr);
    }
#else
    if (SETTING("PLE_PREFETCH")) fputs("MODEL_PLE_PREFETCH: no compiled PLE tables; ignored\n", stderr);
#endif
#ifdef MODEL_EXPERTS
    const bool borrow = setting("EXPERT_BORROW", 0, 1);
    const char *lock = SETTING("LOCK");
    open_experts(&model, borrow && (bench || generate || serve) && (!serve || (lock && !strcmp(lock, "0"))));
    if (borrow && !expert_borrow.capacity)
        fputs("MODEL_EXPERT_BORROW: requires a total memory cap, streamed experts, MODEL_SKIP=0 and unlocked decode; ignored\n", stderr);
    // Speculative reads pass the value filter when adaptive plan is on and no explicit depth was asked for:
    // MODEL_PREFETCH disables the per-read value filter, and MODEL_ADAPTIVE_PLAN=0 disables the adaptive policy.
    const bool plan_asked = SETTING("ADAPTIVE_PLAN") != NULL;
    if (setting("ADAPTIVE_PLAN", 1, 1) && (bench || generate || serve)) {
        if (tier.skip == 0)
            adaptive_experts.enabled = tier.count && (adaptive_experts.explicit_depth ? plan_asked && tier.prefetch : plan_asked || tier.prefetch);
        else if (plan_asked) fputs("adaptive expert prefetch: requires MODEL_SKIP=0; using the configured prefetch\n", stderr);
    }
    if (setting("EXPERT_SCHEDULER", 0, 1)) {
#ifdef MODEL_EXPERT_SCHEDULE_V1
        expert_scheduler.enabled = (bench || generate || serve) && tier.skip == 0 && tier.count > MOE_K &&
                                   (tier.prefetch || adaptive_experts.enabled);
        if (!expert_scheduler.enabled)
            fputs("MODEL_EXPERT_SCHEDULER: requires exact decode, prefetch enabled and spare expert slots; using configured prefetch\n", stderr);
#else
        fputs("MODEL_EXPERT_SCHEDULER: no compiled expert schedule; using configured prefetch\n", stderr);
#endif
    }
    open_expert_forecasts();
    seed_slots();
#endif
    const char *prefill_on = SETTING("PREFILL") ? SETTING("PREFILL") : "auto";
    check(!strcmp(prefill_on, "auto") || !strcmp(prefill_on, "cpu") || !strcmp(prefill_on, "neon")
          || !strcmp(prefill_on, "gpu") || !strcmp(prefill_on, "split") || !strcmp(prefill_on, "hybrid"),
          "MODEL_PREFILL: auto, cpu, neon, gpu, split or hybrid");
    metal_request.backend = prefill_on;
    const bool hybrid_requested = !strcmp(prefill_on, "hybrid");
    fp8_inputs = setting("FP8_INPUTS", 0, 1);
#if MODEL_MIXED_HYPER && !MODEL_COMPACT_HYPER
    mixed_hyper = setting("HYPER_MIXED", 0, 1);
#elif !MODEL_MIXED_HYPER
    check(!setting("HYPER_MIXED", 0, 1), "MODEL_HYPER_MIXED requires link-staged --hyper mixed");
#endif
    bool on_cpu = kv_spill_enabled || !strcmp(prefill_on, "cpu") || !strcmp(prefill_on, "neon") || hybrid_requested;
    const char *prefer = SETTING("PREFER") ? SETTING("PREFER") : TUNE_PREFER ? "speed" : "eco";
    check(!strcmp(prefer, "eco") || !strcmp(prefer, "speed"), "MODEL_PREFER: eco or speed");
    const bool speed = !strcmp(prefer, "speed");
    const unsigned gpu_auto = speed ? (serve ? TUNE_GPU_TOKENS_SERVE : TUNE_GPU_TOKENS)
                                    : (serve ? TUNE_GPU_TOKENS_ECO_SERVE : TUNE_GPU_TOKENS_ECO);
    const unsigned split_auto = speed ? (serve ? TUNE_SPLIT_TOKENS_SERVE : TUNE_SPLIT_TOKENS)
                                      : (serve ? TUNE_SPLIT_TOKENS_ECO_SERVE : TUNE_SPLIT_TOKENS_ECO);
    (void)gpu_auto, (void)split_auto;
#if SME_PREFILL
    int sme = 0;
    size_t sme_size = sizeof(sme);
    use_sme = strcmp(prefill_on, "neon") && !sysctlbyname("hw.optional.arm.FEAT_SME2", &sme, &sme_size, NULL, 0) && sme;
    // auto with SME: the CPU, ~40% less energy than the GPU and 85-115% of its speed; MODEL_GPU_TOKENS brings the GPU back.
    on_cpu |= use_sme && !strcmp(prefill_on, "auto") && !SETTING("GPU_TOKENS") && !gpu_auto && !SETTING("SPLIT_TOKENS")
              && !split_auto;
    sme_second_unit = (SETTING("SME_UNITS") ? number(SETTING("SME_UNITS"), 2, "MODEL_SME_UNITS: 1 or 2") : TUNE_SME_UNITS) == 2;
    sme_wide = setting("SME_WIDE", SME_WIDE, MAX_2(SME_WIDE, 4096));
    check(sme_wide >= QUANT_GROUP, "MODEL_SME_WIDE must fit at least one quantization group");
    sme_int16 = setting("SME_INT16", SME_INT16, 15);
    sme_outliers = setting("SME_OUTLIERS", 0, 1);
#ifdef MODEL_EXPERTS
    sme_capped_epilogue = setting("SME_CAPPED", 0, 1);
#endif
    sme_fused = setting("SME_FUSED", sme_fused, 1), sme_chain = setting("SME_CHAIN", sme_chain, 1);
    fused_tables = setting("SME_TABLES", fused_tables, 1), fused_luti = setting("SME_LUTI", fused_luti, 1);
#if MODEL_HYPER_STREAMS
    sme_hyper = setting("SME_HYPER", 1, 1);
#endif
#if SME_PREFILL
    sme_shared = setting("SME_SHARED", 1, 1);
    sme_delta4 = setting("SME_DELTA4", 1, 1);
#endif
    sme_decode = sme && setting("SME_DECODE", 1, 1), sme8_from = setting("SME_INT8_FROM", sme8_from, MODEL_CONTEXT + 1);
    if (SETTING("SME_TOKENS")) sme_tokens = number(SETTING("SME_TOKENS"), BLOCK, "invalid MODEL_SME_TOKENS");
    else if (!speed && !strcmp(prefill_on, "auto")) sme_tokens = TUNE_SME_TOKENS_ECO;
#endif
#ifdef MODEL_EXPERT_PROJECTION_V1
    if (strcmp(prefill_on, "neon")) fputs("experts: mixed projection widths use NEON or SME, not the GPU; other operations keep their backend\n", stderr);
#endif
    const bool verify_metal = setting("VERIFY_METAL", 0, 1);
    check(!verify_metal || !strcmp(prefill_on, "neon"), "MODEL_VERIFY_METAL requires MODEL_PREFILL=neon");
    if (hybrid_requested || verify_metal) {
        metal_request.mask = setting("HYBRID_OPS", verify_metal ? HYBRID_ATTENTION : 0, 255);
        if (setting("METAL_SHARED", 0, 1)) metal_request.mask |= HYBRID_SHARED;
        if (setting("METAL_HYPER", 0, 1)) metal_request.mask |= HYBRID_HYPER;
#if MODEL_GPU_HYBRID
#if MODEL_METAL_PLAN_VERSION == 1
        const unsigned supported = MODEL_METAL_OP_MASK;
#else
        const unsigned supported = (MODEL_GPU_HYBRID_RESIDUAL ? HYBRID_RESIDUAL : 0)
                                 | (MODEL_GPU_HYBRID_MESSAGE ? HYBRID_MESSAGE | HYBRID_MESSAGE_FULL : 0)
                                 | (MODEL_GPU_HYBRID_CONV ? HYBRID_CONV : 0)
                                 | (MODEL_GPU_HYBRID_EXPERT ? HYBRID_EXPERT : 0)
                                 | (MODEL_GPU_HYBRID_ATTENTION ? HYBRID_ATTENTION | HYBRID_ATTENTION_FULL : 0)
                                 | (MODEL_GPU_HYBRID_ATTENTION || MODEL_GPU_HYBRID_MESSAGE ? HYBRID_BF16 : 0);
#endif
        hybrid_ops = metal_request.mask & supported;
#if MODEL_COMPACT_SHARED
        hybrid_ops &= ~HYBRID_SHARED;  // compact Q8 shared experts always run on CPU; do not reserve unused Metal scratch
#endif
        size_t budget = memory.bounded ? memory_room() : SIZE_MAX, expert_headroom = 0;
        unsigned expert_capacity = BLOCK < MODEL_CONTEXT ? BLOCK : MODEL_CONTEXT;
#if SME_PREFILL
        if (use_sme && sme_tokens <= expert_capacity) expert_capacity = sme_tokens ? sme_tokens - 1 : 0;
#endif
#ifdef MODEL_EXPERTS
        if (memory.bounded) {
            const size_t lookup_full = lookup.bytes ? lookup.bytes - LOOKUP_RESERVE : 0;
            const size_t floor = tier.count ? (size_t)MOE_K * MODEL_EXPERT_SLOT_BYTES : tier.prefix_bytes;
            const size_t need = floor + lookup_full;
            budget = budget > need ? budget - need : 0;
            const size_t prefill = kv_resident_bytes(&model, MODEL_CONTEXT < 4096 ? MODEL_CONTEXT : 4096);
            expert_headroom = prefill > memory.kv ? prefill - memory.kv : 0;
        }
        if (tier.skip > 0) budget = 0;
#endif
        if (hybrid_ops) memory_watch_pressure();
        const struct gpu_hybrid_config config = {
            .pressure = metal_pressure(),
            .weights = weight_start, .weight_bytes = OPERAND_BYTES, .budget = budget, .expert_headroom = expert_headroom,
            .width = MODEL_WIDTH, .hidden = MODEL_HIDDEN, .capacity = BLOCK, .expert_capacity = expert_capacity,
            .residual = hybrid_ops & HYBRID_RESIDUAL, .message = hybrid_ops & HYBRID_MESSAGE,
            .message_full = hybrid_ops & HYBRID_MESSAGE_FULL,
            .bf16_tiled = (hybrid_ops & HYBRID_BF16) && setting("METAL_BF16_TILED", 0, 1),
            .bf16 = hybrid_ops & HYBRID_BF16, .convolution = hybrid_ops & HYBRID_CONV,
            .attention = hybrid_ops & HYBRID_ATTENTION, .attention_full = hybrid_ops & HYBRID_ATTENTION_FULL,
#if MODEL_MOE_SHARED_HIDDEN
            .shared_hidden = hybrid_ops & HYBRID_SHARED ? MODEL_MOE_SHARED_HIDDEN : 0,
#endif
#if MODEL_HYPER_STREAMS
            .hyper_streams = hybrid_ops & HYBRID_HYPER ? MODEL_HYPER_STREAMS : 0,
            .hyper_rank = MODEL_HYPER_RANK_MAX,
#endif
            .experts = hybrid_ops & HYBRID_EXPERT,
        };
        const size_t reserved = hybrid_ops ? gpu_hybrid_open(&config) : 0;
        hybrid_available = reserved != 0 && hybrid_requested;
        hybrid_verifying = reserved != 0 && verify_metal;
        metal_request.available = hybrid_available;
        if (!reserved) metal_request.reason = hybrid_ops ? gpu_open_failure() : "unsupported-mask";
        memory_charge(reserved);
#ifdef MODEL_EXPERTS
        if (reserved) lookup_close();
#endif
        if (!reserved)
            fputs(hybrid_ops ? "metal: hybrid prefill unavailable for this device or memory budget; using the CPU\n"
                             : "metal: no supported hybrid ops selected; using the CPU\n", stderr);
#else
        fputs("metal: this schedule has no hybrid prefill path; using the CPU\n", stderr);
#endif
    }
    if (setting("GPU_BATCH", 0, 1)) {
        size_t reserved = 0;
#if MODEL_GPU_HYBRID && defined(MODEL_EXPERTS)
        struct gpu_batch_config batch = {.width = MODEL_EXPERT_WIDTH, .hidden = model_collections[0].hidden, .routes = MOE_K};
        unsigned block[2];
        rotation_of(batch.width, block, &batch.width_signs), rotation_of(batch.hidden, block + 1, &batch.hidden_signs);
        const size_t room = memory.bounded ? memory_room() : SIZE_MAX;
        const size_t floor = !memory.bounded ? 0 : tier.count ? (size_t)MOE_K * MODEL_EXPERT_SLOT_BYTES : tier.prefix_bytes;
        // The kernels take gated experts, the centered correction alone and the default rotation blocks.
        if (MODEL_EXPERT_MATRICES == 3 && MODEL_EXPERT_COLLECTIONS == 1 && CENTERED_CORRECTION && !(RESIDUAL_INPUTS & (INPUT_GATE_UP | INPUT_DOWN))
            && block[0] == (batch.width % 128 ? 64 : 128) && block[1] == (batch.hidden % 128 ? 64 : 128)
            && room > floor && !(tier.skip > 0)) {
            memory_watch_pressure();
            reserved = gpu_batch_open(&batch, room - floor);
        }
        if (reserved) gpu_batch.visit = gpu_batch_experts, gpu_batch.bind = gpu_batch_bind, gpu_batch.softcap = gpu_batch_softcap;
        memory_charge(reserved);
#endif
        if (!reserved) fputs("metal: batched expert visits unavailable for this schedule, device or memory budget; using the CPU\n", stderr);
    }
    (void)on_cpu;
#if GPU_PREFILL
    const char *decode_on = SETTING("DECODE") ? SETTING("DECODE") : "cpu";
    check(!strcmp(decode_on, "cpu") || !strcmp(decode_on, "gpu"), "MODEL_DECODE: cpu or gpu");
    const bool adaptive = setting("ADAPTIVE_PLAN", 0, 1) != 0;
    const bool adaptive_auto = adaptive && !score && !logits && adaptive_prefill_auto(prefill_on, decode_on, gpu_auto, split_auto);
    if ((model.format == KV_FP16 || model.format >= KV_KIVI) && (!on_cpu || !strcmp(decode_on, "gpu"))
        && open_gpu(&model, adaptive_auto)) {
        metal_request.available = 1;
        gpu_opened = true;
#ifdef MODEL_EXPERTS
        lookup_close();
#endif
        if (!strcmp(prefill_on, "gpu")) gpu_threshold = 2;
        else if (!strcmp(prefill_on, "auto"))
            gpu_threshold = SETTING("GPU_TOKENS") ? number(SETTING("GPU_TOKENS"), MODEL_CONTEXT, "invalid MODEL_GPU_TOKENS")
                            : gpu_auto;
        if (!strcmp(prefill_on, "split")) split_threshold = 2;
        else if (!strcmp(prefill_on, "auto"))
            split_threshold = SETTING("SPLIT_TOKENS") ? number(SETTING("SPLIT_TOKENS"), MODEL_CONTEXT, "invalid MODEL_SPLIT_TOKENS")
                              : split_auto;
        if ((share_fixed = SETTING("GPU_SHARE") != NULL)) gpu_share = atof(SETTING("GPU_SHARE"));
        check(gpu_share > 0 && gpu_share < 1, "MODEL_GPU_SHARE: between 0 and 1");
        gpu_decode = !strcmp(decode_on, "gpu") && model.format != KV_COMPACT;
        if (!strcmp(decode_on, "gpu") && !gpu_decode) fputs("metal: MODEL_KV=5 decodes on the CPU\n", stderr);
        adaptive_prefill_enabled = adaptive_auto;
        if (adaptive_prefill_enabled) memory_watch_pressure();
    } else if (!strcmp(prefill_on, "gpu") || !strcmp(prefill_on, "split") || !strcmp(decode_on, "gpu"))
    {
        metal_request.reason = gpu_open_failure();
        fputs("metal: no GPU path for this model; it runs on the CPU\n", stderr);
    }
    if (adaptive && !adaptive_prefill_enabled)
        fputs(adaptive_auto ? "adaptive prefill: Metal initialization unavailable; using CPU\n"
                           : "adaptive prefill: requires measured auto Metal prefill without split or Metal overrides\n", stderr);
#else
    const char *decode_on = SETTING("DECODE") ? SETTING("DECODE") : "cpu";
    if (!strcmp(prefill_on, "gpu") || !strcmp(prefill_on, "split") || !strcmp(decode_on, "gpu"))
        fprintf(stderr, "metal: no GPU path for this model (%s); it runs on the CPU\n", MODEL_GPU_LACKS);
#ifndef MODEL_EXPERTS
    if (setting("ADAPTIVE_PLAN", 0, 1))
        fputs("adaptive prefill: this binary has no full Metal prefill path\n", stderr);
#endif
#endif
#if MODEL_RESTART_MARGIN == UINT_MAX && !MODEL_QSA
    if (score && SETTING("SCORE_VARIANTS")) score_variants(&model, ids, SETTING("SCORE_VARIANTS"));
    else
#else
    check(!SETTING("SCORE_VARIANTS"), "MODEL_SCORE_VARIANTS: this model's state cannot restart from a stored prefix");
#endif
    if (score) score_plan(&model, ids);
    else if (serve) {
        keep_weights();
        if (MODEL_FORWARD_ONLY && SETTING("VERBOSE") && (!kv_spill_enabled || independent_requests || !reuse_for_selection))
            fputs("serve: recurrent state replays the prompt on each request\n", stderr);
        else if (MODEL_RESTART_MARGIN != UINT_MAX && SETTING("VERBOSE"))
            fprintf(stderr, "serve: prompt reuse within %u positions of the last turn's end (rings of the last positions)\n",
                    (unsigned)MODEL_RESTART_MARGIN);
        char word[16];
        unsigned limit;
        while (scanf("%15s %u", word, &limit) == 2) {
            const bool verify = !strcmp(word, "verify");
            unsigned step = 0;
            if (verify) check(scanf("%u", &step) == 1 && step && step <= DRAFT_MAX + 1, "serve: invalid verify step");
            else check(!strcmp(word, "generate") || !strcmp(word, "bench"), "serve: expected generate, bench or verify");
#ifdef MODEL_DENSE_PAGE_SELECTION
            const bool select_pages = attention_pages.enabled;
            if (verify) attention_pages.enabled = false;
#endif
            run_tokens(&model, ids, limit, verify || word[0] == 'b', step, &sampler);
#ifdef MODEL_DENSE_PAGE_SELECTION
            attention_pages.enabled = select_pages;
#endif
            fflush(stdout);
        }
    } else if (logits) trace_logits(&model, ids, number(argv[2], MODEL_CONTEXT, "invalid prefix length"));
    else if (attn_trace) trace_attention(&model, ids, number(argv[2], MODEL_LAYERS, "attention-trace: invalid 1-based layer") - 1);
    else run_tokens(&model, ids, number(argv[2], MODEL_CONTEXT, "invalid length"), bench, 0, &sampler);
#if MODEL_DSPARK
    mtp_close();
#endif
#ifdef MODEL_DENSE_PAGE_SELECTION
    if (attention_page_prefetch.enabled)
        fprintf(stderr, "ATTENTION_PREFETCH {\"steps\":%zu,\"kv_head_pages\":%zu,\"read_hints\":%zu}\n",
                attention_page_prefetch.calls, attention_page_prefetch.pages, attention_page_prefetch.hints);
    if (attention_hierarchy.enabled)
        fprintf(stderr, "ATTENTION_HIERARCHY {\"queries\":%zu,\"superpage_bounds_scored\":%zu,"
                        "\"page_bounds_scored\":%zu,\"page_bounds_pruned\":%zu,\"flat_fallbacks\":%zu}\n",
                attention_hierarchy.queries, attention_hierarchy.scored, attention_hierarchy.leaves_scored,
                attention_hierarchy.leaves_pruned, attention_hierarchy.flat_fallbacks);
#endif
    free(model.work);
    free(ids);
    return 0;
}
