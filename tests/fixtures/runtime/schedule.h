// Compile the shared runtime without a checkpoint. This fixture has no executable forward pass.
#define MODEL_WIDTH 128
#if defined(TEST_SME_OUTLIERS) || defined(TEST_EXPERT_IO)
#define MODEL_HIDDEN 192
#define MODEL_ROTATION_BLOCK_HIDDEN 64
#else
#define MODEL_HIDDEN 256
#define MODEL_ROTATION_BLOCK_HIDDEN 128
#endif
#ifdef TEST_SCAN_HEAD_WIDTH  // attention alone, in the shape of Qwen4's: wide heads, several to a KV head
#define MODEL_HEADS TEST_SCAN_HEADS
#define MODEL_KV_HEADS 2
#define MODEL_HEAD_WIDTH TEST_SCAN_HEAD_WIDTH
#define MODEL_Q (MODEL_HEADS * MODEL_HEAD_WIDTH)
#define MODEL_KV (MODEL_KV_HEADS * MODEL_HEAD_WIDTH)
#define MODEL_ROTATION_BLOCK_Q 128
static const signed char rotation_q[MODEL_Q];
#else
#define MODEL_HEADS 4
#define MODEL_KV_HEADS 2
#define MODEL_HEAD_WIDTH 32
#define MODEL_Q 128
#define MODEL_KV 64
#endif
#define MODEL_LAYERS 2
#define MODEL_VOCAB 256
#ifdef TEST_QSA_CONTEXT
#define MODEL_CONTEXT TEST_QSA_CONTEXT
#else
#define MODEL_CONTEXT 2048
#endif
#define MODEL_NORM_EPS 1e-6f
#define MODEL_ATTENTION_SCALE 0.176776695f
#ifdef TEST_QSA_NATIVE
#ifndef MODEL_QSA
#define MODEL_QSA 1
#endif
#define OPERAND_BYTES (36 * MODEL_WIDTH * 2 + 24 * 4)
#else
#define OPERAND_BYTES 0
#endif
#define MODEL_KV_LAYERS 2
#ifndef TEST_DENSE_ATTENTION_PAGES
#define MODEL_RING_STATES 1
#define MODEL_RING_SLOTS 272
#define MODEL_CONV_FLOATS 1024
#define MODEL_RELATIVE_MAX 16
#define MODEL_DYNAMIC_MAX 8
#define MODEL_RESTART_MARGIN 13
#endif
#define MODEL_ROTATION_BLOCK_WIDTH 128
#ifdef TEST_EXPERT_IO
#define MODEL_PLAN 4
#else
#define MODEL_PLAN 1
#endif
#ifndef TEST_DENSE_ATTENTION_PAGES
#define MODEL_EXPERTS 2
#define MODEL_EXPERTS_PER_TOKEN 1
#ifdef TEST_EXPERT_UNPACK
#define MODEL_EXPERT_FILE_BYTES 131072
#define MODEL_EXPERT_SLOT_BYTES 32768
#else
#define MODEL_EXPERT_FILE_BYTES 32768
#define MODEL_EXPERT_SLOT_BYTES 16384
#endif
#define MODEL_EXPERT_COLLECTIONS 1
#define MODEL_EXPERT_ENTRIES 4
#define MODEL_EXPERT_LOW_WIDTHS 1
#endif
#if defined(TEST_SME_OUTLIERS) || defined(TEST_EXPERT_IO) || defined(TEST_GATED_GQA)
static const signed char rotation_width[MODEL_WIDTH] = {[0 ... MODEL_WIDTH - 1] = 1};
static const signed char rotation_hidden[MODEL_HIDDEN] = {[0 ... MODEL_HIDDEN - 1] = 1};
#else
static const signed char rotation_width[MODEL_WIDTH], rotation_hidden[MODEL_HIDDEN];
#endif
#ifdef TEST_GATED_GQA
#define MODEL_GENERAL_ROTARY_PAIRS 4
static const float model_frequency[MODEL_HEAD_WIDTH / 2] = {1, .125f, .015625f, .001953125f};
#else
static const float model_frequency[MODEL_HEAD_WIDTH / 2];
#endif
#ifdef TEST_KV_SPILL_YARN
#define MODEL_YARN_ORIGINAL 260
#define MODEL_YARN_SCALES 1
static const float model_yarn_scale[] = {2};
static const float model_yarn_gain[] = {1.125f};
static const float model_yarn_frequency[][MODEL_HEAD_WIDTH / 2] = {{.6875f, .09375f, .0078125f, .0009765625f}};
#endif
static const unsigned model_stop_ids[] = {0};
static const struct weight embedding, head;
static const size_t output_norm = SIZE_MAX;
static const struct ahead model_plan[MODEL_PLAN];
#ifdef MODEL_EXPERTS
static const struct expert_collection model_collections[MODEL_EXPERT_COLLECTIONS];
#endif

#ifdef TEST_EXPERT_IO
#include "expert_schedule.h"
#endif

#ifdef TEST_PLE_PREFETCH
#ifdef TEST_PLE_MIXED
// One header block and two INT4 blocks per layer.
#define MODEL_PLE_FORMAT 5
#define MODEL_PLE_LAYERS 2
#define MODEL_PLE_ROW_BYTES 256
#define MODEL_PLE_PAYLOAD_BYTES (6 * 16384)
#define MODEL_PLE_FILE_BYTES (MODEL_PLE_PAYLOAD_BYTES + 6 * 32)
#define MODEL_PLE_INDEX_SHA256 "0000000000000000000000000000000000000000000000000000000000000000"
static const struct ple_layer_desc model_ple_layers[] = {
    {0, 0, 300, {2, 1, 0, {3, 5}, {300}, {0}}},
    {1, 3 * 16384, 300, {2, 1, 0, {7, 11}, {300}, {0}}},
};
#else
#define MODEL_PLE_FORMAT 3
#define MODEL_PLE_LAYERS 2
#define MODEL_PLE_ROW_BYTES 256
#define MODEL_PLE_PAYLOAD_BYTES (4 * 16384)
#define MODEL_PLE_FILE_BYTES (MODEL_PLE_PAYLOAD_BYTES + 4 * 32)
#define MODEL_PLE_INDEX_SHA256 "0000000000000000000000000000000000000000000000000000000000000000"
static const struct ple_layer_desc model_ple_layers[] = {
    {0, 0, 300, {2, 1, 0, {3, 5}, {300}, {0}}},
    {1, 2 * 16384, 300, {2, 1, 0, {7, 11}, {300}, {0}}},
};
#endif
#endif
