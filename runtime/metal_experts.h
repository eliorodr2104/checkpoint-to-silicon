// Packed affine expert products on the CPU's quantized activation representation.
#pragma once

struct metal_expert_args {
    unsigned rows, cols, tokens, bits, residual, centered;
};
struct metal_expert_stats { float scale, sum, rest; };

// Verification batches: 1 to 8 rows of a decode step share each weight read. Activations are staged as integers in FP16.
// A SIMD group takes METAL_BATCH_TILES tiles of 4 affine rows. Kernels exist for 1, 2, 3, 4 and 8 rows; 5 to 7 use the last.
enum { METAL_BATCH_TOKENS = 8, METAL_BATCH_COLS = 4096, METAL_BATCH_ROUTES = 16, METAL_BATCH_BF16_ROWS = 8 };
#define METAL_BATCH_TILES(tokens) ((tokens) > 4 ? 1u : 2u)
struct metal_batch_args { unsigned rows, cols, tokens, row[METAL_BATCH_TOKENS]; };  // row: the input row of each output row
struct metal_quant_args { unsigned cols, block, gated; float gate_cap, up_cap; };
struct metal_route { unsigned row; float weight; };
struct metal_mix_args {
    unsigned width, count[METAL_BATCH_TOKENS];
    struct metal_route route[METAL_BATCH_TOKENS][METAL_BATCH_ROUTES];
};

// A visit routed on the GPU (metal_batch_routed). The table has one entry per expert of the layer; a part's address is a
// pointer into a buffer the caller's encoder uses, null for an expert outside memory.
enum { METAL_ROUTE_EXPERTS = 256, METAL_ROUTE_SLOTS = 5, METAL_ROUTE_BUCKETS = 2 * 3 * METAL_ROUTE_SLOTS };
struct metal_route_expert {
#ifdef __METAL_VERSION__
    device const uchar *part[3];  // gate, up, down
#else
    unsigned long long part[3];
#endif
    unsigned bits[3];
};
struct metal_route_args {
    unsigned experts, top_k, tokens, width, hidden, layer, widths, sigmoid, renormalize;  // widths: a mask of 1 << bits
    float scale;
};
struct metal_route_choice {  // most weight first, [token][rank]
    unsigned expert[METAL_BATCH_TOKENS][METAL_BATCH_ROUTES];
    float weight[METAL_BATCH_TOKENS][METAL_BATCH_ROUTES];
};
struct metal_route_job { unsigned expert, part, out; struct metal_batch_args a; };  // one matrix; out: its first output row
// Private to the visit: the mix, then the threadgroup counts of one indirect dispatch per bucket (gate and up or down, bits,
// kernel size) and of the mix, all zero once the chain has halted.
struct metal_route_plan {
    struct metal_mix_args mix;
    unsigned groups[METAL_ROUTE_BUCKETS + 1][3];
};

#ifndef __METAL_VERSION__
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct gpu_expert_input {
    const int8_t *q, *r;
    const float *scale, *sum, *rest;
    const unsigned *select;  // null: consecutive source rows
    unsigned rows, tokens, cols, stride, stat_stride;
    bool residual, centered;
};
struct gpu_expert_matrix {
    const unsigned char *packed;
    float *out;
    unsigned rows, bits;
};
// The largest activation slice that fits the allocated buffers. Zero selects the CPU path.
unsigned gpu_hybrid_expert_capacity(void);
// Up to two independent groups share a command, with count matrices per group.
bool gpu_hybrid_expert_groups(const struct gpu_expert_input *inputs, const struct gpu_expert_matrix *matrices,
                              unsigned count, unsigned groups);
bool gpu_hybrid_expert_batching(void);
// One or two matrices, one activation block. All outputs are written only after the GPU command succeeds.
bool gpu_hybrid_expert_project(const struct gpu_expert_input *input, const struct gpu_expert_matrix *matrix, unsigned count);

// One layer visit of a decode or verification step in one command: every routed expert's gate, up, activation, rotated and
// quantized down input, down, and the weighted sum in the experts' order. Weights are read in place, never staged.
struct gpu_batch_expert {
    const unsigned char *gate, *up, *down;
    unsigned gate_bits, up_bits, down_bits, tokens;
    const unsigned *token;  // the visit's rows routed here, with their mixing weights
    const float *weight;
};
struct gpu_batch_config {
    unsigned width, hidden, routes;  // up to `routes` experts per row
    float gate_cap, up_cap;  // both zero: SiLU(gate) up with the CPU's bits. Otherwise the softcapped SwiGLU
    const signed char *width_signs, *hidden_signs;
};
// Returns the charged workspace bytes, or zero. Weights must use the centered correction without a residual plane.
size_t gpu_batch_open(const struct gpu_batch_config *config, size_t budget);
// The activation of the next visits, as gate_cap and up_cap above, for a model whose MoE ops differ.
void gpu_batch_softcap(float gate_cap, float up_cap);
// Lets visits read experts inside this live mapping, without a copy. Metal keeps all pages of a bound range resident while
// a command uses it, so bind charged slots and the pinned prefix, never a reservation. Null drops every range: do that
// before unmapping or remapping part of one.
bool gpu_batch_bind(const void *bytes, size_t length);
// x and out are [tokens][width]. out is written only after the command succeeds. False leaves the visit to the CPU.
bool gpu_batch_experts(const struct gpu_batch_expert *experts, unsigned count, unsigned tokens, const float *x, float *out);
#endif
