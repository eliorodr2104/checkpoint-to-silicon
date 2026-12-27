#pragma once

#import <Metal/Metal.h>
#include <stdbool.h>
#include "metal_experts.h"

struct metal_loop_shape { unsigned width, tokens, sources, rank; float eps; };
struct metal_loop_pipelines {
    __unsafe_unretained id<MTLComputePipelineState> residual, norm_pair, project, mix;
};
struct metal_loop_view { __unsafe_unretained id<MTLBuffer> buffer; size_t offset; };
struct metal_loop_buffers {
    struct metal_loop_view hidden, previous, output;
    __unsafe_unretained id<MTLBuffer> weights, scratch;
    size_t query, down, forget, gain;
};

// The controller's caller supplies pipelines for block_residual_read, rms_norm_pair_f32, bf16_project_f32,
// and message_mix_f32. `previous` contains [source][token][channel] FP32 states, hidden/output [token][channel].
// The weight offsets locate a FP32 query and the row-major BF16 matrices. Scratch is separate from other buffers.
// Output may use the exact hidden slice in place. The previous states and weights stay read-only.
// Encodes one complete message gate with buffer barriers for use in a concurrent encoder; it does not commit or wait.
// Invalid shapes, offsets or pipeline widths return false before encoding. The caller retains the inputs and pipelines.
size_t metal_loop_scratch_bytes(struct metal_loop_shape shape);
bool metal_loop_encode(id<MTLComputeCommandEncoder> encoder, const struct metal_loop_pipelines *pipelines,
                        struct metal_loop_shape shape, const struct metal_loop_buffers *buffers);

// Verification batches: 1 to 8 rows per weight read. Like metal_loop_encode, these only encode into the caller's concurrent
// encoder, so layers chain in one command. Invalid shapes or ranges return false before encoding anything.
struct metal_batch_kernels {
    id<MTLComputePipelineState> affine[3][5], bf16[5], quantize, swiglu, mix;  // [bits - 2], then 1, 2, 3, 4 or 8 rows
};
bool metal_batch_open(struct metal_batch_kernels *kernels, id<MTLComputePipelineState> (^load)(NSString *name));

// Building blocks, without barriers. Output row t is weights x input row a->row[t]; out is [tokens][rows].
// Affine: packed tiles against rows of FP16 integers and their stats. rows % 8 == 0, cols % 64 == 0.
bool metal_batch_affine(id<MTLComputeCommandEncoder> encoder, const struct metal_batch_kernels *kernels, unsigned bits,
                        struct metal_loop_view weights, struct metal_loop_view q, struct metal_loop_view stats,
                        struct metal_loop_view out, const struct metal_batch_args *a);
// Row-major BF16 against FP32 rows. cols % 8 == 0.
bool metal_batch_bf16(id<MTLComputeCommandEncoder> encoder, const struct metal_batch_kernels *kernels,
                      struct metal_loop_view weights, struct metal_loop_view input, struct metal_loop_view out,
                      const struct metal_batch_args *a);
// Rotates and quantizes FP32 rows; with a->gated, SwiGLU(input, up) first.
bool metal_batch_quantize(id<MTLComputeCommandEncoder> encoder, const struct metal_batch_kernels *kernels,
                          struct metal_loop_view input, struct metal_loop_view up, struct metal_loop_view signs,
                          struct metal_loop_view q, struct metal_loop_view stats, const struct metal_quant_args *a, unsigned rows);

// Complete layers, input and output [tokens][width] FP32. They end with a buffer barrier, so the next layer may read the
// output and reuse the scratch. Output and scratch overlap nothing else.
struct metal_batch_ffn {  // BF16 down(SiLU(gate x) up x)
    unsigned width, hidden, tokens;
    struct metal_loop_view gate, up, down, input, output, scratch;
};
size_t metal_batch_ffn_scratch(unsigned hidden, unsigned tokens);
bool metal_batch_ffn(id<MTLComputeCommandEncoder> encoder, const struct metal_batch_kernels *kernels, const struct metal_batch_ffn *layer);

struct metal_batch_expert {
    struct metal_loop_view gate, up, down;
    const struct gpu_batch_expert *route;  // its widths and rows; the pointers are not read
};
struct metal_batch_layer {  // routed affine experts, added in the order given
    unsigned width, hidden, tokens, count;
    float gate_cap, up_cap;
    struct metal_loop_view input, output, width_signs, hidden_signs, scratch;
    const struct metal_batch_expert *experts;
};
size_t metal_batch_experts_scratch(unsigned width, unsigned hidden, unsigned tokens, unsigned routed_rows);
bool metal_batch_experts(id<MTLComputeCommandEncoder> encoder, const struct metal_batch_kernels *kernels, const struct metal_batch_layer *layer);

// The same visit with its router, selection and expert list on the GPU, so consecutive layers need no wait: a BF16 router
// [experts][width] over the input rows, the runtime's softmax or sigmoid + bias top_k (without pruned experts), and one
// indirect dispatch per kernel size and width in `widths` (a mask of 1 << bits; the table has no other width).
// table: struct metal_route_expert [experts]. The caller makes the buffers its addresses point into resident (useResource)
// and keeps every expert in place until the command completes. choice: struct metal_route_choice, what the layer chose.
// halted: one unsigned for the chain, zero before the first layer. A layer that chose an expert outside the table's memory,
// or whose scores are not finite, sets it to layer + 1 (its choice is valid only in the first case). That layer and the later
// ones then leave their output alone, so the caller can finish from there; its own dispatches between layers must not
// overwrite the halted layer's input either.
struct metal_route_kernels { id<MTLComputePipelineState> affine[3][5], route; };
bool metal_route_open(struct metal_route_kernels *kernels, id<MTLComputePipelineState> (^load)(NSString *name));
struct metal_batch_routed {
    unsigned width, hidden, tokens, experts, top_k, layer, widths;
    bool sigmoid, renormalize;
    float scale, gate_cap, up_cap;  // scale: sigmoid only
    struct metal_loop_view router, bias, table, input, output, width_signs, hidden_signs, scratch, choice, halted;
};
size_t metal_batch_routed_scratch(unsigned width, unsigned hidden, unsigned tokens, unsigned experts, unsigned top_k);
bool metal_batch_routed(id<MTLComputeCommandEncoder> encoder, const struct metal_batch_kernels *kernels,
                        const struct metal_route_kernels *routing, const struct metal_batch_routed *layer);
