#pragma once

#import <Metal/Metal.h>
#include <stdbool.h>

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
