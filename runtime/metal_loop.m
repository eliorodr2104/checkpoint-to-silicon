#include "metal_loop.h"
#include "metal_ops.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>

size_t metal_loop_scratch_bytes(struct metal_loop_shape p)
{
    if (!p.width || !p.tokens || !p.rank || p.rank > p.width || !p.sources || p.sources > METAL_RESIDUAL_SOURCES
        || p.width > UINT_MAX / 2 || p.tokens > UINT_MAX / p.width || !(p.eps > 0) || !isfinite(p.eps))
        return 0;
    // Five width-sized rows per token: message, normalized pair, forget, gain. The down projection has rank columns.
    return ((size_t)5 * p.width + p.rank) * p.tokens * sizeof(float);
}

static bool fits(id<MTLBuffer> buffer, size_t offset, size_t bytes)
{
    return buffer && offset % sizeof(float) == 0 && offset <= buffer.length && bytes <= buffer.length - offset;
}

static bool supports_group(id<MTLComputePipelineState> state)
{
    return state && state.threadExecutionWidth == METAL_OP_SIMD_WIDTH && state.maxTotalThreadsPerThreadgroup >= METAL_OP_THREADS;
}

static void project(id<MTLComputeCommandEncoder> e, id<MTLBuffer> weights, size_t at, id<MTLBuffer> scratch,
                    size_t input, size_t output, struct metal_bf16_args p)
{
    [e setBuffer:weights offset:at atIndex:0];
    [e setBuffer:scratch offset:input atIndex:1];
    [e setBuffer:scratch offset:output atIndex:2];
    [e setBytes:&p length:sizeof(p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)p.rows + METAL_OP_SIMDGROUPS - 1) / METAL_OP_SIMDGROUPS,
                                       ((size_t)p.tokens + 1) / 2, 1)
          threadsPerThreadgroup:MTLSizeMake(METAL_OP_THREADS, 1, 1)];
}

bool metal_loop_encode(id<MTLComputeCommandEncoder> e, const struct metal_loop_pipelines *kernels,
                        struct metal_loop_shape p, const struct metal_loop_buffers *b)
{
    const size_t bytes = metal_loop_scratch_bytes(p);
    if (!bytes || !e || !kernels || !b || !supports_group(kernels->residual) || !supports_group(kernels->norm_pair)
        || !supports_group(kernels->project) || !supports_group(kernels->mix))
        return false;
    const size_t row = (size_t)p.width * p.tokens * sizeof(float), down_bytes = (size_t)p.rank * p.tokens * sizeof(float);
    const size_t gate_bytes = (size_t)p.rank * p.width * sizeof(uint16_t);
    id<MTLBuffer> scratch = b->scratch;
    if (!fits(b->hidden.buffer, b->hidden.offset, row) || !fits(b->previous.buffer, b->previous.offset, row * p.sources)
        || !fits(b->output.buffer, b->output.offset, row) || !fits(b->weights, b->query, (size_t)p.width * sizeof(float))
        || !fits(b->weights, b->down, 2 * gate_bytes) || !fits(b->weights, b->forget, gate_bytes)
        || !fits(b->weights, b->gain, gate_bytes) || !fits(scratch, 0, bytes)
        || scratch == b->hidden.buffer || scratch == b->previous.buffer || scratch == b->output.buffer || scratch == b->weights
        || b->output.buffer == b->previous.buffer || b->output.buffer == b->weights
        || (b->output.buffer == b->hidden.buffer && b->output.offset != b->hidden.offset))
        return false;
    const size_t pair = row, down = 3 * row, forget = down + down_bytes, gain = forget + row;
    const MTLSize group = MTLSizeMake(METAL_OP_THREADS, 1, 1);
    const struct metal_residual_args residual = {p.width, p.tokens, p.sources, 1e-6f};
    [e setComputePipelineState:kernels->residual];
    [e setBuffer:b->previous.buffer offset:b->previous.offset atIndex:0];
    [e setBuffer:b->weights offset:b->query atIndex:1];
    [e setBuffer:scratch offset:0 atIndex:2];
    [e setBytes:&residual length:sizeof(residual) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(p.tokens, 1, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const struct metal_norm_args norm = {p.width, 0, p.eps};
    [e setComputePipelineState:kernels->norm_pair];
    [e setBuffer:b->hidden.buffer offset:b->hidden.offset atIndex:0];
    [e setBuffer:scratch offset:0 atIndex:1];
    [e setBuffer:scratch offset:pair atIndex:2];
    [e setBytes:&norm length:sizeof(norm) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(p.tokens, 2, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:kernels->project];
    project(e, b->weights, b->down, scratch, pair, down, (struct metal_bf16_args){2 * p.width, p.rank, p.tokens});
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const struct metal_bf16_args expand = {p.rank, p.width, p.tokens};
    project(e, b->weights, b->forget, scratch, down, forget, expand);
    project(e, b->weights, b->gain, scratch, down, gain, expand);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:kernels->mix];
    [e setBuffer:b->hidden.buffer offset:b->hidden.offset atIndex:0];
    [e setBuffer:scratch offset:0 atIndex:1];
    [e setBuffer:scratch offset:forget atIndex:2];
    [e setBuffer:scratch offset:gain atIndex:3];
    [e setBuffer:b->output.buffer offset:b->output.offset atIndex:4];
    [e dispatchThreads:MTLSizeMake((size_t)p.tokens * p.width, 1, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}
