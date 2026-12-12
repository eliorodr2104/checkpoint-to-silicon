#pragma once
#import <Metal/Metal.h>

// A context owns its command through join. Encoders borrow it. Only independent
// dispatches may share a concurrent encoder without an explicit buffer barrier.
struct metal_pass {
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
};

static inline id<MTLComputeCommandEncoder> metal_pass_begin(struct metal_pass *p, id<MTLCommandQueue> queue)
{
    if (p->command) return nil;
    p->command = [queue commandBuffer];
    p->encoder = [p->command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!p->encoder) p->command = nil;
    return p->encoder;
}

static inline void metal_pass_cancel(struct metal_pass *p)
{
    [p->encoder endEncoding];
    p->encoder = nil;
    p->command = nil;
}

static inline void metal_pass_submit(struct metal_pass *p)
{
    [p->encoder endEncoding];
    p->encoder = nil;
    [p->command commit];
}
